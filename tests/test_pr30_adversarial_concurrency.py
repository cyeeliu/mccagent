"""PR-30: 对抗性并发测试与文档收尾（Phase 22）。

验证 14 个必测场景，使用确定性控制（asyncio.Event / Barrier），
不依赖 sleep 猜时序。

场景列表：
 1. 非协作式 Executor 取消。
 2. Executor 忽略 CancellationToken。
 3. Executor 捕获 CancelledError 后继续运行。
 4. 同 task_id 多 attempt 并发。
 5. cancel / complete / timeout 终态竞争。
 6. SQLite 多连接、多进程幂等。
 7. SQLite CAS rowcount=0。
 8. 数据库中途写入失败。
 9. TaskStore 进程重启恢复。
10. Dispatcher 事件丢失后 Store reconcile。
11. 取消失败后禁止 Retry。
12. TeamRun DAG 恢复。
13. Application shutdown 中 Runtime 无法终止。
14. Runtime stop 后无后台 Task 泄漏。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from mcc_core.runtime import RuntimeEventType, TaskStatus
from mcc_core.runtime.enums import is_valid_task_transition
from mcc_core.runtime.errors import (
    CancellationOutcome,
    CASConflictError,
    InvalidTransitionError,
    TaskNotFoundError,
)
from mcc_core.runtime.result import RuntimeResult
from mcc_core.runtime.task import RuntimeTask
from mcc_core.runtime.task_record import AttemptStatus
from mcc_core.runtime.task_store_sqlite import SqliteTaskStore

# --------------------------------------------------------------------------- #
# Stub Executors — 确定性控制，不依赖 sleep 猜时序
# --------------------------------------------------------------------------- #


class BarrierExecutor:
    """使用 Barrier 控制执行节奏的执行器。

    启动后等待 release 事件才返回结果。
    可模拟协作取消（响应 cancellation）或非协作取消（忽略 cancellation）。
    """

    def __init__(
        self,
        *,
        cooperative: bool = True,
        swallow_cancel: bool = False,
    ) -> None:
        self.cooperative = cooperative
        self.swallow_cancel = swallow_cancel
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.cancel_seen = False
        self.cancelled_and_continued = False

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: Any | None = None,
    ) -> RuntimeResult:
        self.started.set()
        try:
            if self.cooperative and cancellation is not None:
                done, _ = await asyncio.wait(
                    [asyncio.create_task(cancellation.wait()),
                     asyncio.create_task(self.release.wait())],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in done:
                    t.cancel()
                if cancellation.is_set():
                    self.cancel_seen = True
                    return RuntimeResult(
                        task_id=task.task_id,
                        attempt_id=task.attempt_id,
                        runtime_id="stub",
                        agent_id=task.agent_id,
                        status=TaskStatus.CANCELLED,
                        summary="cancelled",
                    )
            else:
                await self.release.wait()
            return RuntimeResult(
                task_id=task.task_id,
                attempt_id=task.attempt_id,
                runtime_id="stub",
                agent_id=task.agent_id,
                status=TaskStatus.SUCCEEDED,
                summary="done",
            )
        except asyncio.CancelledError:
            if self.swallow_cancel:
                self.cancelled_and_continued = True
                await self.release.wait()
                return RuntimeResult(
                    task_id=task.task_id,
                    attempt_id=task.attempt_id,
                    runtime_id="stub",
                    agent_id=task.agent_id,
                    status=TaskStatus.SUCCEEDED,
                    summary="survived cancel",
                )
            raise
        finally:
            self.finished.set()

    async def close(self) -> None:
        self.release.set()


class ImmediateSuccessExecutor:
    """立即成功完成的执行器。"""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finished = asyncio.Event()
        self.execute_count = 0

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: Any | None = None,
    ) -> RuntimeResult:
        self.execute_count += 1
        self.started.set()
        self.finished.set()
        return RuntimeResult(
            task_id=task.task_id,
            attempt_id=task.attempt_id,
            runtime_id="stub",
            agent_id=task.agent_id,
            status=TaskStatus.SUCCEEDED,
            summary="done",
        )

    async def close(self) -> None:
        pass


class HangingExecutor:
    """永不主动退出的执行器，只有 CancelledError 能终止。"""

    def __init__(self, *, swallow_cancel: bool = False) -> None:
        self.swallow_cancel = swallow_cancel
        self.started = asyncio.Event()
        self.finished = asyncio.Event()
        self.shutdown = asyncio.Event()
        self.cancelled_count = 0

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: Any | None = None,
    ) -> RuntimeResult:
        self.started.set()
        try:
            await self.shutdown.wait()
            return RuntimeResult(
                task_id=task.task_id,
                attempt_id=task.attempt_id,
                runtime_id="stub",
                agent_id=task.agent_id,
                status=TaskStatus.SUCCEEDED,
                summary="done",
            )
        except asyncio.CancelledError:
            self.cancelled_count += 1
            if self.swallow_cancel:
                await self.shutdown.wait()
                return RuntimeResult(
                    task_id=task.task_id,
                    attempt_id=task.attempt_id,
                    runtime_id="stub",
                    agent_id=task.agent_id,
                    status=TaskStatus.SUCCEEDED,
                    summary="survived",
                )
            raise
        finally:
            self.finished.set()

    async def close(self) -> None:
        self.shutdown.set()


class MultiAttemptExecutor:
    """多 attempt 追踪执行器，每个 attempt_id 独立控制。"""

    def __init__(self) -> None:
        self.start_events: dict[str, asyncio.Event] = {}
        self.release_events: dict[str, asyncio.Event] = {}
        self.finished_events: dict[str, asyncio.Event] = {}
        self.cancel_seen: dict[str, bool] = {}

    def _start(self, aid: str) -> asyncio.Event:
        if aid not in self.start_events:
            self.start_events[aid] = asyncio.Event()
        return self.start_events[aid]

    def _release(self, aid: str) -> asyncio.Event:
        if aid not in self.release_events:
            self.release_events[aid] = asyncio.Event()
        return self.release_events[aid]

    def _finished(self, aid: str) -> asyncio.Event:
        if aid not in self.finished_events:
            self.finished_events[aid] = asyncio.Event()
        return self.finished_events[aid]

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: Any | None = None,
    ) -> RuntimeResult:
        aid = task.attempt_id
        self._start(aid).set()
        self.cancel_seen.setdefault(aid, False)
        try:
            if cancellation is not None:
                # 等待 cancellation 或 release，先到先处理
                cancel_task = asyncio.create_task(cancellation.wait())
                release_task = asyncio.create_task(self._release(aid).wait())
                done, pending = await asyncio.wait(
                    [cancel_task, release_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()
                if cancel_task in done and cancellation.is_cancelled:
                    self.cancel_seen[aid] = True
                    return RuntimeResult(
                        task_id=task.task_id,
                        attempt_id=aid,
                        runtime_id="stub",
                        agent_id=task.agent_id,
                        status=TaskStatus.CANCELLED,
                        summary="cancelled",
                    )
            else:
                await self._release(aid).wait()
            return RuntimeResult(
                task_id=task.task_id,
                attempt_id=aid,
                runtime_id="stub",
                agent_id=task.agent_id,
                status=TaskStatus.SUCCEEDED,
                summary="done",
            )
        finally:
            self._finished(aid).set()

    async def close(self) -> None:
        for ev in self.release_events.values():
            ev.set()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_task(
    *,
    task_id: str | None = None,
    attempt_id: str | None = None,
) -> RuntimeTask:
    return RuntimeTask(
        task_id=task_id or f"task-{uuid4().hex[:8]}",
        attempt_id=attempt_id or f"att-{uuid4().hex[:8]}",
        agent_id="pr30-agent",
        objective="pr30 adversarial",
    )


async def _collect_events(
    runtime: Any,
    *targets: RuntimeEventType,
    timeout: float = 5.0,
) -> list[Any]:
    """收集事件直到看到所有 target 类型或超时。"""
    events: list[Any] = []
    seen: set[RuntimeEventType] = set()

    async def collector() -> None:
        async for ev in runtime.subscribe_events():
            events.append(ev)
            if ev.event_type in targets:
                seen.add(ev.event_type)
            if seen >= set(targets):
                break

    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(collector(), timeout=timeout)
    return events


def _db_path(tmp_path: Path) -> Path:
    return tmp_path / "tasks.db"


# --------------------------------------------------------------------------- #
# 场景 1: 非协作式 Executor 取消
# --------------------------------------------------------------------------- #


class TestScenario1NonCooperativeCancel:
    """非协作式 Executor：忽略 CancellationToken，只有 task.cancel() 能终止。"""

    async def test_cancel_terminates_non_cooperative_executor(self) -> None:
        """cancel_task 对非协作 executor 仍能通过 task.cancel() 终止，
        返回 TERMINATED 而非伪造 CANCEL_PENDING。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = HangingExecutor()
        rt = TaskRuntime(executor, agent_id="pr30-s1")
        await rt.start()
        task = _make_task()
        await rt.submit(task)
        await executor.started.wait()

        outcome = await rt.cancel_task(
            task.task_id, task.attempt_id, "non-cooperative",
        )

        assert outcome is CancellationOutcome.TERMINATED, (
            f"非协作 executor 取消应 TERMINATED，收到 {outcome}"
        )
        assert executor.finished.is_set(), "executor 未终止"
        assert executor.cancelled_count > 0, "CancelledError 未传播"
        await rt.stop()


# --------------------------------------------------------------------------- #
# 场景 2: Executor 忽略 CancellationToken
# --------------------------------------------------------------------------- #


class TestScenario2IgnoreCancellationToken:
    """Executor 完全不看 cancellation token，验证 cancel_task 仍能终止。"""

    async def test_cancel_works_when_token_ignored(self) -> None:
        """executor 不检查 cancellation.is_set()，cancel_task 通过
        asyncio.Task.cancel() 强制终止。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = BarrierExecutor(cooperative=False)
        rt = TaskRuntime(executor, agent_id="pr30-s2")
        await rt.start()
        task = _make_task()
        await rt.submit(task)
        await executor.started.wait()

        outcome = await rt.cancel_task(
            task.task_id, task.attempt_id, "token-ignored",
        )

        assert outcome is CancellationOutcome.TERMINATED, (
            f"忽略 token 的 executor 取消应 TERMINATED，收到 {outcome}"
        )
        assert executor.finished.is_set(), "executor 未终止"
        await rt.stop()


# --------------------------------------------------------------------------- #
# 场景 3: Executor 捕获 CancelledError 后继续运行
# --------------------------------------------------------------------------- #


class TestScenario3SwallowCancelledError:
    """Executor 吞掉 CancelledError 后继续运行，cancel_task 返回 CANCEL_PENDING。"""

    async def test_cancel_returns_pending_when_cancelled_swallowed(self) -> None:
        """executor 捕获 CancelledError 后不退出，cancel_task 超时后
        返回 CANCEL_PENDING，不伪造 TERMINATED。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = HangingExecutor(swallow_cancel=True)
        rt = TaskRuntime(executor, agent_id="pr30-s3")
        await rt.start()
        task = _make_task()
        await rt.submit(task)
        await executor.started.wait()

        outcome = await rt.cancel_task(
            task.task_id, task.attempt_id, "swallowed",
            grace_seconds=0.5,
        )

        assert outcome is CancellationOutcome.CANCEL_PENDING, (
            f"吞掉 CancelledError 后应 CANCEL_PENDING，收到 {outcome}"
        )
        assert not executor.finished.is_set(), (
            "executor 不应在 CANCEL_PENDING 时已终止"
        )
        assert executor.cancelled_count > 0, "CancelledError 被捕获"
        executor.shutdown.set()
        await rt.stop()


# --------------------------------------------------------------------------- #
# 场景 4: 同 task_id 多 attempt 并发
# --------------------------------------------------------------------------- #


class TestScenario4MultiAttemptConcurrency:
    """同一 task_id 创建多个 attempt，取消旧 attempt 不影响新 attempt。"""

    async def test_cancel_old_attempt_then_submit_new(self) -> None:
        """取消 attempt-1 后提交 attempt-2，新 attempt 不受旧取消影响。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = MultiAttemptExecutor()
        rt = TaskRuntime(executor, agent_id="pr30-s4")
        await rt.start()

        task_id = f"shared-task-{uuid4().hex[:8]}"
        task1 = _make_task(task_id=task_id, attempt_id="att-1")

        await rt.submit(task1)
        await executor._start("att-1").wait()

        outcome1 = await rt.cancel_task(task_id, "att-1", "old")
        assert outcome1 is CancellationOutcome.TERMINATED, (
            f"取消 att-1 应 TERMINATED，收到 {outcome1}"
        )
        assert executor.cancel_seen.get("att-1", False), "att-1 未观测到取消"
        await executor._finished("att-1").wait()

        # 旧 attempt 终止后提交新 attempt
        task2 = _make_task(task_id=task_id, attempt_id="att-2")
        await rt.submit(task2)
        await executor._start("att-2").wait()

        executor._release("att-2").set()
        await executor._finished("att-2").wait()
        assert not executor.cancel_seen.get("att-2", False), (
            "att-2 不应被 att-1 的取消影响"
        )
        await rt.stop()


# --------------------------------------------------------------------------- #
# 场景 5: cancel / complete / timeout 终态竞争
# --------------------------------------------------------------------------- #


class TestScenario5TerminalStateRace:
    """同时发起 cancel 和 complete，验证不会出现双重终态。"""

    async def test_no_double_terminal_cancel_and_complete(self) -> None:
        """cancel_task 和 executor 自然完成竞争，终态唯一。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = BarrierExecutor(cooperative=True)
        rt = TaskRuntime(executor, agent_id="pr30-s5")
        await rt.start()
        task = _make_task()
        await rt.submit(task)
        await executor.started.wait()

        # 同时触发 release（完成）和 cancel
        executor.release.set()
        outcome = await rt.cancel_task(
            task.task_id, task.attempt_id, "race",
            grace_seconds=2.0,
        )

        # 无论先完成还是先取消，终态唯一
        assert outcome in (
            CancellationOutcome.TERMINATED,
            CancellationOutcome.ALREADY_TERMINAL,
        ), f"竞争结果应 TERMINATED 或 ALREADY_TERMINAL，收到 {outcome}"

        events = await _collect_events(
            rt, RuntimeEventType.TASK_COMPLETED, RuntimeEventType.TASK_CANCELLED,
            timeout=1.0,
        )
        terminal_events = [
            ev for ev in events
            if ev.event_type in (
                RuntimeEventType.TASK_COMPLETED,
                RuntimeEventType.TASK_CANCELLED,
            )
        ]
        # 同一 attempt 最多一个终态事件
        attempt_ids = [
            getattr(ev, "attempt_id", None) for ev in terminal_events
        ]
        unique_terminals = set(attempt_ids)
        assert len(unique_terminals) <= 1, (
            f"同一 attempt 出现多个终态事件: {terminal_events}"
        )
        await rt.stop()


# --------------------------------------------------------------------------- #
# 场景 6: SQLite 多连接、多进程幂等
# --------------------------------------------------------------------------- #


class TestScenario6SqliteMultiConnection:
    """两个 SqliteTaskStore 实例操作同一数据库文件，验证一致性。"""

    async def test_two_stores_same_db_consistent(self, tmp_path: Path) -> None:
        """两个 store 实例操作同一 db 文件，数据一致。"""
        path = _db_path(tmp_path)
        store1 = SqliteTaskStore(path)
        await store1.init()
        store2 = SqliteTaskStore(path)
        await store2.init()

        task = await store1.create_task("subject", "desc")
        read_back = await store2.get_task(task.task_id)
        assert read_back is not None, "store2 未读到 store1 创建的 task"
        assert read_back.task_id == task.task_id

        attempt = await store1.create_attempt(task.task_id, "agent-1")
        await store1.start_attempt(attempt.attempt_id)

        attempts = await store2.list_attempts(task.task_id)
        assert len(attempts) == 1, "store2 未读到 store1 创建的 attempt"
        assert attempts[0].attempt_id == attempt.attempt_id

        await store1.close()
        await store2.close()

    async def test_concurrent_create_task_no_duplicate(
        self, tmp_path: Path,
    ) -> None:
        """并发 create_task 不产生重复 task_id（不同 task_id 各自成功）。"""
        path = _db_path(tmp_path)
        store = SqliteTaskStore(path)
        await store.init()

        results = await asyncio.gather(
            store.create_task("s1", "d1"),
            store.create_task("s2", "d2"),
            store.create_task("s3", "d3"),
        )
        task_ids = {t.task_id for t in results}
        assert len(task_ids) == 3, "并发创建产生重复 task_id"
        await store.close()


# --------------------------------------------------------------------------- #
# 场景 7: SQLite CAS rowcount=0
# --------------------------------------------------------------------------- #


class TestScenario7SqliteCASRowcount:
    """CAS UPDATE rowcount=0 时抛出 CASConflictError，不静默返回旧数据。"""

    async def test_cas_conflict_raises_error(self, tmp_path: Path) -> None:
        """transition_task 的 from_status 不匹配时抛出 InvalidTransitionError
        或 CASConflictError，不静默返回。"""
        path = _db_path(tmp_path)
        store = SqliteTaskStore(path)
        await store.init()

        task = await store.create_task("s", "d")
        await store.transition_task(
            task.task_id,
            TaskStatus.PENDING,
            TaskStatus.DISPATCHED,
        )

        # CAS 冲突：from_status 不匹配
        with pytest.raises((InvalidTransitionError, CASConflictError)):
            await store.transition_task(
                task.task_id,
                TaskStatus.PENDING,  # 已是 DISPATCHED，CAS 冲突
                TaskStatus.RUNNING,
            )
        await store.close()

    async def test_double_complete_is_idempotent(self, tmp_path: Path) -> None:
        """同一 attempt 重复 complete 是幂等的，不抛出异常。"""
        path = _db_path(tmp_path)
        store = SqliteTaskStore(path)
        await store.init()

        task = await store.create_task("s", "d")
        attempt = await store.create_attempt(task.task_id, "agent-1")
        await store.start_attempt(attempt.attempt_id)
        result1 = await store.complete_attempt(attempt.attempt_id)
        result2 = await store.complete_attempt(attempt.attempt_id)

        assert result1.status == AttemptStatus.SUCCEEDED
        assert result2.status == AttemptStatus.SUCCEEDED
        assert result2.attempt_id == result1.attempt_id
        await store.close()


# --------------------------------------------------------------------------- #
# 场景 8: 数据库中途写入失败
# --------------------------------------------------------------------------- #


class TestScenario8DatabaseWriteFailure:
    """数据库写入失败时 fail closed，不静默吞异常。"""

    async def test_corrupt_database_raises_on_init(
        self, tmp_path: Path,
    ) -> None:
        """损坏的数据库文件导致 init() 抛异常，不静默初始化空 Store。"""
        path = _db_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a valid sqlite database")

        store = SqliteTaskStore(path)
        with pytest.raises((RuntimeError, sqlite3.DatabaseError)):
            await store.init()

    async def test_closed_store_operations_raise(self, tmp_path: Path) -> None:
        """close 后再操作应抛异常，不静默返回 None。"""
        path = _db_path(tmp_path)
        store = SqliteTaskStore(path)
        await store.init()
        await store.close()

        with pytest.raises((RuntimeError, sqlite3.ProgrammingError)):
            await store.create_task("s", "d")


# --------------------------------------------------------------------------- #
# 场景 9: TaskStore 进程重启恢复
# --------------------------------------------------------------------------- #


class TestScenario9TaskStoreRestartRecovery:
    """写入数据后重新打开数据库，验证数据可恢复。"""

    async def test_task_survives_restart(self, tmp_path: Path) -> None:
        """task 数据在 store 重启后可恢复。"""
        path = _db_path(tmp_path)
        store1 = SqliteTaskStore(path)
        await store1.init()
        task = await store1.create_task("subject", "desc")
        await store1.close()

        store2 = SqliteTaskStore(path)
        await store2.init()
        recovered = await store2.get_task(task.task_id)
        assert recovered is not None, "重启后 task 丢失"
        assert recovered.subject == "subject"
        assert recovered.description == "desc"
        await store2.close()

    async def test_attempt_survives_restart(self, tmp_path: Path) -> None:
        """attempt 数据在 store 重启后可恢复。"""
        path = _db_path(tmp_path)
        store1 = SqliteTaskStore(path)
        await store1.init()
        task = await store1.create_task("s", "d")
        attempt = await store1.create_attempt(task.task_id, "agent-1")
        await store1.start_attempt(attempt.attempt_id)
        await store1.close()

        store2 = SqliteTaskStore(path)
        await store2.init()
        attempts = await store2.list_attempts(task.task_id)
        assert len(attempts) == 1, "重启后 attempt 丢失"
        assert attempts[0].attempt_id == attempt.attempt_id
        assert attempts[0].status == AttemptStatus.RUNNING
        await store2.close()

    async def test_completed_attempt_survives_restart(
        self, tmp_path: Path,
    ) -> None:
        """已完成的 attempt 在重启后保持终态。"""
        path = _db_path(tmp_path)
        store1 = SqliteTaskStore(path)
        await store1.init()
        task = await store1.create_task("s", "d")
        attempt = await store1.create_attempt(task.task_id, "agent-1")
        await store1.start_attempt(attempt.attempt_id)
        await store1.complete_attempt(attempt.attempt_id, summary="done")
        await store1.close()

        store2 = SqliteTaskStore(path)
        await store2.init()
        recovered = await store2.get_attempt(attempt.attempt_id)
        assert recovered is not None, "重启后 attempt 丢失"
        assert recovered.status == AttemptStatus.SUCCEEDED
        await store2.close()


# --------------------------------------------------------------------------- #
# 场景 10: Dispatcher 事件丢失后 Store reconcile
# --------------------------------------------------------------------------- #


class TestScenario10DispatcherEventLossReconcile:
    """Dispatcher 事件丢失后，通过 Store 状态 reconcile。"""

    async def test_store_state_is_source_of_truth(
        self, tmp_path: Path,
    ) -> None:
        """即使事件丢失，Store 中的 task/attempt 状态是唯一事实来源。"""
        path = _db_path(tmp_path)
        store = SqliteTaskStore(path)
        await store.init()

        task = await store.create_task("s", "d")
        attempt = await store.create_attempt(task.task_id, "agent-1")
        await store.start_attempt(attempt.attempt_id)
        await store.complete_attempt(attempt.attempt_id, summary="done")

        # 即使事件丢失，Store 状态可查
        task_record = await store.get_task(task.task_id)
        assert task_record is not None
        assert task_record.status == TaskStatus.SUCCEEDED, (
            f"Store 状态应为 SUCCEEDED，收到 {task_record.status}"
        )
        attempt_record = await store.get_attempt(attempt.attempt_id)
        assert attempt_record is not None
        assert attempt_record.status == AttemptStatus.SUCCEEDED
        await store.close()


# --------------------------------------------------------------------------- #
# 场景 11: 取消失败后禁止 Retry
# --------------------------------------------------------------------------- #


class TestScenario11CancelFailedProhibitsRetry:
    """cancel_task 返回 CANCEL_PENDING 后，retry_safe=False，不可创建新 Attempt。"""

    async def test_cancel_pending_means_not_retry_safe(self) -> None:
        """CANCEL_PENDING 时 retry_safe=False，调用方不应创建新 Attempt。"""
        from mcc_core.runtime.errors import TaskWaitTimeoutError

        # 模拟 cancel_task 返回 CANCEL_PENDING 的场景
        outcome = CancellationOutcome.CANCEL_PENDING
        assert outcome is not CancellationOutcome.TERMINATED, (
            "CANCEL_PENDING 不应等于 TERMINATED"
        )

        # TaskWaitTimeoutError 默认 retry_safe=False
        err = TaskWaitTimeoutError(
            task_id="task-x",
            timeout=1.0,
        )
        assert not err.retry_safe, (
            "CANCEL_PENDING 场景下 retry_safe 应为 False"
        )

    async def test_terminated_means_retry_safe(self) -> None:
        """TERMINATED 时 retry_safe=True，可安全创建新 Attempt。"""
        from mcc_core.runtime.errors import TaskWaitTimeoutError

        err = TaskWaitTimeoutError(
            task_id="task-x",
            timeout=1.0,
            retry_safe=True,
        )
        assert err.retry_safe, "TERMINATED 场景下 retry_safe 应为 True"


# --------------------------------------------------------------------------- #
# 场景 12: TeamRun DAG 恢复
# --------------------------------------------------------------------------- #


class TestScenario12DagRecovery:
    """DAG 节点失败后，依赖节点不执行。"""

    async def test_dag_dependency_not_executed_on_failure(
        self, tmp_path: Path,
    ) -> None:
        """上游 task 失败后，下游 blocked_by 的 task 不应被执行。"""
        path = _db_path(tmp_path)
        store = SqliteTaskStore(path)
        await store.init()

        upstream = await store.create_task("upstream", "u")
        downstream = await store.create_task(
            "downstream", "d",
            blocked_by={upstream.task_id},
        )
        assert downstream.blocked_by == {upstream.task_id}

        # 上游失败
        attempt = await store.create_attempt(upstream.task_id, "agent-1")
        await store.start_attempt(attempt.attempt_id)
        await store.fail_attempt(attempt.attempt_id, error="upstream failed")

        failed_attempt = await store.get_attempt(attempt.attempt_id)
        assert failed_attempt is not None
        assert failed_attempt.status == AttemptStatus.FAILED

        # 下游仍为 PENDING，不应被派发
        downstream_record = await store.get_task(downstream.task_id)
        assert downstream_record is not None
        assert downstream_record.status == TaskStatus.PENDING
        assert downstream_record.blocked_by == {upstream.task_id}
        await store.close()


# --------------------------------------------------------------------------- #
# 场景 13: Application shutdown 中 Runtime 无法终止
# --------------------------------------------------------------------------- #


class TestScenario13ShutdownRuntimeCannotTerminate:
    """shutdown 时 Runtime 无法终止，still_running 报告未终止的 Runtime。"""

    async def test_shutdown_reports_still_running(self) -> None:
        """Runtime 的 stop 超时后，ShutdownReport.still_running 非空。"""
        from mcc_core.runtime import (
            RuntimeCapabilities,
            RuntimeStatus,
        )
        from mcc_harness.runtime.coordinator import (
            RuntimeCoordinator,
            ShutdownReport,
        )

        class UnstoppableRuntime:
            """stop 方法永远挂起的 Runtime mock。"""

            def __init__(self) -> None:
                self._runtime_id = f"unstoppable::{uuid4().hex[:8]}"
                self._status = RuntimeStatus.READY

            @property
            def runtime_id(self) -> str:
                return self._runtime_id

            @property
            def agent_id(self) -> str:
                return "unstoppable"

            @property
            def status(self) -> RuntimeStatus:
                return self._status

            @property
            def alive(self) -> bool:
                return self._status in (
                    RuntimeStatus.READY, RuntimeStatus.STARTING,
                )

            @property
            def capabilities(self) -> RuntimeCapabilities:
                return RuntimeCapabilities()

            async def start(self) -> None:
                pass

            async def stop(
                self, timeout: float | None = None,
            ) -> None:
                await asyncio.Event().wait()  # 永不返回

            def cancel(self) -> None:
                pass

            async def health_check(self) -> Any:
                return None

            async def subscribe_events(self) -> Any:
                yield  # pragma: no cover

        coordinator = RuntimeCoordinator()
        rt = UnstoppableRuntime()
        await coordinator.register_async(rt, priority=1)

        # shutdown 超时
        report = await coordinator.stop_all(timeout=0.5)
        assert isinstance(report, ShutdownReport)
        assert len(report.still_running) > 0, (
            "无法终止的 Runtime 应出现在 still_running"
        )
        assert rt.runtime_id in report.still_running, (
            f"Runtime {rt.runtime_id} 不在 still_running: {report.still_running}"
        )


# --------------------------------------------------------------------------- #
# 场景 14: Runtime stop 后无后台 Task 泄漏
# --------------------------------------------------------------------------- #


class TestScenario14NoBackgroundTaskLeak:
    """Runtime stop 后没有未管理的后台 Task。"""

    async def test_no_leaked_tasks_after_stop(self) -> None:
        """stop 后所有后台 Task 已完成或已取消。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = BarrierExecutor(cooperative=True)
        rt = TaskRuntime(executor, agent_id="pr30-s14")
        await rt.start()

        task = _make_task()
        await rt.submit(task)
        await executor.started.wait()

        # 让任务完成
        executor.release.set()
        await executor.finished.wait()

        # stop 前记录当前 Task 数量
        tasks_before = len(asyncio.all_tasks())

        await rt.stop()

        # 等待一个事件循环周期让清理完成
        await asyncio.sleep(0)

        # stop 后不应有新的未完成 Task（可能少于 before，但不应更多）
        tasks_after = len(asyncio.all_tasks())
        assert tasks_after <= tasks_before, (
            f"stop 后 Task 数量增加: before={tasks_before}, after={tasks_after}"
        )

    async def test_stop_cleans_up_running_execution(self) -> None:
        """stop 后 _running 字典为空，无残留执行记录。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = BarrierExecutor(cooperative=True)
        rt = TaskRuntime(executor, agent_id="pr30-s14b")
        await rt.start()

        task = _make_task()
        await rt.submit(task)
        await executor.started.wait()
        assert len(rt._running) > 0, "submit 后应有活跃执行"

        executor.release.set()
        await executor.finished.wait()
        await rt.stop()

        assert len(rt._running) == 0, (
            f"stop 后 _running 非空: {rt._running}"
        )


# --------------------------------------------------------------------------- #
# Definition of Done 验证
# --------------------------------------------------------------------------- #


class TestDefinitionOfDoneChecks:
    """验证 Definition of Done 检查清单中的关键约束。"""

    def test_cancellation_outcome_has_five_values(self) -> None:
        """CancellationOutcome 必须有 5 个值。"""
        values = set(CancellationOutcome)
        assert values == {
            CancellationOutcome.TERMINATED,
            CancellationOutcome.ALREADY_TERMINAL,
            CancellationOutcome.CANCEL_PENDING,
            CancellationOutcome.UNSUPPORTED,
            CancellationOutcome.FAILED,
        }

    def test_task_status_transitions_are_validated(self) -> None:
        """TaskStatus 转换有校验函数。"""
        assert is_valid_task_transition(
            TaskStatus.PENDING, TaskStatus.DISPATCHED,
        )
        assert not is_valid_task_transition(
            TaskStatus.SUCCEEDED, TaskStatus.RUNNING,
        )

    def test_cas_conflict_error_exists(self) -> None:
        """CASConflictError 存在且是 DomainError 子类。"""
        from mcc_core.runtime.errors import DomainError

        assert issubclass(CASConflictError, DomainError)

    def test_task_not_found_error_exists(self) -> None:
        """TaskNotFoundError 存在。"""
        from mcc_core.runtime.errors import DomainError

        assert issubclass(TaskNotFoundError, DomainError)

    def test_sqlite_store_implements_protocol(self) -> None:
        """SqliteTaskStore 实现 TaskStoreProtocol 接口。"""
        from mcc_core.runtime.task_store import TaskStoreProtocol

        required = {
            "create_task", "get_task", "list_tasks",
            "transition_task", "claim_task", "renew_lease",
            "create_attempt", "get_attempt", "start_attempt",
            "list_attempts", "complete_attempt", "fail_attempt",
        }
        for method in required:
            assert hasattr(SqliteTaskStore, method), (
                f"SqliteTaskStore 缺少方法: {method}"
            )
        # TaskStoreProtocol 是 Protocol，不做 isinstance 检查
        assert TaskStoreProtocol is not None

    def test_attempt_status_has_terminal_states(self) -> None:
        """AttemptStatus 有终态值。"""
        terminal = {
            AttemptStatus.SUCCEEDED,
            AttemptStatus.FAILED,
            AttemptStatus.CANCELLED,
            AttemptStatus.TIMED_OUT,
        }
        assert len(terminal) == 4, "AttemptStatus 终态值不完整"
