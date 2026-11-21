"""PR-18: PersistentRuntime 真实 Worker Task 取消（P0-01）。

验证硬性约束：
- Future.cancel() 不等于真实执行取消。
- cancel_task 取消真实 worker_task，而非只取消 Queue Future。
- TASK_CANCELLED 只在真实执行终止后发布。
- CANCEL_PENDING 时不伪造 TASK_CANCELLED。
- 取消旧 attempt 不影响新 attempt。
- 终态后清理 registry。
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any
from uuid import uuid4

import pytest
from mcc_core.runtime import RuntimeEventType, TaskStatus
from mcc_core.runtime.result import RuntimeResult
from mcc_core.runtime.task import RuntimeTask
from mcc_harness.execution.cancellation import CancellationToken
from mcc_harness.runtime.execution_registry import CancellationOutcome

# --------------------------------------------------------------------------- #
# Stub Executors
# --------------------------------------------------------------------------- #


class NonCooperativeExecutor:
    """忽略 CancellationToken，只有 CancelledError 能终止。"""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finished = asyncio.Event()
        self.cancelled_by_task = False

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: Any | None = None,
    ) -> RuntimeResult:
        self.started.set()
        try:
            await asyncio.sleep(100)
            return RuntimeResult(
                task_id=task.task_id,
                attempt_id=task.attempt_id,
                runtime_id="stub",
                agent_id=task.agent_id,
                status=TaskStatus.SUCCEEDED,
                summary="done",
            )
        except asyncio.CancelledError:
            self.cancelled_by_task = True
            raise
        finally:
            self.finished.set()

    async def close(self) -> None:
        pass


class StubbornExecutor:
    """吞掉 CancelledError，永远不主动退出。"""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.shutdown = asyncio.Event()
        self.finished = asyncio.Event()

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: Any | None = None,
    ) -> RuntimeResult:
        self.started.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(100)
        await self.shutdown.wait()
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


class CooperativeExecutor:
    """响应 CancellationToken 协作退出。"""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finished = asyncio.Event()
        self.cancel_seen = False

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: Any | None = None,
    ) -> RuntimeResult:
        self.started.set()
        try:
            if cancellation is not None:
                await cancellation.wait()
                self.cancel_seen = True
                return RuntimeResult(
                    task_id=task.task_id,
                    attempt_id=task.attempt_id,
                    runtime_id="stub",
                    agent_id=task.agent_id,
                    status=TaskStatus.CANCELLED,
                    summary="cancelled",
                )
            await asyncio.sleep(100)
            return RuntimeResult(
                task_id=task.task_id,
                attempt_id=task.attempt_id,
                runtime_id="stub",
                agent_id=task.agent_id,
                status=TaskStatus.SUCCEEDED,
                summary="done",
            )
        finally:
            self.finished.set()

    async def close(self) -> None:
        pass


class MultiAttemptNonCooperativeExecutor:
    """多 attempt 非协作执行器，每个 attempt 独立跟踪。"""

    def __init__(self) -> None:
        self._start_events: dict[str, asyncio.Event] = {}
        self.finished: dict[str, asyncio.Event] = {}
        self.cancelled_by_task: dict[str, bool] = {}

    def _get_start_event(self, aid: str) -> asyncio.Event:
        if aid not in self._start_events:
            self._start_events[aid] = asyncio.Event()
        return self._start_events[aid]

    async def wait_for_start(self, aid: str) -> None:
        await self._get_start_event(aid).wait()

    def _get_finished_event(self, aid: str) -> asyncio.Event:
        if aid not in self.finished:
            self.finished[aid] = asyncio.Event()
        return self.finished[aid]

    async def wait_for_finished(self, aid: str) -> None:
        await self._get_finished_event(aid).wait()

    def is_finished(self, aid: str) -> bool:
        return self.finished.get(aid, asyncio.Event()).is_set()

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: Any | None = None,
    ) -> RuntimeResult:
        aid = task.attempt_id
        self._get_start_event(aid).set()
        self.finished.setdefault(aid, asyncio.Event())
        self.cancelled_by_task.setdefault(aid, False)
        try:
            await asyncio.sleep(100)
            return RuntimeResult(
                task_id=task.task_id,
                attempt_id=task.attempt_id,
                runtime_id="stub",
                agent_id=task.agent_id,
                status=TaskStatus.SUCCEEDED,
                summary="done",
            )
        except asyncio.CancelledError:
            self.cancelled_by_task[aid] = True
            raise
        finally:
            self.finished[aid].set()

    async def close(self) -> None:
        pass


class QuickExecutor:
    """立即成功完成的执行器。"""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finished = asyncio.Event()

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: Any | None = None,
    ) -> RuntimeResult:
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


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_task(*, timeout_seconds: float | None = None) -> RuntimeTask:
    return RuntimeTask(
        task_id=f"task-{uuid4().hex[:8]}",
        attempt_id=f"att-{uuid4().hex[:8]}",
        agent_id="test-agent",
        objective="pr18 real cancel",
        timeout_seconds=timeout_seconds,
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


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


class TestPR18RealWorkerTaskCancel:
    """PR-18: PersistentRuntime 取消真实 Worker Task。"""

    async def test_cancel_stops_non_cooperative_executor(self) -> None:
        """非协作 executor 忽略 token，cancel_task 仍能终止真实执行。"""
        from mcc_harness.runtime.persistent import PersistentRuntimeV2

        executor = NonCooperativeExecutor()
        rt = PersistentRuntimeV2(executor, agent_id="pr18-non-coop")
        await rt.start()
        task = _make_task()
        await rt.submit(task)
        await executor.started.wait()

        await rt.cancel_task(task.task_id, task.attempt_id, "force cancel")

        await asyncio.wait_for(executor.finished.wait(), timeout=3.0)
        assert executor.cancelled_by_task, "真实执行未收到 CancelledError"
        await rt.stop()

    async def test_cancel_returns_terminated_for_cooperative(self) -> None:
        """协作 executor 取消返回 TERMINATED。"""
        from mcc_harness.runtime.persistent import PersistentRuntimeV2

        executor = CooperativeExecutor()
        rt = PersistentRuntimeV2(executor, agent_id="pr18-coop")
        await rt.start()
        task = _make_task()
        await rt.submit(task)
        await executor.started.wait()

        outcome = await rt.cancel_task(task.task_id, task.attempt_id, "coop cancel")

        assert outcome is CancellationOutcome.TERMINATED
        assert executor.cancel_seen
        await rt.stop()

    async def test_cancel_returns_cancel_pending_for_stubborn(self) -> None:
        """吞掉 CancelledError 的 executor 返回 CANCEL_PENDING，不发 TASK_CANCELLED。"""
        from mcc_harness.runtime.persistent import PersistentRuntimeV2

        executor = StubbornExecutor()
        rt = PersistentRuntimeV2(executor, agent_id="pr18-stubborn")
        await rt.start()
        task = _make_task()

        collect_task = asyncio.create_task(
            _collect_events(rt, RuntimeEventType.TASK_CANCELLED, timeout=2.0),
        )
        await asyncio.sleep(0.05)
        await rt.submit(task)
        await executor.started.wait()

        outcome = await rt.cancel_task(
            task.task_id,
            task.attempt_id,
            "stubborn",
            grace_seconds=0.1,
        )

        assert outcome is CancellationOutcome.CANCEL_PENDING
        events = await collect_task
        types = [ev.event_type for ev in events]
        assert RuntimeEventType.TASK_CANCELLED not in types, (
            f"CANCEL_PENDING 不应发 TASK_CANCELLED，收到: {types}"
        )

        # 确定性清理
        executor.shutdown.set()
        await rt.stop(timeout=5.0)

    async def test_cancelled_worker_cannot_emit_late_completed(self) -> None:
        """取消后不会出现 TASK_COMPLETED 事件。"""
        from mcc_harness.runtime.persistent import PersistentRuntimeV2

        executor = NonCooperativeExecutor()
        rt = PersistentRuntimeV2(executor, agent_id="pr18-no-late-complete")
        await rt.start()
        task = _make_task()

        events: list[Any] = []

        async def collector() -> None:
            async for ev in rt.subscribe_events():
                events.append(ev)

        collect_task = asyncio.create_task(collector())
        await asyncio.sleep(0.05)
        await rt.submit(task)
        await executor.started.wait()

        await rt.cancel_task(task.task_id, task.attempt_id, "no late complete")

        # 等待真实执行终止
        await asyncio.wait_for(executor.finished.wait(), timeout=3.0)
        # 让事件传播
        await asyncio.sleep(0.05)

        types = [ev.event_type for ev in events]
        assert RuntimeEventType.TASK_CANCELLED in types, (
            f"应收到 TASK_CANCELLED，收到: {types}"
        )
        assert RuntimeEventType.TASK_COMPLETED not in types, (
            f"取消后不应出现 TASK_COMPLETED，收到: {types}"
        )

        collect_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await collect_task
        await rt.stop()

    async def test_cancel_old_attempt_does_not_cancel_new(self) -> None:
        """取消旧 attempt 不影响新 attempt 的真实执行。"""
        from mcc_harness.runtime.persistent import PersistentRuntimeV2

        executor = MultiAttemptNonCooperativeExecutor()
        rt = PersistentRuntimeV2(
            executor,
            max_concurrency=2,
            agent_id="pr18-isolation",
        )
        await rt.start()
        task1 = _make_task()
        task2 = _make_task()
        await rt.submit(task1)
        await executor.wait_for_start(task1.attempt_id)
        await rt.submit(task2)
        await executor.wait_for_start(task2.attempt_id)

        # 取消旧 attempt
        await rt.cancel_task(task1.task_id, task1.attempt_id, "cancel old")
        await asyncio.wait_for(
            executor.wait_for_finished(task1.attempt_id),
            timeout=3.0,
        )
        assert executor.cancelled_by_task[task1.attempt_id], "旧 attempt 未终止"

        # 新 attempt 仍在运行
        assert not executor.is_finished(task2.attempt_id), (
            "新 attempt 被旧 attempt 取消影响"
        )

        # 清理新 attempt
        await rt.cancel_task(task2.task_id, task2.attempt_id, "cancel new")
        await asyncio.wait_for(
            executor.wait_for_finished(task2.attempt_id),
            timeout=3.0,
        )
        assert executor.cancelled_by_task[task2.attempt_id]
        await rt.stop()

    async def test_registry_removed_after_terminal(self) -> None:
        """执行自然完成后 registry 应清理该 attempt。"""
        from mcc_harness.runtime.persistent import PersistentRuntimeV2

        executor = QuickExecutor()
        rt = PersistentRuntimeV2(executor, agent_id="pr18-cleanup")
        await rt.start()
        task = _make_task()

        collect_task = asyncio.create_task(
            _collect_events(rt, RuntimeEventType.TASK_COMPLETED, timeout=3.0),
        )
        await asyncio.sleep(0.05)
        await rt.submit(task)
        await collect_task

        # 执行完成后 registry 应已清理
        registry = rt._worker_pool._registry
        assert task.attempt_id not in registry.attempts, (
            "终态后 registry 未清理"
        )
        await rt.stop()

    async def test_cancel_already_terminal_returns_already_terminal(self) -> None:
        """对已完成的 attempt 取消返回 ALREADY_TERMINAL。"""
        from mcc_harness.runtime.persistent import PersistentRuntimeV2

        executor = QuickExecutor()
        rt = PersistentRuntimeV2(executor, agent_id="pr18-already-terminal")
        await rt.start()
        task = _make_task()

        collect_task = asyncio.create_task(
            _collect_events(rt, RuntimeEventType.TASK_COMPLETED, timeout=3.0),
        )
        await asyncio.sleep(0.05)
        await rt.submit(task)
        await collect_task

        outcome = await rt.cancel_task(task.task_id, task.attempt_id, "late")
        assert outcome is CancellationOutcome.ALREADY_TERMINAL
        await rt.stop()
