"""PR-19: TaskRuntime 取消竞态与终态事件修复（P0-03）。

验证硬性约束：
- submit 返回时 token 已登记，立即 cancel_task 不会错过 token。
- cancel_task 等待超时后不伪造 TASK_CANCELLED，返回 CANCEL_PENDING。
- 同一 Attempt 不会先 TASK_COMPLETED 后 TASK_CANCELLED（无双重终态）。
- cancel_task 按 attempt_id 索引，不以 task_id 为键。
- cancel_task 返回 CancellationOutcome。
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


class CooperativeCancelExecutor:
    """协作执行器：等待 cancellation 信号后返回 CANCELLED。"""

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


class NonCooperativeExecutor:
    """非协作执行器：忽略 cancellation，吞掉 CancelledError。"""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finished = asyncio.Event()
        self.cancelled = False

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
            self.cancelled = True
            raise
        finally:
            self.finished.set()

    async def close(self) -> None:
        pass


class StubbornExecutor:
    """顽固执行器：忽略 cancellation，吞掉 CancelledError 后继续运行。"""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finished = asyncio.Event()
        self.shutdown = asyncio.Event()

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
            # 吞掉 CancelledError，继续运行直到 shutdown
            await self.shutdown.wait()
            return RuntimeResult(
                task_id=task.task_id,
                attempt_id=task.attempt_id,
                runtime_id="stub",
                agent_id=task.agent_id,
                status=TaskStatus.SUCCEEDED,
                summary="survived cancel",
            )
        finally:
            self.finished.set()

    async def close(self) -> None:
        self.shutdown.set()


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


class AttemptTrackingExecutor:
    """追踪哪个 attempt_id 的 cancellation 被触发的执行器。"""

    def __init__(self) -> None:
        self.started: dict[str, asyncio.Event] = {}
        self.finished: dict[str, asyncio.Event] = {}
        self.cancel_seen: dict[str, bool] = {}

    def _get_start_event(self, aid: str) -> asyncio.Event:
        if aid not in self.started:
            self.started[aid] = asyncio.Event()
        return self.started[aid]

    async def wait_for_start(self, aid: str) -> None:
        await self._get_start_event(aid).wait()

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
        self.cancel_seen.setdefault(aid, False)
        try:
            if cancellation is not None:
                await cancellation.wait()
                self.cancel_seen[aid] = True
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
            self.finished[aid].set()

    async def close(self) -> None:
        pass


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_task() -> RuntimeTask:
    return RuntimeTask(
        task_id=f"task-{uuid4().hex[:8]}",
        attempt_id=f"att-{uuid4().hex[:8]}",
        agent_id="test-agent",
        objective="pr19 cancel race",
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


class TestPR19TaskRuntimeCancelRace:
    """PR-19: TaskRuntime 取消竞态与终态事件修复。"""

    async def test_cancel_immediately_after_submit(self) -> None:
        """submit 返回后立即 cancel_task，token 已登记，取消成功。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = CooperativeCancelExecutor()
        rt = TaskRuntime(executor, agent_id="pr19-immediate")
        await rt.start()
        task = _make_task()
        await rt.submit(task)

        # 不等 executor.started，立即取消
        outcome = await rt.cancel_task(
            task.task_id, task.attempt_id, "immediate",
        )

        assert outcome is CancellationOutcome.TERMINATED, (
            f"立即取消应 TERMINATED，收到 {outcome}"
        )
        assert executor.cancel_seen, "executor 未观测到 cancellation"
        assert executor.finished.is_set(), "executor 未终止"
        await rt.stop()

    async def test_cancel_before_execute_coroutine_starts(self) -> None:
        """cancel_task 在 _execute 协程获得事件循环前调用，仍能取消。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = CooperativeCancelExecutor()
        rt = TaskRuntime(executor, agent_id="pr19-before-start")
        await rt.start()
        task = _make_task()

        # submit 创建 bg_task 但不让出事件循环前取消
        await rt.submit(task)
        # _execute 尚未运行（没有 await 让出），立即取消
        outcome = await rt.cancel_task(
            task.task_id, task.attempt_id, "before start",
        )

        assert outcome in (
            CancellationOutcome.TERMINATED,
            CancellationOutcome.ALREADY_TERMINAL,
        ), f"取消应成功，收到 {outcome}"
        assert executor.cancel_seen, "executor 未观测到 cancellation"
        await rt.stop()

    async def test_cancel_timeout_does_not_emit_cancelled(self) -> None:
        """顽固 executor 超时后返回 CANCEL_PENDING，不发 TASK_CANCELLED。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = StubbornExecutor()
        rt = TaskRuntime(executor, agent_id="pr19-timeout")
        await rt.start()
        task = _make_task()
        await rt.submit(task)
        await executor.started.wait()

        events: list[Any] = []

        async def collector() -> None:
            async for ev in rt.subscribe_events():
                events.append(ev)

        collect_task = asyncio.create_task(collector())
        await asyncio.sleep(0.05)

        outcome = await rt.cancel_task(
            task.task_id, task.attempt_id, "timeout",
            grace_seconds=0.1,
        )

        assert outcome is CancellationOutcome.CANCEL_PENDING, (
            f"顽固 executor 应 CANCEL_PENDING，收到 {outcome}"
        )

        # 等待事件传播
        await asyncio.sleep(0.05)
        types = [ev.event_type for ev in events]
        assert RuntimeEventType.TASK_CANCELLED not in types, (
            f"CANCEL_PENDING 不应发 TASK_CANCELLED，收到: {types}"
        )

        # 确定性清理：唤醒顽固 executor 后停止
        executor.shutdown.set()
        collect_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await collect_task
        await rt.stop()

    async def test_no_completed_and_cancelled_double_terminal(self) -> None:
        """任务自然完成后 cancel_task 不产生双重终态事件。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = QuickExecutor()
        rt = TaskRuntime(executor, agent_id="pr19-no-double")
        await rt.start()
        task = _make_task()

        events: list[Any] = []

        async def collector() -> None:
            async for ev in rt.subscribe_events():
                events.append(ev)

        collect_task = asyncio.create_task(collector())
        await asyncio.sleep(0.05)
        await rt.submit(task)

        # 等待任务完成
        await executor.finished.wait()
        await asyncio.sleep(0.05)

        # 任务已完成后取消
        outcome = await rt.cancel_task(
            task.task_id, task.attempt_id, "after complete",
        )

        assert outcome is CancellationOutcome.ALREADY_TERMINAL, (
            f"已完成应 ALREADY_TERMINAL，收到 {outcome}"
        )

        await asyncio.sleep(0.05)
        types = [ev.event_type for ev in events]
        assert types.count(RuntimeEventType.TASK_COMPLETED) == 1, (
            f"应只有一个 TASK_COMPLETED，收到: {types}"
        )
        assert RuntimeEventType.TASK_CANCELLED not in types, (
            f"已完成后取消不应发 TASK_CANCELLED，收到: {types}"
        )

        collect_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await collect_task
        await rt.stop()

    async def test_cancel_uses_attempt_id(self) -> None:
        """cancel_task 按 attempt_id 索引取消，不以 task_id 为键。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = AttemptTrackingExecutor()
        rt = TaskRuntime(executor, agent_id="pr19-attempt-id")
        await rt.start()
        task = _make_task()
        await rt.submit(task)
        await executor.wait_for_start(task.attempt_id)

        outcome = await rt.cancel_task(
            task.task_id, task.attempt_id, "by attempt_id",
        )

        assert outcome is CancellationOutcome.TERMINATED, (
            f"按 attempt_id 取消应 TERMINATED，收到 {outcome}"
        )
        assert executor.cancel_seen[task.attempt_id], (
            "对应 attempt 的 cancellation 未被触发"
        )
        await rt.stop()

    async def test_cancel_returns_cancellation_outcome(self) -> None:
        """cancel_task 返回 CancellationOutcome 而非 None。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = CooperativeCancelExecutor()
        rt = TaskRuntime(executor, agent_id="pr19-outcome")
        await rt.start()
        task = _make_task()
        await rt.submit(task)

        outcome = await rt.cancel_task(task.task_id, task.attempt_id, "outcome")

        assert isinstance(outcome, CancellationOutcome), (
            f"应返回 CancellationOutcome，收到 {type(outcome)}"
        )
        await rt.stop()

    async def test_cancel_emits_task_cancelled_for_cooperative(self) -> None:
        """协作 executor 取消后发 TASK_CANCELLED 事件。"""
        from mcc_harness.runtime.task_runtime import TaskRuntime

        executor = CooperativeCancelExecutor()
        rt = TaskRuntime(executor, agent_id="pr19-emit")
        await rt.start()
        task = _make_task()

        collect_task = asyncio.create_task(
            _collect_events(rt, RuntimeEventType.TASK_CANCELLED, timeout=5.0),
        )
        await asyncio.sleep(0.05)
        await rt.submit(task)
        await executor.started.wait()

        outcome = await rt.cancel_task(
            task.task_id, task.attempt_id, "emit test",
        )
        events = await collect_task

        assert outcome is CancellationOutcome.TERMINATED
        types = [ev.event_type for ev in events]
        assert RuntimeEventType.TASK_CANCELLED in types, (
            f"协作取消应发 TASK_CANCELLED，收到: {types}"
        )
        # 不应有双重 TASK_CANCELLED
        assert types.count(RuntimeEventType.TASK_CANCELLED) == 1, (
            f"不应双重 TASK_CANCELLED，收到: {types}"
        )
        await rt.stop()
