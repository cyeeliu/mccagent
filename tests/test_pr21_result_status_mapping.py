"""PR-21: RuntimeResult → AttemptStatus 统一映射。

验证 RuntimeResult.status 被正确映射到 AttemptStatus：
- SUCCEEDED → SUCCEEDED (complete_attempt)
- FAILED → FAILED (fail_attempt)
- CANCELLED → CANCELLED (fail_attempt with status=CANCELLED)
- TIMED_OUT → TIMED_OUT (fail_attempt with status=TIMED_OUT)

P1-07 修复前：所有非成功状态都被写成 FAILED。
"""

from __future__ import annotations

import asyncio

import pytest
from mcc_core.runtime import (
    AttemptStatus,
    InMemoryTaskStore,
    RuntimeTask,
    TaskStatus,
    TokenUsage,
)
from mcc_core.runtime.result import RuntimeResult
from mcc_harness import RuntimeCoordinator, TaskDispatcher

# -- 桩 Executor：可配置返回不同 TaskStatus --


class _StatusExecutor:
    """AgentExecutor 桩：返回指定 TaskStatus 的 RuntimeResult。"""

    def __init__(self, status: TaskStatus, *, delay: float = 0.01) -> None:
        self._status = status
        self._delay = delay
        self._closed = False

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: object | None = None,
        cancellation: object | None = None,
    ) -> RuntimeResult:
        await asyncio.sleep(self._delay)
        return RuntimeResult(
            task_id=task.task_id,
            attempt_id=task.attempt_id,
            runtime_id="stub",
            agent_id=task.agent_id,
            status=self._status,
            summary=f"result: {self._status.value}",
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )

    async def close(self) -> None:
        self._closed = True


# -- 映射表测试 --


class TestResultStatusToAttemptStatusMapping:
    """RESULT_STATUS_TO_ATTEMPT_STATUS 映射表完整性。"""

    def test_mapping_exists(self) -> None:
        from mcc_core.runtime.persist import RESULT_STATUS_TO_ATTEMPT_STATUS

        assert RESULT_STATUS_TO_ATTEMPT_STATUS is not None

    def test_succeeded_maps_to_succeeded(self) -> None:
        from mcc_core.runtime.persist import RESULT_STATUS_TO_ATTEMPT_STATUS

        assert (
            RESULT_STATUS_TO_ATTEMPT_STATUS[TaskStatus.SUCCEEDED]
            is AttemptStatus.SUCCEEDED
        )

    def test_failed_maps_to_failed(self) -> None:
        from mcc_core.runtime.persist import RESULT_STATUS_TO_ATTEMPT_STATUS

        assert (
            RESULT_STATUS_TO_ATTEMPT_STATUS[TaskStatus.FAILED]
            is AttemptStatus.FAILED
        )

    def test_cancelled_maps_to_cancelled(self) -> None:
        from mcc_core.runtime.persist import RESULT_STATUS_TO_ATTEMPT_STATUS

        assert (
            RESULT_STATUS_TO_ATTEMPT_STATUS[TaskStatus.CANCELLED]
            is AttemptStatus.CANCELLED
        )

    def test_timed_out_maps_to_timed_out(self) -> None:
        from mcc_core.runtime.persist import RESULT_STATUS_TO_ATTEMPT_STATUS

        assert (
            RESULT_STATUS_TO_ATTEMPT_STATUS[TaskStatus.TIMED_OUT]
            is AttemptStatus.TIMED_OUT
        )

    def test_mapping_covers_all_terminal_statuses(self) -> None:
        from mcc_core.runtime.persist import RESULT_STATUS_TO_ATTEMPT_STATUS

        terminal_statuses = {
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
            TaskStatus.TIMED_OUT,
        }
        assert terminal_statuses.issubset(RESULT_STATUS_TO_ATTEMPT_STATUS.keys())


# -- persist_runtime_result 函数测试 --


class TestPersistRuntimeResult:
    """persist_runtime_result() 直接测试。"""

    @pytest.mark.parametrize(
        "task_status, expected_attempt_status",
        [
            (TaskStatus.SUCCEEDED, AttemptStatus.SUCCEEDED),
            (TaskStatus.FAILED, AttemptStatus.FAILED),
            (TaskStatus.CANCELLED, AttemptStatus.CANCELLED),
            (TaskStatus.TIMED_OUT, AttemptStatus.TIMED_OUT),
        ],
        ids=["succeeded", "failed", "cancelled", "timed_out"],
    )
    async def test_persist_maps_status_correctly(
        self,
        task_status: TaskStatus,
        expected_attempt_status: AttemptStatus,
    ) -> None:
        from mcc_core.runtime.persist import persist_runtime_result

        store = InMemoryTaskStore()
        task = await store.create_task("s", "d")
        attempt = await store.create_attempt(task.task_id, "agent-1")

        result = RuntimeResult(
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            runtime_id="rt-1",
            agent_id="agent-1",
            status=task_status,
            summary=f"test: {task_status.value}",
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )

        await persist_runtime_result(store, result)

        stored = await store.get_attempt(attempt.attempt_id)
        assert stored.status is expected_attempt_status

    async def test_persist_succeeded_writes_summary_and_usage(self) -> None:
        from mcc_core.runtime.persist import persist_runtime_result

        store = InMemoryTaskStore()
        task = await store.create_task("s", "d")
        attempt = await store.create_attempt(task.task_id, "agent-1")

        result = RuntimeResult(
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            runtime_id="rt-1",
            agent_id="agent-1",
            status=TaskStatus.SUCCEEDED,
            summary="all done",
            usage=TokenUsage(input_tokens=42, output_tokens=17),
        )

        await persist_runtime_result(store, result)

        stored = await store.get_attempt(attempt.attempt_id)
        assert stored.status is AttemptStatus.SUCCEEDED
        assert stored.summary == "all done"
        assert stored.usage is not None
        assert stored.usage.input_tokens == 42
        assert stored.usage.output_tokens == 17

    async def test_persist_failed_writes_error(self) -> None:
        from mcc_core.runtime.persist import persist_runtime_result

        store = InMemoryTaskStore()
        task = await store.create_task("s", "d")
        attempt = await store.create_attempt(task.task_id, "agent-1")

        result = RuntimeResult(
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            runtime_id="rt-1",
            agent_id="agent-1",
            status=TaskStatus.FAILED,
            summary="boom",
        )

        await persist_runtime_result(store, result)

        stored = await store.get_attempt(attempt.attempt_id)
        assert stored.status is AttemptStatus.FAILED
        assert stored.error is not None

    async def test_persist_cancelled_writes_cancelled_not_failed(self) -> None:
        """P1-07 核心断言：CANCELLED 不应被写成 FAILED。"""
        from mcc_core.runtime.persist import persist_runtime_result

        store = InMemoryTaskStore()
        task = await store.create_task("s", "d")
        attempt = await store.create_attempt(task.task_id, "agent-1")

        result = RuntimeResult(
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            runtime_id="rt-1",
            agent_id="agent-1",
            status=TaskStatus.CANCELLED,
            summary="cancelled by user",
        )

        await persist_runtime_result(store, result)

        stored = await store.get_attempt(attempt.attempt_id)
        assert stored.status is AttemptStatus.CANCELLED
        assert stored.status is not AttemptStatus.FAILED

    async def test_persist_timed_out_writes_timed_out_not_failed(self) -> None:
        """P1-07 核心断言：TIMED_OUT 不应被写成 FAILED。"""
        from mcc_core.runtime.persist import persist_runtime_result

        store = InMemoryTaskStore()
        task = await store.create_task("s", "d")
        attempt = await store.create_attempt(task.task_id, "agent-1")

        result = RuntimeResult(
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            runtime_id="rt-1",
            agent_id="agent-1",
            status=TaskStatus.TIMED_OUT,
            summary="timed out",
        )

        await persist_runtime_result(store, result)

        stored = await store.get_attempt(attempt.attempt_id)
        assert stored.status is AttemptStatus.TIMED_OUT
        assert stored.status is not AttemptStatus.FAILED


# -- TaskRuntime 集成测试 --


class TestTaskRuntimeStatusMapping:
    """TaskRuntime 通过 dispatcher 派发后，Attempt 状态正确映射。"""

    @pytest.mark.parametrize(
        "task_status, expected_attempt_status",
        [
            (TaskStatus.FAILED, AttemptStatus.FAILED),
            (TaskStatus.CANCELLED, AttemptStatus.CANCELLED),
            (TaskStatus.TIMED_OUT, AttemptStatus.TIMED_OUT),
        ],
        ids=["failed", "cancelled", "timed_out"],
    )
    async def test_task_runtime_writes_correct_status(
        self,
        task_status: TaskStatus,
        expected_attempt_status: AttemptStatus,
    ) -> None:
        from mcc_harness.runtime.task_runtime import TaskRuntime

        store = InMemoryTaskStore()
        coord = RuntimeCoordinator()
        executor = _StatusExecutor(task_status, delay=0.02)
        rt = TaskRuntime(executor, runtime_id="task-rt", task_store=store)
        await rt.start()
        coord.register(rt)

        dispatcher = TaskDispatcher(store, coord)
        task = await store.create_task("s", "d")
        handle = await dispatcher.dispatch(
            task.task_id,
            "a-1",
            runtime_id="task-rt",
        )

        await dispatcher.wait_for_result(handle, timeout=5.0)

        attempt = await store.get_attempt(handle.attempt_id)
        assert attempt.status is expected_attempt_status

        await rt.stop()


# -- InteractiveRuntimeV2 单元测试 --


class TestInteractiveRuntimeWriteResult:
    """InteractiveRuntimeV2._write_result_to_store 使用 persist_runtime_result。

    AgentLoopExecutor 正常完成路径始终返回 SUCCEEDED，
    CANCELLED / TIMED_OUT 由 _execute_task 异常分支直接处理。
    此测试验证 _write_result_to_store 本身正确委托给 persist_runtime_result。
    """

    @pytest.mark.parametrize(
        "task_status, expected_attempt_status",
        [
            (TaskStatus.SUCCEEDED, AttemptStatus.SUCCEEDED),
            (TaskStatus.FAILED, AttemptStatus.FAILED),
            (TaskStatus.CANCELLED, AttemptStatus.CANCELLED),
            (TaskStatus.TIMED_OUT, AttemptStatus.TIMED_OUT),
        ],
        ids=["succeeded", "failed", "cancelled", "timed_out"],
    )
    async def test_interactive_write_result_delegates_to_persist(
        self,
        task_status: TaskStatus,
        expected_attempt_status: AttemptStatus,
    ) -> None:
        from mcc_harness.runtime.interactive import InteractiveRuntimeV2

        store = InMemoryTaskStore()
        task = await store.create_task("s", "d")
        attempt = await store.create_attempt(task.task_id, "agent-1")

        # 构造 InteractiveRuntimeV2 但不 start，直接调用 _write_result_to_store
        class _NullAgent:
            async def run_streaming(self, *args, **kwargs):
                pass

        rt = InteractiveRuntimeV2(_NullAgent(), agent_id="test", task_store=store)

        result = RuntimeResult(
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            runtime_id="rt-1",
            agent_id="agent-1",
            status=task_status,
            summary=f"test: {task_status.value}",
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )

        # 直接调用 _write_result_to_store
        await rt._write_result_to_store(
            type("T", (), {"attempt_id": attempt.attempt_id})(),
            result,
        )

        stored = await store.get_attempt(attempt.attempt_id)
        assert stored.status is expected_attempt_status
