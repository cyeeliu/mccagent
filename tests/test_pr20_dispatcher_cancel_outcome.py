"""PR-20 修复：Dispatcher CancellationOutcome + Retry 安全协议。

P0-02 / P1-10 核心问题：
  Dispatcher.wait_for_result() 超时后通过 getattr(runtime, "cancel_task", None)
  动态探测取消能力，并用 contextlib.suppress(Exception) 吞掉所有取消失败。
  无论取消成功失败，都抛 TaskWaitTimeoutError（可 retry）。

  这导致：
  - Runtime 不支持取消：忽略，仍 retry → 重叠执行。
  - cancel_task 抛异常：忽略，仍 retry → 重叠执行。
  - cancel_task 超时：忽略，仍 retry → 重叠执行。
  - 真实执行仍在运行：不知道，仍 retry → 重叠执行。

修复后预期：
  - CancellationOutcome 枚举定义在 mcc_core.runtime.errors（领域核心层）。
  - AgentRuntime.cancel_task Protocol 返回 CancellationOutcome。
  - Dispatcher 超时后直接调用 cancel_task，根据返回值决定：
      TERMINATED / ALREADY_TERMINAL → TaskWaitTimeoutError(retry_safe=True)
      CANCEL_PENDING / UNSUPPORTED / FAILED → TaskCancellationUnconfirmedError
  - cancel_task 抛异常时异常传播，不被 suppress 吞掉。
  - Orchestrator 只在 retry_safe=True 时创建新 Attempt；
    TaskCancellationUnconfirmedError 不触发 retry。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from mcc_core.runtime import (
    RuntimeCapabilities,
    RuntimeEvent,
    RuntimeEventType,
    RuntimeStatus,
    TaskHandle,
    TaskStoreProtocol,
)
from mcc_core.runtime.task import RuntimeTask

# -- FakeRuntime：cancel_task 返回指定 CancellationOutcome 或抛指定异常 --


class FakeRuntime:
    """测试用 Runtime 桩：subscribe_events 永不 yield（触发超时），cancel_task 可控。"""

    def __init__(
        self,
        runtime_id: str = "rt-fake",
        cancel_outcome: Any = None,
        cancel_raises: BaseException | None = None,
    ) -> None:
        self._runtime_id = runtime_id
        self._cancel_outcome = cancel_outcome
        self._cancel_raises = cancel_raises
        self.cancel_calls: list[tuple[str, str, str | None]] = []

    @property
    def runtime_id(self) -> str:
        return self._runtime_id

    @property
    def agent_id(self) -> str:
        return "fake-agent"

    @property
    def status(self) -> RuntimeStatus:
        return RuntimeStatus.RUNNING

    @property
    def capabilities(self) -> RuntimeCapabilities:
        return RuntimeCapabilities(supports_cancel_task=True)

    async def start(self) -> None:
        pass

    async def submit(self, task: RuntimeTask) -> TaskHandle:
        return TaskHandle(
            task_id=task.task_id,
            attempt_id=task.attempt_id,
            runtime_id=self._runtime_id,
        )

    async def cancel_task(
        self,
        task_id: str,
        attempt_id: str,
        reason: str | None = None,
    ) -> Any:
        self.cancel_calls.append((task_id, attempt_id, reason))
        if self._cancel_raises is not None:
            raise self._cancel_raises
        return self._cancel_outcome

    async def pause(self) -> None:
        pass

    async def resume(self) -> None:
        pass

    async def stop(
        self,
        timeout: float | None = None,
        *,
        cancel_running: bool = False,
    ) -> None:
        pass

    async def health_check(self) -> Any:
        from mcc_core.runtime import HealthState, RuntimeHealth

        return RuntimeHealth(
            runtime_id=self._runtime_id,
            state=HealthState.HEALTHY,
            active_tasks=0,
            uptime_seconds=0.0,
        )

    def subscribe_events(
        self,
        *,
        task_id: str | None = None,
        attempt_id: str | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        return self._event_stream(task_id=task_id, attempt_id=attempt_id)

    async def _event_stream(
        self,
        *,
        task_id: str | None = None,
        attempt_id: str | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        """永不 yield 的事件流，直到被取消。"""
        blocker = asyncio.Event()
        await blocker.wait()  # 永久挂起，被取消时抛 CancelledError
        yield  # pragma: no cover — 使其成为 async generator


# -- 辅助：构造 dispatcher 并 dispatch 一个任务 --


async def _setup_dispatch(
    fake_rt: FakeRuntime,
) -> tuple[Any, Any, TaskHandle]:
    """创建 store + coordinator + dispatcher，dispatch 一个任务，返回 dispatcher 和 handle。"""
    from mcc_core.runtime.task_store import InMemoryTaskStore
    from mcc_harness.runtime.coordinator import RuntimeCoordinator
    from mcc_harness.runtime.dispatcher import TaskDispatcher

    store = InMemoryTaskStore()
    coordinator = RuntimeCoordinator()
    coordinator.register(fake_rt)
    dispatcher = TaskDispatcher(store, coordinator)

    task_record = await store.create_task(subject="pr20 test", description="test")
    handle = await dispatcher.dispatch(
        task_record.task_id,
        "fake-agent",
        runtime_id=fake_rt.runtime_id,
        objective="pr20 test",
        timeout_seconds=100,
    )
    return dispatcher, store, handle


# -- 测试：CancellationOutcome 在 mcc_core 领域核心层 --


class TestPR20CancellationOutcomeInCore:
    """CancellationOutcome 应定义在 mcc_core.runtime.errors（领域核心层）。"""

    def test_cancellation_outcome_importable_from_core_errors(self) -> None:
        """CancellationOutcome 可从 mcc_core.runtime.errors 导入。"""
        from mcc_core.runtime.errors import CancellationOutcome  # noqa: F401

    def test_cancellation_outcome_exported_from_core_init(self) -> None:
        """CancellationOutcome 可从 mcc_core.runtime 导入。"""
        from mcc_core.runtime import CancellationOutcome  # noqa: F401

    def test_cancellation_outcome_has_all_five_values(self) -> None:
        """CancellationOutcome 有 5 个枚举值。"""
        from mcc_core.runtime.errors import CancellationOutcome

        assert CancellationOutcome.TERMINATED == "terminated"
        assert CancellationOutcome.ALREADY_TERMINAL == "already_terminal"
        assert CancellationOutcome.CANCEL_PENDING == "cancel_pending"
        assert CancellationOutcome.UNSUPPORTED == "unsupported"
        assert CancellationOutcome.FAILED == "failed"

    def test_task_cancellation_unconfirmed_error_exists(self) -> None:
        """TaskCancellationUnconfirmedError 存在且不可 retry。"""
        from mcc_core.runtime.errors import TaskCancellationUnconfirmedError

        err = TaskCancellationUnconfirmedError("task-1", "attempt-1")
        assert err.retryable is False
        assert "task-1" in err.message or "task-1" in str(err)


# -- 测试：TaskWaitTimeoutError 有 retry_safe 语义 --


class TestPR20RetrySafeSemantics:
    """TaskWaitTimeoutError 增加 retry_safe 语义。"""

    def test_task_wait_timeout_error_has_retry_safe_default_false(self) -> None:
        """TaskWaitTimeoutError 默认 retry_safe=False。"""
        from mcc_core.runtime.errors import TaskWaitTimeoutError

        err = TaskWaitTimeoutError("task-1", 5.0)
        assert err.retry_safe is False

    def test_task_wait_timeout_error_retry_safe_true(self) -> None:
        """TaskWaitTimeoutError 可设置 retry_safe=True。"""
        from mcc_core.runtime.errors import TaskWaitTimeoutError

        err = TaskWaitTimeoutError("task-1", 5.0, retry_safe=True)
        assert err.retry_safe is True

    def test_task_wait_timeout_error_retry_safe_in_details(self) -> None:
        """retry_safe 记录在 details 中。"""
        from mcc_core.runtime.errors import TaskWaitTimeoutError

        err = TaskWaitTimeoutError("task-1", 5.0, retry_safe=True)
        assert err.details.get("retry_safe") is True


# -- 测试：Dispatcher 超时后根据 CancellationOutcome 抛正确异常 --


class TestPR20DispatcherTimeoutOutcome:
    """Dispatcher 超时后根据 cancel_task 返回值决定异常类型。"""

    async def test_timeout_confirmed_terminated_raises_retry_safe(self) -> None:
        """cancel_task 返回 TERMINATED → TaskWaitTimeoutError(retry_safe=True)。"""
        from mcc_core.runtime.errors import (
            CancellationOutcome,
            TaskWaitTimeoutError,
        )

        rt = FakeRuntime(cancel_outcome=CancellationOutcome.TERMINATED)
        dispatcher, _store, handle = await _setup_dispatch(rt)

        with pytest.raises(TaskWaitTimeoutError) as exc_info:
            await dispatcher.wait_for_result(handle, timeout=0.05)

        assert exc_info.value.retry_safe is True
        assert len(rt.cancel_calls) == 1

    async def test_timeout_already_terminal_raises_retry_safe(self) -> None:
        """cancel_task 返回 ALREADY_TERMINAL → TaskWaitTimeoutError(retry_safe=True)。"""
        from mcc_core.runtime.errors import (
            CancellationOutcome,
            TaskWaitTimeoutError,
        )

        rt = FakeRuntime(cancel_outcome=CancellationOutcome.ALREADY_TERMINAL)
        dispatcher, _store, handle = await _setup_dispatch(rt)

        with pytest.raises(TaskWaitTimeoutError) as exc_info:
            await dispatcher.wait_for_result(handle, timeout=0.05)

        assert exc_info.value.retry_safe is True

    async def test_timeout_cancel_pending_raises_unconfirmed(self) -> None:
        """cancel_task 返回 CANCEL_PENDING → TaskCancellationUnconfirmedError。"""
        from mcc_core.runtime.errors import (
            CancellationOutcome,
            TaskCancellationUnconfirmedError,
        )

        rt = FakeRuntime(cancel_outcome=CancellationOutcome.CANCEL_PENDING)
        dispatcher, _store, handle = await _setup_dispatch(rt)

        with pytest.raises(TaskCancellationUnconfirmedError):
            await dispatcher.wait_for_result(handle, timeout=0.05)

    async def test_timeout_unsupported_raises_unconfirmed(self) -> None:
        """cancel_task 返回 UNSUPPORTED → TaskCancellationUnconfirmedError。"""
        from mcc_core.runtime.errors import (
            CancellationOutcome,
            TaskCancellationUnconfirmedError,
        )

        rt = FakeRuntime(cancel_outcome=CancellationOutcome.UNSUPPORTED)
        dispatcher, _store, handle = await _setup_dispatch(rt)

        with pytest.raises(TaskCancellationUnconfirmedError):
            await dispatcher.wait_for_result(handle, timeout=0.05)

    async def test_timeout_cancel_failed_raises_unconfirmed(self) -> None:
        """cancel_task 返回 FAILED → TaskCancellationUnconfirmedError。"""
        from mcc_core.runtime.errors import (
            CancellationOutcome,
            TaskCancellationUnconfirmedError,
        )

        rt = FakeRuntime(cancel_outcome=CancellationOutcome.FAILED)
        dispatcher, _store, handle = await _setup_dispatch(rt)

        with pytest.raises(TaskCancellationUnconfirmedError):
            await dispatcher.wait_for_result(handle, timeout=0.05)

    async def test_cancel_task_exception_propagates_not_suppressed(self) -> None:
        """cancel_task 抛异常时异常传播，不被 suppress 吞掉。"""
        from mcc_core.runtime.errors import TaskWaitTimeoutError

        class CustomCancelError(RuntimeError):
            pass

        rt = FakeRuntime(cancel_raises=CustomCancelError("cancel boom"))
        dispatcher, _store, handle = await _setup_dispatch(rt)

        with pytest.raises(CustomCancelError):
            await dispatcher.wait_for_result(handle, timeout=0.05)

    async def test_dispatcher_calls_cancel_task_directly_no_getattr(self) -> None:
        """Dispatcher 直接调用 cancel_task，不通过 getattr 探测。"""
        from mcc_core.runtime.errors import CancellationOutcome

        rt = FakeRuntime(cancel_outcome=CancellationOutcome.TERMINATED)
        dispatcher, _store, handle = await _setup_dispatch(rt)

        with pytest.raises(Exception):  # noqa: B017
            await dispatcher.wait_for_result(handle, timeout=0.05)

        # cancel_task 被实际调用（不是被 getattr 跳过）
        assert len(rt.cancel_calls) == 1
        called_task_id, called_attempt_id, called_reason = rt.cancel_calls[0]
        assert called_task_id == handle.task_id
        assert called_attempt_id == handle.attempt_id


# -- 测试：Protocol cancel_task 返回 CancellationOutcome --


class TestPR20ProtocolCancelTaskReturnType:
    """AgentRuntime.cancel_task Protocol 返回 CancellationOutcome。"""

    def test_protocol_cancel_task_annotation_is_cancellation_outcome(self) -> None:
        """Protocol cancel_task 的返回类型注解是 CancellationOutcome。"""
        import inspect

        from mcc_core.runtime.protocols import AgentRuntime

        sig = inspect.signature(AgentRuntime.cancel_task)
        return_annotation = sig.return_annotation
        annotation_str = str(return_annotation)
        assert "CancellationOutcome" in annotation_str, (
            f"cancel_task 返回类型应为 CancellationOutcome，实际: {annotation_str}"
        )
