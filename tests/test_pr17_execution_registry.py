"""PR-17: ExecutionRegistry — Attempt 级执行记录与真实取消语义。

验证硬性约束：
- Future.cancel() 不等于真实执行取消。
- CancellationToken.cancel() 不等于真实执行已终止。
- cancel_attempt 返回 TERMINATED 时 worker_task 必须 done。
- cancel_attempt 返回 CANCEL_PENDING 时不伪造取消成功。
- 同一 task_id 的不同 attempt 互不影响。
- 终态后清理 registry。
"""

from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime

from mcc_harness.execution.cancellation import CancellationToken
from mcc_harness.runtime.execution_record import ExecutionState, RunningExecution
from mcc_harness.runtime.execution_registry import (
    CancellationOutcome,
    ExecutionRegistry,
)


def _make_execution(
    *,
    task_id: str = "t-1",
    attempt_id: str = "a-1",
    worker_coro=None,
) -> RunningExecution:
    """构造一个 RunningExecution，worker_task 由传入协程创建。"""
    if worker_coro is None:

        async def _default_worker() -> None:
            await asyncio.Event().wait()

        worker_coro = _default_worker()

    worker_task = asyncio.ensure_future(worker_coro)
    future: asyncio.Future[object] = asyncio.get_running_loop().create_future()
    token = CancellationToken()
    return RunningExecution(
        task_id=task_id,
        attempt_id=attempt_id,
        worker_task=worker_task,
        future=future,
        cancellation=token,
        started_at=datetime.now(),
    )


class TestExecutionRegistryCancelSemantics:
    """取消语义：Future / Token / Worker Task 的分离。"""

    async def test_future_cancel_does_not_terminate_execution(self) -> None:
        """Future.cancel() 不等于真实执行终止。

        仅取消 Future 后 worker_task 仍在运行；
        cancel_attempt 仍需取消真实 worker_task 才能返回 TERMINATED。
        """
        registry = ExecutionRegistry()
        execution = _make_execution()
        registry.register(execution)

        # 仅取消 Future — worker_task 仍在运行
        execution.future.cancel()
        assert not execution.worker_task.done(), "Future.cancel 不应终止 worker_task"
        assert registry.active_count == 1

        outcome = await registry.cancel_attempt("a-1", grace_seconds=0.5)
        assert outcome is CancellationOutcome.TERMINATED
        assert execution.worker_task.done()
        assert execution.state is ExecutionState.TERMINATED

    async def test_token_cancel_does_not_terminate_execution(self) -> None:
        """CancellationToken.cancel() 不等于真实执行已终止。

        仅设置 Token 后 worker_task 仍在运行；
        cancel_attempt 需强制取消 worker_task 才能终止。
        """

        async def _ignores_token() -> None:
            await asyncio.Event().wait()

        registry = ExecutionRegistry()
        execution = _make_execution(worker_coro=_ignores_token())
        registry.register(execution)

        execution.cancellation.cancel("manual")
        assert execution.cancellation.is_cancelled
        assert not execution.worker_task.done()
        assert registry.active_count == 1

        outcome = await registry.cancel_attempt("a-1", grace_seconds=0.1)
        assert outcome is CancellationOutcome.TERMINATED
        assert execution.worker_task.done()

    async def test_cancel_returns_terminated_only_when_worker_done(self) -> None:
        """cancel_attempt 返回 TERMINATED 时 worker_task 必须 done。"""
        token = CancellationToken()

        async def _cooperative_worker() -> None:
            await token.wait()

        registry = ExecutionRegistry()
        worker_task = asyncio.ensure_future(_cooperative_worker())
        future: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        execution = RunningExecution(
            task_id="t-1",
            attempt_id="a-1",
            worker_task=worker_task,
            future=future,
            cancellation=token,
            started_at=datetime.now(),
        )
        registry.register(execution)

        outcome = await registry.cancel_attempt("a-1", grace_seconds=1.0)
        assert outcome is CancellationOutcome.TERMINATED
        assert execution.worker_task.done(), "TERMINATED 蕴含 worker_task.done()"

    async def test_cancel_returns_cancel_pending_when_coroutine_swallows_cancel(
        self,
    ) -> None:
        """协程吞掉 CancelledError 后仍运行时返回 CANCEL_PENDING。"""
        shutdown = asyncio.Event()

        async def _stubborn_worker() -> None:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.Event().wait()
            await shutdown.wait()

        registry = ExecutionRegistry()
        execution = _make_execution(worker_coro=_stubborn_worker())
        registry.register(execution)

        outcome = await registry.cancel_attempt("a-1", grace_seconds=0.1)
        assert outcome is CancellationOutcome.CANCEL_PENDING
        assert not execution.worker_task.done(), "CANCEL_PENDING 时 worker 仍在运行"

        # 确定性清理：通知 worker 退出
        shutdown.set()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(execution.worker_task, timeout=1.0)

    async def test_cancel_old_attempt_does_not_affect_new_attempt(self) -> None:
        """取消旧 attempt 不影响新 attempt。"""
        token_old = CancellationToken()
        token_new = CancellationToken()

        async def _worker_old() -> None:
            await token_old.wait()

        async def _worker_new() -> None:
            await token_new.wait()

        registry = ExecutionRegistry()
        old = RunningExecution(
            task_id="t-1",
            attempt_id="a-0",
            worker_task=asyncio.ensure_future(_worker_old()),
            future=asyncio.get_running_loop().create_future(),
            cancellation=token_old,
            started_at=datetime.now(),
        )
        new = RunningExecution(
            task_id="t-1",
            attempt_id="a-1",
            worker_task=asyncio.ensure_future(_worker_new()),
            future=asyncio.get_running_loop().create_future(),
            cancellation=token_new,
            started_at=datetime.now(),
        )
        registry.register(old)
        registry.register(new)
        assert registry.active_count == 2

        outcome = await registry.cancel_attempt("a-0", grace_seconds=1.0)
        assert outcome is CancellationOutcome.TERMINATED
        assert old.worker_task.done()
        assert not new.worker_task.done(), "新 attempt 不受影响"
        assert registry.get("a-1") is new

        # 清理新 attempt
        await registry.cancel_attempt("a-1", grace_seconds=1.0)

    async def test_remove_clears_registry(self) -> None:
        """终态后清理 registry。"""
        registry = ExecutionRegistry()
        execution = _make_execution()
        registry.register(execution)

        assert registry.active_count == 1
        assert "a-1" in registry.attempts

        removed = registry.remove("a-1")
        assert removed is execution
        assert registry.get("a-1") is None
        assert registry.active_count == 0
        assert "a-1" not in registry.attempts

        # 已移除的 attempt 取消返回 ALREADY_TERMINAL
        outcome = await registry.cancel_attempt("a-1")
        assert outcome is CancellationOutcome.ALREADY_TERMINAL

        # 清理 worker_task
        execution.worker_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await execution.worker_task

    async def test_cancel_already_done_returns_already_terminal(self) -> None:
        """worker_task 已 done 时返回 ALREADY_TERMINAL。"""

        async def _quick_worker() -> int:
            return 42

        registry = ExecutionRegistry()
        worker_task = asyncio.ensure_future(_quick_worker())
        await worker_task  # 确保已完成
        future: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        execution = RunningExecution(
            task_id="t-1",
            attempt_id="a-1",
            worker_task=worker_task,
            future=future,
            cancellation=CancellationToken(),
            started_at=datetime.now(),
        )
        registry.register(execution)

        outcome = await registry.cancel_attempt("a-1")
        assert outcome is CancellationOutcome.ALREADY_TERMINAL
        assert execution.state is ExecutionState.TERMINATED
