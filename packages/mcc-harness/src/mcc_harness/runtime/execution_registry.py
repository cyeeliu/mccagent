"""ExecutionRegistry：Attempt 级执行注册表，统一管理真实执行 Task 的取消。

核心职责：
- register / get / remove：按 attempt_id 索引执行记录。
- cancel_attempt：先发协作 Token，grace 后强制取消真实 worker_task，
  确认终止后返回 CancellationOutcome。

硬性约束：
- Future.cancel() 不等于真实执行取消。
- CancellationToken.cancel() 不等于真实执行已终止。
- 只有 worker_task.done() 才能宣称 TERMINATED。
- 协程吞掉 CancelledError 后仍运行时返回 CANCEL_PENDING，不伪造取消成功。
"""

from __future__ import annotations

import asyncio
import logging
from enum import StrEnum
from typing import Any

from .execution_record import ExecutionState, RunningExecution

logger = logging.getLogger(__name__)


class CancellationOutcome(StrEnum):
    """取消结果：明确区分终止、已终态、待定、不支持和失败。"""

    TERMINATED = "terminated"
    """真实执行 Task 已终止（协作退出或强制取消成功）。"""

    ALREADY_TERMINAL = "already_terminal"
    """执行记录不存在或 worker_task 已 done（已是终态）。"""

    CANCEL_PENDING = "cancel_pending"
    """取消信号已发但真实执行未终止（协程吞掉 CancelledError）。"""

    UNSUPPORTED = "unsupported"
    """Runtime 不支持取消该执行。"""

    FAILED = "failed"
    """取消过程中发生意外异常。"""


class ExecutionRegistry:
    """Attempt 级执行注册表。

    所有执行状态以 attempt_id 为键，统一管理真实 asyncio.Task。
    cancel_attempt 先发协作 CancellationToken，grace 期内等待协作退出；
    超时后强制 worker_task.cancel()，再等待终止。
    只有 worker_task.done() 才返回 TERMINATED，否则返回 CANCEL_PENDING。
    """

    def __init__(self) -> None:
        self._executions: dict[str, RunningExecution] = {}

    def register(self, execution: RunningExecution) -> None:
        """登记一次执行记录。"""
        self._executions[execution.attempt_id] = execution

    def get(self, attempt_id: str) -> RunningExecution | None:
        """查询执行记录。"""
        return self._executions.get(attempt_id)

    def remove(self, attempt_id: str) -> RunningExecution | None:
        """移除并返回执行记录（终态后清理）。"""
        return self._executions.pop(attempt_id, None)

    @property
    def active_count(self) -> int:
        """仍在运行（非 done）的执行数。"""
        return sum(
            1
            for ex in self._executions.values()
            if ex.state is ExecutionState.RUNNING and not ex.worker_task.done()
        )

    @property
    def attempts(self) -> set[str]:
        """当前已登记的 attempt_id 集合。"""
        return set(self._executions.keys())

    async def cancel_attempt(
        self,
        attempt_id: str,
        *,
        reason: str | None = None,
        grace_seconds: float = 2.0,
    ) -> CancellationOutcome:
        """取消指定 attempt 的真实执行。

        步骤：
        1. 查找执行记录；不存在或已 done 返回 ALREADY_TERMINAL。
        2. 设置 CancellationToken（协作取消信号）。
        3. grace 期内等待 worker_task 协作退出。
        4. 超时后 worker_task.cancel() 强制取消。
        5. 等待 worker_task 终止；终止返回 TERMINATED，否则 CANCEL_PENDING。
        """
        execution = self._executions.get(attempt_id)
        if execution is None:
            return CancellationOutcome.ALREADY_TERMINAL
        if execution.worker_task.done():
            execution.mark_terminated()
            return CancellationOutcome.ALREADY_TERMINAL

        # 1. 协作取消信号
        execution.cancellation.cancel(reason)

        # 2. 等待协作退出
        if await self._wait_until_done(execution.worker_task, grace_seconds):
            execution.mark_terminated()
            return CancellationOutcome.TERMINATED

        # 3. 超时，强制取消真实 worker_task
        execution.worker_task.cancel()
        if await self._wait_until_done(execution.worker_task, grace_seconds):
            execution.mark_terminated()
            return CancellationOutcome.TERMINATED

        # 4. 仍未终止（协程吞掉 CancelledError 后继续运行）
        logger.warning(
            "cancel_attempt: worker_task for attempt=%s did not terminate "
            "after grace + force cancel",
            attempt_id,
        )
        return CancellationOutcome.CANCEL_PENDING

    @staticmethod
    async def _wait_until_done(
        task: asyncio.Task[Any],
        timeout: float,
    ) -> bool:
        """等待 task 完成，返回是否在超时内终止。

        不传播 task 自身的异常或 CancelledError——只要 task.done()
        即视为终止。外部对当前协程的取消会重新抛出。
        """
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except TimeoutError:
            return False
        except asyncio.CancelledError:
            if task.done():
                return True
            raise
        except Exception:
            # task 以异常完成，但已终止
            return True
        return True


__all__ = [
    "CancellationOutcome",
    "ExecutionRegistry",
]
