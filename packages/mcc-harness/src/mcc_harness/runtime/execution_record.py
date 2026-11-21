"""Attempt 级执行记录：追踪真实执行 Task、结果 Future 和取消令牌。

核心不变量：
- 同一 attempt_id 只有一个 RunningExecution。
- worker_task 是真实执行协程（非 Queue Future）。
- Future.cancel() 不等于 worker_task 终止。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class ExecutionState(StrEnum):
    """执行记录状态。"""

    RUNNING = "running"
    TERMINATED = "terminated"


@dataclass
class RunningExecution:
    """Attempt 级执行记录。

    追踪一次真实执行的完整句柄：逻辑 task_id、执行 attempt_id、
    真实 asyncio.Task（worker_task）、Queue 结果 Future、
    协作取消令牌和启动时间。

    worker_task 是真实执行协程，cancel_attempt 通过取消它来
    停止真实执行，而非只取消 Future。
    """

    task_id: str
    attempt_id: str
    worker_task: asyncio.Task[Any]
    future: asyncio.Future[Any]
    cancellation: Any
    started_at: datetime
    state: ExecutionState = ExecutionState.RUNNING

    @property
    def is_terminal(self) -> bool:
        """真实执行 Task 是否已终止。"""
        return self.worker_task.done()

    def mark_terminated(self) -> None:
        """标记执行已终止。"""
        self.state = ExecutionState.TERMINATED


__all__ = [
    "ExecutionState",
    "RunningExecution",
]
