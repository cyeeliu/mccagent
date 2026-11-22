"""RuntimeResult → AttemptStatus 统一映射与持久化。

所有 Runtime 实现使用 persist_runtime_result() 将 RuntimeResult 写入 TaskStore，
确保 CANCELLED / TIMED_OUT 状态不被折叠为 FAILED。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mcc_core.runtime.enums import TaskStatus
from mcc_core.runtime.result import RuntimeResult
from mcc_core.runtime.task_record import AttemptStatus

if TYPE_CHECKING:
    from mcc_core.runtime.task_store import TaskStoreProtocol


RESULT_STATUS_TO_ATTEMPT_STATUS: dict[TaskStatus, AttemptStatus] = {
    TaskStatus.SUCCEEDED: AttemptStatus.SUCCEEDED,
    TaskStatus.FAILED: AttemptStatus.FAILED,
    TaskStatus.CANCELLED: AttemptStatus.CANCELLED,
    TaskStatus.TIMED_OUT: AttemptStatus.TIMED_OUT,
}


async def persist_runtime_result(
    store: TaskStoreProtocol,
    result: RuntimeResult,
) -> None:
    """将 RuntimeResult 统一写入 TaskStore。

    根据 result.status 映射到对应的 AttemptStatus：
    - SUCCEEDED → complete_attempt
    - FAILED / CANCELLED / TIMED_OUT → fail_attempt(status=映射值)

    P1-07 修复前：所有非成功状态统一调用 fail_attempt 默认 FAILED。
    """
    attempt_status = RESULT_STATUS_TO_ATTEMPT_STATUS.get(
        result.status,
        AttemptStatus.FAILED,
    )

    if attempt_status is AttemptStatus.SUCCEEDED:
        cost = float(result.cost_usd) if result.cost_usd is not None else None
        output = dict(result.output) if result.output else None
        await store.complete_attempt(
            result.attempt_id,
            summary=result.summary or None,
            output=output,
            usage=result.usage,
            cost_usd=cost,
        )
    else:
        error_msg = (
            str(result.error) if result.error else (result.summary or "failed")
        )
        await store.fail_attempt(
            result.attempt_id,
            error=error_msg,
            status=attempt_status,
        )


__all__ = [
    "RESULT_STATUS_TO_ATTEMPT_STATUS",
    "persist_runtime_result",
]
