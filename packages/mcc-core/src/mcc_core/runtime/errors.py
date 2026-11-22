"""Runtime 领域错误类型。

所有错误继承 DomainError，携带稳定 error_code 供 RetryPolicy 匹配。
"""

from __future__ import annotations

from enum import StrEnum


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


class DomainError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details or {}


class InvalidTransitionError(DomainError):
    def __init__(self, source: str, target: str) -> None:
        super().__init__(
            code="invalid_transition",
            message=f"非法状态迁移: {source} -> {target}",
            retryable=False,
            details={"source": source, "target": target},
        )


class RuntimeNotReadyError(DomainError):
    def __init__(self, runtime_id: str, status: str) -> None:
        super().__init__(
            code="runtime_not_ready",
            message=f"Runtime {runtime_id} 未就绪 (当前状态: {status})",
            retryable=True,
            details={"runtime_id": runtime_id, "status": status},
        )


class TaskValidationError(DomainError):
    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(
            code="task_validation_error",
            message=message,
            retryable=False,
            details=details,
        )


class IdempotencyConflictError(DomainError):
    def __init__(self, idempotency_key: str) -> None:
        super().__init__(
            code="idempotency_conflict",
            message=f"幂等键冲突: {idempotency_key}",
            retryable=False,
            details={"idempotency_key": idempotency_key},
        )


class UnsupportedOperationError(DomainError):
    def __init__(self, operation: str, runtime_id: str) -> None:
        super().__init__(
            code="unsupported_operation",
            message=f"Runtime {runtime_id} 不支持操作: {operation}",
            retryable=False,
            details={"operation": operation, "runtime_id": runtime_id},
        )


class RuntimeNotFoundError(DomainError):
    def __init__(self, runtime_id: str) -> None:
        super().__init__(
            code="runtime_not_found",
            message=f"Runtime 不存在: {runtime_id}",
            retryable=False,
            details={"runtime_id": runtime_id},
        )


class TaskTimeoutError(DomainError):
    def __init__(self, task_id: str, attempt_id: str) -> None:
        super().__init__(
            code="task_timeout",
            message=f"任务执行超时: task={task_id}, attempt={attempt_id}",
            retryable=True,
            details={"task_id": task_id, "attempt_id": attempt_id},
        )


class WaitTimeoutError(DomainError):
    """等待超时：调用方等待 Runtime 结果时超时，Runtime 可能仍在运行。

    与 TaskTimeoutError 区分：
    - WaitTimeoutError 表示调用方等待超时，Runtime 未到达终态；
    - TaskTimeoutError 表示 Runtime 内部执行超时，已到达终态。
    """

    def __init__(self, runtime_id: str, timeout: float) -> None:
        super().__init__(
            code="wait_timeout",
            message=f"等待超时: runtime={runtime_id}, timeout={timeout}s",
            retryable=True,
            details={"runtime_id": runtime_id, "timeout": timeout},
        )


class TaskWaitTimeoutError(DomainError):
    """任务等待超时：调用方等待特定任务结果时超时，Attempt 可能仍在运行。

    与 TaskExecutionTimeoutError 区分：
    - TaskWaitTimeoutError 表示等待事件/结果超时，不修改 Attempt 执行状态；
    - TaskExecutionTimeoutError 表示 Attempt 自身运行超时，已到达终态。

    retry_safe 语义：
    - retry_safe=True 表示超时后已确认旧 Attempt 真实执行终止，可安全创建新 Attempt；
    - retry_safe=False 表示未确认旧执行终止，不可 retry（应由调用方隔离处理）。
    """

    def __init__(
        self,
        task_id: str,
        timeout: float,
        *,
        retry_safe: bool = False,
    ) -> None:
        super().__init__(
            code="task_wait_timeout",
            message=f"任务等待超时: task={task_id}, timeout={timeout}s",
            retryable=retry_safe,
            details={
                "task_id": task_id,
                "timeout": timeout,
                "retry_safe": retry_safe,
            },
        )
        self.retry_safe = retry_safe


class TaskCancellationUnconfirmedError(DomainError):
    """取消未确认：cancel_task 未能确认真实执行已终止。

    与 TaskWaitTimeoutError 区分：
    - TaskWaitTimeoutError(retry_safe=True) 表示等待超时但旧执行已确认终止，可安全 retry；
    - TaskCancellationUnconfirmedError 表示取消未成功，旧执行可能仍在运行，不可 retry。

    触发条件：cancel_task 返回 CANCEL_PENDING / UNSUPPORTED / FAILED。
    """

    def __init__(
        self,
        task_id: str,
        attempt_id: str,
        outcome: str | None = None,
    ) -> None:
        detail: dict[str, object] = {"task_id": task_id, "attempt_id": attempt_id}
        if outcome is not None:
            detail["outcome"] = outcome
        super().__init__(
            code="task_cancel_unconfirmed",
            message=f"取消未确认: task={task_id}, attempt={attempt_id}",
            retryable=False,
            details=detail,
        )


class TaskExecutionTimeoutError(DomainError):
    """任务执行超时：Attempt 自身运行超过时限，已到达终态。

    与 TaskWaitTimeoutError 区分：
    - TaskExecutionTimeoutError 表示执行超时，Attempt 标记为 TIMED_OUT；
    - TaskWaitTimeoutError 表示等待超时，Attempt 状态不变。
    """

    def __init__(self, attempt_id: str, timeout: float) -> None:
        super().__init__(
            code="task_execution_timeout",
            message=f"任务执行超时: attempt={attempt_id}, timeout={timeout}s",
            retryable=True,
            details={"attempt_id": attempt_id, "timeout": timeout},
        )


class RuntimeStopTimeoutError(DomainError):
    """Runtime 停止超时：stop 操作在指定超时内未能完成。

    与 WaitTimeoutError 区分：
    - RuntimeStopTimeoutError 专指 stop/shutdown 操作超时；
    - WaitTimeoutError 专指等待任务结果超时。
    """

    def __init__(self, runtime_id: str, timeout: float) -> None:
        super().__init__(
            code="runtime_stop_timeout",
            message=f"Runtime 停止超时: runtime={runtime_id}, timeout={timeout}s",
            retryable=False,
            details={"runtime_id": runtime_id, "timeout": timeout},
        )


class TaskNotFoundError(DomainError):
    def __init__(self, task_id: str) -> None:
        super().__init__(
            code="task_not_found",
            message=f"任务不存在: {task_id}",
            retryable=False,
            details={"task_id": task_id},
        )


class AttemptNotFoundError(DomainError):
    def __init__(self, attempt_id: str) -> None:
        super().__init__(
            code="attempt_not_found",
            message=f"执行尝试不存在: {attempt_id}",
            retryable=False,
            details={"attempt_id": attempt_id},
        )


class LeaseExpiredError(DomainError):
    def __init__(self, task_id: str) -> None:
        super().__init__(
            code="lease_expired",
            message=f"任务租约已过期: {task_id}",
            retryable=True,
            details={"task_id": task_id},
        )


class CASConflictError(DomainError):
    def __init__(self, task_id: str, expected: int, actual: int) -> None:
        super().__init__(
            code="cas_conflict",
            message=f"CAS 冲突: task={task_id}, expected version={expected}, actual={actual}",
            retryable=True,
            details={"task_id": task_id, "expected": expected, "actual": actual},
        )


__all__ = [
    "CancellationOutcome",
    "DomainError",
    "InvalidTransitionError",
    "RuntimeNotReadyError",
    "TaskValidationError",
    "IdempotencyConflictError",
    "UnsupportedOperationError",
    "RuntimeNotFoundError",
    "TaskTimeoutError",
    "TaskWaitTimeoutError",
    "TaskCancellationUnconfirmedError",
    "TaskExecutionTimeoutError",
    "WaitTimeoutError",
    "RuntimeStopTimeoutError",
    "TaskNotFoundError",
    "AttemptNotFoundError",
    "LeaseExpiredError",
    "CASConflictError",
]
