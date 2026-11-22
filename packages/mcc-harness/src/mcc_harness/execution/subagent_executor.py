"""SubagentExecutor：将 SubagentSpec 适配为 AgentExecutor。

SubagentSpec 经 AgentFactory.create_executor() 装配为
AgentLoopExecutor 并直接执行，不委托 SubagentRunner。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from mcc_core import ToolContext
from mcc_core.runtime import RuntimeResult, TaskStatus
from mcc_core.runtime.task import RuntimeTask

from mcc_harness.execution.cancellation import CancellationToken
from mcc_harness.subagent import SubagentSpec


class SubagentExecutor:
    """将 SubagentSpec 适配为 AgentExecutor 协议。

    持有 SubagentSpec + ToolContext + AgentFactory + FactoryContext，
    execute() 经 agent_factory.create_executor() 装配 AgentLoopExecutor
    并直接执行，不委托 SubagentRunner。
    """

    def __init__(
        self,
        spec: SubagentSpec,
        ctx: ToolContext,
        *,
        agent_factory: Any | None = None,
        factory_context: Any | None = None,
    ) -> None:
        self._spec = spec
        self._ctx = ctx
        self._agent_factory = agent_factory
        self._factory_context = factory_context
        self._closed = False

    async def execute(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: CancellationToken | None = None,
    ) -> RuntimeResult:
        if self._closed:
            return self._error_result(task, "executor_closed", "Executor 已关闭")

        if self._agent_factory is None or self._factory_context is None:
            raise ValueError(
                "agent_factory and factory_context are required"
                " (runner fallback has been removed)",
            )

        return await self._execute_via_factory(
            task,
            emit=emit,
            cancellation=cancellation,
        )

    async def _execute_via_factory(
        self,
        task: RuntimeTask,
        *,
        emit: Any | None = None,
        cancellation: CancellationToken | None = None,
    ) -> RuntimeResult:
        """通过 AgentFactory 从 AgentDefinition 装配 Executor 并执行。

        为子代理创建隔离上下文（depth + 1），用 spec.to_agent_definition()
        转换后经 agent_factory.create_executor 装配 AgentLoopExecutor，
        直接执行并返回 RuntimeResult，不委托 SubagentRunner。
        """
        from dataclasses import replace

        isolated_ctx = ToolContext(
            cwd=self._ctx.cwd,
            session_id=f"{self._ctx.session_id}::{self._spec.name}",
            depth=self._ctx.depth + 1,
        )
        context = replace(self._factory_context, tool_context=isolated_ctx)
        definition = self._spec.to_agent_definition()
        started_at = datetime.now(UTC)
        try:
            executor = self._agent_factory.create_executor(definition, context)
            return await executor.execute(task, emit=emit, cancellation=cancellation)
        except Exception as exc:
            return self._error_result(task, "execution_error", str(exc), started_at)

    def _error_result(
        self,
        task: RuntimeTask,
        code: str,
        message: str,
        started_at: datetime | None = None,
    ) -> RuntimeResult:
        from mcc_core.runtime import RuntimeErrorInfo

        now = datetime.now(UTC)
        return RuntimeResult(
            task_id=task.task_id,
            attempt_id=task.attempt_id,
            runtime_id="",
            agent_id=task.agent_id,
            status=TaskStatus.FAILED,
            summary=message,
            error=RuntimeErrorInfo(code=code, message=message),
            started_at=started_at or now,
            finished_at=now,
        )

    async def close(self) -> None:
        self._closed = True


__all__ = ["SubagentExecutor"]
