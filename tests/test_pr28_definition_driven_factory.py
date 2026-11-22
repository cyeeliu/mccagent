"""PR-28: AgentFactory 最终 Definition-driven。

Phase 21: 统一 create_runtime(definition, context)，移除预构建 AgentLoop 旁路。

修复后预期：
  - create() 方法不再从 session.agent_loop 旁路创建 Runtime。
  - create_executor() 不再接受预构建 AgentLoop，只接受 AgentDefinition。
  - build_interactive_runtime_v2 和 create_interactive_runtime 废弃方法已删除。
  - SessionContext 不再有 agent_loop 字段。
  - SubagentExecutor 不再有 runner 参数。
  - TeammateRuntime._build_agent 不再直接构造 AgentLoop。
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest


def _read_source(rel_path: str) -> str:
    root = Path(__file__).resolve().parent.parent
    return (root / rel_path).read_text(encoding="utf-8")


class TestSessionContextNoAgentLoop:
    """SessionContext 不再有 agent_loop 字段。"""

    def test_session_context_no_agent_loop_field(self):
        """SessionContext 不应包含 agent_loop 字段。"""
        from mcc_harness.execution.factory import SessionContext

        source = inspect.getsource(SessionContext)
        assert "agent_loop" not in source, (
            "SessionContext 不应包含 agent_loop 字段"
        )


class TestCreateNoAgentLoopBypass:
    """create() 方法不再从 session.agent_loop 旁路创建 Runtime。"""

    def test_create_no_getattr_agent_loop(self):
        """create() 源码中不存在 getattr(session, 'agent_loop', None) 旁路。"""
        source = _read_source(
            "packages/mcc-harness/src/mcc_harness/execution/factory.py"
        )
        # 提取 create 方法源码
        assert "getattr(session, \"agent_loop\"" not in source, (
            "create() 不应从 session.agent_loop 旁路创建 Runtime"
        )


class TestCreateExecutorOnlyDefinition:
    """create_executor() 只接受 AgentDefinition，不接受预构建 AgentLoop。"""

    def test_create_executor_no_agent_loop_path(self):
        """create_executor 不应接受非 AgentDefinition 的 AgentLoop。"""
        from mcc_harness.execution.factory import DefaultAgentFactory

        source = inspect.getsource(DefaultAgentFactory.create_executor)
        # 不应有 isinstance(definition_or_loop, AgentDefinition) 分支判断
        assert "isinstance(definition_or_loop, AgentDefinition)" not in source, (
            "create_executor 不应分支判断 AgentDefinition vs AgentLoop"
        )

    @pytest.mark.asyncio
    async def test_create_executor_rejects_raw_agent_loop(self):
        """create_executor 传入非 AgentDefinition 对象应抛异常。"""
        from mcc_harness.execution.factory import DefaultAgentFactory

        factory = DefaultAgentFactory()

        class FakeLoop:
            pass

        with pytest.raises((TypeError, ValueError)):
            factory.create_executor(FakeLoop())


class TestDeprecatedMethodsRemoved:
    """build_interactive_runtime_v2 和 create_interactive_runtime 已删除。"""

    def test_no_build_interactive_runtime_v2(self):
        """DefaultAgentFactory 不应有 build_interactive_runtime_v2 方法。"""
        from mcc_harness.execution.factory import DefaultAgentFactory

        assert not hasattr(DefaultAgentFactory, "build_interactive_runtime_v2"), (
            "build_interactive_runtime_v2 应已删除"
        )

    def test_no_create_interactive_runtime(self):
        """DefaultAgentFactory 不应有 create_interactive_runtime 方法。"""
        from mcc_harness.execution.factory import DefaultAgentFactory

        assert not hasattr(DefaultAgentFactory, "create_interactive_runtime"), (
            "create_interactive_runtime 应已删除"
        )


class TestSubagentExecutorNoRunner:
    """SubagentExecutor 不再有 runner 参数。"""

    def test_subagent_executor_no_runner_param(self):
        """SubagentExecutor.__init__ 不应接受 runner 参数。"""
        from mcc_harness.execution.subagent_executor import SubagentExecutor

        sig = inspect.signature(SubagentExecutor.__init__)
        assert "runner" not in sig.parameters, (
            "SubagentExecutor 不应接受 runner 参数"
        )


class TestTeammateBuildAgentNoDirectAgentLoop:
    """TeammateRuntime._build_agent 不再直接构造 AgentLoop。"""

    def test_build_agent_no_direct_agent_loop_construction(self):
        """_build_agent 源码中不应有直接 AgentLoop(...) 构造。"""
        from mcc_harness.teammate import TeammateRuntime

        source = inspect.getsource(TeammateRuntime._build_agent)
        # 不应有 "return AgentLoop(" 直接构造
        assert "return AgentLoop(" not in source, (
            "_build_agent 不应直接构造 AgentLoop，应通过 build_agent_loop"
        )
