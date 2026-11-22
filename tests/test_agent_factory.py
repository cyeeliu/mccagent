"""DefaultAgentFactory 单元测试。

验证 Factory 正确收拢 AgentDefinition → AgentLoop → AgentLoopExecutor → Runtime 的构造链。
"""

from __future__ import annotations

from typing import Any

import pytest
from mcc_harness.execution import DefaultAgentFactory, FactoryContext, SessionContext
from mcc_llm.mock import MockLlm, single_text_turn
from mcc_tools import default_registry


class _StubTeammateSpec:
    """轻量 Teammate spec 桩。"""

    def __init__(self, name: str = "teammate-1") -> None:
        self.name = name
        self.role = "coder"
        self.system = "test"
        self.model = "test"
        self.tools: list[str] = []
        self.max_iterations = 20
        self.max_tokens = 4096
        self.budget_tokens = 150_000
        self.require_plan = False
        self.timeout_secs = 300.0


class _StubTeammate:
    """轻量 TeammateRuntime 桩。"""

    def __init__(self, name: str = "teammate-1") -> None:
        self.spec = _StubTeammateSpec(name)
        self._plan_store = None
        self._task_store = None
        self._base_dir = None
        self._worktree_enabled = False
        self._lead_name = "lead"

    @property
    def runtime_id(self) -> str:
        return f"teammate::{self.spec.name}"

    def build_agent_executor(self, cwd: Any = None) -> Any:
        """返回桩 executor，供 from_executor 路径使用。"""

        class _StubExecutor:
            async def execute(self, task: Any, **kw: Any) -> Any: ...
            async def close(self) -> None: ...

        return _StubExecutor()


class TestDefaultAgentFactory:
    """DefaultAgentFactory 核心行为。"""

    def test_create_without_session(self) -> None:
        factory = DefaultAgentFactory()
        assert factory.session is None

    def test_create_with_session(self, tmp_path) -> None:
        import pytest
        from mcc_core import ToolContext

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        session = SessionContext(
            llm=None,
            registry=None,
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
        )
        factory = DefaultAgentFactory(session)
        assert factory.session is session

    def test_create_executor_from_definition(self, tmp_path) -> None:
        """create_executor 从 AgentDefinition 装配 AgentLoopExecutor。"""
        from mcc_core import ToolContext
        from mcc_core.runtime import AgentDefinition, ModelProfile

        factory = DefaultAgentFactory()
        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        context = FactoryContext(
            llm=MockLlm([single_text_turn("ok")]),
            registry=default_registry(),
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
        )
        definition = AgentDefinition(
            agent_id="a1",
            name="test",
            role="test",
            description="test agent",
            model_profile=ModelProfile(model_id="m1"),
        )
        executor = factory.create_executor(
            definition,
            context,
            runtime_id="r1",
            agent_id="a1",
        )
        assert executor.runtime_id == "r1"
        assert executor.agent_id == "a1"
        assert not executor.is_closed

    @pytest.mark.asyncio
    async def test_create_interactive_from_definition(self, tmp_path) -> None:
        from mcc_core import ToolContext
        from mcc_core.runtime import AgentDefinition, ModelProfile
        from mcc_core.runtime.enums import RuntimeKind
        from mcc_harness.runtime.interactive import InteractiveRuntimeV2

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        session = SessionContext(
            llm=MockLlm([single_text_turn("ok")]),
            registry=default_registry(),
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
        )
        factory = DefaultAgentFactory(session)
        definition = AgentDefinition(
            agent_id="a1",
            name="test",
            role="test",
            description="test agent",
            model_profile=ModelProfile(model_id="m1"),
            runtime_kind=RuntimeKind.INTERACTIVE,
        )
        runtime = await factory.create(definition)
        assert isinstance(runtime, InteractiveRuntimeV2)
        assert runtime.agent_id == "a1"

    @pytest.mark.asyncio
    async def test_create_task_from_definition(self, tmp_path) -> None:
        from mcc_core import ToolContext
        from mcc_core.runtime import AgentDefinition, ModelProfile
        from mcc_core.runtime.enums import RuntimeKind
        from mcc_harness.runtime.task_runtime import TaskRuntime

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        session = SessionContext(
            llm=MockLlm([single_text_turn("ok")]),
            registry=default_registry(),
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
        )
        factory = DefaultAgentFactory(session)
        definition = AgentDefinition(
            agent_id="a2",
            name="task-agent",
            role="worker",
            description="task agent",
            model_profile=ModelProfile(model_id="m1"),
            runtime_kind=RuntimeKind.TASK,
        )
        runtime = await factory.create(definition)
        assert isinstance(runtime, TaskRuntime)
        assert runtime.agent_id == "a2"

    @pytest.mark.asyncio
    async def test_create_persistent_from_definition(self, tmp_path) -> None:
        from mcc_core import ToolContext
        from mcc_core.runtime import AgentDefinition, ModelProfile
        from mcc_core.runtime.enums import RuntimeKind
        from mcc_harness.runtime.persistent import PersistentRuntimeV2

        teammate = _StubTeammate()
        bus = object()
        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        session = SessionContext(
            llm=None,
            registry=None,
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
            teammate=teammate,
            bus=bus,
        )
        factory = DefaultAgentFactory(session)
        definition = AgentDefinition(
            agent_id="a3",
            name="persistent-agent",
            role="teammate",
            description="persistent agent",
            model_profile=ModelProfile(model_id="m1"),
            runtime_kind=RuntimeKind.PERSISTENT,
        )
        runtime = await factory.create(definition)
        assert isinstance(runtime, PersistentRuntimeV2)

    @pytest.mark.asyncio
    async def test_create_remote_raises_not_implemented(self, tmp_path) -> None:
        from mcc_core import ToolContext
        from mcc_core.runtime import AgentDefinition, ModelProfile
        from mcc_core.runtime.enums import RuntimeKind

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        session = SessionContext(
            llm=None,
            registry=None,
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
        )
        factory = DefaultAgentFactory(session)
        definition = AgentDefinition(
            agent_id="a4",
            name="remote",
            role="remote",
            description="remote agent",
            model_profile=ModelProfile(model_id="m1"),
            runtime_kind=RuntimeKind.REMOTE,
        )
        with pytest.raises(NotImplementedError, match="not supported"):
            await factory.create(definition)

    @pytest.mark.asyncio
    async def test_create_without_session_raises_value_error(self) -> None:
        from mcc_core.runtime import AgentDefinition, ModelProfile

        factory = DefaultAgentFactory()
        definition = AgentDefinition(
            agent_id="a1",
            name="test",
            role="test",
            description="test agent",
            model_profile=ModelProfile(model_id="m1"),
        )
        with pytest.raises(ValueError, match="session_context is required"):
            await factory.create(definition)

    @pytest.mark.asyncio
    async def test_create_interactive_without_agent_loop_raises(
        self,
        tmp_path,
    ) -> None:
        from mcc_core import ToolContext
        from mcc_core.runtime import AgentDefinition, ModelProfile

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        session = SessionContext(
            llm=None,
            registry=None,
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
        )
        factory = DefaultAgentFactory(session)
        definition = AgentDefinition(
            agent_id="a1",
            name="test",
            role="test",
            description="test agent",
            model_profile=ModelProfile(model_id="m1"),
        )
        with pytest.raises(ValueError, match="llm is required"):
            await factory.create(definition)

    @pytest.mark.asyncio
    async def test_create_persistent_without_teammate_raises(
        self,
        tmp_path,
    ) -> None:
        from mcc_core import ToolContext
        from mcc_core.runtime import AgentDefinition, ModelProfile
        from mcc_core.runtime.enums import RuntimeKind

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        session = SessionContext(
            llm=None,
            registry=None,
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
        )
        factory = DefaultAgentFactory(session)
        definition = AgentDefinition(
            agent_id="a1",
            name="test",
            role="test",
            description="test agent",
            model_profile=ModelProfile(model_id="m1"),
            runtime_kind=RuntimeKind.PERSISTENT,
        )
        with pytest.raises(ValueError, match="teammate and bus are required"):
            await factory.create(definition)

    @pytest.mark.asyncio
    async def test_create_with_explicit_session_overrides_default(
        self,
        tmp_path,
    ) -> None:
        from mcc_core import ToolContext
        from mcc_core.runtime import AgentDefinition, ModelProfile
        from mcc_harness.runtime.interactive import InteractiveRuntimeV2

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        explicit_session = SessionContext(
            llm=MockLlm([single_text_turn("ok")]),
            registry=default_registry(),
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
        )
        factory = DefaultAgentFactory()
        definition = AgentDefinition(
            agent_id="a1",
            name="test",
            role="test",
            description="test agent",
            model_profile=ModelProfile(model_id="m1"),
        )
        runtime = await factory.create(
            definition,
            session_context=explicit_session,
        )
        assert isinstance(runtime, InteractiveRuntimeV2)


class TestSessionContext:
    """SessionContext 数据类。"""

    def test_required_fields(self, tmp_path) -> None:
        from mcc_core import ToolContext

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        session = SessionContext(
            llm=object(),
            registry=object(),
            tool_context=ctx,
            work_dir=tmp_path,
            config=object(),
        )
        assert session.llm is not None
        assert session.registry is not None
        assert session.tool_context is ctx
        assert session.hooks is None
        assert session.recorder is None
        assert session.coordinator is None

    def test_optional_fields(self, tmp_path) -> None:
        from mcc_core import ToolContext

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        hooks = object()
        session = SessionContext(
            llm=None,
            registry=None,
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
            hooks=hooks,
            recorder=object(),
            coordinator=object(),
        )
        assert session.hooks is hooks
        assert session.recorder is not None
        assert session.coordinator is not None

    def test_v2_fields_default_none(self, tmp_path) -> None:
        from mcc_core import ToolContext

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        session = SessionContext(
            llm=None,
            registry=None,
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
        )
        assert session.teammate is None
        assert session.bus is None

    def test_v2_fields_set(self, tmp_path) -> None:
        from mcc_core import ToolContext

        ctx = ToolContext(cwd=tmp_path, session_id="s1")
        teammate = _StubTeammate()
        bus = object()
        session = SessionContext(
            llm=None,
            registry=None,
            tool_context=ctx,
            work_dir=tmp_path,
            config=None,
            teammate=teammate,
            bus=bus,
        )
        assert session.teammate is teammate
        assert session.bus is bus
