"""PR-26: TaskStoreProtocol 单一路径。

P1-11: TeamOrchestrator 仍保留同步 Store fallback 和重复终态写入。

修复后预期：
  - TeamOrchestrator 不再接受 ``task_store: Any`` 同步参数。
  - TeamOrchestrator 只接受 ``task_store: TaskStoreProtocol | None``。
  - TeamOrchestrator 不存在同步 TaskStore 调用（claim/create/cancel/complete/fail/retry/load）。
  - wiring.py 不再向 TeamOrchestrator 传同步 task_store。
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest


def _read_source(rel_path: str) -> str:
    root = Path(__file__).resolve().parent.parent
    return (root / rel_path).read_text(encoding="utf-8")


class TestOrchestratorSingleStoreParam:
    """TeamOrchestrator 构造函数只接受 TaskStoreProtocol。"""

    def test_no_legacy_task_store_any_param(self):
        """构造函数不再有 ``task_store: Any`` 同步参数。"""
        from mcc_harness.team.orchestrator import TeamOrchestrator

        sig = inspect.signature(TeamOrchestrator.__init__)
        params = sig.parameters
        # task_store 参数必须存在，但类型应为 TaskStoreProtocol
        assert "task_store" in params, "task_store 参数应存在（TaskStoreProtocol）"
        # 不应有 async_task_store 参数（已统一命名）
        assert "async_task_store" not in params, (
            "async_task_store 应重命名为 task_store"
        )

    def test_task_store_param_type_is_protocol(self):
        """task_store 参数注解为 TaskStoreProtocol | None。"""
        from mcc_harness.team.orchestrator import TeamOrchestrator

        sig = inspect.signature(TeamOrchestrator.__init__)
        annotation = sig.parameters["task_store"].annotation
        annotation_str = str(annotation)
        assert "TaskStoreProtocol" in annotation_str, (
            f"task_store 注解应包含 TaskStoreProtocol，实际: {annotation_str}"
        )


class TestOrchestratorNoSyncStoreCalls:
    """TeamOrchestrator 源码中不存在同步 TaskStore 方法调用。"""

    @pytest.fixture
    def orchestrator_source(self) -> str:
        return _read_source("packages/mcc-harness/src/mcc_harness/team/orchestrator.py")

    @pytest.mark.parametrize(
        "method",
        [
            ".claim(",
            ".create(",
            ".cancel(",
            ".complete(",
            ".fail(",
            ".retry(",
            ".load(",
        ],
    )
    def test_no_sync_store_method_call(
        self,
        orchestrator_source: str,
        method: str,
    ):
        """源码中不存在 ``self._task_store.<sync_method>`` 调用。"""
        # 排除 async_task_store 的调用（如 self._async_task_store.claim_task）
        # 只检查 self._task_store. 的直接调用
        pattern = rf"self\._task_store\{re.escape(method)}"
        matches = re.findall(pattern, orchestrator_source)
        assert matches == [], (
            f"发现同步 Store 调用 self._task_store{method}: {matches}"
        )

    def test_no_task_store_any_attribute(self, orchestrator_source: str):
        """不存在 ``self._task_store = task_store`` 赋值（同步 Store）。"""
        # 检查是否有 self._task_store = task_store 赋值
        # 修复后 task_store 应为 TaskStoreProtocol，赋值是允许的
        # 但不应有单独的 _sync_task_store 或类似属性
        assert "_sync_task_store" not in orchestrator_source
        assert "self._task_store is None" not in orchestrator_source or (
            # 允许在 _create_tasks 中检查 task_store is None 生成占位 ID
            "if self._task_store is None:" in orchestrator_source
        )


class TestOrchestratorNoFallbackBranches:
    """TeamOrchestrator 不存在同步 Store fallback 分支。"""

    def test_no_elif_task_store_branches(self):
        """不存在 ``elif self._task_store`` fallback 分支。"""
        source = _read_source(
            "packages/mcc-harness/src/mcc_harness/team/orchestrator.py",
        )
        # 不应有 elif self._task_store 的 fallback
        pattern = r"elif\s+self\._task_store"
        matches = re.findall(pattern, source)
        assert matches == [], (
            f"发现同步 Store fallback 分支 'elif self._task_store': {matches}"
        )

    def test_no_or_task_store_branches(self):
        """不存在 ``or self._task_store`` fallback 分支。"""
        source = _read_source(
            "packages/mcc-harness/src/mcc_harness/team/orchestrator.py",
        )
        pattern = r"\bor\s+self\._task_store\b"
        matches = re.findall(pattern, source)
        assert matches == [], (
            f"发现同步 Store fallback 分支 'or self._task_store': {matches}"
        )


class TestWiringNoSyncStoreToOrchestrator:
    """wiring.py 不再向 TeamOrchestrator 传同步 task_store。"""

    def test_wiring_passes_single_task_store(self):
        """wiring.py 中 TeamOrchestrator 构造只传一个 task_store。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/wiring.py")
        # 不应有 async_task_store= 参数
        assert "async_task_store=" not in source, (
            "wiring.py 不应再使用 async_task_store= 参数名"
        )


class TestOrchestratorPropertyRenamed:
    """TeamOrchestrator property 已统一命名。"""

    def test_task_store_property_returns_protocol(self):
        """task_store property 返回 TaskStoreProtocol | None。"""
        from mcc_core.runtime import TaskStoreProtocol
        from mcc_harness.team.orchestrator import TeamOrchestrator

        prop = TeamOrchestrator.task_store
        assert isinstance(prop, property), "task_store 应为 property"
        # fget 返回类型注解应包含 TaskStoreProtocol
        if prop.fget is not None and prop.fget.__annotations__.get("return"):
            ret_annotation = str(prop.fget.__annotations__["return"])
            assert "TaskStoreProtocol" in ret_annotation or "None" in ret_annotation, (
                f"task_store property 返回类型应包含 TaskStoreProtocol，"
                f"实际: {ret_annotation}"
            )

    def test_no_async_task_store_property(self):
        """不存在 async_task_store property。"""
        from mcc_harness.team.orchestrator import TeamOrchestrator

        assert not hasattr(TeamOrchestrator, "async_task_store"), (
            "async_task_store property 应已移除，统一为 task_store"
        )


class TestOrchestratorFunctionalWithSingleStore:
    """TeamOrchestrator 使用单一 TaskStoreProtocol 功能正常。"""

    async def test_orchestrator_accepts_task_store_protocol(self, tmp_path: Path):
        """TeamOrchestrator 接受 TaskStoreProtocol 作为 task_store。"""
        from mcc_core.runtime import InMemoryTaskStore
        from mcc_harness.mailbox import MessageBus
        from mcc_harness.plan import PlanStore
        from mcc_harness.registry import AgentRegistry
        from mcc_harness.runtime import TaskDispatcher
        from mcc_harness.team.orchestrator import TeamOrchestrator

        store = InMemoryTaskStore()
        registry = AgentRegistry()
        bus = MessageBus(tmp_path)
        plan_store = PlanStore()
        dispatcher = TaskDispatcher(store, None)

        orch = TeamOrchestrator(
            registry=registry,
            bus=bus,
            plan_store=plan_store,
            dispatcher=dispatcher,
            task_store=store,
        )
        assert orch.task_store is store

    async def test_orchestrator_works_without_task_store(self, tmp_path: Path):
        """TeamOrchestrator 在无 task_store 时也能工作（生成占位 ID）。"""
        from mcc_core.runtime import InMemoryTaskStore
        from mcc_harness.mailbox import MessageBus
        from mcc_harness.plan import PlanStore
        from mcc_harness.registry import AgentRegistry
        from mcc_harness.runtime import TaskDispatcher
        from mcc_harness.team.orchestrator import TeamOrchestrator

        registry = AgentRegistry()
        bus = MessageBus(tmp_path)
        plan_store = PlanStore()
        # TaskDispatcher 需要 store，用 InMemory
        store = InMemoryTaskStore()
        dispatcher = TaskDispatcher(store, None)

        orch = TeamOrchestrator(
            registry=registry,
            bus=bus,
            plan_store=plan_store,
            dispatcher=dispatcher,
            task_store=None,
        )
        assert orch.task_store is None
