"""PR-27: TeamOrchestrator 创建 Task 时持久化 run_id / blocked_by。

P1-08: _create_tasks 调用 async store 时只传入 subject/description/priority，
未传 run_id 和 blocked_by。

修复后预期：
  - _create_tasks(run, specs) 写入 run_id 到 TaskRecord。
  - TaskSpec.blocked_by（subject 字符串）被映射为 TaskId 并持久化到 TaskRecord.blocked_by。
  - list_tasks(run_id=...) 能查询完整 TeamRun 任务。
  - 数据库 blocked_by 能完整重建 DAG。
  - TaskStoreProtocol 新增 set_task_dependencies 方法。
"""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

import pytest
from mcc_core.runtime.task_record import TaskRecord, TaskStatus
from mcc_core.runtime.task_store import InMemoryTaskStore, TaskStoreProtocol


def _make_orchestrator(store, tmp_path):
    """构造 TeamOrchestrator 实例用于测试。"""
    from mcc_harness.mailbox import MessageBus
    from mcc_harness.plan import PlanStore
    from mcc_harness.registry import AgentRegistry
    from mcc_harness.runtime import TaskDispatcher
    from mcc_harness.team.orchestrator import TeamOrchestrator

    registry = AgentRegistry()
    bus = MessageBus(tmp_path)
    plan_store = PlanStore()
    dispatcher = TaskDispatcher(store, None)
    return TeamOrchestrator(
        registry=registry,
        bus=bus,
        plan_store=plan_store,
        dispatcher=dispatcher,
        task_store=store,
    )


class TestSetTaskDependenciesProtocol:
    """TaskStoreProtocol 新增 set_task_dependencies 方法。"""

    def test_protocol_has_set_task_dependencies(self):
        """TaskStoreProtocol 应声明 set_task_dependencies。"""
        assert hasattr(TaskStoreProtocol, "set_task_dependencies"), (
            "TaskStoreProtocol 应声明 set_task_dependencies 方法"
        )

    def test_inmemory_has_set_task_dependencies(self):
        """InMemoryTaskStore 应实现 set_task_dependencies。"""
        store = InMemoryTaskStore()
        assert hasattr(store, "set_task_dependencies"), (
            "InMemoryTaskStore 应实现 set_task_dependencies"
        )


class TestInMemorySetTaskDependencies:
    """InMemoryTaskStore.set_task_dependencies 行为测试。"""

    @pytest.fixture
    def store(self) -> InMemoryTaskStore:
        return InMemoryTaskStore()

    @pytest.mark.asyncio
    async def test_set_dependencies_updates_blocked_by(
        self, store: InMemoryTaskStore
    ):
        """set_task_dependencies 更新 TaskRecord.blocked_by。"""
        t1 = await store.create_task("task-1", "desc-1")
        t2 = await store.create_task("task-2", "desc-2")
        t3 = await store.create_task("task-3", "desc-3")

        await store.set_task_dependencies(t3.task_id, {t1.task_id, t2.task_id})

        updated = await store.get_task(t3.task_id)
        assert updated is not None
        assert updated.blocked_by == {t1.task_id, t2.task_id}

    @pytest.mark.asyncio
    async def test_set_dependencies_overwrites_existing(
        self, store: InMemoryTaskStore
    ):
        """set_task_dependencies 覆盖已有 blocked_by。"""
        t1 = await store.create_task("task-1", "desc-1")
        t2 = await store.create_task("task-2", "desc-2")
        t3 = await store.create_task(
            "task-3", "desc-3", blocked_by={t1.task_id}
        )

        await store.set_task_dependencies(t3.task_id, {t2.task_id})

        updated = await store.get_task(t3.task_id)
        assert updated is not None
        assert updated.blocked_by == {t2.task_id}

    @pytest.mark.asyncio
    async def test_set_dependencies_empty_clears(
        self, store: InMemoryTaskStore
    ):
        """set_task_dependencies 传空集合清除依赖。"""
        t1 = await store.create_task("task-1", "desc-1")
        t2 = await store.create_task(
            "task-2", "desc-2", blocked_by={t1.task_id}
        )

        await store.set_task_dependencies(t2.task_id, set())

        updated = await store.get_task(t2.task_id)
        assert updated is not None
        assert updated.blocked_by == set()

    @pytest.mark.asyncio
    async def test_set_dependencies_nonexistent_raises(
        self, store: InMemoryTaskStore
    ):
        """set_task_dependencies 对不存在的 task_id 抛异常。"""
        from mcc_core.runtime.errors import TaskNotFoundError

        with pytest.raises(TaskNotFoundError):
            await store.set_task_dependencies("nonexistent", {"dep-1"})


class TestSqliteSetTaskDependencies:
    """SqliteTaskStore.set_task_dependencies 行为测试。"""

    @pytest.fixture
    def store(self):
        from mcc_core.runtime.task_store_sqlite import SqliteTaskStore

        s = SqliteTaskStore(":memory:")
        yield s

    @pytest.mark.asyncio
    async def test_sqlite_set_dependencies(self, store):
        """SqliteTaskStore.set_task_dependencies 更新 blocked_by。"""
        await store.init()
        t1 = await store.create_task("task-1", "desc-1")
        t2 = await store.create_task("task-2", "desc-2")
        t3 = await store.create_task("task-3", "desc-3")

        await store.set_task_dependencies(t3.task_id, {t1.task_id, t2.task_id})

        updated = await store.get_task(t3.task_id)
        assert updated is not None
        assert updated.blocked_by == {t1.task_id, t2.task_id}

    @pytest.mark.asyncio
    async def test_sqlite_set_dependencies_persists_across_query(
        self, store
    ):
        """set_task_dependencies 持久化后 list_tasks 能查到。"""
        await store.init()
        t1 = await store.create_task("task-1", "desc-1", run_id="run-001")
        t2 = await store.create_task("task-2", "desc-2", run_id="run-001")

        await store.set_task_dependencies(t2.task_id, {t1.task_id})

        tasks = await store.list_tasks(run_id="run-001")
        t2_record = next(t for t in tasks if t.task_id == t2.task_id)
        assert t2_record.blocked_by == {t1.task_id}


class TestAdapterSetTaskDependencies:
    """TaskStoreAdapter.set_task_dependencies 行为测试。"""

    @pytest.fixture
    def adapter(self, tmp_path: Path):
        from mcc_harness.runtime.task_store_adapter import TaskStoreAdapter
        from mcc_tools.task import TaskStore

        return TaskStoreAdapter(TaskStore(tmp_path))

    @pytest.mark.asyncio
    async def test_adapter_set_dependencies(self, adapter):
        """TaskStoreAdapter.set_task_dependencies 更新 blocked_by。"""
        t1 = await adapter.create_task("task-1", "desc-1")
        t2 = await adapter.create_task("task-2", "desc-2")

        await adapter.set_task_dependencies(t2.task_id, {t1.task_id})

        updated = await adapter.get_task(t2.task_id)
        assert updated is not None
        assert updated.blocked_by == {t1.task_id}


class TestCreateTasksPersistsRunIdAndBlockedBy:
    """_create_tasks 持久化 run_id 和 blocked_by。"""

    @pytest.fixture
    def store(self) -> InMemoryTaskStore:
        return InMemoryTaskStore()

    @pytest.mark.asyncio
    async def test_create_tasks_sets_run_id(
        self, store: InMemoryTaskStore, tmp_path: Path
    ):
        """_create_tasks 创建的任务有 run_id。"""
        from mcc_harness.team.orchestrator import TaskSpec, Team, TeamRun

        orch = _make_orchestrator(store, tmp_path)
        specs = [
            TaskSpec(subject="task-A", description="desc-A"),
            TaskSpec(subject="task-B", description="desc-B"),
        ]

        team = Team(team_id="team-1", name="test-team", lead_agent_id="lead-1")
        run = TeamRun(run_id="run-test-001", team=team, objective="test")

        task_ids = await orch._create_tasks(run, specs)
        assert len(task_ids) == 2

        for tid in task_ids:
            task = await store.get_task(tid)
            assert task is not None
            assert task.run_id == "run-test-001"

    @pytest.mark.asyncio
    async def test_create_tasks_maps_blocked_by_subjects_to_task_ids(
        self, store: InMemoryTaskStore, tmp_path: Path
    ):
        """_create_tasks 将 TaskSpec.blocked_by 的 subject 映射为 task_id。"""
        from mcc_harness.team.orchestrator import TaskSpec, Team, TeamRun

        orch = _make_orchestrator(store, tmp_path)
        specs = [
            TaskSpec(subject="task-A", description="desc-A"),
            TaskSpec(subject="task-B", description="desc-B"),
            TaskSpec(
                subject="task-C",
                description="desc-C",
                blocked_by=("task-A", "task-B"),
            ),
        ]

        team = Team(team_id="team-1", name="test-team", lead_agent_id="lead-1")
        run = TeamRun(run_id="run-test-002", team=team, objective="test")

        task_ids = await orch._create_tasks(run, specs)
        assert len(task_ids) == 3

        # task-C 依赖 task-A 和 task-B
        task_c = await store.get_task(task_ids[2])
        assert task_c is not None
        assert task_ids[0] in task_c.blocked_by
        assert task_ids[1] in task_c.blocked_by
        assert len(task_c.blocked_by) == 2

    @pytest.mark.asyncio
    async def test_create_tasks_no_dependencies(
        self, store: InMemoryTaskStore, tmp_path: Path
    ):
        """无 blocked_by 的任务 blocked_by 为空集合。"""
        from mcc_harness.team.orchestrator import TaskSpec, Team, TeamRun

        orch = _make_orchestrator(store, tmp_path)
        specs = [
            TaskSpec(subject="task-A", description="desc-A"),
            TaskSpec(subject="task-B", description="desc-B"),
        ]

        team = Team(team_id="team-1", name="test-team", lead_agent_id="lead-1")
        run = TeamRun(run_id="run-test-003", team=team, objective="test")

        task_ids = await orch._create_tasks(run, specs)

        for tid in task_ids:
            task = await store.get_task(tid)
            assert task is not None
            assert task.blocked_by == set()

    @pytest.mark.asyncio
    async def test_list_tasks_by_run_id(
        self, store: InMemoryTaskStore, tmp_path: Path
    ):
        """list_tasks(run_id=...) 能查询完整 TeamRun 任务。"""
        from mcc_harness.team.orchestrator import TaskSpec, Team, TeamRun

        orch = _make_orchestrator(store, tmp_path)
        specs = [
            TaskSpec(subject="task-A", description="desc-A"),
            TaskSpec(subject="task-B", description="desc-B"),
            TaskSpec(subject="task-C", description="desc-C"),
        ]

        team = Team(team_id="team-1", name="test-team", lead_agent_id="lead-1")
        run = TeamRun(run_id="run-test-004", team=team, objective="test")

        await orch._create_tasks(run, specs)

        tasks = await store.list_tasks(run_id="run-test-004")
        assert len(tasks) == 3
        subjects = {t.subject for t in tasks}
        assert subjects == {"task-A", "task-B", "task-C"}

    @pytest.mark.asyncio
    async def test_dag_reconstructable_from_store(
        self, store: InMemoryTaskStore, tmp_path: Path
    ):
        """数据库 blocked_by 能完整重建 DAG。"""
        from mcc_harness.team.orchestrator import TaskSpec, Team, TeamRun

        orch = _make_orchestrator(store, tmp_path)
        specs = [
            TaskSpec(subject="root", description="root"),
            TaskSpec(
                subject="child-1",
                description="child-1",
                blocked_by=("root",),
            ),
            TaskSpec(
                subject="child-2",
                description="child-2",
                blocked_by=("root",),
            ),
            TaskSpec(
                subject="grandchild",
                description="grandchild",
                blocked_by=("child-1", "child-2"),
            ),
        ]

        team = Team(team_id="team-1", name="test-team", lead_agent_id="lead-1")
        run = TeamRun(run_id="run-dag-001", team=team, objective="test")

        task_ids = await orch._create_tasks(run, specs)

        # 从 store 重建 DAG
        subject_to_id: dict[str, str] = {}
        for tid in task_ids:
            task = await store.get_task(tid)
            assert task is not None
            subject_to_id[task.subject] = tid

        # 验证 grandchild 依赖 child-1 和 child-2
        gc = await store.get_task(subject_to_id["grandchild"])
        assert gc is not None
        assert subject_to_id["child-1"] in gc.blocked_by
        assert subject_to_id["child-2"] in gc.blocked_by

        # 验证 child-1 和 child-2 依赖 root
        c1 = await store.get_task(subject_to_id["child-1"])
        assert c1 is not None
        assert subject_to_id["root"] in c1.blocked_by

        c2 = await store.get_task(subject_to_id["child-2"])
        assert c2 is not None
        assert subject_to_id["root"] in c2.blocked_by

        # root 无依赖
        root = await store.get_task(subject_to_id["root"])
        assert root is not None
        assert root.blocked_by == set()


class TestCreateTasksSignature:
    """_create_tasks 签名应接受 run 参数。"""

    def test_create_tasks_accepts_run_param(self):
        """_create_tasks 第一个参数应为 run（TeamRun）。"""
        from mcc_harness.team.orchestrator import TeamOrchestrator

        sig = inspect.signature(TeamOrchestrator._create_tasks)
        params = list(sig.parameters.keys())
        # self, run, specs
        assert len(params) >= 3, f"_create_tasks 应接受 (self, run, specs)，实际: {params}"
        assert params[1] == "run", (
            f"_create_tasks 第二个参数应为 'run'，实际: {params[1]}"
        )
