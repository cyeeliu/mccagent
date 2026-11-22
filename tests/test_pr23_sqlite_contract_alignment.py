"""PR-23: SQLite 状态机与 InMemory Contract 对齐。

P1-03: SQLite 与 InMemoryTaskStore 状态机语义不一致。

已确认差异：
  1. InMemory transition_task() 使用 is_valid_task_transition()；
     SQLite 只检查 from_status 匹配，不调用合法迁移校验。
  2. InMemory claim_task() 允许 PENDING / QUEUED；
     SQLite 只允许 PENDING。
  3. InMemory renew_lease() 检查 task.agent_id == agent_id；
     SQLite 不校验 owner。

修复后预期：
  - SQLite transition_task 拒绝非法状态迁移（如 SUCCEEDED → PENDING）。
  - SQLite claim_task 允许 QUEUED 状态。
  - SQLite renew_lease 校验 owner agent_id，不匹配时抛出 LeaseExpiredError。
  - InMemory 和 SQLite 满足相同状态机契约。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from mcc_core.runtime.enums import TaskStatus
from mcc_core.runtime.errors import InvalidTransitionError, LeaseExpiredError
from mcc_core.runtime.task_store import InMemoryTaskStore
from mcc_core.runtime.task_store_sqlite import SqliteTaskStore

# ----------------------------------------------------------------------
# 辅助
# ----------------------------------------------------------------------

def _sqlite_path(tmp_path: Path) -> Path:
    return tmp_path / "tasks.db"


@pytest.fixture
async def sqlite_store(tmp_path: Path) -> SqliteTaskStore:
    s = SqliteTaskStore(_sqlite_path(tmp_path))
    await s.init()
    return s


@pytest.fixture
async def inmemory_store() -> InMemoryTaskStore:
    return InMemoryTaskStore()


# ----------------------------------------------------------------------
# 1. transition_task 拒绝非法状态迁移
# ----------------------------------------------------------------------

class TestSqliteTransitionTaskRejectsInvalidTransition:
    """SQLite transition_task 必须调用 is_valid_task_transition 校验。"""

    @pytest.mark.parametrize(
        "from_status, to_status",
        [
            (TaskStatus.SUCCEEDED, TaskStatus.PENDING),
            (TaskStatus.SUCCEEDED, TaskStatus.RUNNING),
            (TaskStatus.FAILED, TaskStatus.PENDING),
            (TaskStatus.CANCELLED, TaskStatus.RUNNING),
            (TaskStatus.TIMED_OUT, TaskStatus.PENDING),
        ],
        ids=[
            "succeeded_to_pending",
            "succeeded_to_running",
            "failed_to_pending",
            "cancelled_to_running",
            "timed_out_to_pending",
        ],
    )
    async def test_sqlite_rejects_invalid_transition(
        self,
        sqlite_store: SqliteTaskStore,
        from_status: TaskStatus,
        to_status: TaskStatus,
    ):
        """SQLite 应拒绝终态到非终态的非法迁移。"""
        task = await sqlite_store.create_task("s", "d")
        # 先合法迁移到 from_status
        if from_status is TaskStatus.SUCCEEDED:
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.PENDING, TaskStatus.DISPATCHED,
            )
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.DISPATCHED, TaskStatus.ACCEPTED,
            )
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.ACCEPTED, TaskStatus.RUNNING,
            )
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.RUNNING, TaskStatus.SUCCEEDED,
            )
        elif from_status is TaskStatus.FAILED:
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.PENDING, TaskStatus.DISPATCHED,
            )
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.DISPATCHED, TaskStatus.FAILED,
            )
        elif from_status is TaskStatus.CANCELLED:
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.PENDING, TaskStatus.CANCELLED,
            )
        elif from_status is TaskStatus.TIMED_OUT:
            # PENDING → DISPATCHED → ACCEPTED → RUNNING → TIMED_OUT 是合法路径
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.PENDING, TaskStatus.DISPATCHED,
            )
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.DISPATCHED, TaskStatus.ACCEPTED,
            )
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.ACCEPTED, TaskStatus.RUNNING,
            )
            await sqlite_store.transition_task(
                task.task_id, TaskStatus.RUNNING, TaskStatus.TIMED_OUT,
            )

        with pytest.raises(InvalidTransitionError):
            await sqlite_store.transition_task(
                task.task_id, from_status, to_status,
            )

    async def test_inmemory_also_rejects_same_transitions(
        self,
        inmemory_store: InMemoryTaskStore,
    ):
        """InMemory 同样拒绝 SUCCEEDED → PENDING，作为对照基准。"""
        task = await inmemory_store.create_task("s", "d")
        await inmemory_store.transition_task(
            task.task_id, TaskStatus.PENDING, TaskStatus.DISPATCHED,
        )
        await inmemory_store.transition_task(
            task.task_id, TaskStatus.DISPATCHED, TaskStatus.ACCEPTED,
        )
        await inmemory_store.transition_task(
            task.task_id, TaskStatus.ACCEPTED, TaskStatus.RUNNING,
        )
        await inmemory_store.transition_task(
            task.task_id, TaskStatus.RUNNING, TaskStatus.SUCCEEDED,
        )
        with pytest.raises(InvalidTransitionError):
            await inmemory_store.transition_task(
                task.task_id, TaskStatus.SUCCEEDED, TaskStatus.PENDING,
            )


# ----------------------------------------------------------------------
# 2. claim_task 允许 QUEUED 状态
# ----------------------------------------------------------------------

class TestSqliteClaimQueuedTask:
    """SQLite claim_task 必须允许 QUEUED 状态，与 InMemory 一致。"""

    async def test_sqlite_claims_queued_task(
        self,
        sqlite_store: SqliteTaskStore,
    ):
        """SQLite 应能 claim 处于 QUEUED 状态的 task。"""
        task = await sqlite_store.create_task("s", "d")
        # PENDING → QUEUED 是合法迁移
        await sqlite_store.transition_task(
            task.task_id, TaskStatus.PENDING, TaskStatus.QUEUED,
        )
        claimed = await sqlite_store.claim_task(task.task_id, "agent-1")
        assert claimed.status is TaskStatus.DISPATCHED
        assert claimed.agent_id == "agent-1"
        assert claimed.lease_expires_at is not None

    async def test_inmemory_claims_queued_task(
        self,
        inmemory_store: InMemoryTaskStore,
    ):
        """InMemory 也能 claim QUEUED task，作为对照基准。"""
        task = await inmemory_store.create_task("s", "d")
        await inmemory_store.transition_task(
            task.task_id, TaskStatus.PENDING, TaskStatus.QUEUED,
        )
        claimed = await inmemory_store.claim_task(task.task_id, "agent-1")
        assert claimed.status is TaskStatus.DISPATCHED
        assert claimed.agent_id == "agent-1"

    async def test_sqlite_claim_rejects_running(
        self,
        sqlite_store: SqliteTaskStore,
    ):
        """SQLite claim_task 仍应拒绝非 PENDING/QUEUED 状态。"""
        task = await sqlite_store.create_task("s", "d")
        await sqlite_store.transition_task(
            task.task_id, TaskStatus.PENDING, TaskStatus.DISPATCHED,
        )
        await sqlite_store.transition_task(
            task.task_id, TaskStatus.DISPATCHED, TaskStatus.ACCEPTED,
        )
        with pytest.raises(InvalidTransitionError):
            await sqlite_store.claim_task(task.task_id, "agent-1")


# ----------------------------------------------------------------------
# 3. renew_lease 校验 owner agent_id
# ----------------------------------------------------------------------

class TestSqliteRenewLeaseRejectsWrongAgent:
    """SQLite renew_lease 必须校验 owner agent_id。"""

    async def test_sqlite_renew_lease_rejects_wrong_agent(
        self,
        sqlite_store: SqliteTaskStore,
    ):
        """不同 agent_id 续约应抛出 LeaseExpiredError。"""
        task = await sqlite_store.create_task("s", "d")
        await sqlite_store.claim_task(task.task_id, "agent-1")
        with pytest.raises(LeaseExpiredError):
            await sqlite_store.renew_lease(task.task_id, "agent-2")

    async def test_sqlite_renew_lease_accepts_correct_agent(
        self,
        sqlite_store: SqliteTaskStore,
    ):
        """正确的 agent_id 续约应成功。"""
        task = await sqlite_store.create_task("s", "d")
        await sqlite_store.claim_task(task.task_id, "agent-1")
        renewed = await sqlite_store.renew_lease(task.task_id, "agent-1")
        assert renewed.agent_id == "agent-1"
        assert renewed.lease_expires_at is not None

    async def test_inmemory_renew_lease_rejects_wrong_agent(
        self,
        inmemory_store: InMemoryTaskStore,
    ):
        """InMemory 同样拒绝错误 agent 续约，作为对照基准。"""
        task = await inmemory_store.create_task("s", "d")
        await inmemory_store.claim_task(task.task_id, "agent-1")
        with pytest.raises(LeaseExpiredError):
            await inmemory_store.renew_lease(task.task_id, "agent-2")


# ----------------------------------------------------------------------
# 4. Contract Test — 参数化对所有实现运行
# ----------------------------------------------------------------------

@pytest.fixture
async def contract_store(
    request: pytest.FixtureRequest,
    tmp_path: Path,
):
    """参数化 fixture：返回 InMemory 或 SQLite store。"""
    if request.param == "inmemory":
        return InMemoryTaskStore()
    elif request.param == "sqlite":
        s = SqliteTaskStore(_sqlite_path(tmp_path))
        await s.init()
        return s
    raise ValueError(f"Unknown store type: {request.param}")


@pytest.mark.parametrize(
    "contract_store",
    ["inmemory", "sqlite"],
    ids=["inmemory", "sqlite"],
    indirect=True,
)
class TestTaskStoreContractAllImplementations:
    """所有 TaskStoreProtocol 实现必须满足的状态机契约。"""

    async def test_claim_pending_then_dispatched(
        self,
        contract_store,
    ):
        task = await contract_store.create_task("s", "d")
        claimed = await contract_store.claim_task(task.task_id, "agent-1")
        assert claimed.status is TaskStatus.DISPATCHED

    async def test_claim_queued_then_dispatched(
        self,
        contract_store,
    ):
        task = await contract_store.create_task("s", "d")
        await contract_store.transition_task(
            task.task_id, TaskStatus.PENDING, TaskStatus.QUEUED,
        )
        claimed = await contract_store.claim_task(task.task_id, "agent-1")
        assert claimed.status is TaskStatus.DISPATCHED

    async def test_renew_lease_owner_only(
        self,
        contract_store,
    ):
        task = await contract_store.create_task("s", "d")
        await contract_store.claim_task(task.task_id, "agent-1")
        # 正确 owner 续约成功
        renewed = await contract_store.renew_lease(task.task_id, "agent-1")
        assert renewed.lease_expires_at is not None
        # 错误 owner 续约失败
        with pytest.raises(LeaseExpiredError):
            await contract_store.renew_lease(task.task_id, "agent-2")

    async def test_transition_rejects_invalid(
        self,
        contract_store,
    ):
        task = await contract_store.create_task("s", "d")
        await contract_store.transition_task(
            task.task_id, TaskStatus.PENDING, TaskStatus.DISPATCHED,
        )
        await contract_store.transition_task(
            task.task_id, TaskStatus.DISPATCHED, TaskStatus.ACCEPTED,
        )
        await contract_store.transition_task(
            task.task_id, TaskStatus.ACCEPTED, TaskStatus.RUNNING,
        )
        await contract_store.transition_task(
            task.task_id, TaskStatus.RUNNING, TaskStatus.SUCCEEDED,
        )
        # SUCCEEDED → PENDING 是非法迁移
        with pytest.raises(InvalidTransitionError):
            await contract_store.transition_task(
                task.task_id, TaskStatus.SUCCEEDED, TaskStatus.PENDING,
            )

    async def test_transition_accepts_valid(
        self,
        contract_store,
    ):
        """合法迁移路径 PENDING → QUEUED → DISPATCHED → ACCEPTED → RUNNING → SUCCEEDED。"""
        task = await contract_store.create_task("s", "d")
        await contract_store.transition_task(
            task.task_id, TaskStatus.PENDING, TaskStatus.QUEUED,
        )
        await contract_store.transition_task(
            task.task_id, TaskStatus.QUEUED, TaskStatus.DISPATCHED,
        )
        await contract_store.transition_task(
            task.task_id, TaskStatus.DISPATCHED, TaskStatus.ACCEPTED,
        )
        await contract_store.transition_task(
            task.task_id, TaskStatus.ACCEPTED, TaskStatus.RUNNING,
        )
        await contract_store.transition_task(
            task.task_id, TaskStatus.RUNNING, TaskStatus.SUCCEEDED,
        )
        task_final = await contract_store.get_task(task.task_id)
        assert task_final is not None
        assert task_final.status is TaskStatus.SUCCEEDED
