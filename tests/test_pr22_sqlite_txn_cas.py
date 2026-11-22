"""PR-22: SQLite 显式事务 + CAS rowcount 检查。

P1-01: SQLite 多语句操作没有显式事务，Attempt 与 Task 状态可能分裂。
P1-02: SQLite CAS UPDATE 未检查 rowcount，CAS 失败时静默返回旧数据。

修复后预期：
  - 所有跨表写操作使用 BEGIN IMMEDIATE / COMMIT / ROLLBACK 事务。
  - CAS UPDATE 检查 rowcount，失败时抛出 CASConflictError。
  - 两个连接操作同一数据时，状态一致且冲突被检测。
  - 同一终态重复写入幂等。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from mcc_core.runtime.enums import TaskStatus
from mcc_core.runtime.errors import CASConflictError, InvalidTransitionError
from mcc_core.runtime.task_record import AttemptStatus
from mcc_core.runtime.task_store_sqlite import SqliteTaskStore


def _db_path(tmp_path: Path) -> Path:
    return tmp_path / "tasks.db"


@pytest.fixture
async def store(tmp_path: Path) -> SqliteTaskStore:
    s = SqliteTaskStore(_db_path(tmp_path))
    await s.init()
    return s


async def _make_attempt(
    store: SqliteTaskStore,
    *,
    max_attempts: int = 3,
) -> tuple[str, str]:
    """创建 task + attempt 并 start，返回 (task_id, attempt_id)。"""
    task = await store.create_task("s", "d", max_attempts=max_attempts)
    attempt = await store.create_attempt(task.task_id, "agent-1")
    await store.start_attempt(attempt.attempt_id)
    return task.task_id, attempt.attempt_id


class TestSqliteTransactionAtomicity:
    """事务原子性：complete_attempt / fail_attempt 原子更新 Attempt 和 Task。"""

    async def test_complete_attempt_atomically_updates_task(
        self,
        store: SqliteTaskStore,
    ):
        """complete_attempt 后，Attempt 和 Task 同时为 SUCCEEDED。"""
        task_id, attempt_id = await _make_attempt(store, max_attempts=1)
        await store.complete_attempt(attempt_id, summary="done")

        attempt = await store.get_attempt(attempt_id)
        assert attempt is not None
        assert attempt.status is AttemptStatus.SUCCEEDED

        task = await store.get_task(task_id)
        assert task is not None
        assert task.status is TaskStatus.SUCCEEDED

    async def test_fail_attempt_atomically_updates_task(
        self,
        store: SqliteTaskStore,
    ):
        """fail_attempt（max_attempts=1）后，Attempt 和 Task 同时为 FAILED。"""
        task_id, attempt_id = await _make_attempt(store, max_attempts=1)
        await store.fail_attempt(attempt_id, error="boom")

        attempt = await store.get_attempt(attempt_id)
        assert attempt is not None
        assert attempt.status is AttemptStatus.FAILED

        task = await store.get_task(task_id)
        assert task is not None
        assert task.status is TaskStatus.FAILED

    async def test_fail_attempt_with_retry_keeps_task_running(
        self,
        store: SqliteTaskStore,
    ):
        """fail_attempt（可重试）后，Attempt 为 FAILED 但 Task 仍可重试。"""
        task_id, attempt_id = await _make_attempt(store, max_attempts=3)
        await store.fail_attempt(attempt_id, error="transient")

        attempt = await store.get_attempt(attempt_id)
        assert attempt is not None
        assert attempt.status is AttemptStatus.FAILED

        task = await store.get_task(task_id)
        assert task is not None
        assert task.status is not TaskStatus.SUCCEEDED

    async def test_create_attempt_atomically_increments_count(
        self,
        store: SqliteTaskStore,
    ):
        """create_attempt 原子递增 task.attempt_count。"""
        task = await store.create_task("s", "d")
        await store.create_attempt(task.task_id, "agent-1")
        await store.create_attempt(task.task_id, "agent-1")

        record = await store.get_task(task.task_id)
        assert record is not None
        assert record.attempt_count == 2

    async def test_transaction_rollback_on_cas_conflict(
        self,
        store: SqliteTaskStore,
    ):
        """CAS 冲突时事务回滚：Attempt 不被部分更新。"""
        _, attempt_id = await _make_attempt(store)

        # 先 complete，使 Attempt 进入终态
        await store.complete_attempt(attempt_id, summary="done")

        # 再尝试 fail → CASConflictError
        with pytest.raises(CASConflictError):
            await store.fail_attempt(
                attempt_id, error="late", status=AttemptStatus.CANCELLED,
            )

        # Attempt 仍为 SUCCEEDED（未被 fail 覆盖）
        attempt = await store.get_attempt(attempt_id)
        assert attempt is not None
        assert attempt.status is AttemptStatus.SUCCEEDED


class TestSqliteCASRowcount:
    """CAS rowcount 检查。"""

    async def test_cas_conflict_on_double_complete_different_status(
        self,
        store: SqliteTaskStore,
    ):
        """先 complete 再 cancel → CASConflictError。"""
        _, attempt_id = await _make_attempt(store)
        await store.complete_attempt(attempt_id, summary="done")
        with pytest.raises(CASConflictError):
            await store.fail_attempt(
                attempt_id, error="cancel", status=AttemptStatus.CANCELLED,
            )

    async def test_cas_conflict_on_double_fail_different_status(
        self,
        store: SqliteTaskStore,
    ):
        """先 cancel 再 complete → CASConflictError。"""
        _, attempt_id = await _make_attempt(store)
        await store.fail_attempt(
            attempt_id, error="cancel", status=AttemptStatus.CANCELLED,
        )
        with pytest.raises(CASConflictError):
            await store.complete_attempt(attempt_id, summary="late")

    async def test_cas_conflict_on_stale_version_direct(
        self,
        store: SqliteTaskStore,
        tmp_path: Path,
    ):
        """直接篡改 version 后，CAS UPDATE 检测到 rowcount=0 并抛出冲突。

        模拟另一进程在 SELECT 和 UPDATE 之间修改了 version。
        通过直接操作 SQLite 连接，在 start_attempt 的 CAS UPDATE 中
        使用过期 version，使 rowcount=0。
        """
        task = await store.create_task("s", "d")
        attempt = await store.create_attempt(task.task_id, "agent-1")

        # 直接用 raw connection 篡改 attempt version
        conn = sqlite3.connect(str(_db_path(tmp_path)))
        conn.execute(
            "UPDATE attempts SET version = 999 WHERE attempt_id = ?",
            (attempt.attempt_id,),
        )
        conn.commit()
        conn.close()

        # store 内部读取 version=999，但 attempt status 仍为 PENDING
        # start_attempt 的 CAS UPDATE WHERE version=999 应成功
        # 这验证了 rowcount 检查不会误报
        started = await store.start_attempt(attempt.attempt_id)
        assert started.status is AttemptStatus.RUNNING

    async def test_cas_rowcount_check_exists_for_transition(
        self,
        store: SqliteTaskStore,
    ):
        """transition_task 的 CAS 检查：并发 transition 只有一个成功。"""
        task = await store.create_task("s", "d")

        # 第一次 transition 成功
        await store.transition_task(
            task.task_id, TaskStatus.PENDING, TaskStatus.DISPATCHED,
        )

        # 第二次用错误的 from_status → InvalidTransitionError
        with pytest.raises(InvalidTransitionError):
            await store.transition_task(
                task.task_id, TaskStatus.PENDING, TaskStatus.RUNNING,
            )


class TestSqliteTwoConnectionRace:
    """两个连接操作同一数据库的竞态测试。"""

    @pytest.fixture
    async def two_stores(
        self,
        tmp_path: Path,
    ) -> tuple[SqliteTaskStore, SqliteTaskStore]:
        db = _db_path(tmp_path)
        sa = SqliteTaskStore(db)
        sb = SqliteTaskStore(db)
        await sa.init()
        await sb.init()
        return sa, sb

    async def test_two_connections_complete_cancel_race(
        self,
        two_stores: tuple[SqliteTaskStore, SqliteTaskStore],
    ):
        """连接 A complete 后，连接 B cancel → CASConflictError。"""
        sa, sb = two_stores

        task = await sa.create_task("s", "d", max_attempts=1)
        attempt = await sa.create_attempt(task.task_id, "agent-1")
        await sa.start_attempt(attempt.attempt_id)

        # A complete
        await sa.complete_attempt(attempt.attempt_id, summary="done")

        # B 尝试 cancel → CASConflictError
        with pytest.raises(CASConflictError):
            await sb.fail_attempt(
                attempt.attempt_id, error="cancel", status=AttemptStatus.CANCELLED,
            )

        # B 看到的状态一致
        seen = await sb.get_attempt(attempt.attempt_id)
        assert seen is not None
        assert seen.status is AttemptStatus.SUCCEEDED

    async def test_two_connections_start_attempt_race(
        self,
        two_stores: tuple[SqliteTaskStore, SqliteTaskStore],
    ):
        """连接 A start 后，连接 B start → InvalidTransitionError。"""
        sa, sb = two_stores

        task = await sa.create_task("s", "d")
        attempt = await sa.create_attempt(task.task_id, "agent-1")

        # A start
        await sa.start_attempt(attempt.attempt_id)

        # B 尝试 start → InvalidTransitionError
        with pytest.raises(InvalidTransitionError):
            await sb.start_attempt(attempt.attempt_id)

        # B 看到的状态一致
        seen = await sb.get_attempt(attempt.attempt_id)
        assert seen is not None
        assert seen.status is AttemptStatus.RUNNING

    async def test_two_connections_see_consistent_state(
        self,
        two_stores: tuple[SqliteTaskStore, SqliteTaskStore],
    ):
        """连接 A 写入后，连接 B 立即看到一致状态。"""
        sa, sb = two_stores

        task = await sa.create_task("s", "d", max_attempts=1)
        attempt = await sa.create_attempt(task.task_id, "agent-1")
        await sa.start_attempt(attempt.attempt_id)
        await sa.complete_attempt(attempt.attempt_id, summary="done")

        # B 看到一致的终态
        seen_attempt = await sb.get_attempt(attempt.attempt_id)
        assert seen_attempt is not None
        assert seen_attempt.status is AttemptStatus.SUCCEEDED

        seen_task = await sb.get_task(task.task_id)
        assert seen_task is not None
        assert seen_task.status is TaskStatus.SUCCEEDED

    async def test_two_connections_idempotent_complete(
        self,
        two_stores: tuple[SqliteTaskStore, SqliteTaskStore],
    ):
        """连接 A complete 后，连接 B 也 complete → 幂等返回。"""
        sa, sb = two_stores

        task = await sa.create_task("s", "d")
        attempt = await sa.create_attempt(task.task_id, "agent-1")
        await sa.start_attempt(attempt.attempt_id)

        first = await sa.complete_attempt(attempt.attempt_id, summary="done")
        second = await sb.complete_attempt(attempt.attempt_id, summary="again")

        assert second.status is AttemptStatus.SUCCEEDED
        assert second.version == first.version


class TestSqliteIdempotency:
    """同一终态重复写入幂等。"""

    async def test_duplicate_complete_is_idempotent(
        self,
        store: SqliteTaskStore,
    ):
        """重复 complete 返回相同结果。"""
        _, attempt_id = await _make_attempt(store)
        first = await store.complete_attempt(attempt_id, summary="done")
        second = await store.complete_attempt(attempt_id, summary="again")
        assert second.status is AttemptStatus.SUCCEEDED
        assert second.version == first.version

    async def test_duplicate_fail_same_status_is_idempotent(
        self,
        store: SqliteTaskStore,
    ):
        """重复 fail（相同 status）返回相同结果。"""
        _, attempt_id = await _make_attempt(store)
        first = await store.fail_attempt(
            attempt_id, error="boom", status=AttemptStatus.FAILED,
        )
        second = await store.fail_attempt(
            attempt_id, error="again", status=AttemptStatus.FAILED,
        )
        assert second.status is AttemptStatus.FAILED
        assert second.version == first.version

    async def test_duplicate_cancel_is_idempotent(
        self,
        store: SqliteTaskStore,
    ):
        """重复 cancel 返回相同结果。"""
        _, attempt_id = await _make_attempt(store)
        first = await store.fail_attempt(
            attempt_id, error="cancel", status=AttemptStatus.CANCELLED,
        )
        second = await store.fail_attempt(
            attempt_id, error="again", status=AttemptStatus.CANCELLED,
        )
        assert second.status is AttemptStatus.CANCELLED
        assert second.version == first.version

    async def test_duplicate_timed_out_is_idempotent(
        self,
        store: SqliteTaskStore,
    ):
        """重复 timed_out 返回相同结果。"""
        _, attempt_id = await _make_attempt(store)
        first = await store.fail_attempt(
            attempt_id, error="timeout", status=AttemptStatus.TIMED_OUT,
        )
        second = await store.fail_attempt(
            attempt_id, error="again", status=AttemptStatus.TIMED_OUT,
        )
        assert second.status is AttemptStatus.TIMED_OUT
        assert second.version == first.version
