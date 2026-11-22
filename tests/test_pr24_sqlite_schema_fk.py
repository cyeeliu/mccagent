"""PR-24: SQLite Schema 外键与迁移版本。

P1-05: SQLite Schema 缺少外键，Schema Version 没有迁移校验。

修复后预期：
  - attempts 表有 FOREIGN KEY(task_id) REFERENCES tasks(task_id)。
  - assignments 表有 FOREIGN KEY(task_id) 和 FOREIGN KEY(attempt_id)。
  - init() 读取已有 schema_version，数据库版本高于应用版本时 fail closed。
  - 新数据库写入 schema_version。
  - 重复 init() 幂等。
  - 外键约束阻止孤儿 Attempt / Assignment。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from mcc_core.runtime.task_store_sqlite import SqliteTaskStore


def _db_path(tmp_path: Path) -> Path:
    return tmp_path / "tasks.db"


@pytest.fixture
async def store(tmp_path: Path) -> SqliteTaskStore:
    s = SqliteTaskStore(_db_path(tmp_path))
    await s.init()
    return s


class TestSqliteForeignKeyConstraints:
    """外键约束阻止孤儿记录。"""

    async def test_orphan_attempt_rejected(self, tmp_path: Path):
        """不能创建引用不存在 Task 的 Attempt。"""
        s = SqliteTaskStore(_db_path(tmp_path))
        await s.init()
        # 直接用底层连接插入孤儿 attempt
        conn = s._conn  # type: ignore[attr-defined]
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """INSERT INTO attempts
                   (attempt_id, task_id, agent_id, runtime_id, status,
                    idempotency_key, started_at, finished_at, error, summary,
                    output_json, usage_json, cost_usd, artifacts_json, version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "att_1", "nonexistent_task", "agent-1", None, "pending",
                    "key1", None, None, None, None,
                    None, None, None, None, 0,
                ),
            )

    async def test_orphan_assignment_rejected(self, tmp_path: Path):
        """不能创建引用不存在 Task 的 Assignment。"""
        s = SqliteTaskStore(_db_path(tmp_path))
        await s.init()
        conn = s._conn  # type: ignore[attr-defined]
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """INSERT INTO assignments
                   (assignment_id, task_id, attempt_id, agent_id, runtime_id,
                    status, assigned_at, lease_expires_at, completed_at, version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "asg_1", "nonexistent_task", "nonexistent_attempt",
                    "agent-1", None, "pending", "2025-01-01T00:00:00+00:00",
                    None, None, 0,
                ),
            )

    async def test_cascading_delete_not_enabled(
        self,
        store: SqliteTaskStore,
    ):
        """删除 Task 时，如有引用它的 Attempt，应被外键阻止（RESTRICT）。"""
        task = await store.create_task("s", "d")
        await store.create_attempt(task.task_id, "agent-1")
        conn = store._conn  # type: ignore[attr-defined]
        # 尝试删除 task，应被外键约束阻止
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM tasks WHERE task_id = ?", (task.task_id,))


class TestSqliteSchemaVersion:
    """Schema Version 迁移校验。"""

    async def test_new_db_writes_schema_version(self, tmp_path: Path):
        """新数据库 init 后写入 schema_version。"""
        s = SqliteTaskStore(_db_path(tmp_path))
        await s.init()
        conn = s._conn  # type: ignore[attr-defined]
        row = conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'",
        ).fetchone()
        assert row is not None
        assert int(row[0]) >= 1

    async def test_repeated_init_is_idempotent(self, tmp_path: Path):
        """重复 init() 幂等，不报错。"""
        path = _db_path(tmp_path)
        s1 = SqliteTaskStore(path)
        await s1.init()
        await s1.close()
        s2 = SqliteTaskStore(path)
        await s2.init()
        await s2.close()

    async def test_higher_db_version_fails_closed(self, tmp_path: Path):
        """数据库版本高于应用版本时 fail closed。"""
        path = _db_path(tmp_path)
        # 先创建数据库并写入一个更高的版本号
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', '999');
            """,
        )
        conn.close()

        # 用应用版本（1）打开，应 fail closed
        s = SqliteTaskStore(path)
        with pytest.raises(
            RuntimeError,
            match="schema.*version|version.*migrat|fail.*closed|higher",
        ):
            await s.init()

    async def test_foreign_keys_pragma_enabled(self, tmp_path: Path):
        """init 后 PRAGMA foreign_keys=ON。"""
        s = SqliteTaskStore(_db_path(tmp_path))
        await s.init()
        conn = s._conn  # type: ignore[attr-defined]
        result = conn.execute("PRAGMA foreign_keys").fetchone()
        assert result[0] == 1

    async def test_integrity_check_passes(self, tmp_path: Path):
        """init 后 PRAGMA integrity_check = 'ok'。"""
        s = SqliteTaskStore(_db_path(tmp_path))
        await s.init()
        conn = s._conn  # type: ignore[attr-defined]
        result = conn.execute("PRAGMA integrity_check").fetchone()
        assert result[0] == "ok"

    async def test_fk_check_after_init(self, tmp_path: Path):
        """init 后 PRAGMA foreign_key_check 无违规。"""
        s = SqliteTaskStore(_db_path(tmp_path))
        await s.init()
        conn = s._conn  # type: ignore[attr-defined]
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        assert len(violations) == 0
