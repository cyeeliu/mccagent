"""PR-25: SQLite 生产 Wiring。

P1-04: 新增 SQLite TaskStore 没有接入生产 Wiring，生产仍使用 JSON TaskStoreAdapter。

修复后预期：
  - SqliteTaskStore 从 mcc_core.runtime 正式导出。
  - SqliteTaskStore 提供 init_sync() / close_sync() 同步方法。
  - _wire_team 使用 SqliteTaskStore 作为 async_task_store。
  - AgentApplication 接受 task_store 参数并在 shutdown 时关闭。
  - 生产路径不再使用 InMemoryTaskStore 或 TaskStoreAdapter 作为 async_task_store。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


def _read_source(rel_path: str) -> str:
    root = Path(__file__).resolve().parent.parent
    return (root / rel_path).read_text(encoding="utf-8")


class TestSqliteTaskStoreExport:
    """SqliteTaskStore 从 mcc_core.runtime 正式导出。"""

    def test_sqlite_task_store_importable_from_runtime(self):
        """能从 mcc_core.runtime 导入 SqliteTaskStore。"""
        from mcc_core.runtime import SqliteTaskStore  # noqa: F401

    def test_sqlite_task_store_in_all(self):
        """SqliteTaskStore 在 mcc_core.runtime.__all__ 中。"""
        import mcc_core.runtime as rt

        assert "SqliteTaskStore" in rt.__all__

    def test_init_sync_exists(self):
        """SqliteTaskStore 有 init_sync 同步方法。"""
        from mcc_core.runtime import SqliteTaskStore

        assert hasattr(SqliteTaskStore, "init_sync")
        assert callable(SqliteTaskStore.init_sync)

    def test_close_sync_exists(self):
        """SqliteTaskStore 有 close_sync 同步方法。"""
        from mcc_core.runtime import SqliteTaskStore

        assert hasattr(SqliteTaskStore, "close_sync")
        assert callable(SqliteTaskStore.close_sync)


class TestSqliteTaskStoreSyncInit:
    """SqliteTaskStore 同步初始化和关闭。"""

    def test_init_sync_creates_db(self, tmp_path: Path):
        """init_sync() 同步创建数据库文件。"""
        from mcc_core.runtime import SqliteTaskStore

        db_path = tmp_path / "tasks.db"
        store = SqliteTaskStore(db_path)
        store.init_sync()
        assert db_path.exists()
        store.close_sync()

    def test_close_sync_closes_connection(self, tmp_path: Path):
        """close_sync() 关闭连接。"""
        from mcc_core.runtime import SqliteTaskStore

        store = SqliteTaskStore(tmp_path / "tasks.db")
        store.init_sync()
        assert store._conn is not None
        store.close_sync()
        assert store._conn is None

    def test_init_sync_then_close_sync_idempotent(self, tmp_path: Path):
        """init_sync → close_sync → init_sync 幂等。"""
        from mcc_core.runtime import SqliteTaskStore

        db_path = tmp_path / "tasks.db"
        store = SqliteTaskStore(db_path)
        store.init_sync()
        store.close_sync()
        store.init_sync()
        assert store._conn is not None
        store.close_sync()


class TestWiringUsesSqliteStore:
    """_wire_team 使用 SqliteTaskStore 作为 async_task_store。"""

    def test_wiring_imports_sqlite_task_store(self):
        """wiring.py 导入 SqliteTaskStore。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/wiring.py")
        assert "SqliteTaskStore" in source, (
            "wiring.py should import SqliteTaskStore"
        )

    def test_wiring_calls_init_sync(self):
        """wiring.py 调用 init_sync()。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/wiring.py")
        assert "init_sync()" in source, (
            "wiring.py should call init_sync() for SQLite store"
        )

    def test_wiring_not_use_inmemory_as_async_store(self):
        """wiring.py 不再将 InMemoryTaskStore 作为 async_task_store。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/wiring.py")
        # 不应存在 InMemoryTaskStore() 赋值给 async_task_store 的模式
        pattern = r"async_task_store\s*=\s*InMemoryTaskStore"
        match = re.search(pattern, source)
        assert match is None, (
            "wiring.py should not use InMemoryTaskStore as async_task_store"
        )

    def test_wiring_not_use_task_store_adapter_as_async_store(self):
        """wiring.py 不再将 TaskStoreAdapter 作为 async_task_store。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/wiring.py")
        pattern = r"async_task_store\s*=\s*TaskStoreAdapter"
        match = re.search(pattern, source)
        assert match is None, (
            "wiring.py should not use TaskStoreAdapter as async_task_store"
        )

    def test_wiring_returns_sqlite_store(self):
        """_wire_team 返回 sqlite_store。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/wiring.py")
        assert "sqlite_store" in source, (
            "wiring.py should create and return sqlite_store"
        )


class TestAgentApplicationTaskStore:
    """AgentApplication 接受 task_store 参数并在 shutdown 时关闭。"""

    def test_application_accepts_task_store(self):
        """AgentApplication.__init__ 接受 task_store 参数。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/application.py")
        assert "task_store" in source, (
            "AgentApplication should accept task_store parameter"
        )

    def test_application_shutdown_closes_store(self):
        """shutdown 流程中关闭 task_store。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/application.py")
        assert "task_store" in source and "close" in source, (
            "AgentApplication shutdown should close task_store"
        )

    async def test_application_shutdown_closes_sqlite_store(self, tmp_path: Path):
        """AgentApplication shutdown 关闭 SqliteTaskStore。"""
        from mcc_cli.application import AgentApplication
        from mcc_core.runtime import SqliteTaskStore

        store = SqliteTaskStore(tmp_path / "tasks.db")
        store.init_sync()
        assert store._conn is not None

        app = AgentApplication(task_store=store)
        await app.shutdown(timeout=5.0)

        assert store._conn is None, "Store should be closed after shutdown"

    async def test_application_shutdown_without_store(self):
        """没有 task_store 时 shutdown 正常。"""
        from mcc_cli.application import AgentApplication

        app = AgentApplication()
        report = await app.shutdown(timeout=5.0)
        assert report is not None
