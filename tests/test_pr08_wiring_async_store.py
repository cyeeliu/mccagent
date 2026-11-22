"""PR-08/PR-26: wiring.py _wire_team 传入 task_store 给 TeamOrchestrator。

P1-06 要求 TeamOrchestrator 统一通过 TaskStoreProtocol 操作任务。
PR-26 将 async_task_store 统一命名为 task_store。

修复后验证：
- wiring.py 源码中 TeamOrchestrator 构造调用包含 task_store=
- wiring.py 不再使用 async_task_store= 参数名
"""

from __future__ import annotations

import re
from pathlib import Path


def _read_source(rel_path: str) -> str:
    root = Path(__file__).resolve().parent.parent
    return (root / rel_path).read_text(encoding="utf-8")


class TestWiringPassesTaskStore:
    """wiring.py 将 task_store 传给 TeamOrchestrator。"""

    def test_wiring_passes_task_store_to_orchestrator(self):
        """wiring.py 中 TeamOrchestrator 构造包含 task_store= 参数。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/wiring.py")
        # 找到 TeamOrchestrator( 构造调用块
        pattern = r"TeamOrchestrator\([^)]*task_store\s*="
        match = re.search(pattern, source, re.DOTALL)
        assert match is not None, (
            "wiring.py should pass task_store= to TeamOrchestrator"
        )

    def test_wiring_no_async_task_store_param(self):
        """wiring.py 不再使用 async_task_store= 参数名。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/wiring.py")
        assert "async_task_store=" not in source, (
            "wiring.py should not use async_task_store= parameter name"
        )

    def test_wiring_creates_sqlite_store(self):
        """wiring.py 创建 SqliteTaskStore 作为 task store。"""
        source = _read_source("packages/mcc-cli/src/mcc_cli/wiring.py")
        assert "SqliteTaskStore" in source, (
            "wiring.py should create SqliteTaskStore"
        )
