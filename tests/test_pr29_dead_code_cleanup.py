"""PR-29：清理旧 API、死代码与兼容层。

验证项：
- SubagentExecutor 不再保留 _build_result / _SUBAGENT_STATUS_MAP / 死 import
- TaskStoreAdapter 同步旧 Store I/O 已全部转移线程池，无静默异常吞没
- TeammateRuntime 不再保留 stop / cancel / wait_done 等 AgentRuntime Protocol 残留
- TeammateRuntime 不再保留 executor 参数 / TeammateExecutor Protocol
- teammate.py 不再保留仅服务死代码的 import
- teammate.py 文档字符串不再引用已删除的 _do_work
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path

import pytest

# ── 路径常量 ──────────────────────────────────────────────

_HARNESS_SRC = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "mcc-harness"
    / "src"
    / "mcc_harness"
)

_SUBAGENT_EXECUTOR_PY = (_HARNESS_SRC / "execution" / "subagent_executor.py").read_text()
_TASK_STORE_ADAPTER_PY = (_HARNESS_SRC / "runtime" / "task_store_adapter.py").read_text()
_TEAMMATE_PY = (_HARNESS_SRC / "teammate.py").read_text()


# ── 辅助函数 ──────────────────────────────────────────────


def _import_names(source: str, module: str, *, level: int = 0) -> set[str]:
    """从源码中提取指定模块的 import 名字集合。

    level=0 表示绝对导入，level>0 表示相对导入。
    """
    tree = ast.parse(source)
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == module
            and node.level == level
        ):
            for alias in node.names:
                names.add(alias.name)
    return names


def _class_init_params(source: str, class_name: str) -> set[str]:
    """从源码中提取指定类的 __init__ 参数名集合。"""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(
                    item, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and item.name == "__init__":
                    return {arg.arg for arg in item.args.args}
    return set()


def _class_names(source: str) -> set[str]:
    """从源码中提取所有顶层类名。"""
    tree = ast.parse(source)
    return {node.name for node in ast.walk(node=tree) if isinstance(node, ast.ClassDef)}


def _method_names(source: str, class_name: str) -> set[str]:
    """从源码中提取指定类的方法名集合。"""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    return set()


def _direct_store_io_calls(source: str, method_name: str) -> list[str]:
    """查找方法中直接调用 self._store.load/save 的行（不在嵌套函数内）。"""
    tree = ast.parse(source)
    results: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == method_name:
            _find_direct_store_io(node, nested=False, results=results)
    return results


def _find_direct_store_io(
    node: ast.AST,
    *,
    nested: bool,
    results: list[str],
) -> None:
    """递归查找直接调用 self._store.load/save 的节点。

    nested=False 表示当前在方法体直接层级（非嵌套函数内）。
    """
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # 进入嵌套函数，标记为安全
            _find_direct_store_io(child, nested=True, results=results)
            continue
        if not nested and isinstance(child, ast.Call):
            func = child.func
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Attribute)
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id == "self"
                and func.value.attr == "_store"
                and func.attr in ("load", "save")
            ):
                results.append(f"self._store.{func.attr}(...)")
        _find_direct_store_io(child, nested=nested, results=results)


def _module_level_names(source: str) -> set[str]:
    """从源码中提取模块级赋值/类/函数名。"""
    tree = ast.parse(source)
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
    return names


# ── SubagentExecutor 死代码 ──────────────────────────────


class TestSubagentExecutorDeadCode:
    """SubagentExecutor 不应保留旧 SubagentResult 转换逻辑。"""

    def test_no_build_result_method(self):
        methods = _method_names(_SUBAGENT_EXECUTOR_PY, "SubagentExecutor")
        assert "_build_result" not in methods, (
            "SubagentExecutor._build_result 是死代码，应已删除"
        )

    def test_no_status_map_constant(self):
        names = _module_level_names(_SUBAGENT_EXECUTOR_PY)
        assert "_SUBAGENT_STATUS_MAP" not in names, (
            "_SUBAGENT_STATUS_MAP 仅被 _build_result 引用，应已删除"
        )

    def test_no_decimal_import(self):
        tree = ast.parse(_SUBAGENT_EXECUTOR_PY)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "decimal":
                names = {alias.name for alias in node.names}
                assert "Decimal" not in names, (
                    "Decimal 仅被 _build_result 引用，应已删除"
                )

    def test_no_token_usage_import(self):
        names = _import_names(_SUBAGENT_EXECUTOR_PY, "mcc_core.runtime")
        assert "TokenUsage" not in names, (
            "TokenUsage 仅被 _build_result 引用，应已删除"
        )

    def test_no_subagent_result_status_import(self):
        names = _import_names(_SUBAGENT_EXECUTOR_PY, "mcc_harness.subagent")
        assert "SubagentResult" not in names, "SubagentResult 仅被 _build_result 引用，应已删除"
        assert "SubagentStatus" not in names, "SubagentStatus 仅被 _build_result 引用，应已删除"


# ── TaskStoreAdapter 同步 I/O ────────────────────────────


class TestTaskStoreAdapterSyncIO:
    """TaskStoreAdapter 不应直接同步调用旧 Store I/O。"""

    def test_create_attempt_wraps_store_io(self):
        """create_attempt 中的 self._store.load/save 应在 asyncio.to_thread 内。"""
        direct_calls = _direct_store_io_calls(_TASK_STORE_ADAPTER_PY, "create_attempt")
        assert not direct_calls, (
            f"create_attempt 中不应直接调用 self._store.load/save（应在线程池内）: {direct_calls}"
        )

    def test_no_silent_exception_pass(self):
        """不应有 except Exception: pass 静默吞异常。"""
        tree = ast.parse(_TASK_STORE_ADAPTER_PY)
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and (
                node.type is None
                or (isinstance(node.type, ast.Name) and node.type.id == "Exception")
            ):
                body = node.body
                if len(body) == 1 and isinstance(body[0], ast.Pass):
                    pytest.fail(
                        "task_store_adapter.py 中存在 except Exception: pass，"
                        "应替换为有日志记录的受控异常处理"
                    )

    def test_update_task_record_is_async(self):
        """_update_task_record_on_attempt_terminal 应为 async 方法。"""
        from mcc_harness.runtime.task_store_adapter import TaskStoreAdapter

        method = TaskStoreAdapter._update_task_record_on_attempt_terminal
        assert inspect.iscoroutinefunction(method), (
            "_update_task_record_on_attempt_terminal 应为 async 方法"
        )

    def test_update_task_record_wraps_store_io(self):
        """_update_task_record_on_attempt_terminal 中的 I/O 应在 asyncio.to_thread 内。"""
        direct_calls = _direct_store_io_calls(
            _TASK_STORE_ADAPTER_PY, "_update_task_record_on_attempt_terminal"
        )
        assert not direct_calls, (
            "_update_task_record_on_attempt_terminal 中"
            f"不应直接调用 self._store.load/save: {direct_calls}"
        )


# ── TeammateRuntime 死代码 ───────────────────────────────


class TestTeammateRuntimeDeadCode:
    """TeammateRuntime 不应保留 AgentRuntime Protocol 残留方法。"""

    def test_no_stop_method(self):
        methods = _method_names(_TEAMMATE_PY, "TeammateRuntime")
        assert "stop" not in methods, (
            "TeammateRuntime.stop 是 AgentRuntime Protocol 残留，应已删除"
        )

    def test_no_cancel_method(self):
        methods = _method_names(_TEAMMATE_PY, "TeammateRuntime")
        assert "cancel" not in methods, (
            "TeammateRuntime.cancel 是 AgentRuntime Protocol 招留，应已删除"
        )

    def test_no_wait_done_method(self):
        methods = _method_names(_TEAMMATE_PY, "TeammateRuntime")
        assert "wait_done" not in methods, (
            "TeammateRuntime.wait_done 是 AgentRuntime Protocol 招留，应已删除"
        )

    def test_no_dead_imports_from_runtime_base(self):
        """teammate.py 不应从 .runtime.base 导入仅服务死代码的名字。"""
        names = _import_names(_TEAMMATE_PY, "runtime.base", level=1)
        assert "RuntimeResult" not in names, (
            "RuntimeResult 仅被 wait_done 引用，应已删除"
        )
        assert "WaitTimeoutError" not in names, (
            "WaitTimeoutError 仅被 wait_done 引用，应已删除"
        )
        assert "_terminal_result" not in names, (
            "_terminal_result 仅被 wait_done 引用，应已删除"
        )

    def test_no_executor_parameter(self):
        """TeammateRuntime.__init__ 不应保留 executor 参数。"""
        params = _class_init_params(_TEAMMATE_PY, "TeammateRuntime")
        assert "executor" not in params, (
            "TeammateRuntime.__init__ 的 executor 参数是死代码，应已删除"
        )

    def test_no_teammate_executor_protocol(self):
        """teammate.py 不应保留 TeammateExecutor Protocol。"""
        classes = _class_names(_TEAMMATE_PY)
        assert "TeammateExecutor" not in classes, (
            "TeammateExecutor Protocol 仅用于 executor 参数类型注解，应已删除"
        )

    def test_no_protocol_runtime_checkable_import(self):
        """teammate.py 不应再导入 Protocol / runtime_checkable。"""
        names = _import_names(_TEAMMATE_PY, "typing")
        assert "Protocol" not in names, "Protocol 仅用于 TeammateExecutor，应已删除"
        assert "runtime_checkable" not in names, (
            "runtime_checkable 仅用于 TeammateExecutor，应已删除"
        )


# ── 文档字符串 ────────────────────────────────────────────


class TestTeammateDocstring:
    """teammate.py 文档字符串不应引用已删除的 _do_work。"""

    def test_no_do_work_reference(self):
        assert "_do_work" not in _TEAMMATE_PY, (
            "teammate.py 中仍引用已删除的 _do_work，应更新文档字符串"
        )

    def test_no_agent_loop_run_in_runtimes_docstring(self):
        """TeammateRuntime 类文档不应声称执行 AgentLoop.run。"""
        tree = ast.parse(_TEAMMATE_PY)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "TeammateRuntime":
                doc = ast.get_docstring(node)
                if doc is not None:
                    assert "AgentLoop.run" not in doc, (
                        "TeammateRuntime 文档字符串不应声称执行 AgentLoop.run"
                    )
