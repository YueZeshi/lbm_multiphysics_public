"""`scripts/experiments/merge_orphan_call_scan.py` 的探测器门（纯 Python，无 JIT）。

两半，各自钉不同的东西：

1. **单元半**（合成树，无 git）：`defined_names()` 必须同时收方法名与
   `self.X =` 字段名，且 `call_sites()` 必须排除 `def` 行与注释行。
   没有这半边，「合并树无孤儿调用」的绿可能只是**探测器看不见东西**
   （AGENTS 测试纪律：每条判据门要先证明它有识别力）。
2. **语料半**（真仓库）：**当前分支 ⊕ `gitee/develop` 的合并树必须没有孤儿调用**。
   这是把「删公共 API 的分支必须 grep 全仓调用点」这条规矩对我自己这支强制生效
   （本轮实测 = 两侧相对 merge-base 均无删除 ⇒ 本分支结构上造不出孤儿）。
   缺 `gitee/develop` 引用或非代码树 ⇒ skip，不假红。
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "merge_orphan_call_scan.py"


def _scanner():
    spec = importlib.util.spec_from_file_location("merge_orphan_call_scan", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_defined_names_collects_methods_and_self_fields(tmp_path):
    mod = _scanner()
    _write(tmp_path / "src" / "pkg" / "a.py", """
class Solver:
    def __init__(self):
        self.drho_cap = 1e-4
        self.keep_me: int = 0

    def set_cap(self, cap):
        self.drho_cap = cap

    def untouched(self):
        pass


def module_level_fn():
    pass
""")
    names = mod.defined_names(tmp_path)
    assert {"set_cap", "untouched", "__init__", "module_level_fn"} <= names
    # self.X = 的字段名必须在集合里 —— 否则「字段被删」这一整类碰撞扫不出来。
    assert "drho_cap" in names and "keep_me" in names


def test_call_sites_find_usages_but_not_definitions_or_comments(tmp_path):
    mod = _scanner()
    _write(tmp_path / "src" / "pkg" / "a.py", "class S:\n    def set_cap(self, c):\n        pass\n")
    _write(tmp_path / "scripts" / "run.py",
           "s.set_cap(1e9)\n"
           "# s.set_cap(0) 的注释不应算调用\n"
           "def set_cap_fake():\n    pass\n")
    _write(tmp_path / "tests" / "t.py", 'assert not hasattr(s, "set_cap")\n')
    hits = mod.call_sites(tmp_path, "set_cap")
    assert len(hits) == 1, f"应只剩真实调用那一行：{hits}"
    assert "scripts" in hits[0] and "run.py:1" in hits[0]
    # 字符串形式（钉「API 已消失」的合法写法）走 informational 通道，单独计数。
    assert mod.string_refs(tmp_path, "set_cap") == 1


def _git(*args: str) -> str | None:
    p = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return p.stdout.strip() if p.returncode == 0 else None


def test_this_branch_merges_into_develop_without_orphan_calls():
    """当前分支 ⊕ gitee/develop 的合并树必须零孤儿调用。"""
    if _git("rev-parse", "--verify", "gitee/develop") is None:
        pytest.skip("本克隆没有 gitee/develop 引用（该门需要两支共同祖先）")
    if shutil.which("tar") is None:
        pytest.skip("没有 tar，无法导出合并树")
    head = _git("rev-parse", "--abbrev-ref", "HEAD") or "HEAD"
    res = subprocess.run(
        [sys.executable, str(SCRIPT), head, "gitee/develop"],
        cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace")
    if "merge-tree" in res.stderr:
        pytest.skip(f"git merge-tree 不可用（需 git >= 2.38）：{res.stderr.strip()[:200]}")
    assert res.returncode == 0, (
        "合并树存在孤儿调用 ⇒ 本分支删除了 src 里的公共定义却留下了调用点；"
        "规矩见报告 ax_drag_exact_integrator_default_2026-09-28.md §12：\n" + res.stdout[-2500:])
