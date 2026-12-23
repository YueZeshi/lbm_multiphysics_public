"""合并树的**孤儿调用**扫描：一支删了公共 API，另一支仍在调用它。

存在理由（不是假设的风险）： 的合并面预判
（`` §12）
手工抓到过一次实例 —— `feat/ax-remove-drho-cap` 删除 `set_drho_cap`，
而 `scripts/experiments/ax_darcy_range_oracle.py` 的 `if pyro_source:` 分支仍在
调用它 ⇒ 合并树上任何 `pyro_source=True` 腿在求解器**构造期**即 `AttributeError`，
射程是两个 slow 门。`scripts/` 下的仪器不进 CI，测试断言 `not hasattr(...)`
只证明 API 没了、不证明没人叫它 ⇒ 只有跨树 grep 才看得见这一类碰撞。

判据（低噪声的来历）：候选名**不是**任意图标识符，而是「相对 merge-base 被某一方
**删除**的 src/LBM 定义名」（方法名 + `self.X =` 字段名）。删除方自己的树里当然
不再有定义，另一侧若有调用点则合并后必成孤儿 ⇒ 只在「合并树里名字已无定义」且
「合并树里仍有 `.name` 引用」同时成立时报红。`hasattr(s, "name")` 这类字符串
形式单列为 informational（那是钉「API 已消失」的合法写法，不是调用）。

纯静态：只用 `git merge-tree` / `git archive` / `ast`，不导入 LBM、不起 Taichi、
不构造求解器 ⇒ 内存受限时（本轮实测可用 2.5 GB）也能跑。

用法::

    python scripts/experiments/merge_orphan_call_scan.py REV_A REV_B [--keep-trees]

退出码：0 = 无孤儿调用；1 = 有（打印 文件:行号 清单）；2 = 合并本身有冲突。
"""
from __future__ import annotations

import argparse
import ast
import pathlib
import pathlib as _pathlib
import re
import shutil
import subprocess
import sys
import sys as _sys

_here = _pathlib.Path(__file__).resolve()
for _p in _here.parents:          # scripts/experiments/ -> scripts/ -> repo
    if (_p / "scripts" / "workspace_tmp.py").exists():
        _sys.path.insert(0, str(_p / "scripts"))
        break
else:
    _sys.path.insert(0, str(_here.parent))
from workspace_tmp import scratch_dir  # noqa: E402  (no 0o700 dirs)

# Windows 原生控制台/管道下 sys.stdout 按 locale(cp936) 编码，判据行里的
# `✅`/`❌` 会直接把仪器打崩（UnicodeEncodeError），而调用方只看到 returncode!=0
# ——门因环境而红 = 训练人跳过它。仓内既有做法是「脚本输出 GBK 安全」，这里补
try:  # pragma: no cover - environment guard
    sys.stdout.reconfigure(errors="replace")
except (AttributeError, ValueError):
    pass

# 每棵树只导出代码三棵子树：定义来自 src/，调用点扫 src/ + scripts/ + tests/。
ARCHIVE_PATHS = ("src", "scripts", "tests")
# informational：字符串形式引用（测试钉「已消失」、文档记载），不计为孤儿调用。
STRING_REF_PAT = '"{name}"|\'{name}\'|`{name}`'


def _git(args: list[str], cwd: pathlib.Path) -> str:
    # 显式 encoding：Windows 上 text=True 走 locale（gbk），git 输出里的非 ASCII
    # 路径/信息会在 reader 线程直接抛 UnicodeDecodeError（本轮实测踩到）。
    out = subprocess.run(["git", *args], cwd=str(cwd), check=True,
                         capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    return out.stdout


def merge_tree(rev_a: str, rev_b: str, repo: pathlib.Path) -> tuple[str | None, str]:
    """返回 (合并树 oid | None, 原始输出)。冲突时 git 退出码非 0 ⇒ 走 stderr 分支。"""
    p = subprocess.run(["git", "merge-tree", "--write-tree", rev_a, rev_b],
                       cwd=str(repo), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode not in (0, 1):
        raise RuntimeError(f"git merge-tree failed: {p.stderr.strip()}")
    first = p.stdout.splitlines()[0].strip() if p.stdout.strip() else None
    conflicted = p.returncode == 1 or (first is not None and not re.fullmatch(r"[0-9a-f]{40}", first or ""))
    return (None if conflicted else first), p.stdout


def export_tree(revish: str, dest: pathlib.Path, repo: pathlib.Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", "archive", revish, *ARCHIVE_PATHS],
                             cwd=str(repo), capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)


def defined_names(root: pathlib.Path) -> set[str]:
    """src/ 下的方法名、函数名与 `self.X =` 字段名（X 大小写不敏感地保留原样）。"""
    names: set[str] = set()
    src = root / "src"
    if not src.is_dir():
        return names
    for f in src.rglob("*.py"):
        try:
            tree = ast.parse(f.read_text(encoding="utf-8-sig", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                if isinstance(node.value, ast.Name) and node.value.id == "self":
                    names.add(node.attr)
    return names


def call_sites(root: pathlib.Path, name: str) -> list[str]:
    """`.name` 的引用行（含定义侧，供人判断），排除同名 def 自身。"""
    pat = re.compile(rf"\.{re.escape(name)}\b")
    hits: list[str] = []
    for sub in ARCHIVE_PATHS:
        d = root / sub
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*.py")):
            for i, line in enumerate(
                    f.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
                if not pat.search(line):
                    continue
                stripped = line.strip()
                if stripped.startswith(("def ", "async def ")):
                    continue
                if stripped.startswith("#"):
                    continue
                hits.append(f"{f.relative_to(root)}:{i}: {stripped[:110]}")
    return hits


def string_refs(root: pathlib.Path, name: str) -> int:
    pat = re.compile(STRING_REF_PAT.format(name=re.escape(name)))
    n = 0
    for sub in ARCHIVE_PATHS:
        d = root / sub
        if not d.is_dir():
            continue
        for f in d.rglob("*.py"):
            n += len(pat.findall(f.read_text(encoding="utf-8-sig", errors="replace")))
    return n


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rev_a")
    ap.add_argument("rev_b")
    ap.add_argument("--keep-trees", action="store_true",
                    help="不删除临时导出的三棵树（便于手工 grep）")
    ns = ap.parse_args(argv)

    repo = pathlib.Path(
        subprocess.run(["git", "rev-parse", "--show-toplevel"],
                       capture_output=True, text=True, check=True,
                       encoding="utf-8", errors="replace").stdout.strip())
    base = _git(["merge-base", ns.rev_a, ns.rev_b], repo).strip()
    merged, raw = merge_tree(ns.rev_a, ns.rev_b, repo)
    print(f"A={ns.rev_a}  B={ns.rev_b}  base={base[:8]}")
    if merged is None:
        print("!! 合并树有冲突，孤儿扫描的前提（文本干净合并）不成立：\n" + raw[:2000])
        return 2
    print(f"合并树 = {merged[:8]}（零文件冲突）")

    work = scratch_dir("orphan_scan")
    try:
        labels = {"base": base, "A": ns.rev_a, "B": ns.rev_b, "M": merged}
        trees: dict[str, pathlib.Path] = {}
        for label, revish in labels.items():
            trees[label] = work / label
            export_tree(revish, trees[label], repo)
            print(f"  导出 {label:4s} {revish[:8]:12s} -> {label}/")

        d_base, d_a, d_b, d_m = (defined_names(trees[k]) for k in ("base", "A", "B", "M"))
        deleted = {
            "A": sorted((d_base | d_b) - d_a),
            "B": sorted((d_base | d_a) - d_b),
        }
        print(f"\n定义名数：base={len(d_base)} A={len(d_a)} B={len(d_b)} merged={len(d_m)}")
        print(f"相对 base 的删除：A 侧 {len(deleted['A'])} 个，B 侧 {len(deleted['B'])} 个")

        orphans: list[tuple[str, str, list[str], int]] = []
        for side, names in deleted.items():
            for name in names:
                if name in d_m:
                    continue  # 合并树里仍有定义 ⇒ 不是删除
                hits = call_sites(trees["M"], name)
                if not hits:
                    continue
                orphans.append((side, name, hits, string_refs(trees["M"], name)))

        if not orphans:
            print("\n✅ 合并树无孤儿调用：每一处删除都没有存活的 `.name` 引用。")
            return 0
        print(f"\n❌ 合并树孤儿调用 {len(orphans)} 个"
              "（定义已被删，引用仍在 ⇒ 该腿构造期 AttributeError）")
        for side, name, hits, srefs in orphans:
            origin = "A" if side == "A" else "B"
            print(f"\n  {name}  —— 由 {origin} 侧删除，合并树仍被 {len(hits)} 处引用"
                  f"（字符串形式引用 {srefs} 处 = informational）")
            for h in hits:
                print(f"      {h}")
        return 1
    finally:
        if ns.keep_trees:
            print(f"\n(--keep-trees) 三棵导出树保留在 {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
