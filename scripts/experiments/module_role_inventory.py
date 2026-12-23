"""module_role_inventory.py — A2 门：每模块 docstring 必须有 Role:/Callers: 段.

两种用法：
  .venv/Scripts/python.exe scripts/experiments/module_role_inventory.py
      印名册（写头前的素材：每模块的 docstring 现状 / 顶层符号 / 被谁 import）
  .venv/Scripts/python.exe scripts/experiments/module_role_inventory.py --check
      判定门：任何模块 docstring 缺 Role: 或 Callers: 即非零退出

全部按 AST 读，不 import 求解器（无 Taichi、无 JIT、无场分配）。
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LBM = ROOT / "src" / "LBM"
DEM = ROOT / "src" / "DEM"

LAYERS = ["LBM_ax", "LBM2D", "LBM3D"]
# DEM is a top-level package (sibling of LBM) since the physical separation;
# its modules carry Role:/Callers: headers just like the solver layers.
EXTRA_PACKAGES = [("DEM", DEM)]
ROLE_MARK = "Role:"
CALLERS_MARK = "Callers:"


def module_files() -> list[tuple[str, Path]]:
    out = []
    for layer in LAYERS:
        for path in sorted((LBM / layer).glob("*.py")):
            out.append((layer, path))
    for label, package in EXTRA_PACKAGES:
        for path in sorted(package.glob("*.py")):
            out.append((label, path))
    return out


def containing_package(path: Path) -> list[str]:
    """`src/LBM/LBM_ax/_flow.py` -> ['LBM', 'LBM_ax'] (the import package)."""
    return list(path.relative_to(LBM.parent).parts[:-1])


def resolve_importer(path: Path, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    parts = containing_package(path)
    drop = node.level - 1
    base = parts[: len(parts) - drop] if drop else parts
    tail = (node.module or "").split(".") if node.module else []
    return ".".join(base + tail)


def docstring_of(tree: ast.Module) -> str:
    return ast.get_docstring(tree) or ""


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def top_level_symbols(tree: ast.Module) -> list[str]:
    out = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
            public = [m for m in methods if not m.startswith("_")]
            out.append(f"{node.name} [{len(methods)} def / {len(public)} public]")
        elif isinstance(node, ast.FunctionDef):
            out.append(f"def {node.name}()")
    return out


def callers_of(target: Path, files: list[tuple[str, Path]]) -> list[str]:
    """Modules that import `target` (as a module object) or names out of it.

    Two import shapes are in use across the three formats and both must count,
    otherwise a module looks orphaned while it is the main consumer:
      from ._collision import feq9_D2Q9      -> names out of the module
      from . import _collision as collision  -> the module object itself
    """
    parts = containing_package(target)
    dotted = ".".join(parts + [target.stem])
    edges = []
    for layer, path in files:
        if path == target:
            continue
        names: set[str] = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom):
                continue
            if resolve_importer(path, node) == dotted:
                names.update(a.name for a in node.names)
            elif node.level and node.module is None:
                # `from . import _collision` = the module object of THIS package;
                # without the package check the same stem in a sibling package
                # (LBM2D._collision vs LBM_ax._collision) reads as a false caller.
                pkg = resolve_importer(path, node)
                names.update(
                    a.name
                    for a in node.names
                    if a.name == target.stem and f"{pkg}.{a.name}" == dotted
                )
        if names:
            shown = ", ".join(sorted(names)[:6])
            rest = len(names) - 6
            edges.append(f"{layer}/{path.name}: {shown}{f' +{rest}' if rest > 0 else ''}")
    return edges


def inventory() -> int:
    files = module_files()
    for layer in LAYERS:
        paths = [p for l, p in files if l == layer]
        print(f"\n######## {layer} ({len(paths)} modules) ########")
        for path in paths:
            tree = parse(path)
            doc = docstring_of(tree)
            head = doc.strip().splitlines()[0] if doc.strip() else "(NO DOCSTRING)"
            syms = top_level_symbols(tree)
            edges = callers_of(path, files)
            print(f"\n--- {layer}/{path.name}  [docstring {len(doc)} chars] ---")
            print(f"  head: {head}")
            print(f"  symbols: {'; '.join(syms) if syms else '(none)'}")
            print(f"  callers ({len(edges)}):")
            for edge in edges:
                print(f"    {edge}")
    return 0


def missing_marks(doc: str) -> list[str]:
    return [m for m in (ROLE_MARK, CALLERS_MARK) if m not in doc]


def check() -> int:
    bad = []
    for layer, path in module_files():
        missing = missing_marks(docstring_of(parse(path)))
        if missing:
            bad.append(f"{layer}/{path.name}: missing {' + '.join(missing)}")
    if bad:
        print("A2 header gate FAILED - modules without Role:/Callers::")
        for line in bad:
            print("  " + line)
        return 1
    print(f"A2 header gate OK: {len(module_files())} modules all carry Role: + Callers:.")
    return 0


def main(argv: list[str]) -> int:
    return check() if "--check" in argv else inventory()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
