"""dead_symbol_census.py -- test modules that reference symbols `src/` no longer has.

The mechanical class of stale test
----------------------------------
A test can rot in a way that no amount of re-running finds: it calls a function,
attribute or constant that production deleted.  The test then errors (or the
call silently returns something else), and because it may be a slow-only leg
nobody runs, the rot survives indefinitely.

That class is decidable without judgement: collect every name DEFINED under
`src/`, collect every attribute/name a test module references, and report the
intersection complement.  A test referencing a name that appears nowhere in
`src/` is either stale, or referencing a third-party / stdlib / test-local
name -- so the output is a REVIEW LIST, not a verdict.  Anything that also
matches a stdlib or an installed package name is filtered out to keep the list
short enough to be read.

Two limits, stated so the list is not over-read:

  * a test may legitimately reference something src does not define (a fixture
    helper in the same file, a `pytest` symbol, a numpy name).  The stdlib and
    site-packages filter removes most of those; what is left still needs eyes.
  * a test that asserts a REMOVED API is not stale if it asserts the removal --
    `test_ax_format_hygiene.py::test_plain_flow_is_gone_and_says_so` calls
    `set_plain_flow` on purpose.  The census reports it; it is not a finding.

Usage
-----
    python scripts/experiments/dead_symbol_census.py
    python scripts/experiments/dead_symbol_census.py --show context

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import ast
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "src"
TESTS = ROOT / "tests"


def defined_names(root: Path) -> set[str]:
    """Every name bound by src/: module/class/function/assignment targets."""
    out: set[str] = set()
    for path in root.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(node.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                out.add(node.id)
            elif isinstance(node, ast.arg):
                out.add(node.arg)
            elif isinstance(node, ast.Attribute):
                out.add(node.attr)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    out.add(a.asname or a.name.split(".")[0])
    return out


def referenced_names(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return set()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
    return out


def local_and_known() -> set[str]:
    """Names a test may reference without src defining them."""
    import builtins

    # builtins FIRST: without them the output is drowned in float/range/dict
    # and the real signal is unreadable (measured -- the first run listed
    # `float` on 20 of 24 modules).
    known = set(dir(builtins)) | set(sys.stdlib_module_names)
    for mod in ("numpy", "pytest", "taichi", "yaml", "matplotlib", "scipy",
                "h5py", "pandas", "paramiko", "psutil"):
        try:
            __import__(mod)
            known.add(mod)
            m = sys.modules[mod]
            known |= {n for n in dir(m) if not n.startswith("_")}
        except Exception:                                # noqa: BLE001
            continue
    try:
        sp = sysconfig.get_paths()["purelib"]
        for p in Path(sp).iterdir():
            known.add(p.stem)
            known.add(p.name)
    except Exception:                                    # noqa: BLE001
        pass
    # names bound inside the tests tree itself (fixtures, helpers)
    known |= defined_names(TESTS)
    return known


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", choices=["names", "context"], default="names")
    args = ap.parse_args()

    src_names = defined_names(SRC)
    allow = local_and_known()
    print(f"src names: {len(src_names)}   test-local/known: {len(allow)}")

    rows: list[tuple[str, list[str]]] = []
    for path in sorted(TESTS.rglob("test_*.py")):
        missing = sorted(referenced_names(path) - src_names - allow)
        # keep only names that look like project code (not bare locals)
        missing = [m for m in missing if not m.startswith("_") and len(m) > 3]
        if missing:
            rows.append((path.relative_to(ROOT).as_posix(), missing))

    print(f"\ntest modules referencing >=1 name src does not define: {len(rows)}")
    for rel, names in rows:
        shown = names if args.show == "names" else names[:3]
        print(f"  {rel}")
        print(f"      {', '.join(shown)}")

    if not rows:
        print("\nOK: every referenced name resolves (this class of rot: none)")
    print("\nREVIEW LIST, not a verdict: a test may call a removed API ON PURPOSE\n"
          "(asserting the removal).  Read each site before acting on it, and do\n"
          "NOT relax an assertion just to make it green -- decide whether the\n"
          "CODE contract is stale or the TEST is.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
