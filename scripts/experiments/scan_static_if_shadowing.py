"""Scanner for the Taichi ``ti.static`` block-shadowing hazard (ax §17.4 family).

Background (AGENTS, "LBM_ax 流格式" section, mechanism note): Taichi's
``build_stmts`` pushes a *new scope frame* for every block body, including a
``ti.static`` if-body.  An assignment whose RHS is literally ``ti.static(...)``
inside such a block resolves through ``create_variable``, which only consults the
innermost frame -- so it silently *shadows* an outer Python local of the same
name, and the shadow is dropped at block end.  Code after the block then reads
the pre-declared value, with no error and no warning.  The concrete production
case was ``_ab_scalar_stream``'s ``periodic_zmin/zmax`` predicate, which stayed
pinned at its pre-declared ``True``, so every non-periodic species z face streamed
as if periodic (§17.4: net outflow identically zero).

Why a scan rather than a grep
----------------------------
Two distinctions are invisible to a text search:

  * the safe two-段式 form -- a plain (non ``ti.static``) RHS goes through
    ``var._assign`` and *does* propagate out, so "pre-declare + ordinary RHS" is
    fine and must not be reported;
  * ``x = ti.static(g_comp[q])[i, j, k]`` stores into a *subscript* of a static
    expression, not into a Python local -- the ax audit classified those as false
    positives, so only ``ast.Name`` store targets count here.

Predicate (all four must hold), evaluated per function with real containment
rather than line arithmetic:

  1. a bare-name store ``X = ti.static(...)`` sits directly in a compound
     statement's block (``if`` / ``for`` / ``while`` / ``with`` body or ``else``);
  2. the enclosing statement is compile-time conditional -- its test contains a
     ``ti.static`` call (for ``for``/``with`` the static-ness comes from
     ``ti.static(range(...))`` style iterables, also checked);
  3. ``X`` has a binding in an *ancestor* frame of that block (function parameter
     or a store in an enclosing statement list) -- without one, the discarded
     shadow leaves ``X`` unbound and Taichi raises ``NameError``, i.e. loud;
  4. ``X`` is loaded in a statement that *follows* the block at an enclosing
     frame, before any rebinding of ``X`` there -- a read inside the block is
     fine, and so is one that comes after the frame assigns ``X`` again.

Findings are *candidates* for hand judgement -- the ax audit's own ratio was 2
real out of 96 scanned sites -- so the script exits 1 when anything is found and
prints function name, both line numbers and the read lines.

Scope: all three solver formats plus ``common``, because the §17.4 fix was made
in the ax kernel only while the same idiom (compile-time flags read through
``ti.static``) is used throughout the 2D/3D step pipeline.

A null reading needs a positive control
---------------------------------------
"0 candidates" is only worth something if the ruler can find the thing it was
built for.  ``--self-check`` pulls the *pre-fix* ax kernel straight out of git
(``45aa86d7^``, i.e. before the §17.4 repair) and scans it: that file contains
the two production shadowings (``periodic_zmin`` / ``periodic_zmax``, each
reported at both of its block sites = 4 candidates), so the self-check proves
the predicate fires on a known-real case.  It then scans the *current*
``LBM_ax/_flow.py`` **and** its scalar half ``LBM_ax/_step_sources.py`` (the
§17.4 kernels moved there in the scalar-layer split) and requires 0 in
each, which is what makes the package-wide null a measurement rather than a
silent tool.

Usage
-----
    python scripts/experiments/scan_static_if_shadowing.py
    python scripts/experiments/scan_static_if_shadowing.py LBM2D LBM3D
    python scripts/experiments/scan_static_if_shadowing.py --self-check
"""
from __future__ import annotations

import argparse
import ast
import pathlib
import pathlib as _pathlib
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

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "LBM"

#: positive control for ``--self-check`` -- the ax kernel as it stood *before*
#: the §17.4 repair, plus the candidate count it must produce.
SELF_CHECK_REV = "45aa86d7^"
SELF_CHECK_FILE = "src/LBM/LBM_ax/_flow.py"
SELF_CHECK_EXPECT = 4

#: negative leg -- every current-tree file that inherits the pre-fix kernel's
#: code.  ``_ab_scalar_stream`` (both §17.4 sites) now lives in the scalar half,
#: so the split has to be tracked here or the null reading goes blind.
SELF_CHECK_CURRENT = ("src/LBM/LBM_ax/_flow.py", "src/LBM/LBM_ax/_step_sources.py")


def is_static_call(node: ast.AST) -> bool:
    """True if ``node`` is literally ``ti.static(...)``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "static"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "ti"
    )


def references_static(node: ast.AST | None) -> bool:
    """True if any ``ti.static(`` call appears in the expression."""
    return node is not None and any(is_static_call(n) for n in ast.walk(node) if isinstance(n, ast.Call))


def block_lists(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """The statement lists that Taichi gives their own scope frame."""
    if isinstance(stmt, ast.If):
        return [stmt.body, stmt.orelse]
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return [stmt.body, stmt.orelse]
    if isinstance(stmt, (ast.While,)):
        return [stmt.body, stmt.orelse]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return [stmt.body]
    return []


def static_store_targets(stmt: ast.stmt) -> list[str]:
    """Bare names this statement assigns from a literal ``ti.static(...)`` RHS."""
    if isinstance(stmt, ast.Assign) and is_static_call(stmt.value):
        targets = stmt.targets
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None and is_static_call(stmt.value):
        targets = [stmt.target]
    else:
        return []
    return [t.id for t in targets if isinstance(t, ast.Name)]


class FuncScan:
    """One function's shadowing candidates, computed with real containment."""

    def __init__(self, func: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.func = func
        self.parent: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(func):
            for child in ast.iter_child_nodes(node):
                self.parent[child] = node
        # statement -> the list it belongs to (identity keyed)
        self.owner: dict[int, list[ast.stmt]] = {}
        self.list2owner: dict[int, ast.stmt] = {}
        for node in ast.walk(func):
            if not isinstance(node, ast.stmt):
                continue
            for lst in block_lists(node):
                self.list2owner[id(lst)] = node
                for s in lst:
                    self.owner.setdefault(id(s), lst)
        self.func_body = func.body
        for s in self.func_body:
            self.owner.setdefault(id(s), self.func_body)

    def ancestor_lists(self, lst: list[ast.stmt]) -> list[list[ast.stmt]]:
        """Statement lists of enclosing frames, innermost-excluding ``lst`` first."""
        out: list[list[ast.stmt]] = []
        stmt = self.list2owner.get(id(lst))
        while stmt is not None:
            parent_list = self.owner.get(id(stmt))
            if parent_list is None or parent_list is lst:
                break
            out.append(parent_list)
            stmt = self.list2owner.get(id(parent_list))
        return out

    def params(self) -> set[str]:
        a = self.func.args
        return {x.arg for x in list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs)}

    def candidates(self) -> list[str]:
        out: list[str] = []
        for node in ast.walk(self.func):
            if not isinstance(node, ast.stmt):
                continue
            for lst in block_lists(node):
                is_static_ctx = references_static(getattr(node, "test", None)) or references_static(
                    getattr(node, "iter", None)
                )
                if not is_static_ctx:
                    continue
                for stmt in lst:
                    for name in static_store_targets(stmt):
                        # (3) outer binding that survives the dropped shadow
                        outer = name in self.params()
                        if not outer:
                            for anc in self.ancestor_lists(lst):
                                if any(name in static_store_targets(s) or _stores_name(s, name) for s in anc):
                                    outer = True
                                    break
                        if not outer:
                            continue
                        # (4) read *after* the block, in a frame that never sees the store
                        after = self.reads_after_block(node, name)
                        if after:
                            out.append(
                                f"{self.func.name}: `{name} = ti.static(...)` in a static "
                                f"block at line {stmt.lineno} (block opens at {node.lineno}); "
                                f"`{name}` bound in an outer frame and read in a statement "
                                f"following the block at line(s) {sorted(set(after))[:5]}"
                            )
        return out

    def reads_after_block(self, block_stmt: ast.stmt, name: str) -> list[int]:
        """Line numbers loading ``name`` in a frame that the block store cannot reach.

        Walking up from ``block_stmt``: in each enclosing statement list, every
        statement *after* the one on our path reads the value that the enclosing
        frame still holds -- the store inside the block was pushed onto the
        block's own frame and dropped at block end.  This is exactly the §17.4
        shape (pre-declare, assign inside ``if ti.static(...)``, read below it),
        and it deliberately does not flag a read that sits in a *sibling* block
        which performs its own static store first (the pattern the line-number
        heuristic used to report).
        """
        out: list[int] = []
        cur: ast.AST = block_stmt
        while True:
            lst = self.owner.get(id(cur))
            if lst is None:
                return out
            try:
                idx = lst.index(cur)
            except ValueError:  # pragma: no cover - defensive
                return out
            for sib in lst[idx + 1 :]:
                if _stores_name(sib, name):
                    break  # the name is rebound at this frame before any read here
                for nd in ast.walk(sib):
                    if isinstance(nd, ast.Name) and nd.id == name and isinstance(nd.ctx, ast.Load):
                        out.append(nd.lineno)
            nxt = self.parent.get(cur)
            if nxt is None or not isinstance(nxt, ast.stmt):
                return out
            cur = nxt


def _stores_name(stmt: ast.stmt, name: str) -> bool:
    """True if ``stmt`` binds ``name`` at its own top level (not in a nested block)."""
    for tgt in getattr(stmt, "targets", []) or []:
        if isinstance(tgt, ast.Name) and tgt.id == name:
            return True
    if isinstance(stmt, (ast.For, ast.AsyncFor)) and isinstance(stmt.target, ast.Name) and stmt.target.id == name:
        return True
    return False


def scan_file(path: pathlib.Path, label: str | None = None) -> list[tuple[str, int, str]]:
    """Return ``(file, function lineno, message)`` candidates.

    ``label`` overrides the printed path -- needed by ``--self-check``, which
    scans a blob extracted outside the repository.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if label is not None:
        rel = label
    else:
        rel = str(path.resolve().relative_to(REPO))
    hits: list[tuple[str, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lineno = node.lineno
            for msg in FuncScan(node).candidates():
                hits.append((rel, lineno, msg))
    return hits


def self_check() -> int:
    """Fire the predicate on the known-real §17.4 case, then prove it is gone.

    Two legs, both required:
      * ``git show 45aa86d7^:src/LBM/LBM_ax/_flow.py`` (the tree *before* the
        §17.4 repair) must yield ``SELF_CHECK_EXPECT`` candidates -- if a future
        refactor of this scanner's predicate silently stops matching the original
        bug, the package-wide "0 candidates" becomes worthless, and this is the
        only thing that notices;
      * the working-tree file must yield 0.
    """
    ok = True
    with scratch_dir("scan_selfcheck") as tmp:
        blob = pathlib.Path(tmp) / "_flow_prefix.py"
        shown = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{SELF_CHECK_REV}:{SELF_CHECK_FILE}"],
            capture_output=True,
            check=False,
        )
        if shown.returncode != 0:
            print(
                f"FAIL: git show {SELF_CHECK_REV}:{SELF_CHECK_FILE} -> "
                f"{shown.stderr.decode('utf-8', 'replace').strip()}"
            )
            return 2
        # git stores blobs with the repo's LF convention; ast is fine either way.
        blob.write_bytes(shown.stdout)
        before = scan_file(blob, label=f"{SELF_CHECK_REV}:{SELF_CHECK_FILE}")
    print(f"positive control: {SELF_CHECK_REV} ({SELF_CHECK_FILE})")
    print(f"  expected {SELF_CHECK_EXPECT} candidate(s), found {len(before)}")
    for fname, lineno, msg in sorted(before):
        print(f"  {fname}:{lineno}: {msg}")
    if len(before) != SELF_CHECK_EXPECT:
        print("  MISMATCH -- the predicate no longer recognises the bug it was built for")
        ok = False

    for rel in SELF_CHECK_CURRENT:
        current = REPO / rel
        if not current.exists():
            print(f"FAIL: negative-leg file is gone: {rel}")
            ok = False
            continue
        after = scan_file(current)
        print(f"negative leg: working tree {rel}")
        print(f"  expected 0 candidate(s), found {len(after)}")
        for fname, lineno, msg in sorted(after):
            print(f"  {fname}:{lineno}: {msg}")
        if after:
            ok = False

    print("-" * 78)
    print("self-check PASS" if ok else "self-check FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Scan for the ax sec-17.4 ti.static shadowing form.")
    ap.add_argument("packages", nargs="*", default=["LBM2D", "LBM3D", "LBM_ax", "common"])
    ap.add_argument(
        "--self-check",
        action="store_true",
        help="prove the predicate still fires on the pre-fix §17.4 kernel (from git) "
        "and is silent on the current tree",
    )
    args = ap.parse_args(argv)
    if args.self_check:
        return self_check()

    hits: list[tuple[str, int, str]] = []
    nfiles = 0
    for pkg in args.packages:
        root = SRC / pkg
        if not root.is_dir():
            print(f"skip (not a directory): {root}")
            continue
        for py in sorted(root.rglob("*.py")):
            nfiles += 1
            try:
                hits += scan_file(py)
            except SyntaxError as exc:  # pragma: no cover
                print(f"parse error {py}: {exc}")

    print(f"scanned {nfiles} file(s) in {', '.join(args.packages)}")
    print("predicate: bare-name `X = ti.static(...)` directly inside a compile-time")
    print("           conditional block, X bound in an outer frame, and read")
    print("           after it at an enclosing frame -- the block store is")
    print("           dropped silently (Taichi build_stmts scope frame)")
    print("-" * 78)
    if not hits:
        print("no candidates -- the ax sec.17.4 form is not present in these packages")
        return 0
    for fname, lineno, msg in sorted(hits):
        print(f"{fname}:{lineno}: {msg}")
    print(f"\n{len(hits)} candidate(s); each needs hand judgement (ax audit: 2 real / 96 scanned)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
