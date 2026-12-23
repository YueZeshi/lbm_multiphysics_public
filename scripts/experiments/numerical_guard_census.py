#!/usr/bin/env python3
"""Census of every numerical guard in the ax/2D/3D physics: clamp, floor,
stability cap, and format/closure switch.

The standing complaint ( 用户裁定「拒绝魔法数与钳位」) is that the
solver has accumulated many odd branches and numerical fixes.  Each one must be
either

  (P) PHYSICAL   -- it encodes a statement about the model (a derivation exists,
                    or it is a lattice identity: weights, cs, the D2Q r-factor);
  (S) STABILITY  -- it encodes a statement about the DISCRETISATION, and its
                    VALUE must be measured rather than chosen;
  (X) PATCH      -- no derivation in the tree, no gate pinning its effect, and
                    its default branch is the one that runs.  These are the
                    candidates for deletion or for a derivation.

Pure AST, no JIT, no field allocation.  Prints the census with the file:line of
every site and, for each guard, whether any TEST pins it (the repo rule: a gate
that cannot be flipped proves nothing).

Usage:
    python numerical_guard_census.py            # human table
    python numerical_guard_census.py --json     # machine readable
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

SCAN_ROOTS = [
    os.path.join(REPO, "src", "LBM", "LBM_ax"),
    os.path.join(REPO, "src", "LBM", "LBM2D"),
    os.path.join(REPO, "src", "LBM", "LBM3D"),
    os.path.join(REPO, "src", "LBM", "common"),
    os.path.join(REPO, "src", "LBM", "util"),
    os.path.join(REPO, "src", "LBM", "config"),
]

# Names that are physics, not guards: lattice identities and model constants.
PHYSICAL_NAMES = {
    "w5", "w9", "e5", "e9", "cs", "cs2", "w5_", "invM5", "M5",
    "R", "G", "SIGMA", "NA", "kB", "R_UNIVERSAL",
}

# Guards whose VALUE is a discretisation statement rather than a model one.
# Each needs a measurement; the census reports whether the tree has one.
#: OMEGA_MRT_MAX removed -- retired by its own condition (b).
STABILITY_NAMES = {
    "TAU_MIN", "OMEGA_BGK_MAX", "OMEGA_SCALAR_MAX",
    "TAU_SCALAR_MIN", "VELOCITY_LIMIT", "_PYRO_RHO_FLOOR", "EPS", "EPS_RHO",
}

CALL_CLAMPS = {"min", "max"}


def _const_name(node):
    """Return a readable name for a clamp argument that is a constant."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


class GuardVisitor(ast.NodeVisitor):
    def __init__(self, path, rel):
        self.path = path
        self.rel = rel
        self.guards = []          # (lineno, kind, expr, detail)
        self.switches = []        # (lineno, name, default, doc_hint)

    # ── clamps: ti.min/ti.max/min/max whose argument mentions a guard name ──
    def visit_Call(self, node):
        fname = _const_name(node.func) or ""
        base = fname.split(".")[-1]
        if base in CALL_CLAMPS and node.args:
            for arg in node.args:
                for sub in ast.walk(arg):
                    nm = _const_name(sub)
                    # `_const_name` returns None for anything that is not a
                    # plain Name/Attribute (call, subscript, literal); testing
                    # `.endswith` on that None is the crash this guards.
                    if nm is None:
                        continue
                    if nm in STABILITY_NAMES or nm.endswith("_FLOOR"):
                        self.guards.append((
                            node.lineno, f"ti.{base}", nm,
                            ast.unparse(arg)[:90],
                        ))
                        break
        self.generic_visit(node)

    # ── binary comparisons against a guard constant ──
    def visit_Compare(self, node):
        for sub in ast.walk(node):
            nm = _const_name(sub)
            if nm is not None and nm in STABILITY_NAMES:
                self.guards.append((
                    node.lineno, "compare", nm, ast.unparse(node)[:90]))
                break
        self.generic_visit(node)

    # ── flags: bool attributes whose default decides a physics branch ──
    def visit_Assign(self, node):
        for tgt in node.targets:
            nm = _const_name(tgt)
            if isinstance(nm, str) and nm.startswith("_") and \
                    isinstance(node.value, ast.Constant) and \
                    isinstance(node.value.value, bool):
                self.switches.append((node.lineno, nm, node.value.value, ""))
        # Do NOT generic_visit: a value may be a lambda, and the recursive
        # descent below re-walks assignments that only wrap other nodes.
        for sub in ast.walk(node.value):
            if isinstance(sub, ast.Call):
                self.visit_Call(sub)


def module_docstring(node):
    return ast.get_docstring(node) or ""


def find_derivation(rel_path, names):
    """Look for a derivation note naming the guard, in the file or the docs."""
    hay = []
    try:
        with open(os.path.join(REPO, rel_path), encoding="utf-8") as fh:
            hay.append(fh.read())
    except OSError:
        pass
    for d in ("docs/design", "docs/dev", "tests/docs/experiments"):
        dd = os.path.join(REPO, d)
        if not os.path.isdir(dd):
            continue
        for fn in os.listdir(dd):
            if not fn.endswith(".md"):
                continue
            try:
                with open(os.path.join(dd, fn), encoding="utf-8", errors="replace") as fh:
                    hay.append(fh.read())
            except OSError:
                pass
    blob = "\n".join(hay)
    out = []
    for n in names:
        if re.search(re.escape(n), blob):
            out.append(n)
    return out


def gate_coverage(names):
    """Which of these guard names appear in the test tree at all?"""
    hits = {}
    troot = os.path.join(REPO, "tests")
    corpus = []
    for root, _dirs, files in os.walk(troot):
        for fn in files:
            if fn.endswith(".py"):
                try:
                    with open(os.path.join(root, fn), encoding="utf-8",
                              errors="replace") as fh:
                        corpus.append(fh.read())
                except OSError:
                    pass
    blob = "\n".join(corpus)
    for n in names:
        hits[n] = len(re.findall(re.escape(n), blob))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    guards, switches = [], []
    for root in SCAN_ROOTS:
        for dirpath, _d, files in os.walk(root):
            for fn in files:
                if not fn.endswith(".py") or fn == "numerical_guard_census.py":
                    continue
                path = os.path.join(dirpath, fn)
                rel = os.path.relpath(path, REPO)
                try:
                    tree = ast.parse(open(path, encoding="utf-8").read())
                except (OSError, SyntaxError):
                    continue
                v = GuardVisitor(path, rel)
                v.visit(tree)
                for g in v.guards:
                    guards.append((rel,) + g)
                for s in v.switches:
                    switches.append((rel,) + s)

    names = sorted({g[3] for g in guards})
    derivation = find_derivation("src/LBM/util/constant.py", names)
    gates = gate_coverage(names)

    payload = {
        "guards": [
            {"file": g[0], "line": g[1], "kind": g[2], "name": g[3], "expr": g[4]}
            for g in guards
        ],
        "switches": [
            {"file": s[0], "line": s[1], "name": s[2], "default": s[3]}
            for s in switches
        ],
        "names": names,
        "mentioned_in_docs": derivation,
        "test_mentions": gates,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print("=" * 78)
    print("NUMERICAL GUARD CENSUS")
    print("=" * 78)
    print(f"guard sites: {len(guards)}   boolean physics switches: {len(switches)}")
    print()
    print(f"{'name':<22} {'sites':>6} {'in docs':>8} {'test mentions':>14}  verdict")
    print("-" * 78)
    for n in names:
        cnt = sum(1 for g in guards if g[3] == n)
        ind = "yes" if n in derivation else "NO"
        tm = gates.get(n, 0)
        verdict = "P/S: needs a measurement + a stated criterion"
        if tm == 0:
            verdict = "X CANDIDATE: no gate can see it"
        print(f"{n:<22} {cnt:>6} {ind:>8} {tm:>14}  {verdict}")

    print()
    print("boolean switches whose default selects the running branch")
    print(f"{'file':<38} {'line':>6} {'name':<38} default")
    print("-" * 78)
    for s in switches:
        print(f"{s[0]:<38} {s[1]:>6} {s[2]:<38} {s[3]}")

    print()
    print("Per-site detail")
    print("-" * 78)
    for g in sorted(guards):
        print(f"  {g[0]}:{g[1]:<5} {g[2]:<8} {g[3]:<20} {g[4]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
