"""Static audit probes for the two red lines this repo keeps getting bitten by.

Pure-Python (``ast``) — no Taichi kernel is built, no JIT, no grid allocated.
Two independent probes, selected by sub-command:

    bridge   — ax property-bridge coverage (AGENTS: "setter 写入名必须逐字登记")
               Every ``self.TF.<name> = ...`` / ``self.TS.<name> = ...`` write in the
               shared IO layer is checked against ``_ScalarFieldProxy._MODEL_ATTRS``.
               ``TF``/``TS`` on LBM_ax are *properties* returning a throwaway proxy, so
               an unregistered name lands on an object that is immediately dropped —
               no error, no warning. This has silently disabled constant conductivity
               and the whole ``conductivity_model`` switch twice.

    kernels  — Taichi kernel/func antipattern scan, one rule per row of the
               "Taichi Pitfalls" table in CONTRIBUTING.md:
                 K1  ``is``/``is not`` comparison against ``None`` in a kernel
                 K2  bare ``return`` inside a non-static ``if`` in a kernel
                 K3  ``len(...)`` inside ``@ti.func`` outside a ``ti.static`` call
                 K4  ``x = ti.static(...)`` inside a ``ti.static`` if-block whose ``x``
                     is pre-declared in the enclosing scope (block-scope shadow that
                     swallows the value — the ``_ab_scalar_stream`` / §17.4 bug)
                 K5  ``ti.static(flag)`` ANDed/ORed with an operand that reads
                     device data at a loop index (the static flag does NOT erase
                     the block in Taichi 1.7.4 — H8). BoolOps made only of
                     compile-time operands are the recommended form, not defects
                 K6  ``(1 - x) + 1e-12`` additive guard (LLVM re-association eats
                     the epsilon in f32 — use ``ti.max``)

    deadcode — definitions whose name has no other textual occurrence in
                 src/tests/scripts/examples/frontend/cpp (K7). Candidates only:
                 a Taichi entry point or a getattr-dispatched name can be live.

Exit code is 0 unless ``--strict`` is given; findings are printed as
``<probe> <rule> <file>:<line> <detail>`` for grep-ability.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "LBM"
AX_CORE = SRC / "LBM_ax" / "_core.py"

# Field objects whose attribute writes go through the throwaway proxy on ax.
PROXY_FIELDS = ("TF", "TS")

# Names the proxy legitimately owns (real instance fields / properties with
# setters). Filled in from the class body so a rename upstream is caught.
_PROXY_OWNED_CACHE: set[str] | None = None


def _proxy_owned_names() -> tuple[set[str], str]:
    """Return (names a write to is *not* silently dropped for, provenance)."""
    global _PROXY_OWNED_CACHE
    if _PROXY_OWNED_CACHE is not None:
        return _PROXY_OWNED_CACHE, "cache"
    tree = ast.parse(AX_CORE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_ScalarFieldProxy":
            cls = node
            break
    else:
        raise RuntimeError("_ScalarFieldProxy not found in LBM_ax/_core.py")

    owned: set[str] = set()
    model_attrs: set[str] = set()
    for stmt in cls.body:
        # class-level bindings: properties, methods, aliases
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owned.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    owned.add(tgt.id)
                    # the _MODEL_ATTRS dict literal doubles as the bridge table
                    if tgt.id == "_MODEL_ATTRS" and isinstance(stmt.value, ast.Dict):
                        for key in stmt.value.keys:
                            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                                model_attrs.add(key.value)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            owned.add(stmt.target.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.value, ast.Dict):
            for key in stmt.value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    model_attrs.add(key.value)
    # instance fields created in __init__ are plain attributes (safe to write)
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
            for sub in ast.walk(stmt):
                if (
                    isinstance(sub, ast.Assign)
                    and len(sub.targets) == 1
                    and isinstance(sub.targets[0], ast.Attribute)
                    and isinstance(sub.targets[0].value, ast.Name)
                    and sub.targets[0].value.id == "self"
                ):
                    owned.add(sub.targets[0].attr)
    _PROXY_OWNED_CACHE = owned | model_attrs
    return _PROXY_OWNED_CACHE, "ast(LBM_ax/_core.py::_ScalarFieldProxy)"


def _base_name(value: ast.expr) -> str | None:
    """``self.TF`` -> 'TF', ``lb.TS`` -> 'TS', else None."""
    if isinstance(value, ast.Attribute) and isinstance(value.value, (ast.Name, ast.Attribute)):
        return value.attr
    return None


def probe_bridge(files: list[Path]) -> list[tuple[str, int, str]]:
    owned, provenance = _proxy_owned_names()
    findings: list[tuple[str, int, str]] = []
    scanned = 0
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, SyntaxError):
            continue
        hit_in_file = False
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, ast.AugAssign):
                targets = [node.target]
            for tgt in targets:
                if not isinstance(tgt, ast.Attribute):
                    continue
                if _base_name(tgt.value) not in PROXY_FIELDS:
                    continue
                name = tgt.attr
                if name in owned:
                    continue
                # a method call like TF.set_BC(...) is not a property write
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    if isinstance(node.value.func, ast.Attribute) and node.value.func.attr == name:
                        continue
                hit_in_file = True
                # Only shared/multi-format layers can reach the ax proxy; a
                # write inside LBM2D/ or LBM3D/ hits a real ScalarField object.
                parts = path.relative_to(SRC.parent.parent).parts
                layer = parts[2] if len(parts) > 2 else "?"
                scope = (
                    "ax-reachable"
                    if layer in {"common", "config", "run", "util", "transport"}
                    else f"format-local({layer})"
                )
                findings.append(
                    (
                        str(path.relative_to(SRC.parent.parent)),
                        node.lineno,
                        f"[{scope}] write to .{name} is NOT registered in "
                        f"_MODEL_ATTRS — on ax such a write lands on the "
                        f"throwaway proxy and is dropped silently",
                    )
                )
        if hit_in_file:
            scanned += 1
    print(f"[bridge] proxy-owned/registered names: {len(owned)}  source={provenance}")
    return findings


def _is_static_call(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "static"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "ti"
    )


def _is_constant_index(sl: ast.expr) -> bool:
    if isinstance(sl, ast.Constant):
        return True
    if isinstance(sl, ast.Tuple):
        return all(isinstance(e, ast.Constant) for e in sl.elts)
    return False


def _touches_device_data(node: ast.expr) -> bool:
    """True when the operand reads a field at a *loop* index (runtime value)."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript) and not _is_constant_index(sub.slice):
            return True
    return False


def _boolop_mixes_static_and_runtime(op: ast.BoolOp) -> bool:
    """The documented pitfall: ``ti.static(flag) and <runtime condition>``.

    A BoolOp made only of compile-time operands (``ti.static(a and b)``, enum
    comparisons, constant-indexed python lists) is the *recommended* form and
    must not be reported — only a mix of a static flag with a device-read
    operand fails to erase the block.
    """
    has_static = any(_is_static_call(v) for v in op.values)
    has_runtime = any(
        _touches_device_data(v) and not _is_static_call(v) for v in op.values
    )
    return has_static and has_runtime


def _deco_names(fn: ast.FunctionDef) -> set[str]:
    out: set[str] = set()
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Attribute):
            out.add(dec.attr)
        elif isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
            out.add(dec.func.attr)
    return out


def _collect_static_arg_spans(call: ast.Call) -> list[tuple[int, int]]:
    """Line spans covered by ``ti.static(...)`` argument expressions."""
    spans = []
    for node in ast.walk(call):
        if _is_static_call(node) and node.args:
            a = node.args[0]
            spans.append((a.lineno, getattr(a, "end_lineno", a.lineno)))
    return spans


def _scan_kernel_body(fn, rel: str, findings: list[tuple[str, int, str]]) -> None:
    kind = "kernel" if "kernel" in _deco_names(fn) else "func"
    static_arg_spans: list[tuple[int, int]] = []
    for node in ast.walk(fn):
        if _is_static_call(node) and node.args:
            a = node.args[0]
            static_arg_spans.append((a.lineno, getattr(a, "end_lineno", a.lineno)))

    # K1/K3/K5/K6 — expression-level rules
    for node in ast.walk(fn):
        if isinstance(node, ast.Compare):
            for op, comparator in zip(node.ops, node.comparators, strict=False):
                if isinstance(op, (ast.Is, ast.IsNot)) and isinstance(comparator, ast.Constant) \
                        and comparator.value is None:
                    findings.append(
                        (rel, node.lineno,
                         f"K1 [{kind}] `{ast.unparse(node)}` — use a ti.field(int) flag, "
                         f"not `is/is not None` inside a kernel")
                    )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "len":
            in_static = any(
                s <= node.lineno <= e for s, e in static_arg_spans
            )
            if not in_static:
                findings.append(
                    (rel, node.lineno,
                     f"K3 [{kind}] bare len() — bind with `n = ti.static(len(...))`")
                )
        elif isinstance(node, ast.BoolOp) and _boolop_mixes_static_and_runtime(node):
            findings.append(
                (rel, node.lineno,
                 f"K5 [{kind}] ti.static(flag) ANDed/ORed with a runtime operand — "
                 f"the static flag does not erase the block in Taichi 1.7.4")
            )
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            lo = node.left if isinstance(node.left, ast.Constant) else None
            ro = node.right if isinstance(node.right, ast.Constant) else None
            eps = None
            sub = None
            for const, other in ((lo, node.right), (ro, node.left)):
                if isinstance(const, ast.Constant) and isinstance(const.value, float) \
                        and 0 < const.value <= 1e-8:
                    eps, sub = const.value, other
            if eps is not None and isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Sub):
                findings.append(
                    (rel, node.lineno,
                     f"K6 [{kind}] `(...) + {eps:g}` guard — f32+LLVM re-association "
                     f"can swallow the epsilon; use ti.max")
                )

    # K2 — bare return inside a non-static if
    for node in ast.walk(fn):
        if isinstance(node, ast.Return) and node.value is not None:
            continue
        if not isinstance(node, ast.Return):
            continue
        # walk ancestors is not available in ast; re-derive by scanning If nodes
        for parent in ast.walk(fn):
            if isinstance(parent, ast.If) and not _is_static_call(parent.test):
                if parent.lineno <= node.lineno <= getattr(parent, "end_lineno", node.lineno):
                    if any(child is node for child in parent.body):
                        findings.append(
                            (rel, node.lineno,
                             f"K2 [{kind}] bare return inside non-static if — "
                             f"rewrite as if/else")
                        )

    # K4 — static-if block assigning a pre-declared name with a ti.static RHS
    predecl: set[str] = set()
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            predecl.add(stmt.targets[0].id)
    for stmt in ast.walk(fn):
        if not isinstance(stmt, ast.If) or not _is_static_call(stmt.test):
            continue
        for body_stmt in stmt.body:
            for sub in ast.walk(body_stmt):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 \
                        and isinstance(sub.targets[0], ast.Name):
                    name = sub.targets[0].id
                    if name in predecl and _is_static_call(sub.value):
                        findings.append(
                            (rel, sub.lineno,
                             f"K4 [{kind}] `{name} = ti.static(...)` inside a static-if "
                             f"shadows the pre-declared `{name}` — the outer scope keeps "
                             f"the pre-declared value silently")
                        )


def probe_kernels(files: list[Path]) -> list[tuple[str, int, str]]:
    findings: list[tuple[str, int, str]] = []
    n_kernels = 0
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, SyntaxError):
            continue
        rel = str(path.relative_to(SRC.parent.parent))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                deco = _deco_names(node)
                if deco & {"kernel", "func"}:
                    n_kernels += 1
                    _scan_kernel_body(node, rel, findings)
    print(f"[kernels] @ti.kernel/@ti.func scanned: {n_kernels}")
    return findings


def _py_files(targets: list[str]) -> list[Path]:
    files: list[Path] = []
    for t in targets:
        p = Path(t)
        if not p.is_absolute():
            p = SRC.parent.parent / p
        if p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
        elif p.is_file():
            files.append(p)
    return [f for f in files if "site-packages" not in str(f)]


_ROOT = SRC.parent.parent
_REFERENCE_DIRS = ("src", "tests", "scripts", "examples", "frontend", "cpp")


def probe_deadcode(files: list[Path]) -> list[tuple[str, int, str]]:
    """Defs whose name never appears again anywhere in the tree.

    A *candidate* list, not a verdict: Taichi/pytest entry points and
    getattr-dispatched names have no textual caller. Everything carrying a
    decorator or a documented dispatch role must be checked by hand.
    """
    text = []
    for d in _REFERENCE_DIRS:
        p = _ROOT / d
        if p.is_dir():
            text.extend(f.read_text(encoding="utf-8", errors="ignore")
                        for f in sorted(p.rglob("*.py")))
    blob = "\n".join(text)
    # one tokenisation pass, then O(1) lookups per definition
    token_counts = Counter(re.findall(r"\w+", blob))

    findings: list[tuple[str, int, str]] = []
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, SyntaxError):
            continue
        rel = str(path.relative_to(_ROOT))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            name = node.name
            if name.startswith(("test_", "__", "_Scalar")):
                continue
            if isinstance(node, ast.ClassDef) and not node.body:
                continue
            n = token_counts[name]
            if n <= 1:
                deco = ",".join(sorted(_deco_names(node))) if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef)) else "class"
                findings.append(
                    (rel, node.lineno,
                     f"K7 [{deco or 'plain'}] `{name}()` has no textual caller in "
                     f"src/tests/scripts/examples/frontend/cpp — dead-code candidate")
                )
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("probe", choices=["bridge", "kernels", "deadcode", "all"])
    ap.add_argument("--target", nargs="*", default=None,
                    help="files/dirs to scan (default: whole src/LBM)")
    ap.add_argument("--strict", action="store_true", help="exit 1 when anything is found")
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args(argv)

    files = _py_files(args.target or [str(SRC)])
    probes = ["bridge", "kernels", "deadcode"] if args.probe == "all" else [args.probe]

    total = 0
    for probe in probes:
        if probe == "bridge":
            findings = probe_bridge(files)
        elif probe == "kernels":
            findings = probe_kernels(files)
        else:
            findings = probe_deadcode(files)
        print(f"\n=== {probe}: {len(findings)} finding(s) over {len(files)} file(s) ===")
        for rel, line, detail in findings[: args.limit]:
            print(f"{probe}\t{rel}:{line}\t{detail}")
        if len(findings) > args.limit:
            print(f"... {len(findings) - args.limit} more (raise --limit)")
        total += len(findings)
    print(f"\nTOTAL findings = {total}")
    return 1 if (args.strict and total) else 0


if __name__ == "__main__":
    sys.exit(main())
