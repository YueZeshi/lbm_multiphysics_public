"""slow_lane_red_classifier.py — separate a stale xfail polarity from a real red in a lane log.

Why this exists
---------------
A strict ``xfail`` whose test *passes* is reported by pytest with
``outcome="failed"`` and a ``[XPASS(strict)]`` longrepr, so in a ``-q`` lane log
it is indistinguishable from a genuine assertion failure: both appear as
``FAILED <nodeid>``.  The axisymmetric slow lane
(``scripts/run_tests_serialized.py tests/axisym -m "slow or not slow"``) is
exactly where xfail-pinned defect readings rot without anybody noticing — and
reading its red count as "the solver is broken" would be wrong for every leg in
the first family.

Classification (AST only, pure stdlib, zero Taichi / zero JIT):

* an ``xfail`` applies to the leg -> ``XPASS``/``XPASS(strict)``
      the leg's own contract says "this is expected to fail", so a FAILED entry
      means the pinned defect no longer reproduces: **a gate question**, not a
      physics question.
* no ``xfail`` applies            -> ``ASSERTION``
      a real numeric/behavioural red: **a solver question**.

Only the *applicability* of the marker is decided here (decorator on the leg,
module-level ``pytestmark``, or class-level ``pytestmark`` for methods) — the
tool does not adjudicate the physics and does not touch any gate.

Usage::

    python scripts/experiments/slow_lane_red_classifier.py _tmp/axfast/run_slow.log --tree .
    python scripts/experiments/slow_lane_red_classifier.py --self-test
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tempfile
from pathlib import Path

FAILED_RE = re.compile(
    r"^FAILED\s+(\S+?)::(?:([A-Za-z_][\w]*)::)?([A-Za-z_][\w]*)(\[[^\]]*\])?\s*$"
)


def _read_text(path: Path) -> str:
    """Read a text file, honouring a BOM.

    Load-bearing: the lane logs come from a background-job capture that writes
    **UTF-16LE with a BOM**, while the PowerShell probe on the same file looks
    fine (PowerShell honours the BOM and overrides ``-Encoding``).  Reading those
    bytes as UTF-8 yields mojibake with zero ``FAILED`` matches, i.e. a
    classifier that silently reports "no reds".
    """
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig", errors="replace")


def _const(node: ast.AST):
    return node.value if isinstance(node, ast.Constant) else None


def _xfail_of(decorator_list: list[ast.AST]) -> tuple[bool, str] | None:
    """``(strict, reason)`` when one of these decorators is ``pytest.mark.xfail``."""
    for dec in decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if not (isinstance(target, ast.Attribute) and target.attr == "xfail"):
            continue
        strict, reason = False, ""
        if isinstance(dec, ast.Call):
            for kw in dec.keywords:
                if kw.arg == "strict":
                    strict = bool(_const(kw.value))
                elif kw.arg == "reason":
                    reason = ast.unparse(kw.value)[:70]
        return strict, reason
    return None


def _pytestmark_xfail(node: ast.Module | ast.ClassDef) -> tuple[bool, str] | None:
    """``pytestmark`` (single marker or list) on a module or class body."""
    for stmt in node.body:
        if not isinstance(stmt, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets):
            continue
        values = stmt.value.elts if isinstance(stmt.value, ast.List) else [stmt.value]
        for value in values:
            target = value.func if isinstance(value, ast.Call) else value
            if isinstance(target, ast.Attribute) and target.attr == "xfail":
                strict, reason = False, ""
                if isinstance(value, ast.Call):
                    for kw in value.keywords:
                        if kw.arg == "strict":
                            strict = bool(_const(kw.value))
                        elif kw.arg == "reason":
                            reason = ast.unparse(kw.value)[:70]
                return strict, reason
    return None


def classify(module_path: Path, leg: str, class_name: str | None = None) -> tuple[str, str]:
    """``(classification, note)`` for one leg of one module.

    ``class_name`` is the pytest node id's optional class component; a marker on
    the class body (``pytestmark``) applies to its methods.
    """
    tree = ast.parse(_read_text(module_path))
    if class_name:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == leg:
                        return _verdict(
                            _xfail_of(item.decorator_list) or _pytestmark_xfail(node)
                        )
                return "UNRESOLVED", f"no def {class_name}.{leg}() in {module_path.name}"
        return "UNRESOLVED", f"no class {class_name} in {module_path.name}"
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == leg:
            return _verdict(_xfail_of(node.decorator_list) or _pytestmark_xfail(tree))
    # unqualified fallback: a method reported without its class (should not
    # happen, but a silent UNRESOLVED here would hide a real red)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == leg:
                    return _verdict(
                        _xfail_of(item.decorator_list) or _pytestmark_xfail(node)
                    )
    return "UNRESOLVED", f"no def {leg}() found in {module_path.name}"


def _ascii(text: str) -> str:
    """Console-safe rendering: a note can quote any source file's reason string.

    The console encoding is not ours to choose (a piped stdout is GBK on this
    host), and the reason text comes from arbitrary test modules, so anything
    printed here is escaped down to ASCII instead of betting on the code page.
    """
    return text.encode("ascii", "backslashreplace").decode("ascii")


def _verdict(marker: tuple[bool, str] | None) -> tuple[str, str]:
    if marker is None:
        return "ASSERTION", "no xfail applies -> a real red (solver question)"
    strict, reason = marker
    tag = "XPASS(strict)" if strict else "XPASS"
    return tag, f"xfail applies -> the pinned defect stopped reproducing: {reason}"


def _self_test() -> int:
    """Two synthetic modules: only the marker decides the verdict."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plain = root / "test_plain.py"
        plain.write_text(
            "def test_a():\n    assert 1 == 2\n", encoding="utf-8"
        )
        strict = root / "test_strict.py"
        strict.write_text(
            "import pytest\n\n"
            "pytestmark = pytest.mark.slow\n\n"
            "@pytest.mark.xfail(strict=True, reason='A22')\n"
            "def test_a():\n    assert 1 == 2\n",
            encoding="utf-8",
        )
        classy = root / "test_classy.py"
        classy.write_text(
            "import pytest\n\n"
            "class TestX:\n"
            "    pytestmark = pytest.mark.xfail(strict=False, reason='legacy')\n\n"
            "    def test_a(self):\n        assert 1 == 2\n",
            encoding="utf-8",
        )
        got = {
            "plain": classify(plain, "test_a")[0],
            "strict": classify(strict, "test_a")[0],
            "classy": classify(classy, "test_a")[0],
        }
    expected = {"plain": "ASSERTION", "strict": "XPASS(strict)", "classy": "XPASS"}
    if got != expected:
        print(f"SELF-TEST FAILED: got {got}, expected {expected}")
        return 1
    print(f"self-test OK: {got}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", help="lane log to read FAILED node ids from")
    parser.add_argument("--tree", default=".", help="repository root (default: cwd)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()
    if not args.log:
        parser.error("either a log path or --self-test is required")

    tree = Path(args.tree).resolve()
    seen: list[tuple[str, str, str, str]] = []
    for line in _read_text(Path(args.log)).splitlines():
        match = FAILED_RE.match(line.strip())
        if not match:
            continue
        module, klass, leg, params = (
            match.group(1),
            match.group(2),
            match.group(3),
            match.group(4) or "",
        )
        path = tree / module
        if not path.exists():
            seen.append((module, (klass + "::" if klass else "") + leg + params,
                         "UNRESOLVED", "module not found in tree"))
            continue
        verdict, note = classify(path, leg, klass)
        seen.append((module, (klass + "::" if klass else "") + leg + params, verdict, note))

    if not seen:
        print("NO TEETH: the log contains no 'FAILED <nodeid>' line -- nothing was classified")
        return 1

    width = max(len(f"{m}::{l}") for m, l, _, _ in seen)
    counts: dict[str, int] = {}
    print(f"{'leg'.ljust(width)}  verdict          note")
    print("-" * (width + 20))
    for module, leg, verdict, note in sorted(seen, key=lambda r: r[1]):
        node = f"{module}::{leg}"
        counts[verdict] = counts.get(verdict, 0) + 1
        print(f"{node.ljust(width)}  {verdict:<16} {_ascii(note)}")
    summary = "  ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"\n{len(seen)} red leg(s): {summary}")
    print(
        "reading: XPASS* = the gate's own contract says 'this must fail' -> stale polarity "
        "(gate question); ASSERTION = a real red (solver question)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
