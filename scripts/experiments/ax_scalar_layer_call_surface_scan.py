"""Stale call-site scan for the ax scalar-layer split .

``AxialScalarSolver`` (``src/LBM/LBM_ax/_step_sources.py``) took the temperature /
species / scalar-streaming methods out of ``AxialFlowSolver`` (``_flow.py``).  Any
call site still written as ``self.flow.<scalar method>`` is a silent breakage: the
attribute exists on the wrapper, the method does not exist on the flow class, and
only the leg that touches it fails at runtime.

This scan derives the scalar method list from the AST (not from a hand-written
word list, so it cannot rot when the class changes) and reports every
``flow.<name>`` reference in the live tree.

Verdict: the split is call-site-complete when "code-surface hits" == 0.  Mentions
inside dated reports (``tests/docs/experiments/*.md``, ``docs/audit/*.md``) are
provenance records and are NOT rewritten - they are listed separately.

Pure Python, no Taichi import.  Output is GBK-console safe (ASCII escaping), so
this is runnable from a plain Windows console.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_scalar_layer_call_surface_scan.py
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = ["src", "tests", "scripts", "docs", "frontend", "examples", "configs"]
CODE_TOP = {"src", "tests", "scripts", "frontend"}
DATED_PREFIX = ("tests/docs/", "docs/")
SUFFIXES = {".py", ".md", ".yaml", ".yml", ".txt"}
CLASS_FILE = {
    "AxialScalarSolver": "src/LBM/LBM_ax/_step_sources.py",
    "AxialFlowSolver": "src/LBM/LBM_ax/_flow.py",
}


def say(text):
    print(text.encode("ascii", "backslashreplace").decode("ascii"))


def method_names(cls_name):
    path = ROOT / CLASS_FILE[cls_name]
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            return {
                n.name
                for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    raise SystemExit(f"class {cls_name} not found in {path}")


def main():
    scalar = method_names("AxialScalarSolver")
    flow = method_names("AxialFlowSolver")
    shared = sorted(scalar & flow)

    stale = []
    scanned = 0
    for d in SCAN_DIRS:
        base = ROOT / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(ROOT).as_posix()
            parts = set(rel.split("/"))
            if parts & {"tmp", "_tmp", ".git", ".venv", "__pycache__"}:
                continue
            if not p.is_file() or p.suffix not in SUFFIXES:
                continue
            scanned += 1
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            for lineno, line in enumerate(lines, 1):
                for name in scalar:
                    if name in shared:
                        continue
                    if f"flow.{name}" in line:
                        stale.append((rel, lineno, name, line.strip()))

    say(f"scalar methods scanned for: {len(scalar) - len(shared)}")
    if shared:
        say(f"both-class names skipped (dispatchers/__init__): {shared}")
    say(f"files scanned: {scanned}")

    code_hits = [h for h in stale
                 if h[0].split("/")[0] in CODE_TOP and not h[0].startswith(DATED_PREFIX)]
    dated = [h for h in stale if h not in code_hits]

    say(f"\ncode-surface hits: {len(code_hits)}")
    for rel, lineno, name, text in code_hits:
        say(f"  {rel}:{lineno}  [{name}]  {text[:120]}")
    say(f"dated-report mentions (provenance, not rewritten): {len(dated)}")
    for rel, lineno, name, _ in dated:
        say(f"  {rel}:{lineno}  [{name}]")

    say("\nVerdict: the split is call-site-complete when code-surface hits == 0.")
    return 1 if code_hits else 0


if __name__ == "__main__":
    sys.exit(main())
