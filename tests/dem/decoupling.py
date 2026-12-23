"""AST gate: the DEM core must not know about the LBM solver.

Role:
    Parse the shipped DEM sub-package and fail when a core module (``_core``,
    ``_contact``, ``_neighbor``, ``_io``) imports a solver module, imports one
    dynamically, or holds an ``lbm`` object. ``_couple`` is the one sanctioned
    bridge and is reported, never failed. The scanner proves it has teeth on
    synthetic sources before it judges real files.
Callers:
    tests/dem/test_dem_decoupling.py, tests/dem/run_benchmarks.py
"""

import ast
from pathlib import Path

PACKAGE_RELATIVE = Path("src") / "DEM"

# Modules that make up the decoupled core. Anything not listed here (notably
# _couple.py) may speak to the solver.
CORE_MODULES = ("_core.py", "_contact.py", "_neighbor.py", "_io.py")
# The design promise needs at least these three to exist before the gate can
# claim the core is decoupled.
REQUIRED_MODULES = ("_core.py", "_contact.py", "_neighbor.py")
BRIDGE_MODULE = "_couple.py"

# Absolute solver packages that a core module must never import. Matching is by
# dotted prefix, so ``LBM.LBM2D._core`` is caught as well.
FORBIDDEN_PREFIXES = (
    "LBM.LBM2D",
    "LBM.LBM3D",
    "LBM.LBM_ax",
    "LBM.run",
    "LBM.app",
    "LBM.cli",
    "LBM.sampling",
)
FORBIDDEN_NAMES = ("lbm", "lbm2d", "lbm3d", "lbm_ax")
ALLOWED_LBM_PREFIXES = ("DEM",)


class DecouplingError(AssertionError):
    """A core module reaches into the solver."""


def _violation(kind, filename, lineno, detail):
    return {"kind": kind, "file": filename, "line": int(lineno), "detail": detail}


def _is_forbidden_module(dotted, names=()):
    """Return the offending dotted names for one import statement."""
    dotted = dotted or ""
    if dotted == "LBM":
        return [f"LBM.{name}" for name in names if f"LBM.{name}".startswith(FORBIDDEN_PREFIXES)]
    if dotted == "DEM" or dotted.startswith("DEM."):
        return []
    if dotted == "LBM" or dotted.startswith("LBM."):
        # Any other part of the solver package couples the core to it; no
        # cherry-picked allow list, so a new helper module cannot slip through.
        return [dotted]
    return []


def scan_source(text, filename="<synthetic>"):
    """Return the list of decoupling violations in one source string."""
    tree = ast.parse(text, filename=filename)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in _is_forbidden_module(alias.name):
                    hits.append(_violation("import", filename, node.lineno, bad))
                if alias.name == "importlib":
                    hits.append(_violation("dynamic-import", filename, node.lineno, "import importlib"))
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import inside DEM: decoupled by construction
                continue
            module = node.module or ""
            names = [alias.name for alias in node.names]
            for bad in _is_forbidden_module(module, names):
                hits.append(_violation("from-import", filename, node.lineno, f"from {module} import {names}"))
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in ("import_module", "__import__") and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    for bad in _is_forbidden_module(arg.value):
                        hits.append(_violation("dynamic-import", filename, node.lineno, arg.value))
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_NAMES:
                hits.append(_violation("solver-handle", filename, node.lineno, f".{node.attr}"))
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                hits.append(_violation("solver-handle", filename, node.lineno, node.id))
    return hits


# Each entry is (source, must_be_flagged). The live gate refuses to run until
# every synthetic case comes out as expected, so a scanner that silently stops
# matching cannot report "clean".
SELF_CHECK = (
    ("from LBM.LBM2D import LBM2D", True),
    ("from LBM import LBM3D", True),
    ("import LBM.LBM_ax", True),
    ("import importlib\nmod = importlib.import_module('LBM.LBM2D')", True),
    ("class P:\n    def __init__(self, lbm):\n        self.lbm = lbm", True),
    ("def f(lbm3d):\n    return lbm3d.step()", True),
    ("from LBM.run import runner", True),
    ("import numpy as np\nimport taichi as ti", False),
    ("from DEM._contact import contact", False),
    ("from ._contact import contact", False),
    ("from DEM import DEMSystem", False),
)


def self_check():
    """Run the synthetic teeth check; returns ``(ok, rows)``."""
    rows = []
    ok = True
    for text, want in SELF_CHECK:
        hits = scan_source(text)
        got = bool(hits)
        ok = ok and got == want
        rows.append({"source": text.replace("\n", " ; "), "want_hit": want, "hits": hits, "ok": got == want})
    return ok, rows


def package_dir(root=None):
    """Locate ``src/DEM`` from a repository root (default: this checkout)."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    return root / PACKAGE_RELATIVE


def scan_package(directory=None, root=None):
    """Scan the shipped DEM package and return a self-describing report.

    ``state`` is ``skip`` when the package is absent (the DEM implementation
    has not landed yet) and ``pass`` when it exists and every core module is
    clean. Teeth: fewer than 3 core files read, or a required module missing,
    raises so an empty package cannot masquerade as decoupled.
    """
    directory = Path(directory) if directory is not None else package_dir(root)
    if not directory.is_dir():
        return {"state": "skip", "directory": str(directory), "reason": "DEM package not present", "files_read": 0}

    files = sorted(path.name for path in directory.glob("*.py"))
    if not files:
        raise DecouplingError(f"NO TEETH: {directory} exists but holds no .py files")
    missing = [name for name in REQUIRED_MODULES if name not in files]
    if missing:
        raise DecouplingError(f"NO TEETH: required core modules missing from {directory}: {missing}")

    scanned = []
    violations = []
    for name in files:
        if name not in CORE_MODULES:
            continue
        path = directory / name
        # ``utf-8-sig``: a BOM would otherwise reach ``ast.parse`` as U+FEFF
        # and turn one module into a parse error instead of a scan result.
        text = path.read_text(encoding="utf-8-sig")
        scanned.append(name)
        violations.extend(scan_source(text, filename=name))
    if len(scanned) < 3:
        raise DecouplingError(f"NO TEETH: only {len(scanned)} core files scanned: {scanned}")

    bridge = None
    if BRIDGE_MODULE in files:
        bridge = scan_source(
            (directory / BRIDGE_MODULE).read_text(encoding="utf-8-sig"), filename=BRIDGE_MODULE
        )
    return {
        "state": "pass" if not violations else "fail",
        "directory": str(directory),
        "files_total": len(files),
        "files_read": len(scanned),
        "core_scanned": scanned,
        "missing": missing,
        "bridge_violations": bridge or [],
        "violations": violations,
    }


def report_lines(report):
    """Human-readable report used by the evidence script."""
    lines = [
        f"decoupling: state={report['state']} dir={report['directory']}",
        f"decoupling: files_read={report.get('files_read', 0)} core={report.get('core_scanned', [])}",
    ]
    for hit in report.get("violations", []):
        lines.append(f"  VIOLATION {hit['file']}:{hit['line']} {hit['kind']} {hit['detail']}")
    if report.get("bridge_violations"):
        lines.append(f"decoupling: _couple.py references solver (allowed): {len(report['bridge_violations'])}")
    return lines
