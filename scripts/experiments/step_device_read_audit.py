"""Audit the three formats' Python-domain step methods for device→host reads.

Role:
    Detect any per-step device→host scalar read of the form ``self.<field>[None]``
    in the 2D/3D/ax ``step`` / ``step_*`` / ``_step_*`` methods. Such a read is a
    device→host copy that forces a full device sync (~120 µs on this host,
    independent of grid size) — the exact waste the host-mirror optimization
    removed. Kernel bodies are free to read fields (device memory is cheap) and
    are skipped.

Callers:
    tests/misc/test_step_device_read_audit.py (gate + teeth), manual audits.

Why this is broader than the step-gate-mirror tests
---------------------------------------------------
    `test_step_gate_mirrors_2d.py` / `test_ax_step_gate_mirrors.py` check a
    hard-coded list of 6 device gate fields. This tool derives the FULL set of
    ``ti.field`` names from each ``_core.py`` (54/74/85 fields) and scans every
    step-prefixed Python method, so a *new* field read reintroduced by a future
    edit is caught rather than slipping past a stale allow-list.

What it is / is NOT (AGENTS R63/R72)
------------------------------------
    - IS a source-derived structural check: any ``<obj>.<field>[None]`` in LOAD
      context inside a Python-domain step method is reported, including aliased
      solver references (``lbm.visco[None]``) in step-bearing helper modules.
    - NOT a bandwidth/speed claim and NOT a runtime measurement.
    - HAS TEETH: each format must yield at least one step-prefixed Python method
      and at least one parsed field; otherwise --check exits nonzero (NO TEETH).
      Writes (``self.f[None] = v``) and one-time ``tLattice == 0`` init guards are
      deliberately not counted.
"""
import argparse
import ast
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

FORMATS = {
    "2d": {"package": "LBM2D", "evolution": "src/LBM/LBM2D/_evolution.py"},
    "3d": {"package": "LBM3D", "evolution": "src/LBM/LBM3D/_evolution.py"},
    "ax": {"package": "LBM_ax", "evolution": "src/LBM/LBM_ax/_evolution.py"},
}
# Helper modules can host step-prefixed Python methods that read solver 0-D fields
# through an alias (e.g. 3D SLBM's `step()` reads `lbm.visco[None]`). Scanning only
# _evolution.py and only `self.<field>` misses those. Add every package .py that
# can carry a step method; _is_kernel still skips device-side bodies.
HELPER_GLOBS = ("_slbm.py", "_flow.py", "_boundary.py", "_scalar.py")
MIN_FIELDS = 10       # a format with fewer parsed fields is a parse failure (NO TEETH)
MIN_METHODS = 1        # a format with no step method scanned is a parse failure


def field_names(core_path):
    """Return the set of ``self.<name>`` assigned from ``ti.field(...)``."""
    tree = ast.parse(core_path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or not isinstance(node.value, ast.Call):
            continue
        fn = node.value.func
        is_field = (isinstance(fn, ast.Attribute) and fn.attr == "field") or \
                   (isinstance(fn, ast.Name) and fn.id == "field")
        if not is_field:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for tgt in targets:
            if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) \
                    and tgt.value.id == "self":
                names.add(tgt.attr)
    return names


def _is_kernel(func):
    for dec in func.decorator_list:
        name = dec.attr if isinstance(dec, ast.Attribute) else \
               dec.id if isinstance(dec, ast.Name) else ""
        if name in ("kernel", "func"):
            return True
    return False


def _scan_tree(tree, fields, module):
    """Collect step methods and aliased 0-D field LOAD reads from one AST.

    A read is any ``<obj>.<field>[None]`` in LOAD context where ``<field>`` is a
    solver field name. The object may be ``self``, ``self.LBM``, or a local alias
    such as ``lbm = self.LBM`` — all force the same device→host sync.
    """
    methods = []
    reads = []
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        for fn in [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            if not (fn.name == "step" or fn.name.startswith("step_") or fn.name.startswith("_step")):
                continue
            if _is_kernel(fn):
                continue
            methods.append(fn.name)
            for node in ast.walk(fn):
                if not (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)):
                    continue
                base = node.value
                if not isinstance(base, ast.Attribute) or base.attr not in fields:
                    continue
                sl = node.slice
                if isinstance(sl, ast.Constant) and sl.value is None:
                    try:
                        obj = ast.unparse(base.value)
                    except Exception:
                        obj = "?"
                    reads.append({"method": fn.name, "field": base.attr,
                                  "line": node.lineno, "object": obj, "module": module})
    return methods, reads


def scan_evolution(evolution_path, fields):
    """Backward-compatible single-module scanner (used by the mutation gate test)."""
    tree = ast.parse(evolution_path.read_text(encoding="utf-8"))
    methods, reads = _scan_tree(tree, fields, evolution_path.name)
    return sorted(set(methods)), reads


def scan_format(package, fields):
    """Scan the evolution module plus step-bearing helper modules of one format."""
    pkg = ROOT / "src/LBM" / package
    files = [pkg / "_evolution.py"] + [pkg / g for g in HELPER_GLOBS if (pkg / g).exists()]
    methods = []
    reads = []
    for f in files:
        m, r = _scan_tree(ast.parse(f.read_text(encoding="utf-8")), fields, f.name)
        methods += m
        reads += r
    return sorted(set(methods)), reads


def census():
    result = {"kind": "step_device_read_audit", "verdict": "OK", "formats": {}}
    for fmt, spec in FORMATS.items():
        core = ROOT / "src/LBM" / spec["package"] / "_core.py"
        fields = field_names(core)
        methods, reads = scan_format(spec["package"], fields)
        result["formats"][fmt] = {
            "fields_parsed": len(fields),
            "methods_scanned": methods,
            "device_reads": reads,
        }
        if len(fields) < MIN_FIELDS or len(methods) < MIN_METHODS:
            result["verdict"] = "NO_TEETH"
    if any(result["formats"][f]["device_reads"] for f in FORMATS):
        result["verdict"] = "DEVICE_READ_PRESENT"
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", help="write JSON evidence to this path")
    p.add_argument("--check", action="store_true",
                   help="exit nonzero on any device read or NO TEETH")
    args = p.parse_args(argv)
    r = census()
    text = json.dumps(r, ensure_ascii=False, indent=2)
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.check and r["verdict"] != "OK":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
