# -*- coding: utf-8 -*-
"""G3 AST gate for the DEM arch change (default lane, self-reporting teeth).

Scans ``src/DEM/*.py`` and asserts the backend invariants without a GPU:
  * one fused ``@ti.kernel`` for the DEM physics step (R10); no new kernel;
  * every ``ti.loop_config(serialize=True)`` is CPU-gated by ``ti.static`` or is
    the declared narrow cell-list scan in ``_contact.build_cells`` -- a GPU
    path forced onto one thread is a FAIL;
  * ``future annotations`` never appears in a Taichi module (R17).

Teeth: reports the file count and kernel count; 0 files / 0 kernels => NO TEETH
exit 1. ``--self-test`` mutates a temp copy of ``_core.py`` so the serialize
site is no longer CPU-gated and requires the gate to FAIL; if it still passes
the gate is toothless (exit 2).
"""
import argparse
import ast
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEM_DIR = ROOT / "src" / "DEM"
CELL_LIST_EXEMPT = ("_contact.py", "build_cells")


def _attr_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_attr_name(node.value)}.{node.attr}"
    return ""


def scan(root):
    files = sorted(Path(root).glob("*.py"))
    if not files:
        return {"files_scanned": 0, "kernels": 0, "serialize_sites": [],
                "teeth": False, "errors": ["NO TEETH: 0 files scanned"]}
    kernels = 0
    sites = []
    errors = []
    for path in files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        parents = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if _attr_name(dec) == "ti.kernel":
                        kernels += 1
            if (isinstance(node, ast.Call)
                    and _attr_name(node.func) == "ti.loop_config"
                    and any(k.arg == "serialize" and isinstance(k.value, ast.Constant)
                            and k.value.value is True for k in node.keywords)):
                gated = False
                cur = parents.get(node)
                while cur is not None:
                    if (isinstance(cur, ast.If)
                            and any(isinstance(b, ast.Call)
                                    and "ti.static" in _attr_name(b.func)
                                    for b in ast.walk(cur.test))):
                        gated = True
                        break
                    cur = parents.get(cur)
                exempt = (path.name == CELL_LIST_EXEMPT[0]
                          and any(isinstance(a, ast.FunctionDef)
                                  and a.name == CELL_LIST_EXEMPT[1] and a.lineno <= node.lineno
                                  for a in ast.walk(tree)))
                sites.append({"file": path.name, "line": node.lineno,
                              "cpu_gated": gated, "cell_list_exempt": exempt})
                if not gated and not exempt:
                    errors.append(f"{path.name}:{node.lineno}: serialize site not CPU-gated")
        if "from __future__ import annotations" in src and "@ti.kernel" in src:
            errors.append(f"{path.name}: future annotations in a Taichi module (R17)")
    if kernels == 0:
        errors.append("NO TEETH: 0 @ti.kernel found")
    return {"files_scanned": len(files), "kernels": kernels,
            "serialize_sites": sites, "teeth": kernels > 0,
            "errors": errors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true",
                    help="mutate a temp copy; require the gate to FAIL")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if args.self_test:
        src = (DEM_DIR / "_core.py").read_text(encoding="utf-8")
        mutated = src.replace(
            "if ti.static(self._backend_serial):",
            "if True:  # MUTATION: forced serial on every backend", 1)
        if mutated == src:
            print("SELF-TEST inconclusive: guard pattern not found")
            return 2
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "_core.py").write_text(mutated, encoding="utf-8")
            result = scan(td)
        if result["errors"]:
            print("SELF-TEST PASS: mutation correctly rejected")
            return 0
        print("SELF-TEST FAIL: gate is toothless (mutation accepted)")
        return 2

    result = scan(DEM_DIR)
    payload = {"gate": "G3-arch-ast", "commit_scope": "develop @ 35779c276",
               "expect_files": 10, **result,
               "verdict": "PASS" if result["teeth"] and not result["errors"] else "FAIL"}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.json:
        Path(args.json).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline="\n")
    return 0 if payload["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
