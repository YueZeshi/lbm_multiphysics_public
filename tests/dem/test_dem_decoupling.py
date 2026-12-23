"""Static decoupling gate: the DEM core must not import the LBM solver.

Role:
    Scan ``src/DEM/{_core,_contact,_neighbor,_io}.py`` for solver imports,
    ``importlib`` indirection and ``lbm`` handles; only ``_couple.py`` may touch
    the solver. Also proves the gate reads files (files_read >= 3) and that the
    scanner catches a planted violation in a temporary package.
Callers:
    pytest (fast lane; skips only while ``src/DEM`` does not exist)
"""

import pytest

from tests.dem import decoupling
from tests.dem._gates import format_report, gate_decoupling
from tests.dem._pytest_support import run_gate


def test_scanner_catches_a_planted_solver_import(tmp_path):
    pkg = tmp_path / "LBM_DEM"
    pkg.mkdir()
    for name in ("_core.py", "_contact.py", "_neighbor.py"):
        (pkg / name).write_text("import taichi as ti\n", encoding="utf-8")
    (pkg / "_contact.py").write_text("from LBM.LBM2D import LBM2D\n", encoding="utf-8")
    report = decoupling.scan_package(pkg)
    assert report["state"] == "fail", report
    assert report["files_read"] >= 3, report
    assert any("LBM2D" in hit["detail"] for hit in report["violations"]), report


def test_missing_module_is_a_loud_error_not_a_pass(tmp_path):
    pkg = tmp_path / "LBM_DEM2"
    pkg.mkdir()
    (pkg / "_core.py").write_text("import taichi as ti\n", encoding="utf-8")
    with pytest.raises(decoupling.DecouplingError):
        decoupling.scan_package(pkg)


def test_self_check_passes():
    ok, rows = decoupling.self_check()
    assert ok, [row for row in rows if not row["ok"]]


def test_delivered_package_has_no_solver_imports():
    report = run_gate(gate_decoupling)
    assert report["metrics"]["files_read"] >= 3
    assert report["metrics"]["violations"] == 0, format_report(report)
    assert report["note"].startswith("core=")
