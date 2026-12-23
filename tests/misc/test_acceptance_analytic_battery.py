"""Gate the analytic acceptance battery (t783a) added by the R86 polarity flip.

Role
    scripts/experiments/lbm3d_acceptance.py judges the parked park6 legs.  Its C1/C2
    criteria were written for the mask-weighted band book, where the 3D-vs-ax offset changes
    sign between 1.0 mm and 0.80 mm.  Under the analytic book (the 3D default since
    8112658d) both meshes are same-signed and small, so C1/C2 have no object: the tool must
    record them and judge the same two meshes with the absolute bounds C-A1/C-A2 (design
    8.15.3).  These legs pin that: the analytic battery must not silently keep judging C1/C2
    (it would read FAIL on a correct table) and must not drop the mask-era rule either.

Callers
    pytest (tests/misc).  Nothing imports this module.
"""

from __future__ import annotations

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "lbm3d_acceptance.py"


def _module():
    spec = importlib.util.spec_from_file_location("lbm3d_acceptance_gate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _row(label, dx_m, ts, x_pct, tfc=None, tss=None, tfs=None):
    """One table row, shaped like _load_check's output (floats, dx in metres)."""
    return {
        "label": label,
        "dx_m": dx_m,
        "t_s": 150.000,
        "TS_center": ts,
        "TF_center": tfc if tfc is not None else ts + 0.5,
        "TS_surface": tss if tss is not None else ts + 170.0,
        "TF_surface": tfs if tfs is not None else ts + 180.0,
        "X_pct": x_pct,
    }


def _analytic_rows(offset_080=0.487):
    """The four legs of the committed analytic table, with the 0.80 mm offset adjustable."""
    return [
        _row("ax:1.0mm", 1.0e-3, 481.233, 18.394),
        _row("3d:1.0mm", 1.0e-3, 481.150, 18.635),
        _row("ax:0.80mm", 8.0e-4, 479.957, 18.161),
        _row("3d:0.80mm", 8.0e-4, 479.957 + offset_080, 18.161 + 0.350),
    ]


def _verdicts(res):
    """label -> verdict (the labels are unique per table)."""
    return {label: verdict for label, verdict, _ in res["verdicts"]}


def test_analytic_closure_records_c1_c2_and_judges_the_absolute_pair():
    res = _module()._evaluate(_analytic_rows(), 1.0e-3, closure="analytic")
    assert res["error"] is None
    labels = [lab for lab, _, _ in res["verdicts"]]
    assert sum(lab.startswith("C1 ") for lab in labels) == 2
    assert sum(lab.startswith("C2 ") for lab in labels) == 2
    assert sum(lab.startswith("C-A1 ") for lab in labels) == 2
    assert sum(lab.startswith("C-A2 ") for lab in labels) == 2
    for label, verdict, _ in res["verdicts"]:
        if label.startswith(("C1 ", "C2 ")):
            assert verdict == "RECORDED", label
        else:
            assert verdict == "PASS", label
    assert res["rc"] == 0


def test_the_080_row_is_paired_with_the_080_ax_leg_not_the_1mm_one():
    """Same-mesh pairing (design 8.15.1): the 0.80 mm 3D leg is read against ax 0.80 mm."""
    res = _module()._evaluate(_analytic_rows(), 1.0e-3, closure="analytic")
    rows = {leg["label"]: leg for leg in res["legs"]}
    assert abs(rows["3d:0.80mm"]["dTS_center"] - 0.487) < 5.0e-4
    assert abs(rows["3d:1.0mm"]["dTS_center"] + 0.083) < 5.0e-4
    # ... and the cross-mesh reading C3 uses is a different number, kept on the reference leg.
    c3 = [d for lab, _, d in res["verdicts"] if lab.startswith("C3 ")][0]
    assert "vs ax:1.0mm" in c3
    assert "-0.789" in c3


def test_mask_closure_still_judges_the_sign_flip():
    """R86: the old rule keeps its legs; only the analytic battery records it."""
    rows = [
        _row("ax:1.0mm", 1.0e-3, 481.233, 18.394),
        _row("3d:1.0mm", 1.0e-3, 476.542, 17.254),
        _row("3d:0.80mm", 8.0e-4, 482.500, 19.494),
    ]
    res = _module()._evaluate(rows, 1.0e-3, closure="mask")
    verdicts = _verdicts(res)
    assert verdicts["C1 sign flip TS_center"] == "PASS", verdicts
    assert verdicts["C2 crossing inside bracket TS_center"] == "PASS", verdicts
    assert not any(lab.startswith("C-A1 ") for lab, _, _ in res["verdicts"])
    assert res["rc"] == 0


def test_analytic_offset_beyond_the_absolute_tolerance_fails():
    res = _module()._evaluate(_analytic_rows(offset_080=3.114), 1.0e-3, closure="analytic")
    failed = [lab for lab, v, _ in res["verdicts"] if v == "FAIL"]
    assert any(lab.startswith("C-A1 ") and "0.80 mm" in lab for lab in failed), failed
    assert res["rc"] == 1


def test_the_analytic_battery_is_the_only_one_that_records_c1_c2():
    mod = _module()
    table = "tests/docs/experiments/park6_3d_2026-11-01/lbm3d_acceptance_legs_analytic.csv"
    assert mod._battery_of(table) == "t783a"
    assert mod._closure_of(table) == "analytic"
    assert mod._closure_of("tests/docs/experiments/park6_3d_2026-11-01/lbm3d_acceptance_legs.csv") == "mask"
    assert mod._closure_of("_tmp/handmade.csv") == "mask"
