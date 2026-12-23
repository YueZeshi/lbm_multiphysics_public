
"""Role: gate the P-T2 reporting path (scripts/experiments/pt2_judge.py).

Callers: pytest; the leg itself costs GPU hours, so the verdict arithmetic and the
NO TEETH paths must be pinned here instead of by re-running the arm.
"""

import numpy as np
import pytest

from scripts.experiments import pt2_judge


def _base(**over):
    d = dict(pt2_judge.BASE)
    d.update(over)
    return d


def test_all_criteria_pass_is_confirmed():
    arm = {"surface": 700.0, "centre": 338.0, "shell_gas": 660.0, "wall_gas": 800.0}
    res = pt2_judge.classify(_base(), arm)
    assert res["verdict"] == "CONFIRMED"
    assert all(res["crit"].values())
    assert res["fals"] == []


def test_surface_frozen_fires_f1():
    arm = {"surface": 725.0, "centre": 337.4, "shell_gas": 660.0, "wall_gas": 800.0}
    res = pt2_judge.classify(_base(), arm)
    assert "F1" in res["fals"]
    assert res["verdict"] == "NOT THE CARRIER"


def test_centre_moving_fires_f2():
    arm = {"surface": 700.0, "centre": 345.0, "shell_gas": 660.0, "wall_gas": 800.0}
    res = pt2_judge.classify(_base(), arm)
    assert "F2" in res["fals"]
    assert res["verdict"] == "NOT LOCALISED"


def test_big_surface_drop_fires_f3():
    arm = {"surface": 680.0, "centre": 337.4, "shell_gas": 640.0, "wall_gas": 780.0}
    res = pt2_judge.classify(_base(), arm)
    assert "F3" in res["fals"]
    assert res["verdict"].startswith("WALL DOMINANT")


def test_partial_names_the_failed_criteria():
    arm = {"surface": 712.0, "centre": 337.4, "shell_gas": 700.0, "wall_gas": 845.0}
    res = pt2_judge.classify(_base(), arm)
    assert res["verdict"].startswith("PARTIAL")
    assert res["crit"]["a"] is True
    assert res["crit"]["c"] is False
    assert res["crit"]["d"] is False


def test_missing_frame_is_no_teeth(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        pt2_judge.read_leg(str(tmp_path / "nope.npz"))
    assert exc.value.code == 2
    assert "NO TEETH" in capsys.readouterr().out


def test_wrong_shape_is_no_teeth(tmp_path, capsys):
    p = tmp_path / "bad.npz"
    np.savez(p, TS_S=np.zeros((3, 3, 3)), TF_S=np.zeros((3, 3, 3)), solid=np.zeros((3, 3, 3)))
    with pytest.raises(SystemExit) as exc:
        pt2_judge.read_leg(str(p))
    assert exc.value.code == 2
    out = capsys.readouterr().out
    assert "NO TEETH" in out and "(3, 3, 3)" in out


def test_baseline_drift_is_no_teeth(tmp_path, capsys):
    # a real-shaped frame that does not reproduce the registered baseline must refuse
    shape = pt2_judge.SHAPE
    ts = (pt2_judge.BASE["surface"] - pt2_judge.V_REF) / pt2_judge.V_SCALE
    arr_ts = np.full(shape, ts, dtype=np.float32)
    arr_tf = np.full(shape, (pt2_judge.BASE["shell_gas"] - pt2_judge.V_REF) / pt2_judge.V_SCALE, dtype=np.float32)
    arr_solid = np.zeros(shape, dtype=np.float32)
    p = tmp_path / "leg.npz"
    np.savez(p, TS_S=arr_ts, TF_S=arr_tf, solid=arr_solid)
    # every cell is gas, so the shell band is populated; the constants are met only for
    # surface/centre, while shell_gas/wall_gas both equal arr_tf -> drift on wall_gas
    with pytest.raises(SystemExit) as exc:
        pt2_judge.main(["--base", str(p), "--arm", str(p)])
    assert exc.value.code == 2
    assert "NO TEETH" in capsys.readouterr().out
