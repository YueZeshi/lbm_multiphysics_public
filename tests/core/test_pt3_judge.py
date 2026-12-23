from pathlib import Path

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")
import pt3_judge  # noqa: E402

V_REF = pt3_judge.V_REF
V_SCALE = pt3_judge.V_SCALE
SURF = pt3_judge.SURFACE_CELL
CTR = pt3_judge.CENTRE_CELL


def _frame(path, surface, centre):
    d = np.zeros(pt3_judge.SHAPE, dtype=np.float32)
    d[SURF] = (surface - V_REF) / V_SCALE
    d[CTR] = (centre - V_REF) / V_SCALE
    np.savez(path, TS_S=d)


def _csv(path, values):
    lines = ["# banner", "t (s),TS (K)"]
    for t, v in values:
        lines.append("%.4f,%.6f" % (t, v))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ax_leg(root, surface, centre, tag):
    d = root / tag
    d.mkdir()
    ts = [(float(t), surface) for t in range(0, 61, 1)]
    tc = [(float(t), centre) for t in range(0, 61, 1)]
    _csv(d / "TS_surface_point.csv", ts)
    _csv(d / "TS_center_point.csv", tc)
    return str(d)


def _argv(tmp_path, arm_surface, arm_centre=337.394, base_surface=726.066,
          ax_surface=708.1205, base_ax_surface=707.4306):
    base3d = tmp_path / "base.npz"
    arm3d = tmp_path / "arm.npz"
    _frame(base3d, base_surface, 337.394)
    _frame(arm3d, arm_surface, arm_centre)
    base_ax = _ax_leg(tmp_path, base_ax_surface, 336.6598, "axbase")
    arm_ax = _ax_leg(tmp_path, ax_surface, 336.6833, "axarm")
    return ["--base3d", str(base3d), "--arm3d", str(arm3d),
            "--base-ax", base_ax, "--arm-ax", arm_ax]


def test_confirm_when_gap_shrinks(tmp_path, capsys):
    rc = pt3_judge.main(_argv(tmp_path, 720.0))
    out = capsys.readouterr().out
    assert "VERDICT: CONFIRMED" in out
    assert "surface gap base +18.635 K" in out
    assert rc == 0


def test_falsifier_when_both_shift_together(tmp_path, capsys):
    rc = pt3_judge.main(_argv(tmp_path, 726.0))
    out = capsys.readouterr().out
    assert "VERDICT: NOT TOPOLOGY" in out
    assert "both formats shifted together" in out
    assert rc == 1


def test_partial_when_gap_does_not_shrink_enough(tmp_path, capsys):
    rc = pt3_judge.main(_argv(tmp_path, 723.0))
    out = capsys.readouterr().out
    assert "P-T3-a: FAIL" in out
    assert "VERDICT: PARTIAL (a failed)" in out
    assert rc == 1


def test_partial_when_centre_moves(tmp_path, capsys):
    rc = pt3_judge.main(_argv(tmp_path, 720.0, arm_centre=340.0))
    out = capsys.readouterr().out
    assert "P-T3-b: FAIL" in out
    assert rc == 1


def test_no_teeth_on_baseline_drift(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        pt3_judge.main(_argv(tmp_path, 720.0, base_surface=727.0))
    assert exc.value.code == 2
    assert "NO TEETH" in capsys.readouterr().out


def test_no_teeth_on_missing_arm_frame(tmp_path, capsys):
    argv = _argv(tmp_path, 720.0)
    argv[3] = str(tmp_path / "nope.npz")
    with pytest.raises(SystemExit) as exc:
        pt3_judge.main(argv)
    assert exc.value.code == 2
    assert "NO TEETH" in capsys.readouterr().out


def test_no_teeth_on_ax_drift(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        pt3_judge.main(_argv(tmp_path, 720.0, ax_surface=712.0))
    assert exc.value.code == 2
    assert "low-inlet ax CSV" in capsys.readouterr().out


def test_classify_c_compares_drops():
    base3d = {"surface": 726.0, "centre": 337.0}
    base_ax = {"surface": 707.0, "centre": 336.6}
    arm_ax = {"surface": 708.0, "centre": 336.7}
    arm3d = {"surface": 720.0, "centre": 337.0}
    res = pt3_judge.classify(base3d, arm3d, base_ax, arm_ax)
    assert res["crit"]["c"] is True
    arm3d = {"surface": 726.0, "centre": 337.0}
    arm_ax_fall = {"surface": 706.0, "centre": 336.7}
    res = pt3_judge.classify(base3d, arm3d, base_ax, arm_ax_fall)
    assert res["crit"]["c"] is False
