"""The gas-solid surface gap tool must reach the sign question and refuse silence.

Role:
    Guards scripts/experiments/tf_ts_gap.py.  The 879 K same-dose pair drains the solid surface
    in 3D but feeds it in ax at t = 150 s (audit 5.217.4), so the *sign* of TS_surface -
    TF_surface is the mechanism that a cross-leg delta cannot show.  A tool that silently
    prints n/a for every time is worse than no tool: the reader concludes "no gap".
Callers:
    make test-fast / make test-affected; the tool itself reads runs/ data not in the repo, so
    the legs here are fabricated.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "tf_ts_gap.py"
BANNER = '#,"LBM simulation: %s, dx=0.001000, dt=0.002500, nx=27, ny=300, nz=300"'


def _series(root, name, values):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    body = BANNER % name + "\n t,value\n" + "".join(
        "%.6e,%.6f\n" % (t, v) for t, v in values)
    (d / "TS_surface_point.csv").write_text(body, encoding="utf-8")
    return d


def _leg(root, name, ts, tf):
    d = _series(root, name, ts)
    (d / "TF_surface_point.csv").write_text(
        BANNER % name + "\n t,value\n" + "".join("%.6e,%.6f\n" % (t, v) for t, v in tf),
        encoding="utf-8")
    return str(d)


def _run(*legs):
    cmd = [sys.executable, str(TOOL)]
    for spec in legs:
        cmd += ["--leg", spec]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT))


def test_opposite_signs_are_named(tmp_path):
    """ax feeds the solid surface while 3D drains it: the tool must say SIGN FLIP."""
    ax = _leg(tmp_path, "ax_fake", [(0.0, 305.0), (150.0, 862.129)],
              [(0.0, 305.0), (150.0, 851.060)])
    d3 = _leg(tmp_path, "3d_fake", [(0.0, 305.0), (150.0, 862.186)],
              [(0.0, 305.0), (150.0, 884.546)])
    out = _run("ax=%s" % ax, "3d=%s" % d3)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "SIGN FLIP" in out.stdout, out.stdout
    assert "+11.069" in out.stdout and "-22.360" in out.stdout, out.stdout


def test_same_sign_is_not_called_a_flip(tmp_path):
    ax = _leg(tmp_path, "ax_fake", [(0.0, 305.0), (150.0, 860.0)],
              [(0.0, 305.0), (150.0, 850.0)])
    d3 = _leg(tmp_path, "3d_fake", [(0.0, 305.0), (150.0, 862.0)],
              [(0.0, 305.0), (150.0, 840.0)])
    out = _run("ax=%s" % ax, "3d=%s" % d3)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "SIGN FLIP" not in out.stdout, out.stdout


def test_missing_column_is_no_teeth(tmp_path):
    d = _series(tmp_path, "no_tf", [(0.0, 305.0), (150.0, 860.0)])
    out = _run("only=%s" % d)
    assert out.returncode == 2, out.stdout + out.stderr
    assert "NO TEETH" in out.stdout, out.stdout
    assert "TF" in out.stdout, out.stdout
