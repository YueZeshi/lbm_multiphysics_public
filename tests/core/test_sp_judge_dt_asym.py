"""The 879 K same-mesh judge must not present a dt-mixed delta as a format-only gap.

Role:
    Guards the DT-ASYM notice and the optional hard --expect-3d-dt leg of
    scripts/experiments/sp_judge.py.  The registered 879 K 1.00 mm pair runs the ax column at
    dt = 1.25e-3 and the 3D column at 2.5e-3 (the 783 K rows of the same mesh are 2.5e-3 on
    both sides, so the mismatch belongs to the pair, not to the mesh).  Before this guard the
    only dt leg (S-P3) checked the ax column, so a 3D leg that silently ran another dt passed.

Callers:
    make test-fast / make test-affected.  The legs are fabricated here, so the guard runs
    without runs/ data.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "sp_judge.py"

BANNER = '#,"LBM simulation: %s, dx=%s, dt=%s, nx=53, ny=53, nz=300"'
SERIES = ("TS_center_point.csv", "TF_center_point.csv", "TS_surface_point.csv",
          "TF_surface_point.csv")


def _leg(root, name, dx, dt, surface, centre, wood_end):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    for i, fname in enumerate(SERIES):
        value0 = centre if "center" in fname else surface
        value1 = value0 + (5.0 if "center" in fname else 10.0)
        (d / fname).write_text(
            BANNER % (name, dx, dt) + "\n t,value\n0.000000e+00,%r\n1.500000e+02,%r\n"
            % (value0, value1 + i * 0.0), encoding="utf-8")
    (d / "wood_S_global_integral.csv").write_text(
        BANNER % (name, dx, dt) + "\n t,value\n0.000000e+00,5.405555e-03\n1.500000e+02,%r\n"
        % wood_end, encoding="utf-8")
    return str(d)


def _run(*legs):
    cmd = [sys.executable, str(TOOL)]
    for spec in legs:
        cmd += ["--leg", spec]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT))


def _pair(tmp_path, ax_dt, d3_dt):
    ax = _leg(tmp_path, "fake_ax", "0.001000", ax_dt, 851.060, 580.318, 1.1573e-03)
    d3 = _leg(tmp_path, "fake_3d", "0.001000", d3_dt, 862.186, 582.127, 1.1172e-03)
    return "ax_fake=%s:1.0" % ax, "3d_fake=%s:1.0" % d3


def test_dt_asymmetry_is_named_not_smuggled(tmp_path):
    """ax 1.25e-3 against 3D 2.5e-3 is the registered pair; the judge must say so."""
    ax, d3 = _pair(tmp_path, "0.001250", "0.002500")
    out = _run(ax, d3)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "DT-ASYM" in out.stdout, out.stdout
    assert "mix FORMAT and dt" in out.stdout, out.stdout
    assert "VERDICT RECORDED" in out.stdout, out.stdout


def test_ax_column_at_2p5e_3_is_refused(tmp_path):
    """A dt-matched pair cannot exist yet: S-P3 pins the ax column at 1.25e-3.

    Path B of audit 5.217.3 (the ax 879 K leg at 2.5e-3) now exists, so the registered dt is
    a parameter: without --ax-dt the judge still refuses such an ax leg instead of quietly
    judging it against the 1.25e-3 registration.
    """
    ax, d3 = _pair(tmp_path, "0.002500", "0.002500")
    out = _run(ax, d3)
    assert out.returncode == 2, out.stdout + out.stderr
    assert "S-P3" in out.stdout, out.stdout
    assert "DT-ASYM" not in out.stdout, out.stdout


def test_ax_dt_override_judges_the_matched_pair(tmp_path):
    """--ax-dt 0.0025 with both legs at 2.5e-3 is the dt-matched 879 K pair (audit 5.219)."""
    ax, d3 = _pair(tmp_path, "0.002500", "0.002500")
    cmd = [sys.executable, str(TOOL), "--leg", ax, "--leg", d3, "--ax-dt", "0.0025"]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "DT-ASYM" not in out.stdout, out.stdout
    assert "VERDICT RECORDED" in out.stdout, out.stdout


def test_ax_dt_override_has_teeth(tmp_path):
    """--ax-dt must still refuse a leg whose banner carries another dt."""
    ax, d3 = _pair(tmp_path, "0.002500", "0.002500")
    cmd = [sys.executable, str(TOOL), "--leg", ax, "--leg", d3, "--ax-dt", "0.00125"]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT))
    assert out.returncode == 2, out.stdout + out.stderr
    assert "S-P3" in out.stdout, out.stdout


def test_expect_3d_dt_has_teeth(tmp_path):
    """--expect-3d-dt must refuse a 3D leg that ran another dt (the 783 K layout)."""
    ax, d3 = _pair(tmp_path, "0.001250", "0.002500")
    cmd = [sys.executable, str(TOOL), "--leg", ax, "--leg", d3, "--expect-3d-dt", "0.00125"]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT))
    assert out.returncode == 2, out.stdout + out.stderr
    assert "NO TEETH" in out.stdout, out.stdout
    assert "expect-3d-dt" in out.stdout, out.stdout
