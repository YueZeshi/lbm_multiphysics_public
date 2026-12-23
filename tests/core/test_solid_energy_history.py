"""The solid energy history tool must measure a ledger it can defend.

Role:
    Guards scripts/experiments/solid_energy_history.py, the tool behind audit 5.220.  The
    parked frames store rhos (matrix density) and a normalized temperature, and the bed
    capacity falls as matrix turns into gas, so an E built on the FRAME capacity collapses
    while the bed heats.  These legs pin: the fixed-capacity enthalpy is the analytic
    value on a uniform frame, the radiation channel reads the ambient it is given (the 783
    K default of the 783 K campaign would be silently wrong for an 879 K leg), and the
    tool refuses a frame that cannot answer the question.

Callers:
    make test-fast / make test-affected.  Frames are fabricated here, so no runs/ data.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "solid_energy_history.py"

V_REF = 250.0
V_SCALE = 2050.0
CP = 1800.0
DX = 1.0e-3
N = 4


def _x(temp):
    return (np.asarray(temp, dtype=float) - V_REF) / V_SCALE


def _frame(path, t, temp, solid=0.6, rad=0.0, emis=1.0, drop=None):
    shape = (N, N, N)
    fields = {
        "t": np.array(t),
        "solid": np.full(shape, solid),
        "rhos": np.full(shape, solid * 1050.0),
        "TS_S": _x(np.full(shape, temp)),
        "TF_S": np.full(shape, temp),
        "TS_radiation_surface": np.full(shape, rad),
        "TS_emissivity": np.full(shape, emis),
        "TS_exchangeCoef": np.zeros(shape),
        "TS_exchangeSurface": np.zeros(shape),
    }
    for key in (drop or ()):
        fields.pop(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **fields)
    return path


def _run(*specs, tamb="879"):
    cmd = [sys.executable, str(TOOL), "--tamb", tamb]
    for s in specs:
        cmd += ["--leg", s]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT))


def _leg(tmp_path, name, frames):
    d = tmp_path / name
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    for i, (t, temp) in enumerate(frames):
        _frame(d / "ckpt" / ("step_%07d.npz" % (i * 1000)), t, temp)
    return "%s=%s:3d:1.0e-3" % (name, d)


def test_fixed_capacity_enthalpy_is_analytic(tmp_path):
    """Uniform 400 K on 64 cells: E = 64 * cp * 630 * dx^3 * 95 exactly."""
    leg = _leg(tmp_path, "uni", [(0.0, 305.0), (20.0, 400.0)])
    out = _run(leg)
    assert out.returncode == 0, out.stdout + out.stderr
    cap_cell = CP * 630.0 * DX ** 3
    e20 = N ** 3 * cap_cell * (400.0 - 305.0)
    c_fix = N ** 3 * cap_cell
    assert "C_fix = %.4f" % c_fix in out.stdout, out.stdout
    rows = [ln for ln in out.stdout.splitlines() if ln.strip().startswith("20.00")]
    assert rows, out.stdout
    got = float(rows[0].split()[3])
    # the table prints one decimal, so the tolerance is the print precision
    assert abs(got - e20) < 0.05 + 1e-9, (got, e20)


def test_radiation_channel_uses_the_ambient_it_is_given(tmp_path):
    """With rad/dx = 1 the sign of P_rad is decided by tamb alone."""
    leg = _leg(tmp_path, "rad", [(0.0, 400.0), (20.0, 400.0)])
    d = tmp_path / "rad"
    for p in list((d / "ckpt").glob("*.npz")):
        _frame(p, float(np.load(p)["t"]), 400.0, rad=DX)
    hot = _run(leg, tamb="879")
    same = _run(leg, tamb="400")
    assert hot.returncode == 0 and same.returncode == 0, hot.stdout + same.stdout
    def p_rad(text, t_line):
        row = [ln for ln in text.splitlines() if ln.strip().startswith(t_line)][0]
        return float(row.split()[5])
    assert p_rad(hot.stdout, "20.00") > 0.0, hot.stdout
    assert abs(p_rad(same.stdout, "20.00")) < 1e-12, same.stdout


def test_missing_frame_field_is_no_teeth(tmp_path):
    """A frame without the exchange surface cannot be booked; the tool must say so."""
    d = tmp_path / "broken"
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    _frame(d / "ckpt" / "step_0000000.npz", 0.0, 305.0)
    _frame(d / "ckpt" / "step_0001000.npz", 20.0, 400.0, drop=("TS_exchangeSurface",))
    out = _run("broken=%s:3d:1.0e-3" % d)
    assert out.returncode == 2, out.stdout + out.stderr
    assert "NO TEETH" in out.stdout and "TS_exchangeSurface" in out.stdout, out.stdout


def test_single_frame_is_no_teeth(tmp_path):
    """One frame gives an enthalpy but no rate; the tool refuses instead of printing n/a."""
    leg = _leg(tmp_path, "one", [(0.0, 305.0)])
    out = _run(leg)
    assert out.returncode == 2, out.stdout + out.stderr
    assert "at least two frames" in out.stdout, out.stdout


def test_gap_ladder_uses_the_reference_at_the_frame_time(tmp_path):
    """400 K at t = 20 s against the of3d 20 s surface (538.3872) must print +138.39 K."""
    leg = _leg(tmp_path, "gap", [(0.0, 305.0), (20.0, 400.0)])
    out = _run(leg)
    assert out.returncode == 0, out.stdout + out.stderr
    row = [ln for ln in out.stdout.splitlines() if ln.strip().startswith("20.00")][-1]
    d_t = float(row.split()[2])
    assert abs(d_t - (538.3872 - 400.0)) < 5e-3, row
