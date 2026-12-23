"""Gate: the gas thermal operator reproduces the configured lattice diffusivity.

Measured with scripts/experiments/scalar_conduction_deff.py (audit 5.10, README 8.101).
The probe is the instrument, so these legs pin the two things that were wrong in its
first version:

* the analysis -- a linear sigma^2 growth must come back as the slope it was built from;
* the seeding step -- S written after init_simulation only reaches the transport field
  if the populations are re-seeded from it (3D init_scalar_g_comp, ax
  scalar.init_scalar_g_from_S).  Without it an isothermal bath is NOT conserved
  (measured: 400 K -> 422.2222 K in one AB step = 400/0.9) and every ratio is garbage.

The runtime legs are slow (Taichi JIT in a subprocess, ~60 s for both formats) and only
cover the flat field, where the operator has no geometric bias: on a radial bump the
exact-lattice D3Q7 control itself reads 0.76-0.83, so that mode can compare formats but
never 1.0.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "scalar_conduction_deff.py"
from tests.harness import add_path

add_path("scripts", "experiments")
import scalar_conduction_deff as probe  # noqa: E402  (taichi is imported inside the run paths)


def test_fit_recovers_the_synthetic_growth():
    # sigma^2 = 16 + 2*D*t with D = 0.1: the fit must return that slope and intercept
    times = [0, 15, 30, 45, 60]
    variances = [16.0 + 0.2 * t for t in times]
    d_eff, s0 = probe.fit_deff(times, variances)
    assert d_eff == pytest.approx(0.1, rel=1e-12)
    assert s0 == pytest.approx(16.0, rel=1e-12)


def test_report_refuses_a_series_that_does_not_grow(capsys):
    rc = probe.report('3d', 0.1, [0, 15, 30, 45], [16.0] * 4, [10.0] * 4, 45)
    out = capsys.readouterr().out
    assert rc == 2
    assert "NO TEETH" in out
    assert "sigma2 grew by" in out


def test_report_refuses_a_planar_bump_that_drifts(capsys):
    times = [0, 15, 30, 45]
    variances = [16.0 + 0.2 * t for t in times]
    centres = [10.0, 10.1, 10.2, 11.2]
    rc = probe.report('3d', 0.1, times, variances, centres, 45)
    out = capsys.readouterr().out
    assert rc == 2
    assert "drifted" in out


def test_both_formats_seed_the_populations_after_writing_S():
    # order, not mere presence: the seeding has to happen after the S write, and the
    # missing-seed guard has to exist (it is what turned this bug into a NO TEETH).
    text = SCRIPT.read_text(encoding='utf-8')
    write_3d = text.index("s.TF.S.from_numpy(arr)")
    seed_3d = text.index("s.init_scalar_g_comp()")
    assert write_3d < seed_3d
    write_ax = text.index("s.TF_S.from_numpy(arr)")
    seed_ax = text.index("seed()", write_ax)
    assert write_ax < seed_ax
    assert "init_scalar_g_from_S" in text
    assert "the IC never enters the populations" in text


def _run(argv):
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)] + argv,
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900,
    )
    out = (proc.stdout or '') + (proc.stderr or '')
    assert proc.returncode == 0, out
    assert "seeded populations" in out, out   # live leg (R70)
    line = [ln for ln in out.splitlines() if "D_eff/D_lu=" in ln]
    assert line, out
    return float(line[-1].split("D_eff/D_lu=")[1].split()[0])


@pytest.mark.slow
def test_flat_field_diffusivity_is_the_configured_one_in_both_formats():
    # AB is pinned: it is the park6 parity path, and the 3D AA scalar sweep is single-buffer,
    # so on this fixture it moves the bump centre by 0.63 cells (grid-size dependent) and the
    # probe refuses the leg with NO TEETH.  That is L01's class of boundary-timing bias.
    common = ['--mode', 'planar', '--axis', 'z', '--dl', '0.1', '--sigma', '4',
              '--steps', '60', '--chunk', '15', '--streaming', 'ab']
    r3d = _run(['--format', '3d', '--nxy', '61', '--nz', '61'] + common)
    rax = _run(['--format', 'ax', '--nz', '61'] + common)
    # 5% is the measured agreement with the exact-lattice D3Q7 control (1.0038):
    # 3D read 1.0039 and ax 1.0069 on the 2026-11-22 tree, so this is not a hairline.
    assert abs(r3d - 1.0) <= 0.05, r3d
    assert abs(rax - 1.0) <= 0.05, rax
    # and the two formats must agree with each other far more tightly than that
    assert abs(r3d - rax) <= 0.01, (r3d, rax)
