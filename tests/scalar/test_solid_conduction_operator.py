"""Gate: the SOLID thermal operator reproduces the configured lattice diffusivity.

Measured with scripts/experiments/solid_conduction_deff.py (audit 5.15, README 8.106).
This is the last unmeasured candidate for the park6 same-mesh residual: at matched
conversion 3D's core is 19-25 K colder than ax's (audit 5.13), the core is inert and
heated only by solid conduction, so a stiffer/softer solid operator would move exactly
that number.

The fast legs pin the instrument (the fit, the two NO TEETH guards, the seeding order and
the isolation switches); the slow leg pins the operator on the only geometry where both
formats are directly comparable -- a flat field along z, where neither has a geometric
bias.  The radial (ring) mode is NOT gated: a ring inside the 3D square plane drifts its
mean radius outward (+3.75 cells) while the ax annulus drifts inward (-1.45), so the two
numbers are not measuring the same geometry (measured 3D 0.6183 / ax 0.5633).
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'experiments' / 'solid_conduction_deff.py'
from tests.harness import add_path

add_path("scripts", "experiments")
import solid_conduction_deff as probe  # noqa: E402  (taichi is imported inside the run paths)


def test_fit_recovers_the_synthetic_growth():
    times = [0, 15, 30, 45, 60]
    variances = [16.0 + 0.2 * t for t in times]
    d_eff, s0 = probe.fit_deff(times, variances)
    assert d_eff == pytest.approx(0.1, rel=1e-12)
    assert s0 == pytest.approx(16.0, rel=1e-12)


def test_report_refuses_a_series_that_does_not_grow(capsys):
    rc = probe.report('3d', 0.1, [0, 15, 30, 45], [16.0] * 4, [10.0] * 4, 45, 'planar')
    out = capsys.readouterr().out
    assert rc == 2
    assert 'NO TEETH' in out
    assert 'sigma2 grew by' in out


def test_report_refuses_a_planar_bump_that_drifts(capsys):
    times = [0, 15, 30, 45]
    variances = [16.0 + 0.2 * t for t in times]
    centres = [10.0, 10.1, 10.2, 11.2]
    rc = probe.report('3d', 0.1, times, variances, centres, 45, 'planar')
    out = capsys.readouterr().out
    assert rc == 2
    assert 'drifted' in out


def test_ring_mode_is_not_vetoed_by_drift_but_planar_is(capsys):
    times = [0, 15, 30, 45]
    variances = [16.0 + 0.2 * t for t in times]
    centres = [12.0, 12.5, 13.0, 13.5]   # the ring centroid drifts by geometry
    rc = probe.report('ax', 0.1, times, variances, centres, 45, 'ring')
    out = capsys.readouterr().out
    assert rc == 0
    assert 'not a veto' in out


def test_both_formats_seed_the_populations_after_writing_S():
    # order, not mere presence: S written after init_simulation only reaches the transport
    # field once the populations are re-seeded from it (R25 read side).
    text = SCRIPT.read_text(encoding='utf-8')
    write_3d = text.index('s.TS.S.from_numpy(arr)')
    seed_3d = text.index('init_scalar_g_comp', write_3d)
    assert write_3d < seed_3d
    write_ax = text.index('s.TS_S.from_numpy(arr)')
    seed_ax = text.index('_seed_or_die(seed', write_ax)
    assert write_ax < seed_ax
    assert 'init_scalar_g_from_S' in text
    assert 'the IC never enters the populations' in text


def test_the_probe_isolates_conduction_from_the_gas_solid_exchange():
    # a solid that carries rho_s = 0 has no exchange source in either format
    # (both gates read `solid > 0 and rhos > tol`), so the bump can only spread by
    # conduction -- that is what makes the ratio an operator measurement.
    text = SCRIPT.read_text(encoding='utf-8')
    assert text.count('s.solid.fill(1.0)') == 2
    assert text.count('s.rhos.fill(0.0)') == 2


def _run(argv):
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)] + argv,
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900,
    )
    out = (proc.stdout or '') + (proc.stderr or '')
    assert proc.returncode == 0, out
    assert 'seeded populations' in out, out   # live leg (R70)
    line = [ln for ln in out.splitlines() if 'D_eff/D_lu=' in ln]
    assert line, out
    return float(line[-1].split('D_eff/D_lu=')[1].split()[0])


@pytest.mark.slow
def test_flat_field_solid_diffusivity_is_the_configured_one_in_both_formats():
    common = ['--mode', 'planar', '--axis', 'z', '--dl', '0.1', '--sigma', '4',
              '--steps', '200', '--chunk', '50']
    r3d = _run(['--format', '3d', '--nxy', '31', '--nz', '100'] + common)
    rax = _run(['--format', 'ax', '--nr', '9', '--nz', '100'] + common)
    # measured 2026-11-22: 3D 0.999808, ax 1.000558 (diff 0.075 %)
    assert abs(r3d - 1.0) <= 0.02, r3d
    assert abs(rax - 1.0) <= 0.02, rax
    assert abs(r3d - rax) <= 0.01, (r3d, rax)
