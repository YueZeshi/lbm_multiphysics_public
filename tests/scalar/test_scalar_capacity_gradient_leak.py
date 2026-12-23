"""The scalar operator conserves temperature, not enthalpy -- but only a capacity step with a
UNIFORM modelled area manufactures heat; the park6 arrangement (area proportional to solid) closes.

Role:
    Canary for OI-14 (audit 5.26/5.30/5.33/5.35). `interface_leak_uniform_porous.py` runs the same
    fixture four times: uniform solid fraction (capacity constant everywhere), a capacity step with
    the modelled exchange area held uniform, the same step with area proportional to solid (the
    park6 arrangement), and that one with `thermalDiff: derived`.
Callers:
    `make test-slow`; diagnosis of the park6 transport channel (audit 5.33-5.35, OI-14).

Why this exists: park6 books 34-44 % of the solid enthalpy rise outside the two explicit sources.
The first fixture (uniform area on a solid = 1e-6 half) is the extreme case: the exchange saturates
at the low-capacity cell (a >> 1 => dT -> the full gas/solid difference) while the energy it books
is capped by that cell's tiny cp*rhos, so the temperature it injects is then carried into
capacity-rich neighbours by a diffusion that conserves S rather than cp*rhos*S -- 2783x. But park6
does NOT hold the area uniform there: its `exchangeSurface` is 1e5 * occupancy, i.e. proportional
to the solid fraction, and in that arrangement dT = Q/C no longer saturates and the fixture closes
(0.9497). So the 2783 arm pins the mechanism, but it is an exaggeration, not the park6 operating
point; audit 5.35 records the correction.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "interface_leak_uniform_porous.py"


def _run(arm):
    out = subprocess.run(
        [sys.executable, str(PROBE), arm],
        cwd=str(REPO), capture_output=True, text=True, encoding="utf-8",
    )
    assert out.returncode == 0, out.stdout + out.stderr
    d_e = booked = None
    for line in out.stdout.splitlines():
        if line.strip().startswith("dE     ="):
            d_e = float(line.split("=")[1].split()[0])
        elif line.strip().startswith("booked ="):
            booked = float(line.split("=")[1].split()[0])
    assert d_e is not None and booked is not None, out.stdout
    return d_e, booked


def test_a_uniform_capacity_medium_closes_on_its_own_sources():
    """No capacity step => the operator is conservative: dE/booked within 10 % of 1."""
    d_e, booked = _run("off")
    assert booked > 0.0, "no source booked: the fixture is not exchanging heat at all"
    ratio = d_e / booked
    assert 0.90 <= ratio <= 1.10, (
        "uniform porous medium dE/booked = %.4f; the operator should conserve enthalpy there"
        % ratio
    )


def test_a_capacity_step_manufactures_enthalpy_at_interface_cells():
    """solid = 1e-6 keeps the exchange gate open while cp*rhos collapses by 1e6."""
    d_e, booked = _run("skin")
    assert d_e > 0.0
    ratio = d_e / booked
    assert ratio > 100.0, (
        "a capacity step must manufacture enthalpy through the temperature-transport operator; "
        "measured dE/booked = %.1f. If this dropped near 1 the transport became enthalpy-weighted "
        "and OI-14 needs re-reading" % ratio
    )


def test_the_park6_arrangement_closes_the_same_capacity_step():
    """Area proportional to solid (1e5*occupancy in park6) => dT = Q/C does not saturate => closes.

    This is the leg that keeps the 2783 arm above from being read as the park6 operating point.
    """
    d_e, booked = _run("skin_prop")
    assert booked > 0.0
    ratio = d_e / booked
    assert 0.90 <= ratio <= 1.10, (
        "with the exchange area proportional to the solid fraction the capacity step must close "
        "(measured %.4f); a jump here means the operator itself started leaking at the park6 "
        "arrangement, which would be a different, real defect" % ratio
    )


def test_the_derived_diffusivity_does_not_reintroduce_the_leak():
    """park6 uses thermalDiff: derived (D = k/(rhos_ref*cp)); same arrangement, same verdict."""
    d_e, booked = _run("skin_prop_derived")
    assert booked > 0.0
    ratio = d_e / booked
    assert 0.90 <= ratio <= 1.10, (
        "the derived diffusivity divides by rhos_ref, which is the largest contrast available, "
        "yet the park6 arrangement still closes (measured %.4f)" % ratio
    )
