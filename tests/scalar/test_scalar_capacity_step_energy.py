"""A capacity step makes the temperature-form scalar operator create or destroy enthalpy -- with no source at all.

Role:
    Pins the mechanism behind OI-14 (audit 5.45). interface_leak_uniform_porous.py runs one closed
    domain three times with the source switched off (--h-mult 0): a uniform capacity with a linear
    temperature ramp (the control), the same ramp with the volumetric capacity dropped 10x in the cold
    half, and the same step mirrored so the low-capacity half sits on the hot end.
Callers:
    make test-slow; the OI-14 entry in tests/docs/experiments/open_items_inventory_2026-10-22.md.

Why this exists: park6 books 45.7 % (ax) and 54.0 % (3D) of the solid enthalpy rise outside both
explicit sources, and the share survives turning the flow and the radiation off (audit 5.43.1). The
scalar solver diffuses S (temperature) with a per-cell D = k/(cp*rhos), so on a cell with a tenth of
the capacity it moves a tenth of the enthalpy it takes from its neighbour. The control arm proves the
closed domain conserves to rounding when the capacity is uniform, so what these legs measure is the
step and not the boundary handling; the mirrored arm is the sign test -- park6 burns its shell down to
rhos ~ 60 near the hot gas, which is the low-capacity-on-the-hot-side arrangement, so the ledger is
expected to show a positive gap there, as it does.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "interface_leak_uniform_porous.py"
STEPS = "400"
RATIO = "10"


def _d_e(arm):
    out = subprocess.run(
        [sys.executable, str(PROBE), arm, "--h-mult", "0", "--steps", STEPS,
         "--cap-ratio", RATIO],
        cwd=str(REPO), capture_output=True, text=True, encoding="utf-8",
    )
    assert out.returncode == 0, out.stdout + out.stderr
    for line in out.stdout.splitlines():
        if line.strip().startswith("dE     ="):
            return float(line.split("=")[1].split()[0])
    raise AssertionError("the fixture printed no dE line:" + out.stdout)


def test_a_uniform_capacity_closed_domain_conserves_to_rounding():
    """Control: same ramp, same closed domain, no capacity step => dE is integration noise."""
    d_e = _d_e("grad")
    assert abs(d_e) < 1.0e-03, (
        "uniform capacity leaked %.3e J with no source; the control is supposed to conserve" % d_e
    )


def test_a_capacity_step_loses_enthalpy_with_no_source_attached():
    """Low capacity in the cold half: dE must be clearly negative, not rounding."""
    d_e = _d_e("capstep")
    assert d_e < -3.0, (
        "expected a multi-joule loss from the capacity step, got %.3e J; either the operator"
        " started conserving enthalpy (then OI-14 is fixed and this gate should be retired) or"
        " the fixture stopped building the step" % d_e
    )


def test_the_sign_follows_which_side_holds_the_low_capacity():
    """Mirroring the step must mirror dE -- that is what makes the park6 gap positive."""
    cold = _d_e("capstep")
    hot = _d_e("capstep_hotlow")
    assert hot > 3.0, "mirrored arm gained %.3e J, expected a multi-joule gain" % hot
    assert abs(cold + hot) < 2.0e-02, (
        "the two arrangements are not mirror images: %.6e vs %.6e J" % (cold, hot)
    )
