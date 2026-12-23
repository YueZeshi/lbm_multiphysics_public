"""Role: Gate the two Park 2010 legs that the P0 exit criteria pin (design section 9).

Callers:
    ``make test-fast`` runs the replay leg through the ``particle1d`` lane; ``make test-slow``
    adds the 1500 s constant-temperature envelope leg.  The two legs are separate tests on
    purpose: they answer different questions with different boundary conditions, and the design
    table names which leg carries which criterion (a single test would let one boundary
    condition silently stand in for the other).

    * replay (fast, ~4 s): measured Fig. 3 surface temperature as a Dirichlet boundary ->
      ``t90`` within 15 % and the terminal yield within 10 % of the 688 K experiment;
    * envelope (slow, ~17 s): ``T_gas = T_wall = 688 K`` from t=0 -> the centre peak within 20 K.
      Its ``t90`` is *not* judged here: the envelope starts at the furnace temperature, so it
      compresses ``t90`` by construction (79 s vs 192.9 s), see
      ``tests/docs/experiments/particle1d_park_sweep_2026-11-30.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT / "src", REPO_ROOT / "scripts" / "experiments"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import particle1d_park_replay as replay  # noqa: E402
import particle1d_park_sweep as sweep  # noqa: E402

from LBM.particle1d import (  # noqa: E402
    KineticsScheme,
    read_chemical_properties,
)

PARK_YAML = REPO_ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
LEVEL_K = 688.0
FILM_COEFFICIENT_W_M2K = 300.0


def _scheme() -> KineticsScheme:
    return KineticsScheme.from_chemical_properties(read_chemical_properties(PARK_YAML))


def test_replay_t90_and_yield_meet_the_p0_criteria() -> None:
    """Measured-surface replay: ``t90`` <= 15 %, terminal yield <= 10 % (design section 9)."""
    reading = replay.run(40, 1.0, 1200.0)

    assert reading["m0_kg"] > 0.0
    assert reading["t90_s"] is not None, "the replay never crossed Y_solid = 0.90"
    assert reading["t90_rel_err"] <= replay.TOL_T90_REL, (
        f"t90 = {reading['t90_s']} s vs anchor {reading['anchors']['t90_s']} s "
        f"({100.0 * reading['t90_rel_err']:.1f} % > {100.0 * replay.TOL_T90_REL:.0f} %)"
    )
    assert reading["yield_rel_err"] <= replay.TOL_YIELD_REL, (
        f"y(1000 s) = {reading['y_anchor_end']} vs anchor {reading['anchors']['y_solid_end']} "
        f"({100.0 * reading['yield_rel_err']:.1f} % > {100.0 * replay.TOL_YIELD_REL:.0f} %)"
    )
    # The peak criterion belongs to the envelope leg: imposing the *embedded* thermocouple's
    # history as a Dirichlet surface removes the surface's own exotherm, so this leg's centre
    # peak sits below the measured 722 K by construction.  If this ever flips, the boundary
    # change must be re-read against design section 9 before the peak criterion moves.
    assert reading["peak_vs_anchor_K"] < 0.0, (
        "the Dirichlet replay now overshoots the measured peak; the peak criterion's "
        f"boundary-condition assignment is stale (d = {reading['peak_vs_anchor_K']:+.2f} K)"
    )


@pytest.mark.slow
def test_envelope_centre_peak_within_20k() -> None:
    """Constant-688 K envelope: centre peak within 20 K of the measured 722 K."""
    peak, peak_t, _t90, _y, _wall = sweep._run(_scheme(), LEVEL_K, 40, FILM_COEFFICIENT_W_M2K, 1.0, 600.0)

    assert peak_t >= 300.0, f"the envelope peaked at {peak_t:.0f} s; the run ended before the peak"
    assert abs(peak - 722.0) <= 20.0, f"centre peak {peak:.1f} K vs measured 722.0 K"
