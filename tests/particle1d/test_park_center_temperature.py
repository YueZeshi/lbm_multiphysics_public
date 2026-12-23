"""Slow gate: the offline 1D particle reproduces the Park 688 K center-temperature peak.

Boundary conditions (must stay explicit, see ``docs/design/lbm-dem-biomass-pyrolysis.md``
§5): a *dead-skin* particle with ``T_gas = T_wall = 688 K`` and ``h = 300 W/m2K``, gray
radiation ``eps = 0.9``, 688 K hemisphere furnace gas.  This is the idealised envelope of
the experiment, **not** the reference solver's own driver: ``of3d``/``ofax`` heat the
surrounding gas as the particle dries, so their ``t90`` (199.5 / 172.4 s) is a coupled
furnace number and is not comparable with this run's ``t90``.

Measured on 2026-11-30 (``N = 20``/``N = 40``, ``dt = 0.5``/``1.0``: peaks agree to 0.1 K):
center peak **715.8..715.9 K at 411..412 s** (experiment 722 K at 720 s, ``+/-20 K``
band), ``t90 = 78.5..79.0 s`` (the idealised envelope has no furnace lag), ``y_end =
0.2032..0.2033`` (experiment 0.242, ``of3d`` 0.2302, ``ofax`` 0.2380).  Wall time at
``N = 40, dt = 1.0`` is ~72 s, hence the slow lane.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from LBM.particle1d import KineticsScheme, Particle1D, Particle1DConfig, read_chemical_properties

REPO_ROOT = Path(__file__).resolve().parents[2]
PARK_YAML = (
    REPO_ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
)
LEVEL_K = 688.0
DT_S = 1.0
END_S = 1500.0


@pytest.mark.slow
def test_center_peak_and_yield_match_the_688k_anchors() -> None:
    assert PARK_YAML.is_file(), f"missing reference case {PARK_YAML}"
    scheme = KineticsScheme.from_chemical_properties(read_chemical_properties(PARK_YAML))
    config = Particle1DConfig(
        k_s_W_mK=0.25,
        cp_s_J_kgK=2400.0,
        rho_s_kg_m3=630.0,
        n_cells=40,
        emissivity=0.9,
        T_init_K=305.0,
    )
    particle = Particle1D(config, scheme, 0.0127)
    m0 = particle.state().mass_kg
    t = 0.0
    peak, t_peak, t90, y = 0.0, 0.0, None, 1.0
    while t < END_S - 1e-9:
        particle.step(DT_S, LEVEL_K, 300.0, LEVEL_K)
        t += DT_S
        state = particle.state()
        if state.T_K[0] > peak:
            peak, t_peak = state.T_K[0], t
        y = state.mass_kg / m0
        if t90 is None and y <= 0.9:
            t90 = t

    assert 702.0 <= peak <= 742.0, f"center peak {peak:.1f} K at {t_peak:.0f} s (anchor 722 K)"
    assert t90 is not None and 62.0 <= t90 <= 100.0, f"t90 = {t90} s (see docstring for the BC)"
    assert 0.18 <= y <= 0.30, f"y_end = {y:.4f} (anchor 0.242)"
    assert 350.0 <= t_peak <= 480.0, f"center peak occurred at {t_peak:.0f} s"
