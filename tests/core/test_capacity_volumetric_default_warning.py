"""Role: Gate that a porous-solid case which does not declare
`basic.fluidCapacityVolumetric` gets a LOUD warning instead of inheriting the
per-format default silently.

Callers: `make test-fast`.

Why: the key is defaulted per format (LBM_ax ON = pore volume, 2D/3D OFF = whole
cell) and on a porous solid that default is worth real degrees, because the LTNE
exchange flux scales with c_f when c_f << c_s, so ax's ON default hands the solid
1/eps = 2.5x less heat per step at eps = 0.4. Measured 2026-11-15 on the canonical
3 mm pellet: `TS_center` @20 s = 519.05 K (ax default) vs 625.86 K (ax with the key
OFF) vs 644.25 K (3D default) — 107 K of the 125 K headline gap came from neither
leg declaring the key. R16 forbids silent fallbacks, so the loader now names it.
"""

from __future__ import annotations

import logging

import pytest

from LBM.config._config_loader import load_axis_closures

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

FRAGMENT = "fluidCapacityVolumetric is not declared"


class _StubSolver:
    """Minimal solver surface: the two setters `load_axis_closures` may call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def set_pyro_mass_enthalpy(self, value) -> None:  # noqa: ANN001
        self.calls.append(("enthalpy", value))

    def set_fluid_capacity_volumetric(self, value) -> None:  # noqa: ANN001
        self.calls.append(("capacity", value))


def _run(config: dict, caplog) -> tuple[list[str], _StubSolver]:
    solver = _StubSolver()
    with caplog.at_level(logging.WARNING, logger="LBM"):
        load_axis_closures(config, solver, logging.getLogger("LBM.test"))
    return [r.message for r in caplog.records], solver


def test_porous_solid_without_the_key_warns_and_names_both_defaults(caplog) -> None:
    # The real shape: `initialCondition.solid` is a MAPPING keyed by zone name
    # (configs/park6_3d_2026-11-01/parity/T879_park6_3d_parity.yaml parses to
    # {'particle': {... 'porosity': 0.4 ...}}). A list-shaped fixture here would
    # have let a dict-only loader path pass untested — measured 2026-11-16.
    messages, solver = _run(
        {
            "basic": {},
            "initialCondition": {"solid": {"particle": {"porosity": 0.4}}},
        },
        caplog,
    )
    hits = [m for m in messages if FRAGMENT in m]
    assert len(hits) == 1, f"expected exactly one warning, got {messages}"
    text = hits[0]
    assert "LBM_ax: pore volume, ON" in text
    assert "2D/3D: whole cell, OFF" in text
    # The setter must NOT be called: the point is that the default stands, loudly.
    assert ("capacity", True) not in solver.calls and ("capacity", False) not in solver.calls


def test_a_list_shaped_solid_block_also_warns(caplog) -> None:
    """Hand-built dictionaries use the list shape; both must be understood."""
    messages, _ = _run(
        {"basic": {}, "initialCondition": {"solid": [{"porosity": 0.4}]}}, caplog
    )
    assert len([m for m in messages if FRAGMENT in m]) == 1


def test_declaring_the_key_silences_the_warning(caplog) -> None:
    messages, solver = _run(
        {
            "basic": {"fluidCapacityVolumetric": False},
            "initialCondition": {"solid": [{"porosity": 0.4}]},
        },
        caplog,
    )
    assert not [m for m in messages if FRAGMENT in m]
    assert ("capacity", False) in solver.calls


def test_a_non_porous_solid_does_not_warn(caplog) -> None:
    """Teeth: the trigger is the porous zone, not merely a missing key."""
    messages, _ = _run(
        {"basic": {}, "initialCondition": {"solid": [{"porosity": 0.0}]}}, caplog
    )
    assert not [m for m in messages if FRAGMENT in m]
