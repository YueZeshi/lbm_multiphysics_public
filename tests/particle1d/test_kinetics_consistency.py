"""Consistency gates for ``LBM.particle1d.kinetics`` against the solver's Arrhenius rules.

The off-line 1D reference must evaluate the *same* mass-based kinetics as
``src/LBM/common/_reaction_base.py``: closed-form Arrhenius rates on ``[300, 4216] K``,
analytic consumption ``phi * (1 - exp(-k dt))`` per reaction (Taylor for small ``k dt``),
competition groups sharing a first reactant and split by ``k_r / sum k``, and heat as
``deltaH * consumed`` with a positive ``deltaH`` meaning endothermic.

Every assertion below recomputes the closed form *outside* the scheme, so the gate fails
if the scheme drifts from the solver's arithmetic rather than merely from itself.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from LBM.particle1d import KineticsScheme, parse_equation
from LBM.util.constant import R

SPECIES = {
    "wood": {"type": "solid", "molemass": 100.0},
    "intermediate": {"type": "solid", "molemass": 100.0},
    "char": {"type": "solid", "molemass": 100.0},
    "tar": {"type": "fluid", "molemass": 100.0},
    "syngas": {"type": "fluid", "molemass": 100.0},
}


def _scheme(reactions) -> KineticsScheme:
    return KineticsScheme.from_chemical_properties(
        {"species": SPECIES, "reactions": reactions}
    )


def _reaction(name, equation, A, Ea, delta_h=0.0, **extra):
    entry = {
        "name": name,
        "equation": equation,
        "rate-constant": {"A": A, "b": 0.0, "Ea": Ea},
        "deltaH": delta_h,
        "unit": "mass-based",
        "kinetics": "mass-based",
    }
    entry.update(extra)
    return entry


def test_rate_constants_match_closed_form_arrhenius() -> None:
    scheme = _scheme([_reaction("R", "wood => tar", 2.0e10, 148000.0)])
    temperatures = np.array([350.0, 500.0, 688.0, 1000.0])
    got = scheme.rate_constants(temperatures)[0]
    want = 2.0e10 * np.exp(-148000.0 / (R * temperatures))
    assert np.allclose(got, want, rtol=1.0e-12, atol=0.0), f"got {got}, want {want}"


def test_tmin_zeroes_the_rate_and_domain_is_guarded() -> None:
    scheme = _scheme([_reaction("R", "wood => tar", 1.0e8, 100000.0, Tmin=600.0)])
    assert scheme.rate_constants(np.array([550.0]))[0, 0] == 0.0
    assert scheme.rate_constants(np.array([650.0]))[0, 0] > 0.0
    with pytest.raises(ValueError, match="Arrhenius domain"):
        scheme.rate_constants(np.array([299.9]))
    with pytest.raises(ValueError, match="Arrhenius domain"):
        scheme.rate_constants(np.array([4216.1]))


def test_competition_group_split_matches_the_solver() -> None:
    """Two reactions sharing ``wood`` consume jointly and split by ``k_r / K``."""
    A1, Ea1 = 2.0e10, 148000.0
    A2, Ea2 = 2.51e7, 117000.0
    scheme = _scheme(
        [
            _reaction("M1", "wood => tar", A1, Ea1, delta_h=110000.0),
            _reaction("M2", "wood => intermediate", A2, Ea2, delta_h=0.0),
        ]
    )
    temperature = 700.0
    rho0 = np.zeros((scheme.n_solid, 2))
    rho0[scheme.solid_names.index("wood")] = 630.0
    dt = 0.5
    drho, dvol, heat = scheme.advance(rho0, np.array([temperature, temperature]), dt)
    k1 = A1 * math.exp(-Ea1 / (R * temperature))
    k2 = A2 * math.exp(-Ea2 / (R * temperature))
    consumed_total = 630.0 * (1.0 - math.exp(-(k1 + k2) * dt))
    want_wood = -consumed_total
    want_tar = consumed_total * k1 / (k1 + k2)
    want_intermediate = consumed_total * k2 / (k1 + k2)
    wood_i = scheme.solid_names.index("wood")
    inter_i = scheme.solid_names.index("intermediate")
    tar_f = scheme.fluid_names.index("tar")
    assert drho[wood_i, 0] == pytest.approx(want_wood, rel=1.0e-12)
    assert drho[inter_i, 0] == pytest.approx(want_intermediate, rel=1.0e-12)
    assert dvol[tar_f, 0] == pytest.approx(want_tar, rel=1.0e-12)
    assert heat[0] == pytest.approx(110000.0 * consumed_total * k1 / (k1 + k2), rel=1.0e-12)


def test_single_reaction_uses_the_exponential_and_taylor_branch() -> None:
    A, Ea = 1.0e6, 80000.0
    # positive deltaH = endothermic (solver convention, R26)
    scheme = _scheme([_reaction("R", "wood => tar", A, Ea, delta_h=50000.0)])
    temperature = 650.0
    k = A * math.exp(-Ea / (R * temperature))
    rho0 = np.zeros((scheme.n_solid, 1))
    rho0[scheme.solid_names.index("wood")] = 630.0
    T = np.array([temperature])
    wood_i = scheme.solid_names.index("wood")
    # large k dt: exact exponential consumption
    drho, _, heat = scheme.advance(rho0, T, 10.0)
    want = -630.0 * (1.0 - math.exp(-k * 10.0))
    assert drho[wood_i, 0] == pytest.approx(want, rel=1.0e-12)
    # small k dt: Taylor branch, no 1-exp cancellation
    drho, _, _ = scheme.advance(rho0, T, 1.0e-9)
    assert drho[wood_i, 0] == pytest.approx(-630.0 * k * 1.0e-9, rel=1.0e-12)
    # endothermic: heat > 0
    assert heat[0] > 0.0
    # exothermic reaction (deltaH < 0): heat < 0
    scheme2 = _scheme([_reaction("R", "wood => char + tar", A, Ea, delta_h=-50000.0)])
    _, _, heat2 = scheme2.advance(np.array([[630.0]]).repeat(scheme2.n_solid, axis=0), T, 1.0)
    assert heat2[0] < 0.0


def test_mass_closes_when_stoichiometry_conserves_it() -> None:
    scheme = _scheme(
        [
            _reaction("M2", "wood => intermediate", 2.51e7, 117000.0),
            _reaction("M3", "intermediate => 0.65 char + 0.35 syngas", 1.38e10, 161000.0, -210000.0),
        ]
    )
    rho0 = np.zeros((scheme.n_solid, 3))
    rho0[scheme.solid_names.index("intermediate")] = 500.0
    drho, dvol, _ = scheme.advance(rho0, np.full(3, 800.0), 1.0)
    balance = drho.sum(axis=0) + dvol.sum(axis=0)
    assert np.allclose(balance, 0.0, atol=1.0e-9 * 500.0), f"mass imbalance {balance}"


def test_parse_equation_reads_coefficients() -> None:
    reactants, products = parse_equation("wood => tar")
    assert tuple(reactants) == (("wood", 1.0),)
    assert tuple(products) == (("tar", 1.0),)
    reactants, products = parse_equation("intermediate => 0.65 char + 0.35 syngas")
    assert tuple(reactants) == (("intermediate", 1.0),)
    assert tuple(products) == (("char", 0.65), ("syngas", 0.35))
    for bad in ("wood -> tar", "wood =>", "=> tar", "0 char => 1 tar", "wood => tar +"):
        with pytest.raises(ValueError):
            parse_equation(bad)


@pytest.mark.parametrize(
    "entry,match",
    [
        (_reaction("R", "wood => tar", 1.0e10, 1.0e5, elementary=True), "elementary"),
        (_reaction("R", "wood => tar", 1.0e10, 1.0e5, lmh=0.5), "lmh"),
        (_reaction("R", "wood => tar", 1.0e10, 1.0e5, fixDH=False), "fixDH"),
        (_reaction("R", "tar => syngas", 1.0e10, 1.0e5), "must be a solid"),
        ({"name": "R", "equation": "wood => tar"}, "rate-constant"),
        (_reaction("R", "wood => unknown", 1.0e10, 1.0e5), "not declared"),
        (_reaction("R", "wood => tar", 1.0e10, 1.0e5, unit="mole-based"), "mass"),
    ],
)
def test_unsupported_entries_fail_loudly(entry, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _scheme([entry])


def test_reactions_may_be_an_ordered_list_or_a_mapping() -> None:
    entry = _reaction("M1", "wood => tar", 2.0e10, 148000.0)
    as_list = _scheme([entry])
    as_mapping = KineticsScheme.from_chemical_properties(
        {"species": SPECIES, "reactions": {"M1": entry}}
    )
    assert as_list.reactions[0].name == "M1"
    assert as_mapping.reactions[0].A == as_list.reactions[0].A
    inert = _scheme([])
    assert inert.n_reactions == 0
    assert inert.advance(np.full((inert.n_solid, 2), 630.0), np.full(2, 500.0), 1.0)[0].sum() == 0.0
