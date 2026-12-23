"""Gate: an explicit molar rate constant must not pass silently (R16 / audit D10).

Role:
    The active rate law multiplies the reactant potential in kg/m^3; only the LMH
    adsorption branch reads the molar basis (`kinetics_unit`).  Before this gate an
    explicit ``kinetics: mole-based`` on a non-elementary reaction was therefore
    accepted and mis-scaled by one power of the molar mass per order, with no log
    line.  ``load_chemical_properties`` now refuses it.

Callers:
    pytest (fast lane).

Notes:
    The reject leg does not need a solver: the guard sits in the loader before
    ``lb.add_reaction``.  The accept legs DO need one, because `elementar`/absent
    keys must keep working on the real path.
"""

import copy

import pytest

from LBM.config._config_loader import _load_input_reactions

pytestmark = [pytest.mark.flow, pytest.mark.regression]


def _reaction(**over):
    r = {
        "name": "wood => char",
        "equation": "wood => char",
        "rate-constant": {"A": 1.0e10, "Ea": 1.48e5, "b": 0.0},
        "kinetics": "mass-based",
    }
    r.update(over)
    return r


class _Recorder:
    """Minimal `lb` stand-in: records add_reaction kwargs, nothing else."""

    def __init__(self):
        self.calls = []

    def add_reaction(self, *a, **kw):
        self.calls.append((a, kw))


def _load(reaction, lb=None, logger=None):
    import logging

    lb = lb or _Recorder()
    _load_input_reactions(
        {"reactions": [reaction]}, lb, logger or logging.getLogger("gate")
    )
    return lb


def test_explicit_molar_non_elementary_is_refused():
    rej = copy.deepcopy(_reaction(kinetics="mole-based"))
    with pytest.raises(ValueError) as exc:
        _load(rej)
    msg = str(exc.value)
    assert "kinetics" in msg
    assert "mass-based" in msg and "elementary" in msg
    assert "kg/m^3" in msg


def test_mass_based_and_elementary_still_load():
    lb = _load(copy.deepcopy(_reaction(kinetics="mass-based")))
    assert len(lb.calls) == 1
    lb2 = _load(copy.deepcopy(_reaction(kinetics="elementary", equation="wood => char")))
    assert len(lb2.calls) == 1


def test_absent_kinetics_key_keeps_the_archive_default():
    r = copy.deepcopy(_reaction())
    del r["kinetics"]
    lb = _load(r)
    assert len(lb.calls) == 1, "an absent key must stay silent (archive default)"
