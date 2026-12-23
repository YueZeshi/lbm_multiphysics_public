"""Load-time warning when pure-solid cells still hold reactant (audit B2, retire path).

Since `skip_pure_solid` (3D, `Reactions.skip_pure_solid = True`) a `solid>=1` cell writes a zero
reaction source -- consuming its stock there would destroy mass because the cell has no gas
collision phase. The physics is right but the failure mode is silent: a bed declared `solid==1`
while its reactant inventory sits inside those same cells simply never pyrolyses, which reads like
"the kinetics are wrong". `app._warn_pure_solid_reactant` names the cells at load time.

Four legs, no Taichi: the notifier is a pure host-side census over `solid` and the first reactant
of each reaction, so stubs are enough (same style as `test_fixed_wall_temperature_flag.py`).
"""

from __future__ import annotations

import logging

import numpy as np

from LBM.app import _warn_pure_solid_reactant


class _Field:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)

    def to_numpy(self):
        return self.data


class _Species:
    def __init__(self, data):
        self.S = _Field(data)


class _Reaction:
    def __init__(self, first_reactant_idx):
        self.first_reactant_idx = first_reactant_idx


class _Reactions:
    def __init__(self, first_reactants, skip_pure_solid):
        self.reactions = [_Reaction(j) for j in first_reactants]
        self.skip_pure_solid = skip_pure_solid


class _LB:
    def __init__(self, solid, species, names, first_reactants, skip_pure_solid=True, tol=1.0e-8):
        self.solid = _Field(solid)
        self.species = [_Species(s) for s in species]
        self.specieName = list(names)
        self.reactions = _Reactions(first_reactants, skip_pure_solid)
        self.tol = tol


def _caplog_text(caplog):
    return "\n".join(rec.getMessage() for rec in caplog.records)


def test_pure_solid_cells_with_reactant_are_reported(caplog):
    solid = np.zeros((4, 4, 4))
    solid[:, :, 0] = 1.0                      # 16 cells fully solid
    wood = np.zeros((4, 4, 4))
    wood[:, :, 0] = 0.5                        # reactant sitting in exactly those cells
    lb = _LB(solid, [wood], ["wood"], [0])
    with caplog.at_level(logging.WARNING):
        _warn_pure_solid_reactant(lb, logging.getLogger("gate"))
    text = _caplog_text(caplog)
    assert "16 pure-solid cell(s)" in text, text
    assert "wood" in text, text
    assert "will NOT pyrolyse" in text, text


def test_porous_bed_without_pure_cells_is_silent(caplog):
    """Activity leg: `solid=0.6` everywhere (the park6 particles) must not warn."""
    solid = np.full((4, 4, 4), 0.6)
    wood = np.full((4, 4, 4), 0.5)
    lb = _LB(solid, [wood], ["wood"], [0])
    with caplog.at_level(logging.WARNING):
        _warn_pure_solid_reactant(lb, logging.getLogger("gate"))
    assert not caplog.records, _caplog_text(caplog)


def test_reactant_outside_the_pure_cells_is_silent(caplog):
    solid = np.zeros((4, 4, 4))
    solid[:, :, 0] = 1.0
    wood = np.zeros((4, 4, 4))
    wood[:, :, 1] = 0.5                        # reactant in gas cells next to the wall
    lb = _LB(solid, [wood], ["wood"], [0])
    with caplog.at_level(logging.WARNING):
        _warn_pure_solid_reactant(lb, logging.getLogger("gate"))
    assert not caplog.records, _caplog_text(caplog)


def test_solver_without_skip_pure_solid_is_silent(caplog):
    """2D keeps `skip_pure_solid=False` (single-cell LTNE): the warning must not fire there."""
    solid = np.zeros((4, 4, 4))
    solid[:, :, 0] = 1.0
    wood = np.zeros((4, 4, 4))
    wood[:, :, 0] = 0.5
    lb = _LB(solid, [wood], ["wood"], [0], skip_pure_solid=False)
    with caplog.at_level(logging.WARNING):
        _warn_pure_solid_reactant(lb, logging.getLogger("gate"))
    assert not caplog.records, _caplog_text(caplog)
