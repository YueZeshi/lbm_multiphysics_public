"""An axisymmetric species flux must announce that its value does not reconcile with the field.

`_ax_species_boundary_ledger` cannot return an exact ledger on ax (the distribution-level
`sp_boundary_H` went away with the legacy AA scalar pipeline), so the sampler falls back to the
ring-weighted macro face flux.  Measured on `runs/_axT150` that fallback disagrees with a direct
ring integral of the same field by 59x (and by 4200x against the gas populations), which is how
"vented tar" came out 4.45x larger than the case's total mass loss.  The rule is therefore: such
a reading must not be silent (R16).
"""

from __future__ import annotations

import logging

from LBM.sampling import _ax_species_boundary_ledger


class _Specie:
    def __init__(self, name, fix):
        self.name = name
        self.fix = fix


class _FakeAx:
    """Minimal stand-in: axisymmetric (r_field set), one gas species, no sp_boundary_H."""

    def __init__(self):
        self.r_field = object()
        self.specieName = ["tar"]
        self.species = [_Specie("tar", fix=False)]


def test_ax_species_flux_warns_once_and_says_it_does_not_reconcile(caplog):
    lb = _FakeAx()
    with caplog.at_level(logging.WARNING, logger="LBM.sampling"):
        for _ in range(3):
            assert _ax_species_boundary_ledger(lb, "tar.S", "z+") is None
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert messages, "expected a warning for an ax species flux"
    assert all("does NOT reconcile" in m or "does not reconcile" in m for m in messages)
    assert any("59x" in m for m in messages)
    assert any("tar.S" in m for m in messages)


def test_non_ax_species_flux_stays_silent(caplog):
    lb = _FakeAx()
    lb.r_field = None  # not axisymmetric
    with caplog.at_level(logging.WARNING, logger="LBM.sampling"):
        assert _ax_species_boundary_ledger(lb, "tar.S", "z+") is None
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_fixed_species_flux_stays_silent(caplog):
    lb = _FakeAx()
    lb.species = [_Specie("tar", fix=True)]
    with caplog.at_level(logging.WARNING, logger="LBM.sampling"):
        assert _ax_species_boundary_ledger(lb, "tar.S", "z+") is None
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
