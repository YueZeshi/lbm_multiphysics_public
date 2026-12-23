"""axisym inertSpeciesClosure: chemical-section validation and ax-only API gate."""

import pytest

from LBM.config._config_validator import _validate_chemical_section
from LBM.LBM_ax import LBM2DAxialSolver


def _errors(closure, inert=True):
    species = {
        "N2": {"type": "fluid", "molemass": 28.0,
               "diffusitivity": {"type": "constant", "value": 1e-5},
               "thermodynamic": {"type": "constant", "capacity": 1000.0},
               "viscosity": {"type": "constant", "value": 1e-5}},
        "tar": {"type": "fluid", "molemass": 100.0,
                "diffusitivity": {"type": "constant", "value": 1e-5},
                "thermodynamic": {"type": "constant", "capacity": 1000.0},
                "viscosity": {"type": "constant", "value": 1e-5}},
    }
    chem = {"type": "input", "species": species, "diffusionForm": "concentration"}
    if inert:
        chem["inertSpecie"] = "N2"
    if closure is not None:
        chem["inertSpeciesClosure"] = closure
    errors, warnings = [], []
    _validate_chemical_section({"chemicalProperties": chem}, errors, warnings)
    return errors + warnings


@pytest.mark.parametrize("closure", ["off", "on", "residual"])
def test_valid_closure_values(closure):
    assert _errors(closure) == []


def test_closure_requires_inert_specie():
    assert any("inertSpeciesClosure requires inertSpecie" in m
               for m in _errors("on", inert=False))


def test_invalid_closure_value_rejected():
    assert any("inertSpeciesClosure must be off/on/residual" in m
               for m in _errors("bogus"))


def test_ax_setter_gate():
    s = LBM2DAxialSolver(2, 4, nz=4, dx=1.0, dt=1.0,
                         isThermal=True, isChemical=True)
    with pytest.raises(ValueError, match="non-FIX"):
        s.set_inert_closure(True)
    s.add_species("N2", fixed=False, molar_mass=28.0)
    s.set_inert_specie("N2")
    s.set_inert_closure(True)
    assert s._p_inert_closure is True
    assert s._inert_nonfix_idx == 0
    s.set_inert_closure(False)
    assert s._p_inert_closure is False
