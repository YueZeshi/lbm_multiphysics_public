"""Role: Fast-lane canary for the 3D `diffusionForm: mass_fraction` contract.

Callers: `make test-fast` (default lane).

Why this exists: `tests/scalar/test_mass_fraction_3d.py` carries
``pytestmark = [scalar, slow, regression]``, so the default lane never runs it.
That is how it stayed RED from 2026-11-05 (validator rule in `afd90129` requiring
``temperature: true`` whenever chemistry needs T) without anyone noticing: the
fixture still built ``temperature=False``. The expensive module can stay slow —
this file is the cheap tripwire that makes the same regression visible in
seconds:

* the ACCEPT leg pins the working contract (3D + chemistry + temperature +
  ``diffusionForm: mass_fraction`` passes `validate_config`);
* the REJECT leg pins the validator rule itself, so flipping it back to
  "temperature: false is fine with chemistry" turns this file red instead of
  quietly re-arming the old fixture;
* the CENSUS leg asserts the slow module still exists and is still slow-marked,
  so nobody "fixes" the invisibility by deleting the real coverage.

No Taichi solver is constructed here: `validate_config` is pure Python, so the
whole file runs in well under a second.
"""

import pathlib

import pytest

from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

FACES_3D = ("left", "right", "down", "up", "forward", "back")
REPO = pathlib.Path(__file__).resolve().parents[2]
SLOW_MODULE = REPO / "tests" / "scalar" / "test_mass_fraction_3d.py"


def _cfg(*, temperature: bool):
    cfg = build_case(
        dim=3, nx=16, ny=4, nz=4, dx=1.0 / 16, dt=1.0 / 256,
        name="mf3d_canary", chemistry=True, temperature=temperature,
        viscosity=0.05, bc=dict.fromkeys(FACES_3D, "periodic"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    cfg["chemicalProperties"]["diffusionForm"] = "mass_fraction"
    for face, entry in cfg["boundaryCondition"].items():
        entry["chemical"] = {"type": "periodic"}
    return cfg


def test_3d_mass_fraction_validates_with_temperature():
    """The working contract: 3D + chemistry + T + mass_fraction validates clean."""
    cfg = _cfg(temperature=True)
    assert cfg["chemicalProperties"]["diffusionForm"] == "mass_fraction"
    assert validate_config(cfg, dim=3) == 0


def test_3d_chemistry_without_temperature_is_rejected():
    """Pin the rule that broke the old fixture: chemistry needing T cannot run with T off."""
    cfg = _cfg(temperature=False)
    errors = validate_config(cfg, dim=3)
    assert errors != 0, (
        "the validator accepted chemistry with temperature: false; the 3D "
        "mass_fraction module's fixture guard is no longer meaningful"
    )


def test_slow_module_still_covers_the_behaviour():
    """The canary must not replace the slow module: it must still exist and be slow."""
    assert SLOW_MODULE.is_file(), "the slow 3D mass_fraction module disappeared"
    text = SLOW_MODULE.read_text(encoding="utf-8")
    assert "pytest.mark.slow" in text, (
        "tests/scalar/test_mass_fraction_3d.py is no longer slow-marked: either it "
        "moved into the fast lane (then delete this canary) or the mark was lost"
    )
    assert "diffusionForm" in text, "the slow module stopped declaring a diffusion form"
