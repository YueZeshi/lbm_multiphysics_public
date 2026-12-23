"""Gate: `module.chemistry: false` must not combine with a mixture-only thermal model.

Why: `capacity.type: NASA7` and `conductivity.type: eucken|mixture` are evaluated from
the species database, which is only loaded for `module.chemistry: true`. With chemistry
off nothing supplies cp/k and the run does not fail — measured on the park6 ax twin with
chemistry switched off, `TS_surface` stayed frozen at 305 K for 0.5 s while the reported
gas maximum reached 965.9 K against a 783 K wall (chemistry on: 783.00 K). Silent
nonsense is exactly what R16 forbids, so the loader-side validator names the keys.

Legs: the error fires and names both keys; chemistry on is clean; a constant thermal
model with chemistry off is clean; and the shipped corpus has no offender (text-level
scan, documented as such — the point is to catch a future case, not to re-validate).
"""

from __future__ import annotations

import subprocess

from LBM.config._config_validator import _validate_module_sections

OFFENDER = (
    "'module.chemistry: false' with a mixture-only thermal model",
    "thermalPropertiesFluid.capacity.type='NASA7'",
    "thermalPropertiesFluid.conductivity.type='eucken'",
)


def _run(module: dict, capacity: dict, conductivity: dict) -> list[str]:
    config = {
        "module": module,
        "spaceControl": {"geometry": [0.05, 0.05, 0.3]},
        "thermalPropertiesFluid": {"capacity": capacity, "conductivity": conductivity},
        "thermalPropertiesSolid": {
            "capacity": {"type": "constant", "value": 1800.0},
            "conductivity": {"type": "constant", "value": 0.2},
        },
    }
    errors: list[str] = []
    warnings: list[str] = []
    _validate_module_sections(config, module, errors, warnings)
    return errors


def test_chemistry_off_with_nasa7_and_eucken_is_refused() -> None:
    errors = _run(
        {"temperature": True, "chemistry": False},
        {"type": "NASA7", "Trange": [200.0, 1000.0]},
        {"type": "eucken"},
    )
    joined = "\n".join(errors)
    for fragment in OFFENDER:
        assert fragment in joined, f"missing {fragment!r} in:\n{joined}"


def test_chemistry_on_is_accepted() -> None:
    errors = _run(
        {"temperature": True, "chemistry": True},
        {"type": "NASA7", "Trange": [200.0, 1000.0]},
        {"type": "eucken"},
    )
    assert not any(OFFENDER[0] in e for e in errors), errors


def test_chemistry_off_with_constant_models_is_accepted() -> None:
    errors = _run(
        {"temperature": True, "chemistry": False},
        {"type": "constant", "value": 1000.0},
        {"type": "constant", "value": 0.03},
    )
    assert not any(OFFENDER[0] in e for e in errors), errors


def test_shipped_corpus_has_no_chemistry_off_with_mixture_thermal_model() -> None:
    files = subprocess.run(
        ["git", "ls-files", "configs/*.yaml"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout.split()
    assert files, "NO TEETH: no tracked configs"
    scanned = 0
    offenders = []
    for name in files:
        text = open(name, encoding="utf-8").read()
        if "chemistry: false" not in text:
            continue
        scanned += 1
        if "type: NASA7" in text or "type: eucken" in text:
            offenders.append(name)
    assert scanned >= 5, f"NO TEETH: only {scanned} chemistry:false config(s) scanned"
    # The two `_nochm` twins are derived by design for the heat-path experiment and are
    # refused by --check-config on purpose; they are the negative control, not shipped cases.
    offenders = [o for o in offenders if "_nochm" not in o]
    assert not offenders, f"chemistry: false with a mixture thermal model: {offenders}"


def _run_solid(module: dict, solid_capacity: dict, solid_conductivity: dict) -> list[str]:
    """Same as `_run`, but the SOLID block carries the mixture model."""
    config = {
        "module": module,
        "spaceControl": {"geometry": [0.05, 0.05, 0.3]},
        "thermalPropertiesFluid": {
            "capacity": {"type": "constant", "value": 1000.0},
            "conductivity": {"type": "constant", "value": 0.03},
        },
        "thermalPropertiesSolid": {
            "capacity": solid_capacity,
            "conductivity": solid_conductivity,
        },
    }
    errors: list[str] = []
    warnings: list[str] = []
    _validate_module_sections(config, module, errors, warnings)
    return errors


def test_chemistry_off_with_solid_mixture_is_refused() -> None:
    """The solid block reads the same species database, so it must be refused too.

    Motivation: the smoke test behind this gate reported `TS_surface` frozen at 305 K —
    a SOLID field — while only the fluid keys were named.  Checking the fluid block alone
    would have let the exact failure that motivated the guard through.
    """
    errors = _run_solid(
        {"temperature": True, "chemistry": False},
        {"type": "mixture"},
        {"type": "mixture"},
    )
    joined = "\n".join(errors)
    assert "thermalPropertiesSolid.capacity.type='mixture'" in joined, joined
    assert "thermalPropertiesSolid.conductivity.type='mixture'" in joined, joined


def test_chemistry_off_with_both_blocks_constant_is_accepted() -> None:
    """The heat-path isolation case: chemistry off, everything constant — allowed."""
    errors = _run_solid(
        {"temperature": True, "chemistry": False},
        {"type": "constant", "value": 1800.0},
        {"type": "constant", "value": 0.2046},
    )
    assert not any(OFFENDER[0] in e for e in errors), errors
