"""``radiationProperties.bandPasses``: count traversals, never fit ``a_s``.

WHY THIS EXISTS
---------------
OpenFOAM's ``heterogeneousP1`` solves the radiative-transfer field over the whole
body, so radiation keeps meeting the border layers: the near shell on the way in,
the far shell across the transparent interior, and both again after any internal
reflection.  A single Beer-Lambert pass (``1-exp(-a_s*lambda)`` = 0.237 with the
configured ``borderAs=180`` / ``borderL=1.5 mm``) therefore under-absorbs, which
shows up on the park3 macro-TGA ladder as a uniform 1.4-1.7x slow te50/te75.

``bandPasses`` fixes that by multiplying the OPTICAL DEPTH, not the coefficient:

    gain = 1 - exp(-passes * a_s * lambda)

``a_s`` and ``lambda`` stay at their OpenFOAM-faithful values, so this is a
structural correction rather than a fitted absorptivity.  ``passes=1`` must be
bit-identical to the historical book.
"""

from __future__ import annotations

import logging
import math

import pytest

from LBM.app import _resolve_radiation_deposition
from LBM.config._config_validator import validate_config

LOG = logging.getLogger("test.band_passes")

LAMBDA = 1.5e-3
A_S = 180.0


def _cfg(**over):
    cfg = {
        "deposition": "band",
        "bandThickness": LAMBDA,
        "bandAbsorption": A_S,
        "bandEnergyBook": "physical",
    }
    cfg.update(over)
    return cfg


def _gain(passes: float, a_s: float = A_S, lam: float = LAMBDA) -> float:
    return 1.0 - math.exp(-passes * a_s * lam)


def test_default_is_one_pass_and_leaves_the_of_parameters_untouched():
    cfg = _cfg()
    _resolve_radiation_deposition(cfg, LOG)
    assert cfg["bandPasses"] == 1.0
    assert cfg["absorptionCoeff"] == A_S
    assert cfg["absorptionLayerThickness"] == LAMBDA


def test_explicit_one_pass_matches_the_default():
    a, b = _cfg(), _cfg(bandPasses=1.0)
    _resolve_radiation_deposition(a, LOG)
    _resolve_radiation_deposition(b, LOG)
    assert a == b


@pytest.mark.parametrize("passes", [1.0, 2.0, 3.0, 4.0])
def test_gain_is_the_multi_pass_beer_lambert(passes: float):
    cfg = _cfg(bandPasses=passes)
    _resolve_radiation_deposition(cfg, LOG)
    assert cfg["bandPasses"] == passes
    # the coefficient and the layer thickness are never scaled
    assert cfg["absorptionCoeff"] == A_S
    assert cfg["absorptionLayerThickness"] == LAMBDA
    expected = _gain(passes)
    assert 1.0 - math.exp(-cfg["bandPasses"] * cfg["absorptionCoeff"]
                          * cfg["absorptionLayerThickness"]) == pytest.approx(expected)


def test_the_pass_table_covers_the_measured_of_range():
    """1..4 passes must bracket the inverse-solved OF absorptivity 0.51-0.63."""
    table = {n: _gain(n) for n in (1, 2, 3, 4)}
    assert table[1] == pytest.approx(0.2366, abs=1e-3)
    assert table[2] == pytest.approx(0.4173, abs=1e-3)
    assert table[3] == pytest.approx(0.5551, abs=1e-4)
    assert table[4] == pytest.approx(0.6604, abs=1e-3)
    assert 0.51 <= table[3] <= 0.63


def test_three_passes_lands_on_the_ladder_minimax():
    """Geometric average and fitted optimum agree to ~1 %: independent routes.

    scripts/experiments/park3_rad_inverse.py minimax over the six wall
    temperatures is gain 0.560 (a_s = 547), i.e. 0.9 % above the 3-pass value.
    """
    minimax = 0.560
    assert abs(_gain(3) - minimax) / minimax < 0.02


def test_rejects_less_than_one_pass():
    for bad in (0.0, 0.5, -2.0):
        cfg = _cfg(bandPasses=bad)
        with pytest.raises(ValueError, match="bandPasses"):
            _resolve_radiation_deposition(cfg, LOG)


def test_legacy_zuk_book_ignores_the_pass_count():
    """zukEq22 derives S/V = a_s*lambda/dx directly; passes would double count."""
    cfg = _cfg(bandEnergyBook="zukEq22", bandPasses=3.0)
    _resolve_radiation_deposition(cfg, LOG)
    assert cfg["bandPasses"] == 1.0


def test_surface_deposition_still_rejects_a_stray_key():
    """bandPasses is a band-geometry key and must not leak into deposition: surface."""
    cfg = {"deposition": "surface", "bandPasses": 3.0}
    with pytest.raises(ValueError):
        _resolve_radiation_deposition(cfg, LOG)


def _validator_cfg(**rad):
    return {
        "basic": {"dimension": 2, "arch": "cpu"},
        "module": {"temperature": True, "radiation": True, "flow": True},
        "radiationProperties": _cfg(**rad),
    }


def test_validator_accepts_the_production_three_pass_setting(capsys):
    """All six park3 base ladders now carry bandPasses: 3 -- it must stay quiet."""
    validate_config(_validator_cfg(bandPasses=3), dim=2)
    assert "bandPasses" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "bad, needle",
    [(0, "must be >= 1"), (0.5, "must be >= 1"), ("three", "must be a number")],
)
def test_validator_stops_a_bad_pass_count_before_the_build(bad, needle, capsys):
    """Without this gate a typo falls through to the 1.0 default and silently
    undoes the multi-pass setting -- the failure mode has no runtime symptom."""
    assert validate_config(_validator_cfg(bandPasses=bad), dim=2) != 0
    assert needle in capsys.readouterr().out


def test_validator_rejects_band_passes_without_band_deposition(capsys):
    cfg = _validator_cfg()
    cfg["radiationProperties"] = {"type": "mean_temp", "Tambient": 879.0,
                                  "bandPasses": 3}
    assert validate_config(cfg, dim=2) != 0
    assert "only mean something with" in capsys.readouterr().out


def test_src_has_no_undefined_names():
    """Static gate on the failure this feature actually hit.

    The first cut of the ``bandPasses`` logging referenced ``gain`` inside
    ``_load_radiation_props`` where that name lives in a SIBLING function
    (``_resolve_radiation_deposition``).  ``py_compile`` is happy with that; the
    bug only surfaced as ``NameError: name 'gain' is not defined`` when a run
    reached its initialisation, i.e. minutes in.  F821 catches it in a second.
    """
    import subprocess
    import sys

    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "ruff", "check", str(root / "src"),
             "--select", "F821,F811", "--quiet"],
            capture_output=True, text=True, timeout=300,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        pytest.skip("ruff not installed in this environment")
    if "No module named ruff" in (proc.stderr or ""):
        pytest.skip("ruff not installed in this environment")
    assert proc.returncode == 0, (
        "undefined / redefined names in src/: pass a run cannot reach because "
        "initialisation dies first\n" + proc.stdout + proc.stderr
    )
