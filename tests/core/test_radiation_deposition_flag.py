"""Gate: the ``radiationProperties.deposition`` flag (surface | band) contract.

Role:
    Pins the flag that selects the radiative deposition GEOMETRY (surface-flux on the
    outermost solid shell vs border-layer volumetric absorption, OpenFOAM
    ``borderAs``/``borderL``), and its CLI spelling
    ``--radiation-deposition band --radiation-band-thickness/--radiation-band-absorption``.
    Failures here mean either a silent fallback to the surface model (wrong physics) or a
    flag that quietly drops what it was given (`--arch`-style runtime override contract).
Callers: pytest (fast lane).

Cases:
    * accept - ``deposition: band`` fills the low-level keys, and the two spellings
      (flag vs raw ``surfaceAreaMode``/``absorptionCoeff``/``absorptionLayerThickness``)
      produce the SAME dictionary, so the flag cannot change the physics;
    * accept - band numbers default to the OpenFOAM pair (180 1/m, 1.5 mm) when omitted;
    * raise - unknown value, band knobs without ``deposition: band``, non-positive
      numbers, ``type: rosseland`` combination;
    * CLI - ``--radiation-deposition band`` patches the config dict before the loader
      sees it, and a band sub-knob without the flag is a UsageError.
"""

from __future__ import annotations

import logging

import click
import pytest

from cli import _apply_radiation_override
from LBM.app import _resolve_radiation_deposition
from LBM.config._config_validator import validate_config


def _cfg(**rad):
    return {"type": "mean_temp", "Tambient": 879.0, **rad}


def test_band_flag_fills_the_low_level_keys():
    rad = _cfg(deposition="band", bandThickness=1.5e-3, bandAbsorption=180.0)
    _resolve_radiation_deposition(rad, logging.getLogger("t"), dx=1e-3)
    assert rad["surfaceAreaMode"] == "volumetricSV"
    assert rad["absorptionCoeff"] == pytest.approx(180.0)
    assert rad["absorptionLayerThickness"] == pytest.approx(1.5e-3)


def test_flag_spelling_equals_the_raw_spelling():
    """The flag is a spelling, not a second implementation."""
    flagged = _cfg(deposition="band", bandThickness=1.5e-3, bandAbsorption=180.0)
    raw = _cfg(
        surfaceAreaMode="volumetricSV",
        absorptionCoeff=180.0,
        absorptionLayerThickness=1.5e-3,
    )
    log = logging.getLogger("t")
    _resolve_radiation_deposition(flagged, log, dx=1e-3)
    _resolve_radiation_deposition(raw, log, dx=1e-3)
    for key in ("surfaceAreaMode", "absorptionCoeff", "absorptionLayerThickness"):
        assert flagged[key] == raw[key], key


def test_band_numbers_default_to_the_openfoam_pair():
    rad = _cfg(deposition="band")
    _resolve_radiation_deposition(rad, logging.getLogger("t"), dx=1e-3)
    assert rad["absorptionCoeff"] == pytest.approx(180.0)
    assert rad["absorptionLayerThickness"] == pytest.approx(1.5e-3)


def test_surface_deposition_is_a_no_op():
    rad = _cfg(surfaceAreaMode="analyticSphere")
    before = dict(rad)
    _resolve_radiation_deposition(rad, logging.getLogger("t"), dx=1e-3)
    assert rad == before


def test_band_overrides_analytic_sphere_with_a_named_warning(caplog):
    rad = _cfg(surfaceAreaMode="analyticSphere", deposition="band")
    with caplog.at_level(logging.WARNING):
        _resolve_radiation_deposition(rad, logging.getLogger("t"), dx=1e-3)
    assert rad["surfaceAreaMode"] == "volumetricSV"
    assert any("overrides surfaceAreaMode" in r.message % r.args if r.args else "overrides surfaceAreaMode" in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize(
    "rad, needle",
    [
        ({"deposition": "volumetric"}, "Unknown radiationProperties.deposition"),
        ({"bandThickness": 1.5e-3}, "only mean something with"),
        ({"bandVolumeWeighting": "solid"}, "only mean something with"),
        ({"bandSupport": "particle"}, "only mean something with"),
        ({"deposition": "band", "bandThickness": 0.0}, "bandThickness must be > 0"),
        ({"deposition": "band", "bandAbsorption": -1.0}, "bandAbsorption must be > 0"),
        ({"deposition": "band", "bandVolumeWeighting": "bulk"},
         "Unknown radiationProperties.bandVolumeWeighting"),
        ({"deposition": "band", "bandSupport": "core"},
         "Unknown radiationProperties.bandSupport"),
        ({"type": "rosseland", "deposition": "band"}, "cannot be combined with"),
    ],
)
def test_loud_failures(rad, needle):
    cfg = {"type": "mean_temp", "Tambient": 879.0, **rad}
    with pytest.raises(ValueError, match=needle):
        _resolve_radiation_deposition(cfg, logging.getLogger("t"), dx=1e-3)


@pytest.mark.parametrize("weighting", ["cell", "solid"])
def test_band_volume_weighting_is_accepted_and_written_back(weighting):
    rad = _cfg(deposition="band", bandVolumeWeighting=weighting)
    _resolve_radiation_deposition(rad, logging.getLogger("t"), dx=1e-3)
    assert rad["bandVolumeWeighting"] == weighting


def test_band_volume_weighting_defaults_to_the_cell_book():
    rad = _cfg(deposition="band")
    _resolve_radiation_deposition(rad, logging.getLogger("t"), dx=1e-3)
    assert rad["bandVolumeWeighting"] == "cell"


@pytest.mark.parametrize("support", ["shell", "particle"])
def test_band_support_is_accepted_and_written_back(support):
    rad = _cfg(deposition="band", bandSupport=support)
    _resolve_radiation_deposition(rad, logging.getLogger("t"), dx=1e-3)
    assert rad["bandSupport"] == support


def test_band_support_defaults_to_the_shell():
    rad = _cfg(deposition="band")
    _resolve_radiation_deposition(rad, logging.getLogger("t"), dx=1e-3)
    assert rad["bandSupport"] == "shell"


def test_validator_rejects_an_unknown_band_support(capsys):
    base = {
        "basic": {"dimension": 2, "arch": "cpu"},
        "module": {"temperature": True, "radiation": True, "flow": True},
        "radiationProperties": _cfg(deposition="band", bandSupport="core"),
    }
    assert validate_config(base, dim=2) != 0
    assert "bandSupport" in capsys.readouterr().out


def test_validator_rejects_the_same_mistakes(capsys):
    base = {
        "basic": {"dimension": 2, "arch": "cpu"},
        "module": {"temperature": True, "radiation": True, "flow": True},
        "radiationProperties": _cfg(deposition="band", bandAbsorption=-5.0),
    }
    assert validate_config(base, dim=2) != 0
    assert "bandAbsorption" in capsys.readouterr().out


def test_validator_accepts_the_band_flag():
    base = {
        "basic": {"dimension": 2, "arch": "cpu"},
        "module": {"temperature": True, "radiation": True, "flow": True},
        "radiationProperties": _cfg(deposition="band"),
    }
    out = validate_config(base, dim=2)
    assert "bandAbsorption" not in str(out)


def test_cli_helper_patches_the_config_dict():
    """The CLI knob reaches the dict the loader will read."""
    cfg = {"basic": {"dimension": 2}, "radiationProperties": {"type": "mean_temp"}}
    out = _apply_radiation_override(cfg, "band", 2e-3, 90.0, logging.getLogger("t"))
    assert out["radiationProperties"]["deposition"] == "band"
    assert out["radiationProperties"]["bandThickness"] == pytest.approx(2e-3)
    assert out["radiationProperties"]["bandAbsorption"] == pytest.approx(90.0)


def test_cli_helper_is_a_no_op_without_the_flag():
    cfg = {"radiationProperties": {"type": "mean_temp"}}
    assert _apply_radiation_override(cfg, None, None, None, logging.getLogger("t")) == cfg
    assert "deposition" not in cfg["radiationProperties"]


def test_cli_band_knob_without_the_flag_is_a_usage_error():
    cfg = {"radiationProperties": {"type": "mean_temp"}}
    with pytest.raises(click.UsageError, match="require --radiation-deposition band"):
        _apply_radiation_override(cfg, None, None, 90.0, logging.getLogger("t"))
    with pytest.raises(click.UsageError, match="require --radiation-deposition band"):
        _apply_radiation_override(cfg, None, 1e-3, None, logging.getLogger("t"))
