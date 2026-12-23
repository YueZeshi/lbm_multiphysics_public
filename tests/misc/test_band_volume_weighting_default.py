"""Gate: an undeclared `bandVolumeWeighting` must be announced, not silently defaulted.

`cell` (the default) normalises the band dose by the discrete shell volume, which depends
on the caliper: measured 1.11x on the ax annulus vs 1.57x in the 3D box at lambda/dx = 1.5
for the same sphere (`scripts/experiments/probe_band_shell_volume.py`).  Leaving the key
out therefore picks a physics, so the loader has to say so (R16).
"""

from __future__ import annotations

import logging

import pytest

from LBM.app import _resolve_radiation_deposition


class _Recorder(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _logger() -> tuple[logging.Logger, _Recorder]:
    logger = logging.getLogger("test_band_weighting_warning")
    logger.handlers = []
    logger.setLevel(logging.DEBUG)
    rec = _Recorder()
    logger.addHandler(rec)
    return logger, rec


def _messages(rec: _Recorder) -> str:
    return " | ".join(r.getMessage() for r in rec.records)


def test_undeclared_weighting_warns_and_names_the_key() -> None:
    logger, rec = _logger()
    cfg = {"deposition": "band"}
    _resolve_radiation_deposition(cfg, logger, dx=1e-3)
    text = _messages(rec)
    assert any(r.levelno == logging.WARNING for r in rec.records), text
    assert "bandVolumeWeighting" in text
    # The warning has to carry the consequence, not just the key name.
    assert "1.11" in text and "1.57" in text
    assert cfg["bandVolumeWeighting"] == "cell"  # default unchanged


def test_declared_solid_does_not_warn() -> None:
    logger, rec = _logger()
    _resolve_radiation_deposition({"deposition": "band", "bandVolumeWeighting": "solid"},
                                  logger, dx=1e-3)
    assert not [r for r in rec.records if r.levelno == logging.WARNING], _messages(rec)


def test_declared_cell_does_not_warn() -> None:
    """An explicit `cell` is a deliberate choice: no warning, no second-guessing."""
    logger, rec = _logger()
    _resolve_radiation_deposition({"deposition": "band", "bandVolumeWeighting": "cell"},
                                  logger, dx=1e-3)
    assert not [r for r in rec.records if r.levelno == logging.WARNING], _messages(rec)


def test_surface_deposition_never_warns_about_weighting() -> None:
    logger, rec = _logger()
    _resolve_radiation_deposition({"deposition": "surface"}, logger, dx=1e-3)
    assert "bandVolumeWeighting" not in _messages(rec)


def test_unknown_weighting_still_fails_loudly() -> None:
    logger, _ = _logger()
    with pytest.raises(ValueError, match="bandVolumeWeighting"):
        _resolve_radiation_deposition(
            {"deposition": "band", "bandVolumeWeighting": "volume"}, logger, dx=1e-3
        )
