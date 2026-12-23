"""Config-path regression for the removed ``basic.pyroMassSource`` key (R86 flip).

History: the key once pinned whether the strict ax flow consumed the chemistry
gas mass source ``drho``.  The OFF arm was a non-conservative dead store and the
ON arm was the only remaining behaviour, so the key itself was deleted
(2026-12-10).  Any config that still carries it must die by name -- on every
format, because the removal lives in ``load_basic_config``, before the solver is
chosen.
"""
from __future__ import annotations

import logging

import pytest

from LBM.config._case_factory import build_case
from LBM.config._config_loader import load_basic_config


def _logger():
    logger = logging.getLogger("test_pyro_mass_source_removed")
    logger.addHandler(logging.NullHandler())
    return logger


def _assert_removed(cfg):
    with pytest.raises(ValueError) as excinfo:
        load_basic_config(cfg, _logger())
    msg = str(excinfo.value)
    assert "basic.pyroMassSource was removed" in msg, msg
    assert "Delete the basic.pyroMassSource key from the config." in msg, msg


def test_the_removed_key_raises_for_every_value():
    """Every value -- the old true, the old false, and junk -- names the removal."""
    for value in (True, False, None, 1, "true"):
        cfg = build_case(dim=2, axisym=True, nx=8, ny=16, dx=1.0, dt=1.0, steps=2)
        cfg["basic"]["pyroMassSource"] = value
        _assert_removed(cfg)


def test_the_raise_is_about_the_key_not_the_solver():
    cfg = build_case(dim=2, nx=8, ny=8, steps=2)
    cfg["basic"]["pyroMassSource"] = True
    _assert_removed(cfg)


def test_the_clean_case_still_loads():
    """Accept leg: without the key the same case reaches the loader's return."""
    cfg = build_case(dim=2, axisym=True, nx=8, ny=16, dx=1.0, dt=1.0, steps=2)
    assert "pyroMassSource" not in cfg["basic"]
    dim, _arch, _name, basic, _mod, streaming, collision = load_basic_config(
        cfg, _logger())
    assert dim == 2
    assert "pyroMassSource" not in basic
    assert streaming is not None and collision is not None
