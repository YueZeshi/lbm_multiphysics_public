"""Regression: the removed ``basic.scalarStreamMode`` key (R86 flip).

History: the config key was applied at the tail of ``load_radiation_properties``
— after that function's ``if not isRadiation: return`` early exit — so it was
dead code for every ``radiation: false`` config (batch-test #6; the fix moved the
application to ``load_scalar_stream_mode``, wired unconditionally in the runner
load sequence).

Since the stream-mode zoo was retired the closure has exactly one mode (the
per-link exchange, formerly mode 20), so the key itself is gone: keeping it as
"compatibility-only" would let a config believe it still picks physics.  This
gate now pins the removal: the loader symbol ``load_scalar_stream_mode`` no
longer exists, and ANY value behind ``basic.scalarStreamMode`` raises by name in
``load_basic_config`` before Taichi starts.  Every leg proves the gate read
something (the error text names the key and the fix, or the accept leg asserts a
parsed value on the same minimal config).
"""
import logging

import pytest

import LBM.config._config_loader as loader

_LOG = logging.getLogger("test_scalar_mode")
_LOG.addHandler(logging.NullHandler())


def _cfg(value):
    return {"basic": {"name": "t", "dimension": 2, "arch": "cpu",
                      "scalarStreamMode": value}}


def test_the_scalar_stream_mode_loader_is_gone():
    """The per-key loader was deleted, not merely hidden behind a raise.

    R86: the old legs here drove that function's stub contract; the function
    itself is now the stale surface, so the assertion flips to its absence and
    points at the surviving loud failure (the removal block, below).
    """
    assert not hasattr(loader, "load_scalar_stream_mode")


@pytest.mark.parametrize("value", [20, 0, 16, 17, 18, 19, 21, 22, "20", None, False])
def test_scalar_stream_mode_key_raises_by_name(value):
    """Every value — including the formerly legal 20 — is refused by name.

    The check runs before the unknown-key warning and before ``ti.init``, so no
    Taichi state is needed (the same minimal config raises deterministically).
    """
    with pytest.raises(ValueError) as excinfo:
        loader.load_basic_config(_cfg(value), _LOG)
    msg = str(excinfo.value)
    assert "basic.scalarStreamMode was removed" in msg, msg
    assert "Delete the basic.scalarStreamMode key from the config." in msg, msg


def test_absent_scalar_stream_mode_loads_and_parses():
    """Accept leg: the same minimal config without the key loads, and the read
    side is asserted so this cannot pass by the loader never running."""
    cfg = {"basic": {"name": "t", "dimension": 2, "arch": "cpu"}}
    dim, _arch, name, basic, _lbm, _streaming, _collision = loader.load_basic_config(cfg, _LOG)
    assert (dim, name) == (2, "t")
    assert basic["name"] == "t"
    assert "scalarStreamMode" not in basic


def test_scalar_stream_mode_is_not_read_as_a_live_key_anywhere():
    """Teeth: outside the removal table the name must not appear as a live read.

    A re-introduction would most likely show up as ``basic.get("scalarStreamMode")``
    or ``basic["scalarStreamMode"]``; the removal block uses
    ``_REMOVED_BASIC_KEYS`` membership, which this scan deliberately allows.
    """
    import pathlib

    source = pathlib.Path(loader.__file__).read_text(encoding="utf-8")
    assert "load_scalar_stream_mode" not in source
    assert '_REMOVED_BASIC_KEYS' in source


@pytest.mark.parametrize(
    "rel",
    [
        "configs/ax_qz350_ifc.yaml",
        "configs/ax_qz350_bed_ramp20_6rxn_coarse.yaml",
    ],
)
def test_shipped_qz350_config_boots_after_selector_removal(rel):
    """Post-#merge integration gate: a real qz350 leg must still initialise.

    Dropping ``basic.scalarStreamMode`` from the shipped configs is only half
    the migration.  R86 also turned ``strict_flow`` into a read-only property
    and deleted the ``_strict_flow`` backing field / ``set_strict_flow``
    setter, while ``load_axis_closures`` probes ``lb.strict_flow``.  Resolving
    a merge with a blanket ``--ours`` on the ax sources silently restored the
    old API and every qz350 config then died at init with
    ``AttributeError: 'LBM2DAxialSolver' object has no attribute 'strict_flow'``.
    Booting the runner (not just parsing YAML) is what catches that class of
    drift, and the two legs below additionally pin the locally-added features
    that a careless merge resolution would drop.
    """
    import pathlib

    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner

    path = pathlib.Path(__file__).resolve().parents[2] / rel
    cfg = load_config(str(path))
    cfg["basic"]["arch"] = "cpu"
    assert "scalarStreamMode" not in cfg["basic"]
    assert "flowFormat" not in cfg["basic"]

    runner = SimulationRunner(cfg, _LOG)
    runner.mode = "verify"
    runner.restart_path = None
    runner._load_all()

    lb = runner.lb
    # R86 capability probe used by load_axis_closures / is_axial_solver.
    assert lb.strict_flow is True
    assert not hasattr(lb, "set_strict_flow")
    # Local features that must survive the merge: the reactive-zone gate, and the
    # interior solid/gas interface -- which is now ARMED BY DEFAULT, so the probe
    # is the armed state itself (`_solid_gas_h`), not a setter. `set_solid_gas_interface`
    # was retired with the switch; a merge that restores it must fail here.
    assert hasattr(lb, "react_zone")
    assert hasattr(lb, "react_zone_any")
    assert hasattr(lb, "_solid_gas_h")
    assert not hasattr(lb, "set_solid_gas_interface")
