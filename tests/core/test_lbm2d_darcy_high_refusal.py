"""Gate: ``darcy-high`` on LBM2D is refused loudly on BOTH config paths.

Why this gate exists
--------------------
``darcy-high`` is the implicit large-Darcy drag lane (3D-AB and ax only). LBM2D
has no such channel: its drag is the explicit Guo force with a one-step map
``m = 1 - beta`` (``beta = eps * nu_lu * coefDarcy_lu``). That explicit lane is
unconditionally stable only while ``beta < 1``; at ``beta = 180`` (the ax
production coefficient 6e10 on this tree's gasifier numbers) a 10-step run
already reaches ``Tmax = 8.0e5 K`` while exiting 0 (measured 2026-11-29,
``_tmp/dh2d_k2.log``). A silent fallback would therefore let a config that asked
for the stable lane run the unstable one with no message -- exactly the shape
R16 forbids.

What it pins
------------
* ``porousMedia.model: darcy-high`` raises on a solver without the channel,
  naming the solver class and the missing channel;
* the same raise fires with a chemistry section present: the refusal is a
  CAPABILITY check, decided before chemistry is loaded (runner order pinned
  here), so "darcy-high + chemistry" is refused for the same reason as
  darcy-high alone;
* ACCEPT leg (R16: a raise leg ships with an accept leg): a 3D-shaped stand-in
  that has the channel loads and selects ``PORO_MODEL.DARCY_HIGH``;
* ``initialCondition.solid.porousModel: darcy-high`` (app path) raises BEFORE
  the setter call when the attribute is missing, and still calls the setter on
  solvers that have it;
* the real classes agree: LBM2DSolver lacks the method, LBM3DSolver and
  LBM2DAxialSolver have it (class-level ``hasattr``, no solver construction).

Teeth
-----
``test_app_branch_scan_has_teeth`` deletes the ``hasattr`` guard from the source
text and requires the scan to go red; ``test_load_accept_leg_has_teeth`` runs
the accept stub through the same loader call, so an unconditional raise would
fail that leg.
"""
from __future__ import annotations

import ast
import logging
import pathlib

import pytest

from LBM.config._config_loader import load_porous_config
from LBM.util.flag import PORO_MODEL, STREAMING_MODEL

ROOT = pathlib.Path(__file__).resolve().parents[2]
APP_PY = ROOT / "src" / "LBM" / "app.py"
RUNNER_PY = ROOT / "src" / "LBM" / "run" / "runner.py"
LOGGER = logging.getLogger("lbm.test.darcy_high_refusal")


class _FieldStub:
    """Minimal stand-in for the Taichi ``coefDarcy`` field (shape + fill)."""

    def __init__(self, shape=(4,)) -> None:
        self.shape = shape
        self.value = None

    def fill(self, value) -> None:
        self.value = float(value)


class _Planar2DLike:
    """Stand-in with the LBM2D surface the porous loader touches (no Taichi)."""

    def __init__(self) -> None:
        self.streaming_model = STREAMING_MODEL.AB
        self.poro_model = PORO_MODEL.SPHERICAL
        self.coefDarcy = _FieldStub()
        self.coefForchheimer = None


class _Planar3DLike(_Planar2DLike):
    """Same surface plus the channel: the accept leg's fixture."""

    def set_poro_Darcy_high(self, s, coefDarcy) -> None:  # presence marker
        self.poro_model = PORO_MODEL.DARCY_HIGH


def _porous_cfg(model: str, darcy: float = 6.0e10, chemistry: bool = True) -> dict:
    cfg = {"porousMedia": {"model": model, "darcy": darcy}}
    if chemistry:
        # A chemistry section is what the 2D gasifier case carries; the loader
        # never reads it here, and that is the point of the leg below.
        cfg["module"] = {"chemistry": True}
        cfg["chemicalProperties"] = {"kinetics": "elementary", "species": ["wood"]}
    return cfg


def test_poro_media_darcy_high_needs_the_channel():
    with pytest.raises(ValueError) as excinfo:
        load_porous_config(
            _porous_cfg("darcy-high", chemistry=False), _Planar2DLike(), LOGGER
        )
    msg = str(excinfo.value)
    assert "darcy-high" in msg, msg
    assert "not implemented on" in msg, msg
    assert "_Planar2DLike" in msg, (
        "the refusal must name the solver class it refused on, otherwise the "
        f"operator cannot tell 2D from 3D: {msg}"
    )


def test_chemistry_presence_does_not_change_the_refusal():
    """Same message with and without a chemistry section (capability, not kinetics)."""
    messages = []
    for chemistry in (False, True):
        with pytest.raises(ValueError) as excinfo:
            load_porous_config(
                _porous_cfg("darcy-high", chemistry=chemistry),
                _Planar2DLike(),
                LOGGER,
            )
        messages.append(str(excinfo.value))
    assert messages[0] == messages[1], messages


def test_runner_loads_porous_before_chemistry():
    """Pin the stage order the 'chemistry changes nothing' claim rests on."""
    source = RUNNER_PY.read_text(encoding="utf-8")
    lines = source.splitlines()
    porous = [i for i, line in enumerate(lines)
              if line.strip().startswith("load_porous_config(")]
    chemical = [i for i, line in enumerate(lines)
                if line.strip().startswith("load_chemical_properties(")]
    assert porous, "load_porous_config is not called in runner.py -- scan read nothing"
    assert chemical, "load_chemical_properties is not called in runner.py -- scan read nothing"
    assert min(porous) < min(chemical), (
        "the porous model is now loaded AFTER chemistry; the refusal-order "
        "argument in this gate must be re-derived"
    )


def test_load_accept_leg_has_teeth():
    """A solver WITH the channel loads darcy-high and selects the model."""
    lb = _Planar3DLike()
    load_porous_config(_porous_cfg("darcy-high", darcy=6.0e10), lb, LOGGER)
    assert lb.poro_model == PORO_MODEL.DARCY_HIGH, lb.poro_model
    assert lb.coefDarcy.value == 6.0e10, lb.coefDarcy.value


def test_real_classes_agree_on_the_capability():
    from LBM.LBM2D import LBM2DSolver
    from LBM.LBM3D import LBM3DSolver
    from LBM.LBM_ax import LBM2DAxialSolver

    assert not hasattr(LBM2DSolver, "set_poro_Darcy_high"), (
        "LBM2D grew a darcy-high channel: the refusal guards below are now "
        "wrong and the 2D drag story (explicit m = 1 - beta only) needs rewrite"
    )
    assert hasattr(LBM3DSolver, "set_poro_Darcy_high")
    assert hasattr(LBM2DAxialSolver, "set_poro_Darcy_high")


def _darcy_high_branch(source: str) -> tuple[ast.If, bool]:
    """Return the ``porousModel == "darcy-high"`` branch and its guarded raise."""
    tree = ast.parse(source)
    func = next(
        (n for n in ast.walk(tree)
         if isinstance(n, ast.FunctionDef) and n.name == "_load_poro_solid"),
        None,
    )
    assert func is not None, "_load_poro_solid is gone -- the scan read nothing"
    for node in ast.walk(func):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)):
            continue
        left, right = test.left, test.comparators[0]
        if (isinstance(left, ast.Name) and left.id == "porousModel"
                and isinstance(right, ast.Constant)
                and right.value == "darcy-high"):
            return node, _raise_is_guarded(node)
    raise AssertionError(
        'the `porousModel == "darcy-high"` branch disappeared from _load_poro_solid'
    )


def _raise_is_guarded(branch: ast.If) -> bool:
    """True when the branch raises only under ``if not hasattr(lb, "set_...")``."""
    for node in ast.walk(branch):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)):
            continue
        call = test.operand
        if not isinstance(call, ast.Call):
            continue
        if not (isinstance(call.func, ast.Name) and call.func.id == "hasattr"):
            continue
        if len(call.args) != 2:
            continue
        obj, attr = call.args
        if (isinstance(obj, ast.Name) and obj.id == "lb"
                and isinstance(attr, ast.Constant)
                and attr.value == "set_poro_Darcy_high"):
            return any(isinstance(sub, ast.Raise) for sub in node.body)
    return False


def test_app_branch_refuses_only_when_the_channel_is_missing():
    source = APP_PY.read_text(encoding="utf-8")
    branch, guarded = _darcy_high_branch(source)
    assert guarded, (
        "the app-path raise is no longer guarded by "
        "`if not hasattr(lb, \"set_poro_Darcy_high\")` -- it would either fire on "
        "3D/ax (where the channel exists) or never fire on 2D"
    )
    calls = [n for n in ast.walk(branch)
             if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "set_poro_Darcy_high"]
    assert calls, "the accept side of the branch is gone: 3D/ax stopped arming the lane"
    text = ast.get_source_segment(source, branch) or ""
    assert "silently fall back" in text, (
        "the refusal must name the failure mode (silent fallback to plain darcy): "
        f"{text}"
    )


def test_app_branch_scan_has_teeth():
    """Mutation: deleting the hasattr guard must flip the scan red."""
    source = APP_PY.read_text(encoding="utf-8")
    needle = 'if not hasattr(lb, "set_poro_Darcy_high"):'
    assert needle in source, (
        "the guard text moved; update the mutation needle in this leg"
    )
    stripped = source.replace(needle, "if False:")
    assert stripped != source
    _, guarded = _darcy_high_branch(stripped)
    assert not guarded, "the scan cannot see the guard it is supposed to check"
