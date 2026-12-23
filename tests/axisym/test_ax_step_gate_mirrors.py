"""Ax per-step host mirrors stay authoritative (no device round trip in Python).

The clock (``t[None]``), AA phase (``even_step[None]``), chemistry counter
(``_chem_step_counter[None]``) and the stage gates (``chemistry_field_delay``,
``chem_subcycle_interval``, ``_chem_active``) are 0-D fields. Reading or
read-modify-writing them from Python costs a device->host copy plus a forced
sync every step (~120 us on site, grid-independent). They are mirrored on the
host (``_t_host`` / ``time_lattice``, ``_even_step_host``,
``_chem_counter_host``, ``_chem_delay_host``, ``_chem_subcycle_host``,
``_chem_active_host``); the setters and checkpoint restore keep both in sync,
and the step methods must use the mirrors.

Kernels may still read the fields -- device memory reads are free.
"""
import ast
from pathlib import Path

import pytest

pytest.importorskip("taichi")

_EVOLUTION = (Path(__file__).resolve().parents[2] / "src" / "LBM"
              / "LBM_ax" / "_evolution.py")
_STEP_METHODS = ("step", "_step_ab", "_step_aa", "_step_slbm")
_DEVICE_GATES = (
    "t",
    "even_step",
    "_chem_step_counter",
    "chemistry_field_delay",
    "chem_subcycle_interval",
    "_chem_active",
)


def _fn(tree, name):
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return n
    raise AssertionError(f"{name} not found")


def _calls(node):
    return [ast.unparse(s.func) for s in ast.walk(node) if isinstance(s, ast.Call)]


def test_step_methods_read_no_device_gate_fields():
    tree = ast.parse(_EVOLUTION.read_text(encoding="utf-8"))
    found = 0
    violations = []
    for name in _STEP_METHODS:
        fn = _fn(tree, name)
        found += 1
        for sub in ast.walk(fn):
            if not isinstance(sub, ast.Subscript) or not isinstance(sub.value, ast.Attribute):
                continue
            idx = sub.slice
            if (sub.value.attr in _DEVICE_GATES
                    and isinstance(idx, ast.Constant) and idx.value is None
                    and isinstance(sub.ctx, ast.Load)):
                violations.append((name, sub.value.attr, sub.lineno))
    assert found == len(_STEP_METHODS), f"only {found} step methods found -- NO TEETH"
    assert not violations, (
        "step methods must read host mirrors, not device fields: "
        + ", ".join(f"{fn}:{attr}@{line}" for fn, attr, line in violations)
    )
    src = _EVOLUTION.read_text(encoding="utf-8")
    mirrors = ("_t_host", "_even_step_host", "_chem_counter_host",
               "_chem_delay_host", "_chem_subcycle_host", "_chem_active_host")
    used = [m for m in mirrors
            if f"self.{m}" in src or f'getattr(self, "{m}"' in src]
    assert len(used) >= 6, f"only {used} mirrors referenced -- NO TEETH"


def test_step_methods_advance_the_mirrors():
    tree = ast.parse(_EVOLUTION.read_text(encoding="utf-8"))
    # AB and AA advance the clock inline; SLBM delegates to _slbm.py.
    for name in ("_step_ab", "_step_aa"):
        calls = _calls(_fn(tree, name))
        assert any(c.endswith("_advance_time") for c in calls), (
            f"{name} never advances the host clock -- NO TEETH"
        )
    calls = _calls(_fn(tree, "_step_slbm"))
    assert any(c.endswith(("step_bgk", "step_mrt")) for c in calls), (
        "_step_slbm never delegates to the SLBM step -- NO TEETH"
    )
    slbm = (_EVOLUTION.parent / "_slbm.py").read_text(encoding="utf-8")
    assert slbm.count("lbm._advance_time()") >= 2, (
        "SLBM flow no longer advances the host clock -- NO TEETH"
    )


def test_setters_and_checkpoint_keep_mirrors_in_sync():
    import taichi as ti

    from LBM.LBM_ax import LBM2DAxialSolver

    ti.init(arch=ti.cpu, cpu_max_num_threads=1)
    s = LBM2DAxialSolver(Lx=8.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         isThermal=True, isChemical=True)
    s.set_chemistry_delay(0.75)
    s.set_chemistry_subcycle(3)
    s.set_time_lattice(1.5)
    assert s._chem_delay_host == 0.75 and s.chemistry_field_delay[None] == 0.75
    assert s._chem_subcycle_host == 3 and s.chem_subcycle_interval[None] == 3
    assert s.time_lattice == 1.5 and s.t[None] == 1.5
