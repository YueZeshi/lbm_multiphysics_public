"""Every 3D BC_MODEL must at least COMPILE and take a step.

CONTRIBUTING.md registers this leg in its own words, after the A36 finding: *"补一枚「每种
`BC_MODEL` 各步进 1 步」的编译冒烟腿（零物理判据，只保证可 trace），它同时会照亮
AA/ET/SLBM 的同类死角"* -- a compile smoke leg per BC_MODEL, with no physics criterion,
whose whole job is to make an unreachable path loud instead of silent.

WHY IT EXISTS, measured
`BC_MODEL.BOUZIDI` on 3D AB raised at **trace time**: the orchestrator
`apply_bouzidi_flow_face_3d` was defined with **13** parameters while its three call sites
(`_boundary.py` `_bouzidi_3d_face_{x,y,z}`) passed **16** -- the two `e19, w19` tables and
`bc_is_pressure_inlet` had been copied from the NEBB orchestrator next door.  So the model the
enum exposes could never be run, and nothing in the suite touched it: the 2D side has
`test_lbm2d_bouzidi_aa.py`, 3D had no per-model leg at all.

WHAT IT ASSERTS, and what it deliberately does not
Only: the model traces, two steps run, and the fields stay finite.  No physics -- a physical
bar for five models would have to be five different fixtures, which is how these legs stop
being cheap enough to keep.  A NaN here is a finding, not a tolerance question.

LANES, and the measured cost.  3D JIT is the cost, not the stepping.  The BOUZIDI legs stay in
the DEFAULT lane (~45 s each) because that model is the one that could not run at all -- a
regression that lets it die again should not wait for a `-m slow` run.  The per-model sweep is
`slow`, and it is a **velocity-inlet** sweep only: `pressure_inlet` reaches the same
`_nebb_pressure_inlet_3d` for every model, so it is covered once, in the default lane, rather
than doubling the sweep.

⚠ MEASURED COST OF THE FULL SWEEP,: a 5-model x 2-BC version (10 legs) was still
running after **40 minutes** with a single process at **1603 s CPU and 7.7 GB RSS**, and was
killed.  The trimmed 5-leg version below is the one kept.  If it grows again, the repository's
own rule applies -- *"门按模块分进程"* (one process per module) -- because the cost is
accumulated JIT state, not the two steps each leg takes.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("taichi")

import taichi as ti  # noqa: E402

from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NX = NY = NZ = 6
MODELS = ("NEE", "NEBB", "ES", "REGULARIZED", "BOUZIDI")


def _build(model: str, pressure_inlet: bool = False) -> LBM3DSolver:
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = LBM3DSolver(float(NX), float(NY), float(NZ), 1.0, 1.0, f"smoke_{model}",
                    isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    faces = [BC_FLOW.wall] * 6
    faces[0] = BC_FLOW.pressure_inlet if pressure_inlet else BC_FLOW.inlet
    faces[1] = BC_FLOW.outlet
    for f, bc in enumerate(faces):
        s.set_BC(f, bc)
    s.set_v_BC_value(0, [0.01, 0.0, 0.0])
    s.set_rho_BC_value(0, 1.0)
    s.set_rho_BC_value(1, 1.0)
    s.set_viscosity(0.02)
    s.boundary_condition_model = BC_MODEL[model]
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.init_kernel()
    return s


def _trace_and_step(model: str, pressure_inlet: bool) -> None:
    s = _build(model, pressure_inlet)
    for _ in range(2):
        s.step()
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    assert np.isfinite(rho).all(), f"{model}: rho went non-finite after 2 steps"
    assert np.isfinite(v).all(), f"{model}: velocity went non-finite after 2 steps"


def test_bouzidi_compiles_and_steps():
    """The model that could not run at all -- default lane, ~45 s."""
    _trace_and_step("BOUZIDI", pressure_inlet=False)


def test_bouzidi_pressure_inlet_compiles_and_steps():
    """The branch the 13-parameter signature had no slot for at all."""
    _trace_and_step("BOUZIDI", pressure_inlet=True)


@pytest.mark.slow
@pytest.mark.parametrize("model", MODELS)
def test_bc_model_compiles_and_steps(model):
    """Trace, step twice, stay finite -- on every model the enum exposes.

    Velocity inlet only; the `pressure_inlet` branch is model-independent and is covered in
    the default lane above (see the measured-cost note in the module docstring).
    """
    _trace_and_step(model, pressure_inlet=False)
