"""Fast-mode smoke: 2D AA/ET + NEE + wall must run without crashing.

Regression guard for 29237b229: that fold added
``_sync_macro_faces(self._buf_f)`` to the AA/ET NEE boundary functions, but
``_buf_f`` exists only for AB, so these two format/BC combos crashed at Taichi
trace time with ``AttributeError: _buf_f``. It shipped because the only 2D
ET+NEE+wall gate is slow-only and the structural gate asserted the wrong
invariant. This test is deliberately cheap (16x8, 3 steps, fast marker) so the
fast suite exercises the real call path, not just its AST.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL


@pytest.mark.parametrize("stream", [STREAMING_MODEL.AA, STREAMING_MODEL.ET],
                         ids=lambda s: s.name)
def test_aae_nee_wall_runs_finite(stream):
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    nx, ny, dx, dt = 16, 8, 1.0, 1.0
    s = LBM2DSolver(
        nx * dx, ny * dx, 1, dx, dt, f"aae_nee_smoke_{stream.name}",
        False, False, False, False,
        streaming_model=stream, collision_model=COLLISION_MODEL.BGK,
    )
    s.boundary_condition_model = BC_MODEL.NEE
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.ext_f[None] = ti.Vector([1e-4, 0.0, 0.0])
    s.set_viscosity(0.01)
    s.init_simulation()
    for _ in range(3):
        s.step()
    ti.sync()
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    assert np.all(np.isfinite(rho)), f"{stream.name}: NaN/Inf in rho"
    assert np.all(np.isfinite(v)), f"{stream.name}: NaN/Inf in v"
