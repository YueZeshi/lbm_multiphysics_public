"""NEBB corner ownership: y faces own a corner only when they are non-periodic.

The packed-bed corner fix (2026-12-21) stops the x-face sweep from stamping a
corner that the y-wall sweep also stamps.  That hand-over is only valid for a
NON-periodic y face: a periodic face is a flow-stencil no-op, so skipping the x
stamp there would leave the corner with no NEBB reconstruction at all.
"""

from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, BC_MODEL, STREAMING_MODEL

U = 0.01
NU = 3e-5


def _make(bc_y_periodic: bool, nx=40, ny=20, streaming=STREAMING_MODEL.AB):
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR, random_seed=42)
    s = LBM2DSolver(float(nx) * 2e-4, float(ny) * 2e-4, 1.0, 2e-4, 5e-5, "nebb_corner",
                    False, False, False, False, streaming_model=streaming)
    s.set_BC(0, BC_FLOW.inlet)
    s.set_BC(1, BC_FLOW.outlet)
    s.set_BC(2, BC_FLOW.periodic if bc_y_periodic else BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.periodic if bc_y_periodic else BC_FLOW.wall)
    s.set_v_BC_value(0, [U, 0.0, 0.0])
    s.set_rho_BC_value(1, 1.0)
    s.set_viscosity(NU)
    s.boundary_condition_model = BC_MODEL.NEBB
    s.init_simulation()
    return s, nx, ny


class TestNebbCornerOwnership:
    def test_source_hands_over_only_nonperiodic_y(self):
        path = Path("src/LBM/LBM2D/_boundary.py")
        src = path.read_text(encoding="utf-8")
        for name, stop in (
            ("def boundary_condition_nebb(", "def _nebb_aa_face("),
            ("def boundary_condition_nebb_aa(", "def _bouzidi_face("),
        ):
            start = src.index(name)
            body = src[start:src.index(stop, start)]
            assert "if ti.static(self.bc[2] != BC_FLOW.periodic):" in body, name
            assert "if ti.static(self.bc[3] != BC_FLOW.periodic):" in body, name

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
    def test_wall_corner_density_stays_bounded(self, streaming):
        s, nx, ny = _make(bc_y_periodic=False, streaming=streaming)
        samples = []
        for _ in range(1500):
            s.step()
        rho = s.rho.to_numpy()[..., 0]
        assert np.all(np.isfinite(rho)), "NEBB inlet/wall corner diverged"
        # The AA corner is a period-2 limit cycle: a single-step value can peak
        # above 1.01 transiently.  Average the last 500 steps instead -- the
        # pre-fix double-stamp leaves a PERSISTENT ~1.7 % offset, which the
        # mean still catches, while the parity oscillation averages out.
        for _ in range(1000):
            s.step()
            if _ % 10 == 0:
                rho = s.rho.to_numpy()[..., 0]
                samples.append(max(float(rho[0, 0]), float(rho[0, ny - 1])))
        corner = float(np.mean(samples))
        assert corner < 1.005, f"{streaming.name}: corner density mean {corner:.4f}"

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
    def test_periodic_y_corner_is_finite_and_stamped(self, streaming):
        s, nx, ny = _make(bc_y_periodic=True, streaming=streaming)
        for _ in range(300):
            s.step()
        v = s.v.to_numpy()[..., 0, :]
        assert np.all(np.isfinite(v)), f"{streaming.name}: inlet/periodic-y corner diverged"
        mid = float(v[0, ny // 2, 0])
        for j in (0, ny - 1):
            corner = float(v[0, j, 0])
            assert abs(corner - mid) < 0.1 * abs(mid), (
                f"{streaming.name}: inlet corner j={j} not consistent with the inlet row: "
                f"{corner:.5f} vs {mid:.5f}")
