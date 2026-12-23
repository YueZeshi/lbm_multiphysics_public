"""3D IBM guard — wiring canary + physical drag band (2D parity of test_ibm_cylinder_guard).

Fast lane: the no-slip smoke (stationary sphere of markers) must stay finite
with bounded slip — catches any future force-convention breakage of the kind
that silently killed 2D IBM for two months (8b2f0fb4, see
 §0).

Slow lane: steady sphere drag at Re=20 (D=10, 16.7% blockage) pinned to the
measured coarse-resolution band [4.4, 5.4]. This is a REGRESSION canary at
fixed resolution, NOT a literature-accuracy claim: at D=10 the φ4 diffuse
interface + unresolved boundary layer read ~+90% over unconfined
Clift-Grace-Weber (2.58), the same family behavior as the 2D cylinder at the
same D (+77%); the convergence study (D=16 → 4.43, first-order downward) and
the full attribution live in
. A force-convention
breakage moves this number wildly (×0.13 or NaN), which is what the guard
exists to catch.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, IBM_MODEL, STREAMING_MODEL


def _sphere_markers(cx, cy, cz, radius, n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.column_stack([cx + radius * np.sin(phi) * np.cos(theta),
                            cy + radius * np.sin(phi) * np.sin(theta),
                            cz + radius * np.cos(phi)]).astype(np.float32)


def _make_smoke():
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    nx, ny, nz = 64, 40, 40
    U0 = 0.05
    s = LBM3DSolver(X=float(nx), Y=float(ny), Z=float(nz), dx=1.0, dt=1.0,
                    name="ibm3d_guard_smoke", streaming_model=STREAMING_MODEL.AB)
    s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    s.set_viscosity(0.02)
    s.ibm.update_guo_factor()
    s.init_python()
    s.set_BC(0, BC_FLOW.inlet)
    s.v_BC[0] = ti.Vector([U0, 0.0, 0.0])
    s.set_BC(1, BC_FLOW.outlet_pressure)
    s.rho_BC[1] = 1.0
    for f in (2, 3, 4, 5):
        s.set_BC(f, BC_FLOW.wall)
    v_init = np.zeros((nx, ny, nz, 3), dtype=np.float32)
    v_init[..., 0] = U0
    s.v.from_numpy(v_init)
    s.rho.from_numpy(np.ones((nx, ny, nz), dtype=np.float32))
    pos = _sphere_markers(20.0, ny / 2, nz / 2, 4.0, 200)
    s.ibm.set_markers(pos, np.zeros_like(pos))
    s.init_kernel()
    return s, pos, U0


class TestIbm3DSmoke:
    def test_no_slip_bulk_and_finite(self):
        s, pos, U0 = _make_smoke()
        for _ in range(1500):
            s.step()
        v = s.v.to_numpy()
        assert np.all(np.isfinite(v)), "3D IBM smoke diverged"
        slips = [float(abs(v[int(px), int(py), int(pz), 0])) / U0 for px, py, pz in pos]
        med, mx = float(np.median(slips)), float(np.max(slips))
        # Bulk no-slip is the coupling-quality contract. The per-marker
        # distribution is heterogeneous (a few markers hold ~0.6-0.8 slip
        # while the median sits at ~0.08 — 3D normalized-coupling self
        # response is 0.125, half the 2D value; marker-density dependence is
        # a registered IBM follow-up,  §2).
        assert med < 0.2, f"3D marker MEDIAN slip {med:.4f} too high"
        assert mx < 1.0, f"3D marker max slip {mx:.4f} >= free stream (coupling dead)"

    def test_aa_streaming_rejects(self):
        ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
        s = LBM3DSolver(X=16.0, Y=16.0, Z=16.0, dx=1.0, dt=1.0,
                        name="ibm3d_guard_aa", streaming_model=STREAMING_MODEL.AA)
        with pytest.raises(NotImplementedError):
            s.enable_ibm(IBM_MODEL.DIRECT_FORCING)


@pytest.mark.slow
class TestIbm3DSphereDrag:
    def test_re20_drag_in_physical_band(self):
        ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
        nx, ny, nz = 120, 60, 60
        D, U0, Re = 10.0, 0.05, 20
        nu = U0 * D / Re
        s = LBM3DSolver(X=float(nx), Y=float(ny), Z=float(nz), dx=1.0, dt=1.0,
                        name="ibm3d_guard_sphere", streaming_model=STREAMING_MODEL.AB)
        s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
        s.set_viscosity(nu)
        s.ibm.update_guo_factor()
        W = float(s.ibm.guo_factor[None])
        s.init_python()
        s.set_BC(0, BC_FLOW.inlet)
        s.v_BC[0] = ti.Vector([U0, 0.0, 0.0])
        s.set_BC(1, BC_FLOW.outlet_pressure)
        s.rho_BC[1] = 1.0
        for f in (2, 3, 4, 5):
            s.set_BC(f, BC_FLOW.wall)
        v_init = np.zeros((nx, ny, nz, 3), dtype=np.float32)
        v_init[..., 0] = U0
        s.v.from_numpy(v_init)
        s.rho.from_numpy(np.ones((nx, ny, nz), dtype=np.float32))
        pos = _sphere_markers(15.0, ny / 2, nz / 2, D / 2, 320)
        s.ibm.set_markers(pos, np.zeros_like(pos))
        s.init_kernel()

        for _ in range(8000):
            s.step()
        denom = 0.5 * U0 * U0 * np.pi * D * D / 4
        cds = []
        for _ in range(4000):
            s.step()
            fx = float(np.sum(s.ibm.f_ibm.to_numpy()[..., 0]))
            cds.append(-fx * W / denom)
        cd = float(np.mean(cds))
        # Regression canary at fixed coarse resolution (D=10, 16.7% blockage):
        # measured 4.906±0.005 (gather) / 4.906 (scatter). Literature-accuracy
        # claims need D≥40 — see  §2/§4.
        assert 4.4 < cd < 5.4, f"3D sphere Re=20 CD={cd:.3f} outside [4.4, 5.4]"
