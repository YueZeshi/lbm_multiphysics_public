"""PSC 3D BGK coupling: volume book, drag sign, mass and finiteness."""

import numpy as np
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL


def _make(n=24, radius=4.0, mass=2000.0, vp=0.05, viscosity=0.05,
          collision=COLLISION_MODEL.BGK, streaming=STREAMING_MODEL.AB):
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    s = LBM3DSolver(X=float(n), Y=float(n), Z=float(n), dx=1.0, dt=1.0,
                    name="psc_3d_bgk", streaming_model=streaming,
                    collision_model=collision)
    s.set_viscosity(viscosity)
    s.enable_psc()
    s.psc.add_body([n / 2.0, n / 2.0, n / 2.0], radius,
                   mass=mass, inertia=0.4 * mass * radius * radius)
    s.psc.enable_particle(0)
    s.psc.vel[0] = ti.Vector([vp, 0.0, 0.0])
    s.init_python()
    for b in range(6):
        s.set_BC(b, BC_FLOW.periodic)
    s.rho.from_numpy(np.ones((n, n, n), dtype=np.float32))
    s.v.from_numpy(np.zeros((n, n, n, 3), dtype=np.float32))
    s.init_kernel()
    s.psc.initialise_b()
    return s


class TestPsc3DBgk:
    def test_volume_book(self):
        s = _make()
        b = s.psc.b.to_numpy()
        exact = 4.0 / 3.0 * np.pi * 4.0**3
        assert abs(b.sum() - exact) < 1e-3 * exact, f"volume {b.sum()} vs {exact}"

    def test_drag_sign_mass_and_finite(self):
        s = _make()
        m0 = float(s.rho.to_numpy().sum())
        first_fx = None
        for step in range(30):
            s.step()
            if step == 0:
                first_fx = float(s.psc.body_force(0)[0])
        assert first_fx < 0.0, f"first-step drag on +x sphere must be -x, got {first_fx}"
        assert float(s.psc.vel[0][0]) < 0.05, "sphere did not slow down"
        rho = s.rho.to_numpy()
        assert np.all(np.isfinite(rho)), "3D PSC run diverged"
        assert abs(float(rho.sum()) - m0) / m0 < 1e-5

    def test_mrt_mass_and_finite(self):
        s = _make(n=16, radius=3.0, mass=1000.0,
                  collision=COLLISION_MODEL.MRT)
        m0 = float(s.rho.to_numpy().sum())
        for _ in range(20):
            s.step()
        rho = s.rho.to_numpy()
        assert np.all(np.isfinite(rho)), "3D PSC+MRT run diverged"
        assert abs(float(rho.sum()) - m0) / m0 < 1e-5
        assert float(s.psc.vel[0][0]) < 0.05

    def test_slbm_mass_and_finite(self):
        s = _make(n=16, radius=3.0, mass=1000.0,
                  streaming=STREAMING_MODEL.SLBM)
        m0 = float(s.rho.to_numpy().sum())
        for _ in range(20):
            s.step()
        rho = s.rho.to_numpy()
        assert np.all(np.isfinite(rho)), "3D PSC+SLBM run diverged"
        assert abs(float(rho.sum()) - m0) / m0 < 1e-5
        assert float(s.psc.vel[0][0]) < 0.05
