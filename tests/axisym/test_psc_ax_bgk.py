"""PSC ax BGK coupling: ring-volume book, drag sign, mass and finiteness."""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL


def _make(nr=24, nz=40, radius=4.0, mass=1000.0, vp=0.05, nu=0.05,
          collision=COLLISION_MODEL.BGK, streaming=STREAMING_MODEL.AB):
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         streaming_model=streaming,
                         collision_model=collision)
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.enable_psc()
    s.psc.add_body([0.0, nz / 2.0], radius,
                   mass=mass, inertia=0.4 * mass * radius * radius)
    s.psc.enable_particle(0)
    s.psc.vel[0] = ti.Vector([0.0, vp, 0.0])
    if streaming == STREAMING_MODEL.SLBM:
        s.set_rho_unity()
    else:
        s.flow.init_flow_strict()
    s.psc.initialise_b()
    return s


class TestPscAxBgk:
    def test_ring_volume_book(self):
        s = _make()
        b = s.psc.b.to_numpy()
        r = s.r_field.to_numpy() / s.dx
        # Row i covers [i, i+1] radially, so its ring volume is 2*pi*r_face with
        # r_face = (i+0.5)*dx = r_field (unit dz).
        vol = 2.0 * np.pi * r
        exact = 4.0 / 3.0 * np.pi * 4.0**3
        total = float(np.sum(b * vol[:, None]))
        assert abs(total - exact) < 1e-3 * exact, f"ax volume {total} vs {exact}"

    def test_drag_sign_mass_and_finite(self):
        s = _make()
        ring = 2.0 * np.pi * s.r_field.to_numpy()
        m0 = float(np.sum(ring[:, None] * s.rho.to_numpy()))
        first_fz = None
        for step in range(50):
            s.step()
            if step == 0:
                first_fz = float(s.psc.body_force(0)[1])
        assert first_fz < 0.0, f"first-step drag on +z sphere must be -z, got {first_fz}"
        assert float(s.psc.vel[0][1]) < 0.05, "ax sphere did not slow down"
        rho = s.rho.to_numpy()
        assert np.all(np.isfinite(rho)), "ax PSC run diverged"
        m1 = float(np.sum(ring[:, None] * rho))
        assert abs(m1 - m0) / m0 < 1e-5, f"mass drift {abs(m1 - m0) / m0:.3e}"

    def test_mrt_mass_and_finite(self):
        s = _make(collision=COLLISION_MODEL.MRT)
        ring = 2.0 * np.pi * s.r_field.to_numpy()
        m0 = float(np.sum(ring[:, None] * s.rho.to_numpy()))
        for _ in range(30):
            s.step()
        rho = s.rho.to_numpy()
        assert np.all(np.isfinite(rho)), "ax PSC+MRT run diverged"
        m1 = float(np.sum(ring[:, None] * rho))
        assert abs(m1 - m0) / m0 < 1e-5
        assert float(s.psc.vel[0][1]) < 0.05

    def test_slbm_finite_and_particle_response(self):
        # ax SLBM has an in-kernel tau floor: nu_lu must be >= 0.18333.
        s = _make(streaming=STREAMING_MODEL.SLBM, nu=0.2)
        for _ in range(20):
            s.step()
        rho = s.rho.to_numpy()
        assert np.all(np.isfinite(rho)), "ax PSC+SLBM run diverged"
        assert float(s.psc.vel[0][1]) < 0.05, "ax SLBM particle did not slow down"
