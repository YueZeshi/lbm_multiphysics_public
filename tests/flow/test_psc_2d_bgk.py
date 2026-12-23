"""PSC 2D BGK coupling: mass book, drag sign and particle response."""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, IBM_MODEL, STREAMING_MODEL


def _make(n=64, radius=6.0, mass=1000.0, vp=0.05, viscosity=0.05,
          collision=COLLISION_MODEL.BGK, streaming=STREAMING_MODEL.AB):
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    s = LBM2DSolver(X=float(n), Y=float(n), Z=1.0, dx=1.0, dt=1.0,
                    name="psc_2d_bgk", streaming_model=streaming,
                    collision_model=collision)
    s.set_viscosity(viscosity)
    s.enable_psc()
    s.psc.add_body([n / 2.0, n / 2.0], radius,
                   mass=mass, inertia=0.5 * mass * radius * radius)
    s.psc.enable_particle(0)
    s.psc.vel[0] = ti.Vector([vp, 0.0, 0.0])
    s.init_python()
    for b in range(4):
        s.set_BC(b, BC_FLOW.periodic)
    if streaming == STREAMING_MODEL.SLBM:
        s.slbm.init_slbm()
    s.rho.from_numpy(np.ones((n, n, 1), dtype=np.float32))
    s.v.from_numpy(np.zeros((n, n, 1, 3), dtype=np.float32))
    s.init_kernel()
    s.psc.initialise_b()
    return s


class TestPsc2DBgk:
    def test_solid_fraction_book(self):
        s = _make()
        b = s.psc.b.to_numpy()
        assert abs(b.sum() - np.pi * 36.0) < 1e-4 * np.pi * 36.0

    def test_mass_conserved_and_finite(self):
        s = _make()
        m0 = float(s.rho.to_numpy().sum())
        for _ in range(100):
            s.step()
        rho = s.rho.to_numpy()
        assert np.all(np.isfinite(rho)), "PSC run diverged"
        drift = abs(float(rho.sum()) - m0) / m0
        assert drift < 1e-5, f"mass drift {drift:.3e}"

    def test_drag_opposes_motion_and_slows_particle(self):
        s = _make()
        impulse = 0.0
        first_fx = None
        for _ in range(100):
            s.step()
            fx = float(s.psc.body_force(0)[0])
            if first_fx is None:
                first_fx = fx
            impulse += fx
        vp = float(s.psc.vel[0][0])
        assert first_fx < 0.0, f"first-step drag on a +x moving disc must be -x, got {first_fx}"
        assert impulse < 0.0, f"net impulse must oppose the motion, got {impulse}"
        assert vp < 0.05, f"particle did not slow down: vp={vp}"
        # The fluid next to the +x pole is dragged along.
        u = s.v.to_numpy()[38, 32, 0, 0]
        assert u > 0.0, f"fluid at the +x pole not dragged: u={u}"

    def test_psc_and_ibm_are_mutually_exclusive(self):
        ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
        s = LBM2DSolver(X=32.0, Y=32.0, Z=1.0, dx=1.0, dt=1.0, name="psc_excl")
        s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
        with pytest.raises(ValueError, match="cannot be enabled together"):
            s.enable_psc()

    def test_mrt_mass_conserved_finite_and_drag_sign(self):
        s = _make(collision=COLLISION_MODEL.MRT)
        m0 = float(s.rho.to_numpy().sum())
        for _ in range(100):
            s.step()
        rho = s.rho.to_numpy()
        assert np.all(np.isfinite(rho)), "PSC+MRT run diverged"
        drift = abs(float(rho.sum()) - m0) / m0
        assert drift < 1e-5, f"mass drift {drift:.3e}"
        assert float(s.psc.vel[0][0]) < 0.05, "MRT particle did not slow down"

    def test_slbm_mass_conserved_and_finite(self):
        for collision in (COLLISION_MODEL.BGK, COLLISION_MODEL.MRT):
            s = _make(collision=collision, streaming=STREAMING_MODEL.SLBM)
            m0 = float(s.rho.to_numpy().sum())
            for _ in range(60):
                s.step()
            rho = s.rho.to_numpy()
            assert np.all(np.isfinite(rho)), f"SLBM {collision.name} run diverged"
            drift = abs(float(rho.sum()) - m0) / m0
            assert drift < 1e-5, f"{collision.name} mass drift {drift:.3e}"
            assert float(s.psc.vel[0][0]) < 0.05, f"{collision.name} particle did not slow"
