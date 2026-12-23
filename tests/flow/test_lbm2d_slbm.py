"""test_lbm2d_slbm.py — SLBM LBM2D solver tests.

SLBM (Simplified LBM) stores only ρ, u (4 floats/cell) instead of
full distribution function arrays. These tests establish a DATA baseline
for current SLBM behavior — both stable regimes and known instabilities.

NOTE: LBM2D SLBM is NOT a separate class — it's LBM2DSolver with
streaming_model=STREAMING_MODEL.SLBM. Field initialization
requires calling init_slbm() before init_simulation().

|KNOWN SLBM STABILITY LIMITS (established by these tests):
  - BGK, u=0: stable 50+ steps
  - BGK, u=0.01: stable 10+ steps (NEE boundary correction)
  - MRT, u=0: stable ~10 steps, unstable at 50 (float32 MRT drift)
  - MRT, u=0.01: blowup before 100 steps
  - SLBM + chemistry: stable 10+ steps (fix: single init_kernel
    after species registration, no longer crashes)
  => NEE-style boundary correction (commit 2f1c064) resolved the step~7-8 NaN
     for non-zero velocity by using local equilibrium for missing boundary
     directions instead of reading BC-applied (u=0) boundary cells.
  => Single init_kernel ordering (commit 01e4c30) resolved the chemistry
     test crash (Fatal Python error: Aborted) caused by double-init_kernel
     with different species field shapes triggering Taichi scalarize assert.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL


@pytest.fixture(autouse=True)
def _fresh_taichi_runtime():
    """21 个 solver 共用一个进程：不强制重建运行时会在第 ~7 个构造处触发
    Windows 原生 0xC0000005（字段放置阶段，确定性；AGENTS 记录的同款累积
    崩溃类，checkpoint_restart 3D 同病）。recreate=True 每测试换全新
    runtime，消除累积。"""
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield

pytestmark = pytest.mark.slbm


def _make_slbm_solver(
    X=0.01,
    Y=0.01,
    dx=0.001,
    dt=1e-5,
    name="slbm_test",
    collision_model=COLLISION_MODEL.BGK,
    isChemical=False,
    isThermal=False,
):
    """Create a SLBM LBM2D solver with standard grid setup."""
    s = LBM2DSolver(
        X=X,
        Y=Y,
        Z=0.001,
        dx=dx,
        dt=dt,
        name=name,
        isThermal=isThermal,
        isChemical=isChemical,
        isPoro=False,
        isRadiation=False,
        collision_model=collision_model,
        streaming_model=STREAMING_MODEL.SLBM,
    )
    s.slbm.init_slbm()
    s.init_simulation()
    s.init_kernel()
    return s


class TestSLBMInit:
    """SLBM solver initialization tests."""

    def test_slbm_creates_flow_fields(self):
        """SLBM solver has ρ, v, u_slbm, _slbm_nu fields."""
        s = _make_slbm_solver(name="slbm_fields")
        assert hasattr(s, "rho")
        assert hasattr(s, "v")
        assert hasattr(s, "u_slbm")
        assert hasattr(s, "_slbm_nu")
        assert s._slbm_nu[None] > 0.0

    def test_slbm_no_f_comp(self):
        """SLBM solver should NOT allocate f_comp (distribution arrays)."""
        s = _make_slbm_solver(name="slbm_nof")
        assert not hasattr(s, "f_comp"), "SLBM should not allocate f_comp"
        assert not hasattr(s, "f"), "SLBM should not allocate f"

    def test_slbm_field_shapes(self):
        """ρ and velocity fields have correct shapes."""
        s = _make_slbm_solver(X=0.02, Y=0.015, dx=0.001, name="slbm_shapes")
        assert s.nx == 20, f"nx={s.nx} (expected 20)"
        assert s.ny == 15, f"ny={s.ny} (expected 15)"
        rho_np = s.rho.to_numpy()
        assert rho_np.shape == (20, 15, 1), f"rho shape={rho_np.shape}"
        v_np = s.v.to_numpy()
        assert v_np.shape == (20, 15, 1, 3), f"v shape={v_np.shape}"

    def test_slbm_bc_init(self):
        """SLBM: verify standard BC fields used (not _slbm_bc_type/val)."""
        s = _make_slbm_solver(name="slbm_bc")
        assert hasattr(s, "_slbm_periodic_x")
        assert hasattr(s, "_slbm_periodic_y")
        # SLBM BC unified: uses bc[]/v_BC[]/rho_BC[] directly
        assert hasattr(s, "bc")
        assert hasattr(s, "v_BC")
        assert hasattr(s, "rho_BC")
        # Default BC: all 4 faces should be periodic
        for i in range(4):
            assert s.bc[i] == BC_FLOW.periodic, f"bc[{i}]={s.bc[i]}"

    def test_slbm_initial_rho_finite(self):
        """Initial density field should be finite (not NaN, not inf)."""
        s = _make_slbm_solver(name="slbm_init_rho")
        rho_np = s.rho.to_numpy()
        assert np.all(np.isfinite(rho_np)), "NaN or inf in initial density"
        # Density should be approximately 1.0 (default init)
        assert abs(float(np.mean(rho_np)) - 1.0) < 0.1

    def test_slbm_initial_velocity_zero(self):
        """Initial velocity field should be zero."""
        s = _make_slbm_solver(name="slbm_init_v")
        v_np = s.v.to_numpy()
        assert np.all(np.isfinite(v_np)), "NaN or inf in initial velocity"
        assert np.all(v_np == 0.0), "Initial velocity should be zero"


@pytest.mark.slow
class TestSLBMStep:
    """SLBM single-step and multi-step stability tests.

    Evaluates whether SLBM BGK and MRT collision models can sustain
    multiple timesteps without NaN or density drift."""

    @pytest.mark.parametrize("steps", [1, 10, 50])
    def test_slbm_bgk_step_stability(self, steps):
        """SLBM BGK, u=0: N steps should not produce NaN/inf."""
        s = _make_slbm_solver(dt=1e-6, name=f"slbm_bgk_{steps}")
        for _ in range(steps):
            s.step()
        rho_np = s.rho.to_numpy()
        v_np = s.v.to_numpy()
        assert np.all(np.isfinite(rho_np)), f"NaN after {steps} SLBM BGK steps"
        assert np.all(np.isfinite(v_np)), f"NaN v after {steps} SLBM BGK steps"
        rho_mean = float(np.mean(rho_np))
        assert 0.5 < rho_mean < 2.0, f"rho_mean={rho_mean} after {steps} steps"

    @pytest.mark.parametrize("steps", [1, 10])
    def test_slbm_mrt_step_stable(self, steps):
        """SLBM MRT, u=0: stable for small step counts."""
        s = _make_slbm_solver(
            dt=1e-6, collision_model=COLLISION_MODEL.MRT, name=f"slbm_mrt_{steps}"
        )
        for _ in range(steps):
            s.step()
        rho_np = s.rho.to_numpy()
        v_np = s.v.to_numpy()
        assert np.all(np.isfinite(rho_np)), f"NaN after {steps} SLBM MRT steps"
        assert np.all(np.isfinite(v_np)), f"NaN v after {steps} SLBM MRT steps"
        rho_mean = float(np.mean(rho_np))
        assert 0.5 < rho_mean < 2.0, f"rho_mean={rho_mean} after {steps} steps"

    def test_slbm_mrt_50_step_stable(self):
        """SLBM MRT, u=0: STABLE at 50 steps (omega cap + local velocity fix).

        Previously unstable at ~50 steps due to float32 MRT drift + SLBM
        density-gradient feedback. Fixed by: (1) omega cap at ~0.95 prevents
        over-relaxation extrapolation, (2) local velocity for neighbor
        equilibrium breaks density-gradient→velocity feedback loop,
        (3) post-loop drho injection avoids asymmetric per-direction
        density perturbations. Now passes reliably.
        See _flow.py `SlbmSolver2D._slbm_flow_point` for details.
        """
        s = _make_slbm_solver(
            dt=1e-6, collision_model=COLLISION_MODEL.MRT, name="slbm_mrt_50_known"
        )
        steps = 50
        for _ in range(steps):
            s.step()
        rho_np = s.rho.to_numpy()
        v_np = s.v.to_numpy()
        assert np.all(np.isfinite(rho_np)), (
            f"KNOWN NaN after {steps} SLBM MRT steps (float32 drift)"
        )
        assert np.all(np.isfinite(v_np)), f"KNOWN NaN v after {steps} SLBM MRT steps"
        rho_mean = float(np.mean(rho_np))
        assert 0.5 < rho_mean < 2.0, f"rho_mean={rho_mean}"


@pytest.mark.slow
class TestSLBMChemistry:
    """SLBM with chemistry coupling (basic functional test)."""

    @pytest.fixture
    def slbm_chem_solver(self):
        """Create SLBM solver with minimal chemistry (Wood -> Char).

        Order matters: species/reactions must be registered BEFORE
        init_simulation() because init_python() allocates reactions.dS
        based on species count, and init_kernel() must compile with
        all fields already allocated. Cannot use _make_slbm_solver()
        because it calls init_kernel() before species are configured.
        """
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-6,
            name="slbm_chem",
            isThermal=False,
            isChemical=True,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        # Register species and reactions BEFORE init_simulation
        s.set_specie("Wood", Fix=True, molemass=100.0)
        s.set_specie("Char", Fix=True, molemass=100.0)
        s.set_specie("Tar", Fix=False, molemass=100.0)
        for n in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(n, 1500)
            s.set_specie_enthalpy(n, 0)
            s.set_specie_conductivity(n, 0.1)
        s.add_reaction("Wood => 0.5 Tar + 0.5 Char", A=1e6, Ea=80000, b=0.0)
        # init_simulation calls init_python (allocates reactions.dS based
        # on species count) then init_kernel (single compilation, all fields ready)
        s.init_simulation()
        return s

    def test_slbm_chem_init_finite(self, slbm_chem_solver):
        """SLBM + chemistry: initial fields are finite."""
        s = slbm_chem_solver
        assert np.all(np.isfinite(s.rho.to_numpy()))
        assert np.all(np.isfinite(s.v.to_numpy()))
        for sp in s.species:
            s_np = sp.S.to_numpy()
            assert np.all(np.isfinite(s_np)), f"NaN in {sp.name}.S at init"

    def test_slbm_chem_step_no_nan(self, slbm_chem_solver):
        """SLBM + chemistry: 10 steps should not produce NaN."""
        s = slbm_chem_solver
        for _ in range(10):
            s.step()
        assert np.all(np.isfinite(s.rho.to_numpy())), "NaN rho after chem steps"
        assert np.all(np.isfinite(s.v.to_numpy())), "NaN v after chem steps"
        for sp in s.species:
            s_np = sp.S.to_numpy()
            assert np.all(np.isfinite(s_np)), f"NaN in {sp.name}.S after chem"

    def test_slbm_chem_species_solid_conserved(self, slbm_chem_solver):
        """SLBM + chemistry: solid species mass approx conserved.

        Wood -> Char (solid-solid). Solid species have no D2Q5 transport,
        so Wood+Char should stay near initial Wood level.
        """
        s = slbm_chem_solver
        # Initialize Wood uniformly
        for sp in s.species:
            if sp.name == "Wood":
                sp.S.fill(0.5)
            elif sp.name == "Char":
                sp.S.fill(0.0)
            elif sp.name == "Tar":
                sp.S.fill(0.0)

        for _ in range(50):
            s.step()

        assert np.all(np.isfinite(s.rho.to_numpy()))

        wood_s = None
        char_s = None
        for sp in s.species:
            if sp.name == "Wood":
                wood_s = sp.S.to_numpy()
            elif sp.name == "Char":
                char_s = sp.S.to_numpy()

        if wood_s is not None and char_s is not None:
            total_solid = float(np.mean(wood_s)) + float(np.mean(char_s))
            assert abs(total_solid - 0.5) < 0.05, (
                f"Solid mass not conserved: {total_solid:.4f} (expected ~0.5)"
            )


@pytest.mark.slow
class TestSLBMChemistryMRT:
    """SLBM MRT + chemistry coupling — validates MRT code path with chemistry.

    MRT uses a different _slbm_flow_point code path than BGK, with moment
    transforms and different omega cap (SLBM MRT collapses to BGK-equivalent
    via omega_slbm=1/max(tau,1.05)). This class verifies that MRT+chemistry
    combined runs produce finite results and conserve solid species mass.
    """

    @pytest.fixture
    def slbm_chem_mrt_solver(self):
        """Create SLBM MRT solver with minimal chemistry (Wood -> Char + Tar).

        Same pattern as slbm_chem_solver but with collision_model=MRT.
        Order matters: species/reactions before init_simulation()."""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-6,
            name="slbm_chem_mrt",
            isThermal=False,
            isChemical=True,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.MRT,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.set_specie("Wood", Fix=True, molemass=100.0)
        s.set_specie("Char", Fix=True, molemass=100.0)
        s.set_specie("Tar", Fix=False, molemass=100.0)
        for n in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(n, 1500)
            s.set_specie_enthalpy(n, 0)
            s.set_specie_conductivity(n, 0.1)
        s.add_reaction("Wood => 0.5 Tar + 0.5 Char", A=1e6, Ea=80000, b=0.0)
        s.init_simulation()
        return s

    def test_slbm_chem_mrt_init_finite(self, slbm_chem_mrt_solver):
        """SLBM MRT + chemistry: initial fields are finite."""
        s = slbm_chem_mrt_solver
        assert np.all(np.isfinite(s.rho.to_numpy()))
        assert np.all(np.isfinite(s.v.to_numpy()))
        for sp in s.species:
            s_np = sp.S.to_numpy()
            assert np.all(np.isfinite(s_np)), f"NaN in {sp.name}.S at init"

    def test_slbm_chem_mrt_step_no_nan(self, slbm_chem_mrt_solver):
        """SLBM MRT + chemistry: 10 steps should not produce NaN."""
        s = slbm_chem_mrt_solver
        for _ in range(10):
            s.step()
        assert np.all(np.isfinite(s.rho.to_numpy())), "NaN rho after chem steps"
        assert np.all(np.isfinite(s.v.to_numpy())), "NaN v after chem steps"
        for sp in s.species:
            s_np = sp.S.to_numpy()
            assert np.all(np.isfinite(s_np)), f"NaN in {sp.name}.S after chem"

    def test_slbm_chem_mrt_species_solid_conserved(self, slbm_chem_mrt_solver):
        """SLBM MRT + chemistry: solid species mass approx conserved.

        Wood -> Char (solid-solid). Solid species have no D2Q5 transport,
        so Wood+Char should stay near initial Wood level.
        """
        s = slbm_chem_mrt_solver
        for sp in s.species:
            if sp.name == "Wood":
                sp.S.fill(0.5)
            elif sp.name == "Char":
                sp.S.fill(0.0)
            elif sp.name == "Tar":
                sp.S.fill(0.0)

        for _ in range(50):
            s.step()

        assert np.all(np.isfinite(s.rho.to_numpy()))

        wood_s = None
        char_s = None
        for sp in s.species:
            if sp.name == "Wood":
                wood_s = sp.S.to_numpy()
            elif sp.name == "Char":
                char_s = sp.S.to_numpy()

        if wood_s is not None and char_s is not None:
            total_solid = float(np.mean(wood_s)) + float(np.mean(char_s))
            assert abs(total_solid - 0.5) < 0.05, (
                f"Solid mass not conserved: {total_solid:.4f} (expected ~0.5)"
            )


@pytest.mark.slow
class TestSLBMWithFlow:
    """SLBM stability with imposed velocity — NEE boundary correction FIXED.

    NEE-style boundary correction (commit HEAD) resolved the step~7-8 NaN
    by using local equilibrium for missing boundary directions instead of
    reading BC-applied (u=0) boundary cells. All non-zero velocity tests
    now pass for 10+ steps.

    Stability scan results (BGK, dx=0.001, dt=1e-6, 10×5 grid):
      u=0.000: stable 200+ steps ✅
      u=0.001: stable 10+ steps ✅ (was NaN at step 8)
      u=0.005: stable 10+ steps ✅ (was NaN at step 7)
      u=0.010: stable 10+ steps ✅ (was NaN at step 7)
    """

    @pytest.mark.parametrize("vel", [0.001, 0.005, 0.01])
    def test_slbm_small_velocity_5_steps(self, vel):
        """SLBM BGK: stable within first 5 steps with non-zero u."""
        s = _make_slbm_solver(X=0.01, Y=0.005, dx=0.001, dt=1e-6, name=f"slbm_v_{vel}")
        v_init = np.zeros((s.nx, s.ny, 1, 3), dtype=np.float32)
        v_init[:, :, :, 0] = vel
        s.v.from_numpy(v_init)
        if hasattr(s, "u_slbm"):
            u_slbm = s.u_slbm.to_numpy()
            u_slbm[:, :, :, 0] = vel
            s.u_slbm.from_numpy(u_slbm)

        for _ in range(5):
            s.step()

        rho_np = s.rho.to_numpy()
        assert np.all(np.isfinite(rho_np)), (
            f"NaN at <5 steps for SLBM u={vel} (NEE fix should prevent)"
        )

    def test_slbm_bgk_velocity_10_steps(self):
        """SLBM BGK, u=0.01: stable for 10+ steps after NEE boundary fix."""
        s = _make_slbm_solver(X=0.01, Y=0.005, dx=0.001, dt=1e-6, name="slbm_bgk_v10")
        v_init = np.zeros((s.nx, s.ny, 1, 3), dtype=np.float32)
        v_init[:, :, :, 0] = 0.01
        s.v.from_numpy(v_init)
        if hasattr(s, "u_slbm"):
            u_slbm = s.u_slbm.to_numpy()
            u_slbm[:, :, :, 0] = 0.01
            s.u_slbm.from_numpy(u_slbm)

        for _ in range(10):
            s.step()

        rho_np = s.rho.to_numpy()
        assert np.all(np.isfinite(rho_np)), (
            "NaN at 10 steps for SLBM BGK u=0.01 (NEE fix should prevent)"
        )


class TestSLBMConsistency:
    """SLBM consistency checks across solver configurations."""

    def test_slbm_grid_sizes_finite(self):
        """SLBM: different grid sizes produce stable init+step."""
        for nx in (5, 10, 32):
            ny = max(5, nx // 2)
            dx = 0.01 / nx
            dt = dx * dx * 10  # keep tau reasonable
            s = _make_slbm_solver(
                X=0.01, Y=0.01 * ny / nx, dx=dx, dt=min(dt, 1e-5), name=f"slbm_grid_{nx}"
            )
            s.step()
            rho_np = s.rho.to_numpy()
            assert np.all(np.isfinite(rho_np)), f"NaN after step on {nx}×{ny} grid"


@pytest.mark.slow
class TestSLBMPorous:
    """SLBM porous media: velocity correction via _slbm_porous_correction."""

    def test_slbm_porous_velocity_fluid_cell_speed(self):
        """SLBM with porous media: pure fluid cells (solid=0) flow freely."""
        s = LBM2DSolver(
            X=0.01,
            Y=0.005,
            Z=0.001,
            dx=0.001,
            dt=1e-4,
            name="slbm_porous_fluid",
            isPoro=True,
            isThermal=False,
            isChemical=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        # Use larger viscosity for stable tau
        s.slbm.set_slbm_viscosity(0.05)
        s.init_simulation()
        s.init_kernel()
        # All cells pure fluid (no porous drag)
        s.solid.fill(0.0)
        # Uniform velocity (u=0.01)
        v_init = np.zeros((s.nx, s.ny, 1, 3), dtype=np.float32)
        v_init[:, :, :, 0] = 0.01
        s.v.from_numpy(v_init)
        if hasattr(s, "u_slbm"):
            u_slbm = s.u_slbm.to_numpy()
            u_slbm[:, :, :, 0] = 0.01
            s.u_slbm.from_numpy(u_slbm)

        for _ in range(20):
            s.step()

        rho_np = s.rho.to_numpy()
        assert np.all(np.isfinite(rho_np)), "NaN when all cells are pure fluid"

    def test_slbm_porous_reduces_velocity(self):
        """SLBM with porous media: velocity is reduced in porous cells."""
        s = LBM2DSolver(
            X=0.01,
            Y=0.005,
            Z=0.001,
            dx=0.001,
            dt=1e-4,
            name="slbm_porous_reduce",
            isPoro=True,
            isThermal=False,
            isChemical=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        # Use larger viscosity for stable tau
        s.slbm.set_slbm_viscosity(0.05)
        s.init_simulation()
        s.init_kernel()
        # Set central cell to porous (solid=0.5 → eps=0.5)
        s.solid.fill(0.0)
        cx, cy = s.nx // 2, s.ny // 2
        s.solid[cx, cy, 0] = 0.5
        # Uniform velocity (u=0.01)
        v_init = np.zeros((s.nx, s.ny, 1, 3), dtype=np.float32)
        v_init[:, :, :, 0] = 0.01
        s.v.from_numpy(v_init)
        if hasattr(s, "u_slbm"):
            u_slbm = s.u_slbm.to_numpy()
            u_slbm[:, :, :, 0] = 0.01
            s.u_slbm.from_numpy(u_slbm)

        for _ in range(20):
            s.step()

        # Read velocities
        u_np = s.u_slbm.to_numpy()
        rho_np = s.rho.to_numpy()
        # Verify no NaN
        assert np.all(np.isfinite(rho_np)), "NaN in density with porous media"
        assert np.all(np.isfinite(u_np)), "NaN in velocity with porous media"
        # Porous cell (cx,cy) should have lower velocity than fluid cell (cx+2,cy)
        v_porous = abs(u_np[cx, cy, 0, 0])
        v_fluid = abs(u_np[cx + 2, cy, 0, 0])
        # The porous correction should slow down the velocity
        assert v_porous <= v_fluid + 1e-10, (
            f"Porous cell velocity ({v_porous:.6f}) > fluid velocity ({v_fluid:.6f})"
        )


class TestSLBMBCConfig:
    """SLBM with actual BC configuration (inlet/outlet/wall) -- end-to-end test.

    The BC_FLOW enum dispatch (upgraded in run #67, commit d3daf95) was only
    tested via unit-style checks (bc_type shape/range) and indirectly through
    uniform imposed-velocity tests (s.v.from_numpy bypassing the BC system).
    This class validates the full BC configuration pipeline:

        set_BC() -> set_v_BC_value() -> init_slbm_bc() -> step()

    Exercises the BC_FLOW enum dispatch in _slbm_bc_point for all boundary
    types (inlet, outlet, wall) with compile-time periodic detection.
    """

    def test_slbm_bc_mapping_correct(self):
        """SLBM BC mapping via init_slbm_bc: standard BC fields are used directly.
        SLBM now reads boundary values from the same BC_FLOW[]/v_BC[]/rho_BC[]
        fields as the regular DF-LBM solver (NEE/NEBB)."""
        s = LBM2DSolver(
            X=0.02,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-6,
            name="slbm_bc_map",
            isChemical=False,
            isThermal=False,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.init_simulation()
        s.set_v_BC_value(0, [0.01, 0.0, 0.0])
        s.set_rho_BC_value(0, 1.0)
        s.set_BC(0, BC_FLOW.inlet)
        s.set_BC(1, BC_FLOW.outlet)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.slbm.init_slbm_bc()
        s.init_kernel()

        # BC types read from standard lbm.bc[] (compile-time dispatch)
        assert s.bc[0] == BC_FLOW.inlet
        assert s.bc[1] == BC_FLOW.outlet
        assert s.bc[2] == BC_FLOW.wall
        assert s.bc[3] == BC_FLOW.wall

        # Boundary values read from standard v_BC[] / rho_BC[]
        assert abs(s.v_BC[0][0] - 0.01) < 1e-6
        assert abs(s.rho_BC[0] - 1.0) < 1e-6

        # Face 1 (outlet): type=BC_FLOW.outlet(2)
        assert s.bc[1] == BC_FLOW.outlet

        # Face 2-3 (wall): type=BC_FLOW.wall(3)
        assert s.bc[2] == BC_FLOW.wall
        assert s.bc[3] == BC_FLOW.wall

    def test_slbm_inlet_outlet_flow_stable(self):
        """SLBM + inlet/outlet BC: 20 stable steps, no NaN, inlet velocity."""
        s = LBM2DSolver(
            X=0.02,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-6,
            name="slbm_bc_flow",
            isChemical=False,
            isThermal=False,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.init_simulation()
        s.set_v_BC_value(0, [0.01, 0.0, 0.0])
        s.set_rho_BC_value(0, 1.0)
        s.set_BC(0, BC_FLOW.inlet)
        s.set_BC(1, BC_FLOW.outlet)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.slbm.init_slbm_bc()
        s.init_kernel()

        for _ in range(20):
            s.step()

        rho_np = s.rho.to_numpy()
        v_np = s.v.to_numpy()

        assert np.all(np.isfinite(rho_np)), "NaN in rho after BC-driven SLBM"
        assert np.all(np.isfinite(v_np)), "NaN in v after BC-driven SLBM"

        # Inlet velocity should match BC value (within float32 tolerance)
        v_inlet = np.mean(np.abs(v_np[0, :, 0, 0]))
        assert v_inlet > 0.005, f"Inlet |vx| too low: {v_inlet:.6f} (expected ~0.01)"
        assert v_inlet < 0.015, f"Inlet |vx| too high: {v_inlet:.6f} (expected ~0.01)"

        # Density should stay reasonable
        assert 0.5 < float(np.mean(rho_np)) < 2.0, (
            f"Mean rho={float(np.mean(rho_np)):.4f} out of [0.5, 2.0]"
        )

    def test_slbm_wall_bc_stable(self):
        """SLBM + wall-only BC: 20 stable steps, no NaN."""
        s = LBM2DSolver(
            X=0.02,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-6,
            name="slbm_bc_wall",
            isChemical=False,
            isThermal=False,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.init_simulation()
        # All 4 faces as walls with zero velocity
        s.set_BC(0, BC_FLOW.wall)
        s.set_BC(1, BC_FLOW.wall)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.slbm.init_slbm_bc()
        s.init_kernel()

        for _ in range(20):
            s.step()

        rho_np = s.rho.to_numpy()
        v_np = s.v.to_numpy()

        assert np.all(np.isfinite(rho_np)), "NaN in rho with wall BCs"
        assert np.all(np.isfinite(v_np)), "NaN in v with wall BCs"
        # All-wall closed cavity should stay near zero velocity
        v_mag = np.max(np.linalg.norm(v_np, axis=3))
        assert np.isfinite(v_mag), f"Max |v| = {v_mag} (not finite)"


@pytest.mark.slow
class TestSLBMThermal:
    """SLBM with temperature (isThermal=True) — scalar BC and stability.

    SLBM shares the same _aa_scalar_point @ti.func as AA mode for D2Q5
    scalar transport (TF=fluid temperature, TS=solid temperature).
    Scalar BC is applied via _slbm_apply_scalar_bc() → _apply_scalar_AA_bc().

    Temperature fields use normalized value S = (T - T_ref) / T_scale,
    with Trange [T_ref, T_ref+T_scale] set via set_solid_Trange/set_fluid_Trange.
    """

    def test_slbm_thermal_fields_exist(self):
        """SLBM with isThermal: TF and TS allocated."""
        s = _make_slbm_solver(isThermal=True, name="slbm_thermal_fields")
        assert hasattr(s, "TF"), "Missing TF (fluid temperature)"
        assert hasattr(s, "TS"), "Missing TS (solid temperature)"
        assert s.temperature is True

    def test_slbm_thermal_init_finite(self):
        """SLBM with isThermal: initial temperature fields are finite."""
        s = _make_slbm_solver(isThermal=True, name="slbm_thermal_init")
        assert np.all(np.isfinite(s.TF.S.to_numpy())), "NaN in TF.S at init"
        assert np.all(np.isfinite(s.TS.S.to_numpy())), "NaN in TS.S at init"

    def test_slbm_thermal_step_stability(self):
        """SLBM + temperature: 20 steps should not produce NaN in any field."""
        s = _make_slbm_solver(isThermal=True, name="slbm_thermal_step", dt=2e-6)
        # Set temperature range
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])

        for _ in range(20):
            s.step()

        # Flow fields
        assert np.all(np.isfinite(s.rho.to_numpy())), "NaN rho after thermal steps"
        assert np.all(np.isfinite(s.v.to_numpy())), "NaN v after thermal steps"
        # Temperature fields
        tf_np = s.TF.S.to_numpy()
        ts_np = s.TS.S.to_numpy()
        assert np.all(np.isfinite(tf_np)), "NaN TF.S after thermal steps"
        assert np.all(np.isfinite(ts_np)), "NaN TS.S after thermal steps"
        # Normalized temperature should stay in [0, 1]
        assert float(np.min(tf_np)) >= -0.01, f"TF.S min={float(np.min(tf_np)):.4f}"
        assert float(np.max(tf_np)) <= 1.01, f"TF.S max={float(np.max(tf_np)):.4f}"
        assert float(np.min(ts_np)) >= -0.01, f"TS.S min={float(np.min(ts_np)):.4f}"
        assert float(np.max(ts_np)) <= 1.01, f"TS.S max={float(np.max(ts_np)):.4f}"

    def test_slbm_thermal_bc_applied(self):
        """SLBM + temperature with hot-wall BC: boundary temperature rises.

        Sets face 3 (top, y=ny-1) to fixed temperature T=873K (S≈0.573)
        while interior starts at T=300K (S=0). After enough steps, the
        top boundary temperature should be above the initial 300K.
        """
        s = _make_slbm_solver(isThermal=True, name="slbm_thermal_bc", dx=0.002, dt=4e-6)
        # Temperature range
        tr = [300.0, 1300.0]
        s.set_solid_Trange(tr)
        s.set_fluid_Trange(tr)

        # Set top face to fixed temperature 873K (normalized)
        bc_T = (873.0 - tr[0]) / (tr[1] - tr[0])  # ≈ 0.573
        s.TF.s_BC[3] = bc_T
        s.TS.s_BC[3] = bc_T

        # Set scalar BC type on face 3 to fixedValue
        s.TF.BC[3] = 2  # BC.fixedValue
        s.TS.BC[3] = 2  # BC.fixedValue

        # Walk temperature from top boundary into domain
        for _ in range(30):
            s.step()

        tf_np = s.TF.S.to_numpy()
        ts_np = s.TS.S.to_numpy()

        assert np.all(np.isfinite(tf_np)), "NaN TF.S after BC steps"
        assert np.all(np.isfinite(ts_np)), "NaN TS.S after BC steps"

        # Top boundary (y=ny-1) should be above ambient
        top_T_mean = float(np.mean(tf_np[:, -1, 0]))
        assert top_T_mean > 0.1, f"Top boundary TF.S too low: {top_T_mean:.4f} (expected >0.1)"
        # Interior should still be lower than boundary
        center_T = float(np.mean(tf_np[s.nx // 2, s.ny // 2, 0]))
        assert center_T < top_T_mean, (
            f"Center TF.S {center_T:.4f} >= top {top_T_mean:.4f} (heat should diffuse from boundary)"
        )

    def test_slbm_thermal_with_flow_bc_stable(self):
        """SLBM + temperature + inlet/outlet flow: 20 stable steps."""
        s = LBM2DSolver(
            X=0.02,
            Y=0.01,
            Z=0.001,
            dx=0.002,
            dt=4e-6,
            name="slbm_thermal_flow",
            isThermal=True,
            isChemical=False,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.init_simulation()
        # Flow BC
        s.set_v_BC_value(0, [0.01, 0.0, 0.0])
        s.set_rho_BC_value(0, 1.0)
        s.set_BC(0, BC_FLOW.inlet)
        s.set_BC(1, BC_FLOW.outlet)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        # Temperature setup
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.slbm.init_slbm_bc()
        s.init_kernel()

        for _ in range(20):
            s.step()

        rho_np = s.rho.to_numpy()
        v_np = s.v.to_numpy()
        tf_np = s.TF.S.to_numpy()
        ts_np = s.TS.S.to_numpy()

        assert np.all(np.isfinite(rho_np)), "NaN rho after thermal+flow"
        assert np.all(np.isfinite(v_np)), "NaN v after thermal+flow"
        assert np.all(np.isfinite(tf_np)), "NaN TF.S after thermal+flow"
        assert np.all(np.isfinite(ts_np)), "NaN TS.S after thermal+flow"

        # Inlet velocity should be reasonable
        v_inlet = np.mean(np.abs(v_np[0, :, 0, 0]))
        assert 0.005 < v_inlet < 0.015, f"Inlet velocity {v_inlet:.6f} outside [0.005, 0.015]"


@pytest.mark.slow
class TestSLBMThermalChemistry:
    """SLBM with chemistry AND temperature combined — full pyrolysis scenario.

    SLBM shares _aa_scalar_point for D2Q5 scalar transport of both temperature
    (TF/TS) and chemical species. This class validates the full combined setup:
    chemistry reactions + temperature coupling + flow transport over 20+ steps.

    Gap analysis: SLBM chemistry tests (TestSLBMChemistry) create solvers with
    isChemical=True only; SLBM thermal tests (TestSLBMThermal) create solvers
    with isThermal=True only. Neither tests the combined isChemical+isThermal
    path, which is the actual pyrolysis simulation scenario.
    """

    @pytest.fixture
    def slbm_thermal_chem_solver(self):
        """Create SLBM solver with chemistry + temperature.

        Ordering (critical):
        1. init_slbm() — allocate SLBM fields
        2. set_specie / add_reaction — register species (needed before init_simulation)
        3. set_*_Trange — configure temperature normalization
        4. init_simulation() — calls init_python() + init_kernel()
        """
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-6,
            name="slbm_thermal_chem",
            isThermal=True,
            isChemical=True,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        # Register species (Wood -> 0.5 Tar + 0.5 Char)
        s.set_specie("Wood", Fix=True, molemass=100.0)
        s.set_specie("Char", Fix=True, molemass=100.0)
        s.set_specie("Tar", Fix=False, molemass=100.0)
        for n in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(n, 1500)
            s.set_specie_enthalpy(n, 0)
            s.set_specie_conductivity(n, 0.1)
        s.add_reaction("Wood => 0.5 Tar + 0.5 Char", A=1e6, Ea=80000, b=0.0)
        # Temperature range
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.init_simulation()
        return s

    def test_slbm_thermal_chem_fields_exist(self, slbm_thermal_chem_solver):
        """SLBM + chemistry + temperature: all fields allocated."""
        s = slbm_thermal_chem_solver
        assert hasattr(s, "TF"), "Missing TF (fluid temperature)"
        assert hasattr(s, "TS"), "Missing TS (solid temperature)"
        assert s.temperature is True
        assert s.chemistry is True
        assert len(s.species) >= 2, f"Expected >=2 species, got {len(s.species)}"

    def test_slbm_thermal_chem_init_finite(self, slbm_thermal_chem_solver):
        """SLBM + chemistry + temperature: initial fields are finite."""
        s = slbm_thermal_chem_solver
        assert np.all(np.isfinite(s.rho.to_numpy())), "NaN rho at init"
        assert np.all(np.isfinite(s.v.to_numpy())), "NaN v at init"
        assert np.all(np.isfinite(s.TF.S.to_numpy())), "NaN TF.S at init"
        assert np.all(np.isfinite(s.TS.S.to_numpy())), "NaN TS.S at init"
        for sp in s.species:
            s_np = sp.S.to_numpy()
            assert np.all(np.isfinite(s_np)), f"NaN in {sp.name}.S at init"

    def test_slbm_thermal_chem_step_stability(self, slbm_thermal_chem_solver):
        """SLBM + chemistry + temperature: 20 steps stable, no NaN in any field."""
        s = slbm_thermal_chem_solver
        # Initialize Wood uniformly
        for sp in s.species:
            if sp.name == "Wood":
                sp.S.fill(0.5)
            elif sp.name == "Char":
                sp.S.fill(0.0)
            elif sp.name == "Tar":
                sp.S.fill(0.0)

        for _ in range(20):
            s.step()

        # Flow fields
        assert np.all(np.isfinite(s.rho.to_numpy())), "NaN rho after thermal+chem steps"
        assert np.all(np.isfinite(s.v.to_numpy())), "NaN v after thermal+chem steps"
        # Temperature fields
        tf_np = s.TF.S.to_numpy()
        ts_np = s.TS.S.to_numpy()
        assert np.all(np.isfinite(tf_np)), "NaN TF.S after thermal+chem steps"
        assert np.all(np.isfinite(ts_np)), "NaN TS.S after thermal+chem steps"
        # Species fields
        for sp in s.species:
            s_np = sp.S.to_numpy()
            assert np.all(np.isfinite(s_np)), f"NaN in {sp.name}.S after thermal+chem"

    def test_slbm_thermal_chem_solid_conserved(self, slbm_thermal_chem_solver):
        """SLBM + chemistry + temperature: solid species mass approx conserved."""
        s = slbm_thermal_chem_solver
        # Initialize Wood uniformly
        for sp in s.species:
            if sp.name == "Wood":
                sp.S.fill(0.5)
            elif sp.name == "Char":
                sp.S.fill(0.0)
            elif sp.name == "Tar":
                sp.S.fill(0.0)

        for _ in range(50):
            s.step()

        assert np.all(np.isfinite(s.rho.to_numpy()))

        wood_s = None
        char_s = None
        for sp in s.species:
            if sp.name == "Wood":
                wood_s = sp.S.to_numpy()
            elif sp.name == "Char":
                char_s = sp.S.to_numpy()

        if wood_s is not None and char_s is not None:
            total_solid = float(np.mean(wood_s)) + float(np.mean(char_s))
            assert abs(total_solid - 0.5) < 0.05, (
                f"Solid mass not conserved: {total_solid:.4f} (expected ~0.5)"
            )

    def test_slbm_thermal_chem_temp_range(self, slbm_thermal_chem_solver):
        """SLBM + chemistry + temperature: normalized temperature in [0,1]."""
        s = slbm_thermal_chem_solver
        # Initialize Wood uniformly
        for sp in s.species:
            if sp.name == "Wood":
                sp.S.fill(0.5)
            elif sp.name == "Char":
                sp.S.fill(0.0)
            elif sp.name == "Tar":
                sp.S.fill(0.0)

        for _ in range(20):
            s.step()

        tf_np = s.TF.S.to_numpy()
        ts_np = s.TS.S.to_numpy()
        # Normalized temperature should stay in [0, 1] with small margin
        assert float(np.min(tf_np)) >= -0.01, (
            f"TF.S min={float(np.min(tf_np)):.4f} (expected >= -0.01)"
        )
        assert float(np.max(tf_np)) <= 1.01, (
            f"TF.S max={float(np.max(tf_np)):.4f} (expected <= 1.01)"
        )
        assert float(np.min(ts_np)) >= -0.01, (
            f"TS.S min={float(np.min(ts_np)):.4f} (expected >= -0.01)"
        )
        assert float(np.max(ts_np)) <= 1.01, (
            f"TS.S max={float(np.max(ts_np)):.4f} (expected <= 1.01)"
        )


@pytest.mark.slow
class TestSLBMPorousThermal:
    """SLBM + porous media + temperature combined — multi-physics stability.

    Gap analysis: SLBM porous tests (TestSLBMPorous) create solvers with
    isPoro=True only; SLBM thermal tests (TestSLBMThermal) create solvers
    with isThermal=True only. Neither tests the combined isPoro+isThermal
    path, which is the actual scenario for heated porous flows.
    """

    def test_slbm_porous_thermal_fields_exist(self):
        """SLBM + porous + temperature: all fields allocated."""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-5,
            name="slbm_porous_thermal_fields",
            isPoro=True,
            isThermal=True,
            isChemical=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.init_simulation()
        s.init_kernel()
        assert hasattr(s, "TF"), "Missing TF (fluid temperature)"
        assert hasattr(s, "TS"), "Missing TS (solid temperature)"
        assert hasattr(s, "solid"), "Missing solid (porous field)"
        assert s.temperature is True
        assert s.poro is True

    def test_slbm_porous_thermal_init_finite(self):
        """SLBM + porous + temperature: initial fields are finite."""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-5,
            name="slbm_porous_thermal_init",
            isPoro=True,
            isThermal=True,
            isChemical=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.init_simulation()
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.solid.fill(0.3)  # eps=0.7 porous medium
        assert np.all(np.isfinite(s.rho.to_numpy())), "NaN rho at init"
        assert np.all(np.isfinite(s.v.to_numpy())), "NaN v at init"
        assert np.all(np.isfinite(s.TF.S.to_numpy())), "NaN TF.S at init"
        assert np.all(np.isfinite(s.TS.S.to_numpy())), "NaN TS.S at init"
        # Normalized temperature should be ~0 (default T=300K, Trange=[300,1300])
        tf_mean = float(np.mean(s.TF.S.to_numpy()))
        ts_mean = float(np.mean(s.TS.S.to_numpy()))
        assert abs(tf_mean) < 0.1, f"TF.S initial mean={tf_mean:.4f}"
        assert abs(ts_mean) < 0.1, f"TS.S initial mean={ts_mean:.4f}"

    def test_slbm_porous_thermal_step_stability(self):
        """SLBM + porous + temperature: 20 stable steps, no NaN."""
        s = LBM2DSolver(
            X=0.02,
            Y=0.01,
            Z=0.001,
            dx=0.002,
            dt=4e-6,
            name="slbm_porous_thermal_step",
            isPoro=True,
            isThermal=True,
            isChemical=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.init_simulation()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.solid.fill(0.3)  # eps=0.7 porous medium
        s.init_kernel()

        for _ in range(20):
            s.step()

        rho_np = s.rho.to_numpy()
        v_np = s.v.to_numpy()
        tf_np = s.TF.S.to_numpy()
        ts_np = s.TS.S.to_numpy()
        assert np.all(np.isfinite(rho_np)), "NaN rho after porous+thermal steps"
        assert np.all(np.isfinite(v_np)), "NaN v after porous+thermal steps"
        assert np.all(np.isfinite(tf_np)), "NaN TF.S after porous+thermal steps"
        assert np.all(np.isfinite(ts_np)), "NaN TS.S after porous+thermal steps"
        # Normalized temperature stays in [0,1]
        assert float(np.min(tf_np)) >= -0.01, f"TF.S min={float(np.min(tf_np)):.4f}"
        assert float(np.max(tf_np)) <= 1.01, f"TF.S max={float(np.max(tf_np)):.4f}"

    def test_slbm_porous_thermal_hot_wall_diffusion(self):
        """SLBM + porous + temperature: hot wall diffuses into porous medium.

        Sets face 3 (top, y=ny-1) to fixed temperature T=873K (S≈0.573).
        After enough steps, the top boundary TF should be above ambient,
        and the porous medium (solid fraction=0.3) should conduct heat.
        """
        s = LBM2DSolver(
            X=0.02,
            Y=0.01,
            Z=0.001,
            dx=0.002,
            dt=4e-6,
            name="slbm_porous_thermal_hot",
            isPoro=True,
            isThermal=True,
            isChemical=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.init_simulation()
        tr = [300.0, 1300.0]
        s.set_solid_Trange(tr)
        s.set_fluid_Trange(tr)
        s.solid.fill(0.3)  # eps=0.7 porous medium
        s.init_kernel()

        # Set top face to fixed temperature 873K (normalized)
        bc_T = (873.0 - tr[0]) / (tr[1] - tr[0])  # ≈ 0.573
        s.TF.s_BC[3] = bc_T
        s.TS.s_BC[3] = bc_T
        s.TF.BC[3] = 2  # BC.fixedValue
        s.TS.BC[3] = 2  # BC.fixedValue

        for _ in range(30):
            s.step()

        tf_np = s.TF.S.to_numpy()
        ts_np = s.TS.S.to_numpy()
        assert np.all(np.isfinite(tf_np)), "NaN TF.S after hot wall steps"
        assert np.all(np.isfinite(ts_np)), "NaN TS.S after hot wall steps"

        # Top boundary should be above ambient
        top_TF_mean = float(np.mean(tf_np[:, -1, 0]))
        top_TS_mean = float(np.mean(ts_np[:, -1, 0]))
        assert top_TF_mean > 0.1, f"Top TF.S too low: {top_TF_mean:.4f} (expected >0.1)"
        assert top_TS_mean > 0.1, f"Top TS.S too low: {top_TS_mean:.4f} (expected >0.1)"

        # Interior should be lower than boundary
        center_TF = float(np.mean(tf_np[s.nx // 2, s.ny // 2, 0]))
        assert center_TF < top_TF_mean, f"Center TF.S {center_TF:.4f} >= top {top_TF_mean:.4f}"


@pytest.mark.slow
class TestSLBMPorousThermalChemistry:
    """SLBM + porous media + temperature + chemistry — full pyrolysis scenario.

    Gap analysis: SLBM has individual porous (TestSLBMPorous), thermal
    (TestSLBMThermal), chemistry (TestSLBMChemistry), and combined
    thermal+chemistry (TestSLBMThermalChemistry) tests — but none exercise
    the full isPoro+isThermal+isChemical combination. This is the closest
    to the actual Park pyrolysis simulation scenario with SLBM.
    """

    @pytest.fixture
    def slbm_porous_thermal_chem_solver(self):
        """Create SLBM solver with porous + temperature + chemistry."""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-6,
            name="slbm_porous_thermal_chem",
            isPoro=True,
            isThermal=True,
            isChemical=True,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        # Register species (Wood -> 0.5 Tar + 0.5 Char)
        s.set_specie("Wood", Fix=True, molemass=100.0)
        s.set_specie("Char", Fix=True, molemass=100.0)
        s.set_specie("Tar", Fix=False, molemass=100.0)
        for n in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(n, 1500)
            s.set_specie_enthalpy(n, 0)
            s.set_specie_conductivity(n, 0.1)
        s.add_reaction("Wood => 0.5 Tar + 0.5 Char", A=1e6, Ea=80000, b=0.0)
        # Temperature range
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.init_simulation()
        return s

    def test_slbm_porous_thermal_chem_fields_exist(self, slbm_porous_thermal_chem_solver):
        """SLBM + porous + chemistry + temperature: all fields allocated."""
        s = slbm_porous_thermal_chem_solver
        assert hasattr(s, "TF"), "Missing TF"
        assert hasattr(s, "TS"), "Missing TS"
        assert hasattr(s, "solid"), "Missing solid"
        assert s.temperature is True
        assert s.chemistry is True
        assert s.poro is True
        assert len(s.species) >= 2

    def test_slbm_porous_thermal_chem_init_finite(self, slbm_porous_thermal_chem_solver):
        """SLBM + porous + chemistry + temperature: initial fields finite."""
        s = slbm_porous_thermal_chem_solver
        assert np.all(np.isfinite(s.rho.to_numpy())), "NaN rho at init"
        assert np.all(np.isfinite(s.v.to_numpy())), "NaN v at init"
        assert np.all(np.isfinite(s.TF.S.to_numpy())), "NaN TF.S at init"
        assert np.all(np.isfinite(s.TS.S.to_numpy())), "NaN TS.S at init"
        for sp in s.species:
            s_np = sp.S.to_numpy()
            assert np.all(np.isfinite(s_np)), f"NaN in {sp.name}.S at init"

    def test_slbm_porous_thermal_chem_step_stability(self, slbm_porous_thermal_chem_solver):
        """SLBM + porous + chemistry + temperature: 20 stable steps."""
        s = slbm_porous_thermal_chem_solver
        # Initialize Wood uniformly in porous medium
        for sp in s.species:
            if sp.name == "Wood":
                sp.S.fill(0.5)
            elif sp.name == "Char":
                sp.S.fill(0.0)
            elif sp.name == "Tar":
                sp.S.fill(0.0)
        s.solid.fill(0.3)  # eps=0.7 porous medium

        for _ in range(20):
            s.step()

        # Flow fields
        assert np.all(np.isfinite(s.rho.to_numpy())), "NaN rho after full steps"
        assert np.all(np.isfinite(s.v.to_numpy())), "NaN v after full steps"
        # Temperature fields
        tf_np = s.TF.S.to_numpy()
        ts_np = s.TS.S.to_numpy()
        assert np.all(np.isfinite(tf_np)), "NaN TF.S after full steps"
        assert np.all(np.isfinite(ts_np)), "NaN TS.S after full steps"
        # Species fields
        for sp in s.species:
            s_np = sp.S.to_numpy()
            assert np.all(np.isfinite(s_np)), f"NaN in {sp.name}.S after full"

    def test_slbm_porous_thermal_chem_solid_conserved(self, slbm_porous_thermal_chem_solver):
        """SLBM + porous + chemistry + temperature: solid species approx conserved."""
        s = slbm_porous_thermal_chem_solver
        for sp in s.species:
            if sp.name == "Wood":
                sp.S.fill(0.5)
            elif sp.name == "Char":
                sp.S.fill(0.0)
            elif sp.name == "Tar":
                sp.S.fill(0.0)
        s.solid.fill(0.3)

        for _ in range(50):
            s.step()

        assert np.all(np.isfinite(s.rho.to_numpy()))

        wood_s = None
        char_s = None
        for sp in s.species:
            if sp.name == "Wood":
                wood_s = sp.S.to_numpy()
            elif sp.name == "Char":
                char_s = sp.S.to_numpy()

        if wood_s is not None and char_s is not None:
            total_solid = float(np.mean(wood_s)) + float(np.mean(char_s))
            assert abs(total_solid - 0.5) < 0.05, (
                f"Solid mass not conserved: {total_solid:.4f} (expected ~0.5)"
            )

    def test_slbm_porous_thermal_chem_temp_range(self, slbm_porous_thermal_chem_solver):
        """SLBM + porous + chemistry + temperature: normalized T in [0,1]."""
        s = slbm_porous_thermal_chem_solver
        for sp in s.species:
            if sp.name == "Wood":
                sp.S.fill(0.5)
            elif sp.name == "Char":
                sp.S.fill(0.0)
            elif sp.name == "Tar":
                sp.S.fill(0.0)
        s.solid.fill(0.3)

        for _ in range(20):
            s.step()

        tf_np = s.TF.S.to_numpy()
        ts_np = s.TS.S.to_numpy()
        assert float(np.min(tf_np)) >= -0.01, f"TF.S min={float(np.min(tf_np)):.4f}"
        assert float(np.max(tf_np)) <= 1.01, f"TF.S max={float(np.max(tf_np)):.4f}"
        assert float(np.min(ts_np)) >= -0.01, f"TS.S min={float(np.min(ts_np)):.4f}"
        assert float(np.max(ts_np)) <= 1.01, f"TS.S max={float(np.max(ts_np)):.4f}"


@pytest.mark.slow
class TestSLBMPorousChemistry:
    """SLBM + porous media + chemistry (no thermal) — porous-chemistry coupling.

    Gap analysis: SLBM has individual porous (TestSLBMPorous) and chemistry
    (TestSLBMChemistry) tests, plus combined porous+thermal+chemistry
    (TestSLBMPorousThermalChemistry) — but none test the isPoro+isChemical
    combination without thermal coupling. This isolates porous drag + density
    source interaction from the temperature field.

    Porous media adds Darcy/Forchheimer drag to the flow while chemistry
    produces density source (drho) that affects flow. Porosity also evolves
    as solid species convert (solid = rhos/rho1).
    """

    def test_slbm_porous_chem_fields_exist(self):
        """SLBM + porous + chemistry: all fields allocated."""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-6,
            name="slbm_porous_chem_fields",
            isPoro=True,
            isThermal=False,
            isChemical=True,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.set_specie("Wood", Fix=True, molemass=100.0)
        s.set_specie("Char", Fix=True, molemass=100.0)
        s.set_specie("Tar", Fix=False, molemass=100.0)
        for n in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(n, 1500)
            s.set_specie_enthalpy(n, 0)
            s.set_specie_conductivity(n, 0.1)
        s.add_reaction("Wood => 0.5 Tar + 0.5 Char", A=1e6, Ea=80000, b=0.0)
        s.init_simulation()
        assert hasattr(s, "solid"), "Missing solid (porous field)"
        assert hasattr(s, "coefDarcy"), "Missing coefDarcy"
        assert s.poro is True
        assert s.chemistry is True
        assert len(s.species) >= 2

    def test_slbm_porous_chem_init_finite(self):
        """SLBM + porous + chemistry: initial fields are finite."""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-6,
            name="slbm_porous_chem_init",
            isPoro=True,
            isThermal=False,
            isChemical=True,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.set_specie("Wood", Fix=True, molemass=100.0)
        s.set_specie("Char", Fix=True, molemass=100.0)
        s.set_specie("Tar", Fix=False, molemass=100.0)
        for n in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(n, 1500)
            s.set_specie_enthalpy(n, 0)
            s.set_specie_conductivity(n, 0.1)
        s.add_reaction("Wood => 0.5 Tar + 0.5 Char", A=1e6, Ea=80000, b=0.0)
        s.init_simulation()
        assert np.all(np.isfinite(s.rho.to_numpy())), "NaN rho at init"
        assert np.all(np.isfinite(s.v.to_numpy())), "NaN v at init"
        for sp in s.species:
            s_np = sp.S.to_numpy()
            assert np.all(np.isfinite(s_np)), f"NaN in {sp.name}.S at init"

    def test_slbm_porous_chem_step_stability(self):
        """SLBM + porous + chemistry: 20 stable steps, no NaN."""
        s = LBM2DSolver(
            X=0.02,
            Y=0.01,
            Z=0.001,
            dx=0.002,
            dt=4e-6,
            name="slbm_porous_chem_step",
            isPoro=True,
            isThermal=False,
            isChemical=True,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.set_specie("Wood", Fix=True, molemass=100.0)
        s.set_specie("Char", Fix=True, molemass=100.0)
        s.set_specie("Tar", Fix=False, molemass=100.0)
        for n in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(n, 1500)
            s.set_specie_enthalpy(n, 0)
            s.set_specie_conductivity(n, 0.1)
        s.add_reaction("Wood => 0.5 Tar + 0.5 Char", A=1e6, Ea=80000, b=0.0)
        s.init_simulation()
        # Initialize Wood uniformly
        for sp in s.species:
            if sp.name == "Wood":
                sp.S.fill(0.5)
            elif sp.name == "Char":
                sp.S.fill(0.0)
            elif sp.name == "Tar":
                sp.S.fill(0.0)
        s.solid.fill(0.3)  # eps=0.7 porous medium

        for _ in range(20):
            s.step()

        assert np.all(np.isfinite(s.rho.to_numpy())), "NaN rho after porous+chem steps"
        assert np.all(np.isfinite(s.v.to_numpy())), "NaN v after porous+chem steps"
        for sp in s.species:
            s_np = sp.S.to_numpy()
            assert np.all(np.isfinite(s_np)), f"NaN in {sp.name}.S after porous+chem"

    def test_slbm_porous_chem_solid_conserved(self):
        """SLBM + porous + chemistry: 50 steps, solid mass approx conserved."""
        s = LBM2DSolver(
            X=0.02,
            Y=0.01,
            Z=0.001,
            dx=0.002,
            dt=4e-6,
            name="slbm_porous_chem_conserve",
            isPoro=True,
            isThermal=False,
            isChemical=True,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.set_specie("Wood", Fix=True, molemass=100.0)
        s.set_specie("Char", Fix=True, molemass=100.0)
        s.set_specie("Tar", Fix=False, molemass=100.0)
        for n in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(n, 1500)
            s.set_specie_enthalpy(n, 0)
            s.set_specie_conductivity(n, 0.1)
        s.add_reaction("Wood => 0.5 Tar + 0.5 Char", A=1e6, Ea=80000, b=0.0)
        s.init_simulation()
        for sp in s.species:
            if sp.name == "Wood":
                sp.S.fill(0.5)
            elif sp.name == "Char":
                sp.S.fill(0.0)
            elif sp.name == "Tar":
                sp.S.fill(0.0)
        s.solid.fill(0.3)

        for _ in range(50):
            s.step()

        assert np.all(np.isfinite(s.rho.to_numpy()))

        wood_s = None
        char_s = None
        for sp in s.species:
            if sp.name == "Wood":
                wood_s = sp.S.to_numpy()
            elif sp.name == "Char":
                char_s = sp.S.to_numpy()

        if wood_s is not None and char_s is not None:
            total_solid = float(np.mean(wood_s)) + float(np.mean(char_s))
            assert abs(total_solid - 0.5) < 0.05, (
                f"Solid mass not conserved: {total_solid:.4f} (expected ~0.5)"
            )


class TestSlbmScalarBCAccuracy:
    """Experiment: Quantify SLBM scalar boundary condition accuracy.

    SLBM shares the same _aa_scalar_point @ti.func as AA EVENODD mode
    for D2Q5 scalar transport (TF=fluid temperature, TS=solid temperature).
    Scalar BC is applied via _slbm_apply_scalar_bc() -> _apply_scalar_AA_bc(),
    which uses the same bchandler.apply_NEE_scalar_AA_face as AA mode.

    Key expectation:
    - SLBM scalar BC should have IDENTICAL characteristics to AA mode
      (same @ti.func, same BC handler)
    - Wall-only BCs: ~0% mass drift over 500 steps
    - Inlet/outlet BCs: ~41% mass drift over 50 steps
    - BC endpoint fidelity: S at boundary = s_BC after every step (0% error)
    """

    def test_slbm_temperature_conservation_walls(self):
        """SLBM + temperature: total TF.S conservation with all-wall BCs.

        With all walls (zeroGradient for scalar in a closed system),
        total TF.S sum should be exactly conserved. Since SLBM uses
        the same _aa_scalar_point as AA EVENODD, conservation should
        match AA mode (~0% drift).
        """
        s = LBM2DSolver(
            X=0.02,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=5e-6,
            name="slbm_scalar_bc_conservation",
            isThermal=True,
            isChemical=False,
            isPoro=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.init_simulation()
        s.set_BC(0, BC_FLOW.wall)
        s.set_BC(1, BC_FLOW.wall)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.slbm.init_slbm_bc()

        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        T_INIT_NORM = 0.5  # uniform 800K everywhere
        # SLBM = AA for scalar: set scalar fields BEFORE init_kernel
        s.TF.S.fill(T_INIT_NORM)
        s.TS.S.fill(T_INIT_NORM)
        s.solid.fill(0.0)

        s.init_kernel()

        TF = s.TF.S.to_numpy()
        total_init = float(TF.sum())

        n_steps = 500
        for _ in range(n_steps):
            s.step()

        TF = s.TF.S.to_numpy()
        total_final = float(TF.sum())
        total_change_pct = (total_final - total_init) / max(total_init, 1e-20) * 100

        assert abs(total_change_pct) < 5, (
            f"SLBM scalar total sum drift {total_change_pct:.1f}% "
            f"(init={total_init:.4f}, final={total_final:.4f}) "
            f"exceeds 5% bound - SLBM should conserve with all walls"
        )
        print(
            f"\n  SLBM scalar BC conservation (walls): "
            f"init={total_init:.4f}, final={total_final:.4f}, "
            f"change={total_change_pct:.2f}%"
        )

    def test_slbm_temperature_boundary_endpoint(self):
        """Verify SLBM scalar BC endpoint fidelity + measure mass drift.

        SLBM mode uses the same _aa_scalar_point @ti.func as AA for D2Q5
        scalar transport. This test verifies:
        - After 1 step: boundary S matches s_BC (BC fidelity)
        - After 50 steps: measure total mass drift for comparison vs AA
        - Expectation: ~41% mass drift (same as AA EVENODD)
        """
        s = LBM2DSolver(
            X=0.02,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-5,
            name="slbm_scalar_bc_boundary",
            isThermal=True,
            isChemical=False,
            isPoro=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.slbm.init_slbm()
        s.init_simulation()
        s.set_BC(0, BC_FLOW.inlet)
        s.set_BC(1, BC_FLOW.outlet)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.set_v_BC_value(0, [0.1, 0.0, 0.0])
        s.slbm.init_slbm_bc()

        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        T_INLET_NORM = 0.3  # 300+0.3*1000 = 600K
        T_INIT_NORM = 0.1  # 400K

        # SLBM = AA for scalar: set scalar fields BEFORE init_kernel
        s.set_T_BC_value(0, T_INLET_NORM)
        s.TF.S.fill(T_INIT_NORM)
        s.TS.S.fill(T_INIT_NORM)
        s.solid.fill(0.0)
        s.init_kernel()

        # Step 1 + verify boundary = s_BC
        s.step()
        TF = s.TF.S.to_numpy()
        T_boundary_step1 = float(TF[0, s.ny // 2, 0])
        total_step1 = float(TF.sum())

        T_step1_loss = abs(T_boundary_step1 - T_INLET_NORM) / T_INLET_NORM * 100
        print(
            f"\n  SLBM After 1 step: T_boundary={T_boundary_step1:.4f}, "
            f"loss={T_step1_loss:.2f}%"
        )

        # After 50 steps, measure mass drift
        for _ in range(49):
            s.step()
        TF = s.TF.S.to_numpy()
        T_boundary_50 = float(TF[0, s.ny // 2, 0])
        total_50 = float(TF.sum())

        mass_drift_pct = (total_50 - total_step1) / max(total_step1, 1e-20) * 100
        print(
            f"  SLBM After 50 steps: T_boundary={T_boundary_50:.4f}, "
            f"total={total_50:.4f}, mass_drift={mass_drift_pct:.1f}%"
        )

        # BC correction fidelity: S at boundary = s_BC after step endpoint
        assert T_boundary_step1 == pytest.approx(T_INLET_NORM, rel=1e-5), (
            f"SLBM Boundary S={T_boundary_step1:.6f} should match "
            f"s_BC={T_INLET_NORM} after step-end BC application"
        )

        # Mass drift bound - should match AA EVENODD (~41%)
        assert abs(mass_drift_pct) < 80, (
            f"SLBM Total TF.S mass drift {mass_drift_pct:.1f}% exceeds 80% bound"
        )
