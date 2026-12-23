"""LBM2D scalar regression — fixes S1-S4 (branch fix/lbm2d-scalar-bc).

Pins the corrected scalar pipeline against its documented pre-fix failure
modes:

  - S1 (audit F18): _aa_scalar_point booked reaction heat via update_dS and
    THEN zeroed TF.dS/TS.dS inside _aa_temperature_sources — the heat was
    erased the same step it was produced and never reached TF/TS in AA/ET.
    Pre-fix: an exothermic solid-reaction block stays cold in AA while AB
    heats up.
  - S2: apply_NEE_scalar_AA_face even/odd branches were swapped relative to
    the corrected 3D structure (9b20d3f) — parity-dependent BC. Pre-fix:
    flipping the starting parity changes the converged profile.
  - S3: the odd-step D2Q5 MRT parity remap scrambled q1↔q2 / q3↔q4 (the odd
    read g_comp[LR[q]][idx] already restores standard order). Pre-fix:
    AA+MRT pure diffusion needed a 20% overshoot allowance.
  - S4: zeroGradient/noSlip species BC snapped the boundary cell's Σg to the
    neighbour concentration × ρ every step (spurious wall mass source).
    Pre-fix: a static ramp leaks mass at the walls.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow]

NX, NY = 30, 20
DX, DT = 1e-3, 1e-5
T_REF, T_SCALE = 300.0, 1000.0


# ── S1: AA reaction heat ─────────────────────────────────────────────


def _make_reacting_block(streaming, steps, deltaH=-1e6):
    """Solid block + exothermic Wood→Gas (test_reaction_heat_cap pattern).

    Uniform 300 K, no radiation, no TF/TS difference → exchange/radiation
    sources are zero, so ANY TS rise is reaction heat. Pre-fix AA reads
    exactly 300.0 K forever (dS zeroed the step it is booked, audit F18);
    develop reproduces this (300.0 across 10 steps).
    """
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    s = LBM2DSolver(
        X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001,
        name=f"s1_heat_{streaming.name}",
        isThermal=True, isChemical=True, isPoro=True,
        streaming_model=streaming,
    )
    s.visco[None] = 0.01
    s.set_specie("Wood", Fix=True, molemass=0.1)
    s.set_specie("Gas", Fix=False, molemass=0.028)

    solid_arr = np.zeros((s.nx, s.ny, s.nz))
    solid_arr[3:7, 3:7, :] = 1.0
    wood = s.species[s.specieName.index("Wood")]
    gas = s.species[s.specieName.index("Gas")]
    s.solid.from_numpy(solid_arr)
    s.rhos.from_numpy(400.0 * solid_arr)
    wood.S.from_numpy(400.0 * solid_arr)
    s.init_simulation()

    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.TS.S.fill(0.0)
    s.TF.S.fill(0.0)
    gas.S.fill(0.0)
    s.add_reaction("Wood => 1.0 Gas", A=1.0, Ea=0.0, deltaH=deltaH, name="R0")
    dS1 = None
    ts_traj = []
    for n in range(1, steps + 1):
        s.step()
        if n == 1:
            dS1 = float(s.TS.dS[5, 5, 0]) * T_SCALE
        ts_traj.append(float(s.TS.S[5, 5, 0]) * T_SCALE + T_REF)
    return dS1, ts_traj


class TestAAReactionHeat:
    """S1: exothermic heat must be booked AND reach TS in both streamings."""

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
    def test_reaction_heat_booked(self, streaming):
        dS1, _ = _make_reacting_block(streaming, 1)
        # consumed ≈ 400·(1−exp(−1e-3)) ≈ 0.4 kg/m³, dH=−1e6 → ΔT ≈ +1.0 K/step
        assert dS1 == pytest.approx(1.0, rel=0.05), (
            f"{streaming.name}: reaction heat dS={dS1:.3f} K after 1 step"
        )

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
    def test_solid_block_heats_up(self, streaming):
        # 5 steps keeps the run clear of the pre-existing AB reset in this
        # synthetic closed-box config (an F19-adjacent issue, unrelated to S1).
        _, traj = _make_reacting_block(streaming, 5)
        assert all(np.isfinite(traj)), f"{streaming.name}: NaN in TS"
        rise = traj[-1] - T_REF
        # ~1 K/step booking consumed into TS; pre-fix AA: rise == 0.0 exactly
        assert rise > 1.5, (
            f"{streaming.name}: solid block rose {rise:.2f} K in 5 steps "
            "(reaction heat lost — S1 regression)"
        )


# ── S2: AA scalar NEE parity symmetry ────────────────────────────────


def _run_aa_conduction(flip_parity: bool, steps: int = 5000):
    """Dirichlet conduction: hot bottom wall, cold top wall, periodic x."""
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT,
        name=f"s2_parity_{flip_parity}",
        isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AA,
    )
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    # D_lu = 3e-3·dt/dx² = 0.03 — the steady linear profile needs a developed
    # diffusion layer within the step budget (same recipe as
    # test_scalar_boundary_cross_format.py; the default D_lu≈3e-4 would leave
    # the profile far from linear at 2000 steps).
    s.set_fluid_thermal_diff(3e-3)
    s.set_solid_thermal_diff(3e-3)
    # Known API defect (test_diffusion_accuracy.py): set_*_thermal_diff does
    # not update the `_D_phys` attribute that tau() actually reads.
    s.TF._D_phys = 3e-3
    s.TS._D_phys = 3e-3
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.TF.set_BC(2, BC.fixedValue)
    s.TF.set_BC(3, BC.fixedValue)
    s.TF.set_BC(0, BC.periodic)
    s.TF.set_BC(1, BC.periodic)
    s.TF.set_s_BC_value(2, 800.0)
    s.TF.set_s_BC_value(3, 300.0)
    s.init_simulation()
    if flip_parity:
        s.even_step[None] = not s.even_step[None]
    for _ in range(steps):
        s.step()
    return s.TF.S.to_numpy()[..., 0]


class TestAAScalarNEEParity:
    """S2: the AA scalar BC must be parity-self-consistent — flipping the
    starting parity must not change the converged conduction profile."""

    def test_linear_profile(self):
        tf = _run_aa_conduction(False)
        col = tf[NX // 2, :]
        y = np.arange(NY)
        slope, intercept = np.polyfit(y, col, 1)
        lin = slope * y + intercept
        ss_res = float(np.sum((col - lin) ** 2))
        ss_tot = float(np.sum((col - col.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot
        assert r2 > 0.995, f"AA conduction profile R²={r2:.6f}"
        # Boundary hit (exact Dirichlet) and near-exact gradient. The ~6%
        # slope deficit vs the grid-exact line is the documented single-buffer
        # half-step BC delay (CONTRIBUTING.md; 3D carries the same 1-2% residual).
        assert abs(col[0] - 0.5) < 1e-3 and abs(col[-1] - 0.0) < 1e-3
        assert -slope == pytest.approx(0.5 / (NY - 1), rel=0.12), (
            f"conduction slope {-slope:.5f} vs exact {0.5 / (NY - 1):.5f}"
        )

    def test_parity_flip_invariance(self):
        tf_a = _run_aa_conduction(False)
        tf_b = _run_aa_conduction(True)
        diff = float(np.max(np.abs(tf_a - tf_b)))
        span = float(np.ptp(tf_a))
        assert diff / span < 0.02, (
            f"parity-flip profiles differ by {diff:.4f} (span {span:.3f}) — "
            "AA scalar NEE not parity-symmetric (S2 regression)"
        )


# ── S3: AA+MRT pure diffusion without the parity scramble ────────────


def _run_diffusion(streaming, collision, steps=2000):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT,
        name=f"s3_diff_{collision.name}",
        isThermal=True, isChemical=False,
        streaming_model=streaming, collision_model=collision,
    )
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.init_simulation()
    tf_np = np.zeros((s.nx, s.ny, s.nz), dtype=np.float32)
    c0, c1 = NX // 4, 3 * NX // 4
    tf_np[c0:c1, c0:c1, :] = 0.5
    s.TF.S.from_numpy(tf_np)
    s.TS.S.from_numpy(tf_np)
    s.init_kernel()
    for _ in range(steps):
        s.step()
    return s.TF.S.to_numpy()[..., 0]


class TestAAMRTDiffusion:
    """S3: AA+MRT overshoot must collapse to the AB level (pre-fix ~10-20%)."""

    def test_aa_mrt_no_overshoot(self):
        tf = _run_diffusion(STREAMING_MODEL.AA, COLLISION_MODEL.MRT)
        assert np.all(np.isfinite(tf))
        assert float(tf.max()) <= 0.5 * 1.02, (
            f"AA+MRT overshoot: max={float(tf.max()):.4f} (pre-fix scrambled "
            "odd-step moments allowed ~20%)"
        )

    def test_aa_mrt_matches_ab(self):
        tf_ab = _run_diffusion(STREAMING_MODEL.AB, COLLISION_MODEL.MRT)
        tf_aa = _run_diffusion(STREAMING_MODEL.AA, COLLISION_MODEL.MRT)
        scale = float(np.ptp(tf_ab))
        assert scale > 0.1
        rel = float(np.max(np.abs(tf_ab - tf_aa))) / scale
        assert rel < 0.02, f"AA vs AB MRT diffusion fields differ {rel * 100:.2f}%"


# ── S4: zeroGradient species wall mass conservation ──────────────────


def _run_species_closed_box(streaming, steps=500):
    """No-flow closed box, zeroGradient species walls, curved initial profile.

    A quadratic profile with nonzero wall gradient is NOT steady: diffusion
    redistributes but the PDE conserves total mass under zero-flux walls.
    Pre-fix, the zeroGradient handler snapped wall-cell Σg to the neighbour
    value every step → monotone mass drift wherever a gradient touches a wall.
    """
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT,
        name=f"s4_mass_{streaming.name}",
        isThermal=False, isChemical=True,
        streaming_model=streaming,
    )
    s.init_simulation()
    for f in range(4):
        s.set_BC(f, BC_FLOW.wall)
    s.add_species("sp", fixed=False, molar_mass=1.0)
    s.set_specie_diff("sp", 1e-6)
    for f in range(4):
        s.set_specie_BC("sp", f, BC.zeroGradient)
    x = np.arange(NX) * DX
    y = np.arange(NY) * DX
    xx, yy = np.meshgrid(x, y, indexing="ij")
    prof = (0.1 + 5.0 * xx - 8.0 * xx**2 + 3.0 * yy - 6.0 * yy**2)[..., None]
    prof = np.clip(prof, 1e-3, None).astype(np.float32)
    s.species[0].S.from_numpy(np.broadcast_to(prof, (NX, NY, s.nz)).copy())
    s.init_kernel()
    # The species was added AFTER init_simulation, so init_kernel never seeded
    # its distributions from S — with zeroGradient walls nothing re-feeds the
    # field (a BC-driven case like test_species_bc_rho_normalization never
    # notices). Seed g_comp explicitly so the closed box starts from the profile.
    s.species[0].init_g_from_S()
    m0 = None
    for it in range(steps):
        s.step()
        if it == 0:
            m0 = float(s.species[0].S.to_numpy()[..., 0].sum())
    m1 = float(s.species[0].S.to_numpy()[..., 0].sum())
    s_field = s.species[0].S.to_numpy()[..., 0]
    return s_field, (m0, m1)


class TestZeroGradientMassConservation:
    """S4: closed-box species mass must be conserved with zeroGradient walls."""

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
    def test_total_mass_conserved(self, streaming):
        s_field, (m0, m1) = _run_species_closed_box(streaming, 500)
        assert np.all(np.isfinite(s_field)), f"{streaming.name}: NaN in species"
        drift = abs(m1 - m0) / m0
        assert drift < 0.005, (
            f"{streaming.name}: species mass drift {drift * 100:.3f}% over 500 "
            "steps with zeroGradient walls (S4 snapping regression)"
        )
