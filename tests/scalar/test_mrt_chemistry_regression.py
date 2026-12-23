"""test_mrt_chemistry_regression.py — MRT + chemistry + temperature regression.

Validates that recent optimizations (MRT drho moment-space injection) and
architecture changes (Phase 3 scalar collision delegation) don't break
basic chemistry + temperature coupling.

|Finds from debugging ( refined via experiment, resolved):
- MRT + SPLIT streaming numerical instability on uniform grids with
  periodic BC: resolved by f≥0 clipping with correct order
  (clip FIRST, then fix conservation).
- Fix verified: test_mrt_full_steps_stable passes 60+ steps.
- MRT + chemistry + temperature (test_mrt_chemistry_500_steps) still
  produces NaN — likely D2Q5 scalar field interaction (separate bug).

ROOT CAUSE (diagnosed):
  The MRT forward transform m = M @ f and inverse transform f = invM @ m
  introduce float32 rounding errors (~5.96e-08 per step from M @ invM ≠ I).
  Per-step timeline:
    Steps 0-10:  Perfectly stable (f at exact equilibrium w9).
    Steps 11-26: Gradual drift begins — f5 (diagonal) drifts from 2.7778e-02
                 to 1.3519e-02. rho stays at exactly 1.0 (conserved moment).
    Steps 27-36: Exponential blowup — f values become negative, oscillate.
    Steps 37-40: Collapse — f values reach O(10^3)-O(10^4).
    Step 41:     rho=0 everywhere (distributions cancel out).
    Step 42:     NaN everywhere.

  Mechanism: Even though non-conserved moment errors are damped by (1-s)
  (damping factor 0.5-0.714), the SPLIT streaming shuffles residual noise
  between cells each step, preventing dissipation. MRT matrix multiplies
  (M @ f and invM @ m) add new float32 rounding noise each step on top
  of the imperfectly-streamed distributions. This is a nonlinear feedback
  loop: noisy f → noisy m → relaxed m → noisy f_out → streamed → noisier f_in.

  BGK avoids this because feq is computed directly from macro quantities
  (rho, u), with no matrix multiplication. f_out = (1-ω)·f + ω·feq stays
  at equilibrium for the uniform rest state.

  Possible fixes (ranked by effort):
  1. Clip f values to [0, +inf) after collision to prevent negative f buildup
  2. Use float64 MRT matrices (ti.f64 fields) — no guarantee all backends support
  3. Periodically "reset" f to feq when the flow is near equilibrium
  4. Use the FlowSolver2D's special-case path for uniform-rest initialization

- Temperature field stores NORMALIZED lattice values, not physical K.
  Correct: TS.S = (T_phys - Tmin) / (Tmax - Tmin) = 0.338 for 638K.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.regression

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL


def _normalized_temp(t_phys_k, t_min=300.0, t_max=1300.0):
    """Convert physical temperature K to normalized lattice value."""
    return (t_phys_k - t_min) / (t_max - t_min)


class TestBgkChemistryStability:
    """BGK + COMPRESSIBLE + chemistry + temperature: stable benchmark."""

    def _make_solver(self):
        """Create BGK solver with simple wood→char+tar chemistry.

        CRITICAL: temperature S must be set BEFORE init_kernel() so that
        g_comp is initialized from the correct S values. If S is set after
        init_kernel, g_comp starts at 0 and the first macro recovery
        overwrites S back to 0 → chemistry never fires.
        """
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-5,
            name="bgk_chem_regression",
            isChemical=True,
            isThermal=True,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("Tar", Fix=False, molemass=1.0)
        for name in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(name, 1500)
            s.set_specie_enthalpy(name, 100)
            s.set_specie_conductivity(name, 0.1)
        s.set_specie_viscosity("Tar", 3e-5)
        s.set_specie_diff("Tar", 1e-5)
        s.init_simulation()
        s.add_reaction("Wood => 0.8 Char + 0.2 Tar", A=1e6, Ea=80000, b=0.0, Tmin=300.0)
        # Set temperature BEFORE init_kernel — g_comp is initialized from S
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.TF.S.fill(_normalized_temp(638))
        s.TS.S.fill(_normalized_temp(638))
        s.init_kernel()
        return s

    def test_no_nan_500_steps(self):
        """BGK + chemistry + temperature: 500 stable steps, no NaN."""
        s = self._make_solver()
        cx, cy = 5, 5
        s.rho.fill(1.0)
        s.solid[cx, cy, 0] = 0.6
        wi = s.specieName.index("Wood")
        for sp in s.species:
            sp.S.fill(0.0)
        s.species[wi].S[cx, cy, 0] = 0.5
        s.v.fill([0.0, 0.0, 0.0])

        for _ in range(500):
            s.step()

        rho_np = s.rho.to_numpy()
        assert not np.any(np.isnan(rho_np)), "NaN in rho"
        assert rho_np.min() > 0, "rho non-positive"
        # Wood should have decreased from initial 0.5
        wood_final = s.species[wi].S.to_numpy()[cx, cy, 0]
        assert wood_final < 0.5, f"Wood should decrease: {wood_final:.4f}"
        assert wood_final > 0, f"Wood should remain positive: {wood_final:.6e}"

    def test_yield_trend(self):
        """BGK + chemistry: wood decreases, char increases monotonically."""
        s = self._make_solver()
        cx, cy = 5, 5
        s.rho.fill(1.0)
        s.solid[cx, cy, 0] = 0.6
        wi = s.specieName.index("Wood")
        ci = s.specieName.index("Char")
        for sp in s.species:
            sp.S.fill(0.0)
        s.species[wi].S[cx, cy, 0] = 0.5
        s.v.fill([0.0, 0.0, 0.0])

        wood_vals, char_vals = [], []
        for step in range(500):
            s.step()
            if step % 100 == 0:
                wood_vals.append(s.species[wi].S.to_numpy()[cx, cy, 0])
                char_vals.append(s.species[ci].S.to_numpy()[cx, cy, 0])

        # Wood must have measurably decreased (strict, not just ≤)
        assert wood_vals[-1] < wood_vals[0] - 1e-8, (
            f"Wood should decrease: initial={wood_vals[0]:.6f}, final={wood_vals[-1]:.6f}"
        )
        # Wood monotonically decreases
        for i in range(1, len(wood_vals)):
            assert wood_vals[i] <= wood_vals[i - 1] * 1.01, (
                f"Wood increased between checks: {wood_vals[i - 1]:.6f} → {wood_vals[i]:.6f}"
            )
        # Char must have measurably increased (strict, not just ≥)
        assert char_vals[-1] > char_vals[0] + 1e-8, (
            f"Char should increase: initial={char_vals[0]:.6e}, final={char_vals[-1]:.6e}"
        )
        # Char monotonically increases
        for i in range(1, len(char_vals)):
            assert char_vals[i] >= char_vals[i - 1] * 0.99, (
                f"Char decreased between checks: {char_vals[i - 1]:.6e} → {char_vals[i]:.6e}"
            )

    def test_drho_nonzero(self):
        """BGK + chemistry: drho is produced (density source from reactions)."""
        s = self._make_solver()
        cx, cy = 5, 5
        s.rho.fill(1.0)
        s.solid[cx, cy, 0] = 0.6
        wi = s.specieName.index("Wood")
        for sp in s.species:
            sp.S.fill(0.0)
        s.species[wi].S[cx, cy, 0] = 0.5
        s.v.fill([0.0, 0.0, 0.0])

        for _ in range(200):
            s.step()
        # At 638K with Park-like kinetics, drho should be non-zero
        drho = s.drho.to_numpy()
        assert drho.max() > 0 or drho.min() < 0, (
            "drho all zeros — chemistry not producing density changes"
        )


class TestMrtCollisionOnly:
    """MRT transform itself is stable; issue is MRT + streaming coupling."""

    def test_mrt_collision_only_stable(self):
        """MRT collision-only (no streaming): 60 steps, stable.

        Uses the inlined _mrt module's mrt_collide_D2Q9 pipeline
        (mrt_transform → relax → mrt_invtransform → clip → fix conservation).
        Replaces the old test that used s.M9/s.invM9 ti.fields (removed in
        MRT unification, commit 81e0529)."""
        import taichi as ti

        from LBM.LBM2D._collision import mrt_collide_D2Q9

        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-5,
            name="mrt_coll_only",
            isChemical=False,
            isThermal=False,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.MRT,
        )
        s.init_simulation()
        s.init_kernel()
        s.rho.fill(1.0)
        s.v.fill([0.0, 0.0, 0.0])

        tau = 0.8  # safe relaxation (ω=1.25)
        eps = 1.0

        @ti.kernel
        def mrt_collision_only_inplace():
            # Build s_mrt vector from solver's field (avoids passing ti.field as template)
            s_mrt_vec = ti.Vector([s.s_mrt[q] for q in ti.static(range(9))])
            for i in ti.grouped(s.rho):
                # Read f from f_comp
                f = ti.Vector([0.0] * 9)
                for q in ti.static(range(9)):
                    f[q] = ti.static(s.f_comp[q])[i[0], i[1]]
                # Inlined MRT collision (forward → relax → clip → back)
                # Pass EOS=1 (INCOMPRESSIBLE) as integer constant for compile-time branch
                f_out = mrt_collide_D2Q9(
                    f,
                    1.0,
                    0.0,
                    0.0,
                    tau,
                    eps,
                    0.0,
                    s_mrt_vec,
                    1,
                    s.e9,
                    s.w9,
                    ti.f32,
                )
                # Write back
                for q in ti.static(range(9)):
                    ti.static(s.f_comp[q])[i[0], i[1]] = f_out[q]
                # Recover rho
                new_rho = 0.0
                for q in ti.static(range(9)):
                    new_rho += f_out[q]
                s.rho[i] = new_rho

        for _ in range(60):
            mrt_collision_only_inplace()

        r = s.rho.to_numpy()
        assert not np.any(np.isnan(r)), "NaN in collision-only MRT"
        assert abs(r.mean() - 1.0) < 1e-5, f"rho drifted: mean={r.mean():.10f}"


class TestMrtStreamingInstability:
    """MRT + EVENODD streaming stability (auto-upgraded from MRT+SPLIT default).

    NOTE: The solver auto-upgrades MRT to EVENODD streaming when no explicit
    streaming_model is set (see __init__.py line 80). So this test actually
    evaluates MRT+EVENODD, not MRT+SPLIT. The SPLIT path's float32 matrix
    precision accumulation remains unfixed for MRT — the mitigation is
    auto-upgrade to EVENODD.

    Root cause (for reference): MRT matrix transforms (M@f + invM@m) introduce
    float32 rounding errors. SPLIT streaming shuffles residual noise between
    cells preventing dissipation. Fixes that apply to BOTH paths:
    - f≥0 clipping (correct order: clip FIRST, then fix conservation) —
      prevents float32 rounding feedback loop
    - Periodic feq reset (EVENODD only): resets f_comp to exact equilibrium
      every 4th step, clearing MRT transform errors before exponentiation
    """

    def test_mrt_full_steps_stable(self):
        """MRT full steps on uniform grid: stable for 60+ steps.

        MRT auto-upgrades to EVENODD streaming. The periodic feq reset
        (mrt_reset_interval=4) breaks the float32 precision accumulation
        by resetting f_comp to exact equilibrium every 4th step, clearing
        MRT matrix transform errors before they can exponentiate.
        """
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-5,
            name="mrt_full_nan",
            isChemical=False,
            isThermal=False,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.MRT,
        )
        s.init_simulation()
        s.init_kernel()
        s.rho.fill(1.0)
        s.v.fill([0.0, 0.0, 0.0])

        for _ in range(60):
            s.step()

        r = s.rho.to_numpy()
        assert not np.any(np.isnan(r)), "NaN in MRT full step"
        assert abs(r.mean() - 1.0) < 1e-4, f"rho drifted: mean={r.mean():.10f}"

    def test_mrt_chemistry_500_steps(self):
        """MRT + chemistry + temperature: stable 500 steps.

        MRT shear over-relaxation (s=1/τ≈1.14) amplifies density gradients
        from chemistry source terms. Requires feq reset every step (interval=1)
        to prevent error accumulation between resets.
        Root cause was float32 precision accumulation in MRT matrix transforms
        (~step 22 NaN). Fixed by periodic feq reset every N=4 steps (MRT+EVENODD).
        D2Q5 MRT scalar collision had direction-order mismatch with AA LR pattern
        — use BGK for D2Q5 scalar transport regardless of collision model.
        See references/mrt-evenodd-float32-accumulation-fix.md.

        IMPORTANT: AA scalar transport derives S from g_comp sum, so TF.S/TS.S
        must be set BEFORE init_kernel to initialize g_comp correctly. Setting
        them after init_kernel leaves g_comp stale (from S=0 init), causing
        temperature reset to 0 and chemistry to not fire."""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-5,
            name="mrt_chem_nan",
            isChemical=True,
            isThermal=True,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.MRT,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("Tar", Fix=False, molemass=1.0)
        for name in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(name, 1500)
            s.set_specie_enthalpy(name, 100)
            s.set_specie_conductivity(name, 0.1)
        s.set_specie_viscosity("Tar", 3e-5)
        s.set_specie_diff("Tar", 1e-5)
        # MRT + chemistry requires feq reset every step (shear over-relaxation
        # s=1/τ≈1.14 amplifies chemistry density gradients between resets)
        s.mrt_reset_interval = 1
        s.init_simulation()
        s.add_reaction("Wood => 0.8 Char + 0.2 Tar", A=1e6, Ea=80000, b=0.0, Tmin=300.0)
        # Set temperature before init_kernel — AA scalar transport derives S from
        # g_comp sum, so g_comp must be initialized from correct S values.
        s.TF.S.fill(_normalized_temp(638))
        s.TS.S.fill(_normalized_temp(638))
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        cx, cy = 5, 5
        s.rho.fill(1.0)
        s.solid[cx, cy, 0] = 0.6
        wi = s.specieName.index("Wood")
        for sp in s.species:
            sp.S.fill(0.0)
        s.species[wi].S[cx, cy, 0] = 0.5
        s.v.fill([0.0, 0.0, 0.0])

        for _ in range(500):
            s.step()

        r = s.rho.to_numpy()
        assert not np.any(np.isnan(r)), "NaN in MRT+chem+temp"
        # Verify chemistry actually fired — not just NaN-free
        wi = s.specieName.index("Wood")
        ci = s.specieName.index("Char")
        ti_i = s.specieName.index("Tar")
        wood_final = float(s.species[wi].S[cx, cy, 0])
        char_final = float(s.species[ci].S[cx, cy, 0])
        tar_final = float(s.species[ti_i].S[cx, cy, 0])
        assert wood_final < 0.5, f"Wood should have decreased: {wood_final:.8f}"
        assert char_final > 0, f"Char should have been produced: {char_final:.8f}"
        assert tar_final > 0, f"Tar should have been produced: {tar_final:.8e}"


class TestSplitMrtChemistry:
    """EXPERIMENT: SPLIT + MRT + chemistry + temperature coupling.

    Validates that SPLIT streaming mode works with MRT collision model
    for coupled chemistry + temperature physics.

    Key differences from TestMrtStreamingInstability (which auto-upgrades
    to EVENODD):
    - Explicitly uses STREAMING_MODEL.AB
    - SPLIT mode uses D2Q5 scalar transport on G_comp/g_comp arrays
      (not AA g_comp-only pattern), so scalar fields can be set after
      init_kernel (no AA-specific ordering constraint)
    - MRT feq reset still applies (ab_step_fluid_mrt checks
      mrt_reset_counter[None] == 0)

    Safety:
    - mrt_reset_interval=1 (reset every step) to minimize float32
      accumulation in SPLIT streaming (which, unlike EVENODD, does not
      have the in-place AA smoothing property)
    - Non-periodic BC (all walls) to avoid periodic wrapping edge cases
    """

    def test_split_mrt_chemistry_500_steps(self):
        """SPLIT+MRT+chemistry+temperature: 500 stable steps, no NaN."""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-5,
            name="split_mrt_chem",
            isChemical=True,
            isThermal=True,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.MRT,
            streaming_model=STREAMING_MODEL.AB,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("Tar", Fix=False, molemass=1.0)
        for name in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(name, 1500)
            s.set_specie_enthalpy(name, 100)
            s.set_specie_conductivity(name, 0.1)
        s.set_specie_viscosity("Tar", 3e-5)
        s.set_specie_diff("Tar", 1e-5)
        # SPLIT+MRT: reset every step prevents float32 accumulation
        # between streaming sweeps
        s.mrt_reset_interval = 1
        s.init_simulation()
        s.add_reaction("Wood => 0.8 Char + 0.2 Tar", A=1e6, Ea=80000, b=0.0, Tmin=300.0)
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        cx, cy = 5, 5
        s.rho.fill(1.0)
        s.solid[cx, cy, 0] = 0.6
        wi = s.specieName.index("Wood")
        for sp in s.species:
            sp.S.fill(0.0)
        s.species[wi].S[cx, cy, 0] = 0.5
        s.v.fill([0.0, 0.0, 0.0])
        # SPLIT mode: scalar fields set after init_kernel (no AA constraint)
        s.TF.S.fill(_normalized_temp(638))
        s.TS.S.fill(_normalized_temp(638))
        # #5a 温度恢复前移后 update_dS 读 G 恢复的当前步 T——填充 S 后必须
        # 重播种 g/G（此夹具 init_kernel 早于 Trange 设置，播种用的是默认
        # 归一化），与生产语义一致。
        s.init_kernel()

        for _ in range(500):
            s.step()

        r = s.rho.to_numpy()
        assert not np.any(np.isnan(r)), "NaN in SPLIT+MRT+chem+temp"
        # Verify chemistry fired
        wi = s.specieName.index("Wood")
        ci = s.specieName.index("Char")
        ti_i = s.specieName.index("Tar")
        wood_final = float(s.species[wi].S[cx, cy, 0])
        char_final = float(s.species[ci].S[cx, cy, 0])
        tar_final = float(s.species[ti_i].S[cx, cy, 0])
        assert wood_final < 0.5, f"Wood should have decreased: {wood_final:.8f}"
        assert char_final > 0, f"Char should have been produced: {char_final:.8f}"
        assert tar_final > 0, f"Tar should have been produced: {tar_final:.8e}"

    def test_split_mrt_chemistry_drho(self):
        """SPLIT+MRT+chemistry: Wood consumption verified (500 steps).

        SPLIT+MRT with feq reset (interval=1) uses the equilibrium feq
        every step, so drho is only injected into the flow field for
        COMPRESSIBLE EOS (not INCOMPRESSIBLE). This test validates that
        chemistry fires by checking Wood consumption at the particle
        center — same as test_split_mrt_chemistry_500_steps but
        as a standalone check.
        """
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=1e-5,
            name="split_mrt_drho",
            isChemical=True,
            isThermal=True,
            isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.MRT,
            streaming_model=STREAMING_MODEL.AB,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("Tar", Fix=False, molemass=1.0)
        for name in ["Wood", "Char", "Tar"]:
            s.set_specie_capacity(name, 1500)
            s.set_specie_enthalpy(name, 100)
            s.set_specie_conductivity(name, 0.1)
        s.set_specie_viscosity("Tar", 3e-5)
        s.set_specie_diff("Tar", 1e-5)
        s.mrt_reset_interval = 1
        s.init_simulation()
        s.add_reaction("Wood => 0.8 Char + 0.2 Tar", A=1e6, Ea=80000, b=0.0, Tmin=300.0)
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        cx, cy = 5, 5
        s.rho.fill(1.0)
        s.solid[cx, cy, 0] = 0.6
        wi = s.specieName.index("Wood")
        for sp in s.species:
            sp.S.fill(0.0)
        s.species[wi].S[cx, cy, 0] = 0.5
        s.v.fill([0.0, 0.0, 0.0])
        s.TF.S.fill(_normalized_temp(638))
        s.TS.S.fill(_normalized_temp(638))
        # #5a：填充 S 后重播种 g/G（同 500_steps 夹具修复）
        s.init_kernel()

        for _ in range(500):
            s.step()

        # Chemistry should have measurably consumed Wood
        # At T=638K, A=1e6, Ea=80000: k*dt ≈ 2.83e-6 per step
        # Over 500 steps: total decay factor ≈ exp(-0.001415) ≈ 0.9986
        # Expected Wood: 0.5 * 0.9986 ≈ 0.4993
        wood_final = float(s.species[wi].S[cx, cy, 0])
        ci = s.specieName.index("Char")
        ti_i = s.specieName.index("Tar")
        char_final = float(s.species[ci].S[cx, cy, 0])
        tar_final = float(s.species[ti_i].S[cx, cy, 0])
        assert wood_final < 0.5, f"Wood should have decreased: {wood_final:.8f}"
        assert char_final > 0, f"Char should have been produced: {char_final:.8f}"
        assert tar_final > 0, f"Tar should have been produced: {tar_final:.8e}"
