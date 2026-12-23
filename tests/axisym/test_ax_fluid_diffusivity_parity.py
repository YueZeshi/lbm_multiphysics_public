"""CONSTANT vs DERIVED fluid thermal diffusivity: parity across the substep boundary.

Why this is pinned ( OF macro-TGA benchmark §5(d)/§11/§12): the pore-gas
κ caliber defect is FAMILY-WIDE — `LBM_ax/_flow.py::_fluid_diffusivity` and
`common/_thermal_base.py::fluid_diff_coefficient` share the semantics

    CONSTANT:  D = alpha            (physical m²/s; no porosity, no density factor)
    DERIVED:   D = k(T) / (cp(T)·rho)

and DERIVED is exactly OpenFOAM's `alphaEff = kappa/cp` acting on `he`.  The park
family's fix is therefore to stop hand-writing alpha and give the physical
conductivity instead, i.e. `thermalDiff: {type: derived}` + `conductivity`.

But the migration is NOT a no-op: the radial-FV substeps used to be armed only
from the CONSTANT attribute (the host cannot know a temperature-dependent
d_lu), so a DERIVED config at out-of-window d_lu lost its substep coverage and
re-entered the growing period-2 radial mode that substepping was invented to
suppress.  `_reference_runtime_dlu` closes that gap by restating the kernel
expression on the host at the reference state.  Both halves are pinned here:

* in-window (d_lu=0.04, m=1 both legs) the two models agree to f32 noise —
  this is the equivalence the migration relies on;
* out-of-window (d_lu=0.40) both legs arm m=2, and the DERIVED leg tracks the
  CONSTANT leg instead of blowing up.

The host-side numbers (per-family d_lu, substep counts, and which families the
CFL advisory can honestly classify) are pinned separately, without stepping.

Fixture: source-free porous column, TF seeded with a RADIAL no-flow-wall mode
J0(3.8317·r/R) (so the per-link closure AND the independent substep flux kernel
both carry the signal), gas-solid exchange and radiation switched off.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import (
    BC,
    BC_FLOW,
    COLLISION_MODEL,
    CONDUCTIVITY_MODEL,
    STREAMING_MODEL,
    THERMO_MODEL,
)

pytestmark = pytest.mark.slow

DX, DT = 5e-4, 1e-3
CP, RHO = 1000.0, 1.0
T_REF, AMP = 500.0, 20.0


def _j0(x):
    term = np.ones_like(np.asarray(x, dtype=float))
    s = term.copy()
    for k in range(40):
        term = term * -(x * x) / (4.0 * (k + 1) * (k + 1))
        s = s + term
    return s


def _build(alpha_lu: float, derived: bool, kappa_poly: bool = False, nr=17, nz=32):
    """Porous column, no sources: TF evolves by its own diffusivity only.

    ``derived`` selects kappa = alpha·cp·rho instead of a handwritten alpha, so
    the collision sees the same physical diffusivity on both legs; only the
    host-side substep arming knows which model was asked for.  ``kappa_poly``
    feeds that same kappa in as a T-independent polynomial, which only reaches
    the kernel if the shared setter's ``conductivity_model`` name is bridged."""
    s = LBM2DAxialSolver(
        Lx=float(nr - 1) * DX, Ly=float(nz) * DX, nz=nz, dx=DX, dt=DT,
        isThermal=True, isChemical=False, isPoro=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 0.02
    s.rho.fill(RHO)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.set_solid_Trange([300.0, 2000.0])
    s.set_fluid_Trange([300.0, 2000.0])
    s.set_solid_thermal_diff(2e-7)
    s.set_solid_capacity(1500.0)
    s.set_solid_conductivity(0.20487)
    if derived:
        k = alpha_lu * CP * RHO
        if kappa_poly:
            s.set_fluid_conductivity_poly([k, 0.0, 0.0, 0.0, 0.0])
        else:
            s.set_fluid_conductivity(k)
        s.set_fluid_capacity(CP)
        s.set_fluid_thermal_diff_derived()
    else:
        s.set_fluid_thermal_diff(alpha_lu)
        s.set_fluid_capacity(CP)
    s.set_porous_solid(np.ones((s.nr, s.nz), dtype=np.float32), 0.4, 400.0, 0.0, 0.0)
    s.TS_exchangeSurface.fill(0.0)
    s.TS_exchangeCoef.fill(0.0)
    for face in range(4):
        s.set_TS_BC(face, BC.periodic if face in (2, 3) else BC.zeroGradient)
        s.set_TF_BC(face, BC.periodic if face in (2, 3) else BC.zeroGradient)
    prof = np.repeat((T_REF + AMP * _j0(3.8317059702075125
                                        * (np.arange(s.nr) + 0.5) * DX
                                        / (nr * DX)))[:, None], s.nz, axis=1)
    prof = prof.astype(np.float32)
    s.init_field(s.TF_S, s.TF.get_normalized_value(prof))
    s.init_field(s.TS_S, s.TS.get_normalized_value(T_REF))
    s.init_simulation()
    s.set_time_lattice(1.0)
    return s


def _ulp(T: float) -> float:
    """One f32 spacing at the field's own magnitude (the parity floor)."""
    return float(np.spacing(np.float32(T)))


# The parity numerator is a handful of ulps of a ~500 K field, so the bound is
# stated in ulps (ledger A10: a tolerance must sit above its own quantization
# floor).  Measured across trees: 6 ulp on this module's own branch tip
# (58f9d3b6) vs 12 ulp on merged develop — and the move is entirely in the
# CONSTANT leg (its cell sums shift by ~16 ulp while the DERIVED leg is stable
# to 8 digits), i.e. the merged `_flow.py` changed the kernel's statement
# sequence and LLVM re-packed the f32 arithmetic (AGENTS: "生产内核零接触是硬
# 约束").  The old bare-relative `2e-5` gate sat below that floor and flipped
# red with zero physics change; 40 ulp keeps ~3x headroom over the worst
# reading while still being 4 orders under the 13.3 K signal, so a real
# DERIVED/CONSTANT model mismatch (K-scale) cannot pass it.
ULP_BOUND = 40.0


def _drift_vs_constant(alpha, steps, **build_kw):
    """(relative, residual-amplitude, absolute) TF-field drift of a DERIVED leg.

    The relative number divides by the DECAYED residual of the constant leg, so
    it grows on its own as the mode dies out; the absolute number is the one
    that measures model agreement (f32 ulp class at 500 K = 3e-5 K).
    """
    const = _build(alpha, derived=False)
    other = _build(alpha, derived=True, **build_kw)
    for _ in range(steps):
        const.step()
        other.step()
    a = const.TF.get_physical_value(const.TF_S.to_numpy())
    b = other.TF.get_physical_value(other.TF_S.to_numpy())
    assert np.isfinite(a).all() and np.isfinite(b).all()
    raw = float(np.abs(a - b).max())
    scale = float(np.abs(a - T_REF).max())
    return raw / max(scale, 1e-12), scale, raw


def test_derived_matches_constant_inside_cfl_window():
    """kappa = alpha·cp·rho reproduces the CONSTANT alpha field when m=1 both legs."""
    alpha = 1e-5  # d_lu = 0.04, inside the closure window (m=1 on both legs)
    err, scale, raw = _drift_vs_constant(alpha, 200)
    assert raw < ULP_BOUND * _ulp(T_REF + AMP), (
        f"alpha={alpha:g}: absolute drift {raw:.3e} K = "
        f"{raw / _ulp(T_REF + AMP):.1f} ulp (bound {ULP_BOUND:g})")
    # The radial mode must actually have decayed, else "identical" is trivial.
    assert scale < 0.9 * AMP


def test_polynomial_kappa_reaches_the_kernel():
    """A T-independent polynomial kappa == the same constant kappa.

    Only true once `conductivity_model` (what the shared setters write) is
    bridged to the ax `TF_cond_model`; before that POLYNOMIAL silently ran as
    CONSTANT on the stored default kappa.
    """
    err, scale, raw = _drift_vs_constant(1e-5, 60, kappa_poly=True)
    assert raw < ULP_BOUND * _ulp(T_REF + AMP), (
        f"polynomial kappa absolute drift {raw:.3e} K = "
        f"{raw / _ulp(T_REF + AMP):.1f} ulp (bound {ULP_BOUND:g})")
    # A never-bridged model switch ran CONSTANT on the stored default kappa
    # (alpha 2.58e-5 vs the asked-for 1e-5) — that is a K-scale field
    # difference, orders above the ulp bound above.


def test_mixture_conductivity_is_rejected_on_fluid():
    """ax 流体核没有 MIXTURE κ 消费者 —— 显式拒绝而不是静默跑常数。"""
    s = LBM2DAxialSolver(Lx=1e-3, Ly=1e-3, nz=4, dx=DX, dt=DT, isThermal=False,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    with pytest.raises(NotImplementedError):
        s.set_fluid_conductivity_mixture()


def test_mixture_conductivity_is_implemented_on_solid():
    """固相 MIXTURE κ **已实现**（`763a78be`）⇒ 不得再拒绝。

    链路 = 继承的 `SharedIOMixin` setter 写 `TS.conductivity_model` →
    `_MODEL_ATTRS` 桥到 `TS_cond_model` → `_step_sources._solid_diffusivity` 的
    MIXTURE 分支用 `fix_mass_weighted` 按 `_fix_cond` 加权。develop 一侧
    早先的 `NotImplementedError` 桩写于「ax 无对应实现」的判断下，该判断已
    过时并在本分支删除（桩的实际效果是让所有 `conductivity.type: mixture`
    固相配置炸掉）。加权数值本身的门在 `test_ax_solid_mixture.py`。
    """
    s = LBM2DAxialSolver(Lx=1e-3, Ly=1e-3, nz=4, dx=DX, dt=DT, isThermal=True,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.set_solid_cond_species({"wood": 0.25, "intermediate": 0.2, "char": 0.2})
    s.set_solid_conductivity_mixture()
    assert float(s.TS_cond_model) == float(CONDUCTIVITY_MODEL.MIXTURE)


def test_derived_inherits_substep_arm():
    """Out of the CFL window BOTH models arm m = ceil(4*d_lu) radial substeps.

    This is the §11.a (2) fix: the host restates the kernel's DERIVED expression
    at the reference state (kappa/cp, worst over the normalisation band) instead
    of giving up on a temperature-dependent d_lu, so migrating a park leg from
    `thermalDiff: {type: constant}` to `{type: derived}` + the equivalent kappa
    cannot silently drop the coverage that keeps the closure stable.
    """
    alpha = 1e-4  # d_lu = alpha*dt/dx^2 = 0.40 at DX=5e-4 / DT=1e-3
    const = _build(alpha, derived=False)
    der = _build(alpha, derived=True)
    assert const._scalar_substep_counts()["TF"] == 2
    assert der._scalar_substep_counts()["TF"] == 2
    # ... and the number it armed from is the one the CONSTANT leg used.
    assert der._reference_runtime_dlu()["TF"] == pytest.approx(
        const._scalar_dlu_table()["TF"], rel=1e-9
    )
    # The stale constructor default must NOT reach the table for a runtime model.
    assert "TF" not in der._scalar_dlu_table()


def test_armed_derived_leg_tracks_constant_leg_out_of_window():
    """The migrated (DERIVED) leg at d_lu = 0.40 stays stable AND identical.

    Before the arming fix this leg ran m = 1, i.e. it ran the un-substepped
    closure whose period-2 blow-up at this d_lu is pinned (at nr = 33) by
    `test_ax_scalar_subcycle.py::test_out_of_window_z_mode_stabilised_and_transport_preserved`.
    Equality with the substepped CONSTANT leg to a couple of f32 ulp is what
    carries that evidence over to the runtime model.  Measured on the absolute
    scale (3e-5 K is one ulp at 500 K), because the relative one divides by a
    residual that has already decayed ~60x.
    """
    _, scale, raw = _drift_vs_constant(1e-4, 200)
    assert raw < 1e-3, f"derived vs constant field difference at d_lu=0.40: {raw:.3e} K"
    assert scale < 0.9 * AMP  # the mode really decayed, it did not just sit


# A negative control was tried here (same fixture with the counts pinned to
# m = 1, expecting the period-2 growth): at nr = 17 it decays cleanly for 500
# steps (0.34 K residual where the armed leg sits at 0.35), so an
# un-substepped leg cannot be detected in THIS fixture and a control here would
# be theatre.  The violation is resolution-dependent, as the eigenvalue window
# d_lu*(Lam_r+Lam_z) <= 2 says it must be (|Lam|max = 3.995 measured at nr = 33,
# scripts/experiments/ax_radial_fv_eigenvalues.py) — the destabilising regime is
# pinned at nr = 33 by test_ax_scalar_subcycle.py, not here.


# ── host-side reference-state evaluation (no stepping, no JIT) ──────────────
FT = DT / DX**2  # lattice diffusion-number factor of the production scale


def test_runtime_dlu_is_the_kernel_expression_at_reference_state():
    """d_lu(TF, derived) = kappa/cp * dt/dx^2, worst over the normalisation band.

    The kernel divides by the LATTICE density (rho_lu = 1 here, the F21
    volumetric-capacity convention), so kappa = alpha*cp must reproduce the
    CONSTANT alpha exactly rather than alpha*rho_physical."""
    alpha = 1e-4
    der = _build(alpha, derived=True)
    assert der._reference_runtime_dlu()["TF"] == pytest.approx(alpha * FT, rel=1e-9)
    # A kappa that grows with T is bounded by its value at the TOP of the band.
    der.set_fluid_conductivity_poly([0.05, 1e-4, 0.0, 0.0, 0.0])
    top = der.TF_v_ref + der.TF_v_scale
    expect = (0.05 + 1e-4 * top) / CP * FT
    got = der._reference_runtime_dlu()["TF"]
    assert got == pytest.approx(expect, rel=1e-9)
    assert got > 0.25 and der._scalar_substep_counts()["TF"] == int(np.ceil(4 * expect))


def test_min_solid_density_ignores_fluid_cells():
    """The TS bound uses the thinnest SOLID cell, never an EPS-clamped fluid one.

    `_solid_diffusivity` divides by `max(rhos, EPS)`, so a pure-fluid cell would
    report an astronomically large d_lu and arm millions of substeps; the
    closure never books a link with a fluid endpoint, so those cells are out of
    the bound by construction."""
    der = _build(1e-5, derived=True)
    solid = np.ones((der.nr, der.nz), dtype=np.float32)
    rhos = np.full((der.nr, der.nz), 400.0, dtype=np.float32)
    solid[5:, :] = 0.0
    rhos[5:, :] = 0.0
    solid[3, 3] = 0.02
    rhos[3, 3] = 8.0
    der.solid.from_numpy(solid)
    der.rhos.from_numpy(rhos)
    der._min_solid_density_cache = None
    assert der._min_solid_density() == pytest.approx(8.0, rel=1e-6)
    der.set_solid_thermal_diff_derived()
    expect = 0.20487 / (1500.0 * 8.0) * FT
    assert der._reference_runtime_dlu()["TS"] == pytest.approx(expect, rel=1e-6)
    # Evolution makes rhos fall, so the recorded value is only a lower bound:
    # the family is then honestly reported as un-bountable (m stays 1).
    der.poro_evo = True
    assert "TS" not in der._reference_runtime_dlu()
    assert der._scalar_substep_counts()["TS"] == 1


@pytest.mark.parametrize("tag,break_it", [("TF", "mixture_cp"), ("TS", "rosseland")])
def test_unbountable_family_is_named_not_silently_blind(tag, break_it, caplog):
    """A runtime model the host cannot evaluate must SHOW UP in the advisory.

    The failure mode being retired is the blind one: `_scalar_dlu_table` used to
    print the constructor default for a DERIVED family, which read as "inside
    the window" and warned about nothing."""
    s = _build(1e-4, derived=True)
    if break_it == "mixture_cp":
        s.TF_capacity_model = THERMO_MODEL.MIXTURE
    else:
        s.TS_rosseland_model = True
        s.set_solid_thermal_diff_derived()
    assert tag not in s._reference_runtime_dlu()
    assert s._scalar_substep_counts()[tag] == 1
    with caplog.at_level(logging.WARNING, logger="LBM.LBM_ax._io"):
        s._warn_scalar_closure_cfl()
    msgs = [r.getMessage() for r in caplog.records]
    assert any("cannot evaluate" in m and tag in m for m in msgs), msgs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ti.init(arch=ti.cpu)
    test_derived_matches_constant_inside_cfl_window()
    test_polynomial_kappa_reaches_the_kernel()
    test_mixture_conductivity_is_rejected_on_fluid()
    test_mixture_conductivity_is_implemented_on_solid()
    test_derived_inherits_substep_arm()
    test_armed_derived_leg_tracks_constant_leg_out_of_window()
    test_runtime_dlu_is_the_kernel_expression_at_reference_state()
    test_min_solid_density_ignores_fluid_cells()
    print("derived/constant parity passed")
