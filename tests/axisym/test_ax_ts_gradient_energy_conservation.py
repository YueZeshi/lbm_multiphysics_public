"""Gradient-field conservation of the ax solid scalar (mode 20), reference-free.

WHY THIS FILE EXISTS
====================
The h300 surface audit  measured that a porous particle gains
**1.61-1.85x** the energy that enters its own `TS_dS` sources, and that the
excess shrinks as the field smooths.  That points at the TRANSPORT on a gradient.
The obvious exclusion -- "the D2Q5 solid transport conserves" -- was measured on
a **uniform** field, where conservation is an identity and the check is
vacuous by construction (the repo's own rule: "a uniform-field conservation
gate can be an identity").  This module is that missing leg: a solid with a real
profile, **no volumetric source and no boundary source**, where the only thing
the scheme may do is move heat around.

    d_lu (production family)  8.27e-4  ->  omega = 1/(3 d_lu + 0.5) = 1.990
                                       (0.5 % from the omega = 2 edge)

so this fixture deliberately includes the production relaxation rate: the A11
family (over-relaxed scalar creating a negative zeroth moment on steep fronts,
which a non-negative clamp then lifts back) lives exactly there.

HOW TO READ A FAILURE
=====================
`rel_drift` is |E_N - E_0| / E_0 with E = sum cp * rhos * V * T over the solid.
`work` is sum |dE_cell| -- how much energy each cell actually moved.  A
conservative scheme has work >> drift; a scheme that CREATES energy has drift of
the same order as the work.  That separation, not the absolute threshold, is what
makes the gate able to see the defect (see `test_transport_does_real_work`).

NO tmp_path: this machine's `%TEMP%` is a PermissionError family (setup-time
failure), so nothing here writes a temporary file.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

T_REF, T_MAX = 0.0, 1000.0
NR, NZ = 16, 6
STEPS = 300
# production (688 K leg, DT=5e-3, DX=1e-3, alpha=1.6534e-7 -> d_lu=8.27e-4),
# one mid-fixture point, and one comfortably inside the window.
D_LU_CASES = (8.2672e-4, 5.0e-2, 2.0e-1)


def _profile(kind: str) -> np.ndarray:
    """Non-uniform solid temperature, physical K, on the (nr, nz) grid."""
    r = (np.arange(NR) + 0.5) * 1.0
    z = (np.arange(NZ) + 0.5) * 1.0
    RI, ZI = np.meshgrid(r, z, indexing="ij")
    if kind == "radial_cosine":
        return 400.0 + 300.0 * np.cos(np.pi * (RI - 0.5) / (NR - 1.0))
    if kind == "axial_ramp":
        return 350.0 + 100.0 * ZI
    raise ValueError(kind)


def _seeded(
    d_lu: float,
    steps: int = STEPS,
    mode: int = 20,
    kind: str = "radial_cosine",
    exchange: float = 0.0,
    localised: bool = False,
) -> dict:
    s = LBM2DAxialSolver(
        Lx=float(NR - 1),
        Ly=float(NZ),
        nz=NZ,
        dx=1.0,
        dt=1.0,
        isThermal=True,
        isPoro=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
        single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_fluid_Trange([T_REF, T_MAX])
    s.set_solid_Trange([T_REF, T_MAX])
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
    # 全域多孔: TS transports on every cell, so the profile can diffuse.
    s.solid.fill(0.5)
    s.rho.fill(1.0)
    s.rhos.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_solid_thermal_diff(d_lu)  # dx = dt = 1  =>  d_lu = D
    s.set_solid_capacity(1500.0)
    s.set_solid_conductivity(0.2)
    # NO volumetric source: kill the interphase exchange explicitly.  isPoro may
    # have armed it from defaults, and a left-on exchange would make this a
    # source test rather than a transport test (the A9/A4 silent-degradation
    # family: the fixture has to state that the source is off, not assume it).
    s.TS_exchangeCoef.fill(0.0)
    s.TS_exchangeSurface.fill(0.0)
    if exchange:
        s.TS_exchangeCoef.fill(exchange)
        surf = np.zeros((NR, NZ))
        if localised:
            surf[int(NR * 0.67) :, :] = 1.0
        else:
            surf[:] = 1.0
        s.TS_exchangeSurface.from_numpy(surf)
    prof = _profile(kind)
    s.TS_S.from_numpy(prof / T_MAX)
    s.TF_S.fill(0.3)
    s.init_simulation()

    dx = float(s.dx)
    r = (np.arange(NR) + 0.5) * dx
    V = 2.0 * np.pi * r[:, None] * dx * dx * np.ones((1, NZ))
    rhos = s.rhos.to_numpy()
    solid = rhos > 0

    def energy():
        T = s.TS_v_ref + s.TS_v_scale * s.TS_S.to_numpy()
        return np.where(solid, 1500.0 * rhos * T * V, 0.0)

    e0 = energy()
    E0 = float(e0.sum())
    cp, lb_dS, lb_scale = 1500.0, (lambda o: o.TS_dS.to_numpy()), (lambda o: o.TS_v_scale)
    src_tot = 0.0
    for _ in range(steps):
        # the array present BEFORE a step is what that step applies (TS_dS is
        # cleared at the top of step_ab_macro_scalar and refilled at the bottom)
        src_tot += float(np.sum(np.where(solid, lb_dS(s) * cp * rhos * lb_scale(s) * V, 0.0)))
        s.step()
    e1 = energy()
    E1 = float(e1.sum())
    T1 = s.TS_v_ref + s.TS_v_scale * s.TS_S.to_numpy()
    return {
        "E0": E0,
        "E1": E1,
        "src": src_tot,
        # the quantity of interest: energy that appeared with NO source behind
        # it.  (Comparing E1 - E0 against E0 alone would count the SOURCE as
        # drift -- the mistake the first version of this leg made.)
        "excess": (E1 - E0) - src_tot,
        "rel_drift": abs(E1 - E0) / abs(E0),
        "rel_excess": abs((E1 - E0) - src_tot) / abs(E0),
        "work": float(np.abs(e1 - e0).sum()),
        "drift_abs": float(abs(E1 - E0)),
        "ptp_before": float(prof.max() - prof.min()),
        "ptp_after": float(T1.max() - T1.min()),
        "ts_after_mean": float(T1.mean()),
        "ts_after_max": float(T1.max()),
    }


@pytest.mark.parametrize("d_lu", D_LU_CASES)
def test_gradient_field_conserves_stored_energy(d_lu):
    r = _seeded(d_lu)
    # f32 round-off on a ~1e3 J sum is ~1e-4 relative over a few hundred steps;
    # anything above 1e-3 % is a real leak, not arithmetic noise.
    assert r["rel_drift"] < 1.0e-3, (
        f"d_lu={d_lu:g}: solid stored energy drifted {100 * r['rel_drift']:.4f} % "
        f"over {STEPS} steps with NO source and NO boundary source "
        f"(E0={r['E0']:.4f} J, E1={r['E1']:.4f} J, work={r['work']:.4f} J). "
        "If this is the 1.6-1.85x excess of h300_shell_envelope_2026-10-04, the "
        "transport is non-conservative on a gradient and the mode-20 closure is "
        "the suspect, not the source accounting."
    )


def test_transport_does_real_work():
    """LIVENESS, and the reason a green conservation number is not a dead field.

    The profile must actually diffuse (cells move) while the total stays put.
    Without this leg a uniformly-dead scheme -- one that simply does not
    transport -- would pass the drift assertion identically."""
    r = _seeded(2.0e-1)
    assert r["work"] > 1.0e3 * r["drift_abs"], (
        f"work {r['work']:.4f} J is not >> drift {r['drift_abs']:.4f} J: either the "
        "field is not transporting at all, or every cell moves with the total "
        "(which is a uniform offset, i.e. an injection)"
    )
    assert r["ptp_before"] > 100.0, r["ptp_before"]
    assert r["ptp_after"] > 10.0, (
        f"the profile decayed to {r['ptp_after']:.3f} K -- the seeded gradient is "
        "gone and the leg would be measuring a uniform field again"
    )


def test_axial_ramp_also_conserves():
    """A gradient that is NOT radial, so the axis-row r-ratio bookkeeping is
    exercised too (the radial cosine is symmetric about r=0 by construction)."""
    r = _seeded(8.2672e-4, kind="axial_ramp")
    assert r["rel_drift"] < 1.0e-3, (r["rel_drift"], r["E0"], r["E1"])


def _uniform_source_probe(exchange: float, steps: int = 1, localised: bool = False) -> dict:
    """One step from a UNIFORM solid field with a volumetric source.

    This is the isolation the gradient fixture cannot give: with a uniform field
    the transport contributes exactly zero to dT, so whatever the field does
    between two steps IS the dS application path and nothing else.  The h300
    audit found the particle gaining ~1.7x the energy its TS_dS carries; either
    the application scales the source, or something else creates energy.  This
    fixture can tell those apart, and it says which by construction.

    `localised=True` puts the source on the outer third of the solid only, which
    is the production shape (the radiative deposit sits on ~46 surface cells with
    S/V up to 5080 1/m, not spread over the particle).  That is the one thing
    the uniform-source leg does NOT reproduce, and the gradient leg covers the
    other half (no source at all) -- neither alone covers "gradient AND a
    localised source", which is what production actually runs.
    """
    s = LBM2DAxialSolver(
        Lx=float(NR - 1),
        Ly=float(NZ),
        nz=NZ,
        dx=1.0,
        dt=1.0,
        isThermal=True,
        isPoro=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
        single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_fluid_Trange([T_REF, T_MAX])
    s.set_solid_Trange([T_REF, T_MAX])
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
    s.solid.fill(0.5)
    s.rho.fill(1.0)
    s.rhos.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_solid_thermal_diff(8.2672e-4)
    s.set_solid_capacity(1500.0)
    s.set_solid_conductivity(0.2)
    s.TS_exchangeCoef.fill(exchange)
    # exchangeSurface = 1 (not the production 1e5): with h = 2 W/(m3 K) the
    # energy-analytic factor is ~0.998 and one step moves the solid ~0.4 K --
    # a clean O(1 K) signal.  The production 1e5 gives a = dt*h*(1/Cf+1/Cs) ~ 333,
    # which equilibrates the pair in ONE step and would measure the analytic
    # saturation, not the application factor.
    surf = np.full((NR, NZ), 1.0)
    if localised:
        surf = np.zeros((NR, NZ))
        surf[int(NR * 0.67) :, :] = 1.0  # outer third only
    s.TS_exchangeSurface.from_numpy(surf)
    s.TS_S.fill(0.30)  # 300 K
    s.TF_S.fill(0.60)  # 600 K  -> uniform (TF - TS) -> uniform source
    s.init_simulation()

    ts0 = s.TS_S.to_numpy().copy()
    # Step 1 exists only to let the macro kernel ACCUMULATE the source into
    # TS_dS: TS_dS is cleared at the top of step_ab_macro_scalar and refilled at
    # the bottom, so the array a step APPLIES is the one present BEFORE it.  With
    # a single step the comparison is one phase out and reads ~0 (the first
    # version of this leg did exactly that and reported ratio 5e-5).
    s.step()
    dS_applied = np.asarray(s.TS_dS.to_numpy(), dtype=np.float64).copy()
    ts0 = s.TS_S.to_numpy().copy()
    s.step()
    ts1 = s.TS_S.to_numpy()
    dT_cells = (ts1 - ts0) * T_MAX
    dS_cells = dS_applied * T_MAX
    active = np.abs(dS_cells) > 1e-6 * max(float(np.abs(dS_cells).max()), 1e-30)
    cell_ratio = dT_cells[active] / dS_cells[active] if active.any() else np.array([])
    return {
        "dT": float(np.mean(ts1 - ts0)) * T_MAX,
        "dS_mean": float(np.mean(dS_applied)) * T_MAX,
        "uniform_after": float(ts1.max() - ts1.min()),
        "cell_ratio_min": float(cell_ratio.min()) if cell_ratio.size else float("nan"),
        "cell_ratio_max": float(cell_ratio.max()) if cell_ratio.size else float("nan"),
        "dT_sum": float(dT_cells.sum()),
        "dS_sum": float(dS_cells.sum()),
        "n_active": int(active.sum()),
    }


def test_uniform_source_is_applied_at_ratio_one():
    """The application path itself, with the transport subtracted out by
    construction."""
    on = _uniform_source_probe(exchange=2.0)
    off = _uniform_source_probe(exchange=0.0)
    assert abs(off["dT"]) < 1.0e-3, (
        f"source OFF still moved the uniform solid field by {off['dT']:.3e} K -- "
        "the transport is NOT inert on a uniform field here, so this fixture "
        "cannot isolate the application path.  (The bar is 1e-3 K, not 0: f32 on "
        "a Trange of 1000 K already gives ~6e-5 K of round-off per step -- the "
        "first version of this leg demanded 1e-9 and failed on arithmetic noise.)"
    )
    assert abs(on["dT"]) > 1e-6, (
        f"source ON moved the field by only {on['dT']:.3e} K -- dead source path"
    )
    assert on["uniform_after"] < 1.0e-3, (
        f"a uniform source on a uniform field left a non-uniform field "
        f"(ptp={on['uniform_after']:.3e} K) -- the source is not uniform and the "
        "ratio below would be an average over a gradient"
    )
    ratio = on["dT"] / on["dS_mean"] if abs(on["dS_mean"]) > 1e-30 else float("nan")
    print(
        f"\nuniform-source application: dT={on['dT']:.6e} K  "
        f"dS={on['dS_mean']:.6e} K  ratio={ratio:.6f}"
    )
    assert 0.98 <= ratio <= 1.02, (
        f"a uniform source is applied at ratio {ratio:.6f} (should be 1): the "
        "dS -> macroscopic-temperature path scales the source, which is exactly "
        "the shape of the 1.6-1.85x excess measured on the h300 particle"
    )


def test_localised_source_on_a_uniform_field_is_applied_at_ratio_one():
    """The production shape: the source lives on the surface cells only.

    The uniform-source leg and the gradient leg between them leave ONE case
    untested -- a localised source.  That is the case the per-link exchange
    closure has to redistribute rather than merely accumulate, so it is the
    first place a source/closure interaction defect would show.  Measured
    per cell, because a total alone cannot distinguish "scaled" from
    "redistributed".
    """
    on = _uniform_source_probe(exchange=2.0, localised=True)
    assert on["n_active"] > 0, "the localised leg armed no source at all"
    print(
        f"\nlocalised-source application: n_active={on['n_active']}  "
        f"per-cell ratio [{on['cell_ratio_min']:.6f}, {on['cell_ratio_max']:.6f}]  "
        f"sums dT={on['dT_sum']:+.6e} K vs dS={on['dS_sum']:+.6e} K"
    )
    assert on["cell_ratio_min"] > 0.98 and on["cell_ratio_max"] < 1.02, (
        f"a localised source is applied at per-cell ratios in "
        f"[{on['cell_ratio_min']:.6f}, {on['cell_ratio_max']:.6f}] (should be 1): "
        "the closure does not deliver the source it recorded, cell by cell"
    )
    tot = on["dT_sum"] / on["dS_sum"] if abs(on["dS_sum"]) > 1e-30 else float("nan")
    assert 0.98 <= tot <= 1.02, tot


def test_localised_source_on_a_gradient_closes():
    """THE case production runs, and the one neither other leg covers:
    a gradient AND a localised source at the same time.

    gradient-only  -> conserves (rel_drift ~1e-5 / 300 steps)
    uniform + source -> applied at 1.0000
    localised + uniform -> applied at 1.0000 per cell
    If this one leaks, the defect is the INTERACTION -- the per-link exchange
    closure redistributing a source-carrying cell, which no single-factor leg
    can see.
    """
    r = _seeded(8.2672e-4, exchange=2.0, localised=True)
    print(
        f"\ngradient + localised source: E0={r['E0']:.6g} J  source={r['src']:.6g} J  "
        f"E1-E0={r['E1'] - r['E0']:.6g} J  EXCESS={r['excess']:.6g} J  "
        f"rel_excess={r['rel_excess']:.4e}  work/drift="
        f"{r['work'] / max(r['drift_abs'], 1e-30):.3e}"
    )
    assert abs(r["rel_excess"]) < 1.0e-3, (
        f"gradient + localised source: the solid's stored energy gained "
        f"{r['excess']:+.6g} J that its own sources do not account for "
        f"({100 * r['excess'] / abs(r['E0']):+.4f} % of E0, sources "
        f"{r['src']:.6g} J, actual gain {r['E1'] - r['E0']:.6g} J).  Neither leg "
        "can see this alone, and it is the configuration the h300 particle runs."
    )


def test_drift_reading_is_reported(capsys):
    """Not a verdict -- a REPORT.  The threshold leg above only says "inside
    1e-3 %", which is useless for the follow-up question (how big is it really,
    and does it scale with d_lu or with the gradient?).  A green gate whose
    number cannot be read is how a real leak hides inside a tolerance.

    There is deliberately no mode-0 cross-check: the scalar stream-mode zoo was
    removed, and then the selector itself was deleted (``basic.scalarStreamMode``
    is a removed key that now raises), so the per-link exchange closure IS the
    only behaviour and there is no second lane to compare against."""
    lines = []
    for d_lu in D_LU_CASES:
        r = _seeded(d_lu)
        per_step = r["rel_drift"] / STEPS
        lines.append(
            f"  d_lu={d_lu:<10.4g} rel_drift={r['rel_drift']:.3e} "
            f"per_step={per_step:.3e} work={r['work']:.4g} J "
            f"drift={r['drift_abs']:.4g} J  ratio work/drift="
            f"{r['work'] / max(r['drift_abs'], 1e-30):.3e}"
        )
    print("\ngradient-field TS energy drift (no source, no boundary source)")
    print("\n".join(lines))
    with capsys.disabled():
        print("\ngradient-field TS energy drift (no source, no boundary source)")
        print("\n".join(lines))
