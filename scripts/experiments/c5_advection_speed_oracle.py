"""C5 oracle (fourth attempt): a PASSIVE tracer, and a window that cannot wrap.

WHY THIS ATTEMPT LOOKS DIFFERENT
--------------------------------
The three previous failures were all tracer/fixture defects, not physics:

  1. seeding `v_raw` does not survive the macro recovery + Darcy;
  2. zeroing `TS_exchangeCoef` / `TS_exchangeSurface` to get "advection only"
     switched the advection off WITH them (the per-link closure scales the
     advective flux by them);
  3. keeping the exchange but weakening it 4000x still left the blob at 13 %
     after 320 steps -- a solid scalar is exchange-dominated, not passive.

So: use a SPECIES as the tracer.  A non-reacting species has no exchange sink,
which makes it passive by construction and removes the decay time constant
entirely.  And the z direction is walled rather than periodic with a 60-step
window, so the blob cannot wrap and the circular-centroid ambiguity (which in
attempt 3 read -0.119997 / +0.119996 at two different velocities) is gone by
construction.

Two liveness legs remain, and they earned their place:
  A the tracer's total mass must be conserved through the window;
  B the centroid must actually track the flow, at both porosities.

WHAT IT DECIDES
---------------
WHAT THIS ACTUALLY MEASURES (read the code before quoting this)
-----------------------------------------------------------------
`step_ab_scalar_sources` has three branches and they do NOT share one velocity:

    TF   (fluid temperature)  `_step_sources.py:607`  u = v_raw       superficial
    TS   (solid temperature)  `_step_sources.py:808`  v_ts = [0,0,0]  NOT advected
    spp. (species)            `_step_sources.py:938`  u = v_raw       superficial

This fixture uses a SPECIES tracer, so its verdict is about SPECIES (and, by the
same code path, TF) -- **not about TS**.  TS is advected at zero, which is
physically right: the solid matrix does not move, and the gas-borne part of the
heat is booked by the interphase exchange, not by advecting TS.  The design
document's "scalar advection velocity" wording, applied to TS, is wrong.

C5's sharpened form: TF and species ride the PORE gas, whose speed is
v_raw/eps, while the operator is handed v_raw (superficial).  The content of
that claim is that the multiplier DEPENDS ON eps -- so the test runs at two
porosities, not one.  ratio ~ 1 at both => confirmed.
ratio moving like 1/eps => already implemented.

Usage:
    python c5_advection_speed_oracle.py
"""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 16, 48
DX, DT = 1.0e-3, 1.5e-3
NU = 1.5e-5
D_C = 2.5
SETTLE = 80
MEASURE = 30
U_TARGET = 0.10  # LU; stays well under cs = 0.577
EPS_LIST = (0.4, 0.8)
TRACER = "tracer"


def centroid(profile):
    """Plain (non-periodic) mass centroid, in cell units."""
    w = np.clip(profile, 0.0, None)
    tot = w.sum()
    if tot <= 0:
        return float("nan")
    j = np.arange(profile.shape[0]) + 0.5
    return float((w * j).sum() / tot)


def measure(eps):
    nu_lu = NU * DT / (DX * DX)
    a_axial = U_TARGET * eps * nu_lu * D_C

    s = LBM2DAxialSolver(
        Lx=float(NR) * DX,
        Ly=float(NZ) * DX,
        nz=NZ,
        dx=DX,
        dt=DT,
        isThermal=False,
        isChemical=True,
        isPoro=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.visco = NU
    # z walls (not periodic): a 60-step window cannot carry the blob to a face,
    # so the centroid carries no wrap ambiguity.
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    s.solid.fill(1.0 - eps)
    s.coefDarcy.fill(D_C)
    s.coefForchheimer.fill(0.0)
    s.rho.fill(1.0)
    # ax reads the axial body force from ext_f[None][1] (e9's axial index is 1,
    # so bodyForce.z would be silently inert).
    s.ext_f[None] = ti.Vector([0.0, a_axial, 0.0])

    s.set_specie(TRACER, False, 28.0, is_solid=False)
    s.set_specie("N2", False, 28.0, is_solid=False)
    s.set_inert_specie("N2")
    for face in range(4):
        s.set_specie_BC(TRACER, face, BC.zeroGradient)
        s.set_specie_BC("N2", face, BC.zeroGradient)
    s.init_simulation()

    # Passive blob of tracer at mid-height.  The field is (i = r, j = z), so the
    # array must be built as (nr, nz) -- getting that transposed is the first
    # thing this run tripped on.
    ii = np.arange(s.nr)[:, None] + 0.5
    jj = np.arange(s.nz)[None, :] + 0.5
    amp = 1.0 * np.exp(
        -((jj - 0.5 * s.nz) ** 2) / (2.0 * 1.5**2) - ((ii - 0.5 * s.nr) ** 2) / (2.0 * 3.0**2)
    )
    s.sp_S[0].from_numpy(np.ascontiguousarray(amp, dtype=np.float32))
    mass0 = float(s.sp_S[0].to_numpy().sum())

    for _ in range(SETTLE):
        s.step()

    prof = s.sp_S[0].to_numpy().mean(axis=0)
    c0 = centroid(prof)
    v0 = float(s.v_raw.to_numpy()[:, :, 1].mean())
    for _ in range(MEASURE):
        s.step()
    prof = s.sp_S[0].to_numpy().mean(axis=0)
    c1 = centroid(prof)
    v1 = float(s.v_raw.to_numpy()[:, :, 1].mean())
    mass1 = float(s.sp_S[0].to_numpy().sum())

    if not (np.isfinite(c0) and np.isfinite(c1)):
        return None
    return ((c1 - c0) / MEASURE, 0.5 * (v0 + v1), mass1 / mass0 if mass0 else 0.0)


def main() -> int:
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f64)
    print(
        f"passive SPECIES tracer;  settle {SETTLE}, measure {MEASURE} steps;  NZ = {NZ}, z walled"
    )
    print(f"body-force target u = {U_TARGET:.3f} LU (cs = 0.577)")
    print()
    print(
        f"{'eps':>6} {'1/eps':>7} {'v_raw (LU)':>11} {'drift (cell/step)':>18}"
        f"{'ratio':>8} {'mass kept':>11}"
    )
    print("-" * 66)
    rows = []
    for eps in EPS_LIST:
        got = measure(eps)
        if got is None:
            print(f"  eps={eps}: the tracer field is unusable (non-finite centroid)")
            return 1
        drift, v_mean, kept = got
        ratio = drift / v_mean if v_mean else float("nan")
        rows.append((eps, ratio, kept))
        print(
            f"{eps:6.2f} {1 / eps:7.3f} {v_mean:11.5f} {drift:18.6f}"
            f"{ratio:8.4f} {kept:10.4f}"
            f"   (travels {abs(drift) * MEASURE:5.1f} of {NZ} cells)",
            flush=True,
        )

    print()
    lost = [e for e, _r, k in rows if k < 0.9]
    if lost:
        print(f"LIVENESS FAIL: tracer mass not conserved at eps = {lost} (kept < 90 %).")
        return 1
    if not all(r > 0.4 for _e, r, _k in rows):
        print("LIVENESS FAIL: the centroid does not track the flow at either")
        print("               porosity -- no ratio here means anything.")
        return 1
    print("liveness OK: tracer mass conserved and the centroid tracks the flow")
    print("            at both porosities.")
    print()
    if all(abs(r - 1.0) < 0.2 for _e, r, _k in rows):
        print("VERDICT: ratio ~ 1 at BOTH porosities -> the scalar is advected")
        print("         at v_raw (superficial).  C5 CONFIRMED as a real gap: the")
        print(
            "         heat carrier should move 1/eps faster "
            f"({1 / EPS_LIST[0]:.2f}x at eps = {EPS_LIST[0]})."
        )
        return 0
    spread = rows[1][1] / rows[0][1] if rows[0][1] else float("nan")
    expected = (1 / EPS_LIST[0]) / (1 / EPS_LIST[1])
    if abs(spread - expected) < 0.3:
        print(
            f"VERDICT: the ratio moves with eps (x{spread:.3f}, expected "
            f"x{expected:.3f}) -> the PORE velocity already advects the"
        )
        print("         scalar; the design document's 'NOT IMPLEMENTED' is stale.")
        return 0
    print(f"VERDICT: inconclusive -- ratios {[round(r, 4) for _e, r, _k in rows]}")
    print("         match neither 'constant 1.0' nor 'follows 1/eps'.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
