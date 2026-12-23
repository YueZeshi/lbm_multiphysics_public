"""Does the closure's clamp explain the booked-exchange deficit?

The booking wants the face exchange to equal F_des = -d_lu*r_face*dphi, but it can
only move mass that the local q0/q3 slots hold:

    delta      = F_des - E_nat                 (mass to move out of q3)
    delta_used = clip(delta, -H0, +H3)         (positivity of q3 and q0)
    E_pred     = E_nat + delta_used

This script measures every ingredient without touching the kernel: E_nat and the
pools come from a pure-shift run (mode 16, same IC, same settle), E_meas comes
from the closure run (mode 20/21), and F_des is computed from the measured phi.
If E_pred matches E_meas, the clamp (and nothing else) explains the discrepancy.

Usage: python scripts/probe_ax_scalar_booking_budget.py [--mode 20] [--settle N]
"""
import argparse
import logging
import sys

import numpy as np

sys.path.insert(0, "src")

import taichi as ti  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NR, NZ = 33, 4
T_REF, AMP = 500.0, 20.0


def fv_eigenvec(nr, dx, k=0):
    r = (np.arange(nr) + 0.5) * dx
    M = np.zeros((nr, nr))
    for i in range(nr):
        M[i, i] = -(2 * i + 1) / (r[i] * dx)
        if i + 1 < nr:
            M[i, i + 1] = (i + 1) / (r[i] * dx)
        if i - 1 >= 0:
            M[i, i - 1] = i / (r[i] * dx)
    vals, vecs = np.linalg.eigh(M)
    order = np.argsort(np.abs(vals))
    return vecs[:, order][:, k]


def build(dx, dt, D_phys, mode):
    s = LBM2DAxialSolver(Lx=(NR - 1) * dx, Ly=NZ * dx, nz=NZ, dx=dx, dt=dt,
                         isThermal=True, isChemical=False, isPoro=True,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 0.02
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.set_solid_Trange([300.0, 2000.0])
    s.set_fluid_Trange([300.0, 2000.0])
    s.set_solid_thermal_diff(D_phys)
    s.set_solid_capacity(1500.0)
    s.set_solid_conductivity(0.20487)
    s.set_fluid_thermal_diff(D_phys)
    s.set_fluid_capacity(1000.0)
    s.set_fluid_conductivity(0.0258)
    s.set_porous_solid(np.ones((s.nr, s.nz), dtype=np.float32), 0.4, 400.0, 0.0, 0.0)
    s.TS_exchangeSurface.fill(0.0)
    s.TS_exchangeCoef.fill(0.0)
    for face in range(4):
        s.set_TS_BC(face, BC.periodic if face in (2, 3) else BC.zeroGradient)
    e = fv_eigenvec(s.nr, dx)
    field = T_REF + AMP * e
    s.init_field(s.TS_S, s.TS.get_normalized_value(
        np.repeat(field[:, None], s.nz, axis=1).astype(np.float32)))
    s.init_field(s.TF_S, s.TS.get_normalized_value(T_REF))
    s.init_simulation()
    s.set_time_lattice(1.0)
    return s


def snapshot(s, j):
    pops = np.array([[float(s.TS_g_comp[q].to_numpy()[i, j]) for q in range(5)]
                     for i in range(s.nr)])
    r = np.array([s.r_field[i] for i in range(s.nr)])
    return pops, pops.sum(axis=1), pops.sum(axis=1) / r


def step_window(s, j, n):
    """sum of dH over n steps (the closure alternates per step, so average)."""
    H0 = snapshot(s, j)[1]
    for _ in range(n):
        s.step()
    H1 = snapshot(s, j)[1]
    return (H1 - H0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=int, default=20)
    ap.add_argument("--dx", type=float, default=5e-4)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--d-lu", type=float, default=1.36e-3)
    ap.add_argument("--settle", type=int, default=3000)
    ap.add_argument("--average", type=int, default=200)
    args = ap.parse_args()

    D_phys = args.d_lu * args.dx**2 / args.dt
    ti.init(arch=ti.cpu)
    logging.getLogger("LBM").addHandler(logging.NullHandler())
    j = NZ // 2

    s16 = build(args.dx, args.dt, D_phys, 16)
    for _ in range(args.settle):
        s16.step()
    pops0, H0sum, phi0 = snapshot(s16, j)
    dH16 = step_window(s16, j, args.average)
    E_nat = np.concatenate(([0.0], np.cumsum(-dH16[:-1])))

    sb = build(args.dx, args.dt, D_phys, args.mode)
    for _ in range(args.settle):
        sb.step()
    pops_b0, Hb0, _ = snapshot(sb, j)
    dHb = step_window(sb, j, args.average)
    _ = (pops_b0, Hb0)
    E_meas = np.concatenate(([0.0], np.cumsum(-dHb[:-1])))

    k = np.arange(NR)
    r_face = k * args.dx
    # The KERNEL builds F_des from the FIELD (S_local = TS_S[i,j], S_nb =
    # TS_S[im,j]); the buffer average phi = sum(H)/r is a different normalisation
    # (a constant ratio set by the seeding), so using it here mis-scales the
    # target.  Use the kernel convention.
    S_field = s16.TS_S.to_numpy()[:, j]
    dphi = np.concatenate(([0.0], S_field[1:] - S_field[:-1]))
    F_des = -args.d_lu * r_face * dphi

    print(f"mode={args.mode}  d_lu={args.d_lu:g}  dx={args.dx:g}  dt={args.dt:g}")

    # ---- axis-face decomposition -------------------------------------------
    # Post-stream slots carry what ARRIVED: cell 1 slot 1 = the population
    # delivered by cell 0 (+r travel), cell 0 slot 3 = the population delivered
    # by cell 1 (-r travel).  Their difference is the net face exchange, and the
    # replica of cell 0's q1 can be recomputed in numpy from the pre-step buffer
    # (D2Q5 BGK, u = 0, no source) to test whether the booking's baseline matches
    # what the streaming actually delivers.
    D_lu = args.d_lu
    tau_ts = 3.0 * D_lu + 0.5
    omega = 1.0 / tau_ts
    jj = j
    # pre-step state of the axis cell and the post-step arrivals
    pops_pre = np.array([[float(s16.TS_g_comp[q].to_numpy()[i, jj]) for q in range(5)]
                         for i in (0, 1)])
    r_axis = float(s16.r_field[0])
    phi_axis = pops_pre[0].sum() / r_axis
    w5 = [1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0]
    q1_replica = pops_pre[0][1] - omega * (pops_pre[0][1] - w5[1] * r_axis * phi_axis)
    print(f"  axis cell: phi={phi_axis:.6e}  q1_pre={pops_pre[0][1]:.6e}  "
          f"replica q1(post-collision)={q1_replica:.6e}")

    sb2 = build(args.dx, args.dt, D_phys, args.mode)
    for _ in range(args.settle):
        sb2.step()
    # F_des MUST come from the SAME run that gives E_meas: the mode-16 field has
    # a different axis profile (its pump), so mixing states mis-scales the target
    # by orders of magnitude (this hid an exactly-booked axis link).
    S_field_booking = sb2.TS_S.to_numpy()[:, jj]
    pre1 = np.array([float(sb2.TS_g_comp[q].to_numpy()[1, jj]) for q in range(5)])
    pre0 = np.array([float(sb2.TS_g_comp[q].to_numpy()[0, jj]) for q in range(5)])
    phi0b = pre0.sum() / r_axis
    q1_rep_b = pre0[1] - omega * (pre0[1] - w5[1] * r_axis * phi0b)
    sb2.step()
    arr1 = np.array([float(sb2.TS_g_comp[q].to_numpy()[1, jj]) for q in range(5)])
    arr0 = np.array([float(sb2.TS_g_comp[q].to_numpy()[0, jj]) for q in range(5)])
    print(f"  delivered to cell 1 (slot 1) = {arr1[1]:.6e}   "
          f"replica of cell 0 q1 = {q1_rep_b:.6e}   ratio = "
          f"{arr1[1] / q1_rep_b if q1_rep_b != 0 else float('nan'):.4f}")
    print(f"  delivered to cell 0 (slot 3) = {arr0[3]:.6e}   "
          f"cell 1 pre q3 = {pre1[3]:.6e}   ratio = "
          f"{arr0[3] / pre1[3] if pre1[3] != 0 else float('nan'):.4f}")
    print(f"  axis mirror (cell 0 slot 1)  = {arr0[1]:.6e}")
    print(f"  net E(0,1) from slots        = {arr1[1] - arr0[3]:.6e}")

    # self-consistent target at the axis face, from the booking run's own field
    dphi_axis = S_field_booking[1] - S_field_booking[0]
    F_axis = -args.d_lu * (1 * args.dx) * dphi_axis
    print(f"  axis link target from the booking run's field: dphi={dphi_axis:.6e} "
          f"F_des={F_axis:.6e}   achieved={arr1[1] - arr0[3]:.6e}   "
          f"ratio={(arr1[1] - arr0[3]) / F_axis if F_axis != 0 else float('nan'):.4f}")

    k = np.arange(NR)
    # self-consistent per-face comparison: E from the booking run, F_des from the
    # SAME run's field (the kernel's own convention)
    dphi_b = np.concatenate(([0.0], S_field_booking[1:] - S_field_booking[:-1]))
    F_des_b = -args.d_lu * r_face * dphi_b
    print(f"  {'k':>3} {'E_meas (booking run)':>21} {'F_des (same run)':>17} "
          f"{'ratio':>9}")
    ratios = []
    for kk in (1, 2, 4, 8, 16, 24, 30):
        if kk >= NR:
            continue
        print(f"  {kk:>3} {E_meas[kk]:>21.5e} {F_des_b[kk]:>17.5e} "
              f"{(E_meas[kk] / F_des_b[kk] if F_des_b[kk] != 0 else float('nan')):>9.4f}")
    # robust summary over ALL interior faces (skip faces where the target is
    # below the f32 cancellation floor of the populations)
    pool = max(float(np.abs(pops0[1:]).max()), 1e-30)
    floor = 1e-6 * pool                      # ~6 digits of cancellation
    for kk in range(1, NR - 1):
        if abs(F_des_b[kk]) > floor:
            ratios.append(E_meas[kk] / F_des_b[kk])
    if ratios:
        r = np.asarray(ratios)
        print(f"  summary over {len(r)} faces with |F_des| > {floor:.2e}: "
              f"mean={r.mean():.4f} median={np.median(r):.4f} "
              f"p10={np.percentile(r, 10):.4f} p90={np.percentile(r, 90):.4f} "
              f"std={r.std():.4f}")

    print(f"{'k':>3} {'F_des':>12} {'E_nat':>12} {'delta_need':>12} "
          f"{'H0(im)':>12} {'H3(i)':>12} {'delta_used':>12} {'E_pred':>12} "
          f"{'E_meas':>12} {'pred/meas':>10}")
    for kk in (1, 2, 4, 8, 16, 24, 30):
        if kk >= NR:
            continue
        H0_im = pops0[kk - 1][0]          # rest slot of the LEFT neighbour
        H3_i = pops0[kk][3]               # outgoing radial slot of this cell
        delta = F_des[kk] - E_nat[kk]
        delta_used = float(np.clip(delta, -H0_im, H3_i))
        E_pred = E_nat[kk] + delta_used
        print(f"{kk:>3} {F_des[kk]:>12.4e} {E_nat[kk]:>12.4e} {delta:>12.4e} "
              f"{H0_im:>12.4e} {H3_i:>12.4e} {delta_used:>12.4e} {E_pred:>12.4e} "
              f"{E_meas[kk]:>12.4e} "
              f"{(E_pred / E_meas[kk] if E_meas[kk] != 0 else float('nan')):>10.4f}")


if __name__ == "__main__":
    main()
