"""Measure the ACTUAL per-face H exchange of the ax scalar step (kernel-free).

The volumetric scalar storage is H = r_field*phi.  The collision and the
closure bookkeeping both conserve a cell's sum(H) locally (they only move mass
between the q slots), so the change of sum(H) over one step is exactly the net
streaming exchange:

    sum_q H_q(i)^{n+1} - sum_q H_q(i)^n = E(i-1/2) - E(i+1/2)

with the adiabatic axis giving E(-1/2) = 0.  Telescoping outward yields every
face exchange E(k) directly from the field snapshots — no kernel instrumentation.

E(k) is then compared with the two candidate targets, both in H-units per step:

    physical FV flux   E_phys(k) = -d_lu * dx * r_face(k) * (phi_k - phi_{k-1})
    historical F_des   E_hist(k) = -d_lu      * r_face(k) * (phi_k - phi_{k-1})

and with what the closure actually achieves (mode 20/21) versus the natural
pure-shift exchange (mode 16).  Nothing here is fitted: d_lu, dx, r_face and the
phi differences all come from the configuration and the measured field.

Usage:  python scripts/probe_ax_scalar_face_flux.py [mode ...] [--settle N] [--steps N]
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
    """Slowest radial eigenvector of the volume-weighted FV Laplacian."""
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
    return vecs[:, order][:, k], -vals[order][k], r


def build(dx, dt, D_phys, mode, eigenmode=False, profile="cos2"):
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
    if eigenmode:
        e, _lam, _r = fv_eigenvec(s.nr, dx)
        field = T_REF + AMP * e
    elif profile == "linear":
        r = (np.arange(NR) + 0.5) * dx              # exact constant-flux profile
        field = T_REF + AMP * (r / (NR * dx))
    elif profile == "uniform":
        field = np.full(NR, T_REF + AMP)            # must be a fixed point
    else:
        # smooth, strictly positive radial profile with a known analytic gradient
        r = (np.arange(NR) + 0.5) * dx
        field = T_REF + AMP * np.cos(np.pi * r / (NR * dx) / 2.0) ** 2
    s.init_field(s.TS_S, s.TS.get_normalized_value(
        np.repeat(field[:, None], s.nz, axis=1).astype(np.float32)))
    s.init_field(s.TF_S, s.TS.get_normalized_value(T_REF))
    s.init_simulation()
    s.set_time_lattice(1.0)
    return s


def h_field(s, j):
    """sum_q H_q per radial cell at axial index j (mid-plane)."""
    return np.array([float(s.TS_g_comp[q].to_numpy()[i, j])
                     for i in range(s.nr) for q in range(5)],
                    dtype=float).reshape(s.nr, 5).sum(axis=1)


def phi_field(s, j):
    """phi = sum(H)/r per radial cell."""
    r = np.array([s.r_field[i] for i in range(s.nr)])
    return h_field(s, j) / r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", nargs="*", type=int, default=[20])
    ap.add_argument("--dx", type=float, default=5e-4)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--d-lu", type=float, default=1.36e-3)
    ap.add_argument("--settle", type=int, default=200)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--eigenmode", action="store_true",
                    help="seed the slowest radial FV eigenmode instead of cos^2")
    ap.add_argument("--profile", choices=["cos2", "linear", "uniform"], default="cos2",
                    help="radial profile when not in eigenmode")
    ap.add_argument("--percell", action="store_true",
                    help="print the per-cell implied operator vs the physical one")
    ap.add_argument("--average", type=int, default=0,
                    help="average the per-cell operator over N steps (suppresses "
                         "the seed transient); 0 = single step")
    args = ap.parse_args()

    D_phys = args.d_lu * args.dx**2 / args.dt
    ti.init(arch=ti.cpu)
    logging.getLogger("LBM").addHandler(logging.NullHandler())
    j = NZ // 2
    print(f"d_lu={args.d_lu:g}  dx={args.dx:g}  dt={args.dt:g}  "
          f"r_face(k)=k*dx  (H-units per step)")
    print(f"{'mode':>5} {'k':>3} {'E_measured':>13} {'E_phys':>13} "
          f"{'E_hist':>13} {'E_meas/E_phys':>14} {'E_meas/E_hist':>14}")

    for mode in args.modes:
        s = build(args.dx, args.dt, D_phys, mode, eigenmode=args.eigenmode,
                  profile=args.profile)
        for _ in range(args.settle):          # let the per-step pattern settle
            s.step()
        for _ in range(args.steps):
            h0 = h_field(s, j)
            phi0 = phi_field(s, j)
            s.step()
            h1 = h_field(s, j)
            if args.average > 1:
                # accumulate the per-second rate over N steps at LATE time
                h_acc = h1 - h0
                for _ in range(args.average - 1):
                    hp = h_field(s, j)
                    s.step()
                    hq = h_field(s, j)
                    h_acc = h_acc + (hq - hp)
                dH = h_acc / args.average
                nsteps_eff = args.average
            else:
                dH = h1 - h0
                nsteps_eff = 1
            _ = nsteps_eff
            # telescoping: E(k) = E(k-1) - dH(k-1), E(0) = 0 (adiabatic axis)
            E = np.concatenate(([0.0], np.cumsum(-dH[:-1])))
            k = np.arange(s.nr)
            r_face = k * args.dx
            dphi = np.concatenate(([0.0], phi0[1:] - phi0[:-1]))
            dphi0_full = dphi
            E_phys = -args.d_lu * args.dx * r_face * dphi
            E_hist = -args.d_lu * r_face * dphi
            for kk in range(s.nr):
                rp = E_phys[kk]
                rh = E_hist[kk]
                if kk not in (4, 8, 16, 24, 30):
                    continue
                print(f"{mode:>5} {kk:>3} {E[kk]:>13.5e} {rp:>13.5e} {rh:>13.5e} "
                      f"{(E[kk] / rp if rp != 0 else float('nan')):>14.4f} "
                      f"{(E[kk] / rh if rh != 0 else float('nan')):>14.4f}")
            if args.percell:
                r_cell = np.array([s.r_field[i] for i in range(s.nr)])
                dphi_meas = dH / r_cell / args.dt        # per second
                # physical FV operator: dt*D*L with D = d_lu*dx^2/dt
                L = np.zeros(s.nr)
                for i in range(s.nr):
                    up = (i + 1) * (phi0[i + 1] - phi0[i]) if i + 1 < s.nr else 0.0
                    dn = i * (phi0[i] - phi0[i - 1]) if i > 0 else 0.0
                    L[i] = (up - dn) / (r_cell[i] * args.dx)
                dphi_phys = args.d_lu * args.dx**2 * L / args.dt   # per second
                # implied operator of each candidate booking target
                imp = {}
                for tag, fac in (("with_dx", args.dx), ("no_dx", 1.0)):
                    Et = -args.d_lu * fac * r_face * dphi0_full / args.dt
                    imp[tag] = np.concatenate(
                        ([Et[0]], [Et[i] - Et[i + 1] for i in range(s.nr - 1)])) / r_cell
                print(f"  per-cell operator (mode {mode}): meas = measured dphi/dt")
                print(f"    {'k':>3} {'meas [1/s]':>13} {'phys [1/s]':>13} "
                      f"{'meas/phys':>10} {'meas/AMP [1/s]':>15}")
                for kk in (0, 1, 2, 4, 8, 16, 24, 30, 32):
                    if kk >= s.nr:
                        continue
                    phys = dphi_phys[kk]
                    ratio = dphi_meas[kk] / phys if phys != 0 else float("nan")
                    print(f"    {kk:>3} {dphi_meas[kk]:>13.5e} {phys:>13.5e} "
                          f"{ratio:>10.4f} {dphi_meas[kk] / AMP:>15.4e}")


if __name__ == "__main__":
    main()
