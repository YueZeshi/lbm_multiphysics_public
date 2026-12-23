"""Radial eigenmode measurement of the ax scalar transport (discrete reference).

The volume-weighted radial finite-volume operator on the staggered grid
(r_i = (i+1/2)dx, faces at i*dx, adiabatic at both ends) is the tridiagonal

    M[i,i]   = -(2i+1) / (r_i dx^2)
    M[i,i+1] =  (i+1)   / (r_i dx^2)
    M[i,i-1] =   i      / (r_i dx^2)

so an initial condition equal to an eigenvector of M decays as
A(t) = A0 exp(-D lambda t) with lambda = -eig(M).  Both the reference eigenvalue
and the reference eigenvector come from the SAME stencil, so there is no
continuum approximation and no fitted constant anywhere: D_eff/D_config must be
1 (up to the scheme's own O(d_lu) truncation) for every scalar mode.

Usage:  python scripts/probe_ax_scalar_radial_eigenmode.py [mode ...] [--lattice]
                                                          [--mode-index k] [--steps N]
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


def fv_eigen(nr, dx):
    """Eigenpairs of the volume-weighted radial FV Laplacian (slowest first).

    dphi_i/dt = D [A_{i+1/2}(phi_{i+1}-phi_i) - A_{i-1/2}(phi_i-phi_{i-1})]/(A_i dx^2)
    with A_{i+1/2} = (i+1)dx, A_i = r_i = (i+1/2)dx, so the entries carry ONE 1/dx.
    """
    r = (np.arange(nr) + 0.5) * dx
    M = np.zeros((nr, nr))
    for i in range(nr):
        M[i, i] = -(2 * i + 1) / (r[i] * dx)
        if i + 1 < nr:
            M[i, i + 1] = (i + 1) / (r[i] * dx)
        if i - 1 >= 0:
            M[i, i - 1] = i / (r[i] * dx)
    vals, vecs = np.linalg.eigh(M)
    order = np.argsort(np.abs(vals))           # slowest decaying FIRST
    return vals[order], vecs[:, order], r


def build(dx, dt, D_phys, mode, eigvec, streaming=STREAMING_MODEL.AB):
    s = LBM2DAxialSolver(Lx=(NR - 1) * dx, Ly=NZ * dx, nz=NZ, dx=dx, dt=dt,
                         isThermal=True, isChemical=False, isPoro=True,
                         streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK,
                         single_buffer_aa=(streaming == STREAMING_MODEL.AA))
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
    s.TS_exchangeSurface.fill(0.0)     # pure conduction
    s.TS_exchangeCoef.fill(0.0)
    for face in range(4):
        s.set_TS_BC(face, BC.periodic if face in (2, 3) else BC.zeroGradient)
    field = T_REF + AMP * eigvec
    s.init_field(s.TS_S, s.TS.get_normalized_value(
        np.repeat(field[:, None], s.nz, axis=1).astype(np.float32)))
    s.init_field(s.TF_S, s.TS.get_normalized_value(T_REF))
    s.init_simulation()
    s.set_time_lattice(1.0)
    return s


def amplitude(s, eigvec, r):
    prof = s.TS.get_physical_value(s.TS_S.to_numpy()[:, s.nz // 2]) - T_REF
    return float(np.sum(r * prof * eigvec) / np.sum(r * eigvec * eigvec))


def run(dx, dt, D_phys, mode, k, steps, sample):
    vals, vecs, r = fv_eigen(NR, dx)
    e = vecs[:, k]
    lam = -vals[k]
    s = build(dx, dt, D_phys, mode, e)
    ts, amps = [], []
    for n in range(steps):
        s.step()
        if (n + 1) % sample == 0:
            ts.append((n + 1) * dt)
            amps.append(abs(amplitude(s, e, r)))
    ts, amps = np.asarray(ts), np.asarray(amps)
    half = len(ts) // 2                      # late-time fit only
    slope, icpt = np.polyfit(ts[half:], np.log(amps[half:]), 1)
    resid = np.log(amps[half:]) - (slope * ts[half:] + icpt)
    ss = np.sum((np.log(amps[half:]) - np.log(amps[half:]).mean()) ** 2)
    r2 = 1.0 - float(np.sum(resid**2) / ss) if ss > 0 else float("nan")
    return -slope / lam, r2, lam, amps[-1] / amps[0]


def trace(dx, dt, D_phys, mode, k, steps, every, lam):
    """Amplitude vs the analytic decay exp(-D lam t), starting BEFORE stepping."""
    vals, vecs, r = fv_eigen(NR, dx)
    e = vecs[:, k]
    s = build(dx, dt, D_phys, mode, e)
    print("    step        t        amp      analytic   amp/analytic")
    for n in range(steps + 1):
        if n % every == 0:
            a = amplitude(s, e, r)
            t = n * dt
            an = AMP * np.exp(-D_phys * lam * t)
            print(f"    {n:6d} {t:9.4f} {a:10.5f} {an:12.5f} {a / an:12.5f}")
        if n < steps:
            s.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", nargs="*", type=int, default=[20])
    ap.add_argument("--lattice", action="store_true")
    ap.add_argument("--mode-index", type=int, default=0,
                    help="0 = slowest decaying radial eigenmode")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--trace", type=int, default=0,
                    help="print the amplitude trajectory every <n> samples")
    args = ap.parse_args()

    dx, dt, D_phys = (1.0, 1.0, 1.36e-3) if args.lattice else (5e-4, 1e-3, 3.4e-7)
    ti.init(arch=ti.cpu)
    logging.getLogger("LBM").addHandler(logging.NullHandler())
    d_lu = D_phys * dt / dx**2
    print(f"scale dx={dx:g} dt={dt:g}: D_cfg={D_phys:.4e}, d_lu={d_lu:.4e}, "
          f"tau_phys={3 * d_lu + 0.5:.6f}, eigmode k={args.mode_index}")
    print(f"{'mode':>5} {'D_eff/D_cfg':>12} {'amp_ratio':>10} {'R2':>10}")
    for mode in args.modes:
        ratio_r, r2, lam, ratio = run(dx, dt, D_phys, mode, args.mode_index,
                                      args.steps, args.sample)
        print(f"{mode:>5} {ratio_r:>12.4f} {ratio:>10.4f} {r2:>10.6f}")
        if args.trace:
            trace(dx, dt, D_phys, mode, args.mode_index, args.steps, args.trace, lam)


if __name__ == "__main__":
    main()
