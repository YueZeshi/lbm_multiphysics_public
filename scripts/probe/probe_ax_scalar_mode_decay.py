"""Boundary-free measurement of the ax scalar transport coefficient.

A z-sinusoidal temperature mode (uniform in r, z-periodic, adiabatic in r) decays
as A(t) = A0 exp(-D_eff * lambda * t) with the discrete Laplacian eigenvalue
lambda = 4 sin^2(pi/nz)/dx^2.  There is no wall/axis layer in the mode, so the
measured D_eff is the transport operator itself — no boundary closure involved.

Reference: the D2Q5 BGK diffusion operator represents D = c_s^2 (tau - 1/2)
dx^2/dt, so D_eff/D_config must be 1 for every scalar mode and at every scale
(dx = dt = 1 and dx = 5e-4, dt = 1e-3 with the same d_lu are the same lattice
problem and must give the same ratio).

Usage:  python _tmp/measure_ts_mode_decay.py [mode ...] [--lattice] [--steps N]

Note: at large d_lu (e.g. 0.4) the mode decays as exp(-D*lambda*t) with
D*lambda ~ 15 /s, i.e. it sinks below the f32 resolution of the stored field
within ~1 s — use a short window (--steps 500) or the fit degenerates
(D_eff -> 0, R2 = nan).  d_lu above 1/4 additionally requires the radial-FV
substepping (auto-armed on modes 20/21 for CONSTANT diffusivities, see
tests/axisym/test_ax_scalar_subcycle.py).
"""
import argparse
import logging
import sys

import numpy as np

sys.path.insert(0, "src")

import taichi as ti  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NR, NZ = 6, 32
T_REF, AMP = 500.0, 20.0        # small amplitude around an isothermal state


def build(dx, dt, D_phys, mode, streaming=STREAMING_MODEL.AB):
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
    s.TS_exchangeSurface.fill(0.0)      # pure conduction: no gas coupling
    s.TS_exchangeCoef.fill(0.0)
    for face in range(4):
        s.set_TS_BC(face, BC.periodic if face in (2, 3) else BC.zeroGradient)
    j = np.arange(s.nz)
    prof = T_REF + AMP * np.cos(2 * np.pi * j / s.nz)
    prof2d = np.repeat(prof[None, :], s.nr, axis=0).astype(np.float32)
    s.init_field(s.TS_S, s.TS.get_normalized_value(prof2d))
    s.init_field(s.TF_S, s.TS.get_normalized_value(T_REF))
    s.init_simulation()
    s.set_time_lattice(1.0)
    return s


def amplitude(s):
    # z-profile at a mid radius (the mode is uniform in r)
    prof = s.TS.get_physical_value(s.TS_S.to_numpy()[s.nr // 2, :])
    j = np.arange(s.nz)
    basis = np.cos(2 * np.pi * j / s.nz)
    return float(2.0 * np.sum(prof * basis) / s.nz)


def run(dx, dt, D_phys, mode, steps, sample=50):
    s = build(dx, dt, D_phys, mode)
    ts, amps = [], []
    for k in range(steps):
        s.step()
        if (k + 1) % sample == 0:
            ts.append((k + 1) * dt)
            amps.append(abs(amplitude(s)))
    ts = np.asarray(ts)
    amps = np.asarray(amps)
    # Fit only the LATE half: the initial condition excites higher radial/axial
    # modes whose faster decay contaminates an all-sample fit.
    half = len(ts) // 2
    ts_f, amps_f = ts[half:], amps[half:]
    g = amps_f > 1e-9
    slope, intercept = np.polyfit(ts_f[g], np.log(amps_f[g]), 1)
    resid = np.log(amps_f[g]) - (slope * ts_f[g] + intercept)
    ss_tot = np.sum((np.log(amps_f[g]) - np.log(amps_f[g]).mean()) ** 2)
    r2 = 1.0 - float(np.sum(resid**2) / ss_tot) if ss_tot > 0 else float("nan")
    lam = 4.0 * np.sin(np.pi / NZ) ** 2 / dx**2
    return -slope / lam, r2, ts, amps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", nargs="*", type=int, default=[20])
    ap.add_argument("--lattice", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--d-lu", type=float, default=None,
                    help="override the lattice diffusion number (residual scan)")
    args = ap.parse_args()

    dx, dt, D_phys = (1.0, 1.0, 1.36e-3) if args.lattice else (5e-4, 1e-3, 3.4e-7)
    if args.d_lu is not None:
        D_phys = args.d_lu * dx**2 / dt
    ti.init(arch=ti.cpu)
    logging.getLogger("LBM").addHandler(logging.NullHandler())
    d_lu = D_phys * dt / dx**2
    tau = 3.0 * d_lu + 0.5
    print(f"scale dx={dx:g} dt={dt:g}: D_cfg={D_phys:.4e}, d_lu={d_lu:.4e}, "
          f"tau_phys={tau:.6f}, steps={args.steps}")
    print(f"{'mode':>5} {'D_eff [m2/s]':>14} {'D_eff/D_cfg':>12} {'amp[t_end]/amp[0]':>18}")
    for mode in args.modes:
        d_eff, r2, ts, amps = run(dx, dt, D_phys, mode, args.steps)
        ratio = amps[-1] / amps[0]
        print(f"{mode:>5} {d_eff:>14.5e} {d_eff / D_phys:>12.4f} {ratio:>12.4f} R2={r2:.6f}")


if __name__ == "__main__":
    main()

