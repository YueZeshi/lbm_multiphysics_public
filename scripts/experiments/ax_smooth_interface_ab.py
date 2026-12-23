"""One-off A/B: smooth porous-property transitions for the ax sandwich flow.

This is an experiment, not a production config change. It reuses the archived
baseline config, then replaces solid fraction and Darcy fields in memory with
2 mm linear ramps around z=25, 40, 45, 60 mm. Geometry, boundaries, inlet,
solver and time stepping remain unchanged. Serial execution only.
"""
import argparse
import logging
import os
import sys

import numpy as np

sys.path.insert(0, "scripts/experiments")
from run_qz_wool_biomass_bed_ax import _load_solver


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/qz_wool_biomass_bed_ax.yaml")
    parser.add_argument("--out", default="runs/qz_bed_ax_smooth_interfaces")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--smooth-solid", action="store_true",
                        help="also ramp solid fraction (default keeps the sharp baseline solid mask)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    lb = _load_solver(args.config, logging.getLogger("smooth-ab"))
    dx, dt = float(lb.dx), float(lb.dt)
    z = np.arange(lb.nz, dtype=np.float64) * dx
    half_width = 0.001
    boundaries = (0.025, 0.040, 0.045, 0.060)
    states = ((0.0, 0.0), (0.1, 0.125), (0.6, 0.625), (0.1, 0.125), (0.0, 0.0))
    xp = [0.0]
    solid_knots = [states[0][0]]
    darcy_knots = [states[0][1]]
    for b, left, right in zip(boundaries, states[:-1], states[1:]):
        xp.extend((b - half_width, b + half_width))
        solid_knots.extend((left[0], right[0]))
        darcy_knots.extend((left[1], right[1]))
    xp.append(float(z[-1] + dx))
    solid_knots.append(states[-1][0])
    darcy_knots.append(states[-1][1])
    shape = (lb.nr, lb.nz)
    solid_profile = lb.solid.to_numpy().copy()
    darcy_profile = np.interp(z, xp, darcy_knots).astype(np.float32)
    if args.smooth_solid:
        solid_profile = np.broadcast_to(
            np.interp(z, xp, solid_knots).astype(np.float32), shape).copy()
    lb.solid.from_numpy(solid_profile)
    lb.coefDarcy.from_numpy(np.broadcast_to(darcy_profile, shape).copy())
    for step in range(1, args.steps + 1):
        lb.step()
        if step % 5000 == 0 or step == args.steps:
            v = lb.v.to_numpy()
            uz = v[:, :, 1]
            r = lb.r_field.to_numpy()
            probes = []
            for zm in (0.0395, 0.040, 0.0405, 0.0445, 0.045, 0.0455,
                       0.0595, 0.060, 0.0605, 0.061):
                j = min(int(zm / dx), lb.nz - 1)
                probes.append((round(float(z[j] * 1000), 2),
                               float(uz[0, j] * dx / dt * 1000),
                               float(uz[1, j] * dx / dt * 1000),
                               float(np.average(uz[:, j], weights=r) * dx / dt * 1000)))
            print("step", step, "probes(z_mm, axis,row1,ringmean mm/s)=", probes, flush=True)
    v = lb.v.to_numpy()
    np.savez(os.path.join(args.out, "fields_final.npz"), v=v,
             rho_lattice=lb.rho.to_numpy(), solid=lb.solid.to_numpy(),
             coefDarcy=lb.coefDarcy.to_numpy(), r_field=lb.r_field.to_numpy(),
             z=z, dx=dx, dt=dt)
    with open(os.path.join(args.out, "experiment.txt"), "w", encoding="utf-8") as f:
        f.write("2 mm total linear ramps (±1 mm) at 25/40/45/60 mm;\n")
        f.write("same grid, solver, BCs, inlet, viscosity and nominal plateau properties;\n")
        f.write(f"steps={args.steps}, dx={dx}, dt={dt}\n")


if __name__ == "__main__":
    main()
