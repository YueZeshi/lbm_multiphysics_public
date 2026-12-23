"""Grid-sensitivity driver for the axisymmetric porous sandwich.

Default uses fixed physical properties with the existing acoustic-like dt~dx
scaling; ``--diffusive-scaling`` uses dt~dx^2 to keep nu_lu fixed as dx shrinks.
``--match-lattice`` instead changes SI properties to hold lattice viscosity and
Darcy coefficient fixed, as a separate sensitivity experiment.
"""
import logging
import os
import sys

import numpy as np
from ruamel.yaml import YAML

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

from LBM.run.runner import SimulationRunner


def main():
    config = "configs/qz_wool_biomass_bed_ax.yaml"
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--dx", type=float, default=0.00025)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--out", default="runs/qz_bed_ax_half_dx_sharp")
    parser.add_argument("--diffusive-scaling", action="store_true")
    parser.add_argument("--match-lattice", action="store_true")
    args = parser.parse_args()
    out = args.out
    if os.path.exists(os.path.join(out, "fields_final.npz")):
        raise FileExistsError(f"refusing to overwrite existing fields: {out}")
    os.makedirs(out, exist_ok=True)
    with open(config, encoding="utf-8") as f:
        cfg = YAML().load(f)
    dx_requested = float(args.dx)
    if dx_requested <= 0.0 or dx_requested > 0.0005:
        raise ValueError("--dx must be in (0, 0.0005] m for this refinement driver")
    dt_requested = dx_requested * (dx_requested / 0.0005) if args.diffusive_scaling else dx_requested
    cfg["spaceControl"]["DX"] = dx_requested
    cfg["spaceControl"]["geometry"][0] = 0.0075 - dx_requested
    cfg["timeControl"]["DT"] = dt_requested
    scale = dx_requested / 0.0005
    if args.match_lattice:
        # Fixed nu_lu and Darcy lattice coefficient require nu_SI*scale
        # and Darcy_SI/scale^2, regardless of timestep scaling.
        cfg["flowProperties"]["viscosity"]["value"] *= scale
        for zone in cfg["initialCondition"]["solid"].values():
            zone["darcy"] = float(zone["darcy"]) / (scale * scale)
    cfg["timeControl"]["endTime"] = args.steps * dt_requested
    logging.basicConfig(level=logging.WARNING)
    runner = SimulationRunner(cfg, logging.getLogger("ax-half-dx"))
    runner.mode = "production"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()
    dx, dt = float(lb.dx), float(lb.dt)
    z = np.arange(lb.nz) * dx
    r = lb.r_field.to_numpy()
    probes_m = (0.0395, 0.040, 0.0405, 0.0445, 0.045, 0.0455,
                0.059, 0.0595, 0.060, 0.0605, 0.061)
    for step in range(1, args.steps+1):
        lb.step()
        if step % 10000 == 0 or step == args.steps:
            v = lb.v.to_numpy()
            uz, ur = v[:, :, 1], v[:, :, 0]
            vals=[]
            for zm in probes_m:
                j=min(int(round((zm-z[0])/dx)),lb.nz-1)
                vals.append((round(float(z[j]*1000),3),
                             float(uz[0,j]*dx/dt*1000),
                             float(uz[1,j]*dx/dt*1000),
                             float(np.average(uz[:,j],weights=r)*dx/dt*1000),
                             float(ur[0,j]*dx/dt*1000)))
            print("step",step,"physical_time",step*dt,"(z_mm,axis,row1,ringmean,ur0)=",vals,flush=True)
    v=lb.v.to_numpy()
    np.savez(os.path.join(out,"fields_final.npz"),v=v,
             rho_lattice=lb.rho.to_numpy(),solid=lb.solid.to_numpy(),
             coefDarcy=lb.coefDarcy.to_numpy(),r_field=r,z=z,dx=dx,dt=dt)
    mode = "matched-lattice" if args.match_lattice else "fixed-physical-properties"
    with open(os.path.join(out,"experiment.txt"),"w",encoding="utf-8") as f:
        f.write(f"sharp interfaces; mode={mode}; dx={dx}; dt={dt}; steps={args.steps}; nu_lu={lb.visco}; diffusive_scaling={args.diffusive_scaling}\n")

if __name__ == "__main__":
    main()
