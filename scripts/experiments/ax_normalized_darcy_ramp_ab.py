"""Compare sharp and normalized-ramp Darcy fields on the ax sandwich case.

The smooth field is rescaled per axial column so its radial-volume integral
of beta=epsilon*nu*Dc matches the sharp baseline, retaining the same porosity
mask and geometry. No production config or solver is changed.
"""
import argparse
import logging
import os
import sys

import numpy as np

sys.path.insert(0, "scripts/experiments")
from run_qz_wool_biomass_bed_ax import _load_solver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qz_wool_biomass_bed_ax.yaml")
    ap.add_argument("--out", default="runs/qz_bed_ax_darcy_ramp_normalized")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--half-width", type=float, default=0.001)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    lb = _load_solver(args.config, logging.getLogger("normalized-ramp"))
    dx, dt = float(lb.dx), float(lb.dt)
    solid = lb.solid.to_numpy()
    dc_sharp = lb.coefDarcy.to_numpy()
    z = np.arange(lb.nz) * dx
    # Generate the same ±half_width ramps from material-state knots, then
    # normalize each z column to the baseline beta cross-section integral.
    boundaries = (0.025, 0.040, 0.045, 0.060)
    dc_levels = (0.0, 0.125, 0.625, 0.125, 0.0)
    hw = args.half_width
    xp = [0.0]
    vals = [dc_levels[0]]
    for b, left, right in zip(boundaries, dc_levels[:-1], dc_levels[1:]):
        xp.extend((b-hw, b+hw))
        vals.extend((left, right))
    xp.append(float(z[-1]+dx)); vals.append(dc_levels[-1])
    target = np.interp(z, xp, vals).astype(np.float32)
    r = lb.r_field.to_numpy()
    eps = np.maximum(1.0-solid, 1e-12)
    # Column-wise beta weighting for exactly the same radius/porosity mask.
    sharp_beta = eps * dc_sharp
    target_beta = eps * np.broadcast_to(target[None,:], dc_sharp.shape)
    w = r[:,None]
    denom = np.sum(w*target_beta, axis=0)
    numer = np.sum(w*sharp_beta, axis=0)
    scale = np.ones(lb.nz, dtype=np.float64)
    active = denom > 0.0
    scale[active] = numer[active] / denom[active]
    dc_ramp = np.broadcast_to(target[None,:], dc_sharp.shape) * scale[None,:]
    # Keep exactly zero baseline columns zero; no artificial drag in clear duct.
    dc_ramp[:,~active] = 0.0
    lb.coefDarcy.from_numpy(dc_ramp.astype(np.float32))
    for step in range(1,args.steps+1):
        lb.step()
        if step % 5000 == 0 or step == args.steps:
            v=lb.v.to_numpy(); uz=v[:,:,1]; ur=v[:,:,0]
            js=[int(zm/dx) for zm in (.0395,.04,.0405,.0445,.045,.0455,
                                      .059,.0595,.06,.0605,.061)]
            print("step",step,"z axis row1 ringmean ur0 ur1=",[
                (round(float(z[j]*1000),2),float(uz[0,j]*dx/dt*1000),
                 float(uz[1,j]*dx/dt*1000),
                 float(np.average(uz[:,j],weights=r)*dx/dt*1000),
                 float(ur[0,j]*dx/dt*1000),float(ur[1,j]*dx/dt*1000))
                for j in js],flush=True)
    v=lb.v.to_numpy()
    np.savez(os.path.join(args.out,"fields_final.npz"),v=v,
             rho_lattice=lb.rho.to_numpy(),solid=solid,coefDarcy=dc_ramp,
             r_field=r,z=z,dx=dx,dt=dt)
    # Verify radial integrated resistance equivalence over the whole tube.
    err=np.max(np.abs(np.sum(w*eps*dc_ramp,axis=0)-numer)/np.maximum(numer,1e-30))
    with open(os.path.join(args.out,"experiment.txt"),"w",encoding="utf-8") as f:
        f.write(f"steps={args.steps}, half_width={hw}, dx={dx}, dt={dt}\n")
        f.write(f"max relative column integrated beta mismatch={err:.8e}\n")

if __name__ == "__main__":
    main()
