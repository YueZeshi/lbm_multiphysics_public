"""Mass / flow conservation audit for the ax pyrolysis pipe case.

Drives ``configs/thick_particle_ax_pipe`` through the runner path for a
bounded window and closes three ledgers (all in lattice-consistent units —
the residuals are dimensionless ratios):

  1. carrier flow   mdot_out(t) - mdot_in(t) == d(M_gas)/dt  (steady: ~0)
  2. devolatilization  dM_wood == -(dM_tar + dM_syngas + dM_int*Y…) within
     the reaction network (report each species' dM for inspection)
  3. boundaries     inlet face delivers the prescribed u_bc flux; the two
     z-face fluxes bracket the domain accumulation

Usage:
    python scripts/probe/ax_pyro_mass_audit.py [--steps 20000]
"""
import argparse
import logging
import os
import sys

import numpy as np
from ruamel.yaml import YAML

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from LBM.run.runner import SimulationRunner  # noqa: E402

SNAP_EVERY = 500  # steps between flux samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()

    cfg_path = a.config or os.path.join(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))), "configs",
        "thick_particle_ax_pipe.yaml")
    cfg = YAML(typ="safe").load(open(cfg_path, encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"
    dt = float(cfg["timeControl"]["DT"])
    cfg["timeControl"]["endTime"] = a.steps * dt
    out = cfg.setdefault("outputControl", {})
    if "vtk" in out:
        out["vtk"]["interval"] = 10**9
    if "snapshot" in out:
        out["snapshot"]["interval"] = 10**9
    cfg.pop("sampling", None)

    logger = logging.getLogger("pyro-audit")
    logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.WARNING)

    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    nr = lb.nr
    r = np.array([lb.r_field[i] for i in range(nr)])
    w_cell = 2.0 * np.pi * r[:, None] * lb.dx * lb.dx   # cell volume
    w_zface = 2.0 * np.pi * r * lb.dx               # z-face annulus area
    names = list(lb.specieName)
    # FIX species live in a compact list; map through the solver's index
    fix_map = {}
    for n in names:
        sp = lb.species[names.index(n)]
        if sp.fix:
            fix_map[n] = lb._fix_name_idx[n]

    def masses():
        vals = {}
        rho = lb.rho.to_numpy()
        for n in names:
            sp = lb.species[names.index(n)]
            if sp.fix:
                vals[n] = float(np.sum(lb.sp_FIX_S[fix_map[n]].to_numpy() * w_cell))
            else:
                vals[n] = float(np.sum(rho * sp.S.to_numpy() * w_cell))
        m_gas = float(np.sum(rho * w_cell))
        return vals, m_gas

    def z_flux(j):
        rho = lb.rho.to_numpy()[:, j]
        vel = lb.v.to_numpy()
        uz = vel[:, j, 1]
        return float(np.sum(rho * uz * w_zface))

    def sp_z_flux(j, name):
        """Per-species mass flux through z-face column j."""
        sp = lb.species[names.index(name)]
        if sp.fix:
            return 0.0
        rho = lb.rho.to_numpy()[:, j]
        Y = sp.S.to_numpy()[:, j]
        vel = lb.v.to_numpy()
        uz = vel[:, j, 1]
        return float(np.sum(rho * Y * uz * w_zface))

    v, m_gas0 = masses()
    print("initial species masses (LU):")
    for n, x in v.items():
        print(f"  {n:14s} {x:.6e}")
    print(f"  {'M_gas':14s} {m_gas0:.6e}")

    # solid energy measure: Phi = sum(w * cp_s * rhos * TS_S)  (normalized
    # units, rhos constant — porosityEvolution off in this config).  The
    # solid has NO open faces (TS confined to the particle), so the unit-free
    # identity  dPhi == sum(w * cp_s * rhos * TS_dS)  must close over any
    # window: exchange, radiation and reaction heat all enter through TS_dS.
    cp_s = float(cfg["thermalPropertiesSolid"]["capacity"]["value"])
    rhos = lb.rhos.to_numpy()
    W_s = cp_s * rhos * w_cell

    def phi_solid():
        return float(np.sum(W_s * lb.TS_S.to_numpy()))

    phi_s0 = phi_solid()

    acc_ts = [0.0]
    #: the dS clear folded into step_ab_macro_scalar (the former
    # standalone reset_scalar_sources kernel is gone).  The quantity this probe
    # wants is the TS_dS the collision just CONSUMED — collision reads dS but
    # never clears it, so sampling immediately after the collision kernel yields
    # the identical value the old pre-reset hook captured (nothing between the
    # collision and the clear touches dS).  Weighted integral unchanged.
    orig_collide = lb.scalar.step_ab_scalar_sources

    def collide_wrap():
        orig_collide()
        acc_ts[0] += float(np.sum(lb.TS_dS.to_numpy() * W_s))
    lb.scalar.step_ab_scalar_sources = collide_wrap

    gas_names = [n for n in names if not lb.species[names.index(n)].fix]
    mdot_in_samples, mdot_out_samples = [], []
    sp_out_samples = {n: [] for n in gas_names}
    sp_in_samples = {n: [] for n in gas_names}
    ledger = []
    for k in range(1, a.steps + 1):
        lb.step()
        if k % SNAP_EVERY == 0 or k == 1:
            if not (np.isfinite(acc_ts[0]) and np.isfinite(phi_solid())):
                print(f"NaN entered by step {k}: acc_ts={acc_ts[0]:.3e} "
                      f"phi={phi_solid():.3e}")
                break
            mdot_in_samples.append(z_flux(1))
            mdot_out_samples.append(z_flux(lb.nz - 2))
            for n in gas_names:
                sp_out_samples[n].append(sp_z_flux(lb.nz - 2, n))
                sp_in_samples[n].append(sp_z_flux(1, n))
            v, m_gas = masses()
            ledger.append((k * dt, m_gas, dict(v)))

    mdot_in = float(np.mean(mdot_in_samples))
    mdot_out = float(np.mean(mdot_out_samples))
    t0, m_gasA, vA = ledger[0]
    t1, m_gasZ, vZ = ledger[-1]
    window = t1 - t0
    dM_gas = m_gasZ - m_gasA

    print("\n=== mass / flow ledger (LU) ===")
    print(f"window            : {t0:.2f} .. {t1:.2f} s ({window:.2f} s)")
    print(f"mdot_in (mean)    : {mdot_in:+.6e}")
    print(f"mdot_out (mean)   : {mdot_out:+.6e}")
    net_flux = (mdot_in - mdot_out) * window
    print(f"(mdot_in-mdot_out)*dt_window : {net_flux:+.6e}")
    print(f"dM_gas over window: {dM_gas:+.6e}")
    denom = max(abs(net_flux), abs(dM_gas), 1e-30)
    print(f"closure |dM - net_flux| / max = {abs(dM_gas - net_flux)/denom*100:.3f} %")
    print("\nspecies mass change over window (LU):")
    for n in names:
        dv = vZ[n] - vA[n]
        print(f"  {n:14s} {vA[n]:.6e} -> {vZ[n]:.6e}  d={dv:+.3e}")
    v_gas_names = [n for n in names if not lb.species[names.index(n)].fix]
    dv_gas_species = sum(vZ[n] - vA[n] for n in v_gas_names)
    dv_solid = sum(vZ[n] - vA[n] for n in names if lb.species[names.index(n)].fix)
    print(f"  sum d(gas species) = {dv_gas_species:+.3e};  d(M_gas) = {dM_gas:+.3e} "
          f"(drho-carrier contribution = {dM_gas - dv_gas_species:+.3e})")
    print(f"  sum d(solid species) = {dv_solid:+.3e}  (devol balance: solid loss vs gas gain)")
    bal = (dv_solid + dv_gas_species)
    print(f"  solid+gas species balance residual = {bal:+.3e}"
          f"  ({abs(bal)/max(abs(dv_solid), 1e-30)*100:.2f} % of solid change)")
    # close the balance with the species escaping through the z faces
    # (trapezoid over the samples; coarse SNAP_EVERY resolution -> % level)
    esc = 0.0
    for n in gas_names:
        f_out = np.trapezoid(np.array(sp_out_samples[n]), dx=SNAP_EVERY * dt)
        f_in = np.trapezoid(np.array(sp_in_samples[n]), dx=SNAP_EVERY * dt)
        esc += f_out - f_in
    print(f"  species net escape through z faces = {esc:+.3e}")
    closed = bal + esc
    print(f"  balance + escape (true conservation residual) = {closed:+.3e}"
          f"  ({abs(closed)/max(abs(dv_solid), 1e-30)*100:.2f} % of solid change)")

    # solid energy ledger: dPhi vs the dS injections (unit-free)
    phi_s1 = phi_solid()
    d_phi = phi_s1 - phi_s0
    print("\n=== solid energy ledger (normalized units) ===")
    print(f"dPhi_solid          : {d_phi:+.6e}")
    print(f"sum(TS_dS) injected : {acc_ts[0]:+.6e}")
    denom_e = max(abs(d_phi), abs(acc_ts[0]), 1e-30)
    print(f"closure |dPhi - inj| / max = {abs(d_phi - acc_ts[0])/denom_e*100:.3f} %")


if __name__ == "__main__":
    main()
