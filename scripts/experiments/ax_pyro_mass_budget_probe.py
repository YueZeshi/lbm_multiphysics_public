#!/usr/bin/env python
"""ax_pyro_mass_budget_probe.py - PER-STEP mass budget of the ax flow book.

Question this probe answers (one sentence): *for an ax pyrolysis case, does every
kilogram the chemistry books end up in the flow's continuity, and when it does
not, WHICH channel took it* - boundary wall stamp / axial face / porous-drag
source moment / macro read-out clamp.

THE IDENTITY (why one H-total read settles it)
----------------------------------------------
ax strict stores the volumetric distribution ``G = r*f`` and reads the density
back as ``rho = sum_k G_k / r`` (``_flow.py::_macro_local``).  The ring volume
is ``dV_i = 2*pi*r_i*dx^2``, so

    M_rho = sum_ij rho_ij*dV_i = 2*pi*dx^2 * sum_ijk G_ijk =: M_H

IDENTICALLY - no approximation, no assumption about the populations.  The two
books can only differ where the read-out is not a pure sum:
``rho = max(sum_k G_k/r, EPS)`` (the EPS clamp) and the directed z-face
stamps, which overwrite ``rho`` from the BC.  Hence

    dM_rho - dM_H  =  read-out loss (EPS clamp / BC stamp)      [measured]
    dM_H - dM_inj  =  collision source moment + boundary stamps  [measured]
    dM_inj         =  2*pi*dx^2 * sum_i r_i * drho_i           [by construction]

and the SECOND residual is split by rows/columns, which is an exact
attribution rather than an inference:

  * streaming is a permutation of populations => its domain total is 0 and it
    contributes nothing to any row/column total;
  * the axis mirror is likewise a permutation WITHIN row 0;
  * the outer-wall stamp is the only writer of row ``nr-1``'s three incoming
    slots => ``row_res[nr-1]`` IS the wall's net mass exchange, exactly;
  * a directed z-face BC is the only writer of column 0 / nz-1 outside
    streaming => ``col_res[0] + col_res[nz-1]`` IS the axial face exchange;
  * what is left over the interior rows is the porous/Guo source's mass
    moment (``_source`` is momentum-only in intent but carries a rest-state
    mass moment unless ``set_source_mass_projection(True)``).

The chemistry side is read the same way as
``scripts/experiments/ax_strict_multiphysics_ledger.py``: FIX species = kg/m3
directly, transported species = distribution particles ``sum_q g`` (NEVER the
mass fraction ``sp_S``, which is rho-clamped and loses a factor rho).

T-CALIBRATION (the one deliberate book split): with
``basic.pyroMassSourceTCalib: T_ref`` the flow-side injection is multiplied by
``max(T_local/T_ref, 0)`` while the species and enthalpy books stay at physical
mdot.  The probe therefore reports BOTH ``inj_physical`` and ``inj_scaled`` and
flags which caliber the flow actually got, so the two-book gap can be read
without a hidden factor.

Output is ASCII-only on purpose (Windows GBK console, repo rule).

Usage (repo root, PowerShell)::

    $env:PYTHONPATH='src'
    .venv/Scripts/python.exe scripts/experiments/ax_pyro_mass_budget_probe.py ^
        --config configs/ax_strict_conservation.yaml --steps 600

    # A/B legs (each one flips exactly one channel)
    ... --srcproj 1          # porous source mass-moment projection ON
    ... --wallproj 0         # wall mass projection OFF (default)
    ... --wall-bc bb         # halfway bounce-back (wall exchange = 0 by construction)
    ... --amul 0             # chemistry OFF -> zero-source drift of the flow kernel
    ... --set basic.wallMassProjection=true
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
from ruamel.yaml import YAML

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

CONFIG = os.path.join(_ROOT, "configs", "ax_strict_conservation.yaml")
EPS = 1e-12


def _set_deep(d, dotted, raw):
    node = d
    parts = dotted.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = YAML(typ="safe").load(raw) if raw else True


def _build(a):
    cfg = YAML(typ="safe").load(open(a.config, encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"
    dt = float(cfg["timeControl"]["DT"])
    cfg["timeControl"]["endTime"] = a.steps * dt
    for ov in a.overrides:
        k, _, v = ov.partition("=")
        _set_deep(cfg, k.strip(), v.strip())
        print(f"override: {k.strip()} = {v.strip()}")
    if a.amul is not None:
        # Reaction-rate scale, NOT module.chemistry: switching the module off
        # makes the loader drop the species fields the ledgers read.
        for rxn in cfg["chemicalProperties"]["reactions"]:
            rxn["rate-constant"]["A"] = float(rxn["rate-constant"]["A"]) * a.amul
    return cfg, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--amul", type=float, default=None,
                    help="scale reaction rate-constant A (0 = chemistry off)")
    ap.add_argument("--srcproj", type=int, default=None, choices=[0, 1],
                    help="set_source_mass_projection (porous source mass moment)")
    ap.add_argument("--wallproj", type=int, default=None, choices=[0, 1],
                    help="set_wall_mass_projection (NEES stamp mass projection)")
    ap.add_argument("--wall-bc", default=None,
                    help="set_wall_bc mode: nees|bb|neen|neebn")
    ap.add_argument("--every", type=int, default=100, help="trace print period")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    cfg, dt = _build(a)
    logging.basicConfig(level=logging.WARNING)
    from LBM.run.runner import SimulationRunner

    runner = SimulationRunner(cfg, logging.getLogger("axmassbudget"))
    runner._load_all()
    lb = runner.lb
    # Compile-time gates must be armed BEFORE anything seeds or runs: the wall /
    # source closures are ti.static branches, so a flag flipped after
    # init_simulation() silently leaves the default branch in the compiled
    # kernel (measured: --wall-bc bb produced numbers identical to nees).
    if a.srcproj is not None:
        lb.set_source_mass_projection(bool(a.srcproj))
    if a.wallproj is not None:
        lb.set_wall_mass_projection(bool(a.wallproj))
    if a.wall_bc:
        lb.set_wall_bc(a.wall_bc)
    runner._load_initial()
    lb.init_simulation()

    nr, nz, dx = int(lb.nr), int(lb.nz), float(lb.dx)
    r = lb.r_field.to_numpy().astype(np.float64)              # (nr,)
    ann = 2.0 * np.pi * dx * dx                              # M = ann * sum G
    dV = ann * (r[:, None] * np.ones((1, nz)))
    t_ref = float(getattr(lb, "_pyro_tcalib_ref", 0.0) or 0.0)
    TF_ref = float(lb.TF_v_ref)
    TF_scale = float(lb.TF_v_scale)

    names = list(lb.specieName)
    idx = {n: names.index(n) for n in names}
    is_fix = {n: bool(lb.species_objs[idx[n]].FIX) for n in names}
    fix_idx = {n: lb._fix_name_idx[n] for n in names if is_fix[n]}
    nonfix_idx = {n: lb._nonfix_sp_idx.index(idx[n]) for n in names if not is_fix[n]}

    def species_mass():
        """kg. FIX = sp_FIX_S; transported = sum_q g particles (never sp_S)."""
        out = {}
        for n in names:
            if is_fix[n]:
                out[n] = float((lb.sp_FIX_S[fix_idx[n]].to_numpy().astype(np.float64) * dV).sum())
            else:
                k = nonfix_idx[n]
                out[n] = float(ann * sum(
                    lb.sp_g_comp[k][q].to_numpy().astype(np.float64) for q in range(5)).sum())
        return out

    def H_total():
        return ann * float(lb.G_comp.to_numpy().astype(np.float64).sum())

    def rho_mass():
        return float((lb.rho.to_numpy().astype(np.float64) * dV).sum())

    def gas_phi():
        """Absolute gas concentration sum (kg/m3) per cell = sum_k phi_k."""
        tot = np.zeros((nr, nz))
        for n in names:
            if is_fix[n]:
                continue
            k = nonfix_idx[n]
            tot += sum(lb.sp_g_comp[k][q].to_numpy().astype(np.float64)
                       for q in range(5)) / r[:, None]
        return tot

    H0, Mr0 = H_total(), rho_mass()
    spec0 = species_mass()
    gas0 = sum(v for n, v in spec0.items() if not is_fix[n])
    skel0 = sum(v for n, v in spec0.items() if is_fix[n])
    print(f"=== ax per-step mass budget: {nr}x{nz} DX={dx:g} DT={dt:g} "
          f"{a.steps} steps ===")
    print(f"tree config = {os.path.relpath(a.config, _ROOT)}")
    print(f"switches: srcproj={lb._source_mass_projection} "
          f"wallproj={lb._wall_mass_projection} wall_bc={lb._wall_bc_mode} "
          f"axis_bc={lb._axis_bc_mode} pyro_src={lb._pyro_mass_source_strict} "
          f"tcalib={t_ref:g}")
    print(f"init: M_rho={Mr0:.6e} kg  M_H={H0:.6e} kg  "
          f"M_rho-M_H={Mr0 - H0:+.3e}  species gas={gas0:.6e}  skel={skel0:.6e}")
    rho = lb.rho.to_numpy().astype(np.float64)
    print(f"rho init: min={rho.min():.6g} max={rho.max():.6g} "
          f"(spread {rho.max() - rho.min():.3g})")

    acc = dict(inj_phys=0.0, inj_scaled=0.0, dM_H=0.0, dM_rho=0.0,
               wall=0.0, zface=0.0, interior=0.0, readout=0.0,
               max_wall_step=0.0, max_readout_step=0.0, drho_left=0.0,
               part_gap=0.0)
    trace = []
    for k in range(1, a.steps + 1):
        G0 = lb.G_comp.to_numpy().astype(np.float64)
        drho = lb.drho.to_numpy().astype(np.float64)
        acc["drho_left"] = max(acc["drho_left"], float(np.abs(drho).max()))
        if t_ref > 0.0:
            T = TF_ref + TF_scale * lb.TF_S.to_numpy().astype(np.float64)
            fac = np.maximum(T / t_ref, 0.0)
        else:
            fac = np.ones((nr, nz))
        inj_p = float((drho * dV).sum())
        inj_s = float((drho * fac * dV).sum())
        M_H_pre, M_rho_pre = H_total(), rho_mass()

        lb.step()

        G1 = lb.G_comp.to_numpy().astype(np.float64)
        M_H_post, M_rho_post = H_total(), rho_mass()
        dG = G1 - G0
        row = ann * dG.sum(axis=(1, 2))                  # (nr,)
        col = ann * dG.sum(axis=(0, 2))                  # (nz,)
        # Injection per row / per column in the SAME caliber the flow got.
        # Sum_k r_i*drho*fac*w9[k] = r_i*drho*fac (sum_k w9 = 1), and
        # M_H = ann*sum G, so both carry the ann = 2*pi*dx^2 factor once.
        src_cell = drho * fac
        inj_row = ann * r * src_cell.sum(axis=1)
        inj_col = ann * (src_cell * r[:, None]).sum(axis=0)
        res_row = row - inj_row
        res_col = col - inj_col
        wall = float(res_row[nr - 1])
        zface = float(res_col[0] + res_col[nz - 1])
        interior = float(res_row[:nr - 1].sum())
        # Rows and columns are DIFFERENT partitions of the same delta; streaming
        # and the axis mirror are permutations, so both totals must equal
        # dM_H - injection.  Any gap here is a bug in the attribution, not
        # physics - that is what makes the split usable as evidence.
        part_gap = float(res_row.sum() - res_col.sum())
        dM_H = M_H_post - M_H_pre
        dM_rho = M_rho_post - M_rho_pre

        acc["inj_phys"] += inj_p
        acc["inj_scaled"] += inj_s
        acc["dM_H"] += dM_H
        acc["dM_rho"] += dM_rho
        acc["wall"] += wall
        acc["zface"] += zface
        acc["interior"] += interior
        acc["readout"] += dM_rho - dM_H
        acc["max_wall_step"] = max(acc["max_wall_step"], abs(wall))
        acc["max_readout_step"] = max(acc["max_readout_step"], abs(dM_rho - dM_H))
        acc["part_gap"] = max(acc["part_gap"], abs(part_gap))
        if k % a.every == 0 or k == a.steps:
            trace.append((k, dM_rho, inj_s, wall, zface, interior, dM_rho - dM_H))
            print(f"  step {k:6d}  dM_rho={dM_rho:+.4e} inj={inj_s:+.4e} "
                  f"wallrow={wall:+.3e} interior_row={interior:+.3e} "
                  f"axial_cols={zface:+.3e} readout={dM_rho - dM_H:+.3e}")

    spec1 = species_mass()
    last_promise = float((lb.drho.to_numpy().astype(np.float64) * dV).sum())
    gas1 = sum(v for n, v in spec1.items() if not is_fix[n])
    skel1 = sum(v for n, v in spec1.items() if is_fix[n])
    rho = lb.rho.to_numpy().astype(np.float64)
    phi = gas_phi()
    num = float((r[:, None] * phi).sum())
    den = float((r[:, None] * rho).sum())
    drho_after = lb.drho.to_numpy().astype(np.float64)

    print("\n--- cumulative budget (kg) ---")
    print(f"  chemistry promise, PHYSICAL caliber  sum drho*dV        = {acc['inj_phys']:+.6e}")
    print(f"  chemistry promise, FLOW caliber      sum drho*(T/Tref)*dV = {acc['inj_scaled']:+.6e}"
          f"   (tcalib_ref={t_ref:g})")
    print(f"  flow H-total change                   dM_H              = {acc['dM_H']:+.6e}")
    print(f"  flow rho-book change                  dM_rho            = {acc['dM_rho']:+.6e}")
    # Two INDEPENDENT partitions of the same residual.  The three lines of the
    # first partition must sum to (dM_H - inj); the second, likewise.  Mixing
    # them (e.g. adding the axial-face number to the wall+interior sum)
    # double-counts and is how an earlier revision of this probe printed a
    # closure check that never closed.
    leak = acc["dM_H"] - acc["inj_scaled"]
    print(f"  leak = dM_H - promise                                   = {leak:+.6e}")
    print(f"    [row partition]   wall row nr-1                      = {acc['wall']:+.6e}"
          f"   max/step {acc['max_wall_step']:.3e}")
    print(f"                    interior rows 0..nr-2                = {acc['interior']:+.6e}")
    print(f"                    sum                                = "
          f"{acc['wall'] + acc['interior']:+.6e}"
          f"   (residual {leak - acc['wall'] - acc['interior']:+.3e})")
    print(f"    [col partition]   axial faces col 0 + col nz-1       = {acc['zface']:+.6e}")
    print(f"                    interior columns 1..nz-2            = "
          f"{leak - acc['zface']:+.6e}")
    print(f"                    sum                                = {leak:+.6e}")
    print(f"  read-out loss  dM_rho - dM_H (EPS clamp / BC rho stamp) = {acc['readout']:+.6e}"
          f"   max/step {acc['max_readout_step']:.3e}")
    resid = acc["dM_H"] - acc["inj_scaled"]
    print("  promise vintage: the drho written by the LAST step is not injected "
          "until the next one;")
    print(f"    one-step tail not yet injected = {last_promise:+.3e}"
          f"   (add it to the promise to compare against the last dM_H)")
    print("\n--- two books ---")
    print(f"  species gas   dM = {gas1 - gas0:+.6e}   "
          f"flow rho dM = {acc['dM_rho']:+.6e}   gap = "
          f"{(gas1 - gas0) - acc['dM_rho']:+.3e}")
    print(f"  skeleton      dM = {skel1 - skel0:+.6e}")
    print(f"  TOTAL  d(M_gas + M_skel) = {(acc['dM_rho'] + skel1 - skel0):+.6e}"
          f"   rel. to init = "
          f"{abs(acc['dM_rho'] + skel1 - skel0) / max(abs(Mr0 + skel0), 1e-300):.2e}")
    print(f"  ring-weighted sum(phi)/rho = {num / den if den else float('nan'):.6f}"
          f"   (1.0 = the flow rho book equals the species concentration book)")
    print(f"  rho final: min={rho.min():.6g} max={rho.max():.6g}")
    print(f"  drho left after last step: max|drho| = {np.abs(drho_after).max():.3e}"
          f"   (max pending during run {acc['drho_left']:.3e})")
    if a.json:
        import json
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({**{k: float(v) for k, v in acc.items()},
                       "M_rho0": Mr0, "M_H0": H0, "gas0": gas0, "skel0": skel0,
                       "trace": [[float(x) for x in row] for row in trace]}, fh, indent=1)
        print(f"json -> {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
