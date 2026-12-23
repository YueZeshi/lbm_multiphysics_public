#!/usr/bin/env python
"""Do the three mass/enthalpy books still agree when pyroMassSourceTCalib is ON?

`ab_inject_pyro_mass` scales the *continuity* injection by max(T/T_ref, 0)
(`_flow.py:733`) to reproduce OpenFOAM's `div u = mdot / rho_g(T)` caliber,
while the species book and the enthalpy companion stay at the physical
mdot (`_chemical.py:659` uses the un-scaled `drho_final`).  That is a deliberate
decoupling, and it means one of the solver's oldest identities —

    rho  ==  sum_q phi_q      (ax closure convention: at rho_cfg = 1 the mass
                               fraction equals the absolute concentration)

— is no longer true by construction.  This instrument measures by how much, over
the burn window, and whether the enthalpy book follows the mass book or the
flow book.

Sampled every SAMPLE_EVERY lattice steps (read-only field reductions through the
class-level `step` wrapper — the stepping kernels are untouched, and probe-read
cleanliness on this family is measured in report 25.7: 8 extra point probes came
back bit-identical):

  phi_over_rho_ring   ring-weighted  (sum_q rho*S_q) / rho     -> 1.0 means the
                      books still agree
  phi_over_rho_max    worst cell (the closure convention is exact where it is
                      violated most)
  T_over_Tref_mean    the injected volume factor, for attribution
  rho_ring_kg         ring-weighted gas "mass" in lattice units
  phi_ring            ring-weighted absolute gas concentration

Run once per caliber and diff, e.g.:

    PYTHONPATH=src .venv/Scripts/python.exe \
        scripts/experiments/ax_thermochem_mass_books_ledger.py --seconds 240 --tag tcon
    ... --tag tcoff --set basic.pyroMassSourceTCalib=0.0
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml"
SAMPLE_EVERY = 1000


def _set_deep(d, dotted, raw):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(raw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=240.0)
    ap.add_argument("--tag", default="tcon")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    args = ap.parse_args()

    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    for ov in args.overrides:
        k, _, v = ov.partition("=")
        _set_deep(cfg, k.strip(), v.strip())
        print(f"override: {k} = {v}")
    dt = float(cfg["timeControl"]["DT"])
    cfg["timeControl"] = {"startTime": 0, "endTime": args.seconds, "DT": dt}
    out = cfg.setdefault("outputControl", {})
    out["path"] = str(ROOT / "_tmp" / f"vtk_books_{args.tag}")
    out["vtk"] = {"interval": 1e9}
    out["snapshot"] = {"interval": 1e9}
    out["checkpoint"] = {"enabled": False}
    cfg["sampling"] = {"output_dir": str(ROOT / "_tmp" / f"sampling_books_{args.tag}"),
                       "interval": 5.0, "clear": True,
                       "items": [{"type": "global_integral", "field": "wood.S"},
                                 {"type": "global_integral", "field": "char.S"}]}
    cfg.setdefault("basic", {})["name"] = f"books_{args.tag}"

    import LBM
    from LBM.LBM_ax._evolution import AxialEvolution
    from LBM.run.runner import SimulationRunner

    print(f"tree = {LBM.__file__}")
    trace = []
    inner = AxialEvolution.step
    box = {"n": 0}

    def sample(self):
        rho = self.rho.to_numpy()
        S = [sp.to_numpy() for sp in (self.sp_S or [])]
        r = np.broadcast_to(self.r_field.to_numpy()[:, None], rho.shape)
        phi = sum(s * rho for s in S) if S else np.zeros_like(rho)
        T = float(self.TF_v_ref) + float(self.TF_v_scale) * self.TF_S.to_numpy()
        ratio = np.divide(phi, rho, out=np.zeros_like(phi), where=rho > 1e-12)
        wsum = float(r.sum())
        trace.append({
            "t_s": float(self.tLattice) * float(self.dt),
            "phi_over_rho_ring": float((r * ratio).sum() / wsum),
            "phi_over_rho_max": float(ratio.max()),
            "rho_ring": float((r * rho).sum() / wsum),
            "T_over_Tref_mean": float((r * (T / max(float(getattr(self, "_pyro_tcalib_ref", 0.0)) or 305.0, 1e-30))).sum() / wsum),
            "rho_max": float(rho.max()),
            "gas_cells": int((phi > 0).sum()),
        })

    def step_patched(self, *a, **kw):
        inner(self, *a, **kw)
        box["n"] += 1
        if box["n"] % SAMPLE_EVERY == 0:
            sample(self)

    AxialEvolution.step = step_patched
    try:
        SimulationRunner(cfg, logging.getLogger(f"books:{args.tag}")).run(mode="production")
    finally:
        AxialEvolution.step = inner

    if not trace:
        raise SystemExit("no samples — clock/patch problem")
    res = {"tag": args.tag, "tree": LBM.__file__, "overrides": args.overrides,
           "seconds": args.seconds, "steps": box["n"],
           "final": trace[-1],
           "phi_over_rho_ring_min": min(t["phi_over_rho_ring"] for t in trace),
           "phi_over_rho_ring_max": max(t["phi_over_rho_ring"] for t in trace),
           "phi_over_rho_cell_max": max(t["phi_over_rho_max"] for t in trace),
           "trace": trace}
    path = ROOT / "_tmp" / f"books_{args.tag}.json"
    path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nsteps={box['n']}  samples={len(trace)}")
    for k in ("phi_over_rho_ring_min", "phi_over_rho_ring_max",
              "phi_over_rho_cell_max"):
        print(f"  {k:24s} = {res[k]:.5f}")
    print(f"  final                  = {res['final']}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
