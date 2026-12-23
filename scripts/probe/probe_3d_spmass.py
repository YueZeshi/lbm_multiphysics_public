"""probe_3d_spmass.py — locate the 3D species-field mass inflation.

The calibrated (R6=2.14e5) 3D park_open case: after wood exhausts (~30s), the
syngas mass keeps growing 4× (2.3e-5 → 1.7e-4 kg) — mass creation. This probe
runs to ~32s then audits per-step species mass balance:
  ΔΣg (raw, all cells) vs ΣdS (reaction source) vs BC-boundary contribution.

Usage: python scripts/probe_3d_spmass.py [--arch gpu|cpu]
"""
import argparse
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

CONFIG = os.path.join(REPO, "configs", "park_open_3d.yaml")
SPECIES = ["wood", "intermediate", "char", "tar", "syngas"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--steps", type=int, default=32000)
    ap.add_argument("--audit-from", type=int, default=28000)
    ap.add_argument("--audit-n", type=int, default=200)
    args = ap.parse_args()

    import logging

    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    with open(CONFIG, "r", encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = args.arch
    logger = logging.getLogger("probe3dsp")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    solid = lb.solid.to_numpy()
    t0 = time.time()
    print(f"[probe] warmup to {args.audit_from} steps...")
    for s in range(args.audit_from):
        lb.step()
        if s % 8000 == 0:
            print(f"  step {s} t={s*lb.dt:.2f}s ({time.time()-t0:.0f}s wall)", flush=True)

    # Audit window: track Σraw_S per species, ΣdS per species, and the
    # boundary-cell contribution (cells on the 6 faces).
    nx, ny, nz = solid.shape
    in_bdy = np.zeros(solid.shape, dtype=bool)
    in_bdy[0, :, :] = True; in_bdy[-1, :, :] = True
    in_bdy[:, 0, :] = True; in_bdy[:, -1, :] = True
    in_bdy[:, :, 0] = True; in_bdy[:, :, -1] = True
    in_fluid = solid < 1
    in_fluid_bdy = in_fluid & in_bdy  # noqa: F841 (reserved for BC-split audit)

    prev_raw = {n: np.sum(lb.species[lb.specieName.index(n)].raw_S.to_numpy())
                for n in SPECIES}
    print(f"[probe] audit start t={args.audit_from*lb.dt:.3f}s")
    for k in range(args.audit_n):
        lb.step()
        s = args.audit_from + k + 1
        # species dS (reaction source, raw units for non-FIX; S units for FIX)
        dS = {}
        for n in SPECIES:
            sp = lb.species[lb.specieName.index(n)]
            dS[n] = float(np.sum(sp.dS.to_numpy()))
        # raw mass now
        raw = {n: np.sum(lb.species[lb.specieName.index(n)].raw_S.to_numpy())
               for n in SPECIES}
        if k % 20 == 0:
            rho_mean = float(np.mean(lb.rho.to_numpy()))
            parts = "  ".join(f"{n}:{raw[n]:.4e}(Δ{raw[n]-prev_raw[n]:+.3e})" for n in SPECIES)
            ds_parts = "  ".join(f"{n}:{dS[n]:+.3e}" for n in SPECIES)
            print(f"  t={s*lb.dt:6.3f}s rho_mean={rho_mean:.4f}  {parts}")
            print(f"        dS(source): {ds_parts}")
        prev_raw = raw
    print(f"[probe] done ({time.time()-t0:.0f}s wall)")


if __name__ == "__main__":
    main()
