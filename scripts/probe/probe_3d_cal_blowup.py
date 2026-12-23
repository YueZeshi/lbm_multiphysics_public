"""probe_3d_cal_blowup.py — locate the first non-finite / runaway field in the
calibrated (R6=2.14e5) park_open 3D case, which blows up at ~30s while the
paper-config (R6=4.28e6) 3D case was stable.

Usage: python scripts/probe_3d_cal_blowup.py [--arch gpu|cpu] [--scan-from N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

CONFIG = os.path.join(REPO, "configs", "park_open_3d.yaml")
SPECIES = ["wood", "intermediate", "char", "tar", "syngas"]


def first_bad(lb):
    """Return list of (field, cell, value) that are non-finite or out of range."""
    probes = []
    for tag, arr in (("rho", lb.rho.to_numpy()), ("rhos", lb.rhos.to_numpy()),
                     ("TF.S", lb.TF.S.to_numpy()), ("TS.S", lb.TS.S.to_numpy()),
                     ("v", lb.v.to_numpy()), ("drho", lb.drho.to_numpy())):
        bad = ~np.isfinite(arr)
        if bad.any():
            idx = np.argwhere(bad)[0]
            probes.append((tag, tuple(idx), float(arr[tuple(idx)])))
    for name in SPECIES:
        sp = lb.species[lb.specieName.index(name)]
        S = sp.S.to_numpy()
        bad = ~np.isfinite(S)
        if bad.any():
            idx = np.argwhere(bad)[0]
            probes.append((f"{name}.S", tuple(idx), float(S[tuple(idx)])))
        if not sp.fix:
            for tag, arr in (("raw", sp.raw_S.to_numpy()), ("dS", sp.dS.to_numpy())):
                bad = ~np.isfinite(arr)
                if bad.any():
                    idx = np.argwhere(bad)[0]
                    probes.append((f"{name}.{tag}", tuple(idx), float(arr[tuple(idx)])))
        else:
            arr = sp.dS.to_numpy()
            bad = ~np.isfinite(arr)
            if bad.any():
                idx = np.argwhere(bad)[0]
                probes.append((f"{name}.dS", tuple(idx), float(arr[tuple(idx)])))
    return probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--scan-from", type=int, default=26000, help="start NaN scan at this step")
    ap.add_argument("--max-steps", type=int, default=32000)
    ap.add_argument("--out", default=os.path.join(REPO, "output_cal3d_probe"))
    args = ap.parse_args()

    import logging

    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    with open(CONFIG, "r", encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = args.arch

    logger = logging.getLogger("probe3dcal")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    for s in range(args.max_steps):
        lb.step()
        if s >= args.scan_from:
            probes = first_bad(lb)
            if probes:
                t_phys = lb.tLattice * lb.dt
                logger.info(f"[probe] ★ non-finite at step {s} t={t_phys:.3f}s: {probes}")
                # also snapshot key stats
                rho = lb.rho.to_numpy()
                v = lb.v.to_numpy()
                vmax = float(np.max(np.abs(v))) if np.isfinite(v).any() else float("nan")
                summary = {
                    "step": int(s), "t_phys": float(t_phys),
                    "probes": [[str(p[0]), [int(x) for x in p[1]], p[2]] for p in probes],
                    "rho_max": float(np.nanmax(rho)) if np.isfinite(rho).any() else None,
                    "rho_mean": float(np.nanmean(rho)) if np.isfinite(rho).any() else None,
                    "v_max": vmax,
                    "wall_s": time.time() - t0,
                }
                with open(os.path.join(args.out, "blowup_report.json"), "w") as f:
                    json.dump(summary, f, indent=1)
                logger.info(f"[probe] summary={summary}")
                return
        if s % 2000 == 0:
            rho = lb.rho.to_numpy()
            v = lb.v.to_numpy()
            vmax = float(np.max(np.abs(v))) if np.isfinite(v).any() else float("nan")
            rho_max = float(np.nanmax(rho)) if np.isfinite(rho).any() else float("nan")
            logger.info(f"[probe] step {s} t={lb.tLattice*lb.dt:7.3f}s "
                        f"rho_max={rho_max:.5g} rho_mean={float(np.nanmean(rho)):.5g} "
                        f"v_max={vmax:.5g} ({time.time()-t0:.0f}s wall)")
    logger.info(f"[probe] finished {args.max_steps} steps without non-finite")


if __name__ == "__main__":
    main()
