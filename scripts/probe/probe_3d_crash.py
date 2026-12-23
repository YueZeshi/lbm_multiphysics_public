"""3D 崩溃探针: 跑到 t≈22.5s 后逐 step 扫描 NaN, 在首个 NaN 处停住并全量 dump。

用法:
    python scripts/probe_3d_crash.py [--arch gpu|cpu] [--scan-from 22500] [--out DIR]

输出 (npz 序列 + JSON):
    <out>/probe_3d/step_<n>.npz   每 100 步一次的常规 dump (字段见下)
    <out>/probe_3d/crash_<n>.npz  首个 NaN 处的全量 dump + nan 统计
    <out>/probe_3d/crash_report.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

CONFIG = os.path.join(REPO, "configs", "thick_particle_3d.yaml")
SPECIES = ["wood", "intermediate", "char", "tar", "syngas"]


def dump_fields(lb, out_dir, tag, t_phys, dump_v=True):
    """Dump all chemistry-relevant fields to npz; returns NaN statistics."""
    stats = {}
    data = {"t_phys": t_phys}
    if dump_v and hasattr(lb, "v"):
        v = lb.v.to_numpy()
        data["v"] = v
        stats["v"] = {
            "nan": int(np.isnan(v).sum()),
            "inf": int(np.isinf(v).sum()),
            "max": float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else None,
        }
    if hasattr(lb, "drho"):
        drho = lb.drho.to_numpy()
        data["drho"] = drho
        stats["drho"] = {
            "nan": int(np.isnan(drho).sum()),
            "max": float(np.nanmax(np.abs(drho))) if np.isfinite(drho).any() else None,
        }
    for name in SPECIES:
        sp = lb.species[lb.specieName.index(name)]
        S = sp.S.to_numpy()
        data[f"{name}.S"] = S
        stats[name] = {
            "nan": int(np.isnan(S).sum()),
            "inf": int(np.isinf(S).sum()),
            "min": float(np.nanmin(S)) if np.isfinite(S).any() else None,
            "max": float(np.nanmax(S)) if np.isfinite(S).any() else None,
            "sum": float(np.nansum(S)),
        }
        if not sp.fix:
            raw = sp.raw_S.to_numpy()
            dS = sp.dS.to_numpy()
            data[f"{name}.raw_S"] = raw
            data[f"{name}.dS"] = dS
            stats[name]["raw_nan"] = int(np.isnan(raw).sum())
            stats[name]["dS_nan"] = int(np.isnan(dS).sum())
            stats[name]["dS_max"] = float(np.nanmax(np.abs(dS))) if np.isfinite(dS).any() else None
        else:
            dS = sp.dS.to_numpy()
            data[f"{name}.dS"] = dS
            stats[name]["dS_nan"] = int(np.isnan(dS).sum())
            stats[name]["dS_max"] = float(np.nanmax(np.abs(dS))) if np.isfinite(dS).any() else None
    data["rho"] = lb.rho.to_numpy()
    data["rhos"] = lb.rhos.to_numpy()
    data["solid"] = lb.solid.to_numpy()
    data["TF.S"] = lb.TF.S.to_numpy()
    data["TS.S"] = lb.TS.S.to_numpy()
    for f in ("rho", "rhos"):
        arr = data[f]
        stats[f] = {
            "nan": int(np.isnan(arr).sum()),
            "inf": int(np.isinf(arr).sum()),
            "min": float(np.nanmin(arr)) if np.isfinite(arr).any() else None,
            "max": float(np.nanmax(arr)) if np.isfinite(arr).any() else None,
        }
    for f in ("TF.S", "TS.S"):
        arr = data[f]
        stats[f] = {
            "nan": int(np.isnan(arr).sum()),
            "inf": int(np.isinf(arr).sum()),
            "min": float(np.nanmin(arr)) if np.isfinite(arr).any() else None,
            "max": float(np.nanmax(arr)) if np.isfinite(arr).any() else None,
        }
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, f"{tag}.npz"), **data)
    return stats


def find_first_nan(lb):
    """Return (field, cell, value) of the first NaN among key fields."""
    probes = []
    for name in SPECIES:
        sp = lb.species[lb.specieName.index(name)]
        S = sp.S.to_numpy()
        idx = np.argwhere(np.isnan(S))
        if len(idx):
            probes.append((f"{name}.S", tuple(idx[0]), float(S[tuple(idx[0])])))
        if not sp.fix:
            for tag, arr in (("raw", sp.raw_S.to_numpy()), ("dS", sp.dS.to_numpy())):
                idx = np.argwhere(np.isnan(arr))
                if len(idx):
                    probes.append((f"{name}.{tag}", tuple(idx[0]), float(arr[tuple(idx[0])])))
        else:
            arr = sp.dS.to_numpy()
            idx = np.argwhere(np.isnan(arr))
            if len(idx):
                probes.append((f"{name}.dS", tuple(idx[0]), float(arr[tuple(idx[0])])))
    for tag, arr in (("rho", lb.rho.to_numpy()), ("rhos", lb.rhos.to_numpy()),
                     ("TF.S", lb.TF.S.to_numpy()), ("TS.S", lb.TS.S.to_numpy())):
        idx = np.argwhere(np.isnan(arr))
        if len(idx):
            probes.append((tag, tuple(idx[0]), float(arr[tuple(idx[0])])))
    return probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--scan-from", type=int, default=23400, help="从该 step 起逐 step 扫 NaN")
    ap.add_argument("--dump-every", type=int, default=100, help="常规 dump 间隔 (step)")
    ap.add_argument("--out", default=os.path.join(REPO, "output_cfg_compare", "probe_3d"))
    ap.add_argument("--max-steps", type=int, default=24500)
    args = ap.parse_args()

    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    with open(CONFIG, "r", encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = args.arch

    import logging

    logger = logging.getLogger("probe3d")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)

    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    total = args.max_steps
    for s in range(total):
        lb.step()
        if s == args.scan_from - 1:
            logger.info(f"[probe] entering NaN scan at step {s+1} "
                        f"(t={lb.tLattice * lb.dt:.2f}s)")
        if s >= args.scan_from:
            probes = find_first_nan(lb)
            if probes:
                logger.info(f"[probe] ★ NaN detected at step {s} "
                            f"(t={lb.tLattice * lb.dt:.2f}s): {probes}")
                stats = dump_fields(lb, out_dir, f"crash_{s}", lb.tLattice * lb.dt)
                with open(os.path.join(out_dir, "crash_report.json"), "w") as f:
                    json.dump({"step": int(s), "t_phys": float(lb.tLattice * lb.dt),
                               "probes": [[str(p[0]), [int(x) for x in p[1]], p[2]]
                                          for p in probes],
                               "stats": {k: v for k, v in stats.items()}},
                              f, indent=1)
                # 打印崩溃格点邻域状态
                cell = probes[0][1]
                for name in SPECIES:
                    sp = lb.species[lb.specieName.index(name)]
                    S = sp.S.to_numpy()
                    lo = tuple(max(0, c - 2) for c in cell)
                    hi = tuple(min(d - 1, c + 2) for d, c in zip(S.shape, cell))
                    print(f"    {name}.S[±2] = {S[lo[0]:hi[0]+1, lo[1]:hi[1]+1, lo[2]:hi[2]+1]}")
                if "v" in stats:
                    v = lb.v.to_numpy()
                    lo = tuple(max(0, c - 2) for c in cell)
                    hi = tuple(min(d - 1, c + 2) for d, c in zip(v.shape[1:], cell))
                    print(f"    v[±2] = {v[lo[0]:hi[0]+1, lo[1]:hi[1]+1, lo[2]:hi[2]+1, :]}")
                return
            stats = dump_fields(lb, out_dir, f"step_{s}", lb.tLattice * lb.dt)
            bad = [k for k, v in stats.items() if v.get("nan", 0) or v.get("inf", 0)]
            vmax = stats.get("v", {}).get("max", 0.0)
            logger.info(f"[probe] step {s} t={lb.tLattice * lb.dt:6.3f}s "
                        f"wood={stats['wood']['sum']:.4e} char={stats['char']['sum']:.4e} "
                        f"TS_c_phys≈{lb.TS.get_physical_value(float(lb.TS.S[16,16,16])):.1f}K "
                        f"rho_max={stats['rho']['max']:.4g} v_max={vmax:.4g} "
                        f"drho_max={stats.get('drho',{}).get('max',0):.4g} bad={bad}")
        elif s % args.dump_every == 0:
            stats = dump_fields(lb, out_dir, f"step_{s}", lb.tLattice * lb.dt)
            vmax = stats.get("v", {}).get("max", 0.0)
            rho_mean = float(np.nanmean(lb.rho.to_numpy()))
            logger.info(f"[probe] step {s} t={lb.tLattice * lb.dt:6.2f}s "
                        f"wood={stats['wood']['sum']:.4e} char={stats['char']['sum']:.4e} "
                        f"rho_max={stats['rho']['max']:.4g} rho_mean={rho_mean:.4g} "
                        f"v_max={vmax:.4g} ({time.time()-t0:.0f}s wall)")
    logger.info(f"[probe] finished {total} steps without NaN (t={total*1e-3:.1f}s)")
    dump_fields(lb, out_dir, "step_final", total * 1e-3)


if __name__ == "__main__":
    main()
