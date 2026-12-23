"""run_zuk_macro_tga_ax.py — LBM_ax Zuk 2022 macro-TGA 单温度全时程驱动。

一次进程完成三件事 (避免重复全时程计算):
  1. 全时程运行 (默认 600000 步 = 600 s, 覆盖 Zuk macro-TGA te=280s@879K / 591s@688K);
  2. 时间序列 CSV (与 compare_pyrolysis_2d_ax_3d.py 相同列, diag 间隔);
  3. 指定物理时刻的 (r,z) 平面场快照 .npz (TS/TF/wood/intermediate/char/tar/syngas/rho/solid)。

用法:
    python scripts/run_zuk_macro_tga_ax.py --config configs/park_macro_ax_m3_879_zukrad.yaml \
        --arch cpu --steps 600000 --snap-at 50,150,280,400,600 --out output_zuk_ax_879

质量积分约定 (ax): FIX 物种 (wood/intermediate/char) ΣS·2πr·dx²;
非 FIX (tar/syngas, 质量分数 Y) Σrho·S·2πr·dx²。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

SPECIES = ["wood", "intermediate", "char", "tar", "syngas"]
FIX_NAMES = ["wood", "intermediate", "char"]
NONFIX_NAMES = ["tar", "syngas"]


def _cell_mass_weights(lb):
    r = np.array([lb.r_field[i] for i in range(lb.nr)])[:, None]   # 格心半径 (staggered)
    return 2.0 * np.pi * r * lb.dx * lb.dx                         # dV per cell


def _species_mass(lb, name, weights):
    obj_idx = [sp.name for sp in lb.species_objs].index(name)
    if lb.species_objs[obj_idx].FIX:
        fix_idx = lb._fix_name_idx[name]
        return float(np.sum(lb.sp_FIX_S[fix_idx].to_numpy() * weights))
    nonfix_idx = lb._nonfix_sp_idx.index(obj_idx)
    s = lb.sp_S[nonfix_idx].to_numpy()
    rho = lb.rho.to_numpy()
    return float(np.sum(rho * s * weights))


def _phys_T(lb, field, i, j):
    if field is lb.TS_S:
        return float(lb.TS_v_ref + field[i, j] * lb.TS_v_scale)
    return float(lb.TF_v_ref + field[i, j] * lb.TF_v_scale)


def _probe_cells(lb):
    """ax: 颗粒中心 = r=0 轴邻接固体格在 z 中心; 表面 = 最大 r 固体格。"""
    solid = lb.solid.to_numpy()
    idx = np.argwhere(solid > 0)                       # (i, j)
    jc = int(round(idx[:, 1].mean()))
    center = (int(idx[idx[:, 1] == jc, 0].min()), jc)
    surf_row = idx[idx[:, 0] == idx[:, 0].max()]
    surf = (int(idx[:, 0].max()), int(surf_row[0, 1]))
    return center, surf


def _field_arrays(lb):
    out = {}
    out["TS_K"] = np.array([[ _phys_T(lb, lb.TS_S, i, j) for j in range(lb.nz) ] for i in range(lb.nr)])
    out["TF_K"] = np.array([[ _phys_T(lb, lb.TF_S, i, j) for j in range(lb.nz) ] for i in range(lb.nr)])
    for name in FIX_NAMES:
        out[name] = lb.sp_FIX_S[lb._fix_name_idx[name]].to_numpy()
    for name in NONFIX_NAMES:
        obj_idx = [sp.name for sp in lb.species_objs].index(name)
        out[name] = lb.sp_S[lb._nonfix_sp_idx.index(obj_idx)].to_numpy()
    out["rho"] = lb.rho.to_numpy()
    out["solid"] = lb.solid.to_numpy()
    out["r_field"] = np.array([lb.r_field[i] for i in range(lb.nr)])
    out["dx"] = lb.dx
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--arch", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--steps", type=int, default=600000)
    ap.add_argument("--diag-every", type=int, default=5000)
    ap.add_argument("--snap-at", default="50,150,280,400,600",
                    help="逗号分隔的物理时刻 (s) 用于场快照")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    snap_times = sorted(float(x) for x in args.snap_at.split(","))
    with open(args.config, "r", encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = args.arch

    import logging
    logger = logging.getLogger("zukax")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)

    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"  # current tree sets self.mode only inside .run()
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    os.makedirs(args.out, exist_ok=True)
    weights = _cell_mass_weights(lb)
    m0 = _species_mass(lb, "wood", weights)
    center_cell, surf_cell = _probe_cells(lb)
    logger.info(f"[zukax] {os.path.basename(args.config)} nr={lb.nr} nz={lb.nz} "
                f"m0(wood)={m0:.6e} kg snap_at={snap_times}")

    csv_path = os.path.join(args.out, "ax_timeseries.csv")
    with open(csv_path, "w", newline="") as f:
        f.write("t,wood,intermediate,char,tar,syngas,TS_center,TS_surface,conversion,char_mf\n")

    def dump_snapshot(tag):
        data = _field_arrays(lb)
        np.savez_compressed(os.path.join(args.out, f"fields_{tag}.npz"), **data)
        logger.info(f"[zukax] snapshot @{tag}s: TS_c={data['TS_K'][center_cell[0], center_cell[1]]:.1f}K "
                    f"TS_s={data['TS_K'][surf_cell[0], surf_cell[1]]:.1f}K wood_max={data['wood'].max():.1f}")

    dump_snapshot("t000")
    t0 = time.time()
    nxt = snap_times[0]
    si = 0
    for s in range(int(args.steps)):
        lb.step()
        t_phys = lb.tLattice * lb.dt
        if nxt is not None and t_phys >= nxt:
            dump_snapshot(f"t{int(round(nxt)):03d}")
            si += 1
            nxt = snap_times[si] if si < len(snap_times) else None
        if s % args.diag_every == 0 or s == args.steps - 1:
            m = {n: _species_mass(lb, n, weights) for n in SPECIES}
            ts_c = _phys_T(lb, lb.TS_S, *center_cell)
            ts_s = _phys_T(lb, lb.TS_S, *surf_cell)
            conv = 1.0 - m["wood"] / m0 if m0 > 0 else float("nan")
            char_mf = m["char"] / m0 if m0 > 0 else float("nan")
            with open(csv_path, "a", newline="") as f:
                f.write(f"{t_phys:.6e}," + ",".join(f"{m[n]:.10e}" for n in SPECIES)
                        + f",{ts_c:.3f},{ts_s:.3f},{conv:.6e},{char_mf:.6e}\n")
            if s % (args.diag_every * 10) == 0 or s == args.steps - 1:
                logger.info(f"[zukax] step {s:6d} t={t_phys:8.2f}s conv={conv:.4f} "
                            f"char_mf={char_mf:.4f} TS_c={ts_c:.1f}K TS_s={ts_s:.1f}K "
                            f"wall={time.time()-t0:.0f}s")
    elapsed = time.time() - t0

    m = {n: _species_mass(lb, n, weights) for n in SPECIES}
    ts_c = _phys_T(lb, lb.TS_S, *center_cell)
    ts_s = _phys_T(lb, lb.TS_S, *surf_cell)
    total = sum(m.values())
    summary = {
        "config": os.path.basename(args.config), "arch": args.arch,
        "steps": int(args.steps), "wall_seconds": round(elapsed, 1),
        "initial_wood_kg": m0, "final_masses_kg": m,
        "total_mass_over_m0": total / m0, "conversion": 1.0 - m["wood"] / m0,
        "char_mf": m["char"] / m0, "TS_center_K": ts_c, "TS_surface_K": ts_s,
        "u_max": float(lb.get_max_v()), "snap_times_s": snap_times,
    }
    with open(os.path.join(args.out, "ax_final.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"[zukax] done {elapsed:.1f}s -> {csv_path} | total/m0={total/m0:.4f} "
                f"conv={summary['conversion']:.4f} char_mf={summary['char_mf']:.4f}")


if __name__ == "__main__":
    main()
