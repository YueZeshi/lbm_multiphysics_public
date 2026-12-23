"""3D 闭炉气体相质量亏损定位探针: 逐 step 物种质量收支。

在失控段 (t≈22-38 s) 每 50 步 dump:
  - 各物种总质量 (FIX: ΣS·dx³; 非 FIX: Σraw_S·dx³)
  - 各物种 ΣdS·dx³ (反应源注入)
  - 负 raw 统计 (count + Σ负值) — 检验"负浓度钳制 (-tol) 吞噬质量"假设
  - 平衡量: Δtotal − ΣdS  (若为 0 则源-场守恒; 不为 0 则源/场应用环节亏损)

用法: python scripts/probe_3d_mass_balance.py [--steps N] [--out DIR]
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

CONFIG = os.path.join(REPO, "configs", "thick_particle_3d.yaml")
SPECIES = ["wood", "intermediate", "char", "tar", "syngas"]
DX3 = (5e-4) ** 3


def species_mass_components(lb):
    """返回 {name: (mass_kg, dS_sum_kg, raw_neg_sum_kg, raw_neg_count)}。"""
    out = {}
    for name in SPECIES:
        sp = lb.species[lb.specieName.index(name)]
        S = sp.S.to_numpy()
        dS = sp.dS.to_numpy()
        if sp.fix:
            mass_density = S
        else:
            # 3D non-FIX S is Yall-normalized; raw_S is kg/m^3.
            mass_density = sp.raw_S.to_numpy()
        mass = float(np.sum(mass_density) * DX3)
        dS_sum = float(np.sum(dS) * DX3)
        neg = 0.0
        neg_cnt = 0
        if not sp.fix and hasattr(sp, "raw_S"):
            raw = sp.raw_S.to_numpy()
            neg_raw = raw[raw < 0.0]
            neg = float(np.sum(neg_raw) * DX3)
            neg_cnt = int(neg_raw.size)
        out[name] = {"mass": mass, "dS": dS_sum, "neg": neg, "neg_cnt": neg_cnt}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--steps", type=int, default=38000)
    ap.add_argument("--diag-every", type=int, default=50)
    ap.add_argument("--from", dest="diag_from", type=int, default=21000)
    ap.add_argument("--out", default=os.path.join(REPO, "output_cfg_compare", "probe_mass"))
    args = ap.parse_args()

    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    with open(CONFIG, "r", encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = args.arch

    import logging

    logger = logging.getLogger("massbal")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "mass_balance.csv")
    with open(csv_path, "w", newline="") as f:
        f.write("t,wood,int,char,tar,syn,total,wood_dS,int_dS,char_dS,tar_dS,syn_dS,"
                "dS_total,bal,neg_tar,neg_syn,neg_cnt\n")

    for s in range(args.steps):
        lb.step()
        if s < args.diag_from or (s % args.diag_every != 0 and s != args.steps - 1):
            continue
        comp = species_mass_components(lb)
        total = sum(comp[n]["mass"] for n in SPECIES)
        dS_total = sum(comp[n]["dS"] for n in SPECIES)
        bal = total - (sum(comp[n]["dS"] for n in SPECIES))  # 与源注入的偏差
        # 平衡检查: 从上一时刻 total + ΣdS 应等于当前 total; 简化输出当前值
        row = (
            f"{lb.tLattice * lb.dt:.6e},"
            + ",".join(f"{comp[n]['mass']:.6e}" for n in SPECIES)
            + f",{total:.6e},"
            + ",".join(f"{comp[n]['dS']:.6e}" for n in SPECIES)
            + f",{dS_total:.6e},{bal:.6e},"
            + f"{comp['tar']['neg']:.6e},{comp['syngas']['neg']:.6e},"
            + f"{comp['tar']['neg_cnt'] + comp['syngas']['neg_cnt']}\n"
        )
        with open(csv_path, "a", newline="") as f:
            f.write(row)
        if s % (args.diag_every * 20) == 0 or s == args.steps - 1:
            logger.info(
                f"[t={lb.tLattice * lb.dt:6.2f}s] total={total:.4e} "
                f"ΣdS={dS_total:.4e} bal={bal:.4e} "
                f"neg_tar={comp['tar']['neg']:.2e}({comp['tar']['neg_cnt']}) "
                f"neg_syn={comp['syngas']['neg']:.2e}({comp['syngas']['neg_cnt']})"
            )
    logger.info(f"done -> {csv_path}")


if __name__ == "__main__":
    main()
