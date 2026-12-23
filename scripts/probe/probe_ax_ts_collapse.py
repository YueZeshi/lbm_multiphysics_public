"""probe_ax_ts_collapse.py — 定位 ax_r8 满转化时 TS 塌陷 (NaN?) 首现位置。

用法: python scripts/probe_ax_ts_collapse.py [--steps N]
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "thick_particle_ax_r8.yaml"))
    ap.add_argument("--steps", type=int, default=45000)
    ap.add_argument("--check-every", type=int, default=500)
    args = ap.parse_args()

    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    with open(args.config, "r", encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = "cpu"

    import logging
    logger = logging.getLogger("probe")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)

    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    def scan(tag, s):
        ts = lb.TS_S.to_numpy()
        tf = lb.TF_S.to_numpy()
        rho = lb.rho.to_numpy()
        v = lb.v.to_numpy()
        w = lb.sp_FIX_S[lb._fix_name_idx["wood"]].to_numpy()
        ch = lb.sp_FIX_S[lb._fix_name_idx["char"]].to_numpy()
        for name, a in (("TS", ts), ("TF", tf), ("rho", rho), ("v", v), ("wood", w), ("char", ch)):
            if not np.all(np.isfinite(a)):
                bad = np.argwhere(~np.isfinite(a))
                print(f"[{tag}] step {s}: NaN/inf in {name} at {len(bad)} cells, "
                      f"first={bad[0].tolist() if len(bad) else '-'}")
        print(f"[{tag}] step {s} t={lb.tLattice*lb.dt:.2f}s TS_min/max="
              f"{ts.min():.4f}/{ts.max():.4f} TF_min/max={tf.min():.4f}/{tf.max():.4f} "
              f"rho_min/max={rho.min():.4f}/{rho.max():.4f} wood_max={w.max():.1f} char_max={ch.max():.1f}")

    scan("start", 0)
    for s in range(1, int(args.steps) + 1):
        lb.step()
        if s % args.check_every == 0:
            scan("diag", s)
            ts = lb.TS_S.to_numpy()
            if not np.all(np.isfinite(ts)) or ts.max() <= 1e-6:
                print(f"TS collapsed at step {s} (t={lb.tLattice*lb.dt:.2f}s); dumping fields")
                np.savez(os.path.join(REPO, "probe_ts_collapse.npz"),
                         TS=ts,
                         TF=lb.TF_S.to_numpy(),
                         rho=lb.rho.to_numpy(),
                         v=lb.v.to_numpy(),
                         wood=lb.sp_FIX_S[lb._fix_name_idx["wood"]].to_numpy(),
                         inter=lb.sp_FIX_S[lb._fix_name_idx["intermediate"]].to_numpy(),
                         char=lb.sp_FIX_S[lb._fix_name_idx["char"]].to_numpy(),
                         solid=lb.solid.to_numpy(),
                         r_field=np.array([lb.r_field[i] for i in range(lb.nr)]))
                # 输出最后 200 步的 TS 场极值, 帮助定位塌陷起点
                return
    scan("end", int(args.steps))
    print("no collapse")


if __name__ == "__main__":
    main()
