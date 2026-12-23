"""TS front + species axis-accumulation diagnostics for thick_particle_ax.

Usage: uv run python scripts/probe_ts_front.py [scalar_mode] [steps]
Dumps every 500 steps: TS/TF radial profiles (K), wood fraction, and the
tar / intermediate radial concentration profiles (phi = sum(H)/r, z-mean)
to quantify the residual species axis accumulation under mode 20.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/src")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=True,
        offline_cache_file_path=os.path.join(os.getcwd(), ".taichi_cache", "ticache"))
import logging

from ruamel.yaml import YAML

from LBM.run.runner import SimulationRunner

mode = int(sys.argv[1]) if len(sys.argv) > 1 else 20
max_k = int(sys.argv[2]) if len(sys.argv) > 2 else 5000

with open("configs/thick_particle_ax.yaml", encoding="utf8") as f:
    cfg = YAML().load(f)
cfg["basic"]["arch"] = "cpu"
logger = logging.getLogger("p"); logger.addHandler(logging.StreamHandler(sys.stdout)); logger.setLevel(logging.WARNING)
runner = SimulationRunner(cfg, logger)
runner._load_all()
lb = runner.lb
runner._load_initial()
lb.init_simulation()

nr = lb.nr
r = np.arange(nr) + 0.5
nonfix_names = [lb.species[i].name for i in lb._nonfix_sp_idx]
_cfg_chem = cfg["chemicalProperties"]["reactions"]
_R = [(r["rate-constant"]["A"], r["rate-constant"]["Ea"]) for r in _cfg_chem[:3]]  # R1-R3 wood-consuming
R_GAS = 8.314
dt_loc = cfg["timeControl"]["DT"]
rho_s_loc = cfg["initialCondition"]["solid"]["particle"]["rho"]

def expected_wood_decline(ts_field):
    """analytic R1-R3 first-order decline fraction from the local T_ts (K)"""
    T = ts_field * 1700.0 + 300.0
    k1 = 1.08e10 * np.exp(-148000.0 / (R_GAS * np.maximum(T, 1.0)))
    k2 = 4.38e9 * np.exp(-152700.0 / (R_GAS * np.maximum(T, 1.0)))
    k3 = 3.75e6 * np.exp(-111700.0 / (R_GAS * np.maximum(T, 1.0)))
    kt = (k1 + k2 + k3) * dt_loc
    return 1.0 - np.exp(-kt)
tar_i = nonfix_names.index("tar") if "tar" in nonfix_names else None
int_i = nonfix_names.index("intermediate") if "intermediate" in nonfix_names else None

def prof(idx):
    if idx is None:
        return np.zeros(nr)
    return (sum(lb.sp_g_comp[idx][q].to_numpy() for q in range(5))).mean(axis=1) / r
print("r(mm):", np.round(r * 0.5, 2))
dump = set(range(500, max_k + 1, 500))
win0 = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
win1 = int(sys.argv[4]) if len(sys.argv) > 4 else 4600
for k in range(1, max_k + 1):
    lb.step()
    if win0 <= k <= win1:
        # collapse-window forensics: per-particle-cell wood + TS(K), full-domain TS/TF extremes
        wood_pc = lb.sp_FIX_S[0].to_numpy()[:, 2:-2].mean(axis=1)
        ts_all = lb.TS_S.to_numpy()
        tf_all = lb.TF_S.to_numpy()
        TK_all = ts_all * 1700.0 + 300.0
        TKf_all = tf_all * 1700.0 + 300.0
        tts = lb.T_ts_dbg.to_numpy()
        ttf = lb.T_tf_dbg.to_numpy()
        print(f"step {k:4d} wood[0:7]={np.round(wood_pc[:7],2)} "
              f"TSmax_all={TK_all.max():.1f}@{np.unravel_index(TK_all.argmax(), TK_all.shape)} "
              f"TFmax_all={TKf_all.max():.1f}@{np.unravel_index(TKf_all.argmax(), TKf_all.shape)} "
              f"T_ts_dbg(ax,col4)={tts[0,4]:.1f}/{tts[4,4]:.1f} "
              f"T_tf_dbg(ax,col4)={ttf[0,4]:.1f}/{ttf[4,4]:.1f}")
    if k == 1 or k in dump:
        ts = lb.TS_S.to_numpy()[:, 2:-2].mean(axis=1)
        tf = lb.TF_S.to_numpy()[:, 2:-2].mean(axis=1)
        K = ts * 1700 + 300
        wood = float(lb.sp_FIX_S[0].to_numpy()[:, 2:-2].mean())
        tar = prof(tar_i)
        inter = prof(int_i)
        print(f"step {k:4d} wood={wood:.4f} TSax={K[0]:.1f} TSmax={K.max():.1f} "
              f"TFax={tf[0]*1000+300:.1f} TFmax={tf.max()*1000+300:.1f}")
        print(f"   tar(r0..9): {np.round(tar[:10], 3)}")
        print(f"   int(r0..9): {np.round(inter[:10], 3)}")
        tts = lb.T_ts_dbg.to_numpy()[:, 2:-2].mean(axis=1)
        ttf = lb.T_tf_dbg.to_numpy()[:, 2:-2].mean(axis=1)
        print(f"   T_ts_dbg(r0..6) K: {np.round(tts[:7], 0)}")
        print(f"   T_tf_dbg(r0..6) K: {np.round(ttf[:7], 0)}")
        wds = lb.sp_FIX_dS[0].to_numpy()[:, 2:-2]
        print(f"   wood_dS: sum={wds.sum():+.3e} min={wds.min():+.3e} max={wds.max():+.3e}")
        ts_full = lb.TS_S.to_numpy()
        T_K = ts_full * 1700.0 + 300.0
        exp_frac = (1.0 - np.exp(-(1.08e10 * np.exp(-148000.0 / (8.314 * np.maximum(T_K, 1.0)))
                                   + 4.38e9 * np.exp(-152700.0 / (8.314 * np.maximum(T_K, 1.0)))
                                   + 3.75e6 * np.exp(-111700.0 / (8.314 * np.maximum(T_K, 1.0)))
                                   ) * 0.001))
        wood_full = lb.sp_FIX_S[0].to_numpy()
        pred_loss = float((wood_full * exp_frac).sum())
        print(f"   analytic expected wood loss this step = {pred_loss:.3e} (kg-scale units of the field)")
        assert np.isfinite(ts).all(), f"NaN at {k}"
print("done")
