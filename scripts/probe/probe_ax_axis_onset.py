"""Early-window field audit for thick_particle_ax: where does the axis anomaly start?

Usage:
    .venv/Scripts/python.exe scripts/probe_ax_axis_onset.py <scalar_mode> [max_steps]

Dumps, every sampled step, the z-mean radial profiles of
  TF (K) | TS (K) | u_r (LU) | TF_dS (per-cell source) | tar phi
plus the distribution-level split of the axis cell's H so the onset of the
axis anomaly can be localised in time and in field.
"""
import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=True,
        offline_cache_file_path=os.path.join(os.getcwd(), ".taichi_cache", "ticache"))

from ruamel.yaml import YAML  # noqa: E402

from LBM.run.runner import SimulationRunner  # noqa: E402

mode = int(sys.argv[1]) if len(sys.argv) > 1 else 20
max_k = int(sys.argv[2]) if len(sys.argv) > 2 else 500
chem = (sys.argv[3].lower() != "nochem") if len(sys.argv) > 3 else True

with open("configs/thick_particle_ax.yaml", encoding="utf8") as f:
    cfg = YAML().load(f)
cfg["basic"]["arch"] = "cpu"
if not chem:
    cfg["module"]["chemistry"] = False
logger = logging.getLogger("onset")
logger.addHandler(logging.StreamHandler(sys.stdout))
logger.setLevel(logging.WARNING)
runner = SimulationRunner(cfg, logger)
runner._load_all()
lb = runner.lb
runner._load_initial()
lb.init_simulation()

nr = lb.nr
r_cm = (np.arange(nr) + 0.5) * lb.dx * 100.0  # cm
dump = sorted({1, 2, 5, 10, 20, 50, 100, 200, 400, max_k})
dump = [k for k in dump if k <= max_k]
print(f"# mode={mode} chem={chem} nr={nr} nz={lb.nz} DX={lb.dx}")
print("# r(cm): " + " ".join(f"{x:7.3f}" for x in r_cm))
for k in range(1, max_k + 1):
    lb.step()
    if k not in dump:
        continue
    tf = lb.TF_S.to_numpy()[:, 2:-2].mean(axis=1) * lb.TF_v_scale + lb.TF_v_ref
    ts = lb.TS_S.to_numpy()[:, 2:-2].mean(axis=1) * lb.TS_v_scale + lb.TS_v_ref
    ur = lb.v_raw.to_numpy()[:, 2:-2, 0].mean(axis=1)
    uz = lb.v_raw.to_numpy()[:, 2:-2, 1].mean(axis=1)
    tfds = lb.TF_dS.to_numpy()[:, 2:-2].mean(axis=1)
    tsds = lb.TS_dS.to_numpy()[:, 2:-2].mean(axis=1)
    print(f"\nstep {k:5d}")
    print("  TF  K : " + " ".join(f"{x:7.1f}" for x in tf))
    print("  TS  K : " + " ".join(f"{x:7.1f}" for x in ts))
    print("  ur LU : " + " ".join(f"{x:7.2e}" for x in ur))
    print("  uz LU : " + " ".join(f"{x:7.2e}" for x in uz))
    print("  TFdS  : " + " ".join(f"{x:7.2e}" for x in tfds))
    print("  TSdS  : " + " ".join(f"{x:7.2e}" for x in tsds))
    if lb.chemistry:
        r_arr = np.array([lb.r_field[i] for i in range(nr)])
        kf = kn = 0
        for sp in lb.species:
            if sp.fix:
                prof = lb.sp_FIX_S[kf].to_numpy()[:, 2:-2].mean(axis=1)
                kf += 1
            else:
                prof = (sum(lb.sp_g_comp[kn][q].to_numpy() for q in range(5))
                        .mean(axis=1) / r_arr)
                kn += 1
            if sp.name in ("wood", "tar", "intermediate", "syngas", "N2"):
                print(f"  {sp.name:8s}: " + " ".join(f"{x:7.3f}" for x in prof))
