"""TF-only thermal fixture on the thick_particle_ax grid (no chemistry, no flow).

Pure diffusion from an 873 K fixedValue wall into a 300 K domain must obey the
maximum principle: TF <= 873 K everywhere.  Any overshoot is energy creation in
the scalar transport.

    .venv/Scripts/python.exe scripts/probe_ax_tf_min.py <mode> [steps]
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
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
uniform = (len(sys.argv) > 3 and sys.argv[3] == "uniform")

with open("configs/thick_particle_ax.yaml", encoding="utf8") as f:
    cfg = YAML().load(f)
cfg["basic"]["arch"] = "cpu"
cfg["module"]["chemistry"] = False
cfg["module"]["flow"] = False
cfg["module"]["porous_media"] = False

logger = logging.getLogger("tfmin")
logger.addHandler(logging.StreamHandler(sys.stdout))
logger.setLevel(logging.WARNING)
runner = SimulationRunner(cfg, logger)
runner._load_all()
lb = runner.lb
runner._load_initial()
if uniform:
    lb.TF_S.fill(0.5)
lb.init_simulation()

nr = lb.nr
r_arr = np.array([lb.r_field[i] for i in range(nr)])
print(f"# mode={mode} steps={steps} uniform={uniform} nr={nr} nz={lb.nz}")
for k in range(1, steps + 1):
    lb.step()
    if k % max(1, steps // 8) == 0 or k == 1:
        tf = lb.TF_S.to_numpy() * lb.TF_v_scale + lb.TF_v_ref
        tot = sum(float(lb.TF_g_comp[q].to_numpy().sum()) for q in range(5))
        ij = np.unravel_index(tf.argmax(), tf.shape)
        prof = tf[:, 2:-2].mean(axis=1)
        Hsum = np.array([sum(float(lb.TF_g_comp[q][i, lb.nz // 2]) for q in range(5))
                         for i in range(nr)])
        print(f"step {k:5d}  TFmax={tf.max():8.2f}K@({ij[0]},{ij[1]})  "
              f"TFmin={tf.min():8.2f}K  TF[axis,z=mid]={tf[0, lb.nz // 2]:8.2f}K  "
              f"sumH={tot:.6e}")
        print("   z-mean TF (K) : " + " ".join(f"{v:6.0f}" for v in prof))
        print("   SigmaH (z=mid): " + " ".join(f"{v:.2e}" for v in Hsum))
        print("   r*phi (z=mid) : " + " ".join(
            f"{lb.r_field[i] * tf[i, lb.nz // 2] / lb.TF_v_scale:.2e}" for i in range(nr)))
