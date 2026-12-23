"""Minimal species-only transport fixture on the thick_particle_ax geometry.

Strips the production config down to species transport (no temperature, no flow,
no porous media, all reaction rates zero) so the radial transport scheme can be
tested in isolation on the real grid + geometry:

    .venv/Scripts/python.exe scripts/probe_ax_species_min.py <mode> [steps]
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
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20

with open("configs/thick_particle_ax.yaml", encoding="utf8") as f:
    cfg = YAML().load(f)
cfg["basic"]["arch"] = "cpu"
cfg["module"]["temperature"] = False
cfg["module"]["flow"] = False
cfg["module"]["porous_media"] = False
cfg["module"]["chemistry"] = True
for rx in cfg["chemicalProperties"]["reactions"]:
    rx["rate-constant"]["A"] = 0.0

logger = logging.getLogger("spmin")
logger.addHandler(logging.StreamHandler(sys.stdout))
logger.setLevel(logging.WARNING)
runner = SimulationRunner(cfg, logger)
runner._load_all()
lb = runner.lb
runner._load_initial()
lb.init_simulation()

nr = lb.nr
r_arr = np.array([lb.r_field[i] for i in range(nr)])
print(f"# mode={mode} nr={nr} nz={lb.nz} solid(inside particle)={lb.solid.to_numpy()[2, lb.nz//2]}")
print("# r(cm): " + " ".join(f"{x:6.3f}" for x in r_arr * lb.dx * 100))
block = lb.solid.to_numpy()[:, lb.nz // 2]
for k in range(1, steps + 1):
    lb.step()
    if k <= 6 or k % 10 == 0:
        prof = {}
        kn = 0
        for sp in lb.species:
            if sp.fix:
                continue
            prof[sp.name] = (sum(lb.sp_g_comp[kn][q].to_numpy() for q in range(5))
                             .mean(axis=1) / r_arr)
            kn += 1
        print(f"step {k:4d} " + " | ".join(
            f"{n}=" + " ".join(f"{x:6.3f}" for x in p) for n, p in prof.items()))
