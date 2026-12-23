import sys, logging
sys.path.insert(0, 'src')
import numpy as np
from ruamel.yaml import YAML
import taichi as ti
from LBM.run.runner import SimulationRunner

def run():
    ti.init(arch=ti.cpu, offline_cache=False)
    cfg = YAML(typ="safe").load(open("configs/thick_particle_ax_pipe.yaml", encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"
    cfg["timeControl"]["endTime"] = 301 * float(cfg["timeControl"]["DT"])
    cfg.pop("sampling", None)
    logger = logging.getLogger("x"); logger.addHandler(logging.StreamHandler()); logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    runner._load_all(); lb = runner.lb; runner._load_initial(); lb.init_simulation()
    for k in range(1, 301):
        lb.step()
        if k in (60, 100, 150, 200, 250, 300):
            tf = lb.TF_S.to_numpy(); tfd = lb.TF_dS.to_numpy(); ts = lb.TS_S.to_numpy()
            i_c, j_c = np.unravel_index(np.argmin(tf), tf.shape)
            print(f"step {k}: TF_min={tf[i_c,j_c]:+.4f} @({i_c},{j_c}) "
                  f"TF_dS@cell={tfd[i_c,j_c]:+.3e} TS@cell={ts[i_c,j_c]:+.4f} "
                  f"ur@axis={float(lb.v_raw.to_numpy()[0,j_c,0]):+.2e} "
                  f"| TF axis row i=0..3: " +
                  " ".join(f"{tf[i,j_c]:+.3f}" for i in range(4)) +
                  " | TS: " + " ".join(f"{ts[i,j_c]:+.3f}" for i in range(4)))
run()
