"""Bisect the pipe axis-TF instability: which ingredient triggers it?

Verdict : the solid-gas EXCHANGE coupling is the trigger
(exchange off -> TF stays exactly at the inflow value; flow off -> still
unstable).  The sink is a transport undershoot at the axis-nose partial-
solid cells (TF and TS dive together, TS_dS flips sign, d_lu_TS ~7e-4 is
far from CFL) — the production manifestation of the pending "masked
strong-gradient axis-cell creation" item.  Fix needs the r=0 closure
re-derivation, not a stability patch."""
import sys, logging
sys.path.insert(0, 'src')
import numpy as np
from ruamel.yaml import YAML
import taichi as ti
from LBM.run.runner import SimulationRunner
from LBM.util.flag import BC_FLOW

def run(name, exchange_off=False, flow_off=False, solid_uniform=False, steps=300):
    ti.init(arch=ti.cpu, offline_cache=False)
    cfg = YAML(typ="safe").load(open("configs/thick_particle_ax_pipe.yaml", encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"
    cfg["timeControl"]["endTime"] = (steps+1) * float(cfg["timeControl"]["DT"])
    cfg.pop("sampling", None)
    logger = logging.getLogger("x"); logger.addHandler(logging.StreamHandler()); logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    runner._load_all(); lb = runner.lb; runner._load_initial()
    if exchange_off:
        lb.TS_exchangeCoef.fill(0.0); lb.TS_exchangeSurface.fill(0.0)
    if flow_off:
        lb.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    if solid_uniform:
        lb.solid.fill(1.0)
        lb.set_porous_solid(np.ones((lb.nr, lb.nz), dtype=np.float32), 0.4, 400.0, 0.0, 0.0)
    lb.init_simulation()
    worst = 0.0
    for k in range(steps):
        lb.step()
        if k % 50 == 0:
            tf = lb.TF_S.to_numpy()
            worst = min(worst, float(tf.min()))
    print(f"{name:24s}: min TF_S over run = {worst:+.4f}  ({'OK' if worst > -0.5 else 'UNSTABLE'})")
    ti.reset() if hasattr(ti, 'reset') else None

run("V0 baseline")
run("V1 exchange-off", exchange_off=True)
run("V2 flow-off(periodic z)", flow_off=True)
run("V3 uniform porous", solid_uniform=True)
