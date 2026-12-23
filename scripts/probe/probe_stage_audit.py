"""Stage-by-stage tar sum(H) audit: name the exact leaking stage in _step_ab."""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=True)

import numpy as np  # noqa: E402

from probe_conservation_audit import load_cfg  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402
import logging  # noqa: E402


def sums(lb):
    idx = [sp.name for sp in lb.species_objs if not sp.FIX].index("tar")
    s = 0.0
    for q in range(5):
        s += float(lb.sp_g_comp[idx][q].to_numpy().sum())
    s2 = 0.0
    for q in range(5):
        s2 += float(lb.sp_G_comp[idx][q].to_numpy().sum())
    return s, s2


cfg = load_cfg()
cfg["chemicalProperties"]["reactions"] = []
cfg["initialCondition"]["thermal"]["TS"] = 900
cfg["initialCondition"]["chemical"]["tar"] = {"zone": "wood_particle", "value": 240}
runner = SimulationRunner(cfg, logging.getLogger("audit"))
runner._load_all()
lb = runner.lb
runner._load_initial()
lb.init_simulation()

idx = [sp.name for sp in lb.species_objs if not sp.FIX].index("tar")


def s_g():
    return sum(float(lb.sp_g_comp[idx][q].to_numpy().sum()) for q in range(5))


def s_G():
    return sum(float(lb.sp_G_comp[idx][q].to_numpy().sum()) for q in range(5))


print(f"{'stage':>34} {'sum(g_comp)':>14} {'sum(G_comp)':>14}")
s0, sG0 = s_g(), s_G()
print(f"{'init':>34} {s0:14.6f} {sG0:14.6f}")
for k in range(1, 6):
    # Replicate _step_ab's scalar stage order (flow omitted: no coupling)
    lb.scalar.reset_scalar_G()
    a1, b1 = s_g(), s_G()
    lb.scalar.step_ab_scalar_sources()
    ti.sync()
    a2, b2 = s_g(), s_G()
    lb.scalar.step_ab_macro_scalar()
    ti.sync()
    a3, b3 = s_g(), s_G()
    lb.scalar.apply_scalar_BC()
    ti.sync()
    a4, b4 = s_g(), s_G()
    lb.scalar.swap_scalar_G()
    ti.sync()
    a5, b5 = s_g(), s_G()
    lb.scalar.sync_scalar_g_at_boundary()
    ti.sync()
    a6, b6 = s_g(), s_G()
    print(f"step {k}:")
    print(f"{'  after reset_scalar_G':>34} {a1:14.6f} {b1:14.6f}")
    print(f"{'  after step_ab_scalar_sources':>34} {a2:14.6f} {b2:14.6f}"
          f"   d(g)={a2-a1:+.6f} d(G)={b2-b1:+.6f}")
    print(f"{'  after step_ab_macro_scalar':>34} {a3:14.6f} {b3:14.6f}"
          f"   d(g)={a3-a2:+.6f} d(G)={b3-b2:+.6f}")
    print(f"{'  after apply_scalar_BC':>34} {a4:14.6f} {b4:14.6f}"
          f"   d(g)={a4-a3:+.6f} d(G)={b4-b3:+.6f}")
    print(f"{'  after swap_scalar_G':>34} {a5:14.6f} {b5:14.6f}"
          f"   d(g)={a5-a4:+.6f} d(G)={b5-b4:+.6f}")
    print(f"{'  after sync_scalar_g_at_boundary':>34} {a6:14.6f} {b6:14.6f}"
          f"   d(g)={a6-a5:+.6f} d(G)={b6-b5:+.6f}")
    total = a6 + b6
    if k == 1:
        t0 = total
    print(f"  TOTAL(g+G)={total:.6f}  vs step1 {total / t0 - 1:+.5%}")
