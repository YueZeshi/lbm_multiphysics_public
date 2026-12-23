"""Benchmark: ax D2Q5 scalar transport cost per stream mode / arch / grid.

Measures wall time per ``solver.step()`` for the species-only fixture (no
temperature, no flow, no reactions) so the numbers isolate the SCALAR pipeline
- which is where the per-link scalar exchange closure lives.

Usage:
    .venv/Scripts/python.exe scripts/bench_ax_scalar_modes.py [--arch cpu|gpu]
        [--nr 33] [--nz 32] [--steps 200] [--modes 20] [--streaming ab|aa|slbm]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import taichi as ti  # noqa: E402

from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402


def _make(arch, nr, nz, streaming, mode, dx, dt, diff, collision=COLLISION_MODEL.BGK):
    ti.reset()
    ti.init(arch=ti.cuda if arch == "gpu" else ti.cpu, default_fp=ti.f32,
            offline_cache=True,
            offline_cache_file_path=os.path.join(os.getcwd(), ".taichi_cache", "ticache"))
    from LBM.LBM_ax import LBM2DAxialSolver

    s = LBM2DAxialSolver(
        Lx=float(nr) * dx, Ly=float(nz) * dt, nz=nz, dx=dx, dt=dt,
        isChemical=True, streaming_model=streaming, collision_model=collision,
    )
    s.eos = 0
    s.set_viscosity(0.02)
    s.set_specie("N2", False, 28.0)
    s.set_specie("tar", False, 100.0)
    s.set_inert_specie("N2")
    s.set_specie_diff("N2", diff)
    s.set_specie_diff("tar", diff)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs([BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall])
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    s.init_specie("N2", 1.0)
    blob = np.zeros((s.nr, s.nz))
    if streaming == STREAMING_MODEL.SLBM:
        # SLBM reconstructs from macro state only
        blob[:, :] = 0.2
    else:
        for i in range(s.nr):
            for j in range(s.nz):
                blob[i, j] = 0.3 * np.exp(-((i / s.nr) ** 2 + (j / s.nz) ** 2) * 8.0)
    s.init_specie("tar", blob)
    s.init_simulation()
    return s


def bench(arch, nr, nz, steps, streaming, mode, dx=5e-4, dt=1e-3, diff=1e-5):
    s = _make(arch, nr, nz, streaming, mode, dx, dt, diff)
    for _ in range(5):                      # warm up (JIT + first steps)
        s.step()
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        s.step()
    ti.sync()
    el = time.perf_counter() - t0
    cells = s.nr * s.nz
    return dict(ms_per_step=el / steps * 1e3, steps_per_s=steps / el,
                cells=cells, mlup=el and cells * steps / el / 1e6,
                species=len(s.sp_g_comp),
                finite=bool(np.all(np.isfinite(s.sp_S[1].to_numpy()))))


def _make_from_config(arch, config, mode, steps, flow, porous):
    """Config-driven fixture (the production path): toggles isolate the scalar cost."""
    import logging

    ti.reset()
    ti.init(arch=ti.cuda if arch == "gpu" else ti.cpu, default_fp=ti.f32,
            offline_cache=True,
            offline_cache_file_path=os.path.join(os.getcwd(), ".taichi_cache", "ticache"))
    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    with open(config, encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = arch
    cfg["module"]["flow"] = bool(flow)
    cfg["module"]["porous_media"] = bool(porous)
    logger = logging.getLogger("bench")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    return lb


def bench_config(arch, config, mode, steps, flow=True, porous=True):
    lb = _make_from_config(arch, config, mode, steps, flow, porous)
    for _ in range(5):
        lb.step()
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        lb.step()
    ti.sync()
    el = time.perf_counter() - t0
    return dict(ms_per_step=el / steps * 1e3, steps_per_s=steps / el,
                cells=lb.nr * lb.nz, mlup=(lb.nr * lb.nz) * steps / el / 1e6,
                species=len(lb.sp_g_comp), finite=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cpu")
    ap.add_argument("--nr", type=int, default=33)
    ap.add_argument("--nz", type=int, default=32)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--modes", default="20")
    ap.add_argument("--streaming", default="ab", choices=["ab", "aa", "slbm"])
    ap.add_argument("--config", default=None,
                    help="config-driven fixture (production path) instead of the raw one")
    ap.add_argument("--no-flow", action="store_true")
    ap.add_argument("--no-porous", action="store_true")
    a = ap.parse_args()
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA,
          "slbm": STREAMING_MODEL.SLBM}[a.streaming]
    tag = f"config={a.config} flow={not a.no_flow} porous={not a.no_porous}" \
        if a.config else f"streaming={a.streaming} grid={a.nr}x{a.nz}"
    print(f"arch={a.arch} {tag} steps={a.steps}")
    for m in [int(x) for x in a.modes.split(",")]:
        try:
            if a.config:
                r = bench_config(a.arch, a.config, m, a.steps,
                                 flow=not a.no_flow, porous=not a.no_porous)
            else:
                r = bench(a.arch, a.nr, a.nz, a.steps, sm, m)
            print(f"  mode {m:2d}: {r['ms_per_step']:8.3f} ms/step  "
                  f"{r['steps_per_s']:8.1f} steps/s  {r['mlup']:8.3f} MLUP/s  "
                  f"cells={r['cells']} species={r['species']} finite={r['finite']}")
        except Exception as exc:                                    # noqa: BLE001
            print(f"  mode {m:2d}: FAILED ({type(exc).__name__}: {exc})")
