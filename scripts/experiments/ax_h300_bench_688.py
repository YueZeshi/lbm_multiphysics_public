#!/usr/bin/env python
"""Run the 688 K ax pyrolysis benchmark leg and register it for the reader.

This is the flagship h300 comparison leg: Park 25.4 mm sphere in a 300 mm tube
at a 688 K furnace, strict transformed Guo2009 AB+BGK, mode-20 scalar closure,
DX=1e-3 / DT=5e-3, 240 000 steps = 1200 s on CPU.

The leg writes its sampling CSVs to `_tmp/sampling_matrix_<tag>/` and its
metadata to `_tmp/leg_<tag>.json`, which is exactly what
`ax_h300_of_compare.leg_series` looks for -- so reading the leg is the same
command as reading the archived sweep, and no anchor caliber is re-invented
here (te crossings, the char/char1 invariant and the T_eff inversion all belong
to that reader).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_h300_bench_688.py \\
        [--tag h300T688eq15post] [--config PATH] [--steps N]

Then:
    .venv/Scripts/python.exe scripts/experiments/ax_h300_of_compare.py \\
        --levels 688 --branches base eq15 eq15post
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import sys  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DEFAULT_CONFIG = (ROOT / "configs" /
                  "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml")
DEFAULT_TAG = "h300T688eq15post"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=DEFAULT_TAG,
                    help="leg tag; the reader addresses it as h300T<level><branch>, "
                         "so the branch part is this minus 'h300T688'")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--steps", type=int, default=None,
                    help="override the window (default: the config's endTime)")
    ap.add_argument("--interval", type=float, default=2.0,
                    help="sampling interval in seconds (the sweep's caliber)")
    ap.add_argument("--clear", action="store_true", default=True,
                    help="wipe the leg directory before running")
    a = ap.parse_args()

    import logging

    import numpy as np  # noqa: F401  -- fail fast if the env lost it
    import taichi as ti
    from ruamel.yaml import YAML

    import LBM  # noqa: F401  -- printed so the tree behind the numbers is visible
    from LBM.run.runner import SimulationRunner, execute_sampling, setup_sampling

    cfg = YAML(typ="safe").load(open(a.config, encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"
    dt = float(cfg["timeControl"]["DT"])
    end = a.steps * dt if a.steps else float(cfg["timeControl"]["endTime"])
    cfg["timeControl"]["endTime"] = end
    # the leg is read from its sampling CSVs, so the run's own writers stay off
    cfg["outputControl"]["vtk"]["interval"] = 1e9

    outdir = ROOT / "_tmp" / f"sampling_matrix_{a.tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    if a.clear:
        for old in outdir.glob("*.csv"):
            old.unlink()
    cfg.setdefault("sampling", {})["output_dir"] = str(outdir)
    cfg["sampling"]["clear"] = a.clear
    cfg["sampling"]["interval"] = a.interval
    logging.basicConfig(level=logging.WARNING)

    print(f"LBM.__file__ = {LBM.__file__}", flush=True)
    runner = SimulationRunner(cfg, logging.getLogger("bench"))
    runner._load_all()
    runner._load_initial()          # initial conditions live here, not in _load_all
    lb = runner.lb
    lb.init_simulation()
    ti.sync()
    runner.samplers = setup_sampling(cfg, lb, logging.getLogger("bench"))

    print(f"grid nr={lb.nr} nz={lb.nz}  dx={lb.dx:.3e} dt={lb.dt:.3e}  "
          f"strict_flow={lb.strict_flow} {lb.streaming_model.name} "
          f"{lb.collision_model.name}", flush=True)

    # sp_FIX_S is indexed over FIX species only, so the storage slot is the rank
    # of a name among the FIX species -- not its index in species_objs.
    fix_names = [s.name for s in lb.species_objs if s.FIX]
    print(f"species={[s.name for s in lb.species_objs]}  FIX={fix_names}", flush=True)
    if "wood" not in fix_names:
        print("FATAL: this config has no FIX wood species", flush=True)
        return 1
    wood_fix = fix_names.index("wood")

    total = int(round(end / dt))
    m0 = float(lb.sp_FIX_S[wood_fix].to_numpy().sum())
    print(f"wood m0 = {m0:.6e} kg   steps = {total}", flush=True)

    log_every = max(1, total // 20)
    t0 = time.perf_counter()
    for k in range(1, total + 1):
        lb.step()
        execute_sampling(runner.samplers, lb, lb.tLattice * lb.dt, lb.tLattice)
        if k % log_every == 0 or k == total:
            ti.sync()
            w = float(lb.sp_FIX_S[wood_fix].to_numpy().sum())
            el = time.perf_counter() - t0
            print(f"  step {k}/{total}  t={float(lb.t[None]):7.1f}s  wood={w:.5e}  "
                  f"({w / m0 * 100:5.2f}%)  [{el:6.1f}s, "
                  f"ETA {el / (k / total) - el:7.1f}s]", flush=True)
    ti.sync()

    meta = {
        "tag": a.tag,
        "tree": os.popen("git rev-parse HEAD").read().strip(),
        "config": os.path.basename(a.config),
        "driver": "scripts/experiments/ax_h300_bench_688.py",
        "overrides": [],
        "seconds": end,
        "sampling_dir": str(outdir),
        "anchors": {"wood_m0_kg": m0},
        "note": "anchors (te10/te50/te90, char_end, s, T_eff) are deliberately NOT "
                "computed here: they belong to ax_h300_of_compare.py, so this leg "
                "and the archived sweep are read by one caliber.",
    }
    (ROOT / "_tmp" / f"leg_{a.tag}.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {outdir} and _tmp/leg_{a.tag}.json", flush=True)
    print(f"wall clock {time.perf_counter() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
