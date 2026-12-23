#!/usr/bin/env python
"""Run an ax macro-TGA leg that keeps CHECKPOINTS, for the shell-envelope audit.

WHY A SEPARATE DRIVER
=====================
`ax_thermochem_leg_matrix.py` already runs single-variable legs through
`SimulationRunner`, but it hard-disables checkpoints (`outc["checkpoint"] =
{"enabled": False}`) and only keeps the sampling CSVs.  The shell audit needs
the whole `TS_S` / `TF_S` / `rhos` / `TS_radiation_surface` / `TS_exchange*`
field at a ladder of instants, because the quantity under audit -- the
*envelope* of the solid surface temperature around the sphere -- is not any
single sampler probe.  Checkpoint every 50 physical seconds and read them
afterwards with `ax_shell_envelope_vs_reference.py` (pure numpy, zero JIT).

Everything goes through `SimulationRunner` (the repo's mandated full path:
manual `_load_all` + `init_python` skips `init_simulation` and leaves the
fields zeroed), all artefacts land under `_tmp`, and VTK/snapshot are switched
off so the leg's cost is the physics, not the IO.

  PYTHONPATH=src .venv/Scripts/python.exe \\
      scripts/experiments/ax_shell_envelope_leg.py --tag shellprobe \\
          --seconds 500 \\
          --set initialCondition.solid.particle.porousModel=darcy-high \\
          --set initialCondition.solid.particle.darcy=6.0e10
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CFG = ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml"


def _set_deep(d: dict, dotted: str, raw: str) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(raw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seconds", type=float, default=500.0)
    ap.add_argument(
        "--ckpt-interval",
        type=float,
        default=50.0,
        help="physical seconds (the ax runner reads it as seconds, not steps)",
    )
    ap.add_argument("--sample-every", type=float, default=10.0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    args = ap.parse_args()

    cfg_path = Path(args.config) if args.config else DEFAULT_CFG
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for ov in args.overrides:
        k, _, v = ov.partition("=")
        _set_deep(cfg, k.strip(), v.strip())
        print(f"override: {k} = {v}")

    dt = float(cfg["timeControl"]["DT"])
    cfg["timeControl"] = {"startTime": 0, "endTime": args.seconds, "DT": dt}

    outc = cfg.setdefault("outputControl", {})
    outc["vtk"] = {
        "interval": 1e9,
        "path": str(ROOT / "_tmp" / f"vtk_shell_{args.tag}"),
        "LOD": 1,
        "clear": True,
    }
    outc["snapshot"] = {"interval": 1e9, "path": str(ROOT / "_tmp" / f"snap_shell_{args.tag}.yaml")}
    outc["checkpoint"] = {
        "enabled": True,
        "interval": args.ckpt_interval,
        "path": str(ROOT / "_tmp" / f"ckpt_shell_{args.tag}"),
    }
    smp = cfg.setdefault("sampling", {})
    smp["output_dir"] = str(ROOT / "_tmp" / f"sampling_shell_{args.tag}")
    smp["interval"] = args.sample_every
    smp["clear"] = True
    cfg.setdefault("basic", {})["name"] = f"shell_{args.tag}"

    import LBM
    from LBM.run.runner import SimulationRunner

    print(f"tree    = {LBM.__file__}")
    print(
        f"config  = {cfg_path.name}   window = {args.seconds} s "
        f"({int(args.seconds / dt)} steps @ DT={dt})"
    )
    print(f"ckpts   = {outc['checkpoint']['path']} every {args.ckpt_interval} s")
    SimulationRunner(cfg, logging.getLogger(f"shell:{args.tag}")).run(mode="production")

    meta = {
        "tag": args.tag,
        "tree": LBM.__file__,
        "config": str(cfg_path.relative_to(ROOT)),
        "overrides": args.overrides,
        "seconds": args.seconds,
        "dt": dt,
        "ckpt_interval_s": args.ckpt_interval,
        "ckpt_dir": outc["checkpoint"]["path"],
        "sampling_dir": smp["output_dir"],
    }
    path = ROOT / "_tmp" / f"leg_shell_{args.tag}.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
