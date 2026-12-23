"""Run one YAML/JSON case to its declared ``endTime`` and report wall time.

Role:
    Thin CLI around ``LBM.config.load_config`` + ``LBM.app.run_case(mode="production")``.
    Exists because the console script ``.venv/Scripts/lbm.exe`` in this workspace is a
    stale copy generated from another checkout (it imports ``D:/yzs/lbm/src/cli.py``),
    so legs must be launched through this interpreter instead.
Callers:
    Ad-hoc acceptance legs (``python scripts/experiments/run_config_to_end.py <case>.yaml``);
    ``docs/devlog/2026-11/2026-11-22.md`` names it.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from LBM.app import run_case
from LBM.config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", help="path to a .yaml/.yml/.json case")
    ap.add_argument("--mode", default="production", choices=["production", "verify"])
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    cfg = load_config(args.config)
    name = cfg.get("basic", {}).get("name", args.config)
    print(f"loaded {name}", flush=True)
    t0 = time.time()
    run_case(cfg, mode=args.mode)
    print(f"DONE {name} in {time.time() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
