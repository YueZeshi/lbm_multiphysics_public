"""ax_campaign_effective_lane_probe.py -- what drag convention does the load path LEAVE ON?

One config per process.  Prints the declared `basic.dragSeedCompensation` next to the value
the solver actually holds at run start, plus the Darcy integrator and the poro model.

Why `_load_initial()` is part of this probe
-------------------------------------------
`initialCondition.solid.particle.porousModel: darcy-high` calls
`AxialInput.arm_darcy_high_lane()` (`_io.py`, which sets `dragSeedCompensation = True`
unconditionally) from inside the `initialCondition` load, and the runner does that AFTER
`load_axis_closures` has applied the `basic` block.  Measuring right after `_load_all()`
therefore answers a question nobody asked -- and answered the wrong one the first time this
was run (it reported EFFECTIVE `False` on a leg that runs `True`).  Which of the two writers
wins is a fact about call ORDER, so the only honest instrument is one that stops exactly
where a run starts: `_load_all()` then `_load_initial()`.

What it found ( same report as the gate)
---------------------------------------------------
Ten campaign legs carrying published anchors pin `basic.dragSeedCompensation: false` while
their `porousModel: darcy-high` arms the derived lane, i.e. the key is READ and then
overwritten -- a worse shape than A8/A9's "key that does nothing", because the key claims to
select a convention that the run does not use.  Re-pinned to `true`, which is what the lane
already ran, so the change is behaviourally inert.

Usage (PYTHONPATH names the tree, as elsewhere in this repository; the first line this
script prints is that tree, so a reading can never be silently attributed to the wrong one):

    PYTHONPATH=src python scripts/experiments/ax_campaign_effective_lane_probe.py <config.yaml>
"""
from __future__ import annotations

import logging
import pathlib
import sys

import yaml

import LBM
from LBM.run.runner import SimulationRunner


class Quiet(logging.Logger):
    """Collects the loader's warnings so the probe can report them without a handler."""

    def __init__(self, n):
        super().__init__(n)
        self.records = []

    def handle(self, record):
        if record.levelno >= logging.WARNING:
            self.records.append(record.getMessage().strip().splitlines()[0])


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.split("Usage (")[0][-400:])
        print("usage: ax_campaign_effective_lane_probe.py <config.yaml>")
        return 2
    print(f"[lane] LBM from {LBM.__file__}", flush=True)
    cfg = yaml.safe_load(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    cfg.setdefault("basic", {})["arch"] = "cpu"
    log = Quiet("probe")
    log.setLevel(logging.WARNING)
    r = SimulationRunner(cfg, log)
    r._load_all()
    r._load_initial()          # <- initialCondition.solid is where porousModel arms the lane
    lb = r.lb
    declared = (cfg.get("basic") or {}).get("dragSeedCompensation", "<unset>")
    ic = ((cfg.get("initialCondition") or {}).get("solid") or {}).get("particle") or {}
    pm = cfg.get("porousMedia") or {}
    print(f"  DECLARED pin          = {declared}")
    print(f"  EFFECTIVE at run start = {bool(lb._drag_seed_compensation)}")
    print(f"  porousModel (IC)      = {ic.get('porousModel')}")
    print(f"  porousMedia.model     = {pm.get('model')}")
    print(f"  darcy exact integrator= {bool(lb._drag_exact_expint)}")
    print(f"  poro_model            = {int(lb.poro_model)}")
    for w in log.records:
        print(f"  WARN: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
