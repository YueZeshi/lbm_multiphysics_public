"""Which subtract breaks the [0,1] contract, and by how much?

The 3D jet keeps failing with
    ValueError: solid fraction must remain in [0, 1]
at `_load_substract_solid` -> `lb.add_solid(s)`, and `add_solid` is STRICT:
    s = solid.to_numpy() + solid_arg
    if np.any(s < 0.0) or np.any(s > 1.0): raise
with no tolerance.  So either the fill does not reach exactly 1.0 (making the first
subtract go slightly negative), or the plate overlaps the wall (making the sum exceed
1).  This runs the loader step by step, printing solid.min()/max() and the count
outside [0,1] after EVERY entry, so the failing entry and its overshoot are named
instead of guessed.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
CFG3D = ROOT / "configs" / "studies" / "jet_3d_round_orifice.yaml"


def main() -> int:
    cfg = yaml.safe_load(CFG3D.read_text(encoding="utf-8"))
    cfg["timeControl"]["endTime"] = 0.01
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("sub")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)

    # Build the runner up to the point where the solid IC is loaded, then replay the
    # entries one at a time against the SAME geometry dict the loader built.
    import LBM.app as app

    original = app._load_substract_solid

    def traced(solid, lb, geo_dict):
        before = lb.solid.to_numpy()
        print(f"  SUBSTRACT zone={solid['zone']!r}: "
              f"before min={before.min():.6f} max={before.max():.6f}")
        occ = np.asarray(geo_dict[solid["zone"]][0], dtype=np.float32)
        after = before - np.clip(occ, 0.0, 1.0)
        print(f"      occupancy nonzero={int(np.count_nonzero(occ))} "
              f"max={occ.max():.6f}")
        print(f"      after  min={after.min():.9f} max={after.max():.9f}  "
              f"below0={int(np.count_nonzero(after < 0.0))} "
              f"above1={int(np.count_nonzero(after > 1.0))}")
        return original(solid, lb, geo_dict)

    app._load_substract_solid = traced

    try:
        runner._load_all(False)
        runner._load_initial(None)
    except ValueError as exc:
        print(f"  RAISED: {exc}")
        lb = runner.lb
        try:
            s = lb.solid.to_numpy()
            print(f"  solid at failure: min={s.min():.9f} max={s.max():.9f}")
        except Exception:                                     # noqa: BLE001
            pass
        return 0
    print("  loaded cleanly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
