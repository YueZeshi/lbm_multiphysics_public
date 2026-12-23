"""Fingerprint the band-radiation deposit of one config under an explicit sdf mode.

Role:
    Build one case through ``SimulationRunner`` (the ``run_case`` path), stop right after
    ``init_simulation`` -- the band deposit is an initialisation-time static field -- and print a
    sha256/total/cells fingerprint of ``TS.radiation_surface``.  ``A2-ii`` (design doc
    ``docs/design/acceptance_rescoping_2026-11-23.md`` 8.14.4) needs exactly this: an omitted
    ``radiationProperties.bandSdfMode`` must land on the same deposit as an explicit
    ``analytic`` twin and differ from an explicit ``mask`` twin, and no stepping is needed to
    see it.
Callers:
    ``A2-ii`` of the bandSdfMode flip (one process per arm, because two Taichi solvers in one
    process is the R60 access-violation path); audit
    ``docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md`` names the readings.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import logging
import sys

import numpy as np

from LBM.config import load_config
from LBM.run.runner import SimulationRunner


def _cell_volumes(lb, shape):
    """Cell volumes for the fingerprint total (m^3), per format."""
    dx = float(lb.dx)
    mod = type(lb).__module__
    if "LBM_ax" in mod:
        r = (np.arange(shape[0]) + 0.5) * dx
        return 2.0 * np.pi * r[:, None] * dx * dx
    if "LBM3D" in mod:
        return np.full(shape, dx ** 3)
    return np.full(shape, dx ** 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", help="case .yaml/.yml/.json with radiationProperties band deposit")
    ap.add_argument("--arm", default="absent", choices=["absent", "analytic", "mask"],
                    help="absent leaves the key out (the default under test)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    cfg = copy.deepcopy(load_config(args.config))
    rad = cfg.setdefault("radiationProperties", {})
    if args.arm == "absent":
        rad.pop("bandSdfMode", None)
    else:
        rad["bandSdfMode"] = args.arm

    runner = SimulationRunner(cfg, logging.getLogger("band_default"))
    runner.mode = "production"
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    field = np.asarray(lb.TS.radiation_surface.to_numpy())
    sha = hashlib.sha256(field.tobytes()).hexdigest()[:16]
    vol = _cell_volumes(lb, field.shape)
    total = float((field * vol).sum())
    cells = int((field > 0.0).sum())
    mode = cfg.get("radiationProperties", {}).get("bandSdfMode", "<absent>")
    fmt = "ax" if "LBM_ax" in type(lb).__module__ else (
        "3d" if "LBM3D" in type(lb).__module__ else "2d")
    dims = "x".join(str(n) for n in field.shape)
    print(f"ARM {args.arm}: effective={mode} fmt={fmt} shape={dims} sha={sha} total={total:.10g}"
          f" cells={cells}"
          f" max={float(field.max()):.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
