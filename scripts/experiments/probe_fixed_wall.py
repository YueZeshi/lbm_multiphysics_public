"""Acceptance probe for the fixed-temperature wall (README 8.78, erratum 8.79).

Staged form: the runner is driven up to (but excluding) its production loop --
``_load_all`` -> ``_load_initial`` -> ``init_simulation`` -- so the probe sees the solver the app
actually builds, with the config key ``geometry.<zone>.fixedWall`` injected in memory (no config
surgery on disk, R50). It then steps the solver by hand and prints the readings the acceptance
criteria need:

  * the flagged-cell count and whether the flag stays inside the declared zone,
  * the wall temperature drift over N steps (criterion 1: < 1e-6 K),
  * the gas cells next to the wall (criterion 2: heated within 10 steps -- a wall that does not
    heat its neighbour is an adiabatic block, not a boundary),
  * the unflagged solid (the particle bed) changing by more than round-off (so the pin did not leak
    into the cells that must keep their own energy equation).

Usage: ``python scripts/experiments/probe_fixed_wall.py [config] [zone] [--steps N]``.
exit 2 = NO TEETH (no solver, no flagged cell, no gas neighbour, flag outside the zone).
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np

from LBM.config import load_config
from LBM.run.runner import SimulationRunner

WALL_K = 783.0
DEFAULT_CONFIG = "configs/_tube/_thin20.yaml"
DEFAULT_ZONE = "tube"


def _temperature(field) -> np.ndarray:
    return float(field.v_ref) + field.S.to_numpy() * float(field.v_scale)


def _ring_of(flag: np.ndarray) -> np.ndarray:
    """6-neighbour ring of a boolean mask, inside the domain."""
    near = np.zeros_like(flag)
    near[1:-1, :, :] |= flag[:-2, :, :] | flag[2:, :, :]
    near[:, 1:-1, :] |= flag[:, :-2, :] | flag[:, 2:, :]
    near[:, :, 1:-1] |= flag[:, :, :-2] | flag[:, :, 2:]
    return near


def _report(lb, zone_name: str, zone: np.ndarray, steps: int, wall_k: float) -> int:
    count = int(getattr(lb, "_fixed_wall_count", 0))
    print(f"flagged cells: {count:,} (declared zone {zone_name!r}, target {wall_k:.3f} K)")
    if count == 0:
        print("NO TEETH: geometry.<zone>.fixedWall flagged no cell")
        return 2
    flag = lb.is_fixed_wall.to_numpy().astype(bool)
    outside = int(np.count_nonzero(flag & (zone <= 0.5)))
    if outside:
        print(f"NO TEETH: {outside:,} flagged cells lie outside zone {zone_name!r}")
        return 2

    solid = lb.solid.to_numpy()
    not_solid = int(np.count_nonzero(flag & (solid < 1.0)))
    if not_solid:
        print(f"NO TEETH: {not_solid:,} flagged cells are not solid (solid < 1)")
        return 2
    # A thin STL wall voxelises to a dotted ring, so part of the flag sits on the four domain
    # faces -- exactly the cells the face scalar BC rewrites (README 8.79). Report the split: the
    # face share is the set that used to be clobbered, the interior share is what the pin saves.
    on_face = np.zeros(flag.shape, dtype=bool)
    on_face[0, :, :] = on_face[-1, :, :] = True
    on_face[:, 0, :] = on_face[:, -1, :] = True
    print(f"flagged cells on the four side faces: {int(np.count_nonzero(flag & on_face)):,}; "
          f"interior: {int(np.count_nonzero(flag & ~on_face)):,}")
    ts0 = _temperature(lb.TS)
    flagged_t0 = ts0[flag]
    print(f"pinned at t=0: mean {flagged_t0.mean():.6f} K, max |T - {wall_k:.1f}| "
          f"{float(np.max(np.abs(flagged_t0 - wall_k))):.3e} K")
    # The bed is the porous particle: solid = (1 - porosity) < 1 there, so it is never flagged.
    bed = (solid > 0.0) & (~flag)
    bed_t0 = ts0[bed] if bed.any() else None

    t0 = time.time()
    lb.step()
    print(f"first step: {time.time() - t0:.1f} s (cold JIT compile lives here)")
    for _ in range(steps - 1):
        lb.step()

    ts = _temperature(lb.TS)
    tf = _temperature(lb.TF)
    drift = float(np.max(np.abs(ts[flag] - wall_k)))
    print(f"wall drift over {steps} steps: max {drift:.3e} K  (criterion 1: < 1e-6 K)")

    gas = _ring_of(flag) & (solid < 0.5)
    if not gas.any():
        print("NO TEETH: no gas cell adjacent to the flagged wall")
        return 2
    print(f"gas neighbours {int(gas.sum()):,}: TF mean {tf[gas].mean():.2f} K, max {tf[gas].max():.2f} K;"
          f" TS mean {ts[gas].mean():.2f} K  (criterion 2: TF rises above the initial gas temperature)")

    if bed.any():
        print(f"unflagged solid (particle bed) {int(bed.sum()):,}: TS "
              f"{bed_t0.min():.2f}..{bed_t0.max():.2f} K -> "
              f"{ts[bed].min():.2f}..{ts[bed].max():.2f} K; "
              f"pinned cells at {wall_k:.1f} K: {int(np.count_nonzero(np.abs(ts[bed] - wall_k) < 1e-6)):,}"
              " (criterion 4: the bed keeps its own energy equation)")
    else:
        print("unflagged solid: none in this case (nothing to protect)")
    if not np.all(np.isfinite(ts)) or not np.all(np.isfinite(tf)):
        print("NO TEETH: temperature field went non-finite")
        return 2
    return 0 if drift < 1.0e-6 else 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default=DEFAULT_CONFIG)
    parser.add_argument("zone", nargs="?", default=DEFAULT_ZONE)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--wall-k", type=float, default=WALL_K)
    args = parser.parse_args(argv[1:])

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger("probe_fixed_wall")
    cfg = load_config(args.config, plain=True)
    geometry = cfg.get("geometry")
    if geometry is None or args.zone not in geometry:
        print(f"NO TEETH: {args.config} has no geometry zone {args.zone!r}")
        return 2
    # In-memory injection: the on-disk config stays untouched (R50 forbids YAML round-trips).
    geometry[args.zone]["fixedWall"] = float(args.wall_k)

    runner = SimulationRunner(cfg, log)
    # `run()` is what normally sets the mode; the staged form has to set it explicitly because
    # `_load_all` reads it when it loads the time/output control (`runner.py:315`).
    runner.mode = "production"
    t0 = time.time()
    runner._load_all()
    print(f"load_all: {time.time() - t0:.1f} s")
    lb = runner.lb
    if lb is None:
        print("NO TEETH: the runner built no solver")
        return 2
    t0 = time.time()
    runner._load_initial()
    print(f"load_initial (arms the key): {time.time() - t0:.1f} s")
    t0 = time.time()
    lb.init_simulation()
    print(f"init_simulation: {time.time() - t0:.1f} s")
    zone = np.asarray(runner.geo_dict[args.zone][0], dtype=np.float64)
    return _report(lb, args.zone, zone, args.steps, float(args.wall_k))


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv))
