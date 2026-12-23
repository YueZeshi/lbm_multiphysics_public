"""Run one case file as a standalone granular simulation.

Role:
    ``python -m DEM -c configs/<case>.yaml`` builds a decoupled ``DEMSystem``
    straight from the ``demModel`` block (no fluid solver, ``NullCoupler``) and
    advances it to ``timeControl.endTime`` or ``--steps``. This is the runtime
    the case manifest points at, so a case file is runnable on its own.
Callers:
    command line, tests/dem/cases/manifest.json runtime
"""

import argparse
import sys

import numpy as np

from DEM import DEMSystem, NullCoupler, parse_dem_model
from DEM._config import initial_particles
from LBM.config import load_config


def build_from_case(doc):
    """Build a decoupled ``DEMSystem`` from a loaded case document."""
    model = doc.get("demModel")
    if model is None:
        raise ValueError("case file has no demModel section")
    basic = doc.get("basic") or {}
    dim = int(basic.get("dimension", 2))
    # Same single-source-of-truth rule as the coupled loader: ``basic.arch``
    # selects the Taichi backend; DEM does not own a second arch key.
    arch = basic.get("arch")
    cfg = parse_dem_model(model, dimension=dim)
    dx = float((doc.get("spaceControl") or {}).get("DX", 1.0))

    system = DEMSystem(
        ndim=cfg.dimension,
        max_particles=cfg.max_particles,
        dt=float(cfg.dt),
        dx=dx,
        seed=cfg.seed,
        arch=arch,
    )
    system.set_material(
        restitution=cfg.restitution,
        friction=cfg.friction,
        rolling_friction=cfg.rolling_friction,
        normal_stiffness=cfg.normal_stiffness,
        tangential_stiffness=cfg.tangential_stiffness,
    )
    system.set_gravity(np.asarray(cfg.gravity, dtype=np.float64))
    system.set_delay(cfg.delay)
    system.set_domain(
        np.asarray(cfg.domain_min, dtype=np.float64),
        np.asarray(cfg.domain_max, dtype=np.float64),
    )
    system.set_wall_bc(cfg.wall_bc)
    system.set_wall_geometry(cfg.wall_geometry)
    system.set_coupler(NullCoupler())
    cloud = initial_particles(cfg)
    if cloud["pos"].shape[0]:
        system.add_particles(
            pos=cloud["pos"],
            vel=cloud["vel"],
            radius=cloud["radius"],
            density=cloud["density"],
        )
    return system, cfg


def main(argv=None):
    """Entry point; returns a process exit code."""
    parser = argparse.ArgumentParser(prog="python -m DEM")
    parser.add_argument("-c", "--case", required=True, help="case YAML/JSON path")
    parser.add_argument(
        "--steps", type=int, default=None,
        help="frames to advance (default: timeControl.endTime / demModel.timeStep.dt)",
    )
    parser.add_argument("--quiet", action="store_true", help="no summary line")
    args = parser.parse_args(argv)

    doc = load_config(args.case)
    system, cfg = build_from_case(doc)
    steps = args.steps
    if steps is None:
        end = float((doc.get("timeControl") or {}).get("endTime", 0.0))
        steps = max(1, int(round(end / float(cfg.dt))))
    system.step(int(steps))
    if cfg.checkpoint:
        system.save(str(cfg.checkpoint))
    if not args.quiet:
        mass = float(np.sum(system.mass.to_numpy()[: int(system.n_active[None])]))
        print(
            f"DEM {args.case}: {int(system.n_active[None])} particles, "
            f"{steps} frames, t = {float(system.time[None]):.6g} s, "
            f"total mass = {mass:.6g} kg"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
