"""Attach the DEM granular sub-system to a running solver.

Role:
    Read the ``demModel`` block, validate it through the strict parser in
    ``DEM._config`` and build a ``DEMSystem`` wired to the solver through a
    ``NullCoupler`` (decoupled) or an ``LbmCoupler`` (one-way / two-way). Every
    quantity in the block is SI; the lattice conversion lives in the coupler.
Callers:
    LBM.run.runner
"""

import logging

import numpy as np


def _solver_box(lb, dimension):
    """The fluid box in metres, as the granular domain must stay inside it."""
    dx = float(lb.dx)
    axes = [int(lb.nx), int(lb.ny)]
    if dimension == 3:
        axes.append(int(lb.nz))
    return np.asarray(axes, dtype=np.float64) * dx


def load_dem_model(config, lb, logger=None):
    """Build the ``DEMSystem`` described by ``config['demModel']``.

    Raises ``ValueError`` for an unknown key, an unknown enum value, a domain
    that leaves the fluid box, or a coupling mode the solver cannot honour.
    """
    log = logger or logging.getLogger(__name__)
    from DEM import DEMSystem, LbmCoupler, NullCoupler, parse_dem_model
    from DEM._config import initial_particles

    block = config.get("demModel")
    if block is None:
        raise ValueError("load_dem_model needs a demModel section")
    basic = config.get("basic") or {}
    dimension = int(basic.get("dimension", 2))
    # One backend per process: ``basic.arch`` is the single source of truth,
    # already applied by LBM.config.load_basic_config before this loader runs.
    # ``DEMSystem`` inherits it and rejects a silent GPU->CPU fallback.
    arch = basic.get("arch")
    cfg = parse_dem_model(block, dimension=dimension)

    dx = float(lb.dx)
    box = _solver_box(lb, cfg.dimension)
    lower = np.asarray(cfg.domain_min, dtype=np.float64)
    upper = np.asarray(cfg.domain_max, dtype=np.float64)
    if np.any(lower < -1e-12) or np.any(upper > box + 1e-12):
        raise ValueError(
            "demModel.domain "
            f"[{lower.tolist()}, {upper.tolist()}] leaves the fluid box "
            f"[{np.zeros(cfg.dimension).tolist()}, {box.tolist()}] m; the granular "
            "domain must stay inside the solver grid"
        )

    system = DEMSystem(
        ndim=cfg.dimension,
        max_particles=cfg.max_particles,
        dt=float(cfg.dt),
        dx=dx,
        seed=cfg.seed,
        substeps=cfg.substeps,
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
    system.set_domain(lower, upper)
    system.set_wall_bc(cfg.wall_bc)

    if cfg.coupling_mode == "off":
        coupler = NullCoupler()
    else:
        coupler = LbmCoupler(
            lb,
            mode=cfg.coupling_mode,
            fluid_density=cfg.fluid_density,
            fluid_viscosity=cfg.fluid_viscosity,
        )
    system.set_coupler(coupler)

    cloud = initial_particles(cfg)
    if cloud["pos"].shape[0]:
        system.add_particles(
        pos=cloud["pos"],
        vel=cloud["vel"],
        radius=cloud["radius"],
        density=cloud["density"],
    )
    log.info(
        "DEM: %d particles, ndim=%d, coupling=%s, dt=%.3e s, dx=%.3e m",
        int(cloud["pos"].shape[0]),
        cfg.dimension,
        cfg.coupling_mode,
        float(cfg.dt),
        dx,
    )
    return system
