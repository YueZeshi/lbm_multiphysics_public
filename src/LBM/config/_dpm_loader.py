"""dpmModel config section loader -- wires the experimental DPM module.

Schema (all keys optional unless noted)::

    dpmModel:
      maxParticles: 4096          # capacity
      coupling: two-way           # one-way | two-way
      gravity: [0.0, -9.81]       # SI m/s^2
      fluidDensity: 1.2           # SI kg/m^3 (carrier gas)
      fluidViscosity: 1.8e-5      # SI Pa*s
      physics: {gravity: true, brownian: false, drw: false}
      wallBC: reflect             # reflect | escape | trap
      restitution: 0.9
      injection:                  # repeated blocks
        - region: {x: [0.25, 0.75], y: [0.6, 0.9]}   # fractions of extent
          count: 500
          diameter: 1.0e-5        # m (uniform); [lo, hi] for a range
          density: 2500           # kg/m^3
          velocity: [0.0, 0.0]    # m/s

Only dimension 2 is wired (DPM2D); dimension 3 raises.  Flow-side momentum
feedback activates through lb._has_dpm = True (compile-time force-term switch).
"""

from __future__ import annotations

import numpy as np


def load_dpm_model(config: dict, lb, logger):
    """Build and attach the DPM model from config["dpmModel"].

    Returns the DPM2D instance (also stored as lb.dpm with
    lb._has_dpm = True), or None when the section is absent.
    """
    dpm_cfg = config.get("dpmModel")
    if dpm_cfg is None:
        return None
    if config.get("basic", {}).get("dimension", 2) != 2:
        raise ValueError(
            "dpmModel: only dimension 2 is wired (DPM2D); "
            "DPM3D wiring is future work")

    from LBM.DPM import DPM2D

    max_particles = int(dpm_cfg.get("maxParticles", 4096))
    dpm = DPM2D(lb, max_particles=max_particles)

    coupling = str(dpm_cfg.get("coupling", "one-way")).lower()
    if coupling not in ("one-way", "two-way"):
        raise ValueError(f"dpmModel.coupling={coupling!r}: use one-way|two-way")
    dpm.set_coupling(1 if coupling == "two-way" else 0)

    grav = dpm_cfg.get("gravity", [0.0, -9.81])
    gx, gy = float(grav[0]), float(grav[1])
    dpm.set_gravity(gx, gy)
    dpm.use_gravity[None] = 1 if dpm_cfg.get("physics", {}).get("gravity", True) else 0

    if "fluidDensity" in dpm_cfg:
        dpm.set_fluid_density(float(dpm_cfg["fluidDensity"]))
    if "fluidViscosity" in dpm_cfg:
        dpm.set_fluid_viscosity(float(dpm_cfg["fluidViscosity"]))

    physics = dpm_cfg.get("physics", {})
    if physics.get("brownian"):
        dpm.enable_brownian(float(physics.get("TRef", 300.0)))
    if physics.get("drw"):
        dpm.enable_drw(float(physics.get("turbIntensity", 0.1)))

    wall_bc = str(dpm_cfg.get("wallBC", "reflect")).lower()
    if wall_bc not in ("reflect", "escape", "trap"):
        raise ValueError(f"dpmModel.wallBC={wall_bc!r}: use reflect|escape|trap")
    # DPM2D wall_bc_type integer codes: reflect=0, escape=1, trap=2
    dpm.set_wall_bc({"reflect": 0, "escape": 1, "trap": 2}[wall_bc])
    dpm.set_restitution(float(dpm_cfg.get("restitution", 0.9)))

    # injection
    nx, ny = lb.nx, lb.ny
    for block in dpm_cfg.get("injection", []):
        region = block.get("region", {"x": [0.25, 0.75], "y": [0.25, 0.75]})
        rx = region.get("x", [0.0, 1.0])
        ry = region.get("y", [0.0, 1.0])
        count = int(block.get("count", 100))
        diameter = block.get("diameter", 1e-5)
        density = float(block.get("density", 2500.0))
        velocity = block.get("velocity", [0.0, 0.0])
        rng = np.random.default_rng(int(block.get("seed", 2026)))

        x_lo, x_hi = nx * float(rx[0]), nx * float(rx[1])
        y_lo, y_hi = ny * float(ry[0]), ny * float(ry[1])
        if isinstance(diameter, (list, tuple)):
            dp = rng.uniform(float(diameter[0]), float(diameter[1]), count)
        else:
            dp = np.full(count, float(diameter))
        pos = np.stack([
            rng.uniform(x_lo + 0.5, x_hi - 0.5, count),
            rng.uniform(y_lo + 0.5, y_hi - 0.5, count),
        ], axis=1)
        vel = np.stack([
            rng.uniform(float(velocity[0]), float(velocity[1]), count)
            if len(velocity) == 2 else np.full(count, float(velocity[0])),
            np.zeros(count),
        ], axis=1)
        dens = np.full(count, density)
        dpm.inject_particles(pos, vel, dp, dens)

    n = int(dpm.n_active[None])
    logger.info(f"dpmModel attached: {n} particles, coupling={coupling}")

    lb.dpm = dpm
    lb._has_dpm = True
    return dpm
