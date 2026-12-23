"""Probe: where the DEM two-way momentum ledger loses its impulse.

Role:
    Read-side diagnostic for ``tests/dem/_gates.gate_coupling``. The gate says
    the particle momentum inverted by the fluid is only ~16 % of the particle
    side. This probe separates the two candidates without touching the solver:

      A. the *booking* is right (``reaction`` == -m*dv) but the fluid only
         receives a fraction of it  -> LBM application path;
      B. the booking matches the fluid but the particle-side delta carries
         something else (contact impulses) -> the gate measures contacts, not
         the coupling.

    It prints, for a contact-free single-particle box and for the gate's own
    8-particle box: the particle momentum delta, the fluid field delta, the
    impulse the coupler booked, the suggested drag impulse recomputed
    independently from the sampled slip velocity, and the closest particle pair
    (to show whether contacts could be involved).
Callers:
    manual diagnosis; reads only, never writes game state
"""

import json
import sys

import numpy as np

from tests.dem import _api
from tests.dem._gates import _fluid_momentum, ensure_taichi

RHO = 1.2
DX = 1e-4
DT = 1e-6


def _build(n_particles, *, steps_seed=23, nx=40, ny=40, radius=2e-4, density=2500.0, u_fluid=0.1):
    ensure_taichi()
    lb = _api.lbm2d(nx=nx, ny=ny, dx=DX, dt=DT)
    _api.prime_uniform_flow(lb, np.array([u_fluid * DT / DX, 0.0, 0.0]))
    lo = np.zeros(2)
    hi = np.array([nx * DX, ny * DX])
    rng = np.random.default_rng(steps_seed)
    if n_particles == 1:
        pos = np.array([[0.5 * hi[0], 0.5 * hi[1]]])
    else:
        pos = lo + radius + rng.uniform(size=(n_particles, 2)) * (hi - lo - 2 * radius)
    system = _api.new_system(ndim=2, max_particles=n_particles, dt=DT, dx=DX, seed=steps_seed)
    _api.set_material(system, {"restitution": 0.9, "friction": 0.3, "normalStiffness": 1e4})
    _api.set_gravity(system, np.zeros(2))
    _api.set_domain(system, lo, hi)
    _api.set_wall_bc(system, "none")
    _api.add_particles(system, pos, np.zeros_like(pos), np.full(n_particles, radius), density)
    coupler = _api.lbm_coupler(lb, mode="two-way", fluid_density=RHO, fluid_viscosity=1.8e-5)
    _api.set_coupler(system, coupler)
    return lb, system, coupler, radius


def _particle_momentum(pre, post):
    mass = np.asarray(pre["mass"], dtype=np.float64).reshape(-1)
    dvel = np.asarray(post["vel"] - pre["vel"], dtype=np.float64).reshape(mass.size, -1)[:, :2]
    return np.sum(mass[:, None] * dvel, axis=0)


def _closest_pair(snap):
    pos = np.asarray(snap["pos"], dtype=np.float64)
    if pos.shape[0] < 2:
        return float("inf")
    rad = np.asarray(snap["radius"], dtype=np.float64)
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    idx = np.unravel_index(np.argmin(d), d.shape)
    return float(d[idx] - rad[idx[0]] - rad[idx[1]])


def run(n_particles, *, steps=1000, seed=23):
    lb, system, coupler, radius = _build(n_particles, steps_seed=seed)
    pre = _api.snapshot(system)
    p0, cells = _fluid_momentum(_api.fluid_velocity(lb), RHO, DX, DT, 2)
    booked0 = float(coupler.exchange_impulse_si())
    audited_drag = 0.0
    best_clearance = float("inf")
    trace = []
    for frame in range(steps):
        _api.fluid_step(lb)
        _api.step(system, 1)
        snap = _api.snapshot(system)
        best_clearance = min(best_clearance, _closest_pair(snap))
        if (frame + 1) % 100 == 0:
            p, _ = _fluid_momentum(_api.fluid_velocity(lb), RHO, DX, DT, 2)
            booked = float(coupler.exchange_impulse_si()) - booked0
            trace.append(
                {
                    "frame": frame + 1,
                    "dp_particle_x": float(_particle_momentum(pre, snap)[0]),
                    "dp_fluid_x": float((p - p0)[0]),
                    "booked_impulse_x": booked,
                    "time": float(snap.get("time", 0.0)),
                }
            )
    post = _api.snapshot(system)
    p1, _ = _fluid_momentum(_api.fluid_velocity(lb), RHO, DX, DT, 2)
    dp_p = _particle_momentum(pre, post)
    dp_f = p1 - p0
    booked = float(coupler.exchange_impulse_si()) - booked0
    # Independent drag audit with the same Schiller-Naumann model the kernel uses,
    # evaluated at the *final* state: this is a scale check, not a time integral.
    vel = np.asarray(post["vel"], dtype=np.float64)
    pos = np.asarray(post["pos"], dtype=np.float64)
    u_field = np.asarray(_api.fluid_velocity(lb), dtype=np.float64)
    if u_field.ndim == 3:
        u_field = u_field[:, :, None, :]
    grid = u_field.shape[:2]
    cell = np.clip((pos * (1.0 / DX)).astype(int), 0, np.array(grid) - 1)
    slip = np.stack([u_field[cell[:, 0], cell[:, 1], 0, 0], u_field[cell[:, 0], cell[:, 1], 0, 1]], axis=1) * (DX / DT) - vel[:, :2]
    speed = np.linalg.norm(slip, axis=1)
    re = RHO * speed * 2 * radius / 1.8e-5
    cd = 24.0 / np.maximum(re, 1e-12)
    cd = np.where(re >= 1.0, cd * (1.0 + 0.15 * np.power(np.maximum(re, 1e-12), 0.687)), cd)
    cd = np.where(re >= 1000.0, 0.44, cd)
    wt = 0.5 * RHO * cd * np.pi * radius**2 * speed
    audit_force_x = float(np.sum(-wt * slip[:, 0]))
    scale = DT / (RHO * DX**3)
    residual = float(np.max(np.abs(dp_f + dp_p)))
    denom = max(float(np.max(np.abs(dp_f))), float(np.max(np.abs(dp_p))), 1e-14)
    return {
        "n_particles": n_particles,
        "cells": cells,
        "radius": radius,
        "dp_particle": dp_p.tolist(),
        "dp_fluid": dp_f.tolist(),
        "booked_impulse_x": booked,
        "booked_over_dp_particle": booked / dp_p[0] if dp_p[0] else float("nan"),
        "dp_fluid_over_booked": dp_f[0] / booked if booked else float("nan"),
        "rel": residual / denom,
        "impulse_floor": float(coupler.impulse_floor()),
        "momentum_src_scale": scale,
        "audited_drag_force_x_at_end": audit_force_x,
        "min_pair_clearance": best_clearance,
        "trace": trace,
    }


def main(argv=None):
    steps = int((argv or sys.argv[1:] or ["1000"])[0])
    out = {
        "note": "one-way/booking diagnostic; see module docstring",
        "contact_free": run(1, steps=steps),
        "gate_box": run(8, steps=steps),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
