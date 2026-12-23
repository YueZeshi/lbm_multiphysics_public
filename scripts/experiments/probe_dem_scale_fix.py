"""Probe: does correcting ``LbmCoupler.scale`` close the two-way momentum ledger?

Role:
    Confirmation leg for the coupling diagnosis. The empirical slot law measured
    by ``probe_dem_force_hook.py`` is ``dP = src * rho * dx^ndim * dt`` per step,
    so the impulse-to-slot factor must be ``1 / (rho * dx^ndim * dt)``. The
    shipped code uses ``dt / (rho * dx^(ndim+1))``, which delivers ``1e8`` too
    little at dx=1e-4, dt=1e-6. This probe monkey-patches only that factor (no
    source edit) and re-runs the two-way ledger.
Callers:
    manual diagnosis only
"""

import json
import sys

import numpy as np

from tests.dem import _api
from tests.dem._gates import _fluid_momentum, ensure_taichi
from tests.dem._metrics import momentum_ledger_metrics

RHO = 1.2
DX = 1e-4
DT = 1e-6


def run(steps=600, fix_scale=True):
    ensure_taichi()
    nx = ny = 40
    lb = _api.lbm2d(nx=nx, ny=ny, dx=DX, dt=DT)
    _api.prime_uniform_flow(lb, np.array([0.1 * DT / DX, 0.0, 0.0]))
    p0, _ = _fluid_momentum(_api.fluid_velocity(lb), RHO, DX, DT, 2)
    radius = 2e-4
    lo = np.zeros(2)
    hi = np.array([nx * DX, ny * DX])
    rng = np.random.default_rng(23)
    pos = lo + radius + rng.uniform(size=(8, 2)) * (hi - lo - 2 * radius)
    system = _api.new_system(ndim=2, max_particles=8, dt=DT, dx=DX, seed=23)
    _api.set_material(system, {"restitution": 0.9, "friction": 0.3, "normalStiffness": 1e4})
    _api.set_gravity(system, np.zeros(2))
    _api.set_domain(system, lo, hi)
    _api.set_wall_bc(system, "none")
    _api.add_particles(system, pos, np.zeros_like(pos), np.full(8, radius), 2500.0)
    coupler = _api.lbm_coupler(lb, mode="two-way", fluid_density=RHO, fluid_viscosity=1.8e-5)
    _api.set_coupler(system, coupler)
    shipped_scale = float(coupler.scale)
    fixed_scale = 1.0 / (RHO * DX**2 * DT)
    if fix_scale:
        coupler.scale = fixed_scale
    pre = _api.snapshot(system)
    for _ in range(steps):
        _api.fluid_step(lb)
        _api.step(system, 1)
    post = _api.snapshot(system)
    p1, _ = _fluid_momentum(_api.fluid_velocity(lb), RHO, DX, DT, 2)
    mass = np.asarray(pre["mass"], dtype=np.float64).reshape(-1)
    dvel = np.asarray(post["vel"] - pre["vel"], dtype=np.float64).reshape(mass.size, -1)[:, :2]
    dp_p = np.sum(mass[:, None] * dvel, axis=0)
    dp_f = p1 - p0
    met = momentum_ledger_metrics(
        np.concatenate([dp_p, [0.0]]), np.concatenate([dp_f, [0.0]]), floor=1e-14
    )
    u = np.asarray(_api.fluid_velocity(lb), dtype=np.float64)
    return {
        "steps": steps,
        "fix_scale": fix_scale,
        "shipped_scale": shipped_scale,
        "applied_scale": float(coupler.scale),
        "ratio_applied_over_shipped": fixed_scale / shipped_scale,
        "dp_particle": dp_p.tolist(),
        "dp_fluid": dp_f.tolist(),
        "booked": float(coupler.exchange_impulse_si()),
        "rel": met["rel"],
        "max_abs_u_lu": float(np.max(np.abs(u))),
    }


def main(argv=None):
    steps = int((argv or sys.argv[1:] or ["600"])[0])
    out = {
        "note": "same box, same seed; only coupler.scale differs",
        "shipped": run(steps, fix_scale=False),
        "fixed": run(steps, fix_scale=True),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
