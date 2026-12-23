"""Probe: does the fluid *receive* the impulse the coupler books, per frame?

Role:
    Companion to ``probe_dem_coupling_ledger.py``. The ledger probe showed the
    booked impulse equals -m*dv exactly, but the integrated fluid momentum stops
    growing after ~100 frames. This probe asks the narrower question per frame:

      impulse the LBM should apply   = Σ_cells momentum_src * rho * dx^3 * dt
      impulse the coupler booked     = Δ exchange_impulse_si()
      response                       = max|u_lu|, Σ rho u dx^3 dt

    A growing ``max|u|`` with a flat field momentum means the response is a
    closed circulation (pressure / boundary), not a missing injection.
Callers:
    manual diagnosis only
"""

import json
import sys

import numpy as np

from tests.dem import _api
from tests.dem._gates import _fluid_momentum, ensure_taichi

RHO = 1.2
DX = 1e-4
DT = 1e-6


def main(argv=None):
    frames = int((argv or sys.argv[1:] or ["60"])[0])
    ensure_taichi()
    nx = ny = 40
    lb = _api.lbm2d(nx=nx, ny=ny, dx=DX, dt=DT)
    _api.prime_uniform_flow(lb, np.array([0.1 * DT / DX, 0.0, 0.0]))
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

    src = getattr(getattr(lb, "dem", None), "momentum_src", None)
    p0, _ = _fluid_momentum(_api.fluid_velocity(lb), RHO, DX, DT, 2)
    booked = float(coupler.exchange_impulse_si())
    trace = []
    for frame in range(frames):
        b0 = float(coupler.exchange_impulse_si())
        _api.fluid_step(lb)
        s = np.asarray(_api.to_numpy(src), dtype=np.float64) if src is not None else np.zeros(0)
        applied = float(np.sum(s) * RHO * DX**3 * DT) if s.size else float("nan")
        _api.step(system, 1)
        b1 = float(coupler.exchange_impulse_si())
        p, _ = _fluid_momentum(_api.fluid_velocity(lb), RHO, DX, DT, 2)
        u = np.asarray(_api.fluid_velocity(lb), dtype=np.float64)
        if frame % 10 == 0 or frame == frames - 1:
            trace.append(
                {
                    "frame": frame,
                    "booked_this_frame": b1 - b0,
                    "momentum_src_sum_after_fluid_step": float(np.sum(s)) if s.size else float("nan"),
                    "applied_impulse_this_frame": applied,
                    "dp_fluid_vs_frame0": float((p - p0)[0]),
                    "max_abs_u_lu": float(np.max(np.abs(u))),
                    "sum_src_times_dt_so_far": None,
                }
            )
        booked = b1
    out = {
        "note": "per-frame injection audit; applied_impulse uses the slot the LBM reads next frame",
        "frames": frames,
        "dp_fluid_total": (p - p0).tolist(),
        "booked_total": booked - float(coupler.exchange_impulse_si()) + booked,
        "trace": trace,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
