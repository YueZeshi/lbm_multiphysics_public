"""Probe: is the LBM force hook actually applied for ``dem.momentum_src``?

Role:
    Third leg of the coupling diagnosis. The ledger probe shows the coupler books
    exactly -m*dv; the injection probe shows the booked source sits in
    ``momentum_src`` but the fluid velocity field is bitwise frozen. This probe
    writes a *large* known source (1e-3, the value the dev used) into the same
    slot and steps, so a live hook and a compiled-out hook are distinguishable.
Callers:
    manual diagnosis only
"""

import json
import sys

import numpy as np

from tests.dem import _api
from tests.dem._gates import ensure_taichi

DX = 1e-4
DT = 1e-6


def _cell_report(u, cell):
    return {
        "max_abs_u_lu": float(np.max(np.abs(u))),
        "u_at_cell_lu": u[cell[0], cell[1], 0, :2].tolist(),
        "sum_rho_u_dx2_dt": float(np.sum(u[..., 0]) * 1.2 * DX**2 * DT),
    }


def main(argv=None):
    src_value = float((argv or sys.argv[1:] or ["1e-3"])[0])
    ensure_taichi()
    nx = ny = 40
    lb = _api.lbm2d(nx=nx, ny=ny, dx=DX, dt=DT)
    _api.prime_uniform_flow(lb, np.array([1e-3, 0.0, 0.0]))
    system = _api.new_system(ndim=2, max_particles=1, dt=DT, dx=DX, seed=1)
    coupler = _api.lbm_coupler(lb, mode="two-way", fluid_density=1.2, fluid_viscosity=1.8e-5)
    _api.set_coupler(system, coupler)
    src = coupler.momentum_src
    cell = (20, 20, 0)
    arr = np.zeros(tuple(getattr(src, "shape", (nx, ny, 1))) + (3,), dtype=np.float32)
    arr[cell[0], cell[1], 0, 0] = src_value
    src.from_numpy(arr)
    readback = float(np.max(np.abs(_api.to_numpy(src))))
    u0 = np.asarray(_api.fluid_velocity(lb), dtype=np.float64)
    before = _cell_report(u0, cell)
    steps = 20
    for _ in range(steps):
        lb.step()
    u1 = np.asarray(_api.fluid_velocity(lb), dtype=np.float64)
    after = _cell_report(u1, cell)
    out = {
        "note": "one cell carries a constant source; expected du_lu ~ src*steps if the hook is live",
        "requests_src_value": src_value,
        "src_readback_max": readback,
        "steps": steps,
        "before": before,
        "after": after,
        "delta_u_at_cell_lu": [a - b for a, b in zip(after["u_at_cell_lu"], before["u_at_cell_lu"])],
        "delta_sum_momentum": after["sum_rho_u_dx2_dt"] - before["sum_rho_u_dx2_dt"],
        "expected_du_lu_if_live": src_value * steps,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
