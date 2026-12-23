"""Audit: is `sync_macro_from_f` removable? One answer per flow-BC model.

`sync_macro_from_f` re-derives rho/v on the boundary planes from the f the BC
kernel just wrote.  It costs one kernel plus a launch every step (~20 % of the
2D AB step before the 2026-12-05 plane-narrowing), so the obvious question is
"does anything still need it?"

Answer, measured here (2D AB, BGK, 40x20, 60 steps, CPU):

  model          periodic-x (body force)     inlet/outlet-x
  NEE            1e-6 .. 2e-7 (ulp)          2.3e-2 on rho  -> LOAD-BEARING
  REGULARIZED    1.3e-3 on v                 LOAD-BEARING
  NEBB           0.0 (not called; BC writes rho/v itself)
  BOUZIDI        3.3e-4 on v                 LOAD-BEARING

So it stays.  The NEE/inflow row is large because the inlet + periodic-y density
reset now rides inside this kernel (2D, since `eae27461b`); REGULARIZED and
BOUZIDI do not leave every face cell's rho/v consistent with the f they wrote,
so the refresh is their only macro source on those cells.

How it works: `flow.sync_macro_from_f` is monkey-patched to a no-op for the
"without sync" arm — exactly the launches a deletion would remove, no source or
kernel edits (same kernels, no recompiles).  Run it after any BC-kernel change to
re-check the verdict:

    $env:PYTHONPATH = "src"; .venv/Scripts/python.exe scripts/experiments/audit_sync_macro_removal.py
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np
import taichi as ti

NX, NY = 40, 20
DX, DT = 2e-4, 5e-5
NU_PHYS = 3e-5
FX = 1e-4
STEPS = 60


def _run(kind: str, bc_model, skip_sync: bool) -> dict:
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    s = LBM2DSolver(
        NX * DX, NY * DX, 1, DX, DT,
        f"audit_{bc_model.name}_{kind}_{int(skip_sync)}",
        False, False, False, False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.boundary_condition_model = bc_model
    if kind == "periodic":
        s.set_BC(0, BC_FLOW.periodic)
        s.set_BC(1, BC_FLOW.periodic)
        s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    else:
        s.set_BC(0, BC_FLOW.inlet)
        s.set_BC(1, BC_FLOW.outlet)
        s.set_v_BC_value(0, [0.01, 0.0, 0.0])
        s.set_rho_BC_value(0, 1.0)
        s.set_rho_BC_value(1, 1.0)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(NU_PHYS)
    s.init_simulation()
    if skip_sync:
        s.flow.sync_macro_from_f = lambda: None
    for _ in range(STEPS):
        s.step()
    rho = s.rho.to_numpy()[..., 0].copy()
    vv = s.v.to_numpy()[..., 0, :].copy()
    f = np.stack([s.f_comp[q].to_numpy() for q in range(9)])
    digest = hashlib.sha256(np.ascontiguousarray(f, dtype=np.float32).tobytes())
    return {"rho": rho, "v": vv, "f_hash": digest.hexdigest()[:16]}


def main() -> int:
    ti.init(arch=ti.cpu, default_fp=ti.f32, device_memory_fraction=0.5)
    from LBM.util.flag import BC_MODEL

    models = [BC_MODEL.NEE, BC_MODEL.REGULARIZED, BC_MODEL.NEBB, BC_MODEL.BOUZIDI]
    print(f"{'kind':9s} {'model':13s} {'max|drho|':>11s} {'max|dv|':>11s} {'f same':>7s}")
    for kind in ("periodic", "inout"):
        for model in models:
            try:
                base = _run(kind, model, False)
                skip = _run(kind, model, True)
            except Exception as exc:  # noqa: BLE001 - audit script, report and move on
                print(f"{kind:9s} {model.name:13s}  SKIP: {type(exc).__name__}: {exc}")
                continue
            drho = float(np.max(np.abs(base["rho"] - skip["rho"])))
            dv = float(np.max(np.abs(base["v"] - skip["v"])))
            same = base["f_hash"] == skip["f_hash"]
            print(f"{kind:9s} {model.name:13s} {drho:11.3e} {dv:11.3e} {str(same):>7s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
