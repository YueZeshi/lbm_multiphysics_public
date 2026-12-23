"""Bitwise two-tree A/B probe for the step-path optimisations.

Runs a fixed config for N steps and prints a SHA-256 over the macro + scalar
fields.  Run it once on the patched tree and once on the pristine tree (e.g.
`git stash push -- src/` ... `git stash pop`); equal digests prove the change is
numerically inert, different digests prove it is not.

The digest covers the fields the optimisations can possibly touch:
  rho, v            -- flow macro (the 2D inlet reset and the ax t-guard)
  TF_S / TS_S       -- temperature
  sp_S (ax) / sp.S  -- species
A "both sides computed nothing" run is therefore not silently equal: if the
fixture is dead (no scalars, no flow) the digest still reflects rho/v.

Usage:
    .venv/Scripts/python.exe scripts/bench/bitwise_two_tree_probe.py --format 2d --bc-set inlet_periodic --steps 500
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)

from LBM.config._case_factory import build_case  # noqa: E402

_AX_BC = {"left": "symmetric", "right": "wall", "up": "periodic", "down": "periodic"}
_2D_BC = {"left": "periodic", "right": "periodic", "down": "wall", "up": "wall"}
_2D_BC_INLET = {"left": "inlet", "right": "outlet", "down": "periodic", "up": "periodic"}
_3D_BC = {"left": "periodic", "right": "periodic", "down": "wall", "up": "wall",
          "forward": "wall", "back": "wall"}


def make_config(a):
    common = dict(dx=a.dx, dt=a.dt, viscosity=a.nu, arch="cpu",
                  temperature=a.thermal, chemistry=a.chem, streaming=a.streaming)
    if a.format == "2d":
        bc = _2D_BC_INLET if a.bc_set == "inlet_periodic" else _2D_BC
        cfg = build_case(dim=2, nx=a.nx, ny=a.ny, name="bw2d", bc=bc,
                         body_force=[a.force, 0.0, 0.0],
                         inlet_velocity=[0.01, 0.0, 0.0], **common)
    elif a.format == "ax":
        cfg = build_case(dim=2, axisym=True, nx=a.nx, ny=a.ny, name="bwax",
                         bc=_AX_BC, body_force=[a.force, 0.0, 0.0], **common)
    else:
        cfg = build_case(dim=3, nx=a.nx, ny=a.ny, nz=a.nz, name="bw3d",
                         bc=_3D_BC, body_force=[a.force, 0.0, 0.0], **common)
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    cfg["outputControl"]["log"]["interval"] = 1e9
    return cfg


def _feed(h, label, arr):
    a = np.ascontiguousarray(np.asarray(arr))
    h.update(label.encode())
    h.update(str(a.shape).encode())
    h.update(str(a.dtype).encode())
    h.update(a.tobytes())
    n_nan = int(np.count_nonzero(~np.isfinite(a)))
    print(f"BITWISE   {label:24s} shape={a.shape} sum={float(np.nansum(a)):.10e} "
          f"nonfinite={n_nan}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True, choices=["2d", "3d", "ax"])
    ap.add_argument("--bc-set", default="closed", choices=["closed", "inlet_periodic"])
    ap.add_argument("--nx", type=int, default=64)
    ap.add_argument("--ny", type=int, default=32)
    ap.add_argument("--nz", type=int, default=32)
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=1e-4)
    ap.add_argument("--nu", type=float, default=1e-5)
    # Weak driving: a body force in a fully periodic channel accelerates without
    # bound, and 1e-6 crosses the weakly-compressible limit inside 400 steps
    # (measured: |v|max 8.4e-2 at 200 steps, NaN by 400).  A NaN digest would
    # still compare equal, so the probe also reports the NaN count explicitly.
    ap.add_argument("--force", type=float, default=1e-8)
    ap.add_argument("--streaming", default="ab", choices=["ab", "aa", "slbm"])
    ap.add_argument("--thermal", action="store_true")
    ap.add_argument("--chem", action="store_true")
    ap.add_argument("--steps", type=int, default=500)
    a = ap.parse_args()

    cfg = make_config(a)
    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("bw")
    logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    runner.mode = "verify"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    for _ in range(a.steps):
        lb.step()
    import taichi as ti
    ti.sync()

    h = hashlib.sha256()
    for name in ("rho", "v", "TF_S", "TS_S"):
        fld = getattr(lb, name, None)
        if fld is not None:
            _feed(h, name, fld.to_numpy())
    sp_list = getattr(lb, "sp_S", None)
    if isinstance(sp_list, (list, tuple)) and sp_list:
        for k, fld in enumerate(sp_list):
            _feed(h, f"sp_S[{k}]", fld.to_numpy())
    else:
        species = getattr(lb, "species", None) or getattr(lb, "sp", None)
        if species:
            for k, sp in enumerate(species):
                _feed(h, f"sp[{k}]", sp.S.to_numpy())
    print(f"BITWISE format={a.format} bc={a.bc_set} stream={a.streaming} "
          f"steps={a.steps} T={a.thermal} C={a.chem}")
    print(f"BITWISE DIGEST = {h.hexdigest()}")


if __name__ == "__main__":
    main()
