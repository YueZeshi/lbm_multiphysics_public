"""Dump 3D SLBM flow fields after N steps (visco host-mirror A/B probe).

Role:
    Fixed-seed 3D SLBM run (constant viscosity, BGK, periodic) that dumps
    rho/v so the visco host-mirror change can be compared bit-for-bit between
    two source trees via `visco_mirror_bitwise_ab.py`. Also prints the effective
    nu actually used by the SLBM kernel (liveness: the field must be read).

Callers:
    scripts/experiments/visco_mirror_bitwise_ab.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
# Allow a driver to point the probe at a different source tree (before/after A/B).
import os  # noqa: E402

SRC = os.environ.get("LBM_PROBE_SRC") or str(REPO / "src")
sys.path.insert(0, SRC)

import taichi as ti  # noqa: E402

from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

N = 10
STEPS = 12
SEED = 12345
NU = 1.0e-5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)
    s = LBM3DSolver(float(N), float(N), float(N), 1.0, 1.0,
                    "visco_mirror_probe", isThermal=False, isChemical=False,
                    streaming_model=STREAMING_MODEL.SLBM,
                    collision_model=COLLISION_MODEL.BGK)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_viscosity(NU)
    s.init_python()
    x = np.arange(N, dtype=np.float64)
    rho0 = np.tile((1.0 + 0.02 * np.sin(2.0 * np.pi * x / N))[:, None, None], (1, N, N))
    s.rho.from_numpy(np.ascontiguousarray(rho0))
    s.v.fill([0.0, 0.0, 0.0])
    s.init_kernel()

    for _ in range(STEPS):
        s.step()

    nu_used = float(s.slbm._slbm_nu[None])
    out = {
        "nx": N, "ny": N, "nz": N, "steps": STEPS, "seed": SEED,
        "visco_model": str(s.viscosity_model),
        "nu_requested_lu": NU, "nu_used_lu": nu_used,
        "rho": s.rho.to_numpy().tolist(),
        "v": np.asarray(s.v.to_numpy(), dtype=np.float64).tolist(),
    }
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
