"""Bitwise A/B for the boundary-limited `sync_macro_from_f`.

Purpose
-------
`sync_macro_from_f` recomputes rho/v from ``f_comp`` after the flow BC kernel.
The BC kernels only ever write ``f_comp`` on the four/six face planes (NEE,
REGULARIZED, BOUZIDI, AA variants all reconstruct at the face cells and the
corner cells that sit on those planes), yet the shipped kernel sweeps the whole
domain — 20 % of a 2D AB step on the RTX 4060 at 1024x512.

The optimisation replaces the full sweep by the face planes.  This script is
the evidence gate: run it on the tree BEFORE the change, keep the JSON, apply
the change, run it again and compare ``hash``.  Identical hashes prove the
removed interior cells were never touched by the BC kernel (the BC tail only
rewrites face populations; recomputing interior macros from the same ``f_comp``
is a no-op).

Fields hashed: ``f_comp[0..8]`` (D2Q9 populations after the step), ``rho``, ``v``.
``F_comp`` is hashed too when present (AB keeps it as the pre-BC copy).

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/sync_macro_boundary_bitwise_ab.py \
        --config configs/jet_2d_line_2mm_slot_15mm_chan.yaml --steps 100 \
        --out tests/docs/experiments/sync_macro_boundary_bitwise_ab_<tag>.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")


def _hash_arrays(arrays):
    h = hashlib.sha256()
    for name, arr in arrays:
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
        h.update(name.encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _collect(lb):
    """Return the hashed field list for the current streaming format."""
    arrays = []
    if hasattr(lb, "f_comp"):
        for s, field in enumerate(lb.f_comp):
            arrays.append((f"f_comp{s}", field.to_numpy()))
    if hasattr(lb, "F_comp"):
        for s, field in enumerate(lb.F_comp):
            arrays.append((f"F_comp{s}", field.to_numpy()))
    arrays.append(("rho", lb.rho.to_numpy()))
    arrays.append(("v", lb.v.to_numpy()))
    return arrays


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--arch", default="cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner

    cfg = load_config(args.config)
    cfg["basic"]["arch"] = args.arch
    logger = logging.getLogger("bitwise_ab")
    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()

    for _ in range(args.steps):
        lb.step()

    arrays = _collect(lb)
    rho = lb.rho.to_numpy()
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    report = {
        "kind": "sync_macro_boundary_bitwise_ab",
        "tag": args.tag,
        "config": args.config,
        "arch_requested": args.arch,
        "steps": args.steps,
        "grid": {"nx": int(lb.nx), "ny": int(lb.ny), "nz": int(getattr(lb, "nz", 1))},
        "fields": len(arrays),
        "hash": _hash_arrays(arrays),
        "rho_dev_max": float(np.max(np.abs(rho - 1.0))),
        "v_abs_max": float(np.max(np.abs(v))),
        "finite": bool(np.all(np.isfinite(rho)) and np.all(np.isfinite(v))),
        "note": (
            "Hash covers every f_comp/F_comp population plus rho and v after the "
            "step. Compare before/after the boundary-limited sync_macro_from_f "
            "change: equal hash == the interior sweep was a no-op."
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
