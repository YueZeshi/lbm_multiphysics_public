"""Temporary probe: find which field goes NaN first in the 3D park6 twin.

Role: reproduce the temperature/solid NaN seen in the T879 100 s leg
      (``TS_center_point.csv`` / ``TF_center_point.csv`` = nan at t=10 s) and
      report, per field, the NaN count, range and first NaN index every N steps.

Callers: manual (experiment ``tests/docs/experiments/park6_3d_2026-11-01``).

Usage::

    python scripts/experiments/_park6_3d_nan_probe.py -c configs/park6_3d_2026-11-01/T633_park6_3d.yaml --arch cuda --steps 8000 --every 500
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


from LBM.config import load_config  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402


def report(lb, step: int, with_idx: bool = False) -> None:
    parts = []
    for name, arr in (
        ("v", lb.v.to_numpy()),
        ("rho", lb.rho.to_numpy()),
        ("drho", lb.drho.to_numpy()),
        ("TF.S", lb.TF.S.to_numpy()),
        ("TS.S", lb.TS.S.to_numpy()),
        ("rhos", lb.rhos.to_numpy()),
        ("solid", lb.solid.to_numpy()),
    ):
        bad = int(np.isnan(arr).sum())
        finite = arr[np.isfinite(arr)]
        lo = float(finite.min()) if finite.size else float("nan")
        hi = float(finite.max()) if finite.size else float("nan")
        tag = f"{name}:nan={bad},[{lo:.4g},{hi:.4g}]"
        if with_idx and finite.size:
            flat_lo = np.nanargmin(np.where(np.isfinite(arr), arr, np.nan)) if arr.ndim else 0
            flat_hi = np.nanargmax(np.where(np.isfinite(arr), arr, np.nan)) if arr.ndim else 0
            if arr.ndim:
                tag += (
                    f" imin={tuple(int(i) for i in np.unravel_index(flat_lo, arr.shape))}"
                    f" imax={tuple(int(i) for i in np.unravel_index(flat_hi, arr.shape))}"
                )
        if bad:
            idx = np.argwhere(np.isnan(arr))[0]
            tag += f"@nan{tuple(int(i) for i in idx)}"
        parts.append(tag)
    print(f"step={step:6d} t={lb.t[None]:8.2f}s  " + "  ".join(parts), flush=True)


def report_worst_rho(lb, k: int = 5) -> None:
    """Print the k cells with the smallest rho plus the per-cell state that explains it."""
    rho = lb.rho.to_numpy()
    solid = lb.solid.to_numpy()
    wall = lb.wall_mask.to_numpy()
    rhos = lb.rhos.to_numpy()
    drho = lb.drho.to_numpy()
    v = lb.v.to_numpy()
    ex_s = getattr(lb.TS, "exchangeSurface", None)
    ex_c = getattr(lb.TS, "exchangeCoef", None)
    ex_s = ex_s.to_numpy() if ex_s is not None else None
    ex_c = ex_c.to_numpy() if ex_c is not None else None
    flat = np.argsort(rho, axis=None)[:k]
    print(f"  worst-rho cells (k={k}):", flush=True)
    for f in flat:
        i = np.unravel_index(int(f), rho.shape)
        line = (
            f"    ({i[0]},{i[1]},{i[2]}) rho={rho[i]:.6f} solid={solid[i]:.4f} "
            f"wall={wall[i]:.3f} rhos={rhos[i]:.4g} drho={drho[i]:.3e} "
            f"v=({v[i][0]:.2e},{v[i][1]:.2e},{v[i][2]:.2e})"
        )
        if ex_s is not None:
            line += f" exS={ex_s[i]:.3g}"
        if ex_c is not None:
            line += f" exC={ex_c[i]:.3g}"
        print(line, flush=True)


def report_points(lb, step: int, pts) -> None:
    """Print physical TF/TS/wood at explicit cell indices (mm convention: (i+0.5)*dx)."""
    if not pts:
        return
    tfs = lb.TF.S.to_numpy()
    tss = lb.TS.S.to_numpy()
    wood = None
    for sp in getattr(lb, "species", []):
        if getattr(sp, "name", "") == "wood":
            wood = sp.S.to_numpy()
    cells = []
    for (x, y, z) in pts:
        tf = lb.TF.v_ref + float(tfs[x, y, z]) * lb.TF.v_scale
        ts = lb.TS.v_ref + float(tss[x, y, z]) * lb.TS.v_scale
        w = float(wood[x, y, z]) if wood is not None else float("nan")
        cells.append(
            f"({x},{y},{z}) TF={tf:7.1f}K TS={ts:7.1f}K wood={w:.4g}"
        )
    print(f"  t={lb.t[None]:8.3f}s  " + " | ".join(cells), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--arch", default="cuda")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--idx", action="store_true", help="also print imin/imax locations")
    ap.add_argument(
        "--points",
        default="",
        help="semicolon list of x,y,z indices to print TF/TS/moisture (mm/cell units: "
        "indices are cells; centres are (i+0.5)*dx)",
    )
    args = ap.parse_args()

    pts = []
    for chunk in filter(None, args.points.split(";")):
        x, y, z = (int(v) for v in chunk.split(","))
        pts.append((x, y, z))

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log = logging.getLogger("nanprobe")

    cfg = load_config(Path(args.config), plain=True)
    cfg["basic"]["arch"] = args.arch
    runner = SimulationRunner(cfg, log)
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()  # production order: solid zones + ICs BEFORE init_simulation
    lb = runner.lb
    lb.init_simulation()
    report(lb, 0, with_idx=args.idx)
    report_points(lb, 0, pts)
    for step in range(1, args.steps + 1):
        lb.step()
        if step % args.every == 0:
            report(lb, step, with_idx=args.idx)
            report_worst_rho(lb)
            report_points(lb, step, pts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
