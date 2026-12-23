"""probe_shell_energy_book.py — per-cell band-area / solid-volume ratio on the shell.

Role:
    Static probe (no time stepping): after ``init_simulation``, walk the mixed cells
    (``0 < solid < 1``) and record ``A_i`` (the band-radiation area the cell carries,
    ``radiation_surface * V / dx``), ``V_s,i = solid_i * V_i`` and the ratio
    ``A_i / V_s,i``.  A cell's first-step heating under the band book is
    ``dT_i ~= P_i dt / (rho_s c_s V_s,i)`` with ``P_i ~= G eps sigma (Tamb^4 - T_i^4) A_i``,
    so at uniform ``T`` the cell-to-cell spread of ``dT`` is exactly the spread of
    ``A_i / V_s,i``.  A long tail (cut cells carrying a full facet area but a tiny
    solid volume) is the "surface cell reads hot" artifact documented in the park6
    campaign README (§7.9, §2296); this probe measures its size per format.

Callers:
    park6 3D-vs-ax parity work, README §8.12.  Motivation: every integrated book is
    bit-identical between formats (probe_exchange_book.py: sum h*A*V = 1.7160 W/K,
    sum c_s*V = 9.7300 J/K, band gain/area equal), so the remaining +15 K at 30 s
    can only come from how those totals are DISTRIBUTED over cells.

Usage:
    python scripts/experiments/probe_shell_energy_book.py --config <cfg> [--arch cpu]

    One format per process (CONTRIBUTING.md R60).
"""

import argparse
import logging
import os
import sys

os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402
from ruamel.yaml import YAML  # noqa: E402

SLOTS = 4


def _percentiles(values: np.ndarray) -> str:
    if values.size == 0:
        return "no mixed cells"
    q = np.percentile(values, [0.0, 50.0, 90.0, 99.0, 100.0])
    return (f"min {q[0]:.4e}  p50 {q[1]:.4e}  p90 {q[2]:.4e}  p99 {q[3]:.4e}  "
            f"max {q[4]:.4e}  max/p50 {q[4] / q[1] if q[1] > 0 else float('inf'):.2f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--arch", default="cpu")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = args.arch

    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("probe_shell")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.WARNING)

    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    is_ax = "LBM_ax" in type(lb).__module__
    shape = (lb.nr, lb.nz) if is_ax else (lb.nx, lb.ny, lb.nz)
    ratio = ti.field(ti.f64, shape=shape)
    area = ti.field(ti.f64, shape=shape)
    vol_s = ti.field(ti.f64, shape=shape)
    totals = ti.field(ti.f64, shape=SLOTS)

    if is_ax:
        @ti.kernel
        def probe(lb: ti.template()):
            for i, j in ti.ndrange(lb.nr, lb.nz):
                ratio[i, j] = 0.0
                area[i, j] = 0.0
                vol_s[i, j] = 0.0
                if lb.solid[i, j] > 0.0 and lb.solid[i, j] < 1.0:
                    r = (i + 0.5) * lb.dx
                    vol = 2.0 * 3.141592653589793 * r * lb.dx * lb.dx
                    a = lb.TS_radiation_surface[i, j] * vol / lb.dx
                    vs = lb.solid[i, j] * vol
                    area[i, j] = a
                    vol_s[i, j] = vs
                    ratio[i, j] = a / ti.max(vs, 1e-30)
                    ti.atomic_add(totals[0], a)
                    ti.atomic_add(totals[1], vs)
                    ti.atomic_add(totals[2], 1.0)
    else:
        @ti.kernel
        def probe(lb: ti.template()):
            for i, j, k in ti.ndrange(lb.nx, lb.ny, lb.nz):
                idx = ti.Vector([i, j, k])
                ratio[idx] = 0.0
                area[idx] = 0.0
                vol_s[idx] = 0.0
                if lb.solid[idx] > 0.0 and lb.solid[idx] < 1.0:
                    vol = lb.dx * lb.dx * lb.dx
                    a = lb.TS.radiation_surface[idx] * vol / lb.dx
                    vs = lb.solid[idx] * vol
                    area[idx] = a
                    vol_s[idx] = vs
                    ratio[idx] = a / ti.max(vs, 1e-30)
                    ti.atomic_add(totals[0], a)
                    ti.atomic_add(totals[1], vs)
                    ti.atomic_add(totals[2], 1.0)

    probe(lb)
    tot = totals.to_numpy()
    rat = ratio.to_numpy().ravel()
    ar = area.to_numpy().ravel()
    vs = vol_s.to_numpy().ravel()
    mask = vs > 0.0
    rat, ar, vs = rat[mask], ar[mask], vs[mask]

    print(f"# {args.config}")
    print(f"# {type(lb).__name__}  dx={lb.dx:g} dt={lb.dt:g}  grid={shape}")
    print("| quantity | value |")
    print("|---|---|")
    print(f"| mixed cells | {tot[2]:.0f} |")
    print(f"| sum band area A [m2] | {tot[0]:.6e} |")
    print(f"| sum solid volume V_s [m3] | {tot[1]:.6e} |")
    print(f"| sum A / sum V_s [1/m] | {tot[0] / tot[1] if tot[1] > 0 else float('nan'):.4e} |")
    # area-weighted ratio: the dT each unit of area actually produces
    if ar.sum() > 0.0:
        w = ar / ar.sum()
        print(f"| area-weighted mean A/V_s [1/m] | {(w * rat).sum():.4e} |")
        print(f"| area-weighted p50 of A/V_s [1/m] | "
              f"{np.percentile(np.repeat(rat, np.maximum(1, (w * 1000).astype(int))), 50):.4e} |")
    print(f"| per-cell A/V_s percentiles [1/m] | {_percentiles(rat)} |")
    print(f"| cells with A/V_s > 3x p50 | {int((rat > 3.0 * np.percentile(rat, 50)).sum())} "
          f"({100.0 * (rat > 3.0 * np.percentile(rat, 50)).mean():.1f} % of mixed cells, "
          f"{100.0 * ar[rat > 3.0 * np.percentile(rat, 50)].sum() / max(ar.sum(), 1e-30):.1f} % of area) |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
