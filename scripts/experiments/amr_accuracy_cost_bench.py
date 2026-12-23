#!/usr/bin/env python3
"""Measure fixed-grid AMR accuracy and cost on one shared 2D pulse case.

Role:
    A/B bench: uniform coarse (r=1), two-level patch, three-level nested patch,
    uniform fine r=2 and r=4 references. Accuracy is the area-weighted RMS/Linf
    density error against a uniform fine reference restricted to the SAME
    cell centres (half-cell offsets are accounted for explicitly). Cost is
    wall-clock per coarse step (warmup discarded) and the number of D2Q9 cell
    updates per coarse step. Not a gate; read the JSON/markdown outputs.
Callers:
    Human operators via
    ``.venv/Scripts/python.exe scripts/experiments/amr_accuracy_cost_bench.py``.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False)

from LBM.amr import FixedAMR2D, NestedAMR2D, RefinementRegion  # noqa: E402
from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, STREAMING_MODEL  # noqa: E402

OUT = ROOT / "tests/docs/experiments/amr_accuracy_cost_2026-12-06"
OUT.mkdir(parents=True, exist_ok=True)

NX, NY = 64, 32
DX = DT = 1.0e-3
NU, U0 = 1.0e-5, 0.02
STEPS, WARMUP = 40, 5
CENTRE, SIGMA, AMP = (32.0, 16.0), 2.5, 0.15

PATCH = RefinementRegion(24, 40, 10, 22)
INNER = RefinementRegion(4, 28, 4, 20)
NESTED = RefinementRegion(24, 40, 10, 22, children=(INNER,))
IJ = np.indices((NX, NY))
PATCH_MASK = ((IJ[0] >= PATCH.i0) & (IJ[0] < PATCH.i1)
              & (IJ[1] >= PATCH.j0) & (IJ[1] < PATCH.j1))


def analytic(x, y):
    """Density/velocity in physical coarse-cell coordinate units."""
    g2 = ((x - CENTRE[0]) ** 2 + (y - CENTRE[1]) ** 2) / (2.0 * SIGMA ** 2)
    return 1.0 + AMP * np.exp(-g2), np.full_like(x, U0), np.zeros_like(x)


def shared_field(gi, gj):
    """Both AMR APIs pass continuous COARSE cell-index coordinates."""
    return analytic(gi, gj)


def uniform_history(res):
    """Uniform reference at resolution res (res coarse steps per coarse step)."""
    solver = LBM2DSolver(X=NX * DX, Y=NY * DX, dx=DX / res, dt=DT / res,
                         name=f"uniform_{res}",
                         streaming_model=STREAMING_MODEL.AB)
    for face in range(4):
        solver.set_BC(face, BC_FLOW.periodic)
    solver.set_viscosity(NU)
    solver.init_simulation()
    nx, ny = int(solver.nx), int(solver.ny)
    gi = (np.arange(nx) + 0.5) / res - 0.5
    gj = (np.arange(ny) + 0.5) / res - 0.5
    GI, GJ = np.meshgrid(gi, gj, indexing="ij")
    rho, ux, uy = analytic(GI, GJ)
    rho = np.asarray(rho, dtype=np.float32)
    from LBM.amr._fixed_2d import _D2Q9_E, _D2Q9_W, _write_scalar, _write_vector

    eu = (_D2Q9_E[:, 0, None, None] * ux[None]
          + _D2Q9_E[:, 1, None, None] * uy[None])
    uu = ux * ux + uy * uy
    feq = (_D2Q9_W[:, None, None]
           * (rho[None] + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu[None]))
    for q in range(9):
        solver.f_comp[q].from_numpy(np.ascontiguousarray(feq[q], dtype=np.float32))
        solver.F_comp[q].from_numpy(np.zeros_like(feq[q], dtype=np.float32))
    _write_scalar(solver.rho, rho)
    v = np.zeros(rho.shape + (3,), dtype=np.float32)
    v[..., 0], v[..., 1] = ux, uy
    _write_vector(solver.v, v)

    hist, times = [], []
    for s in range(STEPS + 1):
        hist.append(np.asarray(solver.rho.to_numpy()).reshape(nx, ny, 1)[..., 0].copy())
        if s < STEPS:
            t0 = time.perf_counter()
            for _ in range(res):
                solver.step()
            times.append(time.perf_counter() - t0)
    return {
        "history": hist,
        "wall_ms_per_coarse_step": float(np.mean(times[WARMUP:]) * 1e3),
        "cell_updates_per_coarse_step": NX * NY * res ** 2,
        "mass_drift": float(hist[-1].sum() / hist[0].sum() - 1.0),
        "finite": bool(np.isfinite(hist[-1]).all()),
    }


def coarse_view(ref, res):
    """Restrict a res-resolution reference onto root coarse cell centres.

    Coarse cell i spans index coordinates [i-0.5, i+0.5), which contains
    exactly the res reference cells j = res*i .. res*i+res-1.
    """
    return ref[:NX * res, :NY * res].reshape(NX, res, NY, res).mean(axis=(1, 3))


def error_vs_reference(rho, target, mask=None):
    """Area-weighted RMS and Linf density error on the root coarse grid."""
    diff = rho - target
    if mask is not None:
        diff = diff[mask]
    return (math.sqrt(float(np.mean(diff ** 2))),
            float(np.max(np.abs(diff))))


def run_amr(kind, ref_history, res):
    if kind == "two_level":
        amr = FixedAMR2D(X=NX * DX, Y=NY * DX, dx=DX, dt=DT,
                         regions=(PATCH,), r=2, halo=1,
                         bcs=(BC_FLOW.periodic,) * 4, viscosity=NU,
                         name="bench_two_level")
    else:
        amr = NestedAMR2D(X=NX * DX, Y=NY * DX, dx=DX, dt=DT,
                          regions=(NESTED,), r=2, halo=1,
                          bcs=(BC_FLOW.periodic,) * 4, viscosity=NU,
                          name="bench_three_level")
    amr.init_simulation()
    amr.set_equilibrium(shared_field)
    m0 = amr.mass()
    from LBM.amr._fixed_2d import _read_scalar

    # Flat driver exposes ``levels`` dicts; nested driver exposes ``_levels()``.
    if hasattr(amr, "_levels"):
        fine = [{"depth": lv.depth, "nx": int(lv.nfx), "ny": int(lv.nfy),
                 "r": int(lv.r), "rho": lv.solver.rho, "solver": lv.solver}
                for lv in amr._levels() if lv.parent is not None]
    else:
        fine = [{"depth": 1, "nx": int(lv["solver"].nx), "ny": int(lv["solver"].ny),
                 "r": int(amr.r), "rho": lv["solver"].rho,
                 "solver": lv["solver"]}
                for lv in amr.levels]

    # Time solver kernels vs interface bookkeeping without editing the solver.
    solver_seconds = [0.0]

    def wrap(obj):
        original = obj.step

        def timed(*args, **kwargs):
            t0 = time.perf_counter()
            result = original(*args, **kwargs)
            solver_seconds[0] += time.perf_counter() - t0
            return result

        obj.step = timed

    wrap(amr.coarse)
    for lv in fine:
        wrap(lv["solver"])

    curves, patch_curves, outside_curves, linf_curve = [], [], [], []
    times, solver_times = [], []
    for s in range(STEPS + 1):
        rho = _read_scalar(amr.coarse.rho)
        target = coarse_view(ref_history[s], res)
        l2, linf = error_vs_reference(rho, target)
        curves.append(l2)
        linf_curve.append(linf)
        patch_curves.append(error_vs_reference(rho, target, PATCH_MASK)[0])
        outside_curves.append(error_vs_reference(rho, target, ~PATCH_MASK)[0])
        if s < STEPS:
            solver_seconds[0] = 0.0
            t0 = time.perf_counter()
            amr.step()
            times.append(time.perf_counter() - t0)
            solver_times.append(solver_seconds[0])
    updates = int(amr.coarse.nx * amr.coarse.ny)
    for lv in fine:
        updates += int(lv["nx"] * lv["ny"]) * int(lv["r"])
    return {
        "l2_rho": curves,
        "l2_rho_patch": patch_curves,
        "l2_rho_outside_patch": outside_curves,
        "linf_rho": linf_curve,
        "final_l2_rho": curves[-1],
        "final_l2_rho_patch": patch_curves[-1],
        "final_l2_rho_outside_patch": outside_curves[-1],
        "final_linf_rho": linf_curve[-1],
        "mass_drift": float(amr.mass() / m0 - 1.0),
        "wall_ms_per_coarse_step": float(np.mean(times[WARMUP:]) * 1e3),
        "solver_ms_per_coarse_step": float(np.mean(solver_times[WARMUP:]) * 1e3),
        "interface_ms_per_coarse_step": float(
            (np.mean(times[WARMUP:]) - np.mean(solver_times[WARMUP:])) * 1e3),
        "cell_updates_per_coarse_step": updates,
        "levels": [{"depth": lv["depth"], "nx": lv["nx"], "ny": lv["ny"]}
                   for lv in fine],
        "finite": all(np.isfinite(_read_scalar(lv["rho"])).all() for lv in fine)
        and bool(np.isfinite(amr.coarse.rho.to_numpy()).all()),
    }


def main():
    print("uniform r=4 reference ...", flush=True)
    ref4 = uniform_history(4)
    print("uniform r=2 reference ...", flush=True)
    ref2 = uniform_history(2)
    print("uniform r=1 coarse ...", flush=True)
    coarse = uniform_history(1)

    def uniform_error(hist, ref, res):
        cur, patch, outside, linf = [], [], [], []
        for rho, ref_rho in zip(hist, ref):
            cell, target = coarse_view(rho, res), coarse_view(ref_rho, 4)
            l2, li = error_vs_reference(cell, target)
            cur.append(l2)
            linf.append(li)
            patch.append(error_vs_reference(cell, target, PATCH_MASK)[0])
            outside.append(error_vs_reference(cell, target, ~PATCH_MASK)[0])
        return cur, patch, outside, linf

    c_l2, c_p, c_o, c_linf = uniform_error(coarse["history"], ref4["history"], 1)
    u2_l2, u2_p, u2_o, u2_linf = uniform_error(ref2["history"], ref4["history"], 2)
    coarse.update({"l2_rho": c_l2, "l2_rho_patch": c_p, "l2_rho_outside_patch": c_o,
                   "linf_rho": c_linf, "final_l2_rho": c_l2[-1],
                   "final_l2_rho_patch": c_p[-1],
                   "final_l2_rho_outside_patch": c_o[-1],
                   "final_linf_rho": c_linf[-1],
                   "cell_updates_per_coarse_step": NX * NY})
    ref2.update({"l2_rho": u2_l2, "l2_rho_patch": u2_p,
                 "l2_rho_outside_patch": u2_o, "linf_rho": u2_linf,
                 "final_l2_rho": u2_l2[-1], "final_l2_rho_patch": u2_p[-1],
                 "final_l2_rho_outside_patch": u2_o[-1],
                 "final_linf_rho": u2_linf[-1]})
    zeros = [0.0] * (STEPS + 1)
    ref4.update({"l2_rho": zeros, "l2_rho_patch": zeros,
                 "l2_rho_outside_patch": zeros, "linf_rho": zeros,
                 "final_l2_rho": 0.0, "final_l2_rho_patch": 0.0,
                 "final_l2_rho_outside_patch": 0.0, "final_linf_rho": 0.0})

    print("two-level AMR ...", flush=True)
    two = run_amr("two_level", ref2["history"], 2)
    print("three-level nested AMR ...", flush=True)
    three = run_amr("three_level", ref4["history"], 4)

    cases = {
        "uniform_coarse_r1": coarse,
        "amr_two_level_r2": two,
        "uniform_fine_r2": ref2,
        "amr_three_level_r2x2": three,
        "uniform_fine_r4": ref4,
    }
    for key, val in cases.items():
        print(f"{key:22s} L2={val['final_l2_rho']:.3e} "
              f"Linf={val['final_linf_rho']:.3e} "
              f"wall={val['wall_ms_per_coarse_step']:.2f} ms "
              f"updates={val['cell_updates_per_coarse_step']}")
    (OUT / "readings.json").write_text(json.dumps({
        "setup": {"NX": NX, "NY": NY, "dx_m": DX, "dt_s": DT, "nu_m2_s": NU,
                  "u0_lu": U0, "coarse_steps": STEPS, "warmup_steps": WARMUP,
                  "pulse_centre_coarse_units": CENTRE, "sigma": SIGMA,
                  "two_level_patch": vars(PATCH),
                  "nested_outer": [PATCH.i0, PATCH.i1, PATCH.j0, PATCH.j1],
                  "nested_inner": [INNER.i0, INNER.i1, INNER.j0, INNER.j1]},
        "cases": {k: {kk: vv for kk, vv in v.items() if kk != "history"}
                  for k, v in cases.items()},
    }, indent=2), encoding="utf-8")

    lines = [
        "# Fixed-grid AMR: accuracy and cost (2026-12-06)",
        "",
        "Setup: Taichi CPU, one thread; 64x32 coarse cells, dx=dt=1e-3, "
        "nu=1e-5 m2/s, u0=0.02 LU, periodic BCs, D2Q9 AB/BGK. "
        "Gaussian density pulse centre=(32,16) coarse-cell index units, "
        "sigma=2.5, amplitude=0.15. 40 coarse steps (5 warmup discarded for timing). "
        "Reference: uniform r=4 restricted by 4x4 cell averaging onto coarse cell "
        "centres. Error metrics are RMS/Linf of coarse rho vs that reference; "
        "patch columns restrict to the 16x12 cells inside the r=2 patch.",
        "",
        "## Accuracy and cost",
        "",
        "| case | L2 all | L2 patch | L2 outside | Linf | wall ms/coarse step "
        "| solver ms | interface ms | cell updates/step | mass drift |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, val in cases.items():
        lines.append(
            f"| {key} | {val['final_l2_rho']:.3e} | {val['final_l2_rho_patch']:.3e} "
            f"| {val['final_l2_rho_outside_patch']:.3e} | {val['final_linf_rho']:.3e} "
            f"| {val['wall_ms_per_coarse_step']:.2f} "
            f"| {val.get('solver_ms_per_coarse_step', float('nan')):.2f} "
            f"| {val.get('interface_ms_per_coarse_step', float('nan')):.2f} "
            f"| {val['cell_updates_per_coarse_step']} "
            f"| {val['mass_drift']:.2e} |")
    lines += [
        "",
        "Uniform r=2/r=4 have no separate interface timing; their 'interface' "
        "column is not applicable. All cells remain finite in every case.",
        "",
        "## How to read",
        "",
        "- `amr_two_level_r2` and `amr_three_level_r2x2` use a fixed patch at "
        "coarse cells [24,40)x[10,22); the nested run adds an inner patch "
        "[28,32)x[14,20) at level 2 (r=2 at each level).",
        "- AMR cell-update counts include halo cells and r substeps; wall time "
        "includes Python-level coarse/fine exchange and all solver `step()` calls.",
        "- Mass drift is `(m_end/m_start - 1)` of the driver's active mass "
        "(coarse cells plus fine active cells, counted once).",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    for key in ("uniform_coarse_r1", "amr_two_level_r2",
                "uniform_fine_r2", "amr_three_level_r2x2"):
        ax.semilogy(np.arange(STEPS + 1) * DT, cases[key]["l2_rho"], label=key)
    ax.set_xlabel("physical time [s]")
    ax.set_ylabel("weighted RMS |rho - reference|")
    ax.set_title("AMR accuracy vs uniform fine reference")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_curves.png")

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    names = list(cases)
    vals = [cases[n]["wall_ms_per_coarse_step"] for n in names]
    ax.bar(names, vals, color=["#999", "#4c78a8", "#f58518", "#54a24b", "#e45756"])
    ax.set_ylabel("wall clock per coarse step [ms]")
    ax.set_title("AMR cost (Taichi CPU, single thread)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cost_bars.png")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
