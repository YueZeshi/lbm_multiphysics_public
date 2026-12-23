#!/usr/bin/env python3
"""Compare fixed-AMR patch shapes against a uniform fine-grid reference.

Role:
    Answer whether a line-like (full-height/full-width) refinement rectangle
    creates rectangular-block artefacts, by running local square, vertical
    strip, horizontal strip and two-patch layouts on the same smooth pulse
    and measuring weighted RMS error against a fully refined D2Q9 solution.
Callers:
    Human operators via
    ``.venv/Scripts/python.exe scripts/experiments/amr_patch_shape_study.py``.

This is a numerical behaviour study, not a published benchmark.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False)

from LBM.amr import FixedAMR2D, RefinementRegion  # noqa: E402
from LBM.amr._fixed_2d import (  # noqa: E402
    _D2Q9_E,
    _D2Q9_W,
    _read_scalar,
    _read_vector,
    _write_scalar,
    _write_vector,
)
from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, STREAMING_MODEL  # noqa: E402

OUT = ROOT / "tests/docs/experiments/amr_patch_shape_study_2026-12-06"
OUT.mkdir(parents=True, exist_ok=True)

NX, NY = 64, 32
DX = DT = 1.0e-3
R, HALO = 2, 1
NU = 1.0e-5
U0 = 0.02
STEPS = 60
CENTRE = (32.0, 16.0)
SIGMA, AMP = 4.0, 0.02

MODES = {
    "local_square": ((RefinementRegion(24, 40, 10, 22),), "local square 16x12"),
    "vertical_strip": ((RefinementRegion(24, 40, 1, NY - 1),), "vertical line-like strip"),
    "horizontal_strip": ((RefinementRegion(1, NX - 1, 14, 18),), "horizontal line-like strip"),
    "two_patches": ((RefinementRegion(20, 30, 8, 18),
                     RefinementRegion(38, 48, 14, 24)), "two local patches"),
    "staircase_chain": ((
        RefinementRegion(14, 20, 5, 11),
        RefinementRegion(20, 26, 9, 15),
        RefinementRegion(26, 32, 13, 19),
        RefinementRegion(32, 38, 17, 23),
        RefinementRegion(38, 44, 21, 27),
    ), "five patches tracing a diagonal"),
}


def field(gi, gj):
    g2 = ((gi - CENTRE[0]) ** 2 + (gj - CENTRE[1]) ** 2) / (2.0 * SIGMA ** 2)
    return 1.0 + AMP * np.exp(-g2), np.full_like(gi, U0), np.zeros_like(gi)


def seed(solver, gi, gj):
    """Same analytic D2Q9 seeding as FixedAMR2D.set_equilibrium."""
    rho, ux, uy = field(gi, gj)
    rho = np.broadcast_to(np.asarray(rho, float), gi.shape)
    ux = np.broadcast_to(np.asarray(ux, float), gi.shape)
    uy = np.broadcast_to(np.asarray(uy, float), gi.shape)
    eu = _D2Q9_E[:, 0, None, None] * ux[None] + _D2Q9_E[:, 1, None, None] * uy[None]
    uu = ux * ux + uy * uy
    feq = _D2Q9_W[:, None, None] * (rho[None] + 3 * eu + 4.5 * eu ** 2 - 1.5 * uu[None])
    for q in range(9):
        solver.f_comp[q].from_numpy(np.ascontiguousarray(feq[q], dtype=np.float32))
        solver.F_comp[q].from_numpy(np.zeros(feq[q].shape, dtype=np.float32))
    _write_scalar(solver.rho, rho)
    v = np.zeros(rho.shape + (3,), dtype=np.float32)
    v[..., 0] = ux
    v[..., 1] = uy
    _write_vector(solver.v, v)


def reference():
    solver = LBM2DSolver(X=NX * DX, Y=NY * DX, dx=DX / R, dt=DT / R,
                         name="uniform_fine_ref",
                         streaming_model=STREAMING_MODEL.AB)
    for face in range(4):
        solver.set_BC(face, BC_FLOW.periodic)
    solver.set_viscosity(NU)
    solver.init_simulation()
    jj, kk = np.meshgrid(np.arange(NX * R), np.arange(NY * R), indexing="ij")
    seed(solver, 0.5 * jj - 0.25, 0.5 * kk - 0.25)
    rho0, v0 = _read_scalar(solver.rho), _read_vector(solver.v)
    rho_hist, ux_hist = [], []
    for s in range(STEPS + 1):
        rho_hist.append(_read_scalar(solver.rho).copy())
        ux_hist.append(_read_vector(solver.v)[..., 0].copy())
        if s < STEPS:
            for _ in range(R):
                solver.step()
    return rho_hist, ux_hist, rho0, v0


def coarse_view(ref_rho, ref_ux):
    """Restrict the global fine reference to coarse cell centres (2x2 mean)."""
    rho = ref_rho[:NX * R, :NY * R].reshape(NX, R, NY, R).mean(axis=(1, 3))
    ux = ref_ux[:NX * R, :NY * R].reshape(NX, R, NY, R).mean(axis=(1, 3))
    return rho, ux


def run_mode(name, regions, ref_rho, ref_ux):
    amr = FixedAMR2D(X=NX * DX, Y=NY * DX, dx=DX, dt=DT, regions=regions,
                     r=R, halo=HALO, bcs=(BC_FLOW.periodic,) * 4, viscosity=NU,
                     name=f"shape_{name}")
    amr.init_simulation()
    amr.set_equilibrium(field)
    m0 = amr.mass()
    p0 = float(np.sum(_read_vector(amr.coarse.v)[..., 0]) * DX ** 2)
    l2, linf, l2u = [], [], []
    for s in range(STEPS + 1):
        cr, cu = coarse_view(ref_rho[s], ref_ux[s])
        c_rho = _read_scalar(amr.coarse.rho)
        c_ux = _read_vector(amr.coarse.v)[..., 0]
        mask = amr._coarse_active_mask()
        num = np.sum((c_rho[mask] - cr[mask]) ** 2) * DX ** 2
        den = np.sum(mask) * DX ** 2
        num_u = np.sum((c_ux[mask] - cu[mask]) ** 2) * DX ** 2
        mx = float(np.max(np.abs(c_rho[mask] - cr[mask])))
        for lv in amr.levels:
            reg = lv["region"]
            h = amr.halo
            an_x, an_y = lv["active_nx"], lv["active_ny"]
            start_i, start_j = 2 * reg.i0, 2 * reg.j0
            f_rho = _read_scalar(lv["solver"].rho)[h:h + an_x, h:h + an_y]
            f_ux = _read_vector(lv["solver"].v)[h:h + an_x, h:h + an_y, 0]
            rr = ref_rho[s][start_i:start_i + an_x, start_j:start_j + an_y]
            ru = ref_ux[s][start_i:start_i + an_x, start_j:start_j + an_y]
            num += np.sum((f_rho - rr) ** 2) * (DX / R) ** 2
            num_u += np.sum((f_ux - ru) ** 2) * (DX / R) ** 2
            den += an_x * an_y * (DX / R) ** 2
            mx = max(mx, float(np.max(np.abs(f_rho - rr))))
        l2.append(float(np.sqrt(num / den)))
        linf.append(mx)
        l2u.append(float(np.sqrt(num_u / den)))
        if s < STEPS:
            amr.step(1)
    p1 = float(np.sum(_read_vector(amr.coarse.v)[..., 0]) * DX ** 2)
    return {
        "mode": name,
        "regions": [vars(g) for g in regions],
        "l2_rho": l2,
        "linf_rho": linf,
        "l2_ux": l2u,
        "final_l2_rho": l2[-1],
        "final_linf_rho": linf[-1],
        "final_l2_ux": l2u[-1],
        "mass_drift": float(amr.mass() / m0 - 1.0),
        "coarse_x_momentum_drift": float(p1 / p0 - 1.0),
        "finite": bool(np.isfinite(_read_scalar(amr.coarse.rho)).all()),
    }


def main():
    print("running uniform fine reference ...", flush=True)
    ref_rho, ref_ux, _, _ = reference()
    results = {}
    for name, (regions, label) in MODES.items():
        print(f"running {name} ...", flush=True)
        result = run_mode(name, regions, ref_rho, ref_ux)
        result["label"] = label
        results[name] = result
        print(f"  final L2(rho)={result['final_l2_rho']:.3e} "
              f"Linf={result['final_linf_rho']:.3e} mass={result['mass_drift']:+.2e}")
    serial = dict(results)
    with open(OUT / "readings.json", "w", encoding="utf-8") as fh:
        json.dump(serial, fh, indent=2)

    fig, axes = plt.subplots(1, len(MODES), figsize=(16, 3.6), dpi=150)
    for ax, (name, result) in zip(axes, results.items()):
        ax.imshow(np.ones((NY, NX)), origin="lower", cmap="Greys", vmin=0, vmax=2)
        for reg in MODES[name][0]:
            ax.add_patch(plt.Rectangle((reg.i0 - 0.5, reg.j0 - 0.5),
                                       reg.i1 - reg.i0, reg.j1 - reg.j0,
                                       fill=False, edgecolor="#d62728", lw=1.8))
        ax.set_title(result["label"], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Fixed refinement layouts (red = r=2 patch)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "patch_shapes.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for name, result in results.items():
        ax.semilogy(np.arange(STEPS + 1) * DT, result["l2_rho"], label=result["label"])
    ax.set_xlabel("physical time [s]")
    ax.set_ylabel("weighted RMS |rho - rho_ref|")
    ax.set_title("AMR patch shapes vs uniform fine grid")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "error_curves.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
