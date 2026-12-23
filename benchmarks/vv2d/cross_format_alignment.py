"""Cross-format alignment benchmark: AB vs AA vs SLBM (× BGK/MRT).

Runs the standard body-force Poiseuille channel (the paper-suite working
point: 40×20, ν_lu=0.0375, fx=1e-4, 10k steps, NEE/Regularized-free plain
walls per format defaults) for every streaming×collision combination and
reports, relative to AB:
  - profile R² vs the node-based analytic parabola
  - u_max amplitude error vs analytic
  - max wall slip
  - per-cell velocity deviation vs AB (the format-to-format delta)

Usage:
    .venv/Scripts/python.exe benchmarks/vv2d/cross_format_alignment.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

NX, NY, DX, DT = 40, 20, 2e-4, 5e-5
NU, FX, STEPS = 3e-5, 1e-4, 10000


def run(stream, col):
    import taichi as ti

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    ti.init(arch=ti.cpu, default_fp=ti.f32)
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA,
          "slbm": STREAMING_MODEL.SLBM}[stream]
    cm = COLLISION_MODEL.MRT if col == "mrt" else COLLISION_MODEL.BGK
    s = LBM2DSolver(
        NX * DX, NY * DX, 1.0, DX, DT, f"xmatch_{stream}_{col}",
        isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=sm, collision_model=cm,
    )
    s._allocate_fields()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(NU)
    if cm == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
    s.ext_f[None] = [FX, 0.0, 0.0]
    if stream == "slbm":
        s.slbm.init_slbm()
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    return s.v.to_numpy()[:, :, 0, 0][NX // 2, :].copy()


def main():
    y = np.arange(NY)
    ys = y / (NY - 1)
    H = NY - 1
    ana = 4.0 * ys * (1.0 - ys)
    umax_th = FX * H * H / (8.0 * (NU * DT / DX**2))

    profs = {}
    print(f"{'format':>8} {'col':>4} {'R2':>9} {'umax_err':>9} {'wall_slip':>10} {'vs AB max%':>10}")
    for stream in ("ab", "aa", "slbm"):
        for col in ("bgk", "mrt"):
            prof = run(stream, col)
            profs[(stream, col)] = prof
            pn = prof / prof.max()
            r2 = 1 - np.sum((pn - ana) ** 2) / np.sum((ana - ana.mean()) ** 2)
            umax_err = (prof.max() - umax_th) / umax_th * 100
            slip = max(float(np.abs(prof[0])), float(np.abs(prof[-1])))
            ab = profs.get(("ab", col))
            dev = (float(np.abs(prof - ab).max() / np.abs(ab).max())
                   if ab is not None else float("nan"))
            print(f"{stream:>8} {col:>4} {r2:9.6f} {umax_err:+8.2f}% {slip:10.3e} {dev*100:9.3f}%")

    # figure: profiles of all six vs analytic
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.8), constrained_layout=True)
    styles = {("ab", "bgk"): ("tab:blue", "-"), ("ab", "mrt"): ("tab:blue", "--"),
              ("aa", "bgk"): ("tab:orange", "-"), ("aa", "mrt"): ("tab:orange", "--"),
              ("slbm", "bgk"): ("tab:green", "-"), ("slbm", "mrt"): ("tab:green", "--")}
    for key, (c, ls) in styles.items():
        prof = profs[key]
        pn = prof / prof.max()
        a1.plot(ys, pn, ls, color=c, lw=1.3, label=f"{key[0]}-{key[1]}")
        a2.plot(ys, (pn - ana) * 1e3, ls, color=c, lw=1.2, label=f"{key[0]}-{key[1]}")
    a1.plot(ys, ana, "k:", lw=1.6, label="analytic")
    a1.set_xlabel("$y/H$")
    a1.set_ylabel("$u/u_{max}$")
    a1.set_title("Poiseuille profile per format")
    a1.legend(fontsize=7)
    a2.axhline(0, color="k", lw=0.6)
    a2.set_xlabel("$y/H$")
    a2.set_ylabel(r"$(u/u_{max}-analytic)\times 10^3$")
    a2.set_title("deviation from analytic")
    a2.legend(fontsize=7)
    out = Path(__file__).resolve().parent / "figs" / "cross_format_alignment.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"\nfigure -> {out}")


if __name__ == "__main__":
    main()
