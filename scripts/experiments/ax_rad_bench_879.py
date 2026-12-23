"""Radiation benchmark for the ax Park 879 K leg: how strong is the surface radiation term, and over what area.

Role:
    Reads checkpoints and reports, per sampled time, the surface radiative heat input
    `q_rad = eps * sigma * (S/V) * (T_wall^4 - T_s^4)` and the gas-solid convective term
    `q_conv = h*SAV * (T_f - T_s)` integrated over the particle, plus the effective
    radiating area implied by the `TS_radiation_surface` field. The point is to answer
    two questions with numbers instead of intuition:
      (1) does the shell `S/V` weighting reproduce the geometric sphere area 4*pi*R^2,
      (2) how much of the particle heating is radiative vs convective, and what
          equivalent emissivity the OpenFOAM P1 border setting corresponds to
          (`1 - exp(-borderAs*borderL)`, upstream `borderAs=180 1/m`, `borderL=1.5e-3`).
Callers: operator ("radiation benchmark against OpenFOAM").

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_rad_bench_879.py \
        --ckpt runs/ckpt_axT879_final_u01_eps06 --dx 1e-3 --radius 0.0127
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "tests/docs/experiments/data"
SIGMA = 5.670374419e-8
T_REF = 250.0     # normalization.Trange = [250, 2300] K for both TS and TF
T_SCALE = 2050.0
OF_BORDER_AS = 180.0   # 1/m, constant/radiationProperties of the upstream tutorial
OF_BORDER_L = 1.5e-3   # m


def ring_volume(nr: int, nz: int, dx: float, dz: float) -> np.ndarray:
    r = (np.arange(nr) + 0.5) * dx
    return (2.0 * np.pi * r * dx * dz)[:, None] * np.ones((1, nz))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="runs/ckpt_axT879_final_u01_eps06")
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--dz", type=float, default=1e-3)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--tag", default=None, help="label for the dumped table")
    args = ap.parse_args()

    ckpt = REPO / args.ckpt if not Path(args.ckpt).is_absolute() else Path(args.ckpt)
    steps = sorted(ckpt.glob("step_*.npz"))
    if not steps:
        raise SystemExit(f"no checkpoints under {args.ckpt}")

    probe = np.load(steps[-1])
    nr, nz = np.asarray(probe["TS_S"]).shape
    vol = ring_volume(nr, nz, args.dx, args.dz)
    a_sphere = 4.0 * math.pi * args.radius**2
    eps_of = 1.0 - math.exp(-OF_BORDER_AS * OF_BORDER_L)

    rows = [f"radiation benchmark  {args.ckpt}",
            f"dx = {args.dx:g} m, dz = {args.dz:g} m, particle radius = {args.radius*1e3:g} mm",
            f"OpenFOAM P1 border: borderAs = {OF_BORDER_AS:g} 1/m, borderL = {OF_BORDER_L:g} m "
            f"=> eps_equiv = 1 - exp(-{OF_BORDER_AS*OF_BORDER_L:g}) = {eps_of:.4f}",
            f"geometric sphere area 4*pi*R^2 = {a_sphere*1e4:.3f} cm^2",
            "",
            "  t [s]   Ts_shell[K]  eps_shell  A_rad[cm^2]  A/A_sph  P_rad[W]  P_conv[W]  rad/conv  "
            "P_rad@eps_OF[W]"]
    for path in steps:
        z = np.load(path)
        t = float(z["t"]) if np.ndim(z["t"]) == 0 else float(np.asarray(z["t"]).ravel()[0])
        if t < 1e-9:
            continue
        ts = T_REF + T_SCALE * z["TS_S"]      # normalized -> K affine map (R24)
        tf = T_REF + T_SCALE * z["TF_S"]
        sv = z["TS_radiation_surface"]          # dimensionless: (S/V)*dx at the surface shell
        eps = z["TS_emissivity"]
        h = z["TS_exchangeCoef"] * z["TS_exchangeSurface"]
        tw = np.asarray(z["TS_Tambient"]).ravel()
        tw = float(tw[0]) if tw.size else 879.0
        mask = (sv > 0.0) & (np.asarray(z["solid"]) > 0.0)
        if not np.any(mask):
            continue
        s_over_v = sv[mask] / args.dx                       # 1/m
        area = float(np.sum(s_over_v * vol[mask]))          # m^2
        p_rad = float(np.sum(eps[mask] * SIGMA * s_over_v * (tw**4 - ts[mask] ** 4) * vol[mask]))
        p_conv = float(np.sum(h[mask] * (tf[mask] - ts[mask]) * vol[mask]))
        p_rad_of = p_rad * (eps_of / float(np.mean(eps[mask])))
        rows.append(f"{t:7.1f} {float(np.mean(ts[mask])):11.1f} {float(np.mean(eps[mask])):10.3f} "
                    f"{area*1e4:11.3f} {area/a_sphere:8.2f} {p_rad:9.3e} {p_conv:10.3e} "
                    f"{p_rad/p_conv if p_conv else float('nan'):8.2f} {p_rad_of:15.3e}")

    tag = args.tag or ckpt.name
    out = DATA / f"ax_rad_bench_879_{tag}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(rows))
    print(f"\nwrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
