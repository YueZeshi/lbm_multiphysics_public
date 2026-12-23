"""Early-time heat-path probe: why is our pellet surface cold at t = 25 s?

Role:
    Print, on a radial cut through the pellet centre plane, the solid and gas
    temperatures together with the local heat-exchange book, so the early-time
    energy path can be read instead of guessed:

    * ``Ts`` / ``Tf`` on the cut,
    * the cell's solid fraction and Darcy coefficient (where drag freezes the
      pore gas),
    * the radiative surface density actually stamped on each cell,
    * the implied solid-gas exchange power per unit volume.

    Reading it: if the outer solid cells sit far below the gas temperature that
    the *channel* carries, the exchange is limited by the pore gas, not by h*SAV.

Callers:
    ``python scripts/experiments/ax_heatpath_probe.py --ckpt runs/ckpt_ax_T879_baseline_band --step 10000``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SIGMA = 5.67e-8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/ckpt_ax_T879_baseline_band")
    ap.add_argument("--step", type=int, default=10000)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--nr", type=int, default=54)
    ap.add_argument("--nz", type=int, default=300)
    ap.add_argument("--zv", type=float, default=None, help="axial index (default: pellet centre row)")
    args = ap.parse_args()

    path = ROOT / args.ckpt / f"step_{args.step:07d}.npz"
    if not path.exists():
        raise SystemExit(f"missing checkpoint {path}")
    z = np.load(path)
    names = set(z.files)
    nr, nz = args.nr, args.nz
    rz = args.nz // 2 if args.zv is None else int(args.zv)

    def field(name: str, default: float = 0.0) -> np.ndarray:
        if name not in names:
            return np.full((nr, nz), default)
        return z[name]

    solid = field("solid")
    rhos = field("specie_wood_S") + field("specie_intermediate_S") + field("specie_char_S")
    tss = field("TS_S")
    tfs = field("TF_S")
    ts_v_ref = float(z["TS_v_ref"]) if "TS_v_ref" in names else 250.0
    ts_v_scale = float(z["TS_v_scale"]) if "TS_v_scale" in names else 2050.0
    tf_v_ref = float(z["TF_v_ref"]) if "TF_v_ref" in names else 250.0
    tf_v_scale = float(z["TF_v_scale"]) if "TF_v_scale" in names else 2050.0
    ts = ts_v_ref + tss * ts_v_scale
    tf = tf_v_ref + tfs * tf_v_scale
    rad = field("TS_radiation_surface")
    darc = field("coefDarcy")

    r = (np.arange(nr) + 0.5) * args.dx
    print(f"{args.ckpt}  step={args.step}  t={float(z['t']):.3f} s  axial row j={rz} (z={rz*args.dx*1e3:.1f} mm)")
    print(f"fields: {sorted(names)}")
    print(f"domain: Ts {ts.min():.1f}-{ts.max():.1f} K, Tf {tf.min():.1f}-{tf.max():.1f} K, solid max {solid.max():.2f}")
    hdr = f"{'r[mm]':>6} {'solid':>6} {'rhos':>7} {'Ts':>7} {'Tf':>7} {'Ts-Tf':>7} {'rad_sv':>9} {'coefD':>10}"
    print(hdr)
    print("-" * len(hdr))
    for i in range(nr):
        if solid[i, rz] <= 0.0 and r[i] * 1e3 > 20.0:
            continue
        print(
            f"{r[i]*1e3:>6.1f} {solid[i, rz]:>6.2f} {rhos[i, rz]:>7.1f} {ts[i, rz]:>7.1f} "
            f"{tf[i, rz]:>7.1f} {ts[i, rz]-tf[i, rz]:>7.1f} {rad[i, rz]:>9.3f} {darc[i, rz]:>10.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
