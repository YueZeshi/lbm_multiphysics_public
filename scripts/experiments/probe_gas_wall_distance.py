"""Gas temperature at matched WALL distance (the §8.68 correction).

The particle-relative sampling of `probe_gas_points.py` was confounded: ax's annulus
(12.8 mm) and the 3D box (13.8 mm) put the same "offset from the sphere" at different
distances from the hot wall.  This probe samples at a fixed distance TO THE WALL on
both sides instead, on the sphere's mid-plane, and prints both coordinates so the
reader can see whether a pair is geometrically comparable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_gas_points import _field, _t  # noqa: E402


def _no_teeth(msg: str) -> int:
    print(f"NO TEETH: {msg}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=True, help="axisymmetric checkpoint (.npz)")
    ap.add_argument("--three-d", required=True, help="3D checkpoint (.npz)")
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--t-lo", type=float, default=250.0)
    ap.add_argument("--t-hi", type=float, default=2300.0)
    ap.add_argument("--wall-mm", type=float, nargs="+", default=[1.0, 3.0, 5.0, 7.0])
    args = ap.parse_args(argv)

    for p in (args.ax, args.three_d):
        if not Path(p).exists():
            return _no_teeth(f"{p} does not exist")

    tf_a = _t(_field(args.ax, "TF_S"), args.t_lo, args.t_hi)
    tf_3 = _t(_field(args.three_d, "TF_S"), args.t_lo, args.t_hi)
    if tf_a.ndim != 2 or tf_3.ndim != 3:
        return _no_teeth(f"unexpected ranks {tf_a.shape} / {tf_3.shape}")

    nr, nz = tf_a.shape
    nx, ny, nzz = tf_3.shape
    i_half = nr - 1
    z_c = nz // 2
    r_wall = (i_half + 0.5) * args.dx
    r_surf = 0.0391

    print(f"ax domain: {nr}x{nz} r_wall={r_wall * 1e3:.1f} mm; 3D domain: {nx}x{ny}x{nzz}")
    print(f"{'wall-mm':>8} {'ax r[mm]':>9} {'ax T[K]':>8} {'3D x[mm]':>9} {'3D T[K]':>8} {'dT[K]':>7} {'ax-gap[mm]':>10} {'3D-gap[mm]':>10}")
    for d_mm in args.wall_mm:
        i_a = int(round((r_wall - d_mm * args.dx) / args.dx - 0.5))
        i_a = max(0, min(nr - 1, i_a))
        j_3 = int(round((nx * args.dx - d_mm * args.dx) / args.dx - 0.5))
        j_3 = max(0, min(nx - 1, j_3))
        t_a = float(tf_a[i_a, z_c])
        t_3 = float(tf_3[j_3, ny // 2, z_c])
        r_a = (i_a + 0.5) * args.dx
        x_3 = (j_3 + 0.5) * args.dx
        print(
            f"{d_mm:8.1f} {r_a * 1e3:9.2f} {t_a:8.2f} {x_3 * 1e3:9.2f} {t_3:8.2f} "
            f"{t_3 - t_a:+7.2f} {(r_a - r_surf) * 1e3:10.2f} "
            f"{(min(x_3, nx * args.dx - x_3) - r_surf) * 1e3:10.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
