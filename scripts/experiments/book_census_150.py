"""Book census at one instant: are the solid-side books the same on both calipers?

Compares, on the SOLID cells only, the volume-weighted sum (3D `dx^3`, ax `2pi r dr dz`)
of every book that could move the particle temperature: absorbed power (§8.31), exchange
and radiation surface area, solid density, and scalar concentrations — plus the means of
the per-cell exchange coefficient and emissivity.

Usage:
    python scripts/experiments/book_census_150.py --three-d <3d.npz> --ax <ax.npz> \
        [--dx-mm 1.0] [--trange 250:2300]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

SUMMED = (
    "solid",
    "rhos",
    "TS_exchangeSurface",
    "TS_radiation_surface",
    "specie_wood_S",
    "specie_char_S",
    "specie_tar_S",
    "specie_syngas_S",
)
AVERAGED = ("TS_exchangeCoef", "TS_emissivity")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--three-d", dest="three_d", required=True)
    ap.add_argument("--ax", required=True)
    ap.add_argument("--dx-mm", type=float, default=1.0)
    ap.add_argument("--trange", default="250:2300", help="normalize.Trange as lo:hi, kelvin")
    args = ap.parse_args(argv)

    dx = args.dx_mm * 1e-3
    d3 = np.load(args.three_d)
    dax = np.load(args.ax)
    if d3["solid"].shape == dax["solid"].shape:
        print("NO TEETH: both archives have the same shape — this is not a twin pair", file=sys.stderr)
        return 2

    s3 = d3["solid"] > 0
    sax = dax["solid"] > 0
    w3 = np.full(s3.shape, dx**3)
    nr, nzz = sax.shape
    r = (np.arange(nr) + 0.5) * dx
    wax = np.repeat((2.0 * np.pi * r * dx * dx)[:, None], nzz, axis=1)
    if not s3.any() or not sax.any():
        print("NO TEETH: an archive has no solid cells", file=sys.stderr)
        return 2

    print(f"3D {args.three_d}  shape {s3.shape}  cells {int(s3.sum())}")
    print(f"ax {args.ax}  shape {sax.shape}  cells {int(sax.sum())}")
    print(f"{'book':26s} {'3D':>15s} {'ax':>15s} {'3D/ax':>9s}")
    bad = 0
    for name in SUMMED:
        if name not in d3 or name not in dax:
            print(f"{name:26s} {'MISSING' if name not in d3 else d3[name].shape} "
                  f"{'MISSING' if name not in dax else dax[name].shape}")
            bad += 1
            continue
        a3 = float((d3[name][s3] * w3[s3]).sum())
        ax = float((dax[name][sax] * wax[sax]).sum())
        ratio = a3 / ax if ax else float("nan")
        print(f"{name:26s} {a3:15.6g} {ax:15.6g} {ratio:9.4f}")
    for name in AVERAGED:
        if name not in d3 or name not in dax:
            continue
        print(f"{name:26s} {float(d3[name][s3].mean()):15.6g} {float(dax[name][sax].mean()):15.6g} "
              f"{'':9s}(unweighted mean over solid)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
