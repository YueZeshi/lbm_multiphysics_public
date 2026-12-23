"""Compare the total solid-energy book of the 3D twin and the ax reference.

Both legs sample ``TS.S`` as a ``global_integral``; the ax sampler weights by the ring volume
``2*pi*r*dx^2`` and the 3D sampler by ``dx^3``, so the raw numbers carry a format-specific volume
convention.  The cross-format-robust read-out is therefore the RELATIVE rise ``(I(t) - I(0)) / I(0)``
of the same leg: it answers "how much of the band power ended up as solid enthalpy" without mixing
volume conventions.

Usage:
    python scripts/experiments/compare_park6_energy_diag.py \
        --ax runs/_probe_energydiag/park6_T879_ax/T879 \
        --d3 runs/_probe_energydiag/park6_T879_3d/T879 \
        --out tests/docs/experiments/park6_3d_2026-11-01/energy_diag_T879.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_series(path: Path) -> tuple[list[float], list[float]]:
    text = path.read_bytes().decode("utf-8", errors="replace").replace("\x00", "")
    rows = [line for line in text.splitlines() if line and not line.startswith("#")]
    if len(rows) < 2:
        raise SystemExit(f"{path}: no data rows ({len(rows)} lines)")
    times: list[float] = []
    vals: list[float] = []
    for row in rows[1:]:
        parts = row.split(",")
        if len(parts) < 2:
            continue
        try:
            times.append(float(parts[0]))
            vals.append(float(parts[1]))
        except ValueError:
            continue
    return times, vals


def relative_rise(times: list[float], vals: list[float], at: float) -> float | None:
    if not times:
        return None
    base = vals[0]
    if base == 0.0:
        return None
    for t, v in zip(times, vals):
        if t >= at - 1e-9:
            return (v - base) / base
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=True, help="ax leg sampling dir (TS_S_global_integral.csv)")
    ap.add_argument("--d3", required=True, help="3D leg sampling dir")
    ap.add_argument("--times", default="2,5,8,10,12", help="evaluation times [s], comma separated")
    ap.add_argument("--out", default=None, help="optional output CSV")
    args = ap.parse_args()

    times = [float(part) for part in args.times.split(",") if part.strip()]
    legs = {}
    for label, root in (("ax", args.ax), ("3d", args.d3)):
        path = Path(root) / "TS_S_global_integral.csv"
        if not path.is_file():
            raise SystemExit(f"{label}: missing {path}")
        legs[label] = read_series(path)
        print(f"{label}: {len(legs[label][0])} rows, I(0)={legs[label][1][0]:.6e}")

    rows = []
    for at in times:
        rise_ax = relative_rise(*legs["ax"], at)
        rise_d3 = relative_rise(*legs["3d"], at)
        if rise_ax is None or rise_d3 is None:
            print(f"t={at:g}s: missing sample on one side")
            continue
        ratio = rise_d3 / rise_ax if rise_ax else float("nan")
        print(
            f"t={at:5.2f}s  Δ/init ax={rise_ax:+.3e}  3d={rise_d3:+.3e}  ratio(3d/ax)={ratio:.3f}"
        )
        rows.append({"t_s": at, "rise_ax_rel": rise_ax, "rise_3d_rel": rise_d3, "ratio": ratio})

    if not rows:
        raise SystemExit("no comparable samples")

    ratios = [row["ratio"] for row in rows if row["ratio"] == row["ratio"]]
    if ratios:
        mean = sum(ratios) / len(ratios)
        print(f"mean ratio over {len(ratios)} samples: {mean:.3f} (expect ~1.0 at equal band power)")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["t_s", "rise_ax_rel", "rise_3d_rel", "ratio"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
