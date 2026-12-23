"""Enclosure-matched 3D-vs-ax value comparison for the park6 T879 plate.

Role:
    Prints (and optionally writes) the markdown + CSV table that backs README
    §7.8: the same 25.4 mm wood sphere heated in a 53x53x300 mm box (``d3_box53``),
    a 106x106x300 mm box whose lateral gap equals the ax campaign tube
    (``d3_box106``), and the ax axisymmetric references at three radial extents
    (40.3 / 13.8 / 21.3 mm gaps) plus a 0.5 mm-refined ax leg.

    It also prints the ax mesh-convergence sub-table (1.0 / 0.5 / 0.25 mm cells at
    11.5 mm depth) because the 1.5 mm radiation band is under-resolved at 1 mm --
    the coarse surface temperature reads ~23-39 K high, so only equal-mesh
    comparisons are fair.

Callers:
    Manual evidence generation for ``tests/docs/experiments/park6_3d_2026-11-01``.
    Reuses ``compare_3d_vs_ax_park6`` loaders (NUL-tolerant CSV reader, leg
    loader, conversion) so every number here is the same arithmetic as the
    published tables.

Usage:
    .venv/Scripts/python.exe scripts/experiments/compare_park6_enclosure_value.py \
        --times 10 20 30 40 50 --csv <dir>/enclosure_value.csv
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import compare_3d_vs_ax_park6 as cmp  # noqa: E402

DEFAULT_ARMS = [
    ("ax_wide", "ax", "runs/park6_ax_2026-11-02_dar1e7", ""),
    ("ax_narrow", "ax", "runs/park6_ax_2026-11-02_dar1e7_narrow", "_narrow"),
    ("ax_refined", "ax", "runs/_probe_axdepth5e4", ""),
    ("ax_area67", "ax", "runs/park6_ax_2026-11-02_dar1e7_area67", "_area67"),
    ("d3_box53", "d3", "runs/park6_3d_2026-11-01_w50poly", "3d"),
    ("d3_box106", "d3", "runs/park6_3d_2026-11-01_box106", "3d"),
]

MESH_ARMS = [
    ("coarse 1.0 mm", "runs/_probe_axdepth/park6_T879/T879", "TS_d115_point.csv"),
    ("refined 0.5 mm", "runs/_probe_axdepth5e4/park6_T879/T879", "TS_d115_point.csv"),
    ("refined 0.25 mm", "runs/_probe_axdepth25e5dt125/park6_T879/T879", "TS_d115_point.csv"),
]


def _read_point(path: pathlib.Path) -> dict[float, float]:
    t, v = cmp.read_csv(path)
    out: dict[float, float] = {}
    for ti, vi in zip(t, v):
        if np.isfinite(vi):
            out[round(float(ti), 6)] = float(vi)
    return out


def leg_or_none(label: str, kind: str, root: str, tag: str, temp: int) -> dict | None:
    base = ROOT / root
    if not base.is_dir():
        return None
    d = cmp.find_dir(base, temp, tag)
    if not d.is_dir():
        return None
    leg = cmp.load_leg(d)
    t = leg.get("t")
    return leg if t is not None and len(t) else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--temp", type=int, default=879)
    ap.add_argument("--times", type=float, nargs="+", default=[10, 20, 30, 40, 50])
    ap.add_argument("--times-mesh", type=float, nargs="+", default=[10, 20])
    ap.add_argument("--csv", type=str, default="")
    args = ap.parse_args(argv)

    rows: list[dict] = []
    for label, kind, root, tag in DEFAULT_ARMS:
        leg = leg_or_none(label, kind, root, tag, args.temp)
        if leg is None:
            continue
        for tq in args.times:
            row: dict = {"arm": label, "t_s": tq}
            for key in ("TS_surface", "TF_surface", "TS_center"):
                row[key] = cmp.interp(leg, key, [tq])[0]
            row["X_pct"] = float(cmp.interp(leg, "X", [tq])[0]) if "X" in leg else float("nan")
            rows.append(row)

    have_X = any(np.isfinite(r["X_pct"]) for r in rows)
    cols = ["TS_surface", "TF_surface", "TS_center"] + (["X_pct"] if have_X else [])
    header = "| arm | " + " | ".join(f"{c}@{t:g}s" for t in args.times for c in cols) + " |"
    sep = "|---|" + "---|" * (len(args.times) * len(cols))
    print(header)
    print(sep)
    by_arm: dict[str, dict[float, dict]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[r["t_s"]] = r
    for label, _kind, _root, _tag in DEFAULT_ARMS:
        if label not in by_arm:
            print(f"| {label} | " + " | ".join("—" for _ in range(len(args.times) * len(cols))) + " |")
            continue
        cells = []
        for tq in args.times:
            cell = by_arm[label].get(tq)
            if cell is None:
                cells.extend(["—"] * len(cols))
                continue
            for c in cols:
                v = cell[c]
                if not np.isfinite(v):
                    cells.append("—")
                elif c == "X_pct":
                    cells.append(f"{100.0 * v:.4g}")
                else:
                    cells.append(f"{v:.1f}")
        print(f"| {label} | " + " | ".join(cells) + " |")

    print()
    print("### ax mesh convergence at 11.5 mm depth (TS, K)")
    print()
    print("| mesh | " + " | ".join(f"t={t:g}s" for t in args.times_mesh) + " |")
    print("|---|" + "---|" * len(args.times_mesh))
    mesh_rows: list[dict] = []
    for label, rel, fname in MESH_ARMS:
        path = ROOT / rel / fname
        if not path.exists():
            print(f"| {label} | " + " | ".join("—" for _ in args.times_mesh) + " |")
            continue
        points = _read_point(path)
        cells = []
        for tq in args.times_mesh:
            v = points.get(float(tq))
            cells.append("—" if v is None else f"{v:.1f}")
            if v is not None:
                mesh_rows.append({"mesh": label, "t_s": tq, "TS_d115": v})
        print(f"| {label} | " + " | ".join(cells) + " |")

    if args.csv:
        out = pathlib.Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = ["arm,t_s,TS_surface,TS_center,X_pct"]
        for r in rows:
            lines.append(
                f"{r['arm']},{r['t_s']:g},{r['TS_surface']:.6g},{r['TS_center']:.6g},{r['X_pct']:.6g}"
            )
        lines.append("")
        lines.append("mesh,t_s,TS_d115")
        for r in mesh_rows:
            lines.append(f"{r['mesh']},{r['t_s']:g},{r['TS_d115']:.6g}")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nwrote {out}")

    if not rows:
        print("no legs found -- refusing to print an empty table", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
