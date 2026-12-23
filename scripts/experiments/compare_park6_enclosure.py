"""Role: enclosure-scale sensitivity — 53 mm box vs 106 mm box for the T879 twin.

Callers: manual evidence generation for
``tests/docs/experiments/park6_3d_2026-11-01/README.md`` §7.2 (no test imports it).

Why this exists
---------------
The ax reference is a 2D axisymmetric 106 mm tube with the 25.4 mm sphere on the
axis, i.e. the sphere surface sits 40.3 mm from the lateral wall.  The campaign
3D mesh is a 53 mm box, so the same sphere sits only 13.8 mm from four walls —
a ~3x tighter enclosure.  This script quantifies that bias with one extra leg
(106x106x300 mm, same physics, same ``darcy=1e7``) at the times where both legs
have samples (the wide leg stops at 20 s for cost).

Reads only sampling CSVs; every number is printed in a machine-checkable table
(no hand-typed values), and legs that do not reach a requested time are reported
as missing instead of as zero.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import compare_3d_vs_ax_park6 as cmp
import numpy as np

REPO = Path(__file__).resolve().parents[2]
TIMES = (5.0, 10.0)
# The wide leg kept in this evidence directory reaches t≈11 s, so the table covers the
# times both legs sample cleanly; extend TIMES (and rerun the leg with a larger --end)
# if the wide leg is ever run longer.
LEGS = (
    ("box53", "53x53x300 mm (campaign)", "runs/park6_3d_2026-11-01_w50d7b/park6_T879_3d/T879"),
    ("box106", "106x106x300 mm (ax tube scale)", "runs/park6_3d_2026-11-01_box106/park6_T879_3d/T879"),
)


def _load(directory: Path) -> dict[str, np.ndarray]:
    if not directory.is_dir():
        return {}
    leg = cmp.load_leg(directory)
    if "wood" not in leg:
        return {}
    leg["X"] = cmp.conversion(leg) * 100.0
    return leg


def _fmt(value: float, digits: int) -> str:
    return "—" if not np.isfinite(value) else f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="tests/docs/experiments/park6_3d_2026-11-01")
    args = parser.parse_args()

    out_dir = REPO / args.out_dir
    legs = {}
    for key, label, rel in LEGS:
        directory = REPO / rel
        legs[key] = _load(directory)
        status = "ok" if legs[key] else "MISSING"
        print(f"{key:7s} {status:8s} {rel}")

    rows: list[dict[str, str]] = []
    for t in TIMES:
        row: dict[str, str] = {"t_s": f"{t:g}"}
        for key, _, _ in LEGS:
            leg = legs[key]
            if not leg:
                for field in ("X", "TS_center", "TS_surface", "TF_surface"):
                    row[f"{key}_{field}"] = "—"
                continue
            times = np.asarray([t])
            row[f"{key}_X"] = _fmt(float(cmp.interp(leg, "X", times)[0]), 4)
            row[f"{key}_TS_center"] = _fmt(float(cmp.interp(leg, "TS_center", times)[0]), 2)
            row[f"{key}_TS_surface"] = _fmt(float(cmp.interp(leg, "TS_surface", times)[0]), 2)
            row[f"{key}_TF_surface"] = _fmt(float(cmp.interp(leg, "TF_surface", times)[0]), 2)
        rows.append(row)

    if not any(legs[key] for key, _, _ in LEGS):
        print("no legs found — refusing to write an empty table")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    csv_path = out_dir / "park6_enclosure_sensitivity.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def col(key: str, field: str) -> str:
        return " | ".join(row[f"{key}_{field}"] for row in rows)

    md = [
        "| t [s] | X box53 [%] | X box106 [%] | ΔX [pp] | TS_s box53 [K] | TS_s box106 [K] |"
        " ΔTS_s [K] | TS_c box53 [K] | TS_c box106 [K] |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row, t in zip(rows, TIMES, strict=True):
        del t
        delta_x = "—"
        delta_ts = "—"
        if row["box53_X"] != "—" and row["box106_X"] != "—":
            delta_x = f"{float(row['box53_X']) - float(row['box106_X']):+.4f}"
        if row["box53_TS_surface"] != "—" and row["box106_TS_surface"] != "—":
            delta_ts = f"{float(row['box53_TS_surface']) - float(row['box106_TS_surface']):+.2f}"
        md.append(
            f"| {row['t_s']} | {row['box53_X']} | {row['box106_X']} | {delta_x} |"
            f" {row['box53_TS_surface']} | {row['box106_TS_surface']} | {delta_ts} |"
            f" {row['box53_TS_center']} | {row['box106_TS_center']} |"
        )
    md_path = out_dir / "park6_enclosure_sensitivity.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {csv_path.relative_to(REPO)}")
    print(f"wrote {md_path.relative_to(REPO)}")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
