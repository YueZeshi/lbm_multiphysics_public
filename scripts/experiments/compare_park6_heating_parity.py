"""Heating-parity table: 3D twin vs the drag-matched ax reference vs the ax campaign.

Role: evidence generator for the "same window, three legs" comparison in
``tests/docs/experiments/park6_3d_2026-11-01/README.md`` §7.

Callers: manual, after ``run_park6_3d_campaign.py`` and ``run_park6_ax_dar1e7.py``.

Why three legs:

* ``3D`` — the lbm3D twin (``darcy = 1e7``, no pressure/volume channel);
* ``ax+m`` — ax reference rebuilt with the *same* ``darcy = 1e7`` and the same
  50 s window (``runs/park6_ax_2026-11-02_dar1e7``) ⇒ "same model, two meshes";
* ``ax+c`` — the original ax six-temperature campaign
  (``darcy = 6e10`` + ``pressureEvolution``) ⇒ quantifies what the missing
  volume-displacement channel buys on the ax side.

Every number is read from the sampling CSVs through the same helpers as
``compare_3d_vs_ax_park6.py``; nothing is hard-coded.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_3d_vs_ax_park6 as cmp  # noqa: E402

REPO = cmp.REPO
TEMPS = cmp.TEMPS
TIMES = (10.0, 20.0, 30.0, 40.0, 50.0)
CAMPAIGN_AX = REPO / "runs" / "park6_ofaligned_2026-10-29"
MATCHED_AX = REPO / "runs" / "park6_ax_2026-11-02_dar1e7"
D3 = REPO / "runs" / "park6_3d_2026-11-01_w50d7b"
OUT = REPO / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01"


def leg_of(root: Path, temp: int, tag: str = "park6") -> dict[str, np.ndarray]:
    directory = cmp.find_dir(root, temp, tag)
    if not (directory / "wood_S_global_integral.csv").is_file():
        return {}
    return cmp.load_leg(directory)


def row_for(label: str, temp: int, leg: dict[str, np.ndarray]) -> dict[str, object]:
    out: dict[str, object] = {"leg": label, "T_K": temp}
    # A leg still being written has one or two rows; report it as missing rather
    # than as "X=0, T=NaN" (that reads like a physical result).
    if not leg or float(leg["t"][-1]) < min(TIMES):
        return out
    conv = cmp.conversion(leg) * 100.0
    t = leg["t"]
    for tt in TIMES:
        key = int(tt)
        out[f"X@{key}s"] = float(np.interp(tt, t, conv))
        out[f"TSs@{key}s"] = float(cmp.interp(leg, "TS_surface", np.array([tt]))[0])
        out[f"TSc@{key}s"] = float(cmp.interp(leg, "TS_center", np.array([tt]))[0])
    out["t_end"] = float(t[-1])
    out["X_end"] = float(conv[-1])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d3-root", default=str(D3.relative_to(REPO)))
    ap.add_argument("--out-dir", default=str(OUT.relative_to(REPO)))
    ap.add_argument(
        "--ax-matched",
        default=str(MATCHED_AX.relative_to(REPO)),
        help="阻力匹配（darcy=1e7）ax 腿根；默认 runs/ 下战役目录，"
        "仓库内归档副本在 tests/docs/experiments/park6_3d_2026-11-01/raw_sampling/ax_matched_1e7",
    )
    ap.add_argument(
        "--ax-campaign",
        default=str(CAMPAIGN_AX.relative_to(REPO)),
        help="原战役（darcy=6e10）ax 腿根；归档副本在 "
        "tests/docs/experiments/park6_3d_2026-11-01/raw_sampling/ax_campaign_6e10",
    )
    args = ap.parse_args()
    d3_root = REPO / args.d3_root
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for temp in TEMPS:
        rows.append(row_for("3D", temp, leg_of(d3_root, temp, "3d")))
        rows.append(row_for("ax_matched_1e7", temp, leg_of(REPO / args.ax_matched, temp)))
        rows.append(row_for("ax_campaign_6e10", temp, leg_of(REPO / args.ax_campaign, temp)))

    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path = out_dir / "park6_3d_vs_ax_heating_parity.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()}
            )
    print(f"wrote {path.relative_to(REPO)}")

    # Markdown view at the common window
    head = "| T [K] | leg | X@50s [%] | TS_surface@50s [K] | TS_center@50s [K] |"
    sep = "|---|---|---|---|---|"
    lines = [head, sep]
    by = {(r["T_K"], r["leg"]): r for r in rows}
    for temp in TEMPS:
        for label in ("3D", "ax_matched_1e7", "ax_campaign_6e10"):
            r = by.get((temp, label), {})
            if "X@50s" not in r:
                continue
            lines.append(
                f"| {temp} | {label} | {r['X@50s']:.4g} | {r['TSs@50s']:.4g} | {r['TSc@50s']:.4g} |"
            )
    md = out_dir / "park6_3d_vs_ax_heating_parity.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {md.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
