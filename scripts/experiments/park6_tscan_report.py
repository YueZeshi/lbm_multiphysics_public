"""Render retained Park3 six-temperature metrics as CSV and Markdown.

Role:
    Read the committed metrics_tscan.json record and regenerate its tabular
    views. This utility does not reload solver trajectories, validate their
    provenance, or regenerate plots.

Callers:
    Hand-invoked for tests/docs/experiments/park6_tscan_2026-10-30.

Usage:
    python scripts/experiments/park6_tscan_report.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests/docs/experiments/park6_tscan_2026-10-30"




def write_markdown(rows):
    """Machine-generated table so the report never transcribes numbers by hand."""
    lines = [
        "| T [K] | series | t50 [s] | t50/exp | T=700 K [s] | X@100 [%] | X@200 [%] "
        "| X@end of window [%] | mass RMSE [pp] | centre RMSE [K] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = {"park6": 0, "m3latest": 1, "previous": 2, "of": 3, "exp": 4}
    for row in sorted(rows, key=lambda r: (r["furnace_K"], order.get(r["series"], 9))):
        def fmt(value, digits=1):
            return "-" if value is None else f"{value:.{digits}f}"

        lines.append(
            f"| {row['furnace_K']} | {row['series']} | {fmt(row['t50_s'])} | "
            f"{fmt(row['t50_ratio_exp'], 3)} | "
            f"{fmt(row['centre_crossing_700K_s'])} | {fmt(row['x100_pct'])} | "
            f"{fmt(row['x200_pct'])} | {fmt(row['x_window_end_pct'])} | "
            f"{fmt(row['mass_rmse_exp_pct'], 2)} | "
            f"{fmt(row['centre_rmse_exp_K'], 2)} |"
        )
    (OUT / "metrics_tscan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """Regenerate only CSV/Markdown views from the retained JSON metrics."""
    payload = json.loads((OUT / "metrics_tscan.json").read_text(encoding="utf-8"))
    rows = payload["records"]
    keys = [
        "furnace_K", "series", "t50_s", "t50_ratio_exp", "centre_crossing_700K_s",
        "x100_pct", "x200_pct", "x_window_end_pct", "mass_rmse_exp_pct",
        "centre_rmse_exp_K",
    ]
    with (OUT / "metrics_tscan.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in keys})
    write_markdown(rows)
    print(f"[tscan] reformatted retained metrics in {OUT}; original plots are not regenerated")


if __name__ == "__main__":
    main()
