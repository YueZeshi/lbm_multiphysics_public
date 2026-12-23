"""Aggregate summary.json files of the supplementary runs into one table.

Usage:  python scripts/experiments/sup_table.py [runs/sup_2026-11-04]
Writes summary_all.csv next to the run folder and prints a markdown table.
"""
import csv
import json
import pathlib
import sys

COLS = (
    "case", "t_e10", "t_e50", "t_e90", "X_end", "Y_end",
    "Wood_end", "Intermediate_end", "Char_end",
    "TS_center_max", "TS_center_end", "TS_surface_max", "TF_center_max",
)


def row_of(summary):
    r = {"case": summary["case"]}
    for k in COLS[1:]:
        v = summary.get(k)
        if k == "Y_end":
            v = 1.0 - summary["X_end"] if "X_end" in summary else None
        r[k] = None if v is None else float(v)
    return r


def main(argv):
    root = pathlib.Path(argv[0] if argv else "runs/sup_2026-11-04")
    rows = []
    for d in sorted(root.iterdir()):
        f = d / "summary.json"
        if d.is_dir() and f.exists():
            rows.append(row_of(json.loads(f.read_text(encoding="utf-8"))))
    out = root / "summary_all.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else f"{r[k]:.6g}") for k in COLS})
    head = "| " + " | ".join(COLS) + " |"
    sep = "|" + "---|" * len(COLS)
    print(head)
    print(sep)
    for r in rows:
        cells = []
        for k in COLS:
            v = r[k]
            cells.append("–" if v is None else (f"{v:.4g}" if k != "case" else v))
        print("| " + " | ".join(cells) + " |")
    print(f"\n{len(rows)} cases -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
