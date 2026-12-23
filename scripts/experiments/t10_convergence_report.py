"""T10 convergence report: read segmented-run summaries and sampling CSVs.

Usage (from repo root, .venv python):
    python scripts/experiments/t10_convergence_report.py runs/t10_2026-12-01

Prints a Markdown table of terminal and fixed-time metrics plus convergence deltas.
Does not modify any run artifacts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CASES = ("ext_dx10", "ext_dx08", "sep_dx10_dt125", "fine_dx05")
LABELS = {
    "ext_dx10": "1.0 mm / dt 0.0025 s (延长)",
    "ext_dx08": "0.8 mm / dt 0.0016 s (延长)",
    "sep_dx10_dt125": "1.0 mm / dt 0.00125 s (时间步减半)",
    "fine_dx05": "0.5 mm / dt 0.000625 s (细网格)",
}
FIXED_T = 1200.0  # s; fine leg stops here, so compare all legs at this instant


def read_csv_series(path: Path) -> list[tuple[float, float]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.lstrip().startswith("#"):
            continue
        parts = [p.strip() for p in line.replace("\t", ",").split(",")]
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    return rows


def value_at(rows: list[tuple[float, float]], t: float) -> float | None:
    if not rows:
        return None
    return min(rows, key=lambda r: abs(r[0] - t))[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root", type=Path)
    args = ap.parse_args()
    root: Path = args.run_root

    data: dict[str, dict] = {}
    for case in CASES:
        s = root / case / "summary.json"
        if not s.exists():
            print(f"MISSING {s}")
            continue
        j = json.loads(s.read_text(encoding="utf-8"))
        wood = read_csv_series(root / case / "wood_S_global_integral.csv")
        char = read_csv_series(root / case / "char_S_global_integral.csv")
        inter = read_csv_series(root / case / "intermediate_S_global_integral.csv")
        m0 = float(j.get("m_solid_initial", 0.0)) or 1.0
        def conv_at(t: float):
            w, c, i = (value_at(x, t) for x in (wood, char, inter))
            if None in (w, c, i):
                return None
            return 1.0 - (w + c + i) / m0
        data[case] = {
            "summary": j,
            "x1200": conv_at(FIXED_T),
            "ts1200": value_at(read_csv_series(root / case / "TS_center_point.csv"), FIXED_T),
        }

    print("| case | config | t_e10 (s) | t_e50 (s) | t_e90 (s) | t_last (s) | X_end | Y_end | Char_end | Inter_end | TS_center_max (K) | X@1200s |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case in CASES:
        d = data.get(case)
        if not d:
            continue
        j = d["summary"]
        x = j.get("X_end")
        y = None if x is None else 1.0 - float(x)
        fmt = lambda v, n=4: "—" if v is None else f"{float(v):.{n}f}"
        print(f"| {case} | {LABELS[case]} | {fmt(j.get('t_e10'),2)} | {fmt(j.get('t_e50'),2)} | "
              f"{fmt(j.get('t_e90'),2)} | {fmt(j.get('t_last'),1)} | {fmt(x)} | {fmt(y)} | "
              f"{fmt(j.get('Char_end'))} | {fmt(j.get('Intermediate_end'))} | "
              f"{fmt(j.get('TS_center_max'),2)} | {fmt(d['x1200'])} |")

    def delta(a: str, b: str, key: str, fixed: bool = False):
        da, db = data.get(a), data.get(b)
        if not da or not db:
            return
        va = da["x1200"] if fixed else da["summary"].get(key)
        vb = db["x1200"] if fixed else db["summary"].get(key)
        if va in (None, 0) or vb is None:
            return
        print(f"{a} -> {b}: {key}{'@'+str(int(FIXED_T))+'s' if fixed else ''} {float(va):.4f} -> {float(vb):.4f}, "
              f"relative {(float(vb)/float(va)-1)*100:+.2f} %")

    print()
    print("Spatial refinement (same dt/dx^2, compare t_e50 / X@1200s):")
    delta("ext_dx10", "ext_dx08", "t_e50")
    delta("ext_dx10", "ext_dx08", "x", fixed=True)
    if "fine_dx05" in data:
        delta("ext_dx08", "fine_dx05", "x", fixed=True)
        delta("ext_dx10", "fine_dx05", "x", fixed=True)
    print()
    print("Temporal refinement at fixed 1.0 mm grid:")
    delta("ext_dx10", "sep_dx10_dt125", "t_e50")
    delta("ext_dx10", "sep_dx10_dt125", "x", fixed=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
