"""Merge per-format system-test reports into one unified 54-combo report.

The matrix runner (`system_test_matrix.py`) overwrites its report per run, so
after running each format separately (2d / ax / 3d) we merge the three
markdown tables into a single `system_test_report.md`.

Usage:
    python scripts/system_test_matrix.py --formats 2d  --steps 100 \
        --out output_system_test/r2d
    python scripts/system_test_matrix.py --formats ax  --steps 100 \
        --out output_system_test/rax
    python scripts/system_test_matrix.py --formats 3d  --steps 100 \
        --out output_system_test/r3d
    python scripts/merge_system_test_reports.py output_system_test/r2d \
        output_system_test/rax output_system_test/r3d \
        --out output_system_test/system_test_report.md
"""
import argparse
import os
import re
import time

ROW_RE = re.compile(r"^\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|")
HEADER_ROW = "| fmt | streaming | module | status | vmax | rho_mean | ts | species | wall_s |"


def parse_report(md_path):
    """Return {combo_id: row_string} from one report's table body."""
    rows = {}
    in_table = False
    with open(md_path, encoding="utf8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("| fmt |"):
                in_table = True
                continue
            if in_table and line.startswith("|-----"):
                continue
            if in_table:
                if not line.startswith("|"):
                    in_table = False
                    continue
                m = ROW_RE.match(line)
                if m:
                    combo = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                    rows[combo] = line
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report_dirs", nargs="+",
                    help="output dirs (or md files) to merge")
    ap.add_argument("--out", default="output_system_test/system_test_report.md")
    args = ap.parse_args()

    merged = {}
    for d in args.report_dirs:
        md = d if d.endswith(".md") else os.path.join(d, "system_test_report.md")
        if not os.path.exists(md):
            print(f"WARN: missing {md}")
            continue
        rows = parse_report(md)
        print(f"  {os.path.basename(d):24} {len(rows):2} rows  <- {md}")
        merged.update(rows)

    # deterministic order: fmt -> streaming -> module
    fmt_order = {"2d": 0, "ax": 1, "3d": 2}
    stream_order = {"ab": 0, "aa": 1, "slbm": 2}
    module_order = {"flow": 0, "scalar": 1, "radiation": 2, "chemical": 3,
                    "poro": 4, "thermochemical": 5}

    def key(item):
        combo, _row = item
        fmt, streaming, module = combo.split("-")
        return (fmt_order.get(fmt, 9), stream_order.get(streaming, 9),
                module_order.get(module, 9))

    lines = [
        "# System Test Matrix Report (unified)",
        "",
        f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- Combos: {len(merged)} (2D + ax + 3D) x (AB, AA, SLBM) x "
        f"(flow, scalar, radiation, chemical, poro, thermochemical)",
        "",
        HEADER_ROW,
        "|-----|-----------|--------|--------|------|----------|----|---------|--------|",
    ]
    n_ok = sum(1 for _c, r in merged.items() if "PASS" in r)
    n_unstable = sum(1 for _c, r in merged.items() if "UNSTABLE" in r)
    n_err = sum(1 for _c, r in merged.items() if "ERR" in r)
    for combo, row in sorted(merged.items(), key=key):
        lines.append(row)
    lines += ["", f"**Summary**: {n_ok} PASS, {n_unstable} UNSTABLE, "
                 f"{n_err} ERR (of {len(merged)})"]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n=== Merged: {n_ok} PASS, {n_unstable} UNSTABLE, {n_err} ERR "
          f"of {len(merged)} ===")
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
