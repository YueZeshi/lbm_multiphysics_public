"""Unified system-test entry: run L1 connectivity matrix and/or L2 benchmarks.

Two layers, one command:

    --level 1   L1 connectivity/stability matrix (54 combos)  -> matrix_report.md
    --level 2   L2 analytical validation suite (24 cases)     -> benchmark_report.md
    --level 12  both (default)

Filter args are forwarded to whichever layer runs, so coverage is limited at
the same place:
    python scripts/run_system_tests.py --level 2 --modules scalar
    python scripts/run_system_tests.py --level 12 --formats 2d ax
    python scripts/run_system_tests.py --level 1 --streaming ab --steps 100

`--scope` (L2 only) auto-selects modules from git diff.
A combined markdown report is written to <out>/system_test_report.md.
"""
import argparse
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "output_system_test")

# forwardable filters: (dest, nargs, choices)
FILTER_ARGS = [
    ("modules", "+", ["flow", "scalar", "chemical", "poro", "radiation",
                      "thermochemical"]),
    ("formats", "+", ["2d", "ax", "3d"]),
    ("streaming", "+", ["ab", "aa", "slbm"]),
]


def _run_layer(script, extra_args, out, log_name):
    cmd = [sys.executable, os.path.join("scripts", script),
           "--out", out, *extra_args]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["TI_CPU_MULTI_THREAD"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    print(f"\n=== LAYER: {script} {' '.join(extra_args)} ===")
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=REPO, env=env, encoding="utf-8",
                       errors="replace")
    wall = time.perf_counter() - t0
    print(f"--- {script} finished in {wall:.0f}s (rc={p.returncode}) ---")
    return p.returncode, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="12", choices=["1", "2", "12"],
                    help="1=L1 matrix, 2=L2 benchmarks, 12=both (default)")
    ap.add_argument("--steps", type=int, default=None,
                    help="forwarded to L1 (L2 fixes its own physics)")
    ap.add_argument("--resume", action="store_true",
                    help="skip cached results in each layer")
    ap.add_argument("--scope", action="store_true",
                    help="L2: auto-select modules from git diff")
    ap.add_argument("--out", default=OUT_DIR)
    for dest, nargs, choices in FILTER_ARGS:
        ap.add_argument(f"--{dest}", nargs=nargs, default=None, choices=choices)
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would run without executing")
    args = ap.parse_args()

    l1_extra, l2_extra = [], []
    for dest, _nargs, _choices in FILTER_ARGS:
        val = getattr(args, dest)
        if val:
            l1_extra += [f"--{dest}", *val]
            l2_extra += [f"--{dest}", *val]
    if args.steps is not None:
        l1_extra += ["--steps", str(args.steps)]
    if args.resume:
        l1_extra += ["--resume"]
        l2_extra += ["--resume"]
    if args.scope:
        l2_extra += ["--scope"]

    os.makedirs(args.out, exist_ok=True)
    l1_out = os.path.join(args.out, "matrix")
    l2_out = os.path.join(args.out, "bench")

    run_l1 = args.level in ("1", "12")
    run_l2 = args.level in ("2", "12")
    print(f"=== Unified system tests: level={args.level} "
          f"(L1={run_l1}, L2={run_l2}) ===")
    print(f"  L1 filter: {' '.join(l1_extra) or '(none)'}")
    print(f"  L2 filter: {' '.join(l2_extra) or '(none)'}")

    if args.dry_run:
        if run_l1:
            print(f"  would run: system_test_matrix.py --out {l1_out} "
                  f"{' '.join(l1_extra)}")
        if run_l2:
            print(f"  would run: benchmark_suite.py --out {l2_out} "
                  f"{' '.join(l2_extra)}")
        return 0

    rcs = []
    if run_l1:
        rc, _ = _run_layer("system_test_matrix.py", l1_extra, l1_out,
                           "run_l1.log")
        rcs.append(("L1 matrix", rc))
    if run_l2:
        rc, _ = _run_layer("benchmark_suite.py", l2_extra, l2_out,
                           "run_l2.log")
        rcs.append(("L2 benchmarks", rc))

    # ── combined report ──
    lines = [
        "# Unified System Test Report",
        "",
        f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- Level: {args.level} (L1=connectivity, L2=analytical)",
        f"- Filter: modules={getattr(args, 'modules') or 'all'} "
        f"formats={getattr(args, 'formats') or 'all'} "
        f"streaming={getattr(args, 'streaming') or 'all'} "
        f"steps={args.steps or 'default'} resume={args.resume} "
        f"scope={args.scope}",
        "",
    ]
    for name, (md_rel, title) in {
        "L1 matrix": ("matrix/system_test_report.md", "## L1 — Connectivity Matrix"),
        "L2 benchmarks": ("bench/benchmark_report.md", "## L2 — Analytical Benchmarks"),
    }.items():
        md_path = os.path.join(args.out, md_rel)
        lines.append(title)
        lines.append("")
        if os.path.exists(md_path):
            body = open(md_path, encoding="utf8").read()
            # drop the original H1 + date header, keep from the summary line
            parts = body.split("\n\n", 1)
            lines.append(parts[1].strip() if len(parts) > 1 else body)
        else:
            lines.append(f"_{name} report not found (layer not run?)_")
        lines.append("")

    report = os.path.join(args.out, "system_test_report.md")
    with open(report, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n=== Summary of layers: ===")
    for name, rc in rcs:
        print(f"  {name}: rc={rc}")
    print(f"Combined report: {report}")
    return 0 if all(rc == 0 for _n, rc in rcs) else 1


if __name__ == "__main__":
    sys.exit(main())
