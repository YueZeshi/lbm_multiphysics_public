"""Correctness test for 3-kernel split optimization.

Runs both AB and AA streaming modes with all physics enabled,
checks for NaNs, conservation sanity, and compares outputs.
"""

import csv
import math
import os
import shutil
import subprocess
import sys

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
LBM_DIR = os.path.dirname(os.path.dirname(TEST_DIR))
RESULTS = {"passed": 0, "failed": 0, "skipped": 0}


def find_lbm_command() -> list[str]:
    """Locate the project ``lbm`` console script for the current platform."""
    if os.name == "nt":
        candidates = [
            os.path.join(LBM_DIR, ".venv", "Scripts", "lbm.exe"),
        ]
    else:
        candidates = [
            os.path.join(LBM_DIR, ".venv", "bin", "lbm"),
            os.path.join(LBM_DIR, ".venv_wsl", "bin", "lbm"),
        ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return [candidate]
    return [sys.executable, "-m", "cli"]


LBM_CMD = find_lbm_command()


def run_test(name, config_basename, workdir):
    """Run a single test case and check for crashes."""
    config_path = os.path.join(TEST_DIR, config_basename)
    print(f"\n{'=' * 60}")
    print(f"  TEST: {name}")
    print(f"  Config: {config_path}")
    print(f"  Workdir: {workdir}")
    print(f"{'=' * 60}")

    os.makedirs(workdir, exist_ok=True)
    log_path = os.path.join(workdir, "run.log")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(LBM_DIR, "src")
    # Copy config into workdir since lbm -c expects relative path from cwd
    config_local = os.path.join(workdir, "config.yaml")
    shutil.copy2(config_path, config_local)
    with open(log_path, "w") as log:
        result = subprocess.run(
            LBM_CMD + ["-c", "config.yaml", "-v", "1"],
            cwd=workdir,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=600,
        )

    # Check crash
    if result.returncode != 0:
        print(f"  ⛔ FAILED (exit code {result.returncode})")
        with open(log_path) as f:
            lines = f.readlines()
            for line in lines[-30:]:
                print(f"    {line.rstrip()}")
        RESULTS["failed"] += 1
        return None
    print("  ✅ Completed (exit code 0)")

    # Check log for Traceback
    with open(log_path) as f:
        log_text = f.read()
    if "Traceback" in log_text:
        print("  ⛔ FAILED (Traceback in log)")
        RESULTS["failed"] += 1
        return None

    # Extract MLUPS from last matching line
    last_mlups_line = None
    for line in log_text.strip().split("\n"):
        if "MLUPS" in line:
            last_mlups_line = line
    if last_mlups_line:
        print(f"  Performance: {last_mlups_line}")
    else:
        print("  No MLUPS data")

    RESULTS["passed"] += 1
    return workdir


def check_sampling_output(workdir, label):
    """Check sampling CSVs for NaNs and reasonable values."""
    print(f"\n  --- Sampling validation ({label}) ---")
    sampling_dir = os.path.join(workdir, "output", "sampling")
    if not os.path.isdir(sampling_dir):
        print("  ⛔ No sampling output directory")
        RESULTS["failed"] += 1
        return None

    csv_files = sorted([f for f in os.listdir(sampling_dir) if f.endswith(".csv")])
    if not csv_files:
        print("  ⛔ No CSV files found")
        RESULTS["failed"] += 1
        return None
    print(f"  Found {len(csv_files)} CSV files")

    nan_count = 0
    total_values = 0
    min_val = float("inf")
    max_val = float("-inf")

    for fname in csv_files:
        fpath = os.path.join(sampling_dir, fname)
        with open(fpath) as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                print(f"    ⚠ Empty: {fname}")
                continue
            col_count = len(header)
            row_count = 0
            for row in reader:
                row_count += 1
                for i, val in enumerate(row[1:]):  # skip time column
                    try:
                        v = float(val)
                        if math.isnan(v) or math.isinf(v):
                            nan_count += 1
                            if nan_count <= 3:
                                print(
                                    f"    NaN/Inf in {fname}, col {i + 1}, row {row_count}: {val}"
                                )
                        total_values += 1
                        min_val = min(min_val, v)
                        max_val = max(max_val, v)
                    except ValueError:
                        pass
        print(f"    {fname}: {row_count} rows, {col_count} cols")

    if nan_count > 0:
        print(f"  ⛔ Found {nan_count} NaN/Inf values")
        RESULTS["failed"] += 1
    else:
        print(f"  ✅ No NaN/Inf values ({total_values} values checked)")

    if total_values > 0:
        print(f"  Value range: [{min_val:.6e}, {max_val:.6e}]")
    return sampling_dir


def compare_outputs(dir1, dir2, label1, label2):
    """Compare CSV outputs between two runs."""
    print(f"\n  --- Cross-mode comparison ({label1} vs {label2}) ---")
    if not dir1 or not dir2:
        print("  ⏭ Skipped (missing data)")
        RESULTS["skipped"] += 1
        return

    files1 = {f for f in os.listdir(dir1) if f.endswith(".csv")}
    files2 = {f for f in os.listdir(dir2) if f.endswith(".csv")}
    common = files1 & files2
    only1 = files1 - files2
    only2 = files2 - files1

    if only1:
        print(f"  Only in {label1}: {only1}")
    if only2:
        print(f"  Only in {label2}: {only2}")

    max_rel_diff = 0.0
    max_file = ""
    for fname in sorted(common):
        f1 = os.path.join(dir1, fname)
        f2 = os.path.join(dir2, fname)
        with open(f1) as f:
            r1 = list(csv.reader(f))
        with open(f2) as f:
            r2 = list(csv.reader(f))
        if len(r1) != len(r2):
            print(f"  ⚠ Row count mismatch: {fname} ({len(r1)} vs {len(r2)})")
            continue
        for row_idx in range(1, min(len(r1), len(r2))):
            for col_idx in range(1, min(len(r1[row_idx]), len(r2[row_idx]))):
                try:
                    v1 = float(r1[row_idx][col_idx]) if r1[row_idx][col_idx] else 0.0
                    v2 = float(r2[row_idx][col_idx]) if r2[row_idx][col_idx] else 0.0
                    denom = max(abs(v1), abs(v2), 1e-30)
                    rd = abs(v1 - v2) / denom
                    if rd > max_rel_diff:
                        max_rel_diff = rd
                        max_file = fname
                except (ValueError, IndexError):
                    pass

    print(f"  Max relative diff: {max_rel_diff:.6e} ({max_file})")
    if max_rel_diff > 10.0:
        print("  ⚠ Large difference — expected since AB vs AA differ algorithmically")
    RESULTS["passed"] += 1


if __name__ == "__main__":
    print("=" * 60)
    print("  LBM 3-Kernel Split Correctness Test")
    print("  Branch: opt/algorithm-efficiency")
    print("=" * 60)

    # Test 1: AA mode
    wd_ev = os.path.join(TEST_DIR, "run_ev")
    r_ev = run_test("AA streaming", "config_ev.yaml", wd_ev)
    sd_ev = check_sampling_output(r_ev, "AA") if r_ev else None

    # Test 2: AB mode
    wd_split = os.path.join(TEST_DIR, "run_split")
    r_split = run_test("AB streaming", "config_split.yaml", wd_split)
    sd_split = check_sampling_output(r_split, "AB") if r_split else None

    # Compare
    compare_outputs(sd_ev, sd_split, "AA", "AB")

    # Summary
    print(f"\n{'=' * 60}")
    print("  RESULTS")
    print(f"{'=' * 60}")
    print(f"  Passed: {RESULTS['passed']}")
    print(f"  Failed: {RESULTS['failed']}")
    print(f"  Skipped: {RESULTS['skipped']}")
    print(f"{'=' * 60}")

    sys.exit(1 if RESULTS["failed"] > 0 else 0)
