#!/usr/bin/env python3
"""Run the full pytest suite with isolated subprocesses, batching Taichi-free modules.

WHY
---
On low-memory devices (including WSL VMs with a small cap, see CONTRIBUTING.md) a
single `pytest tests/` process accumulates Taichi JIT-compiled kernels + the C++
field memory pool across every test module and never returns that high-water mark
to the OS, so a full run can drift toward the memory ceiling and trip OOM / the
"闪退". Shrinking grids does NOT fix this — Taichi kernel compilation is
shape-agnostic, so grid size barely moves peak memory. The real fix is to never
hold more than one *Taichi* module's footprint at a time.

The original harness ran every module in its OWN subprocess. That is still true
for every module that touches Taichi or a solver. Two structural savings were
added without changing a single pytest node id:

1. One `--collect-only` pre-pass drops modules with no test selected by the
   current `-m` expression (e.g. slow modules in the default lane). They used
   to cost a full process launch each just to report "no tests".
2. Modules that are provably static (file/subprocess gates — no in-process
   Taichi state) are batched `--batch-size` at a time into a shared pytest
   process.

A failing batch is replayed module-by-module, so attribution stays exact and
the flaky rerun policy (R60) still applies to the individual module. A failed
or unparsable collect pass falls back to running every module — never silently
drops coverage.

Usage
-----
    python scripts/run_tests_serialized.py                # full suite
    python scripts/run_tests_serialized.py tests/flow     # a directory
    python scripts/run_tests_serialized.py --lane daily   # named lane (see pytest_lanes.py)
    python scripts/run_tests_serialized.py -m 'not slow'  # raw pytest expression
    python scripts/run_tests_serialized.py --batch-size 1 # old one-module-per-process
    python scripts/run_tests_serialized.py -j auto         # parallelism from CPU/RAM/thermal
    python scripts/run_tests_serialized.py --profile-out profile.json --top 30

Named lanes (scripts/pytest_lanes.py is the single table; do NOT hand-write a
tautology like `-m 'slow or not slow'` — it silently drags the sweep ladders in):

    fast    not slow              daily   slow and not sweep
    sweep   sweep                 all     not sweep          <- no ladders
    every   slow or not slow      <- genuinely everything, ladders included

`-j auto` (see `serial_plan.auto_jobs`) reads core count, available RAM and the
thermal guard, prints one reason per cap, and parallelises ONLY static batches:
Taichi/solver batches stay serial because concurrent Taichi processes can hang
or crash (R07). An explicit `-j N` keeps the older all-batches behaviour.

Timing profile
--------------
Per-module seconds come from pytest's JUnit XML `time` attributes (test time,
not process startup) so before/after batching stays comparable. The printed
table is ranked by seconds — a 115-item pure-Python config module is free; a
20-item JIT module can be minutes. `--profile-out FILE` writes JSON in the
same shape as before (lane / total_seconds / modules[{module,seconds,status,
attempts}]).

Exit code: 0 = all modules passed; 1 = at least one module had failures.
Modules with no tests (e.g. __main__-only scripts) are skipped silently.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"

from serial_plan import (  # noqa: E402  (same dir; runner keeps the CLI)
    collect_selected_modules,
    module_classname,
    module_key,
    plan_batches,
    plan_modules,
    resolve_jobs,
)
import pytest_lanes  # noqa: E402  (named-lane table; --lane is sugar for -m)

# Paths that are not pytest test modules (dev scripts, docs, archives).


def preflight_gate(skip: bool = False) -> None:
    """Refuse to run the suite if the VM is too close to global_oom.

    The whole point of the serialized runner is to stay under 3GB, but that only
    works if the VM has headroom to begin with. If Committed_AS is already near
    the commit limit (e.g. several local gateways are alive), even the first
    module's JIT can trip mechanism-B flash-exit. Early, cheap abort.
    """
    if skip:
        return
    _ROOT = ROOT
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from LBM.run.preflight import check_wslconfig_memory, read_meminfo

    snap = read_meminfo()
    if snap is None:
        return  # unsupported platform: nothing to guard
    if snap.wslconfig_memory_ok is None:
        snap.wslconfig_memory_ok = check_wslconfig_memory()

    # The test suite is not a single grid — gate purely on current VM pressure
    # plus the known worst-case single-module JIT footprint.
    from LBM.run.preflight import assess

    res = assess(
        dim=3, nx=50, ny=50, nz=50,  # representative 3D worst case
        thermal=True, porous=True, n_species=2,
        snapshot=snap,
    )
    if res.verdict.name == "BLOCK":
        print("\n[ERROR] Preflight BLOCKED the serialized test suite:", file=sys.stderr)
        for r in res.reasons:
            print(f"   - {r}", file=sys.stderr)
        for s in res.suggestions:
            print(f"   SUGGEST: {s}", file=sys.stderr)
        print("   (free memory first, or pass --skip-preflight to force)", file=sys.stderr)
        raise SystemExit(res.exit_code)
    if res.verdict.name == "WARN":
        print(f"[WARN] Preflight WARNING ({res.reasons[0]}) — continuing, watch for OOM.",
              file=sys.stderr)


def parse_junit(xml_path: Path, batch: list[Path]) -> dict[str, dict]:
    """Aggregate JUnit testcases into one record per module, keyed by classname.

    A test class produces `module.Class` — matched by prefix so attribution
    survives parametrize ids and nested classes. Unmatched cases are ignored;
    the subprocess exit code remains the authoritative overall pass/fail.
    """
    out: dict[str, dict] = {}
    names = {module_classname(m): m for m in batch}
    try:
        tree = ET.parse(xml_path)
    except (OSError, ET.ParseError):
        return {module_key(m): {"tests": 0, "failures": 0, "seconds": 0.0}
                for m in batch}
    for case in tree.iter("testcase"):
        cls = case.get("classname", "")
        mod = names.get(cls)
        if mod is None:                       # module.Class case
            for known in names:
                if cls.startswith(known + "."):
                    mod = names[known]
                    break
        if mod is None:
            continue
        key = module_key(mod)
        rec = out.setdefault(key, {"tests": 0, "failures": 0, "seconds": 0.0})
        rec["tests"] += 1
        try:
            rec["seconds"] += float(case.get("time", "0"))
        except ValueError:
            pass
        if list(case.iter("failure")) or list(case.iter("error")):
            rec["failures"] += 1
    for m in batch:
        out.setdefault(module_key(m), {"tests": 0, "failures": 0, "seconds": 0.0})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="*", default=None,
                    help="root(s) to scan for test modules — a directory, a single "
                         "file, or several of each (default: tests/). Multiple "
                         "targets are what scripts/select_tests.py --run hands over: "
                         "the lanes a change can actually break.")
    ap.add_argument("-m", "--markexpr", default=None,
                    help="pytest marker expression, e.g. 'not slow'.  Prefer "
                         "--lane: a hand-typed tautology like 'slow or not slow' "
                         "also drags the sweep ladders in (see pytest_lanes.py).")
    ap.add_argument("--lane", default=None, choices=sorted(pytest_lanes.LANES),
                    help="named lane from scripts/pytest_lanes.py (default: the "
                         "pyproject addopts baseline = fast).  Mutually "
                         "exclusive with -m.")
    ap.add_argument("--pytest-args", default="",
                    help="extra raw pytest args passed to each module invocation")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="skip the memory preflight gate (not recommended)")
    ap.add_argument("--no-retry", action="store_true",
                    help="disable the one automatic rerun of failed modules "
                         "(AGENTS policy: flaky Taichi/DLL crashes on this "
                         "Windows machine must be rerun once before a module "
                         "is judged truly failing)")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="static modules per pytest subprocess (default 8; 1 = "
                         "the original one-module-per-process behaviour). "
                         "Taichi/solver modules are never batched.")
    ap.add_argument("--no-collect-prepass", action="store_true",
                    help="skip the collect-only pass that drops modules with no "
                         "tests selected by the current -m expression (it costs "
                         "one cheap subprocess but saves one launch per dead module)")
    ap.add_argument("--top", type=int, default=20,
                    help="rows of the slowest-modules table (0 = print all)")
    ap.add_argument("--profile-out", default=None,
                    help="write the per-module timing profile as JSON here")
    ap.add_argument("-j", "--jobs", default="1",
                    help="batches to run concurrently, each still in its OWN "
                         "subprocess (default 1 = strictly serial). `auto` reads "
                         "CPU cores, available RAM and the thermal guard (R92), "
                         "printing one reason per cap (see auto_jobs); isolation "
                         "is unchanged either way. A number keeps the explicit "
                         "behaviour, capped only by common sense.")
    args = ap.parse_args()

    if args.lane and args.markexpr:
        print("--lane and -m are mutually exclusive; pass one.", file=sys.stderr)
        return 2
    markexpr = (pytest_lanes.marker_for(args.lane) if args.lane
                else args.markexpr)
    lane = pytest_lanes.lane_name(markexpr)

    preflight_gate(skip=args.skip_preflight)

    roots = args.path or [str(TESTS)]
    modules, missing = plan_modules(roots)
    for raw in missing:
        print(f"No such test path: {raw}", file=sys.stderr)
    if missing:
        return 2
    if not modules:
        print(f"No test modules found under {', '.join(roots)}", file=sys.stderr)
        return 2

    sys.path.insert(0, str(ROOT / "scripts"))
    from workspace_tmp import scratch_dir

    all_modules = modules
    dead: list[Path] = []
    if not args.no_collect_prepass:
        selected = collect_selected_modules(roots, markexpr, args.pytest_args)
        if selected is not None:
            live = {m for m in modules
                    if module_key(m).replace("\\", "/") in selected}
            # A module with zero selected tests still gets a no-tests row, but
            # costs no launch — the collect pass already proved it is empty.
            dead = [m for m in modules if m not in live]
            modules = [m for m in modules if m in live]

    junit_dir = scratch_dir("serial_junit", fresh=True)
    idx_of = {p: i for i, p in enumerate(all_modules, 1)}
    batches = plan_batches(modules, args.batch_size)
    batched = sum(len(b) for b in batches if len(b) > 1)
    print(f"Serialized suite: {len(all_modules)} test modules under "
          f"{', '.join(roots)} → {len(batches)} processes "
          f"({batched} static modules batched, {len(modules) - batched} isolated, "
          f"{len(dead)} with no selected tests skipped)\n")

    passed: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    flaky_passed: list[str] = []

    def pytest_cmd(paths: list[Path], xml: Path) -> list[str]:
        cmd = [sys.executable, "-m", "pytest", *(str(p) for p in paths),
               "-q", "--tb=short", f"--junitxml={xml}"]
        if markexpr:
            cmd += ["-m", markexpr]
        if args.pytest_args:
            cmd += args.pytest_args.split()
        return cmd

    def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
        # Encoding must be stated: on Windows `text=True` decodes with the
        # locale, and this machine's locale is GBK. A child printing UTF-8
        # bytes raised UnicodeDecodeError inside the reader threads and wedged
        # the whole suite (AGENTS R08 / merge_orphan_call_scan). errors="replace"
        # so no stray byte can be read as a failure or a hang.
        return subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")

    def run_batch(bnum: int, batch: list[Path]) -> list[dict]:
        """One process for a batch; replay failing modules solo for attribution."""
        xml = junit_dir / f"batch_{bnum:04d}.xml"
        cmd = pytest_cmd(batch, xml)
        t0 = time.perf_counter()
        proc = run_cmd(cmd)
        wall = time.perf_counter() - t0
        parsed = parse_junit(xml, batch)
        solo_only = len(batch) == 1

        recs: list[dict] = []
        for mod in batch:
            key = module_key(mod)
            info = parsed[key]
            bad = info["failures"] > 0
            # A native crash can leave no XML at all — treat the batch exit as
            # a failure for every member and let the solo replay attribute it.
            if proc.returncode not in (0, 5) and not solo_only and info["tests"] == 0:
                bad = True
            status = ("no-tests" if info["tests"] == 0 else
                      "fail" if bad else "pass")
            attempts = 1
            if bad and not args.no_retry:
                attempts = 2
                solo_xml = junit_dir / f"solo_{idx_of[mod]:04d}.xml"
                solo = run_cmd(pytest_cmd([mod], solo_xml))
                solo_info = parse_junit(solo_xml, [mod])[key]
                if solo.returncode == 0 and solo_info["failures"] == 0:
                    status = "flaky-pass"
                else:
                    status = "fail"
            # Process startup is attributed evenly; JUnit test time stays exact
            # in `test_seconds`, so the profile is still comparable pre/post batch.
            share = wall / len(batch)
            recs.append({"module": key, "index": idx_of[mod],
                         "seconds": round(info["seconds"] + share, 2),
                         "status": status, "attempts": attempts,
                         "tail": ""})
        return recs

    jobs, job_reasons = resolve_jobs(str(args.jobs))
    auto_scope = str(args.jobs).strip().lower() == "auto"
    print(f"[jobs] {jobs} ({'; '.join(job_reasons)})")
    if jobs > 1:
        if auto_scope:
            # R07: concurrent Taichi module processes can hang or crash, so
            # `auto` parallelises ONLY static batches (they hold no in-process
            # Taichi state); every isolated solver module stays serial.
            print(f"  (auto: up to {jobs} STATIC batches concurrently; "
                  "Taichi/solver batches stay serial per R07)")
        else:
            print(f"  (running {jobs} batches concurrently, one subprocess each; "
                  "isolation unchanged, failures replayed solo for attribution)")
    indexed = list(enumerate(batches, 1))
    static_batches = [(i, b) for i, b in indexed if len(b) > 1]
    isolated_batches = [(i, b) for i, b in indexed if len(b) == 1]
    records: list[dict] = []
    if auto_scope:
        if static_batches:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                futures = [pool.submit(run_batch, i, b) for i, b in static_batches]
                records.extend(r for fut in futures for r in fut.result())
        for i, b in isolated_batches:          # strictly serial, always
            records.extend(run_batch(i, b))
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(run_batch, i, b) for i, b in indexed]
            records = [r for fut in futures for r in fut.result()]
    records.extend({"module": module_key(m), "index": idx_of[m],
                    "seconds": 0.0, "status": "no-tests", "attempts": 1,
                    "tail": ""} for m in dead)
    # Submission order is stable, but modules inside a batch keep their own
    # global index — restore the original module order for output and profile.
    records.sort(key=lambda r: r["index"])

    for rec in records:
        label = f"[{rec['index']}/{len(all_modules)}] {rec['module']}"
        status, secs, att = rec["status"], rec["seconds"], rec["attempts"]
        if status == "no-tests":
            skipped.append(rec["module"])
            print(f"--- {label}\n    no tests, skipped\n", flush=True)
        elif status == "flaky-pass":
            flaky_passed.append(rec["module"])
            print(f"--- {label}\n    FLAKY-PASS on rerun ({secs:.1f}s)\n", flush=True)
        elif status == "pass":
            passed.append(rec["module"])
            print(f"--- {label}\n    PASS  ({secs:.1f}s)\n", flush=True)
        else:
            failed.append(rec["module"])
            print(f"--- {label}\n    FAIL ({secs:.1f}s)"
                  + (" [reran]" if att > 1 else "") + "\n", flush=True)

    timings = [{k: r[k] for k in ("module", "seconds", "status", "attempts")}
               for r in records]
    timings.sort(key=lambda r: -r["seconds"])
    total_s = sum(r["seconds"] for r in timings)
    shown = timings if args.top <= 0 else timings[:args.top]
    print("\n" + "=" * 60)
    print(f"slowest modules (lane: {lane} = -m {markexpr or '(addopts: not slow)'}; "
          f"total {total_s:.0f}s over {len(timings)} modules, "
          f"{len(batches)} processes)"
          + (f" — top {args.top}" if args.top > 0 else ""))
    print(f"{'seconds':>9s} {'share':>6s}  {'status':11s} module")
    for r in shown:
        share = r["seconds"] / total_s * 100 if total_s else 0.0
        print(f"{r['seconds']:9.1f} {share:5.1f}%  {r['status']:11s} {r['module']}"
              + (" [reran]" if r["attempts"] > 1 else ""))
    if args.profile_out:
        Path(args.profile_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.profile_out).write_text(json.dumps(
            {"lane": lane, "total_seconds": round(total_s, 1),
             "modules": timings}, indent=2), encoding="utf-8")
        print(f"wrote profile: {args.profile_out}")

    print("=" * 60)
    print(f"PASS: {len(passed)}   FLAKY-PASS: {len(flaky_passed)}   "
          f"SKIP: {len(skipped)}   FAIL: {len(failed)}   "
          f"(total {len(all_modules)})")
    if flaky_passed:
        print("Flaky-passed on rerun (passed solo, failed once in-suite):")
        for s in flaky_passed:
            print(f"  - {s}")
    if skipped:
        print("Skipped (no tests):")
        for s in skipped:
            print(f"  - {s}")
    if failed:
        print("\nFailed modules:")
        for f in failed:
            print(f"  - {f}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
