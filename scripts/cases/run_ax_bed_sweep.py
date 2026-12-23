"""Run the ax thin-layer biomass sensitivity sweep, serially and resumably.

Why this file exists in version control
---------------------------------------
The batch this replaces was driven by `_tmp/run_ax_bed_sweep.sh`.  `_tmp/` is
gitignored (`.gitignore:84`), so when the sweep family was deleted as collateral
in the scalar-streaming-mode cleanup (67883d6d: "删 studies/ax_bed_sweep")
the driver went with it, and the design report's §8 "结果" was never filled.
Judgement evidence and the thing that produces it must live in tracked paths.

Behaviour, with the four traps from the design report §6 wired in
----------------------------------------------------------------
1. **No `--verify`.** Verify mode silently disables the sampler (registration is
   still logged, no directory is created) -- a leg can finish rc=0 and leave no
   CSVs.  Production mode only.
2. **No wholesale clearing.** `clear: false` is generated into every leg; the
   sampler opens CSVs with mode="w" unless `--restart`, so a re-run truncates and
   rewrites rather than calling `shutil.rmtree`, which the host safe-delete hook
   blocks once 50 files/turn is exhausted (rc=1, looks like a config failure).
3. **No `nohup ... &`.** This script is a plain serial loop; run it under the
   host's background mechanism.  A previous batch lost 8 of 11 legs to a
   backgrounded process group that vanished.
4. **Progress is read from the log's MLUPS/eta, not from CSV line counts** --
   sampling CSVs are not flushed per row, so "one line" does not mean "one step".

Per leg, after the run, the script checks finiteness over every CSV (a leg that
NaNs at t=12 s must not be reported as a 90 s result), records the last sampled
time, and appends to a manifest.  Resume: a leg whose wood CSV already reaches
the configured endTime with finite values is skipped unless `--force`.

    python scripts/cases/run_ax_bed_sweep.py --dry-run
    python scripts/cases/run_ax_bed_sweep.py                 # all 11, serial
    python scripts/cases/run_ax_bed_sweep.py --legs ref,dp1  # subset
    python scripts/cases/run_ax_bed_sweep.py --force
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import ruamel.yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / "configs" / "studies" / "ax_bed_sweep"
LOG_DIR = REPO / "_tmp" / "ax_bed_sweep_logs"
MANIFEST = REPO / "_tmp" / "ax_bed_sweep_manifest.json"

# Fixed order: control first (every other leg is read as a delta against it),
# then one axis at a time so an interrupted batch still yields complete axes.
ORDER = ["ref", "jet_lo", "jet_hi", "dp1", "dp4", "eps85", "eps95",
         "ramp15", "ramp8", "ramp3", "T1073"]

SERIAL_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
    "PYTHONIOENCODING": "utf-8",
}


def _end_time(cfg_path: Path) -> float:
    yaml = ruamel.yaml.YAML(typ="safe")
    cfg = yaml.load(cfg_path.read_text(encoding="utf-8"))
    return float(cfg["timeControl"]["endTime"])


def _sampling_dir(cfg_path: Path) -> Path:
    yaml = ruamel.yaml.YAML(typ="safe")
    cfg = yaml.load(cfg_path.read_text(encoding="utf-8"))
    return REPO / str(cfg["sampling"]["output_dir"])


def _csv_complete(leg: str, end_time: float) -> tuple[bool, str]:
    """Did this leg already produce a full, finite time history?"""
    d = _sampling_dir(CONFIG_DIR / f"{leg}.yaml")
    wood = d / "wood_global_integral.csv"
    if not wood.exists():
        return False, "no wood CSV"
    last_t, bad = None, None
    with wood.open(encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            try:
                last_t = float(row.get("t (s)") or row.get("t") or "nan")
            except (TypeError, ValueError):
                continue
            if math.isnan(last_t):
                bad = "NaN time column"
    if bad:
        return False, bad
    if last_t is None:
        return False, "empty wood CSV"
    if last_t < end_time - 0.6:
        return False, f"history ends at t={last_t:.1f}s < {end_time:.1f}s"
    # finite check across every series, not just wood
    for p in sorted(d.glob("*.csv")):
        with p.open(encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                for k, v in row.items():
                    if k in (None, "t (s)", "t"):
                        continue
                    try:
                        f = float(v)
                    except (TypeError, ValueError):
                        continue
                    if math.isnan(f) or math.isinf(f):
                        return False, f"non-finite in {p.name} ({k})"
    return True, f"complete to t={last_t:.1f}s"


def _scan_log_for_performance(log_path: Path) -> dict:
    """MLUPS/eta come from the solver's own progress lines (design §6 trap 4)."""
    out = {"mlups_last": None, "steps_logged": None}
    if not log_path.exists():
        return out
    text = log_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        low = line.lower()
        if "mlups" in low:
            for tok in line.replace(",", " ").split():
                try:
                    out["mlups_last"] = float(tok)
                except ValueError:
                    continue
        if "step" in low and "/" in line:
            out["steps_logged"] = line.strip()[:120]
    return out


def run_leg(leg: str, timeout_s: int | None) -> dict:
    cfg = CONFIG_DIR / f"{leg}.yaml"
    if not cfg.exists():
        return {"leg": leg, "status": "missing-config"}
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{leg}.log"
    env = dict(os.environ, **SERIAL_ENV)
    cmd = [sys.executable, "-m", "cli", "-c", str(cfg.relative_to(REPO))]
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as fh:
        try:
            proc = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=fh,
                                  stderr=subprocess.STDOUT, timeout=timeout_s)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    wall = time.perf_counter() - t0
    done, note = _csv_complete(leg, _end_time(cfg))
    perf = _scan_log_for_performance(log_path)
    return {"leg": leg, "rc": rc, "wall_s": round(wall, 1),
            "complete": done, "note": note, "log": str(log_path.relative_to(REPO)),
            "mlups_last": perf["mlups_last"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--legs", default=None, help="comma list; default all 11 in ORDER")
    ap.add_argument("--force", action="store_true", help="re-run complete legs")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only")
    ap.add_argument("--timeout-s", type=int, default=4 * 3600,
                    help="per-leg wall clock limit (default 4 h)")
    args = ap.parse_args(argv)

    legs = ORDER if not args.legs else [s.strip() for s in args.legs.split(",")]
    unknown = [l for l in legs if not (CONFIG_DIR / f"{l}.yaml").exists()]
    if unknown:
        print(f"NO TEETH: legs without config: {unknown} -- generate first with "
              f"scripts/cases/gen_ax_bed_sweep.py")
        return 1

    plan = []
    for leg in legs:
        end = _end_time(CONFIG_DIR / f"{leg}.yaml")
        done, note = _csv_complete(leg, end)
        plan.append((leg, end, done, note))

    print(f"legs            : {len(plan)}")
    print(f"config dir      : {CONFIG_DIR.relative_to(REPO)}")
    print(f"log dir         : {LOG_DIR.relative_to(REPO)} (gitignored; the numbers "
          f"that matter land in the report + analyzer output)")
    for leg, end, done, note in plan:
        print(f"  {leg:<8} endTime={end:>5.1f}s  {'SKIP ' + note if done and not args.force else note}")
    if args.dry_run:
        print("\n[dry-run] nothing executed")
        return 0

    results = []
    for leg, end, done, note in plan:
        if done and not args.force:
            print(f"[{leg}] complete already ({note}) -> skipped")
            results.append({"leg": leg, "status": "skipped", "note": note})
            continue
        print(f"[{leg}] running (90 s window, serial CPU)...", flush=True)
        r = run_leg(leg, args.timeout_s)
        r["status"] = "ok" if r.get("complete") else "incomplete"
        results.append(r)
        print(f"[{leg}] rc={r.get('rc')} wall={r.get('wall_s')}s "
              f"mlups={r.get('mlups_last')} complete={r.get('complete')} "
              f"({r.get('note')})", flush=True)
        MANIFEST.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    bad = [r["leg"] for r in results if r.get("status") not in ("ok", "skipped")]
    print(f"\ndone: {len(results) - len(bad)}/{len(results)} legs complete")
    if bad:
        print(f"incomplete legs: {bad}  (see {LOG_DIR.relative_to(REPO)})")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
