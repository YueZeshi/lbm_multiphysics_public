#!/usr/bin/env python
"""Pick which test lanes a change actually needs — tiers by module, not "run all".

WHY THIS EXISTS
---------------
The slow lane is 759 items spread over 117 modules, and this repo runs one
subprocess per module (Taichi's JIT high-water mark is never returned, and the
DLL occasionally SIGSEGVs a long single process — AGENTS).  So suite wall time is
paid per *module*, and "trim the tests" mostly buys loss of protection.  The
productive lever is: run the lanes a change can actually break, and keep the
rest reachable.

RULES (deliberately conservative — under-testing is the expensive mistake here)
-------------------------------------------------------------------------------
* A change to shared code fans out to every format that consumes it.  Same-role
  arithmetic duplicated across 2D/3D/ax is this repo's most repeated bug class
  ("同一缺陷类要改两遍"), so `common/`, `util/constant`, `app.py`, `config/`,
  `run/` all pull all three format lanes.
* A format-only change runs that format's lane + the format-agnostic config/IO
  lanes (an ax-only key silently dying in 2D/3D is A4/A8/S10 territory).
* Unknown, unmapped, or deleted-with-no-mapping source path  =>  FULL lane, loudly.
  The selector never guesses its way into a smaller set.
* Docs/comments/`_tmp` changes => nothing (exit 77 = "no tests selected"), which
  the Makefile target treats as success, not as an error.

USAGE
-----
    python scripts/select_tests.py                        # working-tree diff vs HEAD
    python scripts/select_tests.py --ref HEAD~3           # a range
    python scripts/select_tests.py --staged
    python scripts/select_tests.py --files src/LBM/LBM_ax/_flow.py --explain
    python scripts/select_tests.py --tier daily --run     # execute via serialized runner
    python scripts/select_tests.py --json sel.json

Exit codes: 0 = selection produced; 77 = nothing to test (docs-only); 2 = bad args.
Tiers:  the named lanes from scripts/pytest_lanes.py (the single table shared
        with the runner and Makefile).  Do not hand-write the -m expressions:
        daily  = `slow and not sweep` (default when running)
        fast   = `not slow`
        sweep  = `sweep` (ladders / convergence orders / full grids)
        all    = `not sweep` (fast + daily, ladders EXCLUDED)
        every  = `slow or not slow` (everything, ladders included; alias `full`)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"

# Named lane -> pytest -m expression lives in ONE table (scripts/pytest_lanes.py),
# shared with the runner and the Makefile.  Never spell the expression here.
sys.path.insert(0, str(ROOT / "scripts"))
import pytest_lanes  # noqa: E402  (same dir; selector reads the single lane table)

# ── lanes: test paths per development module ───────────────────────────────
# Every directory under tests/ must be reachable from at least one lane, and
# every lane must be triggered by at least one source rule — both are asserted by
# tests/misc/test_select_tests_map.py, because a lane nothing selects is a silent
# coverage hole, which is the failure mode this whole tool exists to avoid.
LANES: dict[str, list[str]] = {
    "ax":        ["tests/axisym"],
    "2d":        ["tests/flow", "tests/scalar"],
    "3d":        ["tests/flow", "tests/scalar"],
    "config":    ["tests/misc", "tests/core"],
    "io_app":    ["tests/core", "tests/misc"],
    "geo":       ["tests/core", "tests/reference"],
    "udf":       ["tests/core", "tests/axisym"],
    "dpm":       ["tests/dpm"],
    "dem":       ["tests/dem"],
    "transport": ["tests/reference", "tests/scalar"],
    "particle1d": ["tests/particle1d"],
    "kernels":   ["tests/core", "tests/reference", "tests/flow"],
    "amr":       ["tests/amr"],
    "bench":     ["tests/bench"],
    "self":      ["tests/misc"],
}

# ── source path → lanes ───────────────────────────────────────────────────
# Ordered; first match wins, so put narrow rules above broad ones.
SOURCE_RULES: list[tuple[str, tuple[str, ...]]] = [
    (r"^src/LBM/LBM_ax/",            ("ax", "config")),
    (r"^src/LBM/LBM2D/",             ("2d", "config")),
    (r"^src/LBM/LBM3D/",             ("3d", "config")),
    (r"^src/LBM/GEO/",               ("geo", "config")),
    (r"^src/LBM/DPM/",               ("dpm",)),
    (r"^src/DEM/",                   ("dem",)),
    (r"^src/LBM/transport/",         ("transport",)),
    (r"^src/LBM/particle1d/",         ("particle1d",)),
    (r"^src/LBM/amr/",                ("amr",)),
    # shared bases: consumed by all three formats
    (r"^src/LBM/common/_udf\.py$|^src/LBM/common/_evolution_udf\.py$",
     ("udf", "ax", "2d", "3d")),
    (r"^src/LBM/common/",            ("ax", "2d", "3d", "config")),
    (r"^src/LBM/util/constant\.py$", ("ax", "2d", "3d")),       # clamp/tau/omega floors
    (r"^src/LBM/util/flag\.py$",     ("ax", "2d", "3d", "config")),
    (r"^src/LBM/util/",              ("kernels", "config")),
    (r"^src/LBM/config/",            ("config", "ax", "2d", "3d")),
    (r"^src/LBM/app\.py$",           ("io_app", "config", "ax", "2d", "3d")),
    (r"^src/LBM/run/",               ("io_app", "ax", "2d", "3d")),
    (r"^src/LBM/.*_eq\.py$",         ("kernels", "ax", "2d", "3d")),
    (r"^src/LBM/__init\.py$",        ("config", "io_app", "ax", "2d", "3d")),
    (r"^src/cli\.py$",               ("config", "io_app")),
    # tests themselves: run what changed, plus the selector's own guard
    (r"^tests/",                     ("self",)),
    # the acceptance battery: the judge and its harness are gated by
    # tests/core/test_lbdem_acceptance.py (lane "config"), and the V1 results come from
    # the particle1d module (lane "particle1d").  Placed above the generic
    # scripts/experiments rule, which would only run tests/misc.
    (r"^scripts/(experiments/lbdem_|experiments/particle1d_)", ("particle1d", "config")),
    # bench probes have their own gate module under tests/bench
    (r"^scripts/bench/",             ("bench",)),
    # instruments: their own gates live under tests/misc
    (r"^scripts/experiments/|^scripts/probe/", ("self",)),
    # the harnesses themselves: covered by their own guard test, not by every
    # solver lane (mapping them to "full" would make touching them unrunnable).
    (r"^scripts/(run_tests_serialized|select_tests|validate_physics)\.py$",
     ("self",)),
    (r"^(configs/|data/)",           ("config",)),
    (r"^(pyproject\.toml|uv\.lock|Makefile)$", ("config", "io_app", "self")),
]
# Paths that need no tests at all (docs, scratch, reports).
IGNORE_RE = re.compile(r"^(docs/|.*\.md$|_tmp|\.qoder/|frontend/|examples/|benchmarks/)")


def git_files(ref: str | None, staged: bool) -> list[str]:
    cmd = ["git", "diff", "--name-only"]
    if staged:
        cmd.append("--cached")
    elif ref:
        cmd.append(ref)
    p = subprocess.run(cmd + ["-z"], cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"git diff failed: {p.stderr.strip()}")
    return sorted(f for f in p.stdout.split("\0") if f.strip())


def classify(paths: list[str]) -> tuple[dict[str, list[str]], bool, list[str]]:
    """Return (file → lanes, full_lane_forced, reasons)."""
    lanes: set[str] = set()
    forced: list[str] = []
    per_file: dict[str, list[str]] = {}
    for f in paths:
        if IGNORE_RE.match(f):
            per_file[f] = []
            continue
        hit = next((rule for rule in SOURCE_RULES if re.match(rule[0], f)), None)
        if hit is None:
            # the conservative branch: unmapped => full lane, loudly
            forced.append(f)
            per_file[f] = ["<UNMAPPED>"]
            continue
        got = list(hit[1])
        if f.startswith("tests/"):                       # run the changed tests themselves
            own = str(Path(f).parent)
            if own not in got:
                got.append(own)
        per_file[f] = got
        lanes.update(g for g in got if g in LANES)
    return per_file, bool(forced), forced


def resolve_lanes(lanes: set[str]) -> list[str]:
    out: list[str] = []
    for lane in sorted(lanes):
        for p in LANES.get(lane, []):
            if p not in out:
                out.append(p)
    dirs = [p for p in out if (ROOT / p).is_dir()]
    # A dir target plus a file inside it would run that module TWICE (the
    # serialized runner takes each argument as its own subprocess), which both
    # wastes time and makes the profile lie about per-module cost.
    kept = [p for p in out
            if not any(p != d and (p == d or p.startswith(d.rstrip("/") + "/"))
                       for d in dirs)]
    return sorted(set(kept) | set(dirs))


def marker_for(tier: str) -> str:
    # Delegate to the single lane table so --tier can never drift from --lane.
    return pytest_lanes.marker_for(tier)


def test_files_on_disk() -> list[str]:
    # as_posix, not str(): Windows rglob() yields `tests\scalar\test_x.py` while
    # git diff and the lane table use forward slashes — comparing the two raw
    # makes every module look unreachable (AGENTS' separator lesson).
    return sorted(p.relative_to(ROOT).as_posix()
                  for p in TESTS.rglob("test_*.py")
                  if "__pycache__" not in p.parts and "archive" not in p.parts)


def unreferenced_tests() -> list[str]:
    """Test modules no lane can ever select — the silent-hole this map must not grow."""
    covered = {p for lane in LANES.values() for p in lane}
    out = []
    for f in test_files_on_disk():
        if f in covered:
            continue
        parent = f.rsplit("/", 1)[0] if "/" in f else ""
        if parent and any(parent == c or parent.startswith(c.rstrip("/") + "/")
                          for c in covered):
            continue
        out.append(f)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default=None, help="git diff against this ref")
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--files", nargs="*", default=None, help="explicit path list")
    ap.add_argument("--tier", default="daily",
                    choices=sorted(set(pytest_lanes.LANES)
                                   | set(pytest_lanes.TIER_ALIASES)))
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--run", action="store_true",
                    help="hand the selection to scripts/run_tests_serialized.py")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--check-map", action="store_true",
                    help="report test modules no lane can reach, and exit 1 if any")
    args = ap.parse_args()

    if args.check_map:
        orphans = unreferenced_tests()
        for o in orphans:
            print(f"UNREACHABLE by every lane: {o}")
        print(f"{len(orphans)} orphan(s) out of {len(test_files_on_disk())} test modules")
        return 1 if orphans else 0

    paths = args.files if args.files is not None else git_files(args.ref, args.staged)
    if not paths:
        print("no changed files")
        return 77
    per_file, forced, forced_files = classify(paths)
    lanes = {l for v in per_file.values() for l in v if l in LANES}
    # Anything not named in LANES is a literal path target (a changed test dir).
    # Dropping these silently would mean "you edited tests/axisym/foo.py and the
    # selector did not select tests/axisym" — the exact silent hole to avoid.
    literal = {l for v in per_file.values() for l in v
               if l not in LANES and l != "<UNMAPPED>"}
    if forced:
        lanes = set(LANES) | {"ax", "2d", "3d", "config", "io_app"}
    targets = resolve_lanes(lanes)
    targets = sorted(set(targets) | {p for p in literal if (ROOT / p).exists()})
    targets = [t for t in targets if (ROOT / t).exists()]
    marker = "slow or not slow" if forced else marker_for(args.tier)

    if args.explain or args.json:
        print(f"changed: {len(paths)}  lanes: {', '.join(sorted(lanes)) or '(none)'}")
        for f, v in per_file.items():
            print(f"  {f:60s} -> {', '.join(v) or '(ignored: docs/scratch)'}")
        if forced:
            print(f"  !! UNMAPPED paths force the FULL lane: {forced_files}")
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"changed": paths, "per_file": per_file, "lanes": sorted(lanes),
             "forced_full": forced, "targets": targets, "marker": marker},
            indent=2), encoding="utf-8")
    if not targets:
        print("nothing to test (docs/scratch only)")
        return 77
    line = (f'python scripts/run_tests_serialized.py -m "{marker}" -j {args.jobs} '
            + " ".join(targets))
    print(f"\nselection ({len(targets)} path(s), tier={args.tier}):\n  "
          + " ".join(targets))
    if args.run:
        cmd = [sys.executable, str(ROOT / "scripts" / "run_tests_serialized.py"),
               "-m", marker, "-j", str(args.jobs), *targets]
        print(f"\nrunning: {' '.join(cmd)}")
        return subprocess.call(cmd, cwd=ROOT)
    print(f"run it:  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
