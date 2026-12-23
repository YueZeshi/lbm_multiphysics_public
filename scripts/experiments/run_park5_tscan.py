"""Run the six `park5` / `park6` / `park6comsol` / `m3` legs one after another.

The legs themselves are produced by `build_park5_tscan.py` (family `park5`,
Park Table 3, five reactions) and `build_park6_tscan.py` (family `park6`,
Park Table 10, six reactions); this is only the driver, and it is shared by both
because the two families differ in nothing the driver touches -- same six furnace
levels, same canonical end times, same resumability rule.  The filename keeps its
`park5` origin so the command recorded in
`` 6 stays literal.

Sequential on purpose -- the repository rule for long Taichi CPU jobs is to
serialize them, one solver at a time.

* Order is shortest leg first (879 K / 500 s first) so a usable curve exists within
  the first block instead of after three hours.
* Per-leg stdout/stderr goes to `_tmp/<scheme>_logs/<run>.log` (utf-8: the console
  encoding here is GBK and a redirected stream must not die on a non-GBK character
  halfway through a 25 min run).
* A leg whose own sampling directory already covers >= 98 % of its canonical end
  time is SKIPPED, so restarting this driver resumes rather than recomputes.  A
  directory that belongs to a DIFFERENT run is a hard stop, not a skip: `clear: true`
  in the sampling block would otherwise wipe another leg's data.
* After every leg it prints an ACTIVE/INERT canary taken from that leg's own CSVs.
  A scheme that silently never fires would otherwise produce six pretty, empty
  plots -- so `wood` must actually fall and a product must actually appear.

Usage
    .venv/Scripts/python.exe -u scripts/experiments/run_park5_tscan.py
    .venv/Scripts/python.exe -u scripts/experiments/run_park5_tscan.py --scheme park6
    .venv/Scripts/python.exe -u scripts/experiments/run_park5_tscan.py --scheme park6 --only 879
    .venv/Scripts/python.exe -u scripts/experiments/run_park5_tscan.py --scheme m3 --only 736
    .venv/Scripts/python.exe -u scripts/experiments/run_park5_tscan.py --force

`--scheme m3` drives the PRE-EXISTING three-reaction family (Park 2010 model-3,
Table 9) -- the `paperprop` legs, whose config file, run name and sampling directory
are three different strings (see `config_stem` / `run_name` / `sampling_dir` below).
It was added on so that "re-run the three-reaction baseline at a level and
put it against a six-reaction leg" no longer needs a hand-typed 240k-step command
with no leg guard and no canary.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from sweep_leg_guard import WrongLeg, check_leg, read_series, solid_state

ROOT = Path(__file__).resolve().parents[2]

# canonical end times, identical to the model-3 legs of the same level.  Shared by
# both families: the park6 configs are generated from the park5 ones and inherit
# endTime unchanged (build_park6_tscan.py copies it).
END = {879: 500.0, 831: 600.0, 783: 600.0, 736: 800.0, 688: 1200.0, 633: 1500.0}
ORDER = (879, 831, 783, 736, 688, 633)  # shortest first: the canary arrives early
SCHEMES = ("park5", "park6", "park6comsol", "m3")
COMPLETE = 0.98


# Per-scheme stems.  For the three park* families config file, run name and sampling
# directory are all the scheme name; `m3` is the one family where they disagree, so
# the three accessors below are the single place that knows it:
#
#   * config FILE   `configs/ax_ofcp_T{T}_paperprop.yaml` -- the pre-existing family
#                   (Park 2010 model-3, Table 9, three reactions).  688 K is the one
#                   level whose FILE also carries the `_radfix` name
#                   (`ax_ofcp_T688_paperprop_radfix.yaml`), because it is the origin
#                   of the family.
#   * run NAME      `ax_ofcp_T{T}_paperprop_radfix` at EVERY level: the radiation
#                   area-share fix of is a CODE change, so the legs kept
#                   the `_radfix` identity in `basic.name` -- and therefore in every
#                   sampling CSV header -- without keeping it in the filename.  This
#                   must agree with `tscan_data.LEVELS`, which is how every reader
#                   resolves the family; a leg run under the file's name instead
#                   would be REFUSED by `sweep_leg_guard` and silently missing from
#                   every plate.
#   * sampling dir  `sampling_ofcp_T{T}_paperprop` (the base config's own path).
def config_stem(T: int, scheme: str) -> str:
    if scheme == "m3":
        return "ax_ofcp_T688_paperprop_radfix" if T == 688 else f"ax_ofcp_T{T}_paperprop"
    return f"ax_ofcp_T{T}_{scheme}"


def run_name(T: int, scheme: str) -> str:
    if scheme == "m3":
        return f"ax_ofcp_T{T}_paperprop_radfix"
    return f"ax_ofcp_T{T}_{scheme}"


def sampling_dir(T: int, scheme: str) -> Path:
    if scheme == "m3":
        return ROOT / "runs" / f"sampling_ofcp_T{T}_paperprop"
    return ROOT / "runs" / f"sampling_ofcp_T{T}_{scheme}"


def log_dir(scheme: str) -> Path:
    return ROOT / "_tmp" / f"{scheme}_logs"


def coverage(T: int, scheme: str) -> tuple[float | None, float]:
    """(last sampled time, fraction of END) of the leg's own sampling directory."""
    d = sampling_dir(T, scheme)
    if not (d / "TS_center_point.csv").is_file():
        return None, 0.0
    check_leg(d, run_name(T, scheme))  # WrongLeg propagates: never clobber a leg
    t, _ = read_series(d, "TS_center_point")
    if not t:
        return None, 0.0
    return t[-1], t[-1] / END[T]


def tail(path: Path, n: int = 3) -> str:
    if not path.is_file():
        return "(no log)"
    lines = [
        ln
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.startswith("[Taichi]")
    ]
    return " | ".join(ln.strip() for ln in lines[-n:])


def run_leg(T: int, scheme: str) -> int:
    run = run_name(T, scheme)
    cfg = ROOT / "configs" / f"{config_stem(T, scheme)}.yaml"
    if not cfg.is_file():
        print(f"[FAIL] {run}: config missing ({cfg.relative_to(ROOT)})", flush=True)
        return 1

    ldir = log_dir(scheme)
    ldir.mkdir(parents=True, exist_ok=True)
    log = ldir / f"{run}.log"
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    print(f"[run ] {run}: endTime {END[T]:g} s -> {log.relative_to(ROOT)}", flush=True)
    t0 = time.time()
    with log.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(
            [sys.executable, "-u", "-m", "cli", "-c", str(cfg)],
            cwd=ROOT,
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
        ).returncode
    wall = (time.time() - t0) / 60.0

    d = sampling_dir(T, scheme)
    st = solid_state(d, expect_run=run)
    t, tc = read_series(d, "TS_center_point", expect_run=run)
    reached = t[-1] if t else float("nan")
    peak = max(tc) if tc else float("nan")
    if st is None:
        print(f"[FAIL] {run}: no sampling series after {wall:.1f} min, rc={rc}", flush=True)
        return 1
    active = st["wood"] < 0.9 or (st["char"] + st["inter"]) > 0.02
    verdict = "ACTIVE" if active else "INERT -- the scheme did not fire"
    print(
        f"[done] {run}: {wall:.1f} min, rc={rc}, reached t={reached:g} s "
        f"({reached / END[T]:.0%} of {END[T]:g}), TS_center end {tc[-1]:.2f} K "
        f"(peak {peak:.2f} K)",
        flush=True,
    )
    print(
        f"       inventories /m0: wood {st['wood']:.4f}, char {st['char']:.4f}, "
        f"inter {st['inter']:.4f}, solid {st['Ys']:.4f}  [{verdict}]",
        flush=True,
    )
    print(f"       log tail: {tail(log)}", flush=True)
    if rc != 0 or reached < COMPLETE * END[T]:
        print(f"[FAIL] {run}: rc={rc}, reached {reached:g} s of {END[T]:g} s", flush=True)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scheme", default="park5", choices=SCHEMES, help="kinetics family to drive")
    ap.add_argument("--only", default="", help="comma-separated temperatures, e.g. 879,831")
    ap.add_argument("--force", action="store_true", help="run even if already complete")
    args = ap.parse_args()
    scheme = args.scheme

    temps = tuple(int(x) for x in args.only.split(",") if x.strip()) or ORDER
    print(f"{scheme} driver: {len(temps)} leg(s) {list(temps)}, cwd {ROOT}", flush=True)

    t_all = time.time()
    skipped = []
    for T in temps:
        if not args.force:
            try:
                t_last, frac = coverage(T, scheme)
            except WrongLeg as exc:
                print(f"[FAIL] {exc}", flush=True)
                return 1
            if frac >= COMPLETE:
                print(
                    f"[skip] {run_name(T, scheme)}: sampling reaches {t_last:g} s "
                    f"({frac:.0%} of {END[T]:g} s)",
                    flush=True,
                )
                skipped.append(T)
                continue
        rc = run_leg(T, scheme)
        if rc != 0:
            print(f"driver stopped after T{T} K (exit {rc})", flush=True)
            return rc

    print(
        f"driver finished: {len(temps) - len(skipped)} run, {len(skipped)} skipped, "
        f"{(time.time() - t_all) / 60.0:.1f} min total",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
