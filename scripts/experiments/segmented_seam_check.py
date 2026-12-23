"""segmented_seam_check.py -- prove a segmented (restart-resumed) leg did not break at a seam.

Why this exists
---------------
A 3D pyrolysis leg of 150 s cannot be run in one shot on this laptop: the thermal
watchdog (R92, ``src/LBM/run/thermal_guard.py:29``, ``gpu_block_c = 83.0``) stops the
solver every ~18 s of physical time, and ``scripts/experiments/run_segmented.py``
restarts from the latest checkpoint.  The restart path was repaired on 2026-11-21
(commit 6bcd0194: ``refresh_boundary_profiles`` + ``rhos_ref`` in the archive) and is
bitwise faithful on a 1 s window, but a *number* produced by a segmented leg is only
admissible if the leg itself shows no discontinuity where the seams are.

The seam signature is a one-sample spike: 2026-11-20 the corrupted T783 0.8 mm leg
jumped +39.5 K at t = 17 s and then went NaN.  A physical transient never does that,
so the test is a robust second-difference (Hampel) detector: for every interior sample
compare the local rate against the average of its neighbours, and flag it when the
residual exceeds ``k`` median absolute residuals plus a per-series floor.

Usage
-----
    .venv\\Scripts\\python.exe scripts/experiments/segmented_seam_check.py RUN_DIR
    .venv\\Scripts\\python.exe scripts/experiments/segmented_seam_check.py RUN_DIR --self-test

Real legs need a wider head window than the 5-sample default: the TF_surface relaxation from
305 K into the 783 K gas leaves a 0.77 K/s curvature residual at t = 6 s (measured rates 57.0,
19.5, 5.5, 4.9, 5.7, 6.1, 5.0, 4.3 K/s), above the 0.5 K/s floor. Pass --skip-head 9 for those
legs (the 2026-11-20 seam was at t = 17 s and stays inside the window).

``RUN_DIR`` is a run directory (``runs/...``); every ``*_point.csv`` /
``*_global_integral.csv`` under it is checked.  Exit 0 = clean, 1 = seam/spike or
NaN or duplicate timestamps, 2 = NO TEETH (no parsable series, < 3 samples).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

SERIES = (
    "TS_center_point",
    "TF_center_point",
    "TS_surface_point",
    "TF_surface_point",
    "wood_S_global_integral",
)

# Absolute floor on the *rate* residual, in the series' own units per second.
# Temperature rises ~2 K/s in the hot window, so 0.5 K/s cannot hide a real seam.
FLOOR_RATE = {
    "TS_center_point": 0.5,
    "TF_center_point": 0.5,
    "TS_surface_point": 0.5,
    "TF_surface_point": 0.5,
    "wood_S_global_integral": 1.0e-6,
}


def read_series(path: Path) -> list[tuple[float, float]]:
    """Parse a sampler CSV: banner line, column-name line, then ``t,value`` rows."""
    rows: list[tuple[float, float]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if i == 0:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            t, v = float(parts[0]), float(parts[1])
        except ValueError:
            continue  # column-name line
        rows.append((t, v))
    return rows


def find_series(run_dir: Path) -> list[Path]:
    return [p for name in SERIES for p in sorted(run_dir.rglob(name + ".csv"))]


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if n == 0:
        raise ValueError("median of empty list")
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def spikes(
    rows: list[tuple[float, float]],
    name: str,
    k: float = 8.0,
    skip_head: int = 5,
    rel: float = 2.0,
) -> list[tuple[float, float, float, float]]:
    """Return ``(t, rate, residual, limit)`` for every one-sample seam spike.

    The residual is the second difference of the value: ``rate[i] - (rate[i-1] + rate[i+1]) / 2``.
    A smooth transient leaves it at round-off; a restart that breaks the state leaves a
    single-sample step, whose residual is half that step.  ``limit`` is ``k * 1.4826 * MAD``
    of the residuals (never below ``FLOOR_RATE``), so the test is scale free.

    ``skip_head`` samples at the start are ignored: every series is initialised at the
    same temperature and relaxes into the 783 K gas in the first seconds, which is an
    initial-condition transient (``TF_surface`` measured ~57 K/s at t = 1 s), not a seam.

    The limit is also **scale aware**: a fast physical transient carries a large curvature
    that a constant floor cannot tell apart from a seam.  The 879 K ignition pulse reaches
    ~16 K/s and leaves 1.8-2.6 K/s residuals while it turns over (t = 135-142 s), yet that
    run finished in one segment with zero restarts -- so a flat 0.5 K/s floor would reject a
    perfectly good leg.  Each candidate is therefore compared against
    ``max(k * MAD, floor, rel * max(|rate[j]|, |rate[j+2]|))`` (the centre rate ``rate[j+1]`` is
    excluded -- a seam *is* a spike in that entry, so including it would scale the limit by the
    jump itself): the 2026-11-20
    seam (+39.5 K on top of ~0.5 K/s) still clears ``rel = 2`` by a factor of ~80, while a
    transient whose curvature is of the same order as its own rate does not fire.

    Limitation: a seam that lands *inside* a fast transient (jump smaller than ``rel`` times
    the local rate) is not detectable by this test -- it would need a level-continuity check
    against a smooth model, which this script does not have.
    """
    floor = FLOOR_RATE[name]
    clean = [(t, v) for t, v in rows if math.isfinite(t) and math.isfinite(v)]
    if len(clean) < 3:
        return []
    times = [t for t, _ in clean]
    rates: list[float] = []
    for i in range(1, len(clean)):
        dt = times[i] - times[i - 1]
        if dt <= 0.0:
            continue
        rates.append((clean[i][1] - clean[i - 1][1]) / dt)
    if len(rates) < 3:
        return []
    resid = [rates[i] - 0.5 * (rates[i - 1] + rates[i + 1]) for i in range(1, len(rates) - 1)]
    scale = 1.4826 * _median([abs(r) for r in resid])
    base = max(k * scale, floor)
    out: list[tuple[float, float, float, float]] = []
    for j, r in enumerate(resid):
        if j + 1 < skip_head:
            continue
        # the centre rate is excluded on purpose: a seam IS a one-sample spike in the rate,
        # so including it would scale the limit by the very jump we are looking for.
        local = max(abs(rates[j]), abs(rates[j + 2]))
        limit = max(base, rel * local)
        if abs(r) > limit:
            out.append((times[j + 1], rates[j + 1], r, limit))
    return out


def check_dir(
    run_dir: Path, k: float = 8.0, quiet: bool = False, skip_head: int = 5, rel: float = 2.0
) -> int:
    """Print one row per series and return 0 (clean) / 1 (problem) / 2 (NO TEETH)."""
    files = find_series(run_dir)
    if not files:
        print(f"NO TEETH: no sampler CSV for {sorted(SERIES)} under {run_dir}")
        return 2
    bad = 0
    teeth = 0
    for path in files:
        name = path.stem
        rows = read_series(path)
        if len(rows) < 3:
            print(f"{name:26s} {len(rows):5d} rows  NO TEETH (need >= 3)")
            continue
        teeth += 1
        times = [t for t, _ in rows]
        dup = len(times) - len({round(t, 9) for t in times})
        back = sum(1 for i in range(1, len(times)) if times[i] < times[i - 1])
        nan = sum(1 for t, v in rows if not math.isfinite(v))
        hits = spikes(rows, name, k, skip_head, rel)
        status = "ok"
        if dup or back or nan or hits:
            status = "FAIL"
            bad += 1
        print(
            f"{name:26s} {len(rows):5d} rows  dup={dup} back={back} nan={nan} "
            f"spikes={len(hits)}  {status}"
        )
        for t, rate, r, limit in hits:
            print(f"    spike at t={t:.6g}s  rate={rate:.6g}  residual={r:.6g}  limit={limit:.6g}")
    if teeth == 0:
        print("NO TEETH: every series had fewer than 3 samples")
        return 2
    if bad:
        print(f"SEAM BREAK: {bad} series carry a discontinuity, duplicate timestamp or NaN")
        return 1
    print("clean: no seam spike, no duplicate timestamp, no NaN")
    return 0


def _write_csv(path: Path, rows: list[tuple[float, float]], name: str) -> None:
    lines = ['#,"LBM simulation: self-test, dx=0.001, dt=0.0025"', f"t (s),{name}"]
    lines += [f"{t:.6e},{v:.10e}" for t, v in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def self_test() -> int:
    """Prove the detector fires on a seam and stays quiet on a smooth leg."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from workspace_tmp import scratch_dir  # noqa: PLC0415

    root = scratch_dir("seam_self_test")
    failures = 0

    def case(tag: str, rows: list[tuple[float, float]], want: int) -> None:
        nonlocal failures
        d = root / tag
        d.mkdir(parents=True, exist_ok=True)
        _write_csv(d / "TS_center_point.csv", rows, "TS_center")
        got = check_dir(d, quiet=True)
        ok = got == want
        failures += 0 if ok else 1
        print(f"  {tag:18s} exit={got} want={want} {'PASS' if ok else 'FAIL'}")

    # smooth accelerating transient (like the real 0.8 mm leg)
    smooth = [(float(i), 305.0 + 0.02 * i * i) for i in range(0, 60)]
    case("smooth", smooth, 0)
    # one-sample step of +39.5 K, exactly the 2026-11-20 corruption
    seam = list(smooth)
    seam = [(t, v + (39.5 if i >= 20 else 0.0)) for i, (t, v) in enumerate(seam)]
    case("seam_step", seam, 1)
    # fast physical transient (879 K ignition pulse, 16 K/s turning over): must stay quiet
    pulse = [(float(i), 305.0 + 2.0 * i + 45.0 * math.exp(-(((i - 139.0) / 4.0) ** 2))) for i in range(151)]
    case("fast_pulse", pulse, 0)
    # duplicated timestamp (solver rewound)
    dup = smooth[:20] + [smooth[19]] + smooth[20:]
    case("dup_time", dup, 1)
    # NaN tail
    nan = smooth[:30] + [(float(i), float("nan")) for i in range(30, 40)]
    case("nan_tail", nan, 1)

    print(f"self-test: {'PASS' if failures == 0 else 'FAIL'} ({failures} failing case(s))")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", nargs="?", help="run directory holding sampler CSV (runs/...)")
    ap.add_argument("--k", type=float, default=8.0, help="residual multiplier over the MAD (default 8)")
    ap.add_argument("--skip-head", type=int, default=5, help="samples ignored at the start (default 5)")
    ap.add_argument("--rel-limit", type=float, default=2.0, help="residual must exceed this multiple of the local rate (default 2)")
    ap.add_argument("--self-test", action="store_true", help="prove the detector has teeth, then exit")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.run_dir:
        ap.error("run_dir is required unless --self-test is given")
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"NO TEETH: {run_dir} is not a directory")
        return 2
    return check_dir(run_dir, k=args.k, skip_head=args.skip_head, rel=args.rel_limit)


if __name__ == "__main__":
    raise SystemExit(main())
