"""Role: Apply an explicit tolerance band to a cross-format pyrolysis pair and print a PASS/FAIL verdict.

Callers: `tests/docs/experiments/park6_3d_2026-11-01/README.md` (verdict section),
`tests/misc/test_judge_tolerance_bench.py`, `docs/devlog/2026-11/2026-11-16.md`.

Why a separate bench: "consistent with LBM_ax" is a claim about numbers, so it has to
carry numbers.  The band below is the one this repository proposes (and documents in
CONTRIBUTING.md L18/L19): the SURFACE temperature is a discretisation artifact at 1 mm
(dT/dDX ~ -110 K/m) and a square-duct-vs-tube caliper difference, so it is judged only
where both sides are <= 0.5 mm; the physical judges are the pellet CENTRE, the
EQUAL-DEPTH solid temperature, the CONVERSION and the species integrals.

Exit codes (R62, the bench must have teeth):
  0  every judged quantity is inside its band
  1  at least one judged quantity is outside its band (the table names it)
  2  NO TEETH: a tree/CSV/time is missing, a band is degenerate, or both legs print
     identical numbers (a stale copy of the same tree)
"""

from __future__ import annotations

import argparse
import bisect
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

WOOD0_DEFAULT = 5.405555e-03

# (label, csv stem, kind) -- kind picks the band: "T" kelvin, "X" percentage points.
JUDGED: tuple[tuple[str, str, str], ...] = (
    ("TS_center [K]", "TS_center_point", "T"),
    ("TS_i160 [K]", "TS_i160_point", "T"),
    ("TS_surface [K]", "TS_surface_point", "T"),
)
OPTIONAL: tuple[tuple[str, str, str], ...] = (
    ("char [kg]", "char_S_global_integral", "rel"),
    ("syngas [kg]", "syngas_S_global_integral", "rel"),
    ("tar [kg]", "tar_S_global_integral", "rel"),
)


@dataclass(frozen=True)
class Band:
    """Tolerance band in the units of the judged quantity."""

    surface: float
    center: float
    conversion: float
    species: float

    def for_field(self, label: str) -> float | None:
        if label.startswith("TS_surface"):
            return self.surface
        if label.startswith("TS_center") or label.startswith("TS_i"):
            return self.center
        return None


def read_series(path: Path) -> dict[float, float]:
    """Return {time: value} for one sampling CSV (time in column 0)."""
    out: dict[float, float] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            try:
                t = float(row[0])
            except ValueError:
                continue
            for cell in row[1:]:
                try:
                    out[round(t, 4)] = float(cell)
                except ValueError:
                    continue
                break
    return out


def _load_leg(label: str, path: Path) -> dict[str, dict[float, float]]:
    series: dict[str, dict[float, float]] = {}
    for _name, stem, _kind in JUDGED + OPTIONAL:
        hit = sorted(path.glob(f"{stem}*.csv"))
        if not hit:
            if stem == "TS_center_point" or stem == "TS_surface_point":
                raise SystemExit(f"NO TEETH: {label}: missing {stem}*.csv in {path}")
            continue
        values = read_series(hit[0])
        if not values:
            raise SystemExit(f"NO TEETH: {label}: empty {hit[0].name}")
        series[stem] = values
    # The conversion judge needs the wood inventory; without it the bench could silently
    # print "PASS" while never looking at X.
    hit = sorted(path.glob("wood_S_global_integral*.csv"))
    if not hit:
        raise SystemExit(f"NO TEETH: {label}: missing wood_S_global_integral*.csv in {path}")
    series["wood_S_global_integral"] = read_series(hit[0])
    return series


def _interp(series: dict[float, float], t: float) -> float | None:
    """Linear interpolation on a sampled series; ``None`` when ``t`` is outside its span."""
    ts = sorted(series)
    if not ts or t < ts[0] - 1e-9 or t > ts[-1] + 1e-9:
        return None
    if t in series:
        return series[t]
    i = bisect.bisect_left(ts, t)
    t0, t1 = ts[i - 1], ts[i]
    v0, v1 = series[t0], series[t1]
    return v0 + (v1 - v0) * (t - t0) / (t1 - t0)


def _onset(series: dict[float, float], wood0: float, level: float = 0.01) -> float | None:
    """First time the conversion reaches ``level`` (linear interpolation), else ``None``."""
    prev_t, prev_x = None, 0.0
    for t in sorted(series):
        x = 1.0 - series[t] / wood0
        if x >= level:
            if prev_t is None:
                return t
            return prev_t + (t - prev_t) * (level - prev_x) / (x - prev_x)
        prev_t, prev_x = t, x
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="pair", help="name printed in the header")
    ap.add_argument(
        "--side",
        action="append",
        default=[],
        metavar="LABEL=DIR",
        help="sampling tree, repeatable; the FIRST side is the reference (ax)",
    )
    ap.add_argument("--times", nargs="+", type=float, default=[30.0])
    ap.add_argument("--band-surface", type=float, default=20.0, help="[K] only for converged grids")
    ap.add_argument("--band-center", type=float, default=10.0, help="[K]")
    ap.add_argument("--band-conversion", type=float, default=2.0, help="[percentage points]")
    ap.add_argument("--band-species", type=float, default=0.05, help="[relative]")
    ap.add_argument(
        "--species-floor",
        type=float,
        default=1.0e-7,
        help="[kg] species totals below this are not judged (pre-ignition noise, not physics)",
    )
    ap.add_argument(
        "--exclude-species",
        action="store_true",
        help=(
            "print species rows but drop them from the verdict. Needed for pairs whose "
            "axisymmetric side has no species boundary ledger (CONTRIBUTING.md L20): the ax "
            "vented column is off by ~59x, so the species integral is not comparable."
        ),
    )
    ap.add_argument(
        "--clock-free",
        action="store_true",
        help=(
            "judge the conversion on the clock-free caliper: compare 3D at (t - lag) with ax at t, "
            "where lag = 3D onset - ax onset (3D ignites earlier, so lag < 0 in wall time). "
            "The raw same-time row is still printed, but only as SKIP."
        ),
    )
    ap.add_argument(
        "--lag",
        type=float,
        default=None,
        help="[s] measured lead of 3D over ax; default: measured from the wood curves at 1 %%",
    )
    ap.add_argument("--wood0", type=float, default=WOOD0_DEFAULT)
    args = ap.parse_args(argv)

    band = Band(args.band_surface, args.band_center, args.band_conversion, args.band_species)
    if not (0.0 < band.surface <= 500.0 and 0.0 < band.center <= 500.0):
        print(f"NO TEETH: degenerate temperature band {band}", file=sys.stderr)
        return 2
    if not (0.0 < band.conversion <= 100.0):
        print(f"NO TEETH: degenerate conversion band {band.conversion}", file=sys.stderr)
        return 2
    if len(args.side) != 2:
        print("need exactly two --side LABEL=DIR", file=sys.stderr)
        return 2

    legs: list[tuple[str, Path]] = []
    for spec in args.side:
        if "=" not in spec:
            print(f"--side expects LABEL=DIR, got {spec!r}", file=sys.stderr)
            return 2
        label, raw = spec.split("=", 1)
        path = Path(raw)
        if not path.is_dir():
            print(f"NO TEETH: {label}: not a directory: {path}", file=sys.stderr)
            return 2
        legs.append((label.strip(), path))

    labels = [label for label, _ in legs]
    ref, cand = labels
    data = {label: _load_leg(label, path) for label, path in legs}

    fields = [(n, s, k) for n, s, k in JUDGED + OPTIONAL if all(s in data[lb] for lb in labels)]
    if not fields:
        print("NO TEETH: no field available on both legs", file=sys.stderr)
        return 2

    print(f"## tolerance bench -- {args.case}")
    print(
        f"bands: surface +-{band.surface:g} K (converged grids only), centre/equal-depth "
        f"+-{band.center:g} K, conversion +-{band.conversion:g} pp, species +-{100 * band.species:g} %"
        + (" (EXCLUDED: L20, ax species flux unusable)" if args.exclude_species else "")
    )
    lag = args.lag
    if args.clock_free and lag is None:
        w_ref = data[ref].get("wood_S_global_integral", {})
        w_cand = data[cand].get("wood_S_global_integral", {})
        on_ref = _onset(w_ref, args.wood0) if w_ref else None
        on_cand = _onset(w_cand, args.wood0) if w_cand else None
        if on_ref is None and on_cand is None:
            # Neither side ever ignites: there is no clock to remove, so the same-time
            # row IS the clock-free row. Judging it is correct, not a fallback.
            clock_defined = False
            print("clock-free: neither side reaches 1 % -- no clock to remove; the same-time row is judged")
        elif on_ref is None or on_cand is None:
            print(
                f"NO TEETH: --clock-free needs BOTH sides to reach 1 %, or neither "
                f"(1 % at {on_ref!r} s on {ref}, {on_cand!r} s on {cand}); pass --lag explicitly",
                file=sys.stderr,
            )
            return 2
        else:
            clock_defined = True
            lag = on_cand - on_ref
            print(
                f"clock-free: conversion judged at {cand}(t + lag) vs {ref}(t), "
                f"lag = {lag:+.2f} s (measured from the 1 % onsets)"
            )
    else:
        clock_defined = False
    print()
    failures: list[str] = []
    printed = 0
    duplicate_times = 0

    for t in args.times:
        key = round(t, 4)
        same_so_far: set[str] = set()
        print(f"### t = {t:g} s")
        print("| quantity | " + " | ".join([ref, cand, "delta", "band", "verdict"]) + " |")
        print("|---|---|---|---|---|")
        for name, stem, kind in fields:
            if any(key not in data[lb][stem] for lb in labels):
                print(f"NO TEETH: t={t:g} s: {stem} missing in a leg", file=sys.stderr)
                return 2
            a = data[ref][stem][key]
            b = data[cand][stem][key]
            if b == a:
                same_so_far.add(stem)
            if kind == "rel":
                delta = b - a
                tol = band.species * max(abs(a), 1e-30)
                if args.exclude_species:
                    print(
                        f"| {name} | {a:.4g} | {b:.4g} | {delta:+.3g} | "
                        f"n/a (EXCLUDED, L20) | SKIP |"
                    )
                    continue
                if abs(a) < args.species_floor and abs(b) < args.species_floor:
                    print(f"| {name} | {a:.4g} | {b:.4g} | {delta:+.3g} | n/a (below {args.species_floor:g} kg) | SKIP |")
                    continue
                ok = abs(delta) <= tol
                print(f"| {name} | {a:.4g} | {b:.4g} | {delta:+.3g} | {100 * band.species:g}% | {'PASS' if ok else 'FAIL'} |")
            else:
                delta = b - a
                tol = band.for_field(name)
                ok = abs(delta) <= tol
                print(f"| {name} | {a:.4g} | {b:.4g} | {delta:+.4g} | {tol:g} K | {'PASS' if ok else 'FAIL'} |")
            if not ok:
                failures.append(f"t={t:g}s {name} {delta:+.4g} (band {tol:g})")
        # A stale copy of the same tree reproduces every judge; a genuine pair always
        # differs on at least one of them (the two formats never agree bit-for-bit).
        wood_ref = data[ref]["wood_S_global_integral"].get(key)
        wood_cand = data[cand]["wood_S_global_integral"].get(key)
        if (
            {"TS_surface_point", "TS_center_point"} <= same_so_far
            and wood_ref is not None
            and wood_cand == wood_ref
        ):
            duplicate_times += 1
        conv_a = 100.0 * (1.0 - data[ref]["wood_S_global_integral"][key] / args.wood0) if "wood_S_global_integral" in data[ref] else None
        conv_b = 100.0 * (1.0 - data[cand]["wood_S_global_integral"][key] / args.wood0) if "wood_S_global_integral" in data[cand] else None
        if conv_a is not None and conv_b is not None:
            delta = conv_b - conv_a
            if args.clock_free and clock_defined:
                # Same-time row is informational only: the clocks differ by a measured lag,
                # so judging it would judge the clock, not the chemistry (README §8.42).
                print(
                    f"| conversion X [%] (same time) | {conv_a:.4g} | {conv_b:.4g} | {delta:+.4g} | "
                    f"{band.conversion:g} pp | SKIP |"
                )
                w_cand = data[cand]["wood_S_global_integral"]
                shifted = _interp(w_cand, key + lag)  # type: ignore[operator]
                if shifted is None:
                    print(
                        f"| conversion X [%] (clock-free) | {conv_a:.4g} | n/a | n/a | "
                        f"{band.conversion:g} pp | SKIP |"
                    )
                else:
                    conv_shifted = 100.0 * (1.0 - shifted / args.wood0)
                    delta = conv_shifted - conv_a
                    ok = abs(delta) <= band.conversion
                    print(
                        f"| conversion X [%] (clock-free) | {conv_a:.4g} | {conv_shifted:.4g} | "
                        f"{delta:+.4g} | {band.conversion:g} pp | {'PASS' if ok else 'FAIL'} |"
                    )
                    if not ok:
                        failures.append(
                            f"t={t:g}s X clock-free {delta:+.4g} pp (band {band.conversion:g})"
                        )
            else:
                ok = abs(delta) <= band.conversion
                print(
                    f"| conversion X [%] | {conv_a:.4g} | {conv_b:.4g} | {delta:+.4g} | "
                    f"{band.conversion:g} pp | {'PASS' if ok else 'FAIL'} |"
                )
                if not ok:
                    failures.append(f"t={t:g}s X {delta:+.4g} pp (band {band.conversion:g})")
        print()
        printed += 1

    if printed == 0:
        print("NO TEETH: nothing printed", file=sys.stderr)
        return 2
    if duplicate_times >= printed:
        print("NO TEETH: both legs print identical numbers -- stale/duplicated tree", file=sys.stderr)
        return 2

    print(f"VERDICT: {'PASS' if not failures else 'FAIL'}")
    for item in failures:
        print(f"  out of band: {item}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
