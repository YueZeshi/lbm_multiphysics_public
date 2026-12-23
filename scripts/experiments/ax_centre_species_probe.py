"""Where in the particle is the intermediate (and so the exotherm) generated?

Role
    Read the point probes a pyrolysis config declares for its solid species at the
    particle centre and report, per scheme and furnace level: the initial value,
    the peak value with its time, and the end value -- alongside the same scheme's
    whole-particle pool from its `*_S_global_integral` series.

Why this is worth its own instrument
    `ax_pool_release.py` answers *when* the pool releases; it cannot answer *where*.
    The centre probes can, because for a solid species the sampled `*.S` field is a
    physical density, not a fraction: at 879 K `wood_center_point.csv` starts at
    exactly 630.0000 kg/m3 = m0 / (4/3 pi R^3) with R = 12.7 mm (m0 = 5.4056e-3 kg),
    and `char_center_point.csv` ends at 112.3 kg/m3, which is the uniform-average
    0.1777 * 630 = 112.0 kg/m3.  So the centre value can be compared directly with
    the sphere-average equivalent of the global integral.

    The comparison is the point: a pool that is uniformly spread has a centre
    density of pool_mass / V, so `centre / (pool_mass / V)` measures how strongly
    the intermediate is concentrated at the axis -- i.e. whether the reaction heat
    is delivered where a centre hot spot could actually appear.

Callers
    Analysis for ``.

Instrument discipline
    Leg directories come from `tscan_data.scan_state` (the repository's own >= 98 %
    of endTime completeness rule) and therefore honour `LBM_SAMPLING_ROOT`, so an
    archived family can be read in place.  A short leg is marked PARTIAL and is
    never quotable.  Output is ASCII so the GBK console can print it.

Usage
    .venv/Scripts/python.exe scripts/experiments/ax_centre_species_probe.py --scheme park6
    .venv/Scripts/python.exe scripts/experiments/ax_centre_species_probe.py --scheme park6,park6comsol --levels 736,688
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from tscan_data import scan_state  # noqa: E402

# Candidate centre probes, in report order.  A file that is absent is simply not
# printed -- the set on disk is the answer, so this needs no per-scheme map (park5
# has no intermediate, m3 names its intermediate `char1`).
CANDIDATES = ("wood_center_point.csv", "inter_center_point.csv",
              "char1_center_point.csv", "char_center_point.csv")
# The pool the exotherm comes from, per scheme: park6/park6comsol produce
# `intermediate`, m3 produces `char1`, park5 produces neither (its probe files
# exist but read exactly zero -- the species is declared and never formed).
POOL_STEMS = ("intermediate_S_global_integral.csv", "char1_S_global_integral.csv")
R_SPHERE = 0.0127
M0_KG = 5.4056e-3
# Enthalpy of the reaction that CONSUMES the pool, per scheme, from
# data/reference/park2010_kinetics.csv -- the pool is only an exotherm insofar as
# this reaction runs.  park5 has no solid pool (its tar is a gas tracked through
# the outlet flux, not the global integral), so it is given no entry.
POOL_DH_J_PER_KG = {
    "m3": 210000.0,          # model-3 Table 9  char1 -> char + gas  (-210 kJ/kg)
    "park6": 300000.0,       # Table 10 proposed  intermediate -> char (-300 kJ/kg)
    "park6comsol": 200000.0,  # same topology at the reference's initial values (-200)
}


def read_series(path: Path) -> list[tuple[float, float]]:
    """(t, value) rows, skipping the header comment; a short final row is dropped."""
    rows: list[tuple[float, float]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return rows


def peak(rows: list[tuple[float, float]]) -> tuple[float, float]:
    """(value, t) of the largest value -- rows are (t, value)."""
    t_best, v_best = max(rows, key=lambda r: r[1])
    return v_best, t_best


def fmt(x: float) -> str:
    if x != x:  # NaN: no pool to divide by
        return f"{'n/a':>12}"
    return f"{x:12.4f}" if abs(x) < 1e4 else f"{x:12.4g}"


def release_rate(rows: list[tuple[float, float]]) -> tuple[float, float]:
    """(largest consumption rate [kg/s], t at its midpoint) -- the pool's burnout.

    A pool that grows and then drains delivers its enthalpy over the drain, so the
    peak drain rate x dH is the reaction power the centre actually feels.  Two
    schemes with the same pool MASS but different drain rates are not the same
    experiment.
    """
    best, t_best = 0.0, float("nan")
    for (t0, m0), (t1, m1) in zip(rows, rows[1:]):
        if t1 <= t0 or m1 >= m0:
            continue
        rate = (m0 - m1) / (t1 - t0)
        if rate > best:
            best, t_best = rate, 0.5 * (t0 + t1)
    return best, t_best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scheme", default="park6",
                    help="comma list, e.g. park5,m3,park6,park6comsol")
    ap.add_argument("--levels", default="",
                    help="comma list of furnace levels; default = every level the scheme declares")
    args = ap.parse_args()

    order = [s.strip() for s in args.scheme.split(",") if s.strip()]
    want = sorted({int(x) for x in args.levels.split(",") if x.strip()})

    vol = 4.0 / 3.0 * 3.141592653589793 * R_SPHERE ** 3
    print("centre probes are physical density [kg/m3] for a solid species "
          "(wood starts at exactly m0/V = %.1f)" % (M0_KG / vol))
    print("uniform-equivalent centre density of a pool = pool_mass / V, "
          "V = %.4g m3" % vol)
    print("")

    missing = 0
    for name in order:
        state = {int(r["T"]): r for r in scan_state(name)}
        levels = want or sorted(state)
        print(f"== scheme {name} ==")
        print(f"{'T[K]':>5} {'species probe':<24} {'start':>12} {'peak':>12} "
              f"{'t_peak[s]':>9} {'end':>12} {'pool peak [g]':>13} "
              f"{'t_pool [s]':>10} {'centre/uniform':>15} {'drain[mg/s]':>12} "
              f"{'P_peak[W]':>10}")
        for T in levels:
            rec = state.get(T)
            if rec is None:
                print(f"{T:>5} (level not declared by this scheme)")
                missing += 1
                continue
            d = Path(rec["d"])
            if not d.is_dir():
                # "never run" and "ran short" are different states and must never
                # print the same way: the completeness rule exists to keep a
                # truncated leg out of the record, not to relabel an absent one.
                print(f"{T:>5} (leg not found)  {d.name}")
                missing += 1
                continue
            if not rec["ok"]:
                print(f"{T:>5} (leg incomplete: PARTIAL -- not quotable)  {d.name}")
                missing += 1
                continue
            pool_rows: list[tuple[float, float]] = []
            for stem in POOL_STEMS:
                p = d / stem
                if p.exists():
                    pool_rows = read_series(p)
                    break
            if pool_rows:
                pv, pt = peak(pool_rows)
                if pv > 0.0:
                    pool_g, t_pool, ueq = pv * 1e3, pt, pv / vol
                else:
                    pool_g, t_pool, ueq = pv * 1e3, pt, float("nan")
            else:
                pool_g, t_pool, ueq = float("nan"), float("nan"), float("nan")
            # Reaction power at the pool's steepest drain: what the centre feels.
            dh_pool = POOL_DH_J_PER_KG.get(name, float("nan"))
            if pool_rows and dh_pool == dh_pool:
                drain, t_drain = release_rate(pool_rows)
                p_peak = drain * abs(dh_pool)
            else:
                drain, _t_drain, p_peak = float("nan"), float("nan"), float("nan")
            printed = 0
            for cand in CANDIDATES:
                p = d / cand
                if not p.exists():
                    continue
                rows = read_series(p)
                if not rows:
                    continue
                pv_c, pt_c = peak(rows)
                ratio = pv_c / ueq if ueq == ueq and ueq > 0.0 else float("nan")
                species = cand.replace("_center_point.csv", "")
                if printed == 0:
                    tail = (f"{drain * 1e6:>12.4f} {p_peak:>10.4g}"
                            if drain == drain else f"{'n/a':>12} {'n/a':>10}")
                else:
                    tail = " " * 23
                print(f"{T:>5} {species:<24} {fmt(rows[0][1])} {fmt(pv_c)} "
                      f"{pt_c:>9.0f} {fmt(rows[-1][1])} {fmt(pool_g)} "
                      f"{t_pool:>10.0f} {fmt(ratio)} {tail}")
                printed += 1
            if printed == 0:
                print(f"{T:>5} (no centre probe files in {d.name})")
                missing += 1
        print("")

    if missing:
        print(f"NOTE: {missing} scheme x level row(s) could not be read "
              "(incomplete, absent, or carrying no centre probe).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
