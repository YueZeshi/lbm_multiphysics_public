"""Shape of the centre-temperature excursion: is there a mid-run overheat at all?

A positive `peak - wall` number does not by itself mean the particle overheated and
then relaxed: a monotonically rising curve that has not yet reached the bath reports
the same kind of reading at its window end.  This instrument separates the two by
reading each leg's own centre-temperature series and measuring

    fallback = max(TS) - TS(t_end)

i.e. how much the curve comes back *down* after its maximum.  A genuine thermal
excursion rises above the bath, peaks and decays (model-3 at 633/688 K: falls 2.3 and
7.6 K); a monotone approach never decays at all (fallback ~ 0) and its argmax is just
the end of the window.  It also reports how long the centre actually sits above the
bath, which is the physical content of "overheating".

A leg is only read when it reached at least 98 % of its canonical endTime (the same
completeness rule as `tscan_data.leg_status`).  A mid-run leg is still climbing out of
ambient, so a verdict drawn from it is an artefact of the truncated window rather than
physics; such a leg prints `leg incomplete` and is never quotable.

Usage
    .venv/Scripts/python.exe scripts/experiments/park5_overheat_shape.py
    .venv/Scripts/python.exe scripts/experiments/park5_overheat_shape.py --levels 633,688

Output is ASCII on purpose: this console is GBK and the judgement tables are meant to
be readable without PYTHONIOENCODING.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Leg directories follow tscan_data's SAMPLING_ROOT so an archived family can be read
# in place (set LBM_SAMPLING_ROOT, see the note in tscan_data) rather than copied back
# into the repository root, where it would collide with a live leg of the same name.
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from tscan_data import SAMPLING_ROOT  # noqa: E402

# directory stem after `sampling_ofcp_T<level>`.  `park6` (Park Table 10, six
# reactions) joins the two original families; it is NOT in the default order below,
# so every table archived before still reproduces character for character.
# Ask for it explicitly: `--scheme m3,park5,park6`.
STEMS = {"park5": "_park5", "m3": "_paperprop", "park6": "_park6",
         "park6comsol": "_park6comsol"}
DEFAULT_ORDER = ("park5", "m3")
LEVELS = (633, 688, 736, 783, 831, 879)
ENDF = {633: 1500.0, 688: 1200.0, 736: 800.0, 783: 600.0, 831: 600.0, 879: 500.0}
# model-3's 688 K leg is the radfix variant; accept either directory name.
FLAT = 0.05  # K -- below this the curve is treated as not coming back down


def leg_dir(level: int, stem: str) -> Path | None:
    """The leg directory for one scheme, or None.

    Exact name first; then the historical suffixed variants (this is why the search
    is a glob at all -- m3's 688 K leg is the `_radfix` variant and either directory
    name is accepted).  What the glob must never do is hand over a **different**
    scheme: `_park6` is a prefix of `_park6comsol`, so `glob(stem + "*")` matches both
    families, and once the `park6comsol` legs exist the only thing keeping
    `--scheme park6` on its own data is that the shorter name happens to sort first.
    A missing `park6` leg would be silently served the `park6comsol` leg and labelled
    `park6` -- the run-name collision with the roles reversed (report §8).
    Measured before the fix: on a tree holding only `sampling_ofcp_T783_park6comsol`,
    `leg_dir(783, "_park6")` returned that directory.
    Sibling stems that start with ours are therefore excluded explicitly.
    """
    exact = SAMPLING_ROOT / f"sampling_ofcp_T{level}{stem}"
    if (exact / "TS_center_point.csv").is_file():
        return exact
    prefix = f"sampling_ofcp_T{level}"
    siblings = tuple(
        f"{prefix}{st}" for st in STEMS.values() if st != stem and st.startswith(stem)
    )
    for d in sorted(SAMPLING_ROOT.glob(f"{prefix}{stem}*")):
        if any(d.name.startswith(s) for s in siblings):
            continue
        if (d / "TS_center_point.csv").is_file():
            return d
    return None


def series(path: Path) -> tuple[list[float], list[float]]:
    t: list[float] = []
    temp: list[float] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) < 2:
            continue
        try:
            a, b = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        t.append(a)
        temp.append(b)
    return t, temp


def classify(dt_max: float, fallback: float) -> str:
    if dt_max <= 0.0:
        return "never above bath"
    if fallback < FLAT:
        return "monotone approach (no peak)"
    return "RISES, PEAKS, DECAYS"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--levels", default="", help="comma-separated, e.g. 633,688")
    ap.add_argument(
        "--scheme",
        default="",
        help="comma-separated families in print order, e.g. m3,park5,park6 "
        f"(available: {','.join(STEMS)}; default: {','.join(DEFAULT_ORDER)})",
    )
    args = ap.parse_args()
    want = [int(x) for x in args.levels.split(",") if x.strip()] or list(LEVELS)
    order = tuple(x.strip() for x in args.scheme.split(",") if x.strip()) or DEFAULT_ORDER
    for s in order:
        if s not in STEMS:
            ap.error(f"unknown scheme {s!r}; have {sorted(STEMS)}")

    print("scheme  T[K]   dT_max     t_max   dT_end  fallback   t_cross  above%   shape")
    print("-" * 88)
    missing = 0
    for scheme in order:
        stem = STEMS[scheme]
        for level in want:
            d = leg_dir(level, stem)
            if d is None:
                print(f"{scheme:<6} {level:>5}   (leg not found)")
                missing += 1
                continue
            t, temp = series(d / "TS_center_point.csv")
            # Completeness gate -- the same 98 %-of-endTime rule as
            # tscan_data.leg_status, and the same one ax_pool_release.py already used.
            # A mid-run leg has a centre still climbing out of ambient, so reading a
            # shape verdict off it invents a physical result out of a truncated window
            # (measured: an in-flight 783 K leg printed
            # `park6 783 -308.593 130s ... never above bath`).  Refuse loudly instead,
            # and count it as missing for the return code.  Complete legs are
            # character-for-character unchanged, so every archived table still
            # reproduces.
            t_end = ENDF[level]
            if not t or t[-1] < 0.98 * t_end:
                reached = t[-1] if t else 0.0
                print(
                    f"{scheme:<6} {level:>5}   (leg incomplete: "
                    f"t={reached:.0f}/{t_end:.0f} s -- no shape verdict, not quotable)"
                )
                missing += 1
                continue
            dt = [v - level for v in temp]
            i_max = max(range(len(dt)), key=lambda i: dt[i])
            fallback = dt[i_max] - dt[-1]
            above = [tt for tt, v in zip(t, dt) if v > 0.0]
            cross = above[0] if above else float("nan")
            above_pct = 100.0 * len(above) / len(dt)
            print(
                f"{scheme:<6} {level:>5}  {dt[i_max]:+8.3f}  {t[i_max]:6.0f}s  "
                f"{dt[-1]:+8.3f}  {fallback:8.3f}  {cross:8.0f}  {above_pct:5.1f}   "
                f"{classify(dt[i_max], fallback)}"
            )
        print()

    print("fallback = max(TS) - TS(t_end): how far the centre comes back down after its")
    print("maximum.  < 0.05 K means the curve never decays, so its 'peak' is a monotone")
    print("approach to the bath rather than a thermal excursion.  t_cross = first time the")
    print("centre passes the bath temperature; above% = fraction of the window spent above it.")
    return 1 if missing == len(order) * len(want) else 0


if __name__ == "__main__":
    sys.exit(main())
