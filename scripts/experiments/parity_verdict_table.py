"""Role: one table that answers "is 3D consistent with ax" on every criterion at once.

Callers: `docs/audit/parity_acceptance_criteria_proposal_2026-11-16.md` (the decision
table), devlog entries that quote a verdict matrix.

It reads the two sampling trees per temperature and prints, for each temperature:

* `dT_surf`  -- 3D minus ax surface temperature at ``--time`` (band ±20 K);
* `dT_core`  -- the same for the pellet centre (band ±10 K);
* `dX`       -- same-time conversion difference (band ±2 pp), informational only when
  the two clocks differ by a measured lag;
* `dX_cf`    -- CLOCK-FREE conversion difference (3D at ``t + lag`` vs ax at ``t``), the
  pre-registered criterion (README §8.42/§8.48);
* `verdict`  -- PASS only if every criterion that applies is inside its band.

Missing clock (neither side reaches ``--level``) is not a failure: with no ignition there
is no phase difference, so the same-time conversion is the clock-free conversion
(this is the same rule as `judge_tolerance_bench.py --clock-free`).

Exit codes: 0 every temperature PASS, 1 at least one FAIL, 2 NO TEETH (no pair found).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "scripts/experiments/judge_tolerance_bench.py"
TAGS = ("T633", "T688", "T736", "T783", "T831", "T879")
# The 879 K 3D evidence lives in the older tree; it is the same caliber (README §8.23).
LEGACY_3D = {"T879": "runs/park6_3d_2026-11-01_parity/park6_T879_3d_parity/T879"}
# One-sided ignition: the 1 % onset exists on one side only, so the lag cannot be measured
# from it. Values come from `curve_shift_gate.py --level 0.5` (README §8.44).
LAG_ONE_SIDED = {"T736": -3.05}


def _bench():
    spec = importlib.util.spec_from_file_location("judge_tolerance_bench", BENCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("judge_tolerance_bench", module)
    spec.loader.exec_module(module)
    return module


def _pair(root: Path, tag: str, layout: str = "six") -> tuple[Path, Path]:
    """Resolve the two evidence directories for one temperature.

    ``six``  -- 150 s trees: ``<root>/<TAG>_{ax,3d}150/<TAG>`` (with a legacy map for 879);
    ``long`` -- 300 s trees: ``<root>/<TAG>_{ax,3d}300`` (the CSVs sit at the tree root).
    """
    if layout == "long":
        return root / f"{tag}_ax300", root / f"{tag}_3d300"
    ax = root / f"{tag}_ax150" / tag
    legacy = LEGACY_3D.get(tag)
    d3 = (ROOT / legacy) if legacy else (root / f"{tag}_3d150" / tag)
    return ax, d3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(ROOT / "runs/park6_six"))
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument(
        "--layout",
        choices=("six", "long"),
        default="six",
        help="six = 150 s trees under <root>/<TAG>_{ax,3d}150; long = 300 s twins under <root>/<TAG>_{ax,3d}300",
    )
    ap.add_argument("--level", type=float, default=0.01, help="ignition level used for the lag")
    ap.add_argument("--band-surface", type=float, default=20.0, help="[K]")
    ap.add_argument("--band-core", type=float, default=10.0, help="[K]")
    ap.add_argument("--band-conversion", type=float, default=2.0, help="[percentage points]")
    args = ap.parse_args(argv)

    bench = _bench()
    root = Path(args.root)
    if not root.exists():
        print(f"NO TEETH: {root} does not exist", file=sys.stderr)
        return 2

    print(f"## parity verdict table -- t = {args.time:g} s, root = {root}")
    print(
        "| T [K] | dT_surf [K] | dT_core [K] | dX [pp] | lag [s] | dX_cf [pp] | verdict |"
    )
    print("|---|---|---|---|---|---|---|")

    any_fail = False
    rows = 0
    compared = 0
    for tag in TAGS:
        ax, d3 = _pair(root, tag, args.layout)
        if not (ax / "TS_surface_point.csv").exists() or not (d3 / "TS_surface_point.csv").exists():
            continue
        wood0 = bench.WOOD0_DEFAULT
        rows += 1
        fails: list[str] = []

        d_ts = d_tc = d_x = d_xcf = None
        for stem, store in (
            ("TS_surface_point", "surf"),
            ("TS_center_point", "core"),
        ):
            a = bench.read_series(ax / f"{stem}.csv")
            b = bench.read_series(d3 / f"{stem}.csv")
            ta = bench._interp({float(t): a[t] for t in a}, args.time)
            tb = bench._interp({float(t): b[t] for t in b}, args.time)
            if ta is None or tb is None:
                continue
            if store == "surf":
                d_ts = tb - ta
            else:
                d_tc = tb - ta

        wa = {float(t): v for t, v in bench.read_series(ax / "wood_S_global_integral.csv").items()}
        wb = {float(t): v for t, v in bench.read_series(d3 / "wood_S_global_integral.csv").items()}
        ma = bench._interp(wa, args.time)
        mb = bench._interp(wb, args.time)
        lag = None
        if ma is not None and mb is not None:
            d_x = 100.0 * ((1.0 - mb / wood0) - (1.0 - ma / wood0))
            on_a = bench._onset(wa, wood0, args.level)
            on_b = bench._onset(wb, wood0, args.level)
            if on_a is not None and on_b is not None:
                lag = on_b - on_a
            elif tag in LAG_ONE_SIDED:
                lag = LAG_ONE_SIDED[tag]
            if lag is None:
                d_xcf = d_x  # no ignition on either side: same-time IS clock-free
            else:
                shifted = bench._interp(wb, args.time + lag)
                d_xcf = None if shifted is None else 100.0 * (mb - shifted) / wood0
                if d_xcf is not None:
                    d_xcf = -100.0 * (shifted - ma) / wood0
        if d_ts is not None and abs(d_ts) > args.band_surface:
            fails.append("surf")
        if d_tc is not None and abs(d_tc) > args.band_core:
            fails.append("core")
        if d_xcf is not None and abs(d_xcf) > args.band_conversion:
            fails.append("X")
        missing = [
            name
            for name, value in (("surface", d_ts), ("core", d_tc), ("conversion", d_x))
            if value is None
        ]
        if missing:
            # A still-running leg buffers its CSV, so "no sample" means "not measured yet".
            # Judging PASS on the columns that did arrive would be a vacuous green.
            verdict = f"n/a (missing {', '.join(missing)})"
        else:
            verdict = "PASS" if not fails else f"**FAIL** ({', '.join(fails)})"
        any_fail = any_fail or bool(fails)
        compared = compared + (0 if missing else 1)

        def fmt(v: float | None, spec: str) -> str:
            return "--" if v is None else format(v, spec)

        print(
            f"| {tag[1:]} | {fmt(d_ts, '+.2f')} | {fmt(d_tc, '+.2f')} | {fmt(d_x, '+.2f')} | "
            f"{fmt(lag, '+.2f')} | {fmt(d_xcf, '+.2f')} | {verdict} |"
        )

    if rows == 0:
        print("NO TEETH: no (ax, 3D) pair found under the root", file=sys.stderr)
        return 2
    if compared == 0:
        print(
            f"NO TEETH: no pair has a sample at t={args.time:g} s "
            f"(rows seen: {rows}; a running leg buffers its CSV)",
            file=sys.stderr,
        )
        return 2
    print(f"\nrows: {rows}, verdict: {'PASS' if not any_fail else 'FAIL'}")
    return 0 if not any_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
