"""Centre hot spot by leg -- the table behind the accepted exotherm-gap note.

Role:
    Read ``sampling_<leg>/TS_center_point.csv`` for a list of legs, apply the
    repository's restart dedup rule (equal ``t`` -> keep the FIRST row, see
    ``scripts/experiments/tscan_data.py``), and print the centre hot spot
    (``max TS_center - T_bath``) with its time, the end-of-run centre value and
    the coverage of the window.  Optionally writes a bar chart next to the other
    T-scan figures.  Read-only over the data: no JIT, no field allocation, no
    writes outside ``_viz_flow_attribution/sweep``.

Callers:
    Evidence package ````
    (the 736 K column of its table), manual use while triaging the T-scan.

Why the run-name check:
    ``sweep_leg_guard.header_run`` names the run that actually wrote a directory.
    On two legs shared one output path and the second leg's
    ``clear: true`` rewrote the first leg's CSVs, so "the numbers are from the
    leg you think" is a claim that has to be checked, not assumed.  Pass
    ``--strict`` to turn a name mismatch into a hard failure.

Prints are ASCII-only: the native Windows console is GBK and a break inside a
decision table costs the whole run (see CONTRIBUTING.md, instrument discipline).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

from sweep_leg_guard import header_run, read_series  # noqa: E402
from tscan_data import SAMPLING_ROOT  # noqa: E402

DEFAULT_LEGS = (
    "ofcp_T736_paperprop",
    "ofcp_T736_park6",
    "ofcp_T736_exo_h0",
    "ofcp_T736_exo_h1e5",
    "ofcp_T736_exo_rhosfix",
    "ofcp_T736_refine_dx2",
)
T_BATH_736 = 736.0
# COMSOL centre record for the 736 K furnace: 794.57 K at 433.7 s, i.e. +58.57 K
# over the bath (docs/comsol/pyrolysis_wood_experimental_data_T_center.txt).
# Every other furnace level has its OWN reference (688 K: +34 K, decline 46 K,
# see the T-scan overlay doc §14.3) -- pass --ref-dt/--ref-t rather than reusing
# this one: a reference borrowed across temperatures is a wrong ruler.
REF_DT_DEFAULT = 58.57
REF_T_DEFAULT = 433.7


def series(leg: str, stem: str = "TS_center_point"):
    """(t, v) for one leg with the restart dedup rule applied (first row wins)."""
    d = SAMPLING_ROOT / f"sampling_{leg}"
    if not d.is_dir():
        return None, None, None
    t, v = read_series(d, stem)
    if t is None:
        return None, None, header_run(d)
    out_t, out_v, seen = [], [], set()
    for ti, vi in zip(t, v):
        if ti in seen:
            continue
        seen.add(ti)
        out_t.append(ti)
        out_v.append(vi)
    return out_t, out_v, header_run(d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legs", nargs="+", default=list(DEFAULT_LEGS))
    ap.add_argument("--t-bath", type=float, default=T_BATH_736)
    ap.add_argument("--t-end", type=float, default=800.0)
    ap.add_argument("--ref-dt", type=float, default=REF_DT_DEFAULT,
                    help="experiment centre overshoot at THIS furnace level [K]")
    ap.add_argument("--ref-t", type=float, default=REF_T_DEFAULT,
                    help="its time [s]; <= 0 prints the amplitude only")
    ap.add_argument("--ref-note", default=None,
                    help="provenance of the reference, printed beside it; default "
                         "derives it from --t-bath (never a cross-level constant)")
    ap.add_argument("--strict", action="store_true",
                    help="refuse when a directory's header names another run")
    ap.add_argument("--fig", action="store_true")
    a = ap.parse_args()

    rows = []
    print(f"t_bath = {a.t_bath:.1f} K   window = [0, {a.t_end:.0f}] s")
    print(f"{'leg':<26} {'run in header':<32} {'n':>4} {'t_end':>7} "
          f"{'hot spot':>8} {'t_peak':>7} {'centre@t_end':>12}")
    for leg in a.legs:
        t, v, run = series(leg)
        if t is None:
            print(f"{leg:<26} {'<no TS_center_point.csv>':<32} "
                  f"{'-':>4} {'-':>7} {'-':>8} {'-':>7} {'-':>12}")
            if a.strict:
                return 2
            continue
        if a.strict and run is not None and leg not in run:
            raise SystemExit(f"{leg}: header says run {run!r} -- refusing")
        w_t = [ti for ti in t if ti <= a.t_end]
        w_v = [vi for ti, vi in zip(t, v) if ti <= a.t_end]
        ipk = max(range(len(w_v)), key=lambda i: w_v[i])
        hot = w_v[ipk] - a.t_bath
        rows.append({"leg": leg, "run": run, "t_end": w_t[-1], "hot": hot,
                     "t_peak": w_t[ipk], "end": w_v[-1]})
        print(f"{leg:<26} {str(run):<32} {len(w_t):>4} {w_t[-1]:>7.1f} "
              f"{hot:>+8.3f} {w_t[ipk]:>7.1f} {w_v[-1]:>12.3f}")

    if rows:
        worst = max(rows, key=lambda r: r["hot"])
        # The provenance of the reference MUST come from the caller or from the
        # level, never from a constant: this default used to be the literal
        # "COMSOL 736 K centre record", so passing a 688 K reference without a
        # note printed "736 K" beside the 688 K number -- a wrong ruler labelled
        # as a right one, in the line a reader is most likely to cite.
        note = a.ref_note or f"experiment centre record at {a.t_bath:.0f} K"
        print(f"\nwidest centre hot spot: {worst['leg']} {worst['hot']:+.3f} K "
              f"@ {worst['t_peak']:.1f} s (t_end {worst['t_end']:.1f} s)")
        if a.ref_t > 0:
            print(f"experiment reference  : {a.ref_dt:+.2f} K @ {a.ref_t:.1f} s"
                  f"  ({note})")
        else:
            print(f"experiment reference  : {a.ref_dt:+.2f} K  ({note})")
        for r in rows:
            if r["t_end"] < a.t_end - 1.0:
                print(f"PARTIAL: {r['leg']} stops at {r['t_end']:.1f} s "
                      f"(window {a.t_end:.0f} s) -- do not quote as final")

    if a.fig and rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8.4, 4.4))
        names = [r["leg"].replace("ofcp_T736_", "") for r in rows]
        vals = [r["hot"] for r in rows]
        ax.bar(names, vals, color=["#4c72b0" if r["t_end"] >= a.t_end - 1.0
                                   else "#bbbbbb" for r in rows])
        ax.axhline(a.ref_dt, color="crimson", ls="--",
                   label=f"experiment {a.ref_dt:+.1f} K")
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_ylabel("centre hot spot  max(TS_center) - T_bath  [K]")
        ax.set_title(f"{a.t_bath:.0f} K furnace: centre overshoot by leg "
                     f"(grey = window truncated)")
        ax.legend()
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        out = (ROOT / "_viz_flow_attribution" / "sweep"
               / f"ax_hotspot_{a.t_bath:.0f}_by_leg.png")
        fig.savefig(out, dpi=140)
        print(f"PNG -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
