"""Grid-independence reading: the 736 K dx/2 leg against its dx parent.

WHY THIS INSTRUMENT EXISTS
    `` section 13 launched
    `configs/ax_ofcp_T736_refine_dx2.yaml` to answer one question: is the missing
    centre overshoot at 736 K (experiment +58.6 K, ours +0.4 K) a discretisation
    artefact?  Answering it needs both legs read with the SAME ruler -- and the
    two legs do not end at the same physical time by construction (the refined
    leg's first stage stopped at 500 s; the parent's canonical level end is
    800 s).  So the hot spot is reported BOTH in the 0..500 s same-window form
    and in the full-window form, next to the completeness gate, and neither form
    is quoted without the other.

CONVENTIONS (inherited from the T-scan layer, not reinvented here)
    hot spot      = max(centre solid temperature) - furnace level [K]; the
                    quantity `plot_tscan_overlay.py` prints in panel (1).
    centre probe  = `TS_center_point`.  This level's experimental record is
                    `docs/comsol/pyrolysis_wood_experimental_data_T_center.txt`
                    (see `tscan_data.exp_temp_comsol`: 736 K is the only level
                    with a third radial record and no `temperature_park.csv`).
    dedup         = first row wins at an equal timestamp, the convention of
                    `sweep_leg_guard` / `tscan_data.ours`; a restart APPENDS to
                    the sampling CSVs, so the overlap carries two rows per time.
    leg identity  = `read_series(expect_run=...)` refuses a directory holding a
                    different run, so a leg swapped by an output-path slip is a
                    hard stop instead of a plausible number.

Read-only: no solver, no JIT, no writes.  ASCII-only prints (GBK console).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from sweep_leg_guard import read_series

REFINED = ROOT / "runs" / "sampling_ofcp_T736_refine_dx2"
RUN_R = "ax_ofcp_T736_refine_dx2"
END_R = 800.0
PARENT = ROOT / "runs" / "sampling_ofcp_T736_paperprop"
RUN_P = "ax_ofcp_T736_paperprop_radfix"
END_P = 800.0
LEVEL = 736.0
COMSOL = ROOT / "docs" / "comsol" / "pyrolysis_wood_experimental_data_T_center.txt"


def series(d: Path, stem: str, run: str):
    """Sampling series with the restart duplicates collapsed (first row wins)."""
    t, v = read_series(d, stem, run)
    t = np.array(t, float)
    v = np.array(v, float)
    o = np.argsort(t, kind="stable")
    t, v = t[o], v[o]
    return t[np.concatenate(([True], np.diff(t) > 0))], v[np.concatenate(([True], np.diff(t) > 0))]


def raw_rows(d: Path, stem: str, run: str) -> int:
    return len(read_series(d, stem, run)[0])


def window(t, v, hi):
    m = t <= hi
    return t[m], v[m]


def hot_spot(t, v, hi):
    """(peak, t of peak, peak - LEVEL) inside 0..hi; endpoints count."""
    tw, vw = window(t, v, hi)
    i = int(np.argmax(vw))
    return float(vw[i]), float(tw[i]), float(vw[i] - LEVEL)


def t50_mass_remaining(t, y):
    """t at which the REMAINING solid fraction crosses 0.5 (y decreasing)."""
    for k in range(1, len(y)):
        if y[k - 1] > 0.5 >= y[k]:
            return t[k - 1] + (0.5 - y[k - 1]) / (y[k] - y[k - 1]) * (t[k] - t[k - 1])
    return float("nan")


def inventory(d: Path, run: str):
    """(t, m_remaining/m0, char/m0, inter/m0, m0) for one leg."""
    tw, w = series(d, "wood_S_global_integral", run)
    _, ic = series(d, "intermediate_S_global_integral", run)
    _, ch = series(d, "char_S_global_integral", run)
    m0 = w[0]
    return tw, (w + ic + ch) / m0, ch / m0, ic / m0, m0


def main() -> int:
    fail = []

    print("== completeness (98 %-of-endTime gate, tscan_data.leg_status) ==")
    reports = []
    for tag, d, run, end in (("refined dx=5.0e-4", REFINED, RUN_R, END_R),
                             ("parent  dx=1.0e-3", PARENT, RUN_P, END_P)):
        t, v = series(d, "TS_center_point", run)
        t_end = float(t[-1])
        ok = t_end >= 0.98 * end
        if not ok:
            fail.append(f"{tag}: t_end={t_end:.1f}s < 98 % of endTime={end:.0f}s")
        reports.append((tag, t, v, t_end, ok))
        n_raw = raw_rows(d, "TS_center_point", run)
        print(f"  {tag}  run={run:<32s} t_end={t_end:7.1f}s endTime={end:6.0f}s "
              f"{'COMPLETE' if ok else 'PARTIAL -- NOT QUOTABLE'} "
              f"({n_raw - len(t)} duplicate timestamps dropped)")

    print(f"\n== hot spot = max(centre TS) - {LEVEL:.0f} K (endpoint counts) ==")
    for hi in (500.0, 800.0):
        print(f"  window 0..{hi:.0f} s" + ("" if hi <= reports[0][3] else "  [outside refined span]"))
        for tag, t, v, _t_end, _ok in reports:
            if hi > t[-1] + 1e-9:
                print(f"    {tag:<18s} span ends {t[-1]:6.1f}s -- window not reached")
                continue
            pk, tpk, hs = hot_spot(t, v, hi)
            print(f"    {tag:<18s} peak={pk:9.4f} K @ {tpk:7.2f}s  hot spot={hs:+8.4f} K")

    print("\n== centre temperature on a common grid [K] ==")
    tr, vr = reports[0][1], reports[0][2]
    tp, vp = reports[1][1], reports[1][2]
    print(f"  {'t [s]':>7s} {'refined':>10s} {'parent':>10s} {'d(ref-par)':>11s}")
    for q in (100.0, 200.0, 300.0, 350.0, 400.0, 433.7, 450.0, 500.0, 600.0, 700.0, 800.0):
        if q > tr[-1] + 1e-9 or q > tp[-1] + 1e-9:
            print(f"  {q:7.1f} {'-- leg not there yet --':>34s}")
            continue
        a = float(np.interp(q, tr, vr))
        b = float(np.interp(q, tp, vp))
        print(f"  {q:7.1f} {a:10.4f} {b:10.4f} {a - b:+11.4f}")

    print("\n== solid inventory, same two windows ==")
    for tag, d, run in (("refined", REFINED, RUN_R), ("parent", PARENT, RUN_P)):
        tw, m, ch, ic, _m0 = inventory(d, run)
        for hi in (500.0, 800.0):
            if hi > tw[-1] + 1e-9:
                continue
            twr, mr = window(tw, m, hi)
            print(f"  {tag:<8s}@ {hi:3.0f} s  wood/m0={np.interp(hi, tw, m - ch - ic):.5f} "
                  f"inter/m0={np.interp(hi, tw, ic):.5f} char/m0={np.interp(hi, tw, ch):.5f} "
                  f"Y_solid={mr[-1]:.5f}  X={1.0 - mr[-1]:.5f}  "
                  f"t50={t50_mass_remaining(twr, mr):7.2f}s")

    if COMSOL.exists():
        rows = [ln.replace(";", " ").split()
                for ln in COMSOL.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")]
        a = np.array([[float(x) for x in r[:2]] for r in rows if len(r) >= 2])
        tc, vc = a[:, 0], a[:, 1]
        i = int(np.argmax(vc))
        print("\n== experiment (COMSOL centre record for this level) ==")
        print(f"  peak={vc[i]:.4f} K @ t={tc[i]:.2f}s  hot spot={vc[i] - LEVEL:+.4f} K")
        for tag, t, v, _e, _o in reports:
            print(f"  {tag:<18s} at the experiment's peak time: "
                  f"{np.interp(tc[i], t, v):.4f} K  "
                  f"({np.interp(tc[i], t, v) - vc[i]:+.4f} K vs experiment)")
        print(f"  hot-spot gap closed by refinement: "
              f"{hot_spot(tr, vr, min(500.0, tr[-1]))[2] - hot_spot(tp, vp, 500.0)[2]:+.4f} K "
              f"in the 0..500 s window")

    if fail:
        print("\nREFUSED -- a leg is incomplete, so no verdict is printed:")
        for f in fail:
            print("  " + f)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
