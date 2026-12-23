"""Verdict on the derived-alpha A/B: `ax_ofcp_T688_derivedA` / `_derivedB`
against `ax_ofcp_T688_paperprop_radfix` and the Park 2010 688 K experiment.

The legs differ ONLY in the solid thermal diffusivity, so every row below is a
one-variable comparison:

  paperprop   thermalDiff constant 1.6534391534391535e-07 = 0.25/(630*2400)
              (APPARENT density 630)                     -> alpha(0) 1.6534e-07
  derivedA    thermalDiff derived, solidCond 0.25/0.25/0.25 -> alpha(0) 9.9206e-08
  derivedB    thermalDiff derived, solidCond 0.25/0.20/0.20 -> alpha(0) 9.9206e-08

Pre-registered predictions (in the config headers, written before the runs):
  P1  alpha(0) = 9.920635e-08 on both derived legs            -> CONFIRMED by loader
  P2  the centre's 1.22-1.72x phase-portrait excess collapses toward 1.0
  P3  FALSIFIER: the t=100 s centre-equator gradient goes 222 K -> ~286 K, i.e.
      1.38x the experiment's 207 K.  If it does, the paperprop alpha was right.
  P4  B's char region is 1.25x less diffusive than A's, so B runs slightly colder late
  P5  conversion is the control: te10 358.6 s / char_end 0.2317 / centre Y_char=0.9
      at 633.9 s are the numbers to beat.

ASCII-only prints (GBK console).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from sweep_leg_guard import read_series  # noqa: E402

REF = ROOT / "data" / "reference" / "park_macro_tga"
FURN = 688.0

LEGS = [
    ("paperprop  alpha 1.6534e-07", ROOT / "runs" / "sampling_ofcp_T688_paperprop",
     "ax_ofcp_T688_paperprop_radfix"),
    ("derivedA   alpha 9.9206e-08", ROOT / "runs" / "sampling_ofcp_T688_derivedA",
     "ax_ofcp_T688_derivedA"),
    ("derivedB   alpha 9.9206e-08", ROOT / "runs" / "sampling_ofcp_T688_derivedB",
     "ax_ofcp_T688_derivedB"),
]


def rd(d, stem, run):
    """(t, values), de-duplicated on t keeping the FIRST occurrence.

    The two derived legs were killed at t=1035 s and restarted from the t=1000 s
    checkpoint, and the restart APPENDED to the existing CSV instead of truncating
    it, so 1000..1035 s appears twice.  A stable sort keeps the pre-kill row, which
    is the row we want: it makes the 0..1035 s half the clean first run and the
    1035..1200 s half the restarted one.

    The two copies are NOT identical: max |first - second| = 1.28e-3 K (A) /
    1.13e-3 K (B) over the overlap, i.e. the checkpoint restart is not bit-exact.
    That is 4 orders of magnitude below every signal in this file, so it does not
    move any number here -- but it is a measured property of the restart path and
    is recorded rather than assumed away.
    """
    t, v = read_series(d, stem, expect_run=run)
    if t is None:
        return None, None
    t = np.array(t, float)
    v = np.array(v, float)
    o = np.argsort(t, kind="stable")          # stable => first occurrence wins
    t, v = t[o], v[o]
    keep = np.concatenate(([True], np.diff(t) > 0))
    return t[keep], v[keep]


def rate(t, y):
    o = np.argsort(t, kind="stable")
    t, y = t[o], y[o]
    k = np.concatenate(([True], np.diff(t) > 0))
    t, y = t[k], y[k]
    d = np.gradient(y, t)
    o = np.argsort(y, kind="stable")
    T, R = y[o], d[o]
    k = np.concatenate(([True], np.diff(T) > 1e-9))
    return T[k], R[k]


def cross(t, y, level, rising=False):
    for k in range(1, len(y)):
        if (rising and y[k - 1] < level <= y[k]) or (not rising and y[k - 1] > level >= y[k]):
            f = (level - y[k - 1]) / (y[k] - y[k - 1]) if y[k] != y[k - 1] else 0.0
            return t[k - 1] + f * (t[k] - t[k - 1])
    return float("nan")


rows = [r for r in csv.reader((REF / "688K" / "experiment" / "temperature_park.csv")
                              .open(encoding="utf-8-sig"))
        if r and not r[0].lstrip().startswith("#")]
E = np.array([[float(x) for x in r] for r in rows])
TE, ES, EC = E[:, 0], E[:, 1], E[:, 2]
ie = int(np.argmax(EC))

print("=" * 112)
print("A. TEMPERATURE vs the experiment")
print("=" * 112)
print("  experiment: peak centre 722.0 K at 720 s -> hot spot +34.0 K, fall -46.0 K")
print()
# RMS over a COMMON window, so a leg that has not finished yet is not scored on a
# shorter (easier) slice than one that has.  Stated explicitly in the header.
ends = []
for lab, d, run in LEGS:
    tc, _ = rd(d, "TS_center_point", run)
    ts, _ = rd(d, "TS_surface_point", run)
    if tc is not None:
        ends.append(min(float(tc[-1]), float(ts[-1]), 1200.0))
WIN = min(ends) if ends else 1200.0
print(f"  RMS/bias window: 0..{WIN:.0f} s (the common window of every leg listed)")
print(f"  {'leg':30s} {'t_end':>6s} {'peak':>8s} {'tpk':>5s} {'HOTSPOT':>8s} {'fall':>7s} "
      f"{'RMS_c':>6s} {'bias_c':>7s} {'RMS_s':>6s} {'bias_s':>7s} {'2probe':>7s}")
store = {}
for lab, d, run in LEGS:
    tc, vc = rd(d, "TS_center_point", run)
    ts, vs = rd(d, "TS_surface_point", run)
    tq, vq = rd(d, "TS_ofs_point", run)
    if tc is None:
        print(f"  {lab:30s}  MISSING")
        continue
    store[lab] = dict(tc=tc, vc=vc, ts=ts, vs=vs, tq=tq, vq=vq, d=d, run=run)
    ipk = int(np.argmax(vc))
    m = TE <= WIN
    oc = np.interp(TE[m], tc, vc)
    os_ = np.interp(TE[m], ts, vs)
    spread = float(np.abs(vs - vq).max()) if vq is not None else float("nan")
    print(f"  {lab:30s} {tc[-1]:6.0f} {vc[ipk]:8.2f} {tc[ipk]:5.0f} "
          f"{vc[ipk] - FURN:+8.2f} {vc[-1] - vc[ipk]:+7.2f} "
          f"{np.sqrt(np.mean((oc - EC[m]) ** 2)):6.1f} {np.mean(oc - EC[m]):+7.1f} "
          f"{np.sqrt(np.mean((os_ - ES[m]) ** 2)):6.1f} {np.mean(os_ - ES[m]):+7.1f} "
          f"{spread:7.2f}")

print()
print("=" * 112)
print("B. PHASE PORTRAIT -- dT/dt at a shared T, centre and equator")
print("=" * 112)
Te, Re = rate(TE, ES)
TcE, RcE = rate(TE, EC)
print(f"  {'T [K]':>6s} {'exp_c':>8s} {'exp_s':>8s} | " +
      " ".join(f"{lab.split()[0]:>10s}" for lab, _, _ in LEGS if lab in store))
print(f"  {'':>6s} {'':>8s} {'':>8s} | " +
      " ".join(f"{'c / s':>10s}" for lab, _, _ in LEGS if lab in store))
for T in (350, 400, 450, 500, 550, 590, 630, 670):
    cells = []
    for lab, _, _ in LEGS:
        if lab not in store:
            continue
        v = store[lab]
        Tcv, Rcv = rate(v["tc"], v["vc"])
        Tqv, Rqv = rate(v["tq"], v["vq"])
        cells.append(f"{np.interp(T, Tcv, Rcv) / np.interp(T, TcE, RcE):5.2f}/"
                     f"{np.interp(T, Tqv, Rqv) / np.interp(T, Te, Re):5.2f}")
    print(f"  {T:6d} {np.interp(T, TcE, RcE):8.3f} {np.interp(T, Te, Re):8.3f} | "
          + " ".join(f"{c:>10s}" for c in cells))
print("  (each cell = ours/experiment, centre / equator)")

print()
print("=" * 112)
print("C. P3 FALSIFIER -- centre-to-equator gradient at t = 100 s")
print("=" * 112)
g_exp = float(np.interp(100, TE, ES) - np.interp(100, TE, EC))
print(f"  experiment  equator {np.interp(100, TE, ES):7.2f}  centre "
      f"{np.interp(100, TE, EC):7.2f}  gradient {g_exp:7.2f} K")
for lab, _, _ in LEGS:
    if lab not in store:
        continue
    v = store[lab]
    q = float(np.interp(100, v["tq"], v["vq"]))
    c = float(np.interp(100, v["tc"], v["vc"]))
    print(f"  {lab:30s} equator {q:7.2f}  centre {c:7.2f}  gradient {q - c:7.2f} K"
          f"   ratio to exp {(q - c) / g_exp:.3f}")

print()
print("=" * 112)
print("D. CONVERSION (P5)")
print("=" * 112)
print("  NOTE the ledger: the outlet cumulative is NOT checkpointed.  On the restarted")
print("  halves it resets to 0 at t=1000 s (measured: the pre-kill directory reads")
print("  3.39801693e-03 kg for tar at t=1000..1035 s, the restarted rows read 0.0 ->")
print("  4.6e-45).  The ledger is therefore read from the `_part1` directories, and the")
print("  closure is reported at t=1035 s, the last time every series is valid.  Past it")
print("  the measured outlet flux is ~4e-45 kg per 5 s, i.e. zero, so the extrapolation")
print("  is not doing any work.")
print()
print(f"  {'leg':30s} {'te10':>7s} {'te01':>7s} {'char_end':>9s} {'t(Y=.9)':>8s} "
      f"{'t(Y=.5)':>8s} {'Yc=.9':>7s} {'closure@1035':>13s}")
for lab, d, run in LEGS:
    tw, w = rd(d, "wood_S_global_integral", run)
    _, ch = rd(d, "char_S_global_integral", run)
    _, ic = rd(d, "intermediate_S_global_integral", run)
    _, tg = rd(d, "tar_S_global_integral", run)
    _, sg = rd(d, "syngas_S_global_integral", run)
    if tw is None:
        print(f"  {lab:30s}  MISSING")
        continue
    m0 = w[0]
    Y = (w + ic + ch) / m0
    tcc, cc = rd(d, "char_center_point", run)
    _, wc = rd(d, "wood_center_point", run)
    _, icc = rd(d, "inter_center_point", run)
    yc = cc / np.maximum(wc + icc + cc, 1e-30)

    def col(dd, stem, c):
        p = dd / f"{stem}.csv"
        rr = [r for r in csv.reader(p.open(encoding="utf-8-sig"))
              if r and not r[0].startswith("#")]
        t = np.array([float(r[0]) for r in rr[1:]])
        v = np.array([float(r[c]) for r in rr[1:]])
        o = np.argsort(t, kind="stable")
        t, v = t[o], v[o]
        k = np.concatenate(([True], np.diff(t) > 0))
        return t[k], v[k]

    dd = d.parent / (d.name + "_part1")
    src = dd if (dd / "tar_outlet_outlet_flux.csv").exists() else d
    tto, to = col(src, "tar_outlet_outlet_flux", 2)
    _, so = col(src, "syngas_outlet_outlet_flux", 2)

    # every term on the wood-integral grid, up to the last valid ledger time
    tmax = min(float(tw[-1]), float(tto[-1]), 1035.0)
    m = tw <= tmax
    tg_ = tw[m]
    clo = (np.interp(tg_, tw, ch) + np.interp(tg_, tw, ic)
           + np.interp(tg_, tw, tg) + np.interp(tg_, tw, sg)
           + np.interp(tg_, tto, to) + np.interp(tg_, tto, so)) / m0
    print(f"  {lab:30s} {cross(tw, w / m0, 0.10):7.1f} {cross(tw, w / m0, 0.01):7.1f} "
          f"{ch[-1] / m0:9.4f} {cross(tw, Y, 0.90):8.1f} {cross(tw, Y, 0.50):8.1f} "
          f"{cross(tcc, yc, 0.90, rising=True):7.1f} {clo[-1]:13.5f}")
print("  Zuk 2022 @688 K: te = 591 s (centre Y_char = 1), terminal char 0.27")
print("  736 K experiment (docs/comsol, DIFFERENT furnace T): Y_end 0.210, "
      "t(Y=0.9) 132.1 s")
print("  OF full3D anchor te(wood<=10% m0) = 369.7 s")
print()
print("  FIELD SNAPSHOTS: `vtk_ofcp_T688_derived{A,B}` was CLEARED by the restart's")
print("  `clear: true` and now holds only frames >= 200000 (t >= 1000 s); the 0..196000")
print("  frames are in `vtk_ofcp_T688_derived{A,B}_part1`.  Any field work must splice")
print("  the two.  The sampling CSVs were NOT cleared (they were appended to), which is")
print("  what produced the duplicated timestamps handled in `rd`.")
