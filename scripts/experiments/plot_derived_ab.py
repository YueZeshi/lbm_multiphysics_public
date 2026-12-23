"""The derived-alpha A/B, four panels.

  (1) centre and surface temperature against the Park 2010 688 K experiment
  (2) the user's criterion: peak solid-centre MINUS ambient, and the decay after it
  (3) the centre phase portrait, dT/dt at a shared T
  (4) THE MONEY PANEL: centre time-domain bias against the t=100 s spatial gradient.
      Zeroing the bias wants a SMALLER alpha; fixing the gradient wants a LARGER one.
      The two diagnostics point in opposite directions, so no single alpha satisfies
      both -- which is the whole result of this A/B.

ASCII-only prints (GBK console).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from sweep_leg_guard import read_series  # noqa: E402

REF = ROOT / "data" / "reference" / "park_macro_tga"
OUT = ROOT / "_viz_flow_attribution" / "sweep"
FURN = 688.0

LEGS = [
    ("paperprop  alpha 1.6534e-07", ROOT / "runs" / "sampling_ofcp_T688_paperprop",
     "ax_ofcp_T688_paperprop_radfix", "#d62728", "-"),
    ("derivedA   alpha 9.9206e-08", ROOT / "runs" / "sampling_ofcp_T688_derivedA",
     "ax_ofcp_T688_derivedA", "#1f77b4", "--"),
    ("derivedB   alpha 9.9206e-08", ROOT / "runs" / "sampling_ofcp_T688_derivedB",
     "ax_ofcp_T688_derivedB", "#2ca02c", "-."),
]


def rd(d, stem, run):
    t, v = read_series(d, stem, expect_run=run)
    if t is None:
        return None, None
    t = np.array(t, float)
    v = np.array(v, float)
    o = np.argsort(t, kind="stable")
    t, v = t[o], v[o]
    k = np.concatenate(([True], np.diff(t) > 0))
    return t[k], v[k]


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


rows = [r for r in csv.reader((REF / "688K" / "experiment" / "temperature_park.csv")
                              .open(encoding="utf-8-sig"))
        if r and not r[0].lstrip().startswith("#")]
E = np.array([[float(x) for x in r] for r in rows])
TE, ES, EC = E[:, 0], E[:, 1], E[:, 2]
ie = int(np.argmax(EC))

data = {}
for lab, d, run, col, ls in LEGS:
    tc, vc = rd(d, "TS_center_point", run)
    ts, vs = rd(d, "TS_surface_point", run)
    tq, vq = rd(d, "TS_ofs_point", run)
    data[lab] = dict(tc=tc, vc=vc, ts=ts, vs=vs, tq=tq, vq=vq, col=col, ls=ls)

fig, ax = plt.subplots(2, 2, figsize=(16.8, 11.4))

# ---- (1) temperature history
a = ax[0, 0]
a.plot(TE, EC, lw=3.4, color="k", label="EXPERIMENT centre", zorder=9)
a.plot(TE, ES, lw=2.0, color="0.5", label="EXPERIMENT surface", zorder=8)
for lab, d, run, col, ls in LEGS:
    v = data[lab]
    a.plot(v["tc"], v["vc"], lw=2.6, color=col, ls=ls, label=f"{lab.split()[0]} centre")
    a.plot(v["ts"], v["vs"], lw=1.5, color=col, ls=":", alpha=.75,
           label=f"{lab.split()[0]} surface")
a.axhline(FURN, color="k", ls=":", lw=1.5)
a.text(700, FURN + 6, "ambient BC = 688 K", fontsize=9)
a.set_xlim(0, 1200)
a.set_ylim(290, 745)
a.set_xlabel("t [s]")
a.set_ylabel("temperature [K]")
a.set_title("(1) temperature history: cutting alpha by 1.667x moves the centre from\n"
            "+8.6 K too hot to -6.0/-7.2 K too cold -- the error changes sign",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=7.6, ncol=2, loc="lower right")

# ---- (2) the hot spot
a = ax[0, 1]
a.axhline(0.0, color="k", lw=1.2)
a.plot(TE, EC - FURN, lw=3.4, color="k", label="EXPERIMENT centre - 688", zorder=9)
for lab, d, run, col, ls in LEGS:
    v = data[lab]
    ipk = int(np.argmax(v["vc"]))
    a.plot(v["tc"], v["vc"] - FURN, lw=2.6, color=col, ls=ls,
           label=f"{lab.split()[0]}  +{v['vc'][ipk] - FURN:.2f} K @ {v['tc'][ipk]:.0f} s")
    a.plot([v["tc"][ipk]], [v["vc"][ipk] - FURN], "o", ms=8, color=col, zorder=9)
a.plot([TE[ie]], [EC[ie] - FURN], "o", ms=10, color="k", zorder=10)
a.annotate(f"experiment +34.0 K @ 720 s,\nfalls 46 K afterwards",
           xy=(TE[ie], EC[ie] - FURN), xytext=(-215, -34), textcoords="offset points",
           fontsize=9.6, weight="bold", arrowprops=dict(arrowstyle="->", lw=1.4))
a.annotate("all three legs: +7.6..+8.0 K,\npeak 130 s early, fall ~7 K",
           xy=(640, 7.6), xytext=(-30, -78), textcoords="offset points",
           fontsize=9.6, weight="bold", color="#d62728",
           arrowprops=dict(arrowstyle="->", lw=1.4, color="#d62728"))
a.set_xlim(0, 1200)
a.set_ylim(-70, 50)
a.set_xlabel("t [s]")
a.set_ylabel("solid-centre T - ambient [K]")
a.set_title("(2) the criterion: alpha barely moves the hot spot -- +8.03 -> +7.60/+7.73 K.\n"
            "It is NOT the alpha that limits the overshoot",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=8.4, loc="lower left")

# ---- (3) phase portrait
a = ax[1, 0]
Te, Re = rate(TE, ES)
TcE, RcE = rate(TE, EC)
a.plot(TcE, RcE, lw=3.4, color="k", label="EXPERIMENT centre", zorder=9)
for lab, d, run, col, ls in LEGS:
    v = data[lab]
    T, R = rate(v["tc"], v["vc"])
    a.plot(T, R, lw=2.6, color=col, ls=ls, label=lab.split()[0])
a.set_xlim(330, 700)
a.set_ylim(0, 2.9)
a.set_xlabel("temperature [K]")
a.set_ylabel("centre dT/dt [K/s]")
a.set_title("(3) centre phase portrait: at 350-500 K the derived legs land on the\n"
            "experiment (1.02-1.46x) where paperprop sat at 1.22-1.72x",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=8.6, loc="upper right")

# ---- (4) the disagreement
a = ax[1, 1]
pts = []
for lab, d, run, col, ls in LEGS:
    v = data[lab]
    m = TE <= 1200
    bias = float(np.mean(np.interp(TE, v["tc"], v["vc"]) - EC))
    g = float(np.interp(100, v["tq"], v["vq"]) - np.interp(100, v["tc"], v["vc"]))
    alpha = 1.6534391534391535e-07 if "1.6534" in lab else 9.920635e-08
    pts.append((alpha, bias, g / 207.0, col, lab))
    a.plot([bias], [g / 207.0], "o", ms=13, color=col, zorder=9)
    dy = 9 if "A" in lab.split()[0] else -19
    a.annotate(lab.split()[0], xy=(bias, g / 207.0), xytext=(9, dy),
               textcoords="offset points", fontsize=9.6, weight="bold", color=col)
a.axvline(0.0, color="k", ls="--", lw=1.5)
a.axhline(1.0, color="k", ls="--", lw=1.5)
a.text(0.6, 0.98, "zero centre bias", fontsize=9.2, rotation=90, va="bottom")
a.text(-14.5, 1.005, "experiment gradient (t = 100 s)", fontsize=9.2)
a.set_xlim(-14.5, 12.5)
a.set_ylim(0.98, 1.34)
a.set_xlabel("centre time-domain bias over 0..1200 s [K]")
a.set_ylabel("t = 100 s centre-equator gradient / experiment")
a.set_title("(4) THE RESULT: the two diagnostics point the OPPOSITE way.\n"
            "No single alpha satisfies both -- the residual is profile SHAPE, not scale",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)

fig.suptitle("derived-alpha A/B: ax_ofcp_T688_derivedA / _derivedB against "
             "ax_ofcp_T688_paperprop_radfix and the Park 2010 688 K experiment",
             fontsize=14.2, y=.988)
fig.text(.5, .955,
         "the legs differ ONLY in the solid thermal diffusivity: "
         "1.6534e-07 = 0.25/(630*2400) apparent-density  vs  9.9206e-08 = "
         "0.25/(1050*2400) matrix-density",
         ha="center", fontsize=9.8, color="0.3")
fig.subplots_adjust(left=.055, right=.985, top=.90, bottom=.055, hspace=.30, wspace=.17)
OUT.mkdir(parents=True, exist_ok=True)
p = OUT / "derived_ab_verdict.png"
fig.savefig(p, dpi=112)
print("[plot]", p.relative_to(ROOT))
for alpha, bias, gr, col, lab in pts:
    print(f"[num] {lab:30s} alpha {alpha:.4e}  bias {bias:+6.2f} K  gradient {gr:.3f}x")
# the alpha that would zero the centre bias, by linear interpolation
(_, b1, _, _, _), (_, b2, _, _, _) = pts[0], pts[1]
a1 = 1.6534391534391535e-07
a2 = 9.920635e-08
a0 = a1 + (0.0 - b1) / (b2 - b1) * (a2 - a1)
print(f"[num] linear interpolation for zero centre bias: alpha = {a0:.4e} m^2/s "
      f"({a0 / a1:.3f}x the apparent-density value)")
print(f"[num] but that alpha would push the t=100 s gradient further from 1.0, not toward it")
