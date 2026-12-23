"""The radfix leg's verdict, on four axes at once.

Leg under review: `ax_ofcp_T688_paperprop_radfix` -- the PAPER's solid properties
(Zuk Table 6: cp 2400/1500/1500, k 0.25/0.20/0.20) plus the solid-weighted
radiation-area split, against the Park 2010 688 K macro-TGA experiment.

Four panels, because four separate questions were open:

  (1) does the particle's temperature history match the experiment at all?
  (2) THE USER'S CRITERION: is there a hot spot -- peak solid-centre MINUS ambient
      -- and does the curve come back down after it?
  (3) did the radiation-area fix do what it was registered to do?  Two probes on
      one particle surface must stop disagreeing.
  (4) the original question: does the reaction conserve mass, i.e. is
      wood == tar + syngas + char.

Panel (2) draws the experiment's ambient twice, because the experiment's own
particle never reaches the nominal 688 K furnace: its surface plateaus at 671 K,
so the centre's excess over what it can actually reach is 51 K, not 34 K.

Prints are ASCII only: the Windows console is GBK and the judgement console must
be re-runnable without PYTHONIOENCODING.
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

D = ROOT / "runs" / "sampling_ofcp_T688_paperprop"
PRE = ROOT / "runs" / "sampling_ofcp_T688"
REF = ROOT / "data" / "reference" / "park_macro_tga"
OUT = ROOT / "_viz_flow_attribution" / "sweep"
FURN = 688.0


def rd(d, stem):
    t, v = read_series(d, stem)
    if t is None:
        return None, None
    return np.array(t, float), np.array(v, float)


def rd_col(d, stem, col):
    p = d / f"{stem}.csv"
    rows = [r for r in csv.reader(p.open(encoding="utf-8-sig"))
            if r and not r[0].startswith("#")]
    return (np.array([float(r[0]) for r in rows[1:]]),
            np.array([float(r[col]) for r in rows[1:]]))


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


# ---------------------------------------------------------------- experiment
rows = [r for r in csv.reader((REF / "688K" / "experiment" / "temperature_park.csv")
                              .open(encoding="utf-8-sig"))
        if r and not r[0].lstrip().startswith("#")]
E = np.array([[float(x) for x in r] for r in rows])
te, es, ec = E[:, 0], E[:, 1], E[:, 2]
ie = int(np.argmax(ec))

# ---------------------------------------------------------------- our leg
tc, vc = rd(D, "TS_center_point")
ts, vs = rd(D, "TS_surface_point")
tq, vq = rd(D, "TS_ofs_point")
io = int(np.argmax(vc))
tp, vp = rd(PRE, "TS_surface_point")          # pre-fix pole probe, OF properties
tqq, vqq = rd(PRE, "TS_ofs_point")            # pre-fix equator probe

tw, w = rd(D, "wood_S_global_integral")
_, ch = rd(D, "char_S_global_integral")
_, ic = rd(D, "intermediate_S_global_integral")
_, tg = rd(D, "tar_S_global_integral")
_, sg = rd(D, "syngas_S_global_integral")
_, tar_out = rd_col(D, "tar_outlet_outlet_flux", 2)
_, syn_out = rd_col(D, "syngas_outlet_outlet_flux", 2)
w0 = w[0]
closure = (ch + ic + tg + sg + tar_out + syn_out) / w0

fig, ax = plt.subplots(2, 2, figsize=(16.6, 11.0))

# ---- (1) temperature history -----------------------------------------------
a = ax[0, 0]
a.plot(te, ec, lw=3.2, color="k", label="EXPERIMENT centre")
a.plot(te, es, lw=2.2, color="0.45", label="EXPERIMENT surface")
a.plot(tc, vc, lw=2.8, color="#d62728", label="ours centre (radfix)")
a.plot(ts, vs, lw=2.4, color="#2ca02c", label="ours surface, pole")
a.plot(tq, vq, lw=1.6, color="#17becf", ls="--", label="ours surface, equator")
a.axhline(FURN, color="k", ls=":", lw=1.6)
a.text(700, FURN + 6, "furnace / wall / inlet BC = 688 K", fontsize=9)
a.set_xlim(0, 1200)
a.set_ylim(290, 740)
a.set_xlabel("t [s]")
a.set_ylabel("temperature [K]")
a.set_title("(1) history: centre RMS 25.9 K, surface RMS 24.8 K\n"
            "(best of the 15 T688 legs on both)", fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=8.6, loc="lower right")

# ---- (2) the user's criterion ---------------------------------------------
a = ax[0, 1]
a.axhline(0.0, color="k", lw=1.2)
a.plot(te, ec - FURN, lw=3.2, color="k", label="EXPERIMENT centre - 688")
a.plot(te, ec - es[-5:].mean(), lw=2.0, color="0.45", ls="--",
       label=f"EXPERIMENT centre - its own plateau ({es[-5:].mean():.0f} K)")
a.plot(tc, vc - FURN, lw=2.8, color="#d62728", label="ours centre - 688")
a.plot([te[ie]], [ec[ie] - FURN], "o", ms=9, color="k", zorder=9)
a.plot([tc[io]], [vc[io] - FURN], "o", ms=9, color="#d62728", zorder=9)
a.annotate(f"HOT SPOT +34 K at t={te[ie]:.0f} s\nfalls 46 K afterwards",
           xy=(te[ie], ec[ie] - FURN), xytext=(-212, -30), textcoords="offset points",
           fontsize=9.4, weight="bold", arrowprops=dict(arrowstyle="->", lw=1.4))
a.annotate(f"ours +8.0 K at t={tc[io]:.0f} s,\nfalls 7.6 K afterwards",
           xy=(tc[io], vc[io] - FURN), xytext=(14, 46), textcoords="offset points",
           fontsize=9.4, weight="bold", color="#d62728",
           arrowprops=dict(arrowstyle="->", lw=1.4, color="#d62728"))
a.set_xlim(0, 1200)
a.set_ylim(-70, 55)
a.set_xlabel("t [s]")
a.set_ylabel("solid-centre T - ambient [K]")
a.set_title("(2) the criterion: a hot spot exists, and it decays --\n"
            "but it is 4.2x too small and peaks 130 s early",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=8.6, loc="lower left")

# ---- (3) the radiation-area fix -------------------------------------------
a = ax[1, 0]
Te, Re = rate(te, es)
Tp, Rp = rate(tp, vp)
Tq_, Rq_ = rate(tqq, vqq)
Tpo, Rpo = rate(ts, vs)
Tqo, Rqo = rate(tq, vq)
a.plot(Te, Re, lw=3.2, color="k", label="EXPERIMENT surface")
a.plot(Tp, Rp, lw=2.4, color="#d62728", alpha=.55,
       label="PRE-FIX pole (OF props) -- 5-9x")
a.plot(Tq_, Rq_, lw=2.4, color="#2ca02c", alpha=.55,
       label="PRE-FIX equator (OF props) -- 1.4-1.9x")
a.plot(Tpo, Rpo, lw=2.8, color="#d62728", ls="--",
       label="POST-FIX pole -- now 1.1-1.7x")
a.plot(Tqo, Rqo, lw=2.2, color="#17becf", ls="--",
       label="POST-FIX equator -- 0.9-1.7x")
a.set_xlim(440, 670)
a.set_ylim(0, 20)
a.set_xlabel("temperature [K]")
a.set_ylabel("dT/dt [K/s]")
a.set_title("(3) phase portrait: at equal T the driving difference is equal.\n"
            "The pole probe has fallen onto the equator probe",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=8.2, loc="upper right")

# ---- (4) mass closure ------------------------------------------------------
a = ax[1, 1]
a.plot(tw, closure * 100, lw=3.0, color="#1f77b4", label="(char+inter+tar+syngas)/wood0")
a.axhline(100.0, color="k", ls=":", lw=1.6)
a.text(640, 100.6, "exact closure", fontsize=9)
a.axhline(closure[-1] * 100, color="#d62728", ls="--", lw=1.8)
a.text(700, closure[-1] * 100 - 6.5, f"final {closure[-1] * 100:.2f} %  "
       f"({(1 - closure[-1]) * 100:.2f} % missing)", fontsize=9.6, color="#d62728",
       weight="bold")
a.set_xlim(0, 1200)
a.set_ylim(0, 108)
a.set_xlabel("t [s]")
a.set_ylabel("mass accounted for [% of initial wood]")
a.set_title("(4) the original question: wood == tar + syngas + char\n"
            "closes to 98.42 %, with tar 63.0 % + syngas 12.2 % leaving by the outlet",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=9.0, loc="lower right")

fig.suptitle("ax_ofcp_T688_paperprop_radfix vs the Park 2010 688 K macro-TGA experiment",
             fontsize=14.5, y=.985)
fig.text(.5, .935,
         "paper solid properties (cp 2400/1500/1500, k 0.25/0.20/0.20) + the "
         "solid-weighted radiation-area split;  1.58 % mass deficit, and a hot spot "
         "4.2x smaller than the experiment's",
         ha="center", fontsize=9.6, color="0.3")
fig.tight_layout(rect=(0, 0, 1, .918))
OUT.mkdir(parents=True, exist_ok=True)
p = OUT / "radfix_verdict.png"
fig.savefig(p, dpi=112)
print("[plot]", p.relative_to(ROOT))
print(f"[num] hot spot ours {vc[io] - FURN:+.3f} K at {tc[io]:.0f} s, "
      f"experiment {ec[ie] - FURN:+.3f} K at {te[ie]:.0f} s")
print(f"[num] pole/exp at 450/500/550 K = "
      f"{np.interp(450, Tpo, Rpo) / np.interp(450, Te, Re):.2f}/"
      f"{np.interp(500, Tpo, Rpo) / np.interp(500, Te, Re):.2f}/"
      f"{np.interp(550, Tpo, Rpo) / np.interp(550, Te, Re):.2f}  (was 6.5/6.0/8.7)")
print(f"[num] final closure {closure[-1]:.5f}, Y_char_end {ch[-1] / w0:.4f}")
