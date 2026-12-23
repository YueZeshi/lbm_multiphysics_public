"""Consistency check: is the measured one-step branch ratio b explained by the
leg's own solid temperature history + the Arrhenius scheme alone?

b := share of consumed wood going M2 (wood->char1) = k2/(k1+k2).
Measured from the sampler CSVs as  (char1 + char/gamma) / (-wood)  (report §18.a).
Predicted here from the 7 solid-T probes, weighting b_inst by (a) shell volume
and (b) local total rate (k1+k2), for two kinetic parameter sets:

  LBM  Ea = 148000 / 117000 / 161000 J/mol      (config as shipped, Park 3 s.f.)
  OF   Ta = 1.78e4 / 1.4e4 / 1.9e4 K            (chemistryProperties, 2 s.f.)

Usage:  python scripts/experiments/ax_b_from_temperature.py <leg_dir> [more dirs]
"""
import sys

import numpy as np

R_GAS = 8.314441
A1, A2 = 2.0e10, 2.51e7
TA_LBM = (148000.0 / R_GAS, 117000.0 / R_GAS)
TA_OF = (1.78e4, 1.4e4)
PROBES = [("Ts_r2mm_point.csv", 2.0), ("Ts_r4mm_point.csv", 4.0),
          ("Ts_r6_25mm_point.csv", 6.25), ("Ts_r9mm_point.csv", 9.0),
          ("Ts_r11mm_point.csv", 11.0), ("Ts_r12_2mm_point.csv", 12.2)]
R_PART = 12.7  # mm


def load(path):
    return np.loadtxt(path, delimiter=",", skiprows=2)


def shell_weights():
    """Volume of the spherical shell each probe represents (edges at midpoints)."""
    r = [0.0] + [p[1] for p in PROBES] + [R_PART]
    edges = [r[0]]
    for i in range(1, len(r) - 1):
        edges.append(0.5 * (r[i] + r[i + 1]))
    edges.append(r[-1])
    w = []
    for i in range(len(PROBES)):
        w.append((edges[i + 1] ** 3 - edges[i] ** 3))
    w = np.array(w)
    return w / w.sum()


def b_inst(T, ta):
    k1 = A1 * np.exp(-ta[0] / T)
    k2 = A2 * np.exp(-ta[1] / T)
    return k2 / (k1 + k2), k1 + k2


def run(leg):
    wood = load(leg + "/wood_S_global_integral.csv")
    t, m0 = wood[:, 0], wood[1, 1]
    temps = np.stack([load(leg + "/" + f)[:, 1] for f, _ in PROBES])  # (nr, nt)
    wv = shell_weights()
    dw = -np.diff(wood[:, 1])                      # wood consumed per interval
    dw = np.maximum(dw, 0.0)
    if dw.sum() <= 0:
        print("no consumption"); return
    mid = slice(0, temps.shape[1] - 1)
    out = {}
    for tag, ta in (("LBM", TA_LBM), ("OF", TA_OF)):
        b, ktot = b_inst(temps[:, mid], ta)
        bv = (wv[:, None] * b).sum(0)                                  # volume-weighted
        bw = ((wv[:, None] * ktot * b).sum(0) / (wv[:, None] * ktot).sum(0))
        out[tag + "_vol"] = (bv * dw).sum() / dw.sum()
        out[tag + "_rate"] = (bw * dw).sum() / dw.sum()
    # measured from the very same CSVs (report §18.a identity, cumulative over
    # the span where wood actually decreases)
    inter = load(leg + "/intermediate_S_global_integral.csv")[:, 1]
    char = load(leg + "/char_S_global_integral.csv")[:, 1]
    n = inter + char / 0.65
    live = np.where(dw > 0)[0]
    i0, i1 = live[0], live[-1] + 1
    b_meas = (n[i1] - n[i0]) / (wood[i0, 1] - wood[i1, 1])
    print(leg)
    print("  measured b (dW-weighted identity) = %.4f" % b_meas)
    for k, v in out.items():
        print("  predicted b [%-9s] = %.4f   (vs measured %+.1f %%)"
              % (k, v, 100 * (v / b_meas - 1)))
    print("  OF/LBM prediction ratio: vol %.4f  rate %.4f"
          % (out["OF_vol"] / out["LBM_vol"], out["OF_rate"] / out["LBM_rate"]))
    # The two weightings bracket the true (unknown) consumption weighting.
    # Solve the bracket fraction alpha from the measured b under the leg's own
    # parameter set, then apply that same alpha to the OF-set bracket: the
    # weighting is a property of the field, not of the parameter labels.
    lo, hi = out["LBM_rate"], out["LBM_vol"]
    if hi > lo:
        alpha = (b_meas - lo) / (hi - lo)
        pred_of = out["OF_rate"] + alpha * (out["OF_vol"] - out["OF_rate"])
        print("  bracket fraction alpha = %.3f  ->  same-field b with OF Ea = %.4f"
              % (alpha, pred_of))


if __name__ == "__main__":
    for leg in sys.argv[1:]:
        run(leg.rstrip("/"))
