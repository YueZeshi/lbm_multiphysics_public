"""Two-parameter feasibility of the radiation operator (gain x deposition depth).

Since the band operator's composite gain is 1 - (1-s)^n <= 1, the only two knobs
that can be turned without touching src for the near-surface temperature history are

    g = composite absorption gain  (in [0, 1])
    m = mean deposition depth      (mm, set by bandThickness at fixed absorption)

and only one pair of arms isolates the depth knob at constant gain:

    g1  : band 1.5 mm / a_s 180 / passes 40  gain 0.99992  m = 0.681 mm
    cl2 : band 0.5 mm / a_s 540 / passes 40  gain 0.99996  m = 0.235 mm

(all other properties identical: emissivity 1.0, exchangeCoef 2.0, reemission
on, bandSdfMode analytic, dx 1.0 mm, 150 s, near-surface probe on the equator at
0.5 mm depth).  d = ref - ours, so positive d means our arm is colder.

Role:
    Answer "is there a (gain, depth) pair that lands both the 20 s and the 150 s
    near-surface probe inside the acceptance bands?" from the two measured
    anchors, and print the predicted readings of candidate band thicknesses.

Callers:
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.173,
    docs/design/acceptance_rescoping_2026-11-23.md section 8.52.

Readings are the ones recorded in
tests/docs/experiments/park6_3d_2026-11-01/cb_arms.csv (cb_arm_table.py);
this script re-derives the Jacobian from them and never re-reads the runs.
"""

import numpy as np

# --- anchors (cb_arms.csv, 2026-11-27) -------------------------------------
REF = {"surf20": 455.81, "surf50": 574.19, "surf150": 756.56, "centre": 532.08,
       "x_mass": 42.53, "grad": 224.47}
BANDS = {"surf20": 30.0, "surf50": 30.0, "surf150": 20.0, "centre": 10.0,
         "x_mass": 3.0, "grad": 30.0}

G1 = {"gain": 0.99992, "m": 0.681, "surf20": 488.7, "surf50": 613.9,
      "surf150": 742.3, "centre": 531.2, "x_mass": 41.68}
CL2 = {"gain": 0.99996, "m": 0.235, "surf20": 503.1, "surf50": 615.4,
       "surf150": 726.2, "centre": 519.6, "x_mass": 35.34}

# gain slopes (g1 -> g08cf02, both exchangeCoef 0.2 after the flip; the pair is
# contaminated by the coupling change, so take the ratio and +-8 % as stated
# uncertainty)
GAIN_SLOPE = {"surf20": -163.5, "surf150": -176.5}


def d(arm):
    return {k: REF[k] - arm[k] for k in ("surf20", "surf50", "surf150", "centre",
                                         "x_mass")}


def slopes():
    """Per-mm depth slopes from the two anchors (d = ref - ours)."""
    dm = CL2["m"] - G1["m"]
    out = {}
    for k in ("surf20", "surf50", "surf150", "centre", "x_mass"):
        out[k] = (d(CL2)[k] - d(G1)[k]) / dm
    return out


def predict(m, gain=1.0):
    """Linear interpolation in m from g1, plus the gain correction."""
    sl = slopes()
    base = d(G1)
    dg = gain - G1["gain"]
    p = {}
    for k in ("surf20", "surf50", "surf150", "centre", "x_mass"):
        p[k] = base[k] + sl[k] * (m - G1["m"])
    # only the two calibrated gain slopes are applied; centre / X / surf50 keep
    # the depth part alone (their gain sensitivity is not measured in isolation)
    p["surf20"] += GAIN_SLOPE["surf20"] * dg
    p["surf150"] += GAIN_SLOPE["surf150"] * dg
    p["grad"] = (REF["surf150"] - p["surf150"]) - (REF["centre"] - p["centre"])
    return p


def verdict(p):
    out = {}
    for k, band in BANDS.items():
        out[k] = "PASS" if abs(p[k]) <= band else "FAIL"
    return out


def main():
    sl = slopes()
    print("anchors: g1 m=%.3f mm gain=%.5f | cl2 m=%.3f mm gain=%.5f"
          % (G1["m"], G1["gain"], CL2["m"], CL2["gain"]))
    print("d(g1)  = " + " ".join("%s %+.2f" % (k, v) for k, v in d(G1).items()))
    print("d(cl2) = " + " ".join("%s %+.2f" % (k, v) for k, v in d(CL2).items()))
    print("depth slopes (per mm, K or pp): "
          + " ".join("%s %+.1f" % (k, v) for k, v in sl.items()))
    print("gain slopes: surf20 %+.1f  surf150 %+.1f  (ratio %.2f)"
          % (GAIN_SLOPE["surf20"], GAIN_SLOPE["surf150"],
             GAIN_SLOPE["surf20"] / GAIN_SLOPE["surf150"]))

    # self-test: the anchors must be reproduced (guards against a sign slip)
    for k, v in d(G1).items():
        assert abs(predict(G1["m"], G1["gain"])[k] - v) < 1e-9, k
    assert abs(predict(CL2["m"], CL2["gain"])["surf20"] - d(CL2)["surf20"]) < 2.0

    # --- the linear solve: which (dg, dm) zeroes both surface probes? -------
    j = np.array([[GAIN_SLOPE["surf20"], sl["surf20"]],
                  [GAIN_SLOPE["surf150"], sl["surf150"]]], dtype=float)
    sol = np.linalg.solve(j, -np.array([d(G1)["surf20"], d(G1)["surf150"]]))
    print("\nlinear solve for d_surf20 = d_surf150 = 0: "
          "dg %+.4f (gain %.3f), dm %+.4f mm (m = %.3f mm)"
          % (sol[0], 1.0 + sol[0], sol[1], G1["m"] + sol[1]))
    print("  gain feasible (<= 1) ? %s" % ("YES" if 1.0 + sol[0] <= 1.0 else "NO"))

    # --- frontier with the gain pinned at its physical maximum --------------
    dm = -d(G1)["surf20"] / sl["surf20"]
    p = predict(G1["m"] + dm, 1.0)
    print("gain pinned at 1.000 -> need m = %.3f mm (dm %+.3f); "
          "predicted d_surf20 %+.2f, d_surf150 %+.2f"
          % (G1["m"] + dm, dm, p["surf20"], p["surf150"]))
    print("  gain that would zero d_surf150 alone: %.3f  (d_surf20 alone: %.3f)"
          % (1.0 + d(G1)["surf150"] / (-GAIN_SLOPE["surf150"]),
             1.0 + d(G1)["surf20"] / (-GAIN_SLOPE["surf20"])))

    # --- candidate band thicknesses (mean depth from band_dose_profile.py) --
    cands = [(1.00, 0.469, 0.99861), (1.10, 0.511, 0.99922), (1.15, 0.534, 0.99942),
             (1.20, 0.555, 0.99956), (1.25, 0.577, 0.99967), (1.30, 0.597, 0.99975),
             (1.35, 0.621, 0.99982), (1.40, 0.641, 0.99986), (1.50, 0.681, 0.99992)]
    print("\ncandidate bands (a_s 180, passes 40), predicted d = ref - ours:")
    print("  band mm  m mm   gain     d20     d50    d150   d_ctr    dX    d_grad  verdict")
    for band, m, gain in cands:
        p = predict(m, gain)
        v = verdict(p)
        nfail = sum(1 for x in v.values() if x == "FAIL")
        print("   %.2f   %.3f  %.5f  %+6.1f  %+6.1f  %+6.1f  %+6.1f  %+5.2f  %+6.1f   %s"
              % (band, m, gain, p["surf20"], p["surf50"], p["surf150"],
                 p["centre"], p["x_mass"], p["grad"],
                 "ALL PASS" if nfail == 0 else "%d FAIL" % nfail))
    print("\nnote: the two anchors bracket m in [0.235, 0.681]; every candidate"
          " above is an interpolation, not an extrapolation.")
    print("      d_ctr / dX in the table carry the depth part only (their gain"
          " sensitivity is not isolated in the arm set).")


if __name__ == "__main__":
    main()
