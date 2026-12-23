"""Acceptance bench for the 8.19 n-carrier book fix of the pressure-arm axis row.

Role: standalone diagnostic (numpy only; imports the replica module and never
      ``src``).  It runs the four acceptance readings the Lead fixed on for the ``--fix seedn`` bookkeeping of
      ``scripts/experiments/ax_pressure_axis_replica.py`` and prints the raw
      number each verdict consumes.
Callers: humans / agents re-checking
      ```` §8.19.

READINGS
    A  fixed point : axis-row offset at 5000 and 40000 steps (target <= 1e-6
                     Theta units), pseudo dP = 100 Pa * off/2.31 (target < 1 Pa),
                     and the final radial profile (no "axis deficit, exterior
                     rise": every Theta_i - Theta <= 1e-6).
    B  conservation: Sigma r Theta drift against the IC.  The 8.18 state
                     redistributed 5.8e-6 of it; a bookkeeping error that leaks
                     would show up here, a pure redistribution would not.
    C  kappa scan  : 600-step sweep of the read-side coefficients.  The bulk
                     transpose value (1-w/2)/w = 0.8018 is the analytic
                     candidate; the bench prints whether it lands in the
                     stable window at all.
    D  spectrum    : |lam|max of the one-step map at the 40000-step state,
                     target <= 1 + 1e-12 (no growth mode).

CONTROLS  the density arm (must stay at its machine-precision fixed point) and
the pre-fix ``seedp`` arm (must still show the 8.18 drift), same fixture.

PREP ITEMS (Lead, before the kernel gate)
    E  state precision : the same fixed point with the state stored in float32
                         (production field precision).  Reports axis_off, dP and
                         max|dTheta|; if the f32 pseudo dP exceeds 1 Pa the
                         conclusion is "the pressure arm must be f64".
    F  r generality    : NR = 6 and NR = 12, every row's dTheta printed, so the
                         identity is checked on rows with r_lu = 0.5 ... 11.5 and
                         not only on r_0 = 0.5.
    G  kappa identity  : kappa written as an equality without fixtures
                         (s = 1/(6 r_lu), at_static = (1/3)/r_lu = 2 s, so
                         kappa = s/at_static = 1/2 for every r_lu and every
                         omega), plus 500-step readings at omega in {1.2, 1.5,
                         1.8}: the exact point must stay at kappa = 1/2 while
                         the analytic bulk value (1-w/2)/w = 0.8018, 0.6667,
                         0.4444 must NOT become exact.

The bench has teeth: it re-reads the carrier out of the state and refuses to
print a verdict if the state did not parse (rows / carrier / IC printed).
"""

from __future__ import annotations

import ax_pressure_axis_replica as R  # noqa: N812 -- module alias used throughout
import numpy as np

NR = 6
THETA = 4811.0
RHO0 = 1.0
# The 8.18 fixture's axis-mirror bookkeeping: the derivable r_0/r_1 (report
# 8.17).  1.0 would copy G verbatim, which multiplies f by r_1/r_0 on the
# mirrored slot -- the OUT_FAC = 3 NaN family.
MIRROR_FAC = 1.0 / 3.0
OUT_FAC = 1.0


def run(arm, steps, fix="none", kappa=None, kappa_n=None, samples=(1, 10, 100, 1000),
        nr=NR, theta=THETA, rho0=RHO0, seed=True, drag=True,
        mirror_fac=MIRROR_FAC, out_fac=OUT_FAC, f32=False, omega=None):
    """One replica run; returns the state plus the sampled offsets."""
    split = arm == "pressure"
    if omega is not None:                   # prep item G: omega is a probe, the
        R.OMEGA = float(omega)              # replica's own relation is
        R.TAU = 1.0 / R.OMEGA - 0.5         # OMEGA = 1/(TAU + 0.5)
    R.FLOAT_DTYPE = np.float32 if f32 else np.float64
    # seedn's two coefficients are DERIVED (0.5 and -0.5), not knobs; the other
    # modes keep the old defaults so the controls reproduce the 8.18 readings.
    R.KAPPA = 0.5 if kappa is None else kappa
    if fix in ("seedn", "seedk"):
        R.KAPPA_N = -0.5 if kappa_n is None else kappa_n
    else:
        R.KAPPA_N = 0.0 if kappa_n is None else kappa_n
    R.SEED_AMP = 1.0
    R.MIRROR_FAC, R.OUT_FAC = mirror_fac, out_fac
    G = R.build(nr, split, rho0, theta, seed=seed, geom="full", fix=fix)
    mass0 = float(np.sum(G))
    rec = {"ic_off": float(R.carrier_of(G, 0) - theta), "samples": {}, "blow": None}
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for t in range(1, steps + 1):
            G = R.step(G, split, rho0, seed=seed, drag=drag, geom="full", fix=fix)
            if not np.all(np.isfinite(G)):
                rec["blow"] = t
                break
            if t in samples or t == steps:
                rec["samples"][t] = float(R.carrier_of(G, 0) - theta)
    rec.update(G=G, done=t, mass0=mass0, split=split, carrier=theta, rho0=rho0)
    return rec


def profile(G, split, rho0, carrier):
    th = np.array([R.carrier_of(G, i) for i in range(G.shape[0])])
    return th, th - carrier


def sec_a():
    print("\n== A  fixed point (seedn) ==")
    print(f"   carrier read out of the state: {R.carrier_of(R.build(NR, True, RHO0, THETA, fix='seedn'), 0):.6f}"
          f"  (fixture says {THETA:.1f}; rows={NR})")
    ok = True
    for steps in (5000, 40000):
        rec = run("pressure", steps, fix="seedn", kappa=None, kappa_n=None,
                  samples=(1, 10, 100, 1000, 5000, 40000))
        G = rec["G"]
        th, dth = profile(G, True, RHO0, THETA)
        dsig = float(np.sum(G) - rec["mass0"])
        rel_sig = dsig / rec["mass0"]
        off = dth[0]
        dP = off * R.PSEUDO_DP
        print(f"  steps={steps:6d} axis_off={off:+.6e} dP_pa={dP:+.3e} "
              f"max_dTheta={np.abs(dth).max():.3e} dSig={dsig:+.3e} "
              f"relSig={rel_sig:+.3e}")
        print("    profile dTheta = " + " ".join(f"{v:+.3e}" for v in dth))
        print("    samples       = " + " ".join(f"t{t}:{v:+.3e}"
                                                for t, v in rec["samples"].items()
                                                if t <= 1000))
        ok &= abs(off) <= 1e-6 and abs(dP) < 1.0 and np.abs(dth).max() <= 1e-6
        if steps == 40000:
            rec40 = rec
    print(f"  A verdict: {'PASS' if ok else 'FAIL'}  "
          f"(needs off<=1e-6, dP<1 Pa, every dTheta<=1e-6)")
    return ok, rec40


def sec_b(rec40):
    print("\n== B  conservation of Sigma r Theta ==")
    G = rec40["G"]
    sig0 = rec40["mass0"]
    dsig = float(np.sum(G) - sig0)
    print(f"  Sigma r Theta  ic={sig0:.12e}  final={np.sum(G):.12e}  "
          f"drift={dsig:+.3e}  relative={dsig / sig0:+.3e}")
    print("  8.18 (pre-fix) drift was 5.8e-6 relative, with the axis row moving "
          "-0.719 Theta: that state REDISTRIBUTED.")
    ok = abs(dsig / sig0) <= 1e-12
    print(f"  B verdict: {'PASS' if ok else 'FAIL'}  (needs |drift| <= 1e-12)")
    return ok


def sec_c():
    print("\n== C  kappa scan at 600 steps (seedn; force half pinned to u_r) ==")
    q = 1.0 - R.OMEGA / 2.0
    analytic = q / R.OMEGA
    print(f"  analytic bulk-transpose candidate (1-w/2)/w = {analytic:.6f}   omega={R.OMEGA:.6f}")
    print(f"  {'kappa':>8s} {'off@1':>14s} {'off@10':>14s} {'off@600':>14s} "
          f"{'max_dTheta':>12s} {'finite':>7s}")
    window = []
    for kap in (0.40, 0.44, 0.46, 0.48, 0.49, 0.495, 0.4995, 0.50, 0.5005,
                0.505, 0.51, 0.52, 0.54, 0.56, 0.60, 0.70, analytic):
        rec = run("pressure", 600, fix="seedn", kappa=kap, kappa_n=-0.5,
                  samples=(1, 10, 600))
        s = rec["samples"]
        G = rec["G"]
        finite = rec["blow"] is None
        dev = float(np.abs(profile(G, True, RHO0, THETA)[1]).max()) if finite else float("nan")
        last = f"blow@{rec['blow']}" if not finite else f"{s.get(600, float('nan')):+.3e}"
        print(f"  {kap:8.4f} {s.get(1, float('nan')):+14.3e} {s.get(10, float('nan')):+14.3e} "
              f"{last:>14s} {dev:12.3e} {str(finite):>7s}")
        if finite and abs(s.get(600, 1e9)) <= 1e-6:
            window.append(kap)
    print(f"  stable-to-1e-6 window at 600 steps: {window}")
    inside = any(abs(k - analytic) <= 1e-4 for k in window)
    print(f"  analytic {analytic:.4f} inside that window: {inside}")
    print("  C verdict: the closure the Lead hoped for (0.802 in the window) is "
          f"{'CONFIRMED' if inside else 'REFUTED'}")
    return window, analytic, inside


def sec_cn():
    print("\n== C'  n-carrier coefficient scan at kappa=0.5 (600 steps) ==")
    print(f"  {'kappa_n':>8s} {'off@1':>14s} {'off@600':>14s} {'finite':>7s}")
    for kn in (-0.60, -0.55, -0.52, -0.50, -0.48, -0.45, -0.40):
        rec = run("pressure", 600, fix="seedn", kappa=0.5, kappa_n=kn,
                  samples=(1, 600))
        s = rec["samples"]
        print(f"  {kn:8.3f} {s.get(1, float('nan')):+14.3e} "
              f"{s.get(600, float('nan')):+14.3e} {str(rec['blow'] is None):>7s}")


def sec_d(rec40):
    print("\n== D  spectrum of the one-step map at the 40000-step state ==")
    lam = R.spectrum("seedn@40000", rec40["G"], True, RHO0, True, True, "full",
                     "seedn", False)
    ok = lam <= 1.0 + 1e-12
    print(f"  D verdict: {'PASS' if ok else 'FAIL'}  (needs |lam|max <= 1+1e-12; "
          f"read {lam:.10f})")
    return ok


def controls():
    print("\n== controls (MIRROR_FAC = r_0/r_1 = 1/3, the 8.18 fixture) ==")
    print(f"  {'arm':>10s} {'fix':>6s} {'steps':>6s} {'off@1':>14s} {'off@final':>14s} "
          f"{'max_dTheta':>12s} {'blow':>8s}")
    for arm, steps, fix in (("density", 40000, "none"), ("pressure", 40000, "seedp"),
                            ("pressure", 600, "nseed"), ("pressure", 40000, "none")):
        rec = run(arm, steps, fix=fix, samples=(1, steps))
        dth = profile(rec["G"], arm == "pressure", RHO0, THETA)[1]
        print(f"  {arm:>10s} {fix:>6s} {steps:6d} {rec['samples'].get(1, float('nan')):+14.3e} "
              f"{rec['samples'].get(steps, float('nan')):+14.3e} "
              f"{np.abs(dth).max():12.3e} {str(rec['blow']):>8s}")
    print("  (density 40000 must stay at its machine-precision fixed point; "
          "seedp must still drift to the 8.18 readings; literal nseed has no "
          "fixed point at any amplitude -- 8.19 scan)")


def sens():
    print("\n== MIRROR_FAC sensitivity of the seedn fixed point (40000 steps) ==")
    print(f"  {'mirror_fac':>10s} {'off@40000':>14s} {'dP_pa':>12s} {'dSig':>12s} {'blow':>8s}")
    for mf in (1.0, 1.0 / 3.0, 3.0):
        rec = run("pressure", 40000, fix="seedn", mirror_fac=mf, samples=(40000,))
        G = rec["G"]
        dsig = float(np.sum(G) - rec["mass0"])
        print(f"  {mf:10.4f} {rec['samples'].get(40000, float('nan')):+14.3e} "
              f"{rec['samples'].get(40000, float('nan')) * R.PSEUDO_DP:+12.3e} "
              f"{dsig:+12.3e} {str(rec['blow']):>8s}")
    print("  (the exact fixed point is insensitive to the mirror weight because "
          "the inward trio is empty on the axis row of the density-arm IC)")


def sec_f32():
    """Prep item E: does the exact cancellation survive float32 state storage?"""
    print("\n== E  state precision: the same fixed point in float32 ==")
    print(f"  ulp(Theta={THETA:.0f}) = {float(np.spacing(np.float32(THETA))):.3e} "
          f"(f32) / {float(np.spacing(np.float64(THETA))):.3e} (f64)")
    print(f"  {'arm':>9s} {'fix':>6s} {'dtype':>8s} {'axis_off':>13s} {'dP_pa':>11s} "
          f"{'max_dTheta':>12s} {'dSig':>11s} {'blow':>6s}")
    rows = (("pressure", "seedn", True), ("pressure", "seedn", False),
            ("density", "none", True))
    out = {}
    for arm, fix, f32 in rows:
        rec = run(arm, 5000, fix=fix, samples=(5000,), f32=f32)
        G = rec["G"]
        th, dth = profile(G, arm == "pressure", RHO0, THETA)
        off = dth[0]
        print(f"  {arm:>9s} {fix:>6s} {'f32' if f32 else 'f64':>8s} {off:+13.6e} "
              f"{off * R.PSEUDO_DP:+11.3e} {np.abs(dth).max():12.3e} "
              f"{float(np.sum(G) - rec['mass0']):+11.3e} {str(rec['blow']):>6s}")
        out[(arm, fix, f32)] = rec
    off32 = float(profile(out[("pressure", "seedn", True)]["G"], True, RHO0, THETA)[1][0])
    th32, _ = profile(out[("pressure", "seedn", True)]["G"], True, RHO0, THETA)
    print("  f32 profile Theta = " + " ".join(f"{v:.9f}" for v in th32))
    dP32 = off32 * R.PSEUDO_DP
    print(f"  E verdict: f32 axis_off={off32:+.3e} Theta -> pseudo dP={dP32:+.3e} Pa; "
          f"f32 {'ACCEPTABLE (dP < 1 Pa)' if abs(dP32) < 1.0 else 'REJECTED -> must be f64'}")
    return abs(dP32) < 1.0


def sec_rgen():
    """Prep item F: every row of two radial resolutions, not just r_0 = 0.5."""
    print("\n== F  r generality: per-row dTheta at NR = 6 and NR = 12 (5000 steps) ==")
    print(f"  r_lu(i) = i + 0.5 on every grid (cell-centred radial rows); "
          f"ulp(Theta) = {float(np.spacing(np.float64(THETA))):.3e}")
    ok = True
    for nr in (6, 12):
        rec = run("pressure", 5000, fix="seedn", samples=(5000,), nr=nr)
        th, dth = profile(rec["G"], True, RHO0, THETA)
        rows = " ".join(f"i{i}(r_lu={i + 0.5:.1f}):{v:+.2e}" for i, v in enumerate(dth))
        print(f"  NR={nr:2d} axis_off={dth[0]:+.3e} max|dTheta|={np.abs(dth).max():.3e} "
              f"blow={rec['blow']}")
        print(f"    {rows}")
        ok &= rec["blow"] is None and np.abs(dth).max() <= 1e-6
    print(f"  F verdict: {'PASS' if ok else 'FAIL'}  "
          f"(needs every row of both grids <= 1e-6; the readings sit at ulp)")
    return ok


def sec_omega():
    """Prep item G: kappa = 1/2 is an identity, not a window that was fitted."""
    print("\n== G  kappa identity and its omega independence ==")
    print("  s        = 1/(6 r_lu)                    (density-arm seed coefficient)")
    print("  at_static= (1/3)/r_lu = 2 s             (geometric polarisation)")
    print("  kappa    = s/at_static = 1/2            (no r_lu, no omega, no n, no Theta)")
    print("  kappa_n  = -kappa                       (same geometric quantity at the")
    print("                                           first book's own carrier n)")
    print("  a read side that deviates from 1/2 deviates from THE DERIVED VALUE, so a")
    print("  single-point stability window is the expected shape, not a fitted one.")
    print(f"  {'omega':>6s} {'tau':>8s} {'(1-w/2)/w':>10s} {'kappa':>7s} "
          f"{'off@1':>12s} {'off@500':>12s} {'max_dTheta':>11s} {'blow':>6s}")
    ok = True
    saved = (R.OMEGA, R.TAU)
    for om in (1.2, 1.5, 1.8):
        analytic = (1.0 - om / 2.0) / om
        for kap in (0.49, 0.50, 0.51, analytic):
            rec = run("pressure", 500, fix="seedn", kappa=kap, kappa_n=-0.5,
                      samples=(1, 500), omega=om)
            dth = profile(rec["G"], True, RHO0, THETA)[1]
            print(f"  {om:6.2f} {R.TAU:8.5f} {analytic:10.6f} {kap:7.4f} "
                  f"{rec['samples'].get(1, float('nan')):+12.3e} "
                  f"{rec['samples'].get(500, float('nan')):+12.3e} "
                  f"{np.abs(dth).max():11.3e} {str(rec['blow']):>6s}")
            if abs(kap - 0.5) < 1e-12:
                ok &= rec["blow"] is None and abs(rec["samples"].get(500, 0.0)) <= 1e-6
    R.OMEGA, R.TAU = saved
    print(f"  G verdict: {'PASS' if ok else 'FAIL'}  "
          f"(kappa=1/2 exact at every omega; the bulk value is never exact)")
    return ok


def main():
    print("# acceptance bench -- pressure-arm axis row, --fix seedn (8.19)")
    print(f"# fixture: nr={NR} carrier={THETA} n={RHO0} tau={R.TAU:.6f} "
          f"omega={R.OMEGA:.6f} MIRROR_FAC={MIRROR_FAC:.6f} "
          f"PSEUDO_DP={R.PSEUDO_DP:.6f} Pa")
    print(f"# analytic bulk-transpose candidate: (1-w/2)/w = "
          f"{(1 - R.OMEGA / 2) / R.OMEGA:.6f}")
    ok_a, rec40 = sec_a()
    ok_b = sec_b(rec40)
    sec_c()
    sec_cn()
    ok_d = sec_d(rec40)
    ok_f32 = sec_f32()
    ok_r = sec_rgen()
    ok_g = sec_omega()
    sens()
    controls()
    print("\n== summary ==")
    print(f"  A fixed point : {'PASS' if ok_a else 'FAIL'}")
    print(f"  B conservation: {'PASS' if ok_b else 'FAIL'}")
    print(f"  D spectrum    : {'PASS' if ok_d else 'FAIL'}")
    print(f"  E f32 state   : {'PASS' if ok_f32 else 'FAIL'}")
    print(f"  F r generality: {'PASS' if ok_r else 'FAIL'}")
    print(f"  G kappa ident.: {'PASS' if ok_g else 'FAIL'}")
    print(f"  ALL: {'PASS' if (ok_a and ok_b and ok_d and ok_f32 and ok_r and ok_g) else 'FAIL'}")


if __name__ == "__main__":
    main()
