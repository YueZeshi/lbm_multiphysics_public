"""Judge the absolute benchmark C-B1/C-B2/C-B3 against the 783 K OF reference.

Role:
    Mechanically evaluates the three absolute criteria pre-registered in
    docs/design/acceptance_rescoping_2026-11-23.md section 8.23: the t = 150 s
    triad (equal-depth surface, centre, X_mass), the early surface history at
    t = 20 s and 50 s, and the surface-minus-centre gradient at t = 150 s.
    Surface temperatures are reported under two conventions (design 8.24.1):
    the nearest solid cell at r = 12.2 mm in the equatorial plane (the exact
    analogue of the OF probe placement, and the default for the verdicts) and
    equal-depth binning around 0.5 mm (audit 5.86). Both are printed;
    --primary picks the one the verdict uses.
Callers:
    operator (acceptance work, audit 5.153); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from ref_energy_like_for_like import probes as point_probes
from ref_shape_judge import at_time, center_csv, frame_root, read_ref, read_sampling, surface_at
from surface_depth_profile import find_frame, parse_leg

REF_DIR = Path("data/reference/park_macro_tga/783K/of3d")
# 150 s solid mass the reference keeps: mass_yields.csv 150 s m_total_m0 = 0.574698
# => 1 - 0.574698 = 0.425302 = 42.5302 %.  This is what cb_judge measures (1 - m_s/m0
# over the solid species), NOT the wood conversion (56.88 %, audit 5.194).
REF_X_MASS_PP = 42.53


def no_teeth(message):
    print("NO TEETH: %s" % message)
    sys.exit(2)


def frame_mass(leg, t, args):
    """Solid mass in the leg frame nearest to t, from sum(rhos * V)."""
    try:
        path, stamp = find_frame(frame_root(leg), t, leg["dt"], args.tol)
    except SystemExit:
        return None, None
    with np.load(path) as d:
        if "rhos" not in d.files:
            return None, stamp
        rhos = np.asarray(d["rhos"], dtype=np.float64)
    if leg["fmt"] == "ax":
        nr, nz = rhos.shape
        r = (np.arange(nr) + 0.5) * leg["dx"]
        vol = (2.0 * np.pi * r * leg["dx"] * leg["dx"])[:, None]
    else:
        vol = leg["dx"] ** 3
    return float((rhos * vol).sum()), stamp


def mass_at(leg, t, args, cache):
    key = (leg["label"], round(t, 3))
    if key not in cache:
        cache[key] = frame_mass(leg, t, args)
    return cache[key][0]


SOLID_SPECIES = ("wood", "intermediate", "char")


def mass_series(base):
    """Solid mass series from the sampler: the three solid-species integrals."""
    base = Path(base)
    if not base.exists():
        return []
    per = {}
    for name in SOLID_SPECIES:
        direct = base / ("%s_S_global_integral.csv" % name)
        if not direct.exists():
            nested = sorted(base.glob("*/%s_S_global_integral.csv" % name))
            if not nested:
                return []
            direct = nested[0]
        rows = read_sampling(direct)
        if not rows:
            return []
        per[name] = dict(rows)
    times = sorted(set.intersection(*[set(d) for d in per.values()])) if per else []
    return [(t, sum(per[n][t] for n in SOLID_SPECIES)) for t in times]


def surface_point(leg, t, args):
    """Nearest solid cell at r = 12.2 mm in the equatorial plane (design 8.24.1)."""
    if leg["fmt"] != "3d":
        return None
    try:
        path, _stamp = find_frame(frame_root(leg), t, leg["dt"], args.tol)
    except SystemExit:
        return None
    with np.load(path) as d:
        sol = np.asarray(d["solid"], dtype=np.float64)
        ts = 250.0 + 2050.0 * np.asarray(d["TS_S"], dtype=np.float64)
    k = int(round(args.centre_z / leg["dx"] - 0.5))
    k = max(0, min(k, sol.shape[2] - 1))
    return float(point_probes(sol, ts, k, leg["dx"])[2])


def surface_shell(leg, t, args):
    """Volume-weighted solid mean over the 11.7-12.5 mm band (surface_history bands).

    Third convention, added after audit 5.196.3: the same frame gives +29.80 K (equatorial point),
    +30.91 K (pole csv) and +30.90 K (this band) on a 30 K criterion, so a verdict that reports fewer
    than three conventions is reporting a function of the choice. Arithmetic is surface_history's:
    solid cells inside the band, plain mean over cells (uniform dx^3 volume weight)."""
    if leg["fmt"] != "3d":
        return None
    try:
        path, _stamp = find_frame(frame_root(leg), t, leg["dt"], args.tol)
    except SystemExit:
        return None
    with np.load(path) as d:
        sol = np.asarray(d["solid"], dtype=np.float64)
        ts = 250.0 + 2050.0 * np.asarray(d["TS_S"], dtype=np.float64)
    dx = leg["dx"]
    axes = [(np.arange(n) + 0.5) * dx for n in sol.shape]
    gx, gy, gz = np.meshgrid(axes[0] - args.centre[0], axes[1] - args.centre[1],
                             axes[2] - args.centre_z, indexing="ij")
    r = np.sqrt(gx * gx + gy * gy + gz * gz)
    mask = (sol > 1e-6) & (r >= args.shell_lo) & (r <= args.shell_hi)
    if not mask.any():
        return None
    return float(ts[mask].mean())


def surface_csv(base, t, tol):
    """Surface point read from the sampler (1 s rows, survives ckpt trimming)."""
    rows = read_sampling(Path(base) / "TS_surface_point.csv")
    if not rows:
        nested = sorted(Path(base).glob("*/TS_surface_point.csv"))
        if nested:
            rows = read_sampling(nested[0])
    if not rows:
        return None
    return at_time(rows, t, tol)

def judge_margins(d_surf, d_cent, d_x, dd_max, d_grad, args):
    """Band margins in K (pp for X) for the three C-B criteria (audit 5.196.3).

    Split out of main so a gate can prove the flag fires on a thin margin and stays quiet on a
    comfortable one: the point of the flag is that a PASS at 0.2 K is not the same evidence as a
    PASS at 15 K when the sampling conventions themselves disagree by 2-4 K."""
    return [("C-B1 surface", args.surface_k - abs(d_surf)),
            ("C-B1 centre", args.centre_k - abs(d_cent)),
            ("C-B1 X", args.xmass_pp - abs(d_x)),
            ("C-B2 early", args.early_k - abs(dd_max)),
            ("C-B3 grad", args.gradient_k - abs(d_grad))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:FMT:DX:DT, repeatable (FMT = ax | 3d); DIR holds the ckpt frames")
    ap.add_argument("--sampling", action="append", default=None,
                    help="LABEL=DIR, repeatable; directory holding TS_center_point.csv")
    ap.add_argument("--ref", default=str(REF_DIR))
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--depth", type=float, default=5.0e-4)
    ap.add_argument("--bin", type=float, default=5.0e-4)
    ap.add_argument("--depth-max", type=float, default=3.0e-3)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--centre-z", type=float, default=0.150)
    ap.add_argument("--surface-k", type=float, default=20.0)
    ap.add_argument("--centre-k", type=float, default=10.0)
    ap.add_argument("--xmass-pp", type=float, default=3.0)
    ap.add_argument("--early-k", type=float, default=30.0)
    ap.add_argument("--gradient-k", type=float, default=30.0)
    ap.add_argument("--primary", choices=("point", "bin"), default="point",
                    help="which surface convention the verdicts use (design 8.24.1)")
    ap.add_argument("--shell-lo", type=float, default=11.7e-3,
                    help="inner radius of the shell convention (surface_history band 3)")
    ap.add_argument("--shell-hi", type=float, default=12.5e-3,
                    help="outer radius of the shell convention (surface_history band 3)")
    ap.add_argument("--spread", type=float, default=2.0,
                    help="measured spread between sampling conventions (K); a PASS whose margin is "
                         "below this is flagged MARGINAL-PASS (audit 5.178.2 / 5.180 / 5.196.3)")
    args = ap.parse_args(argv)
    args.edges = np.arange(0.0, args.depth_max + 0.5 * args.bin, args.bin)

    ref = Path(args.ref)
    ref_s = read_ref(ref / "temperature_probes_1s.csv", 6)
    ref_c = read_ref(ref / "temperature_probes_1s.csv", 4)

    legs = [parse_leg(item) for item in args.leg]
    sampling = {}
    for item in args.sampling or []:
        label, path = item.split("=", 1)
        sampling[label] = Path(path)

    ref_surf = {t: at_time(ref_s, t, args.tol) for t in (20.0, 50.0, 150.0)}
    ref_cent = at_time(ref_c, 150.0, args.tol)
    if ref_surf[150.0] is None or ref_cent is None:
        no_teeth("reference has no sample near t = 150 s")
    ref_grad = ref_surf[150.0] - ref_cent
    print("reference: %s" % ref)
    print("SIGN: d = ours - reference (positive => we are hotter)")
    print("  surface@20/50/150 = %.1f / %.1f / %.1f K, centre@150 = %.1f K, gradient = %.1f K"
          % (ref_surf[20.0], ref_surf[50.0], ref_surf[150.0], ref_cent, ref_grad))
    print()

    cache = {}
    verdicts = []
    for leg in legs:
        label = leg["label"]
        s150 = surface_at(leg, 150.0, args)
        s20 = surface_at(leg, 20.0, args)
        s50 = surface_at(leg, 50.0, args)
        base = sampling.get(label, Path(leg["dir"]))
        cent_rows = read_sampling(center_csv(base))
        cent = at_time(cent_rows, 150.0, args.tol)
        series = mass_series(base)
        if series:
            m0 = series[0][1]
            m150 = at_time(series, 150.0, args.tol)
        else:
            m0 = mass_at(leg, 0.0, args, cache)
            m150 = mass_at(leg, 150.0, args, cache)
        if s150 is None or s150[0] is None or cent is None or m0 in (None, 0.0) or m150 is None:
            verdicts.append((label, "NO TEETH",
                             "surface150=%s centre=%s m0=%s m150=%s" % (s150, cent, m0, m150)))
            continue
        surf_bin, _ = s150
        surf_pt = surface_point(leg, 150.0, args)
        surf = surf_pt if (args.primary == "point" and surf_pt is not None) else surf_bin
        x_mass = 100.0 * (1.0 - m150 / m0)
        grad = surf - cent
        d_surf = surf - ref_surf[150.0]
        d_cent = cent - ref_cent
        d_x = x_mass - REF_X_MASS_PP
        d_grad = grad - ref_grad
        print("leg %s" % label)
        print("  surface@150 %.2f K (d %+.2f)  centre@150 %.2f K (d %+.2f)  X_mass %.2f %% (d %+.2f pp)"
              % (surf, d_surf, cent, d_cent, x_mass, d_x))
        shell150 = surface_shell(leg, 150.0, args)
        print("  surface conventions: point %s / bin %.2f (%+.2f) / shell %s  primary=%s"
              % ("-" if surf_pt is None else "%.2f (%+.2f)" % (surf_pt, surf_pt - ref_surf[150.0]),
                 surf_bin, surf_bin - ref_surf[150.0],
                 "-" if shell150 is None else "%.2f (%+.2f)" % (shell150, shell150 - ref_surf[150.0]),
                 args.primary))
        print("  gradient %.2f K (d %+.2f)" % (grad, d_grad))
        early = []
        for t, got in ((20.0, s20), (50.0, s50)):
            val = got[0] if got is not None else None
            alt = None
            if args.primary == "point":
                # Design 8.24.1 names the equatorial nearest solid cell at r = 12.2 mm as the
                # analogue of the OF probe, so that convention governs the early history too.
                # audit 5.153.41: this block used to read TS_surface_point.csv first, which sits
                # on the z-axis pole at depth 0.2 mm; on a theta-asymmetric field (g1deep at
                # 150 s: north 752.8 K / south 773.3 K) the pole reads up to 24 K below the
                # equatorial cell and flipped C-B2 for that arm. The CSV is now a fallback only.
                pt = surface_point(leg, t, args)
                alt = surface_csv(base, t, args.tol)
                if pt is None:
                    pt = alt
                if pt is not None:
                    val = pt
            if val is None or ref_surf[t] is None:
                early.append((t, None, None, alt))
            else:
                early.append((t, val, val - ref_surf[t], alt))
        print("  early surface: " + "  ".join(
            "%ds=%s" % (t, "-" if v is None else "%.1f (%+.1f)" % (v, dd))
            for t, v, dd, _alt in early))
        shells = [surface_shell(leg, t, args) for t, _v, _dd, _a in early]
        if any(alt is not None for _t, _v, _dd, alt in early) or any(s is not None for s in shells):
            print("  early conventions: equatorial point %s / pole csv %s / shell %s"
                  % (" ".join("-" if v is None else "%.1f" % v for _t, v, _dd, _a in early),
                     " ".join("-" if a is None else "%.1f" % a for _t, _v, _dd, a in early),
                     " ".join("-" if s is None else "%.1f" % s for s in shells)))
        missing = [row[0] for row in early if row[1] is None]
        if missing:
            verdicts.append((label, "NO TEETH",
                             "no frame near %s; C-B2 cannot be judged (a trimmed checkpoint is not a FAIL)"
                             % ", ".join("%.0f s" % t for t in missing)))
            print("  C-B2 NOT JUDGEABLE: no frame near %s - re-run with the early frames kept"
                  % ", ".join("%.0f s" % t for t in missing))
            print()
            continue
        ok1 = abs(d_surf) <= args.surface_k and abs(d_cent) <= args.centre_k and abs(d_x) <= args.xmass_pp
        ok2 = all(v is not None and abs(dd) <= args.early_k for _t, v, dd, _alt in early)
        ok3 = abs(d_grad) <= args.gradient_k
        # Audit 5.196.3: the acceptance bands (30 K / 20 K) are now the same size as the spread between
        # sampling conventions (2.0-4.4 K measured, sign varies between arms), so a bare PASS can be a
        # function of which convention is primary. Report every margin and flag the thin ones.
        margins = judge_margins(d_surf, d_cent, d_x,
                                max(abs(dd) for _t, _v, dd, _a in early), d_grad, args)
        print("  margins (K or pp): " + " / ".join("%s %.2f" % (n, m) for n, m in margins))
        thin = [(n, m) for n, m in margins if 0.0 <= m < args.spread]
        if thin:
            print("  MARGINAL-PASS: %s (band margin below the %.2f convention spread)"
                  % (", ".join("%s %.2f" % (n, m) for n, m in thin), args.spread))
        verdicts.append((label, "C-B1 %s / C-B2 %s / C-B3 %s" % (
            "PASS" if ok1 else "FAIL", "PASS" if ok2 else "FAIL", "PASS" if ok3 else "FAIL"), ""))
        print("  C-B1 %s (surface %.2f<=%.1f, centre %.2f<=%.1f, X %.2f<=%.1f)"
              % ("PASS" if ok1 else "FAIL", abs(d_surf), args.surface_k, abs(d_cent), args.centre_k,
                 abs(d_x), args.xmass_pp))
        print("  C-B2 %s (early %s <= %.1f)" % ("PASS" if ok2 else "FAIL",
              " ".join("-" if dd is None else "%.1f" % abs(dd) for _t, _v, dd, _alt in early), args.early_k))
        print("  C-B3 %s (gradient %.2f <= %.1f)" % ("PASS" if ok3 else "FAIL", abs(d_grad), args.gradient_k))
        print()

    print("VERDICT:")
    for label, text, note in verdicts:
        print("  %-10s %s %s" % (label, text, note))
    judged = [v for v in verdicts if v[1] != "NO TEETH"]
    if not judged:
        no_teeth("no leg could be judged")
    allpass = all("FAIL" not in v[1] for v in judged)
    print("C-B overall: %s" % ("PASS" if allpass else "FAIL"))
    return 0 if allpass else 1


if __name__ == "__main__":
    sys.exit(main())
