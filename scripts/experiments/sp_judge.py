"""Role: Judge a 879 K same-mesh cross-format pair (design 8.73.3/8.73.8).

Callers: operator deck for runs/_ax879dx08dt125 + runs/_t879dx08 (0.80 mm) and
         runs/_r9ax + runs/_t879dx10d125 (1.00 mm, the dose-matched pair of design 8.76.7);
         tests/core/test_sp_judge_teeth.py checks the anchors below are present.

Reads only the sampler CSVs that lbm3d_acceptance.py reads, so the numbers printed
here are the same numbers the acceptance table would record at t = 150 s.
The verdict is RECORD-ONLY: this pair does not enter any battery, and the
pre-registered disproof legs (A/B/C of design 8.73.3) are reported alongside.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lbm3d_acceptance as acc  # noqa: E402

T_END = 150.0
# 783 K same-mesh anchors from tests/docs/experiments/park6_3d_2026-11-01/
# lbm3d_acceptance_legs_analytic.csv (t783a, the ax:0.80mm / 3d:0.80mm rows):
# X = 18.161371 and 18.510940, TS_center = 479.957411 and 480.444031 (those are TS, not
# the TF_center 481.644 / 482.568 of the same rows).  The 0.80 mm 783 K pair therefore agrees to
# 0.350 pp on X and 0.924 K on TS_center -- that is what the 10 pp leg of design
# 8.73.3 is measured against (a 29x jump would be a temperature-dependent gap).
X783_AX = 18.1614
X783_3D = 18.5109
TSC783_AX = 479.957
TSC783_3D = 480.444
# The 1.00 mm rows of the same t783a table (ax:1.0mm / 3d:1.0mm):
# X = 18.394500 / 18.635100, TS_center = 481.233 / 481.150.
X783_AX_10 = 18.3945
X783_3D_10 = 18.6351
TSC783_AX_10 = 481.233
TSC783_3D_10 = 481.150
# Anchors keyed by the pair's dx [m].  A pair is only comparable to the 783 K
# rows that ran the SAME mesh, so the dx selects the reference line.
PAIRS = {
    8.0e-4: (X783_AX, X783_3D, TSC783_AX, TSC783_3D),
    1.0e-3: (X783_AX_10, X783_3D_10, TSC783_AX_10, TSC783_3D_10),
}
DX_TOL = 1.0e-9
DX_GAP_PP = 10.0
DTS_GAP_K = 10.0
# The ax 0.80 mm leg can only run at half the registered DT (OI-38): dx = 0.80 mm with
# dt = 2.5e-3 NaNs.  S-P3 exists so a leg that silently ran the registered DT (and hence
# stalled) cannot pass as this pair's ax column.
AX_DT = 1.25e-3
AX_DT_TOL = 1.0e-9

# The registered 879 K pairs are NOT dt-matched.  The ax column has always run 1.25e-3 for
# dx = 1.00 mm (and 0.80 mm only runs at all at that dt, OI-38), while the 3D column ran
# 2.5e-3; the 783 K 1.00 mm rows are 2.5e-3 on BOTH sides, so the asymmetry is a property of
# the 879 K pair, not of the meshes.  A mixed dt makes dX a format+dt delta, so the judge says
# so out loud and --expect-3d-dt turns "the 3D leg must be the registered one" into a hard leg.
DT_ASYM = {1.0e-3: (1.25e-3, 2.5e-3)}


def no_teeth(msg):
    print("NO TEETH: " + msg)
    raise SystemExit(2)


def parse_leg(spec):
    if "=" not in spec:
        no_teeth("--leg expects LABEL=DIR[:dx], got %r" % spec)
    label, _, rest = spec.partition("=")
    dx = None
    if ":" in rest:
        rest, _, mm = rest.rpartition(":")
        try:
            dx = float(mm) * 1.0e-3
        except ValueError:
            no_teeth("cannot read a dx from %r" % mm)
    if not Path(rest).is_dir():
        no_teeth("leg dir does not exist: %s" % rest)
    return label, rest, dx


def banner(run_dir):
    root = acc._sampler_dir(run_dir)
    path = root / "TS_center_point.csv"
    if not path.is_file():
        no_teeth("no TS_center_point.csv under %s" % run_dir)
    head = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if not head:
        no_teeth("empty TS_center_point.csv under %s" % run_dir)
    out = {}
    for key in ("dx", "dt"):
        hit = re.search(key + r"=([0-9.eE+-]+)", head[0])
        if hit:
            out[key] = float(hit.group(1))
    return out, root


def last_t(run_dir):
    root = acc._sampler_dir(run_dir)
    rows = acc._rows(root / "TS_center_point.csv")
    if not rows:
        no_teeth("no samples in %s" % run_dir)
    return rows[-1][0]


def nan_scan(run_dir):
    root = acc._sampler_dir(run_dir)
    bad = []
    for name, fname in acc.SERIES:
        for t, v in acc._rows(root / fname):
            if math.isnan(v) or math.isinf(v):
                bad.append((name, t, v))
                break
    return bad


def read_row(label, run_dir, dx, t):
    row = acc._leg_row(label, run_dir, t, dx if dx else 0.0)
    if row is None:
        return None
    return {
        "label": label,
        "t_s": float(row["t_s"]),
        "TS_center": float(row["TS_center"]),
        "TS_surface": float(row["TS_surface"]),
        "TF_surface": float(row["TF_surface"]),
        "X_pct": float(row["X_pct"]),
    }


def fmt(row):
    return ("  %-10s t=%7.3f  TS_center=%8.3f  TS_surface=%8.3f  TF_surface=%8.3f  X=%7.3f %%"
            % (row["label"], row["t_s"], row["TS_center"], row["TS_surface"],
               row["TF_surface"], row["X_pct"]))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="judge a 879 K same-mesh cross-format pair (dx 0.80 or 1.00 mm)")
    ap.add_argument("--leg", action="append", default=[],
                    help="LABEL=DIR[:dx_mm]; exactly one ax* and one 3d* label")
    ap.add_argument("--t", type=float, default=T_END)
    ap.add_argument("--ax-dt", type=float, default=AX_DT,
                    help="dt the ax leg is registered at (default %g, the 1.0 mm pair)"
                         % AX_DT)
    ap.add_argument("--expect-3d-dt", type=float, default=None,
                    help="hard-check the 3D leg's banner dt (the registered 879 K pair runs "
                         "the ax column at 1.25e-3 and the 3D column at 2.5e-3)")
    args = ap.parse_args(argv)
    if len(args.leg) != 2:
        no_teeth("need exactly two --leg LABEL=DIR[:dx], got %d" % len(args.leg))

    legs = [parse_leg(s) for s in args.leg]
    kinds = {}
    for label, run_dir, dx in legs:
        low = label.lower()
        kind = "ax" if low.startswith("ax") else ("3d" if low.startswith("3d") else None)
        if kind is None:
            no_teeth("label %r must start with 'ax' or '3d'" % label)
        if kind in kinds:
            no_teeth("two legs of kind %s" % kind)
        kinds[kind] = (label, run_dir, dx)
    if set(kinds) != {"ax", "3d"}:
        no_teeth("need one ax leg and one 3d leg")
    if Path(kinds["ax"][1]).resolve() == Path(kinds["3d"][1]).resolve():
        no_teeth("both --leg point at the same directory, so every delta would be 0 by "
                 "construction (that is not a cross-format measurement)")

    # ---- S-P3 (self-evidence): the banner dx/dt and the last sample must agree with the design.
    meta = {}
    for kind, (label, run_dir, dx) in kinds.items():
        b, root = banner(run_dir)
        lt = last_t(run_dir)
        bad = nan_scan(run_dir)
        meta[kind] = {"label": label, "dir": run_dir, "banner": b, "last_t": lt,
                      "nan": bad, "dx_arg": dx, "root": root}
        print("  %-3s %-10s dir=%s" % (kind, label, run_dir))
        print("      banner dx=%s dt=%s   last sample t=%.3f s%s"
              % (b.get("dx"), b.get("dt"), lt,
                 "" if not bad else "   NaN in %s at t=%.3f" % (bad[0][0], bad[0][1])))
        if dx is not None and b.get("dx") is not None and abs(dx - b["dx"]) > 1e-9:
            no_teeth("%s label says dx=%g but the sampler printed dx=%g"
                     % (kind, dx, b["dx"]))
        if kind == "ax" and b.get("dt") is not None and abs(b["dt"] - args.ax_dt) > AX_DT_TOL:
            no_teeth("S-P3: the ax leg runs at dt=%g, but this pair is registered at dt=%g "
                     "(dx = 0.80 mm at the registered dt NaNs, OI-38)" % (b["dt"], args.ax_dt))

    # ---- the two legs must share one dx, and it must be a registered pair mesh.
    seen = []
    for kind, m in meta.items():
        if m["banner"].get("dx") is None:
            no_teeth("%s banner carries no dx" % kind)
        if m["dx_arg"] is not None and abs(m["dx_arg"] - m["banner"]["dx"]) > DX_TOL:
            no_teeth("%s label says dx=%g but the sampler printed dx=%g"
                     % (kind, m["dx_arg"], m["banner"]["dx"]))
        seen.append(m["banner"]["dx"])
    if abs(seen[0] - seen[1]) > DX_TOL:
        no_teeth("the two legs ran different meshes (dx=%g vs dx=%g); a cross-format "
                 "pair must share dx" % (seen[0], seen[1]))
    pair_dx = seen[0]
    hits = [k for k in PAIRS if abs(k - pair_dx) <= DX_TOL]
    if not hits:
        no_teeth("no 783 K anchor for dx=%g; registered pair meshes are %s"
                 % (pair_dx, ", ".join("%.2f mm" % (k * 1e3) for k in sorted(PAIRS))))
    asym = [v for k, v in DT_ASYM.items() if abs(k - pair_dx) <= DX_TOL]
    got_3d_dt = meta["3d"]["banner"].get("dt")
    if asym:
        ax_dt_reg, d3_dt_reg = args.ax_dt, asym[0][1]
        if got_3d_dt is not None and abs(got_3d_dt - ax_dt_reg) > AX_DT_TOL:
            print("  DT-ASYM: ax dt=%g vs 3d dt=%g on this pair (registered: ax %g / 3d %g); "
                  "dX/dTS below mix FORMAT and dt -- do not cite them as a format-only gap"
                  % (meta["ax"]["banner"].get("dt"), got_3d_dt, ax_dt_reg, d3_dt_reg))
    if args.expect_3d_dt is not None:
        if got_3d_dt is None:
            no_teeth("the 3d leg banner carries no dt, so --expect-3d-dt cannot be checked")
        if abs(got_3d_dt - args.expect_3d_dt) > AX_DT_TOL:
            no_teeth("the 3d leg runs at dt=%g, but --expect-3d-dt asked for %g"
                     % (got_3d_dt, args.expect_3d_dt))
    anchor_ax, anchor_3d, anchor_tsc_ax, anchor_tsc_3d = PAIRS[hits[0]]
    print("  pair dx=%.2f mm, 783 K anchors X %.4f / %.4f %%, TS_center %.3f / %.3f K"
          % (pair_dx * 1e3, anchor_ax, anchor_3d, anchor_tsc_ax, anchor_tsc_3d))

    # ---- S-P0: both legs must have a reading at t_end and be finite.
    s_p0 = True
    for kind, m in meta.items():
        if m["nan"]:
            s_p0 = False
            print("  S-P0 %s: NaN/Inf at t=%.3f in %s" % (kind, m["nan"][0][1], m["nan"][0][0]))
        if m["last_t"] < args.t - 1.0:
            s_p0 = False
            print("  S-P0 %s: sampler stops at t=%.3f s, the pair asks for %.3f s"
                  % (kind, m["last_t"], args.t))
    print("  S-P0 %s" % ("PASS (both legs complete and finite)" if s_p0 else "FAIL"))

    rows = {}
    for kind, (label, run_dir, dx) in kinds.items():
        if not s_p0:
            continue
        row = read_row(label, run_dir, dx, args.t)
        if row is None:
            s_p0 = False
            continue
        rows[kind] = row

    if not s_p0 or len(rows) != 2:
        # ---- disproof legs A and C: ax NaN / 3D NaN before t_end.
        for kind in ("ax", "3d"):
            if meta[kind]["nan"]:
                leg = "A" if kind == "ax" else "C"
                print("  DISPROOF %s: %s leg NaN before %.0f s -> 0.80 mm pair 879 K is "
                      "NOT RUNNABLE, OI-38 becomes a structural limit" % (leg, kind, args.t))
        print("VERDICT NOT JUDGEABLE (S-P0 failed)")
        return 2

    print()
    print("  S-P1 readings at t=%.1f s (sampler CSVs, same numbers the battery would record)" % args.t)
    for kind in ("ax", "3d"):
        print(fmt(rows[kind]))

    d_x = rows["ax"]["X_pct"] - rows["3d"]["X_pct"]
    d_tsc = rows["ax"]["TS_center"] - rows["3d"]["TS_center"]
    d_tss = rows["ax"]["TS_surface"] - rows["3d"]["TS_surface"]
    d_783_x = anchor_ax - anchor_3d
    d_783_tsc = anchor_tsc_ax - anchor_tsc_3d
    print()
    print("  S-P2 record (delta = ax - 3d, RECORD not a criterion; batteries unchanged)")
    print("      dX        = %+7.3f pp   (783 K same-mesh: %+7.3f pp, ratio %.1fx)"
          % (d_x, d_783_x, (abs(d_x) / abs(d_783_x)) if d_783_x else float("nan")))
    print("      dTS_center= %+7.3f K    (783 K same-mesh: %+7.3f K)" % (d_tsc, d_783_tsc))
    print("      dTS_surf  = %+7.3f K" % d_tss)

    fired = []
    if abs(d_x) > DX_GAP_PP:
        fired.append("B")
        print("  DISPROOF B: |dX| %.2f pp > %.1f pp while the 783 K pair reads %.2f pp -> "
              "K-DEPENDENT-FORMAT-GAP (temperature-dependent cross-format gap; must NOT be "
              "attributed to dx being too coarse)" % (abs(d_x), DX_GAP_PP, abs(d_783_x)))
    if abs(d_tsc) > DTS_GAP_K:
        print("  NOTE: |dTS_center| %.2f K > %.1f K at 879 K (783 K pair reads %.2f K)"
              % (abs(d_tsc), DTS_GAP_K, abs(d_783_tsc)))
    if not fired:
        print("  DISPROOF none fired: |dX| %.2f pp <= %.1f pp" % (abs(d_x), DX_GAP_PP))
    print("VERDICT RECORDED%s" % ("" if not fired else " with disproof leg " + ",".join(fired)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
