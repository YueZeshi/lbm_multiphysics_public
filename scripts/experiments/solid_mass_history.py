"""Solid mass history from checkpoint frames.

Role: integrate the solid species densities (`specie_<name>_S`, kg per unit TOTAL volume) of a
park6 leg over its frames, so the criterion E-P3 (150 s mass against the macro-TGA experiment)
can be judged from frames that already exist instead of from a sampling column that was never
written (audit 5.229 registered E-P3 as NOT JUDGEABLE for exactly that reason).
Callers: manual; audit 5.231 / design 8.76.20.6 read its table for E-P3 and for the
"late ignition then runaway" shape of our conversion.

Teeth: fewer than two frames, or a zero initial solid mass, is NO TEETH (exit 2); total solid mass
growing by more than MASS_GROWTH_TOL between consecutive frames is a violation (exit 1) because
R89 forbids creating solid mass out of thin air. A frame whose rank does not match FMT is a loud
SystemExit naming both (a 2D ax frame read as 3d weights every cell by dx^3 instead of 2 pi r dx^2,
which silently shifts m_tot/m0: 0.58120 instead of 0.46635 on runs/_r9axwet21ea40kepsb07).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

SOLID_SPECIES = ("wood", "intermediate", "char")
MASS_GROWTH_TOL = 0.01
RANK_OF_FMT = {"3d": 3, "ax": 2}


def check_rank(path, ndim, fmt):
    """Refuse a frame whose rank disagrees with FMT (R16: no silent fallback on a convention)."""
    want = RANK_OF_FMT[fmt]
    if ndim != want:
        raise SystemExit(
            "frame %s is %dD but FMT=%s expects %dD -- ax legs need ':ax'; the default '3d' weights "
            "every cell by dx^3 instead of 2 pi r dx^2, which silently shifts m_tot/m0 "
            "(0.58120 vs 0.46635 on runs/_r9axwet21ea40kepsb07)" % (Path(path).name, ndim, fmt, want)
        )


def frames_of(root):
    """Return the sorted frames of a leg, searching the run dir and its ckpt dir (audit 5.230)."""
    root = Path(root)
    out = []
    for cand in (root, root / "ckpt"):
        if cand.is_dir():
            out.extend(sorted(cand.glob("step_*.npz")))
    return out


def cell_volumes(shape, dx, fmt):
    """Return the per-cell volume (3D: dx^3; ax: 2 pi r dr dz with cell-centred r)."""
    if fmt == "3d":
        return np.full(shape, dx ** 3, dtype=np.float64)
    if fmt == "ax":
        ni, nj = shape
        r = (np.arange(ni) + 0.5) * dx
        vol = 2.0 * np.pi * r * dx * dx
        return np.broadcast_to(vol[:, None], shape).astype(np.float64)
    raise SystemExit("unknown fmt %r (3d | ax)" % (fmt,))


def masses(path, dx, fmt):
    """Return (t, {species: mass}) for one frame."""
    with np.load(path) as d:
        first = np.asarray(d["specie_%s_S" % SOLID_SPECIES[0]], dtype=np.float64)
        check_rank(path, first.ndim, fmt)
        vol = cell_volumes(first.shape, dx, fmt)
        t = float(np.asarray(d["t"]).ravel()[0]) if "t" in d.files else float("nan")
        out = {}
        for name in SOLID_SPECIES:
            key = "specie_%s_S" % name
            if key not in d.files:
                raise SystemExit("frame %s has no %s (species not solid in this leg?)" % (path.name, key))
            out[name] = float((np.asarray(d[key], dtype=np.float64) * vol).sum())
    return t, out


def history(leg_dir, dx, fmt):
    frames = frames_of(leg_dir)
    if len(frames) < 2:
        raise SystemExit("NO TEETH: %s has %d frame(s), need >= 2" % (leg_dir, len(frames)))
    rows = []
    for path in frames:
        t, m = masses(path, dx, fmt)
        rows.append((path.name, t, m))
    return rows


def frame_time(row):
    """Return the frame time as a float, or nan when the row carries none."""
    try:
        return float(row[1])
    except (TypeError, ValueError):
        return float("nan")


def baseline_of(rows, m0=None, w0=None, t0_tol=0.5, label=""):
    """Return (m0, w0) for the ratios, refusing a partially converted frame as baseline (R16)."""
    t_first = frame_time(rows[0])
    own_m0 = sum(rows[0][2].values())
    own_w0 = rows[0][2]["wood"]
    if m0 is None:
        if not np.isfinite(own_m0) or own_m0 <= 0.0:
            raise SystemExit("NO TEETH: initial solid mass is %.6g kg" % own_m0)
        if np.isfinite(t_first) and t_first > t0_tol:
            raise SystemExit(
                "NO TEETH: oldest frame of %s sits at t=%.2f s, not 0 s, so m/m0 and X_wood "
                "would be measured against a partially converted baseline; restore a t=0 frame "
                "or pass --m0 (kg) and --wood0 (kg)" % (label or "the leg", t_first))
        return own_m0, own_w0
    if not np.isfinite(m0) or m0 <= 0.0:
        raise SystemExit("NO TEETH: --m0 must be a positive mass [kg], got %r" % (m0,))
    return float(m0), float(m0 if w0 is None else w0)


def report(rows, exp_csv=None, band=0.05, m0=None, w0=None):
    own_t = frame_time(rows[0])
    m0, w0 = baseline_of(rows, m0, w0, label="the leg")
    if np.isfinite(own_t) and own_t > 0.5:
        print("baseline: supplied m0 = %.9e kg, wood0 = %.9e kg (oldest frame sits at t=%.2f s)"
              % (m0, w0, own_t))
        print("")
    print("| frame | t [s] | m_wood [g] | m_int [g] | m_char [g] | m_tot/m0 | X_wood [%] |")
    print("|---|---|---|---|---|---|---|")
    bad = []
    for i, (name, t, m) in enumerate(rows):
        tot = sum(m.values())
        x = 100.0 * (1.0 - m["wood"] / w0) if w0 > 0 else float("nan")
        print("| %s | %.1f | %.4f | %.4f | %.4f | %.5f | %.2f |"
              % (name, t, 1e3 * m["wood"], 1e3 * m["intermediate"], 1e3 * m["char"], tot / m0, x))
        if i and tot > sum(rows[i - 1][2].values()) * (1.0 + MASS_GROWTH_TOL):
            bad.append((rows[i - 1][1], t, sum(rows[i - 1][2].values()), tot))
    print("")
    print("m0 = %.9e kg, wood0 = %.9e kg, %d frame(s)" % (m0, w0, len(rows)))
    for t_prev, t_now, a, b in bad:
        print("VIOLATION: solid mass grew %.4f -> %.4f kg between t=%.1f and t=%.1f s (R89)" % (a, b, t_prev, t_now))
    if exp_csv and band is not None:
        t_exp, m_exp = read_experiment(exp_csv)
        best = min(rows, key=lambda r: abs(r[1] - 150.0))
        t_hit = best[1]
        ours = sum(best[2].values()) / m0
        ref = float(np.interp(t_hit, t_exp, m_exp))
        diff = ours - ref
        verdict = "PASS" if abs(diff) <= band else "FAIL"
        print("E-P3 at t=%.1f s: ours %.4f vs experiment %.4f -> %+.4f (band %.3f) %s"
              % (t_hit, ours, ref, diff, band, verdict))
    return 1 if bad else 0


def read_experiment(path):
    t, m = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.replace(",", " ").split()]
        if len(parts) < 2:
            continue
        t.append(float(parts[0]))
        m.append(float(parts[1]))
    if len(t) < 3:
        raise SystemExit("NO TEETH: experiment mass curve %s yielded %d rows" % (path, len(t)))
    return np.asarray(t, dtype=np.float64), np.asarray(m, dtype=np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", required=True, help="LABEL=DIR:DX[:FMT], FMT = 3d (default) | ax")
    ap.add_argument("--exp-csv", default="data/reference/park_macro_tga/879K/experiment/massdrop_879K_column.csv")
    ap.add_argument("--band", type=float, default=0.05)
    ap.add_argument("--no-judge", action="store_true", help="print the history only")
    ap.add_argument("--m0", type=float, default=None,
                    help="initial condensable mass [kg] when the t=0 frame is gone")
    ap.add_argument("--wood0", type=float, default=None,
                    help="initial wood mass [kg] for X_wood (defaults to --m0)")
    args = ap.parse_args(argv)
    label, rest = args.leg.split("=", 1)
    parts = rest.split(":")
    if len(parts) not in (2, 3):
        raise SystemExit("--leg wants LABEL=DIR:DX[:FMT], got %r" % args.leg)
    dx = float(parts[1])
    fmt = parts[2] if len(parts) == 3 else "3d"
    rows = history(parts[0], dx, fmt)
    print("leg %s fmt=%s dx=%.4e frames=%d" % (label, fmt, dx, len(rows)))
    print("")
    return report(rows, None if args.no_judge else args.exp_csv, args.band,
                  m0=args.m0, w0=args.wood0)


if __name__ == "__main__":
    sys.exit(main())
