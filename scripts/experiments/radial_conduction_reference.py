"""Spherically symmetric conduction reference for the solid interior of a TGA leg.

Role:
    Answers one question the 879 K acceptance legs cannot answer between themselves: given the
    surface temperature history a leg actually measured, what should the particle CENTRE be at,
    if the solid conducts heat like a homogeneous sphere (alpha = k / (rho cp))?  A leg whose
    centre sits far from this reference has a solid-conduction defect, not a chemistry story --
    audit 5.73 uses it to decide whether the ax 40.03 % reference or the 3D 6.27 % is the outlier.
Callers:
    python scripts/experiments/radial_conduction_reference.py --leg runs/_fv879/T879
    --radius 12.7e-3 --k 0.2046 (radius = geometry.wood_particle.radius of the T879 configs);
    named by docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.73.

    Foreign series (audit 5.284): --surface-csv/--centre-csv + --surface-col/--centre-col read
    a reference probe table instead of the leg's own CSVs, so the same solve can be driven by
    the OpenFOAM probe history and answer "is the reference's own centre consistent with its
    own surface under pure conduction?".

    Backward Euler with a Thomas solve: the explicit stencil is stiff at the r -> 0 cells
    (it went to -178 K at t = 0.18 s), the implicit one is unconditionally stable at dt = 0.5 s.
    REFERENCE ONLY: conduction with no pyrolysis, no radiation, no internal exchange -- it
    bounds the centre temperature from BELOW, it does not predict the conversion.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

T0 = 305.0


def _is_num(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


def read_series(path, col=None):
    """Read (t, value).  The header may be a plain first row or a '# name,...' banner.

    The reference probe tables keep their header INSIDE the '#' banner (there is no plain
    header row), while our own sampling CSVs have a banner and then a plain header.  Both
    are accepted; a header-less table falls back to positional names c0..cN.
    """
    if not os.path.isfile(path):
        raise SystemExit("NO TEETH: missing " + path)
    banner = None
    data = []
    with open(path, newline="", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            if text.startswith("#"):
                if banner is None:
                    cand = [c.strip() for c in text.lstrip("#").strip().split(",")]
                    if len(cand) >= 2 and any(not _is_num(c) for c in cand):
                        banner = cand
                continue
            data.append([c.strip() for c in text.split(",")])
    if len(data) < 3:
        raise SystemExit("NO TEETH: %s has %d data rows" % (path, len(data)))
    if any(not _is_num(c) for c in data[0]):
        header = data[0]
        data = data[1:]
    elif banner is not None and len(banner) == len(data[0]):
        header = banner
    else:
        header = ["c%d" % i for i in range(len(data[0]))]
    if len(header) < 2:
        raise SystemExit("NO TEETH: %s has <2 columns" % path)
    if col is None:
        idx = len(header) - 1
    elif col.isdigit():
        idx = int(col)
    elif col in header:
        idx = header.index(col)
    else:
        raise SystemExit("NO TEETH: %s has no column %r (has %s)" % (path, col, header))
    t = [float(row[0]) for row in data]
    v = [float(row[idx]) for row in data]
    return np.asarray(t), np.asarray(v)


def _thomas(sub, diag, sup, rhs):
    n = len(diag)
    c = np.zeros(n)
    d = np.zeros(n)
    c[0] = sup[0] / diag[0]
    d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        m = diag[i] - sub[i] * c[i - 1]
        c[i] = sup[i] / m
        d[i] = (rhs[i] - sub[i] * d[i - 1]) / m
    x = np.zeros(n)
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


def solve(radius, k, rho_cp, t_bc, T_bc, cells=120, dt=0.5):
    dr = radius / cells
    r_face = np.arange(cells + 1) * dr
    area = 4.0 * np.pi * r_face ** 2
    vol = 4.0 * np.pi / 3.0 * (r_face[1:] ** 3 - r_face[:-1] ** 3)
    alpha = k / rho_cp
    g_face = np.zeros(cells + 1)
    g_face[1:-1] = k * area[1:-1] / dr
    g_face[-1] = k * area[-1] / (0.5 * dr)
    cap = rho_cp * vol
    diag = cap / dt + g_face[1:] + g_face[:-1]
    sub = np.zeros(cells)
    sup = np.zeros(cells)
    sub[1:] = -g_face[1:-1]
    sup[:-1] = -g_face[1:-1]
    T = np.full(cells, T0)
    out_t, out_c, out_m = [], [], []
    n_steps = int(round(t_bc[-1] / dt))
    # +1 so the very last instant (now == t_bc[-1]) is recorded too; without it the
    # endpoint requested by --times was silently dropped (149.5 s was the last row).
    for step in range(n_steps + 1):
        now = step * dt
        Ts = float(np.interp(now, t_bc, T_bc))
        rhs = cap * T / dt
        rhs[-1] += g_face[-1] * Ts
        T = _thomas(sub, diag, sup, rhs)
        if now >= (out_t[-1] + 1.0 if out_t else -1.0):
            out_t.append(now)
            out_c.append(float(T[0]))
            out_m.append(float((T * vol).sum() / vol.sum()))
    return np.asarray(out_t), np.asarray(out_c), np.asarray(out_m), alpha


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", required=True, help="leg directory holding the sampling CSVs")
    ap.add_argument("--radius", type=float, default=13.5e-3, help="particle radius [m]")
    ap.add_argument("--k", type=float, default=0.2046, help="solid conductivity [W/(m K)]")
    ap.add_argument("--rho-cp", type=float, default=1.13e6, help="solid capacity [J/(m3 K)]")
    ap.add_argument("--times", type=float, nargs="*", default=None, help="compare these times [s]")
    ap.add_argument("--surface-csv", default=None, help="override the surface history file")
    ap.add_argument("--surface-col", default=None, help="column name or 0-based index in it")
    ap.add_argument("--centre-csv", default=None, help="override the centre history file")
    ap.add_argument("--centre-col", default=None, help="column name or 0-based index in it")
    args = ap.parse_args(argv)
    surf = args.surface_csv or os.path.join(args.leg, "TS_surface_point.csv")
    cent = args.centre_csv or os.path.join(args.leg, "TS_center_point.csv")
    t_s, T_s = read_series(surf, args.surface_col)
    t_c, T_c = read_series(cent, args.centre_col)
    t_end = min(float(t_c[-1]), float(t_s[-1]))
    keep = t_s <= t_end
    t_bc, T_bc = t_s[keep], T_s[keep]
    if len(t_bc) < 3:
        raise SystemExit("NO TEETH: surface history shorter than 3 samples")
    t_m, c_m, mean_m, alpha = solve(args.radius, args.k, args.rho_cp, t_bc, T_bc)
    print("# surface=%s  centre=%s" % (surf, cent))
    print("# R=%.2f mm  k=%.3f  rho_cp=%.3e  alpha=%.3e m2/s  Fo(t_end)=%.3f"
          % (1e3 * args.radius, args.k, args.rho_cp, alpha,
             alpha * t_end / args.radius ** 2))
    print("   t[s]   Tsurf_meas  Tcenter_meas  Tcenter_1D  delta  Tvol_1D")
    times = args.times if args.times else [10, 20, 40, 60, 80, 100, 120, t_end]
    for tt in times:
        if tt > t_m[-1] + 1e-9:
            continue
        i = int(np.argmin(np.abs(t_m - tt)))
        j = int(np.argmin(np.abs(t_c - tt)))
        print("  %5.1f    %8.2f      %8.2f    %8.2f  %+7.2f  %7.2f"
              % (t_m[i], float(np.interp(t_m[i], t_bc, T_bc)), float(T_c[j]), c_m[i],
                 float(T_c[j]) - c_m[i], mean_m[i]))
    print("   mean |delta| over samples: %.2f K"
          % float(np.mean([abs(np.interp(t, t_c, T_c) - c) for t, c in zip(t_m, c_m)])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
