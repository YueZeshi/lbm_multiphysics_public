"""Measure the surface-curve phase and the rim burnout time (BT50) of one or more legs.

Role:
    Turns the two phase quantities of audit 5.162 / 5.163 into numbers that can be
    judged before/after an arm: (a) the time at which a leg's per-second surface
    temperature crosses the OpenFOAM reference surface curve (g1 crosses at 98.0 s,
    CL-2 at 102.1 s), and (b) BT50, the time at which the wood inventory of the rim
    ring r in [12.0, 12.4] mm falls to 50 % of its t=0 value (g1 ~90 s, while the
    reference's 120-130 s dip in the surface curve implies 120-130 s). Design 8.42.5
    registers BT50 >= 115 s as a pass condition for the gas-solid exchange arm EX-2.
Callers:
    operator (acceptance work, audit 5.162 / 5.163, design 8.42.5); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

DX = 1e-3
DT = 2.5e-3
CENTRE = (0.0265, 0.0265, 0.150)
REF = Path("data/reference/park_macro_tga/783K/of3d/temperature_probes_1s.csv")
RIM = (12.0e-3, 12.4e-3)


def read_series(path):
    t, v = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("t "):
            continue
        a, b = s.split(",")[:2]
        t.append(float(a))
        v.append(float(b))
    if not t:
        raise SystemExit("NO TEETH: no rows in %s" % path)
    return np.array(t), np.array(v)


def reference_surface():
    head = None
    rows = []
    for line in REF.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            body = s.lstrip("#").strip()
            if head is None and "Ts_solid_surface_K" in body:
                head = [h.strip() for h in body.split(",")]
            continue
        rows.append([c.strip() for c in s.split(",")])
    if head is None:
        raise SystemExit("NO TEETH: reference has no Ts_solid_surface_K header")
    idx = head.index("Ts_solid_surface_K")
    return (np.array([float(r[0]) for r in rows]),
            np.array([float(r[idx]) for r in rows]))


def crossing(t, v, rt, rv):
    d = np.interp(t, rt, rv) - v
    for i in range(1, len(t)):
        if (d[i - 1] > 0 >= d[i]) or (d[i - 1] < 0 <= d[i]):
            frac = d[i - 1] / (d[i - 1] - d[i])
            return t[i - 1] + frac * (t[i] - t[i - 1])
    return float("nan")


def rim_inventory(frame, species):
    with np.load(frame, allow_pickle=False) as d:
        solid = np.asarray(d["solid"], dtype=np.float64)
        key = "specie_%s_S" % species
        if key not in d.files:
            raise SystemExit("NO TEETH: %s has no %s" % (frame, key))
        s = np.asarray(d[key], dtype=np.float64)
    nx, ny, nz = s.shape
    x = (np.arange(nx) + 0.5) * DX
    y = (np.arange(ny) + 0.5) * DX
    z = (np.arange(nz) + 0.5) * DX
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    r = np.sqrt((X - CENTRE[0]) ** 2 + (Y - CENTRE[1]) ** 2 + (Z - CENTRE[2]) ** 2)
    ring = (r >= RIM[0]) & (r < RIM[1]) & (solid > 0.0)
    if not ring.any():
        raise SystemExit("NO TEETH: empty rim ring in %s" % frame)
    return float((s[ring] * solid[ring]).sum()), int(ring.sum())


def surface_csv(leg):
    cands = sorted(Path(leg).glob("*/TS_surface_point.csv"))
    if not cands:
        raise SystemExit("NO TEETH: no TS_surface_point.csv under %s" % leg)
    return cands[0]


def frames(leg):
    out = []
    for f in sorted((Path(leg) / "ckpt").glob("step_*.npz")):
        with np.load(f, allow_pickle=False) as d:
            if "tLattice" not in d.files:
                continue
            stamp = float(np.asarray(d["tLattice"]).ravel()[0]) * DT
        out.append((stamp, f))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR (DIR holds T783/TS_surface_point.csv and ckpt/step_*.npz)")
    ap.add_argument("--species", default="wood")
    ap.add_argument("--bt-frac", type=float, default=0.5,
                    help="inventory fraction that defines the burnout time (default 0.50)")
    args = ap.parse_args(argv)

    legs = []
    for spec in args.leg:
        if "=" not in spec:
            raise SystemExit("--leg wants LABEL=DIR, got %r" % spec)
        label, path = spec.split("=", 1)
        t, v = read_series(surface_csv(path))
        rt, rv = reference_surface()
        legs.append({"label": label, "dir": Path(path), "t": t, "v": v,
                     "cross": crossing(t, v, rt, rv)})

    print("| leg | crossing [s] | surface@20 [K] | @50 [K] | @150 [K] | peak [K] | BT%d [s] | bracket [s] |"
          % int(round(args.bt_frac * 100)))
    print("|---|---|---|---|---|---|---|---|")
    for leg in legs:
        t, v = leg["t"], leg["v"]
        rows = frames(leg["dir"])
        bt50 = float("nan")
        bracket = "-"
        if rows:
            base = None
            prev = None
            for stamp, frame in rows:
                inv, _n = rim_inventory(frame, args.species)
                if base is None:
                    base = inv
                    continue
                frac = inv / base
                if frac <= args.bt_frac:
                    lo_s, lo_f = prev
                    span = frac - lo_f
                    frac_t = lo_s if abs(span) < 1e-12 else lo_s + (args.bt_frac - lo_f) / span * (stamp - lo_s)
                    bt50 = frac_t
                    bracket = "%.0f-%.0f" % (lo_s, stamp)
                    break
                prev = (stamp, frac)
            if prev is None:
                print("  note: %s has only one frame, BT not measurable" % leg["label"])
        print("| %s | %.1f | %.2f | %.2f | %.2f | %.2f | %s | %s |"
              % (leg["label"], leg["cross"], np.interp(20, t, v), np.interp(50, t, v),
                 np.interp(150, t, v), v.max(),
                 "nan" if np.isnan(bt50) else "%.1f" % bt50, bracket))
    print("")
    print("crossing = first t where (reference surface - leg surface) changes sign;")
    print("BT = linear interpolation between the two frames that bracket %.2f of the rim %s inventory"
          % (args.bt_frac, args.species))
    print("(rim ring r in [%.1f, %.1f] mm, sigma(S*solid) over solid>0 cells)" % (RIM[0] * 1e3, RIM[1] * 1e3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
