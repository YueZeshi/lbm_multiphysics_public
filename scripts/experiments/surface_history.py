"""Role:
    Print the time history of the six reference probe quantities (solid and gas at
    centre / mid radius / surface) for one 3D leg, each next to the reference value
    and the difference, so a verdict can be read as a table instead of a pile of
    one-off numbers.
Callers:
    operator (scripts/experiments/surface_history.py runs/_ga1 1e-3 2.5e-3); the
    acceptance decks (design 8.31/8.56) used to call a scratch copy of this tool,
    which is why it now lives here: scratch copies are not evidence (AGENTS R05).

Why: audit 5.140 found the surface deficit is a shape problem, not an amplitude one,
and only a three-radius history shows that the core is already in band while the
shell misses -- a single surface number cannot tell those apart.

Conventions (audit 5.181): d = ours - reference (positive => we are hotter), the
same direction as cb_judge and cb_arm_table. Bands are fixed at the reference probe
positions: centre 0-1.5 mm, mid 5.25-7.25 mm (r = 6.25 mm), surface 11.7-12.5 mm
(r = 12.2 mm, depth 0.2-1.0 mm). Solid averages are solid weighted, gas averages are
plain arithmetic over the same band.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REF = Path("data/reference/park_macro_tga/783K/of3d/temperature_probes_1s.csv")
V_REF, V_SCALE = 250.0, 2050.0
CENTRE = (0.0265, 0.0265, 0.150)
BANDS = ((0.0, 1.5e-3), (5.25e-3, 7.25e-3), (11.7e-3, 12.5e-3))
SIGN_LINE = "SIGN: d = ours - reference (positive => we are hotter)"
# One row per band, six values in THIS order (solid, ref, d, gas, ref, d). The header used to be typed
# out separately and listed Ts_c | Ts_mid | Ts_surf | Tg_c | Tg_mid | Tg_surf, i.e. it promised a
# different order than the row it sat above (audit 5.197): every reader who trusted it read the gas
# column as the solid one. Header and row are now built from this single list.
COLUMNS = (("c", "Ts_c", "Tg_c", 4, 1),
           ("m", "Ts_mid", "Tg_mid", 5, 2),
           ("s", "Ts_surf", "Tg_surf", 6, 3))


def header_cells():
    cells = []
    for _tag, s_name, g_name, _i_s, _i_g in COLUMNS:
        cells += [s_name, "ref", "d", g_name, "ref", "d"]
    return cells


def load_ref(path=REF):
    with open(path, encoding="utf-8") as fh:
        return np.loadtxt(fh, delimiter=",", comments="#")


def frame(path, dx, dt):
    with np.load(path, allow_pickle=False) as d:
        ts = V_REF + np.asarray(d["TS_S"], dtype=np.float64) * V_SCALE
        tf = V_REF + np.asarray(d["TF_S"], dtype=np.float64) * V_SCALE
        solid = np.asarray(d["solid"], dtype=np.float64)
        stamp = float(np.asarray(d["tLattice"]).ravel()[0])
    return ts, tf, solid, stamp * dt


def radii(shape, dx):
    nx, ny, nz = shape
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return np.sqrt((X - CENTRE[0]) ** 2 + (Y - CENTRE[1]) ** 2 + (Z - CENTRE[2]) ** 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("leg", help="run directory (must contain ckpt/step_*.npz)")
    ap.add_argument("dx", nargs="?", type=float, default=1e-3)
    ap.add_argument("dt", nargs="?", type=float, default=2.5e-3)
    ap.add_argument("--ref", default=str(REF))
    args = ap.parse_args(argv)
    ref = load_ref(Path(args.ref))
    if ref.shape[0] < 100:
        print("NO TEETH: reference has only %d rows" % ref.shape[0])
        return 2
    frames = sorted((Path(args.leg) / "ckpt").glob("step_*.npz"))
    if not frames:
        print("NO TEETH: no checkpoint frames under %s" % args.leg)
        return 2
    print("leg %s  dx=%g dt=%g  frames=%d" % (args.leg, args.dx, args.dt, len(frames)))
    print(SIGN_LINE)
    cells_h = header_cells()
    print("| t [s] | " + " | ".join(cells_h) + " |")
    print("|" + "---|" * (len(cells_h) + 1))
    for f in frames:
        ts, tf, solid, t = frame(f, args.dx, args.dt)
        r = radii(ts.shape, args.dx)
        sol = solid > 1e-6
        out = {}
        for tag, (lo, hi) in zip(("c", "m", "s"), BANDS):
            m = (r >= lo) & (r < hi) & sol
            if not m.any():
                out[tag] = (float("nan"), float("nan"))
                continue
            out[tag] = (float(np.average(ts[m], weights=solid[m])), float(tf[m].mean()))
        row = ref[int(np.argmin(np.abs(ref[:, 0] - t)))]
        cells = []
        for tag, _s_name, _g_name, i_s, i_g in COLUMNS:
            cells += ["%.2f" % out[tag][0], "%.2f" % row[i_s], "%+.2f" % (out[tag][0] - row[i_s])]
            cells += ["%.2f" % out[tag][1], "%.2f" % row[i_g], "%+.2f" % (out[tag][1] - row[i_g])]
        print("| %.1f | " % t + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
