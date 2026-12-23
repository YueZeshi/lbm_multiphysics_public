"""Where the consumed wood sits: depth distribution of conversion for one leg.

Role: read a park6 checkpoint set and take the frame interval that brackets a target conversion,
then bin the wood consumed in that window (S_i - S_i+1, masked to cells that carried wood at t=0)
by distance to the particle centre, volume weighted, so the two formats can be compared on one depth
axis even though one is a box and the other a radial grid. Answers what equalx (audit 5.13) leaves
open: at matched conversion the 3D centre is colder and the 3D surface warmer -- is the same
conversion therefore spread more towards the shell?
Callers: manual, after both legs have dumped t=0 and one frame past the target conversion
(README 8.105, audit 5.14).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

EDGES = np.arange(0.0, 0.0141, 0.001)  # park6 radius 12.7 mm: 1 mm of depth per bin
WOOD_FLOOR = 1.0e-8  # relative: cells below this share of max(S0) carry no wood and are masked out


def frame_list(root, dt):
    """Every checkpoint frame as (path, physical time), oldest first."""
    out = []
    for path in sorted(Path(root).glob("step_*.npz")):
        with np.load(path) as d:
            if "tLattice" not in d.files:
                continue
            tl = float(np.asarray(d["tLattice"]).ravel()[0])
        out.append((path, tl * dt))
    if not out:
        raise SystemExit(f"no checkpoint with tLattice under {root}")
    return out


def wood(path):
    """The wood scalar of one frame (sum of the wood populations per cell, not a density)."""
    with np.load(path) as d:
        return np.asarray(d["specie_wood_S"], dtype=np.float64)


def dist_3d(shape, dx, centre):
    """Distance from each cell centre to the centre, for a box grid."""
    nx, ny, nz = shape
    x = (np.arange(nx) + 0.5) * dx - centre[0]
    y = (np.arange(ny) + 0.5) * dx - centre[1]
    z = (np.arange(nz) + 0.5) * dx - centre[2]
    return np.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2)


def dist_ax(shape, dx, centre_z):
    """Distance from each cell centre to the point on the axis at centre_z, for an ax grid."""
    nr, nz = shape
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx - centre_z
    return np.sqrt(r[:, None] ** 2 + z[None, :] ** 2)


def volume_3d(shape, dx):
    """Cell volume of a box grid."""
    return np.full(shape, dx**3)


def volume_ax(shape, dx):
    """Ring volume 2 pi r dx^2 of an ax grid (R23: the ax book is ring weighted, not per face)."""
    nr, nz = shape
    r = (np.arange(nr) + 0.5) * dx
    return np.repeat((2.0 * np.pi * r * dx * dx)[:, None], nz, axis=1)


def volume(fmt, shape, dx):
    """Pick the volume measure that belongs to the format."""
    return volume_3d(shape, dx) if fmt == "3d" else volume_ax(shape, dx)


def distance(fmt, shape, dx, centre):
    """Pick the distance-to-centre measure that belongs to the format."""
    return dist_3d(shape, dx, centre) if fmt == "3d" else dist_ax(shape, dx, centre[2])


def centroid(fmt, s0, dx):
    """Wood-mass centroid at t=0, so a half-cell centre offset cannot shift every depth bin.

    The ax particle sits on the axis by construction, so only its z centroid is estimated; returning a
    radial centroid there would put the centre off the axis and bend every distance.
    """
    vol = volume(fmt, s0.shape, dx)
    w = s0 * vol
    total = float(w.sum())
    if total <= 0.0:
        raise SystemExit("the t=0 frame carries no wood")
    if fmt == "3d":
        nx, ny, nz = s0.shape
        xs = (np.arange(nx) + 0.5) * dx
        ys = (np.arange(ny) + 0.5) * dx
        zs = (np.arange(nz) + 0.5) * dx
        cx = float((w.sum(axis=(1, 2)) * xs).sum() / total)
        cy = float((w.sum(axis=(0, 2)) * ys).sum() / total)
        cz = float((w.sum(axis=(0, 1)) * zs).sum() / total)
        return cx, cy, cz
    nz = s0.shape[1]
    zs = (np.arange(nz) + 0.5) * dx
    cz = float((w.sum(axis=0) * zs).sum() / total)
    return 0.0, 0.0, cz


def conversion(m0, st, vol):
    """Percent of the initial wood that is gone at this frame."""
    return 100.0 * (1.0 - float((st * vol).sum()) / m0)


def choose_interval(root, fmt, dx, x_pct, dt, tol=1.0):
    """The frame pair whose conversion window is nearest x_pct (needs t=0 as the baseline)."""
    frames = frame_list(root, dt)
    s0 = wood(frames[0][0])
    vol = volume(fmt, s0.shape, dx)
    m0 = float((s0 * vol).sum())
    if m0 <= 0.0:
        raise SystemExit(f"the t=0 frame under {root} carries no wood")
    seq = [(p, t, conversion(m0, wood(p), vol)) for p, t in frames]
    best = None
    for (p1, t1, x1), (p2, t2, x2) in zip(seq, seq[1:]):
        if x2 <= x1:
            continue
        d = 0.0 if x1 <= x_pct <= x2 else min(abs(x_pct - x1), abs(x_pct - x2))
        cand = (d, p1, t1, x1, p2, t2, x2)
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        raise SystemExit(f"no rising conversion interval under {root}")
    if best[0] > tol:
        raise SystemExit(f"no frame interval under {root} is within {tol} pp of X={x_pct} % "
                           f"(nearest window {best[3]:.3f}-{best[6]:.3f} %)")
    return s0, best


def bin_fractions(dist, vol, consumed, s0, mask, edges=EDGES):
    """Per depth bin: share of the consumed wood, local burn fraction, mean reaction radius.

    The share says where the conversion happens in absolute terms; the burn fraction
    (consumed / initial wood inside the bin) says how deep the front has eaten into the solid,
    which is the quantity a thin-shell reaction makes comparable across meshes.
    """
    weight = consumed * vol * mask
    total = float(weight.sum())
    if total <= 0.0:
        raise SystemExit("no wood was consumed between the two frames")
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dist >= lo) & (dist < hi) & mask
        stock = float((s0 * vol * m).sum())
        got = float(weight[m].sum())
        rows.append((lo, hi, got / total, int(m.sum()), got / stock if stock > 0.0 else float("nan")))
    mean_r = float((weight * dist).sum() / total)
    return rows, mean_r, total


def leg(root, dx, fmt, x_pct, dt, centre=None):
    """Measure one leg over the frame interval that brackets x_pct of conversion."""
    s0, win = choose_interval(root, fmt, dx, x_pct, dt)
    _d, p1, t1, x1, p2, t2, x2 = win
    centre_used = centroid(fmt, s0, dx) if centre is None else centre
    dist = distance(fmt, s0.shape, dx, centre_used)
    vol = volume(fmt, s0.shape, dx)
    mask = s0 > WOOD_FLOOR * float(s0.max())
    consumed = np.clip(wood(p1) - wood(p2), 0.0, None)
    rows, mean_r, total = bin_fractions(dist, vol, consumed, s0, mask)
    return dict(t1=t1, t2=t2, x1=x1, x2=x2, rows=rows, mean_r=mean_r, total=total,
                centre=centre_used, cells=int(mask.sum()))


def report(label, res):
    """Print one leg as a table plus the summary the comparison uses."""
    print(f"== {label}: window t={res['t1']:.4g}-{res['t2']:.4g} s  "
          f"X={res['x1']:.4f}-{res['x2']:.4f} %  mean reaction radius={res['mean_r'] * 1e3:.3f} mm  "
          f"species cells={res['cells']}  consumed={res['total']:.4e}")
    cx, cy, cz = (v * 1e3 for v in res["centre"])
    print(f"   centre used: x={cx:.3f} y={cy:.3f} z={cz:.3f} mm")
    span = res["x2"] - res["x1"]
    print("| depth [mm] | share of consumed wood | local burn fraction | burn per pp of conversion | wood cells |")
    print("|---|---|---|---|---|")
    for lo, hi, share, cells, burn in res["rows"]:
        print(f"| {lo * 1e3:.0f}-{hi * 1e3:.0f} | {100.0 * share:.2f} % | {100.0 * burn:.2f} % | "
              f"{100.0 * burn / span:.2f} %/pp | {cells} |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ax-dir", help="checkpoint dir of the ax leg")
    ap.add_argument("--ax-dx", type=float, help="dx of the ax leg [m]")
    ap.add_argument("--td-dir", help="checkpoint dir of the 3D leg")
    ap.add_argument("--td-dx", type=float, help="dx of the 3D leg [m]")
    ap.add_argument("--x", type=float, default=1.0, help="conversion to match, percent (default 1.0)")
    ap.add_argument("--dt", type=float, default=0.0025, help="dt [s] (default 0.0025)")
    ap.add_argument("--centre", default="auto", help="x,y,z in metres for the 3D box, or the word auto")
    args = ap.parse_args(argv)
    if args.centre.strip().lower() == "auto":
        centre = None
    else:
        vals = tuple(float(v) for v in args.centre.split(","))
        if len(vals) != 3:
            raise SystemExit("--centre wants three metres-scaled values (x,y,z) or the word auto")
        centre = vals
    legs = []
    if args.ax_dir:
        legs.append(("ax", leg(args.ax_dir, args.ax_dx, "ax", args.x, args.dt, centre)))
    if args.td_dir:
        legs.append(("3d", leg(args.td_dir, args.td_dx, "3d", args.x, args.dt, centre)))
    if not legs:
        raise SystemExit("nothing to do: give --ax-dir or --td-dir")
    for label, res in legs:
        report(label, res)
    if len(legs) == 2:
        span_a = legs[0][1]["x2"] - legs[0][1]["x1"]
        span_b = legs[1][1]["x2"] - legs[1][1]["x1"]
        print("| depth [mm] | ax share | 3D share | d share [pp] | ax burn/pp | 3D burn/pp | rel diff |")
        print("|---|---|---|---|---|---|---|")
        for a, b in zip(legs[0][1]["rows"], legs[1][1]["rows"]):
            lo, sa, ba = a[0], a[2], a[4]
            sb, bb = b[2], b[4]
            ra, rb = ba / span_a, bb / span_b
            rel = (rb - ra) / ra if ra else float("nan")
            print(f"| {lo * 1e3:.0f}-{lo * 1e3 + 1:.0f} | {100.0 * sa:.2f} % | {100.0 * sb:.2f} % | {100.0 * (sb - sa):+.2f} | "
                  f"{100.0 * ra:.2f} | {100.0 * rb:.2f} | {100.0 * rel:+.1f} % |")
        ra = legs[0][1]["mean_r"] * 1e3
        rb = legs[1][1]["mean_r"] * 1e3
        print(f"mean reaction radius: ax {ra:.3f} mm / 3D {rb:.3f} mm (3D - ax {rb - ra:+.3f} mm)")
        print(f"windows: ax {legs[0][1]['x1']:.4f}-{legs[0][1]['x2']:.4f} % / 3D {legs[1][1]['x1']:.4f}-{legs[1][1]['x2']:.4f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
