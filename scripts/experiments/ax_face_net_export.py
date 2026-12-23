"""Does the carrier flow export pyrolysis gas, or re-feed it through the inlet?

The `*_outlet_outlet_flux.csv` samplers report a one-sided export rate; the
FIX-species `*_S_global_integral.csv` samplers report that the reactive family's
total mass is constant to 0.1 %.  Both can only be true if the inlet face brings
almost the same amount back in.  This probe measures the two faces directly.

    python scripts/experiments/ax_face_net_export.py vtk_ax688_long_oftransport \
        --step 600000 --dx 5e-4 --dt 1e-3
    python ... --series                      # net export per exported frame
    python ... --sampling sampling_ax688_long_strictzh   # add the closure column

Convention (identical to report §13.b, so the numbers are comparable):
    face flux  = sum_i  c_i * (sigma * u_z,i) * 2 * pi * r_i * dx     [kg/s]
with `c` the exported species array (read as kg/m3 - see §13.a item 3 for why
that absolute scale is not trustworthy), `u_z` = column 1 of `velocity` in
lattice units converted by dx/dt, and r_i = (i+0.5)*dx (ax staggered field).
`inlet` is positive when mass enters, `outlet` positive when mass leaves, and
`net = outlet - inlet` is what the domain actually loses.  A zeroGradient
(zero-flux) mirror of the species field onto the boundary row shows up as
`mirror gap = 0` - the signature of the silent inlet downgrade of §13.a.
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pyvista as pv


def _frame_path(vtk_dir: str, step: int) -> str:
    hits = glob.glob(os.path.join(vtk_dir, f"*_{step}.vts"))
    if not hits:
        raise SystemExit(f"no frame for step {step} in {vtk_dir}")
    return hits[0]


def _steps(vtk_dir: str) -> list[int]:
    return sorted(int(re.search(r"_(\d+)\.vts", p).group(1))
                  for p in glob.glob(os.path.join(vtk_dir, "*.vts")))


def _read(vtk_dir: str, step: int, dx: float, dt: float):
    g = pv.read(_frame_path(vtk_dir, step))
    nr, nz, _ = g.dimensions
    npts = nr * nz

    def arr(name, nc):
        v = np.asarray(g.point_data[name]).reshape(npts, nc)
        return [v[:, c].reshape((nr, nz), order="F") for c in range(nc)]

    uz = arr("velocity", 3)[1] * (dx / dt)
    r = ((np.arange(nr) + 0.5) * dx)[:, None]
    return g, arr, uz, r, nr, nz


def _face(arr2d: np.ndarray, j: int, uz: np.ndarray, r: np.ndarray, dx: float,
          outward: float) -> tuple[float, float, float]:
    """Outward mass flux, mean concentration, and mirror gap on axial face j.

    Positive `outward` flux = mass LEAVING through that face, so the inlet's
    import rate is its negative.
    """
    col = arr2d[:, j]
    flux = float(np.sum(col * (outward * uz[:, j]) * 2.0 * np.pi * r[:, 0] * dx))
    nb = arr2d[:, 1 if j == 0 else -2]
    return flux, float(col.mean()), float(np.abs(col - nb).max())


def _closure(sampling_dir: str, species: list[str], t: float) -> str:
    """Reactive-family inventory vs its initial mass, at the frame's own time."""
    try:
        wood = np.loadtxt(os.path.join(sampling_dir, "wood_S_global_integral.csv"),
                          delimiter=",", skiprows=2)
    except OSError as e:
        return f"   (no inventory: {e})"
    m0 = float(wood[0, 1])
    tot = m0 - float(np.interp(t, wood[:, 0], wood[:, 1]))
    for sp in ("char", "intermediate") + tuple(
            s for s in species if s not in ("char", "intermediate")):
        p = os.path.join(sampling_dir, f"{sp}_S_global_integral.csv")
        if os.path.exists(p):
            a = np.loadtxt(p, delimiter=",", skiprows=2)
            tot -= float(np.interp(t, a[:, 0], a[:, 1]))
    return (f"   | m0={m0:.4e}  produced-minus-exported={tot:.4e} kg"
            f"  ({tot / m0 * 100:+.3f} % of m0)")


def _series(sampling_dir: str, name: str, kind: str) -> np.ndarray:
    p = os.path.join(sampling_dir, f"{name}_{kind}.csv")
    if not os.path.exists(p):
        raise SystemExit(f"missing sampler file {p}")
    return np.loadtxt(p, delimiter=",", skiprows=2)


def _inventory_total(sampling_dir: str, species: list[str], tcol: np.ndarray) -> np.ndarray:
    """Mass of the whole reactive family still inside the domain, per sample time."""
    tot = np.zeros_like(tcol)
    for sp in ("wood", "char", "intermediate") + tuple(species):
        tot += np.interp(tcol, *_series(sampling_dir, sp, "S_global_integral").T)
    return tot


def integral(args) -> None:
    """Sampler-only mass ledger: what the outlet column claims vs what left."""
    flux0 = _series(args.sampling, args.species[0], "outlet_outlet_flux")
    wood = _series(args.sampling, "wood", "S_global_integral")
    m0 = float(wood[0, 1])
    t = flux0[:, 0]
    inv = _inventory_total(args.sampling, args.species, t)
    closure = m0 - inv                                # kg that LEFT the domain
    w = args.window
    print(f"# {args.sampling}  dx={args.dx:g}  dt={args.dt:g}  m0={m0:.6e} kg  "
          f"window=±{w:g} s")
    print("#   claimed_*  = the leg's own outlet sampler (one-sided, kg/s and its time integral)")
    print("#   realized_* = inventory closure m0 - sum(wood, char, intermediate, species),"
          " and its slope")
    print("#   a domain that really exports at the claimed rate must drain its inventory at the"
          " same rate")
    for sp in args.species:
        f = _series(args.sampling, sp, "outlet_outlet_flux")
        print(f"{'t[s]':>7} {'claimed ' + sp:>16} {'claimed_cum':>13} "
              f"{'realized_rate':>14} {'realized_cum':>13} {'ratio':>10}")
        for tq in args.times:
            if tq > t[-1]:
                print(f"{tq:>7.0f}  (leg ends at t={t[-1]:.0f} s)")
                continue
            rate = float(np.interp(tq, f[:, 0], f[:, 1]))
            cum = float(np.interp(tq, f[:, 0], f[:, 2]))
            a, b = max(t[0], tq - w), min(t[-1], tq + w)
            ca, cb = float(np.interp(a, t, closure)), float(np.interp(b, t, closure))
            rr = (cb - ca) / (b - a)
            print(f"{tq:>7.0f} {rate:>16.4e} {cum:>13.4e} {rr:>14.4e} {cb:>13.4e}"
                  f" {cum / cb if cb else float('nan'):>10.3e}")
    half = len(closure) // 2
    last_rate = last_cum = 0.0
    for sp in args.species:
        f = _series(args.sampling, sp, "outlet_outlet_flux")
        last_rate += float(np.interp(t[-1], f[:, 0], f[:, 1]))
        last_cum += float(np.interp(t[-1], f[:, 0], f[:, 2]))
    slope = float((closure[-1] - closure[half]) / (t[-1] - t[half]))
    print(f"{'TOTAL':>7} {last_rate:>16.4e} {last_cum:>13.4e} {slope:>14.4e}"
          f" {float(closure[-1]):>13.4e} {last_cum / float(closure[-1]):>10.3e}")
    print(f"# realized_cum at final t = {float(closure[-1] / m0 * 100):+.3f} % of m0")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("vtk_dir", nargs="?")
    ap.add_argument("--step", type=int)
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--species", nargs="*", default=["tar", "syngas"])
    ap.add_argument("--sampling", default=None,
                    help="leg's sampling_ dir, to add the inventory closure column")
    ap.add_argument("--series", action="store_true",
                    help="one line per exported frame")
    ap.add_argument("--integral", action="store_true",
                    help="sampler-only ledger: claimed outlet integral vs inventory closure")
    ap.add_argument("--times", nargs="*", type=float, default=[150, 300, 450, 600])
    ap.add_argument("--window", type=float, default=150.0,
                    help="half-width [s] of the finite difference on the closure")
    args = ap.parse_args(argv)

    if args.integral:
        if not args.sampling:
            raise SystemExit("--integral needs --sampling DIR")
        integral(args)
        return
    if not args.vtk_dir:
        raise SystemExit("a VTK frame directory is required unless --integral")

    missing = [s for s in args.species if s not in
               (pv.read(_frame_path(args.vtk_dir, args.step or _steps(args.vtk_dir)[-1]))
                .point_data)]
    if missing:
        raise SystemExit(f"species not in the exported arrays: {missing}")

    if args.series:
        print(f"# {args.vtk_dir}  dx={args.dx:g}  dt={args.dt:g}  "
              f"net export per frame [kg/s]")
        hdr = f"{'step':>8} {'t[s]':>7}"
        for sp in args.species:
            hdr += f" {'in_' + sp:>12} {'out_' + sp:>12} {'net_' + sp:>12}"
        print(hdr)
        for s in _steps(args.vtk_dir):
            if s == 0:
                continue
            _, arr, uz, r, nr, nz = _read(args.vtk_dir, s, args.dx, args.dt)
            line = f"{s:>8} {s * args.dt:>7.1f}"
            for sp in args.species:
                a = arr(sp, 1)[0]
                fin, _, _ = _face(a, 0, uz, r, args.dx, -1.0)
                fout, _, _ = _face(a, nz - 1, uz, r, args.dx, +1.0)
                line += f" {-fin:>12.4e} {fout:>12.4e} {fout + fin:>12.4e}"
            print(line)
        return

    step = args.step if args.step is not None else _steps(args.vtk_dir)[-1]
    _, arr, uz, r, nr, nz = _read(args.vtk_dir, step, args.dx, args.dt)
    t = step * args.dt
    print(f"# {args.vtk_dir}  step={step}  t={t:.1f} s  grid={nr}x{nz}  "
          f"dx={args.dx:g}  dt={args.dt:g}")
    print(f"{'species':>10} {'inlet->in':>12} {'outlet->out':>12} {'NET export':>12} "
          f"{'c_in mean':>10} {'c_out mean':>11} {'mirror gap in':>14} {'out':>10}")
    net_tot = 0.0
    for sp in args.species:
        a = arr(sp, 1)[0]
        leave_in, cin, gin = _face(a, 0, uz, r, args.dx, -1.0)
        fout, cout, gout = _face(a, nz - 1, uz, r, args.dx, +1.0)
        fin = -leave_in                                   # positive = imported
        net_tot += fout - fin
        print(f"{sp:>10} {fin:>12.4e} {fout:>12.4e} {fout - fin:>12.4e} "
              f"{cin:>10.4f} {cout:>11.4f} {gin:>14.3e} {gout:>10.3e}")
    print(f"{'TOTAL':>10} {'':>12} {'':>12} {net_tot:>12.4e}")
    if args.sampling:
        print("#" + "-" * 77)
        print(f"# closure{args.sampling}{_closure(args.sampling, args.species, t)}")


if __name__ == "__main__":
    main()
