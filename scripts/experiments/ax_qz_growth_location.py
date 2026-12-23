"""Where does the axial mass flux Q(z) grow: inside the blocked particle
cross-section (physical pyrolysis gas expansion) or uniformly along the channel
(BC / streaming leak)?

Reads exported ax VTK frames only - no solver, no compute.

    python scripts/experiments/ax_qz_growth_location.py vtk_ax688_diag_surf_dtr2p5e4 --step 600000 --dx 5e-4 --dt 2.5e-4
    python ... --series                     # one line per frame (chemistry-onset control)
    python ... --step N --r-ratio-test      # regress the gain on the r-ratio source
    python ... --step N --eps-weight        # superficial (Darcy) rather than intrinsic flux

Q(z) is the ring-integrated axial **mass** flux  sum_i 2*pi*r_i*dx * rho*u_z  [kg/s],
with r_i = (i+0.5)*dx (ax staggered field) and u_z = component 1 of `velocity`
(the same convention as ax_inlet_flux_ledger.py).  Reported normalised by the
inlet column so the shape along z is the quantity of interest.  With rho ~ 1.00
this is within 0.1 % of the volume flux, but it is a mass flux: that is what
makes the --gas-balance overlay (against -dm_wood/dt in kg/s) an identity check.
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pyvista as pv


def _frame_path(vtk_dir: str, step: int) -> str:
    hits = glob.glob(os.path.join(vtk_dir, f"*_{step}.vts")) or \
        glob.glob(os.path.join(vtk_dir, f"*{step}*.vts"))
    if not hits:
        names = sorted(glob.glob(os.path.join(vtk_dir, "*.vts")),
                       key=lambda p: int(re.search(r"_(\d+)\.vts", p).group(1)))
        raise SystemExit(f"no frame for step {step} in {vtk_dir}; "
                         f"have {len(names)} frames, "
                         f"last = {names[-1] if names else 'none'}")
    return hits[0]


def _columns(vtk_dir: str, step: int, dx: float, dt: float, eps_weight: bool = False):
    """Return (Q[kg/s] per z column, blk[] ring-weighted solid fraction, nr, nz).

    eps_weight=True integrates the *superficial* (Darcy) flux, i.e. multiplies each
    cell's ring area by its fluid fraction (1 - solid); OF reports superficial
    velocity, so a flux built from an intrinsic u over-counts porous columns.
    """
    g = pv.read(_frame_path(vtk_dir, step))
    nr, nz, _ = g.dimensions
    npts = nr * nz

    def arr(name, nc):
        v = np.asarray(g.point_data[name]).reshape(npts, nc)
        return [v[:, c].reshape((nr, nz), order="F") for c in range(nc)]

    uz = arr("velocity", 3)[1] * (dx / dt)                # LU -> m/s
    rho = arr("rho" if "rho" in g.point_data else "density", 1)[0]
    solid = arr("solid", 1)[0]
    r = (np.arange(nr) + 0.5) * dx
    ring = 2.0 * np.pi * r * dx                           # m^2 per cell
    area = ring[:, None] * (1.0 - solid if eps_weight else 1.0)
    Q = (rho * uz * area).sum(0)                          # kg/s per z column
    blk = (solid * r[:, None]).sum(0) / r.sum()           # blockage proxy
    return Q, blk, uz, rho, nr, nz


def _segments(Q, blk):
    """Split Q/Q_in into upstream / in-block / downstream growth."""
    Q0 = Q[0]
    blocked = blk > 1e-3
    if not blocked.any():
        return None
    lo, hi = np.where(blocked)[0][[0, -1]]
    seg = {"upstream": Q[:lo] / Q0, "in-block": Q[lo:hi + 1] / Q0,
           "downstream": Q[hi + 1:] / Q0}
    return {"lo": lo, "hi": hi, "peak_blk": blk.max(),
            "growth": {k: (v[0], v[-1]) for k, v in seg.items() if len(v)}}


def _r_ratio_test(vtk_dir: str, step: int, dx: float, dt: float) -> str:
    """Is the axial flux gain explained by the legacy r-ratio link rescaling?

    A radial link carrying mass F from ring i to ring i+1 is delivered as
    F * r_{i+1}/r_i, i.e. an excess F * dx / r ~ (2*pi*r*dx * rho*u_r) * dx/r
    = 2*pi*dx^2 * rho*u_r.  Summed over a column's rings that is the predicted
    per-column mass creation S(j); the measured gain is dQ(j) = Q(j+1)-Q(j).
    A coefficient ~1 with high R^2 attributes the gain to that rescaling
    (which strict, being conservative, must not show).
    """
    g = pv.read(_frame_path(vtk_dir, step))
    nr, nz, _ = g.dimensions
    npts = nr * nz

    def arr(name, nc):
        v = np.asarray(g.point_data[name]).reshape(npts, nc)
        return [v[:, c].reshape((nr, nz), order="F") for c in range(nc)]

    u = np.stack(arr("velocity", 3), axis=-1) * (dx / dt)
    rho = arr("rho" if "rho" in g.point_data else "density", 1)[0]
    solid = arr("solid", 1)[0]
    r = (np.arange(nr) + 0.5) * dx
    Q = (rho * u[..., 1] * 2 * np.pi * r[:, None] * dx).sum(0)
    S = (rho * u[..., 0] * 2 * np.pi * dx ** 2).sum(0)
    blk = (solid * r[:, None]).sum(0) / r.sum()
    lo, hi = np.where(blk > 1e-3)[0][[0, -1]] if (blk > 1e-3).any() else (1, nz - 2)
    y = np.diff(Q)[lo:hi]
    x = S[lo:hi]
    k = float(np.linalg.lstsq(x[:, None], y, rcond=None)[0][0])
    r2 = 1.0 - (y - k * x).var() / y.var()
    return (f"# r-ratio test {os.path.basename(vtk_dir)} step={step} "
            f"(t={step*dt:g} s):  columns j=[{lo},{hi})  n={len(x)}\n"
            f"#   dQ = {k:.4f} * S,  R^2 = {r2:.4f}\n"
            f"#   sum dQ = {y.sum():.4e} kg/s   sum S = {x.sum():.4e} kg/s"
            f"   ratio = {y.sum() / x.sum():.4f}\n"
            f"#   in-block Q gain = {(Q[hi] - Q[lo]) / Q[0] * 100:+.2f} % of Q_in"
            f"   (Q_out/Q_in = {Q[-1] / Q[0]:.4f})\n")


def _gas_balance(vtk_dir: str, sampling_dir: str, dx: float, dt: float) -> str:
    """Overlay the in-block flux gain on the pyrolysis gas production rate.

    If the gain were physical volume addition it should track -dm_wood/dt
    ( divided by the gas density).  Production rates come from the leg's own
    `*_S_global_integral.csv` samplers (kg), fluxes from the VTK frames.
    """
    out = [f"# gas balance: {vtk_dir} vs {sampling_dir}\n"
           f"# {'t[s]':>6} {'-dmw/dt':>11} {'dQ_block':>11} {'dQ_out':>11} "
           f"{'Q_in[kg/s]':>11} {'in-block %':>10}\n"]
    steps = sorted(int(re.search(r"_(\d+)\.vts", p).group(1))
                   for p in glob.glob(os.path.join(vtk_dir, "*.vts")))
    sp = {n: np.loadtxt(os.path.join(sampling_dir, f"{n}_S_global_integral.csv"),
                        delimiter=",", skiprows=2)
          for n in ("wood", "char", "tar", "syngas", "intermediate")}
    for s in steps:
        if s == 0:
            continue
        t = s * dt
        Q, blk, *_ = _columns(vtk_dir, s, dx, dt)
        if not (blk > 1e-3).any():
            continue
        lo, hi = np.where(blk > 1e-3)[0][[0, -1]]
        w_t, w_v = sp["wood"][:, 0], sp["wood"][:, 1]
        h = float(np.median(np.diff(w_t))) if len(w_t) > 2 else 5.0
        md = -(np.interp(t + h, w_t, w_v) - np.interp(t - h, w_t, w_v)) / (2 * h)
        out.append(f"# {t:>8.1f} {md:>11.4e} {Q[hi] - Q[lo]:>11.4e} "
                   f"{Q[-1] - Q[0]:>11.4e} {Q[0]:>11.4e} "
                   f"{(Q[hi] - Q[lo]) / Q[0] * 100:>9.2f} %\n")
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("vtk_dir")
    ap.add_argument("--step", type=int)
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--every", type=int, default=8, help="print every N-th z column")
    ap.add_argument("--gas-balance", metavar="SAMPLING_DIR", default=None,
                    help="overlay flux gain on -dm_wood/dt from the leg's CSVs")
    ap.add_argument("--r-ratio-test", action="store_true",
                    help="regress per-column flux gain on the r-ratio source")
    ap.add_argument("--eps-weight", action="store_true",
                    help="integrate superficial flux (area x fluid fraction)")
    ap.add_argument("--series", action="store_true",
                    help="one line per exported frame (chemistry-onset control)")
    args = ap.parse_args(argv)

    if args.gas_balance:
        print(_gas_balance(args.vtk_dir, args.gas_balance, args.dx, args.dt), end="")
        return

    if args.r_ratio_test:
        if args.step is None:
            raise SystemExit("--step is required with --r-ratio-test")
        print(_r_ratio_test(args.vtk_dir, args.step, args.dx, args.dt), end="")
        return

    if args.series:
        steps = sorted(int(re.search(r"_(\d+)\.vts", p).group(1))
                       for p in glob.glob(os.path.join(args.vtk_dir, "*.vts")))
        print(f"# {args.vtk_dir}  dx={args.dx:g}  dt={args.dt:g}  {args.label}")
        print(f"{'step':>7} {'t[s]':>7} {'Q_out/Q_in':>10} {'peak_blk':>8} "
              f"{'up_dQ':>8} {'block_dQ':>9} {'down_dQ':>8}")
        for s in steps:
            Q, blk, *_ = _columns(args.vtk_dir, s, args.dx, args.dt, args.eps_weight)
            sg = _segments(Q, blk)
            if sg is None:
                print(f"{s:>7} {s * args.dt:>7.1f} {Q[-1] / Q[0]:>10.4f} "
                      f"{blk.max():>8.3f}   (no solid column)")
                continue
            gr = sg["growth"]
            print(f"{s:>7} {s * args.dt:>7.1f} {Q[-1] / Q[0]:>10.4f} "
                  f"{sg['peak_blk']:>8.3f} "
                  + " ".join(f"{gr[k][1] - gr[k][0]:>8.4f}"
                             for k in ("upstream", "in-block", "downstream")
                             if k in gr))
        return

    if args.step is None:
        raise SystemExit("--step is required unless --series")
    Q, blk, uz, rho, nr, nz = _columns(args.vtk_dir, args.step, args.dx,
                                       args.dt, args.eps_weight)
    Q0 = Q[0]
    print(f"# {args.vtk_dir}  step={args.step}  dx={args.dx:g}  dt={args.dt:g}  "
          f"grid={nr}x{nz}  {args.label}")
    print(f"# Q_inlet = {Q0:.6e} kg/s   nominal (rho*u_in*A_domain ~ volume flux): see ledger")
    print(f"{'j':>4} {'z_mm':>7} {'Q/Q_in':>8} {'blk':>7} {'ubarz':>10} "
          f"{'uz_max':>10} {'rho_mean':>9}   [velocities in m/s]")
    for j in range(0, nz, max(1, args.every)):
        print(f"{j:>4} {(j + 0.5) * args.dx * 1e3:>7.2f} "
              f"{Q[j] / Q0:>8.4f} {blk[j]:>7.3f} {uz[:, j].mean():>10.3e} "
              f"{uz[:, j].max():>10.3e} {rho[:, j].mean():>9.5f}")
    print(f"{nz - 1:>4} {(nz - 0.5) * args.dx * 1e3:>7.2f} {Q[-1] / Q0:>8.4f} "
          f"{blk[-1]:>7.3f} {uz[:, -1].mean():>10.3e} {uz[:, -1].max():>10.3e} "
          f"{rho[:, -1].mean():>9.5f}")

    sg = _segments(Q, blk)
    if sg:
        print(f"# blocked columns j=[{sg['lo']},{sg['hi']}] "
              f"(z=[{sg['lo'] * args.dx * 1e3:.1f},{sg['hi'] * args.dx * 1e3:.1f}] mm), "
              f"peak blk={sg['peak_blk']:.3f}")
        for k, (a, b) in sg["growth"].items():
            print(f"#   {k:<10} Q/Q_in {a:.4f} -> {b:.4f}  (growth {b - a:+.4f})")


if __name__ == "__main__":
    main()
