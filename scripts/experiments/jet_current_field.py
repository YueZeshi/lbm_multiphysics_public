"""Dump the CURRENT jet's flow field to an npz, so the picture can be redrawn for free.

WHICH JET IS "CURRENT", and why this file exists
Today's work (``) found that an
ax `zone` can never cover the field's outermost radial row -- the geometry rasteriser is
node-based over `nr-1` rows while the field is cell-centred over `nr` -- so the orifice
plate always left a 1-cell annular channel along the tube wall.  The plate is now built
with `invert` (the complement of a bore cylinder and a downstream annulus), which reaches
row `nr-1`, and `jet_inverted_plate.py` measured that arm as surviving 32 812 steps where
the leaky arm went NON-FINITE at step 6000.

Every flow-field figure in the repository predates that fix: `jet_flowfield_40_vs_80_*`
and `jet_visualisation_*` both call the `zone`-based `build()` of
`jet_inlet_blocking_probe`, i.e. they show the LEAKY plate.  So the field of the
configuration that is now the physically-correct one has never been drawn.  This script
runs that configuration and writes every field the figure needs, so that iterating on the
plot costs nothing.

WHAT IS WRITTEN
    uz, ur      cell-centred velocity components from `lb.v` (lu)
    rho         density (lu)
    solid       the wall mask actually built, so the closed annulus is CHECKED not assumed
    hist        |v|max and the rho band every `--every` steps -- the steady-state evidence
plus dx, dt, seconds, cells, u_lu, lz, re in the npz header.

WHAT IS PRINTED, all ASCII (the Windows console is GBK)
    the geometry audit (outermost row coverage, inlet-face open cells), the NaN tripwire
    with the first offending cell, and the measured half-angle with the flux budget.

Exit codes: 0 survived, 1 non-finite (the tripwire fired).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

from jet_inlet_blocking_probe import R_NOZ, R_TUBE  # noqa: E402
from jet_inverted_plate import D_NOZ, NU, build_inverted_plate  # noqa: E402

OUT_DIR = ROOT / "_tmp" / "jetflow"


def geometry_audit(solid: np.ndarray, dx: float, nz: int) -> dict:
    """The two numbers that say whether the wall channel is closed.

    `outermost row solid at nz/nz` is the fix's own signature; the inlet-face open count
    is what makes the face velocity legal at `u_jet` (one velocity per face, so the face
    must be open ONLY over the bore or the flux is 225x).
    """
    r_c = (np.arange(solid.shape[0]) + 0.5) * dx
    outer = int(np.count_nonzero(solid[-1, :] > 0.5))
    face_open = solid[:, 0] < 0.5
    return dict(outer_solid=outer, nz=nz, r_outer=float(r_c[-1]),
                face_open=int(np.count_nonzero(face_open)),
                face_open_r=float(r_c[face_open].max()) if face_open.any() else 0.0,
                nr=int(solid.shape[0]))


def diagnostics(uz, ur, rho, dx, dt, lz, z_mm):
    """Measured half-angle r_1/2 and the two flux budgets.

    `Q` is the VELOCITY flux and carries a real offset across the 225x contraction
    (weakly compressible scheme); `M` is the MASS flux and is the conserved one.  Both are
    reported because reading only Q looks like a defect (see the flux-conservation report).
    """
    mag = np.sqrt(ur ** 2 + uz ** 2)
    r_c = (np.arange(uz.shape[0]) + 0.5) * dx
    area = 2.0 * np.pi * r_c * dx
    half = np.full(uz.shape[1], np.nan)
    for j in range(uz.shape[1]):
        ua = uz[0, j]
        if ua <= 1e-12:
            continue
        above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
        half[j] = r_c[above.max()] if above.size else np.nan
    sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < lz * 1e3 * 0.9)
    ang = float(np.degrees(np.arctan(np.polyfit(z_mm[sel], half[sel], 1)[0] / 1e-3))) \
        if sel.sum() > 3 else float("nan")
    Q = (uz * area[:, None]).sum(axis=0)
    M = (rho * uz * area[:, None]).sum(axis=0)
    return dict(mag=mag, half=half, ang=ang, Q=Q, M=M, r_c=r_c)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=float, default=40.0, help="cells across the nozzle")
    ap.add_argument("--u-lu", type=float, default=0.02)
    ap.add_argument("--seconds", type=float, default=0.35)
    ap.add_argument("--lz", type=float, default=0.012)
    ap.add_argument("--re", type=float, default=12.5)
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--rtube", type=float, default=R_TUBE,
                    help="reservoir (tube) radius: the CONFINEMENT is part of the physics, "
                         "not a numerical parameter -- a jet in a closed tube entrains from "
                         "the return flow instead of a quiescent reservoir")
    args = ap.parse_args()

    dx = D_NOZ / args.cells
    u_jet = args.re * NU / D_NOZ
    dt = args.u_lu * dx / u_jet
    cfg = build_inverted_plate(dx, dt, u_jet, args.lz, True, r_tube=args.rtube)
    cfg["timeControl"]["endTime"] = args.seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("fld")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    geom = geometry_audit(solid, dx, lb.nz)
    n_steps = int(args.seconds / dt)
    tag = args.tag or f"{args.cells:.0f}c"
    print(f"JET CURRENT FIELD  {tag}  Re={args.re:g}  u_lu={args.u_lu}")
    print(f"  grid {lb.nr}x{lb.nz} = {lb.nr*lb.nz} cells  DX={dx*1e3:.4f} mm  "
          f"DT={dt:.4e} s  u_jet={u_jet:.5f} m/s  {n_steps} steps  "
          f"({n_steps*lb.nr*lb.nz:.2e} cell-steps)")
    print(f"  outermost row (r={geom['r_outer']*1e3:.4f} mm): solid at "
          f"{geom['outer_solid']}/{geom['nz']} z-planes"
          + ("   <-- CHANNEL CLOSED" if geom["outer_solid"] > geom["nz"] // 2
             else "   <-- CHANNEL STILL OPEN"))
    print(f"  inlet face open cells = {geom['face_open']}/{geom['nr']}  "
          f"(r <= {geom['face_open_r']*1e3:.4f} mm)")

    hist_n, hist_v, hist_lo, hist_hi = [], [], [], []
    t0 = time.perf_counter()
    for n in range(1, n_steps + 1):
        lb.step()
        if n % args.every and n != n_steps:
            continue
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
        if not (np.isfinite(v).all() and np.isfinite(rho).all()):
            bad = np.argwhere(~(np.isfinite(v).all(axis=2) & np.isfinite(rho)))
            i0, j0 = int(bad[0][0]), int(bad[0][1])
            r_c = (np.arange(lb.nr) + 0.5) * dx
            print(f"  {n:6d}  NON-FINITE at (r={r_c[i0]*1e3:.4f} mm, "
                  f"z={j0*dx*1e3:.4f} mm)  count={len(bad)}")
            return 1
        hist_n.append(n)
        hist_v.append(float(np.abs(v).max()))
        hist_lo.append(float(rho.min()))
        hist_hi.append(float(rho.max()))
        print(f"  {n:6d}  |v|max {hist_v[-1]:.5f}  rho {hist_lo[-1]:.4f}..{hist_hi[-1]:.4f}"
              f"   [{time.perf_counter()-t0:.0f} s]")
        sys.stdout.flush()

    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    uz, ur = v[:, :, 1], v[:, :, 0]
    z_mm = np.arange(lb.nz) * dx * 1e3
    d = diagnostics(uz, ur, rho, dx, dt, args.lz, z_mm)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"field_{tag}.npz"
    np.savez_compressed(
        out, uz=uz.astype(np.float32), ur=ur.astype(np.float32),
        rho=rho.astype(np.float32), solid=solid.astype(np.float32),
        mag=d["mag"].astype(np.float32), half=d["half"],
        Q=d["Q"], M=d["M"],
        hist_n=np.asarray(hist_n), hist_v=np.asarray(hist_v),
        hist_lo=np.asarray(hist_lo), hist_hi=np.asarray(hist_hi),
        dx=dx, dt=dt, cells=args.cells, u_lu=args.u_lu, lz=args.lz,
        re=args.re, seconds=args.seconds, ang=d["ang"], n_steps=n_steps,
        u_jet=u_jet, R_NOZ=R_NOZ, R_TUBE=args.rtube,
        outer_solid=geom["outer_solid"], face_open=geom["face_open"])
    print(f"  SURVIVED {n_steps} steps in {time.perf_counter()-t0:.0f} s")
    print(f"  MEASURED half-angle = {d['ang']:.2f} deg  "
          f"(free round jet 5.7; the LEAKY plate read 8.92 at 40 cells)")
    print(f"  peak |v| = {d['mag'].max():.5f} lu   peak u_z = {uz.max():.5f} lu")
    print(f"  Q(last)/Q(0) = {d['Q'][-1]/d['Q'][0]:.4f}   "
          f"M(last)/M(0) = {d['M'][-1]/d['M'][0]:.4f}")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
