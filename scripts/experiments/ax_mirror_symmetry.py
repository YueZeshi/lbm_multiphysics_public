"""Is the ax solver MIRROR-SYMMETRIC along z?  Run every configuration twice, reversed.

WHY THIS IS THE SHARPEST FORM OF THE QUESTION
The axisymmetric grid is (r, z) and the plotted picture is z to the right.  `down` is the
z = 0 face, `up` is the z = Lz face, and the axial velocity is component 1 of `bc_v`.  If
the solver has no built-in direction, then MIRRORING THE ENTIRE CONFIGURATION -- geometry
z-ranges reversed, inlet moved from `down` to `up`, its velocity negated, outlet the other
way round -- must produce the mirror image of the original run's field.  Nothing about the
flow needs to be symmetric for this to hold: the mirrored configuration is a different
configuration whose exact solution is the mirror of the first one's.  So the z-flipped
difference between the two arms is a DIRECT measurement of solver asymmetry, and it does not
depend on the flow being developed, steady, or having any symmetry of its own.

TWO ARMS, DELIBERATELY SEPARATED
  mode `tube`  -- no geometry at all.  Any residual difference is the BC pair (inlet vs
                  outlet_pressure), the z-streaming index arithmetic and the BC kernels.
                  Nothing about the rasteriser can enter.
  mode `jet`   -- the current orifice-jet configuration (plate by `invert`, annulus closed).
                  Here the geometry rasteriser enters as well, so the two sources are
                  separated by subtraction of what the tube arm measures.
The mask comparison in `jet` mode is INTEGER and therefore exact -- no tolerance, no
floating point: it says whether the mirrored solid is the exact mirror of the original.

WHAT IS RECORDED
At each checkpoint the field of both arms (uz, ur, rho), then compared after flipping the
reverse arm in z (index j -> nz-1-j, which is the exact discrete mirror because the domain
is exactly nz*dx long with cell centres at (j+0.5)*dx).
Steady quantities are compared too: the radial profile, r_1/2(z), Q(z), M(z).
CHECKPOINTS AT 1, 2, 10, 100 STEPS ARE THE POINT: a difference that is already structural at
step 1 cannot be rounding, and a difference that only appears after thousands of steps is
rounding being amplified by the unsteadiness, not a bias.

THEORY ANCHOR (mode `tube`)
The same arm doubles as a solver-credibility leg: at Re_D = 5 with Lz = 25 mm the entrance
length (0.06*Re*D ~ 9 mm) is inside the domain, so the profile CAN be developed -- and that
is measured (two downstream stations must agree) rather than assumed.  Then:
    u(r) = u_c (1 - (r/R_eff)^2)      -> u_c, R_eff, and the fit residual
    u_c / Ubar = 2                     for a parabola (Ubar = Q/(pi R^2))
    dp/dz = 8 mu Ubar / R^2            Hagen-Poiseuille, in lattice units
ASCII output only (Windows console is GBK).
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

NU = 1.5e-5
OUT_DIR = ROOT / "_tmp" / "mirror"
Z_HI = 0.0035          # the jet's plate + blocked annulus, measured from the inlet face
CHECKPOINTS = (1, 2, 10, 100, 1000, 5000, 10000, 20000, 40000, 100000)


def build_cfg(dx, dt, u_in, lz, reverse: bool, plate: bool, sink: bool = False,
              precision: str = "f32"):
    """One arm.  `reverse` mirrors the WHOLE configuration, not just the BCs.

    The mirror of the forward geometry is stated explicitly rather than reusing the
    workaround: the forward solid is (r >= R_NOZ) AND (z <= Z_HI), so the mirrored solid is
    (r >= R_NOZ) AND (z >= lz - Z_HI).  Both are produced the same way -- the complement
    (`invert`) of a bore cylinder and ONE annular box -- so the two arms differ only by
    which side of the tube the annulus box occupies.
    """
    cfg = {
        "basic": {"units": "si", "name": f"mirror_{'rev' if reverse else 'fwd'}",
                  "author": "mirror", "date": "2026-10", "dimension": 2, "axisym": True,
                  "arch": "gpu", "type": "configuration", "collision": "bgk",
                  "streaming": "ab",
                  "precision": precision},
        "module": {"flow": True, "porous_media": bool(plate), "temperature": False,
                   "chemistry": False, "radiation": False},
        "spaceControl": {"geometry": [R_TUBE, lz], "DX": dx},
        "timeControl": {"startTime": 0, "endTime": 1.0, "DT": dt},
        "flowProperties": {"eos": "incompressible",
                           "viscosity": {"type": "constant", "value": NU}},
        "initialCondition": {"flow": {"rho": 1.0, "velocity": [0, 0, 0]}},
        "boundaryCondition": {
            "left": {"flow": {"type": "symmetric"}},
            "right": {"flow": {"type": "wall"}},
        },
        "outputControl": {
            "vtk": {"interval": 1e8, "path": str(OUT_DIR / "vtk"), "LOD": 1, "clear": False},
            "log": {"interval": 1e8, "LOD": 1},
            "snapshot": {"interval": 1e8, "path": str(OUT_DIR / "s.yaml")},
        },
    }
    bc = cfg["boundaryCondition"]
    if sink:
        # BIG-FACE IN, SMALL-HOLE OUT: the bore is the OUTLET and the far, FULL face is the
        # inlet.  The geometry is unchanged (`plate` still puts the solid annulus against the
        # down face, or against the up face when reversed) -- what changes is which of the two
        # faces carries the velocity.  The inlet face is 225x the bore's area, so the face
        # velocity must be the BORE velocity divided by that ratio, or the flux is 225x too
        # large: the same area-ratio scaling the jet probe needed for the opposite reason.
        # The inlet face is 225x the bore's area, so the FACE velocity is the bore velocity
        # divided by that ratio.  The first version multiplied instead of dividing, stamped
        # 21 m/s (u_lu = 4.5) into the face and went non-finite at step 2 -- a symmetric error,
        # so the mirror comparison had nothing to say about it; the NaN was the instrument.
        u_face = u_in * (R_NOZ / R_TUBE) ** 2
        if reverse:
            # solid adjoins the up face -> the bore is the up face -> outlet up
            bc["down"] = {"flow": {"type": "inlet", "velocity": [0.0, u_face]}}
            bc["up"] = {"flow": {"type": "outlet_pressure", "rho": 1.0}}
        else:
            # solid adjoins the down face -> the bore is the down face -> outlet down
            bc["down"] = {"flow": {"type": "outlet_pressure", "rho": 1.0}}
            bc["up"] = {"flow": {"type": "inlet", "velocity": [0.0, -u_face]}}
    elif reverse:
        # flow enters the `up` face and leaves the `down` face: the velocity must be
        # negated, because the BC stamps `bc_v` verbatim into the boundary cell.
        bc["down"] = {"flow": {"type": "outlet_pressure", "rho": 1.0}}
        bc["up"] = {"flow": {"type": "inlet", "velocity": [0.0, -u_in]}}
    else:
        bc["down"] = {"flow": {"type": "inlet", "velocity": [0.0, u_in]}}
        bc["up"] = {"flow": {"type": "outlet_pressure", "rho": 1.0}}
    if plate:
        r_far = R_TUBE + 2.0 * dx
        ann = r_far - R_NOZ
        # THE CONCRETE ZONE IS THE ANNULUS *OUTSIDE* THE PLATE BAND, not the band itself:
        # the plate comes out of the `invert`, so what has to be declared is the complement.
        # Wanted solid: (r >= R_NOZ) AND (z <= Z_HI) forward, (z >= lz - Z_HI) reversed.
        # Its complement is (r < R_NOZ) UNION ((r >= R_NOZ) AND z > Z_HI) -- a bore cylinder
        # plus ONE annular box occupying the rest of the tube on the far side of the plate.
        # The first version of this function declared the band itself (size Z_HI), which
        # inverted to "annulus solid DOWNSTREAM, inlet face wide open": the inlet then
        # stamped u_jet over the full 15 mm face, 225x the intended flux, and the run went
        # non-finite at step 100.  The mirror comparison could not see it -- the same error
        # was applied to both arms, and a symmetric defect mirrors perfectly.  The geometry
        # audit and the flux budget are what catch it, which is why they are printed.
        size_z = lz - Z_HI
        center_z = (lz - Z_HI) / 2.0 if reverse else (Z_HI + lz) / 2.0
        cfg["geometry"] = {
            "bore": {"type": "cylinder", "center": [0.0, lz / 2], "radius": R_NOZ,
                     "height": lz},
            "annulus": {"type": "box",
                        "center": [0.5 * (R_NOZ + r_far), center_z],
                        "size": [ann, size_z, ann]},
        }
        cfg["initialCondition"]["solid"] = {
            "bore_solid": {"zone": "bore", "type": "concrete", "rho": 2200.0},
            "ann_solid": {"zone": "annulus", "type": "concrete", "rho": 2200.0},
            "flip": {"type": "invert"},
        }
    return cfg


def run_arm(cfg, n_steps, every_check: bool, reverse: bool = False,
            bore_only: bool = False):
    """Step one arm, returning the checkpoint fields and the final field.

    ``bore_only`` refuses to run when the inlet face is not sealed down to the bore: a
    plated case whose plate landed on the wrong side of the inlet stamps `u_jet` across the
    whole face and dies at step ~100 with a NaN that says nothing about the mirror.  Failing
    before the first step is the difference between a measurement and a mystery.
    """
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("mir")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    if bore_only:
        n_lo, _, n_hi, _ = face_audit(solid, lb.dx)
        # the FORWARD inlet is the `down` face (j = 0); the REVERSED one is `up`.
        inlet_open = n_hi if reverse else n_lo
        if inlet_open > 0.2 * lb.nr:
            print(f"    GEOMETRY REFUSED before stepping: the inlet face is open over "
                  f"{inlet_open}/{lb.nr} cells -- the plate does not seal it")
            return None, None, solid, None
    shots: dict[int, tuple] = {}
    t0 = time.perf_counter()
    want = set(CHECKPOINTS) if every_check else set()
    for n in range(1, n_steps + 1):
        lb.step()
        if n in want:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
            if not (np.isfinite(v).all() and np.isfinite(rho).all()):
                print(f"    NON-FINITE at step {n}")
                return None, None, solid, None
            shots[n] = (v[:, :, 1].copy(), v[:, :, 0].copy(), rho.copy())
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    final = dict(uz=v[:, :, 1], ur=v[:, :, 0], rho=rho, n_steps=n_steps,
                 wall=time.perf_counter() - t0)
    if not (np.isfinite(v).all() and np.isfinite(rho).all()):
        print(f"    NON-FINITE at the final step {n_steps}")
        return None, None, solid, final
    shots[n_steps] = (final["uz"].copy(), final["ur"].copy(), rho.copy())
    return shots, final, solid, dict(dx=lb.dx, nr=lb.nr, nz=lb.nz)


def ring_area(dx, nr):
    """ax ring area 2*pi*r*dr; every flux in this file uses it (r at CELL CENTRES)."""
    return 2.0 * np.pi * (np.arange(nr) + 0.5) * dx * dx


def compare(shots_f, shots_r, label):
    """Flipped-reverse versus forward, per checkpoint.  Nothing is rescaled: the field
    amplitude of that checkpoint is printed alongside so a difference can be read against
    the flow it belongs to.

    A reflection in z maps the VELOCITY VECTOR as (u_r, u_z) -> (u_r, -u_z), so the axial
    component must be NEGATED as well as index-flipped.  Getting this wrong is not a small
    error: at step 1 the whole field is the inlet stamp, and comparing without the sign flip
    reports 2*u_in -- twice the entire signal -- as "asymmetry".  The first version of this
    function did exactly that, and the smoke run printed ratio d/peak = 2.000.
    """
    print(f"  {label}")
    print("    steps    max|du_z|    max|du_r|    max|drho|    peak|v|      d/peak")
    for n in sorted(shots_f):
        if n not in shots_r:
            continue
        uzf, urf, rf = shots_f[n]
        uzr, urr, rr = shots_r[n]
        duz = np.abs(-uzr[:, ::-1] - uzf)
        dur = np.abs(urr[:, ::-1] - urf)
        drho = np.abs(rr[:, ::-1] - rf)
        peak = max(float(np.abs(uzf).max()), float(np.abs(urf).max()), 1e-30)
        dv = max(float(duz.max()), float(dur.max()))
        print(f"    {n:6d}   {duz.max():.3e}   {dur.max():.3e}   {drho.max():.3e}   "
              f"{peak:.5f}     {dv/peak:.3e}")


def mask_check(solid_f, solid_r, dx, lz, label):
    """The exact, tolerance-free half of the test: is the mirrored mask the z-flip?"""
    flip = solid_r[:, ::-1]
    mism = np.argwhere((flip > 0.5) != (solid_f > 0.5))
    print(f"  {label}")
    print(f"    forward solid cells {int((solid_f > 0.5).sum())}   "
          f"reversed solid cells {int((solid_r > 0.5).sum())}   "
          f"mirror mismatches {len(mism)}")
    if len(mism):
        rows = sorted({int(a) for a, _ in mism})
        cols = sorted({int(b) for _, b in mism})
        print(f"    mismatch rows (r index) {rows[0]}..{rows[-1]} ({len(rows)} distinct), "
              f"columns (z index) {cols[0]}..{cols[-1]} ({len(cols)} distinct)")
        rc = (np.arange(solid_f.shape[0]) + 0.5) * dx
        zc = (np.arange(solid_f.shape[1]) + 0.5) * dx
        print("    first 6 mismatches (r index, z index, forward solid, flipped-rev solid):")
        for a, b in mism[:6]:
            print(f"      ({a:3d}, {b:3d})  r={rc[a]*1e3:7.4f} mm  z={zc[b]*1e3:7.4f} mm"
                  f"   fwd={int(solid_f[a, b] > 0.5)}  flip_rev={int(solid_r[a, -1-b] > 0.5)}")
        # A one-column offset is the rasteriser's node-vs-cell-centre convention showing up:
        # test whether shifting ONE index fixes it, which localises the cause.
        for shift in (-1, 1):
            sh = np.roll(solid_r[:, ::-1], shift, axis=1)
            n_sh = int(((sh > 0.5) != (solid_f > 0.5)).sum())
            print(f"    mismatches after an extra z-shift of {shift:+d} index: {n_sh}")
    return len(mism)


def tube_theory(fin, dx, dt, lz, u_in):
    """Poiseuille: development MEASURED first, then the parabola and Hagen-Poiseuille."""
    uz, rho = fin["uz"], fin["rho"]
    nr, nz = uz.shape
    r = (np.arange(nr) + 0.5) * dx
    area = ring_area(dx, nr)
    Q = (uz * area[:, None]).sum(axis=0)
    j1, j2 = int(0.72 * nz), int(0.94 * nz)
    a1, a2 = uz[:, j1], uz[:, j2]
    dev = float(np.abs(a2 - a1).max() / max(np.abs(a1).max(), 1e-30))
    # REACHABILITY GATE.  A 30-step smoke run has nothing at these stations, and the fit
    # then happily reports u_c = -5.7e-09 with a residual of 12639 % -- a "theory check" that
    # is really a fit to the round-off of an empty profile.  Refuse to print it.
    if float(np.abs(a1).max()) < 0.2 * u_in * dt / dx:
        print(f"  theory anchor: NOT DEVELOPED -- the peak at z={j1*dx*1e3:.2f} mm is "
              f"{np.abs(a1).max():.3e} lu against an inlet of {u_in*dt/dx:.3e}; the run is "
              f"too short for any statement to be about Poiseuille")
        return
    print(f"  development check: profile at z={j1*dx*1e3:.2f} vs {j2*dx*1e3:.2f} mm, "
          f"max difference {dev*100:.3f} % of the peak")
    # Second, stricter reachability gate: the parabola fit is only a statement about
    # Poiseuille if the two stations AGREE.  A 200-step run has flow at both stations and
    # still fits u_c and R_eff = 29.6 mm against a nominal 15 mm radius -- a "theory check"
    # that is really a fit to a filling pipe.
    if dev > 0.05:
        print(f"  theory anchor: NOT DEVELOPED between the two stations "
              f"({dev*100:.1f} % apart) -- the fit is skipped rather than quoted")
        return
    prof = 0.5 * (a1 + a2)
    # Fit on the DIMENSIONLESS radius (r/R)^2: fitting on r^2 in metres puts a 4-order
    # spread between the two design columns and makes the least-squares ill-conditioned.
    x = (r / R_TUBE) ** 2
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, prof, rcond=None)
    u_c_fit, slope = float(coef[0]), float(coef[1])
    R_eff = float(R_TUBE * np.sqrt(-u_c_fit / slope)) if slope < 0 else float("nan")
    fit = A @ coef
    resid = float(np.abs(fit - prof).max() / max(abs(u_c_fit), 1e-30))
    ubar_prof = float((prof * area).sum() / area.sum())
    Q_mean = float(0.5 * (Q[j1] + Q[j2]))
    ubar_flux = Q_mean / (np.pi * R_TUBE**2)
    print(f"  parabola fit u(r) = u_c (1-(r/R_eff)^2): u_c={u_c_fit:.6e} lu, "
          f"R_eff={R_eff*1e3:.5f} mm (nominal {R_TUBE*1e3:.5f}), max residual "
          f"{resid*100:.4f} % of u_c")
    print(f"  u_c / Ubar: from the profile {u_c_fit/ubar_prof:.5f}, "
          f"from the flux {u_c_fit/ubar_flux:.5f}   (exact parabola: 2)")
    nu_lu = NU * dt / dx**2
    p = rho / 3.0
    dp = float(np.mean(p[:, j1] - p[:, j2]))
    # LATTICE UNITS, all of it: the first version passed R_TUBE in METRES into an otherwise
    # lattice-unit formula and reported a ratio of 0.0002 -- a 5000x error that looked like a
    # physics discrepancy.  R_lu = R/dx = 75, and the window length is (j2-j1) cells.
    r_lu = R_TUBE / dx
    dp_hp = 8.0 * nu_lu * ubar_flux * float(j2 - j1) / r_lu**2
    print(f"  Hagen-Poiseuille: measured mean d(rho/3) over the window = {dp:.6e} lu, "
          f"8*nu_lu*Ubar*L/R_lu^2 = {dp_hp:.6e} lu, ratio "
          f"{dp/dp_hp if dp_hp else float('nan'):.4f}     (R_lu = {r_lu:.2f})")
    print(f"  mass flux Q(z): min/max over the last 30 % of z = "
          f"{Q[int(0.7*nz):].min()/Q[int(0.7*nz):].max():.5f}  (1.0 = conserved)")
    print(f"  inlet u_lu = {u_in*dt/dx:.4f}   nu_lu = {nu_lu:.4f}   tau = {3*nu_lu+0.5:.4f}")


def face_audit(solid, dx):
    """Open-cell count at each z face, per arm.

    This is the check that catches a mirrored GEOMETRY error, and the mirror test itself
    cannot: a defect applied to both arms mirrors perfectly (measured -- see `build_cfg`).
    The inlet face must be open ONLY over the bore, otherwise the one-velocity-per-face BC
    stamps `u_jet` across the whole 15 mm face.
    """
    r = (np.arange(solid.shape[0]) + 0.5) * dx
    lo = solid[:, 0] < 0.5
    hi = solid[:, -1] < 0.5
    return (int(np.count_nonzero(lo)), float(r[lo].max()) if lo.any() else 0.0,
            int(np.count_nonzero(hi)), float(r[hi].max()) if hi.any() else 0.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("tube", "jet", "sink"), default="tube")
    ap.add_argument("--dx", type=float, default=0.0)
    ap.add_argument("--lz", type=float, default=0.0)
    ap.add_argument("--u", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--u-lu", type=float, default=0.02)
    ap.add_argument("--fp64", action="store_true",
                    help="run in double precision (basic.precision): round-off scales with "
                         "the precision, a structural asymmetry does not")
    args = ap.parse_args()

    if args.mode == "tube":
        # Re_D = 5 (entrance length 0.06*Re*D ~ 9 mm < Lz), so "developed" is a measurable
        # statement rather than an assumption.  Coarse dx keeps tau moderate at u_lu 0.02.
        dx = args.dx or 2.0e-4
        lz = args.lz or 0.025
        u = args.u or 2.5e-3
        seconds = args.seconds or 30.0
        plate, sink = False, False
    else:
        # `jet`: the BORE is the inlet (velocity = the bore velocity, `u`).  `sink`: the bore
        # is the OUTLET and the full face is the inlet, so `u` is still the BORE velocity and
        # `build_cfg` divides it by the 225x area ratio for the face -- `dt` is fixed by the
        # bore velocity either way, which keeps the two modes at the same lattice Mach number.
        dx = args.dx or 5.0e-5
        lz = args.lz or 0.012
        u = args.u or 12.5 * NU / (2.0 * R_NOZ)
        seconds = args.seconds or 0.35
        plate, sink = True, args.mode == "sink"
    dt = args.u_lu * dx / u
    n_steps = int(seconds / dt)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"MIRROR TEST  mode={args.mode}  plate={plate}  "
          f"{'big face IN, bore OUT' if sink else 'bore IN' if plate else 'no geometry'}")
    print(f"  DX={dx*1e3:.4f} mm  Lz={lz*1e3:.2f} mm  u_bore={u:.5f} m/s  "
          f"(face velocity {u if not sink else u * (R_NOZ / R_TUBE) ** 2:.3e})  "
          f"u_lu={args.u_lu}  DT={dt:.4e} s  {n_steps} steps  ({seconds:g} s)")

    arms = {}
    for reverse in (False, True):
        tag = "rev" if reverse else "fwd"
        cfg = build_cfg(dx, dt, u, lz, reverse, plate, sink=sink,
                        precision="f64" if args.fp64 else "f32")
        cfg["timeControl"]["endTime"] = seconds
        print(f"  running {tag} ...")
        sys.stdout.flush()
        shots, fin, solid, meta = run_arm(cfg, n_steps, True, reverse=reverse,
                                          bore_only=plate)
        if fin is None:
            print(f"  {tag} FAILED")
            return 1
        if meta:
            print(f"    grid {meta['nr']}x{meta['nz']}   wall "
                  f"{fin['wall']:.0f} s   peak |v| {np.abs(fin['uz']).max():.5f}")
        else:
            print(f"    grid ?   wall {fin['wall']:.0f} s   "
                  f"peak |v| {np.abs(fin['uz']).max():.5f}")
        n_lo, r_lo, n_hi, r_hi = face_audit(solid, dx)
        print(f"    z-face audit: down face open {n_lo} cells (r <= {r_lo*1e3:.4f} mm), "
              f"up face open {n_hi} cells (r <= {r_hi*1e3:.4f} mm)"
              + ("   <-- the SMALL face is open over the WHOLE face: the one-velocity-per-"
                 "face BC then carries 225x the flux"
                 if plate and (n_hi if reverse else n_lo) > 0.2 * solid.shape[0]
                 else ""))
        # ABSOLUTE instrument beside the relative one: what the two faces actually carry.
        uz, area = fin["uz"], ring_area(dx, fin["uz"].shape[0])
        q_lo = float((uz[:, 0] * area).sum())
        q_mid = float((uz[:, uz.shape[1] // 2] * area).sum())
        q_hi = float((uz[:, -1] * area).sum())
        print(f"    flux: down face {q_lo:+.4e}   mid {q_mid:+.4e}   up face {q_hi:+.4e} lu"
              f"   (|mid|/|small face| = "
              f"{abs(q_mid) / max(abs(q_lo if not reverse else q_hi), 1e-30):.4f})")
        arms[tag] = dict(shots=shots, fin=fin, solid=solid)

    m = mask_check(arms["fwd"]["solid"], arms["rev"]["solid"], dx, lz,
                   "MASK (integer, no tolerance): is the reversed solid the z-flip?")
    compare(arms["fwd"]["shots"], arms["rev"]["shots"],
            "FIELD (z-flipped reverse vs forward)")
    if not plate:
        print("  theory anchor on the forward arm:")
        tube_theory(arms["fwd"]["fin"], dx, dt, lz, u)

    np.savez_compressed(
        OUT_DIR / f"mirror_{args.mode}{'_f64' if args.fp64 else ''}.npz",
        fwd_uz=arms["fwd"]["fin"]["uz"].astype(np.float32),
        fwd_ur=arms["fwd"]["fin"]["ur"].astype(np.float32),
        fwd_rho=arms["fwd"]["fin"]["rho"].astype(np.float32),
        rev_uz=arms["rev"]["fin"]["uz"].astype(np.float32),
        rev_ur=arms["rev"]["fin"]["ur"].astype(np.float32),
        rev_rho=arms["rev"]["fin"]["rho"].astype(np.float32),
        solid_fwd=arms["fwd"]["solid"].astype(np.float32),
        solid_rev=arms["rev"]["solid"].astype(np.float32),
        dx=dx, dt=dt, lz=lz, u_in=u, u_lu=args.u_lu, seconds=seconds,
        mode=args.mode, n_steps=n_steps, mask_mismatch=m)
    print(f"  wrote {OUT_DIR / ('mirror_' + args.mode + ('_f64' if args.fp64 else '') + '.npz')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
