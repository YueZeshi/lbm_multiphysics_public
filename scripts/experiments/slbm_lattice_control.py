"""Is the ax SLBM inaccuracy ax-specific, and is the AXIS its cause?

WHY THIS EXISTS
---------------
`ax_slbm_poiseuille_probe.py` measured ax SLBM+BGK on a steady Poiseuille
channel at nu_lu = 0.20167: shape error 1.0229e-01 / 7.3326e-02 / 5.6985e-02 at
nr = 8/12/16, i.e. 8.4x / 13.6x / 17.6x the AB row on the SAME fixture, with a
flat spot at the axis and an amplitude that wanders +-10 %.  Before that is
attributed to "the ax pull weight has no cylindrical derivation" (the gap
registered in `_io._check_slbm_tau_floor`), it has to be shown that the SHARED
scheme is not itself the cause.

`tests/flow/test_lbm2d_slbm_flow.py` documents the 2D Cartesian channel at
R2 = 0.99996..1.00000, i.e. essentially exact, but at nu_lu = 0.0375 and in f64.
Neither matches this comparison, so this probe re-runs the 2D scheme at the SAME
nu_lu, the SAME resolution ladder, and BOTH precisions, with an AB row as the
control in each case.

The quantity that crosses formats is the WITHIN-FORMAT ratio

    R = shape_err(SLBM) / shape_err(AB)     at the same nu_lu, nr and fp,

because the error norm's weighting (r-weighted on ax, plain on Cartesian) then
cancels.  Reporting the ratio rather than a raw error is the point: the
comparison is only about SLBM.

--pair answers a second, causal question with NO analytic solution needed: run
AB and the requested stream on the SAME fixture and report the amplitude-removed
difference BETWEEN THEM.  Applied to --bc annulus (both radial faces are walls,
so there is no axis and no pole) against --bc axis, it separates "the axis
treatment is the cause" from "the radial r-ratio pull is the cause": if the
annulus difference collapses, the axis is implicated; if it survives, the pull
is.

Geometry, both formats, dx = dt = 1:
  2D  : channel across y, walls on faces 2/3, periodic x, body force F in x.
        On-grid walls (AGENTS: 2D/3D walls are on-grid) at j = 0 and j = n-1,
        so u_max = F*((n-1)*dx)**2 / (8*nu).
  ax  : faces [0]=radial-inner, [1]=radial-outer, [2]/[3]=axial (periodic).
        --bc axis    : [axis, wall, periodic, periodic], halfway outer wall at
                       R = n*dx, analytic u(r) = a*n**2/(4nu) * (1-(r/n)**2)
                       with a = 2e-4/n**2 (resolution-independent amplitude).
        --bc annulus : [wall, wall, periodic, periodic]; no analytic profile is
                       used there (annular Poiseuille is not a parabola), so
                       --bc annulus is meant to be read with --pair.

ASCII-only prints (the Windows console is GBK).
"""
from __future__ import annotations

import argparse
import pathlib
import sys


def _find_root() -> pathlib.Path:
    here = pathlib.Path(__file__).resolve()
    for cand in [here.parent, *here.parents]:
        if (cand / "pyproject.toml").is_file():
            return cand
    raise RuntimeError("repo root not found above %s" % here)


ROOT = _find_root()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.constant import SLBM_NU_EFF_FLOOR  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

_STREAM = {"AB": STREAMING_MODEL.AB, "AA": STREAMING_MODEL.AA,
           "SLBM": STREAMING_MODEL.SLBM}
_AX_FORCE_REF = 2e-4
# Shared operating point: both formats aim at the same peak velocity, so a shape
# comparison is not confounded by amplitude.
_U_TARGET = _AX_FORCE_REF / (4.0 * SLBM_NU_EFF_FLOOR * 1.1)


def _fit(profile, exact, weight):
    """Amplitude-removed shape error, on the format's own measure.

    Returns (amplitude, weighted L2 shape error, relative L-infinity shape
    error).  The L-infinity form is weighting-free, so it is the one safe to
    read across formats; the L2 form uses `weight` (r on ax, 1 on Cartesian).
    """
    w = np.asarray(weight, dtype=float)
    amp = float(np.sum(w * profile * exact) / np.sum(w * exact**2))
    resid = profile - amp * exact
    l2 = float(np.sqrt(np.sum(w * resid**2) / np.sum(w * exact**2)))
    denom = float(np.max(np.abs(amp * exact)))
    linf = float(np.max(np.abs(resid)) / denom) if denom > 0 else float("nan")
    return amp, l2, linf


def _trim(arr, k):
    """Drop k rows at each end, to separate interior error from boundary error.

    The question this answers: is the error a property of the reconstruction in
    the INTERIOR (then trimming does not help) or of the imposed boundary rows
    (then it collapses)?
    """
    return arr if k <= 0 else arr[k:len(arr) - k]


def _mutual(p_a, p_b, weight, trim=0):
    """Amplitude-removed difference between two profiles. No analytic needed.

    This is the only sane metric for the annulus, where the exact solution is
    not the parabola and feeding one in would manufacture a large "error" that
    is really just the wrong reference.
    """
    w = np.asarray(_trim(np.asarray(weight, dtype=float), trim), dtype=float)
    a, b = _trim(p_a, trim), _trim(p_b, trim)
    scale = float(np.sum(w * a * b) / np.sum(w * b**2))
    resid = a - scale * b
    denom = float(np.max(np.abs(scale * b)))
    return (float(np.sqrt(np.sum(w * resid**2) / np.sum(w * scale * b**2))),
            float(np.max(np.abs(resid)) / denom) if denom > 0 else float("nan"))


def run_2d(n, nu, steps, streaming, trim=0):
    """Cartesian channel, walls in y, periodic x, force in x.

    Force is chosen so u_max lands at the same U_TARGET as the ax leg
    (u_max = F*((n-1)dx)**2/(8 nu)), i.e. the two formats are compared at the
    same operating point as well as the same shape.
    """
    force = 8.0 * nu * _U_TARGET / (n - 1) ** 2
    s = LBM2DSolver(X=float(n), Y=float(n), Z=1.0, dx=1.0, dt=1.0,
                    name="slbm_control_%s" % streaming,
                    isThermal=False, isChemical=False, isPoro=False,
                    isRadiation=False,
                    streaming_model=streaming,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.ext_f[None] = ti.Vector([force, 0.0, 0.0])
    s.set_viscosity(nu)
    if streaming == STREAMING_MODEL.SLBM:
        s.slbm.init_slbm()
    s.init_simulation()
    for _ in range(steps):
        s.step()
    # `s.v.to_numpy()` is (NX, NY, 1, 3); the trailing axis is the component
    # (same access the validated test uses: v[NX // 2, :, 0]).
    v = s.v.to_numpy()[..., 0, :]
    prof = v[1:-1, :, 0].mean(0)
    j = np.arange(n, dtype=float)
    half = (n - 1) / 2.0
    exact = (1.0 - ((j - half) / half) ** 2) * _U_TARGET
    p, e, w = _trim(prof, trim), _trim(exact, trim), np.ones(len(_trim(prof, trim)))
    amp, l2, linf = _fit(p, e, w)
    return dict(profile=prof, exact=exact, amp=amp, l2=l2, linf=linf,
                umax=float(np.max(np.abs(prof))), force=force,
                weight=np.ones(n))


def run_ax(n, nu, steps, streaming, trim=0, bc="axis"):
    accel = _AX_FORCE_REF / n**2
    inner = {"axis": BC_FLOW.axis, "annulus": BC_FLOW.wall,
             "symmetric": BC_FLOW.symmetric}[bc]
    s = LBM2DAxialSolver(Lx=float(n - 1), Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK,
                         single_buffer_aa=(streaming == STREAMING_MODEL.AA))
    s.eos = 1
    s.bc = [inner, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = nu
    s.ext_f[None] = ti.Vector([0.0, accel, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    if streaming != STREAMING_MODEL.SLBM:
        s.flow.init_flow_strict()
        s.set_time_lattice(1.0)
    for _ in range(steps):
        s.step()
    prof = s.v_raw.to_numpy()[:, 1:-1, 1].mean(1)
    r = np.arange(n, dtype=float) + 0.5
    if bc == "axis":
        exact = (1.0 - (r / n) ** 2) * (accel * n**2 / (4.0 * nu))
    else:
        # Annular Poiseuille is not a parabola; the analytic reference would be
        # wrong here, so the caller must read this leg with --pair.
        exact = np.zeros(n)
    p, e, w = _trim(prof, trim), _trim(exact, trim), _trim(r, trim)
    amp, l2, linf = (_fit(p, e, w) if bc == "axis"
                     else (float("nan"), float("nan"), float("nan")))
    return dict(profile=prof, exact=exact, amp=amp, l2=l2, linf=linf,
                umax=float(np.max(np.abs(prof))), force=accel,
                weight=(np.ones(n) if bc != "axis" else r))


def run_decay(n, nz, nu, steps, streaming, u0=1e-3, sample_every=20):
    """Measure the viscosity the ax SLBM scheme ACTUALLY runs at.

    *** THIS DESIGN DOES NOT WORK, AND THE REFUTATION IS THE RESULT. ***

    The idea was: a radially uniform axial mode u_z = u0*sin(k z) decays as
    exp(-nu_eff k^2 t), so fitting the log-amplitude gives nu_eff without relying
    on the Poiseuille shape (which Result 3 showed is itself wrong), and without
    exciting the radial geometry (Result 7's missing weight).

    It fails because that mode is not divergence-free: du_z/dz != 0, so it is a
    standing ACOUSTIC mode, not a shear one.  Measured on the AB control
    (--every 1, 120 steps, nz=32): the sign changes fall at steps 13 and 41, a
    half-period of 28.0 steps, against the predicted acoustic half-period
    Lz/(2*cs) = 32/(2*0.57735) = 27.7.  So the fast initial drop and the sign
    flips are acoustics, and the fitted "slope" is an acoustic decay rate.

    It cannot be repaired by a better initial condition either.  A viscometric
    decay needs a TRANSVERSE (divergence-free) mode, and on ax the only
    transverse direction is the azimuthal one, which the nonswirling strict
    construction does not represent; the remaining divergence-free shear is the
    RADIAL one, which is exactly the configuration the missing cylindrical
    weight governs.  So nu_eff is NOT separable from the geometry on ax by this
    route, and any number this mode produces must not be quoted as a viscosity.

    The `ic_err` self-check below is still worth keeping: it proved the initial
    condition does take (mismatch 0.0), which is what ruled the IC out as the
    cause of the first, wrong reading.
    """
    k = 2.0 * np.pi / (nz * 1.0)
    s = LBM2DAxialSolver(Lx=float(n - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = nu
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    z = (np.arange(nz, dtype=float)) * 1.0
    mode = np.sin(k * z) * u0
    v_np = s.v_raw.to_numpy()
    v_np[:, :, 1] = mode[None, :]
    s.v_raw.from_numpy(v_np)
    v_np2 = s.v.to_numpy()
    v_np2[:, :, 1] = mode[None, :]
    s.v.from_numpy(v_np2)
    if streaming != STREAMING_MODEL.SLBM:
        s.flow.init_flow_strict()
        s.set_time_lattice(1.0)
    else:
        s.set_time_lattice(1.0)

    # INSTRUMENT SELF-CHECK: the decay measurement is meaningless unless the
    # initial condition actually survived setup (`init_flow_strict` rebuilds the
    # populations, and the SLBM first step re-seeds rho).  Report the mismatch
    # instead of assuming the IC took.
    ic_err = float(np.max(np.abs(s.v_raw.to_numpy()[:, :, 1]
                                 - mode[None, :])))

    hist = []
    for step in range(steps + 1):
        if step % sample_every == 0:
            u = s.v_raw.to_numpy()[:, :, 1]
            interior = u[1:-1, :]
            amp = float(2.0 / nz * np.sum(interior.mean(0) * np.sin(k * z)))
            spread = (float(np.max(interior.mean(0)) - np.min(interior.mean(0)))
                      / max(abs(amp), 1e-30))
            hist.append((step, amp, spread))
        s.step()
    ts = np.array([h[0] for h in hist], dtype=float)
    amps = np.array([h[1] for h in hist], dtype=float)
    good = np.abs(amps) > 0
    if good.sum() >= 3:
        slope = float(np.polyfit(ts[good], np.log(np.abs(amps[good])), 1)[0])
    else:
        slope = float("nan")
    return dict(k=k, hist=hist, slope=slope, nu_eff=slope / k**2,
                spread=hist[-1][2], ic_err=ic_err, u0=u0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="2d", choices=["2d", "ax"])
    ap.add_argument("--streaming", default="SLBM", choices=sorted(_STREAM))
    ap.add_argument("--res", default="8,12,16")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--nu", type=float, default=SLBM_NU_EFF_FLOOR * 1.1)
    ap.add_argument("--fp", default="32", choices=["32", "64"])
    ap.add_argument("--bc", default="axis",
                    choices=["axis", "annulus", "symmetric"],
                    help="ax radial-inner face: axis (default), wall "
                         "(annulus), or symmetric")
    ap.add_argument("--pair", action="store_true",
                    help="report AB-vs-stream mutual shape difference")
    ap.add_argument("--show", action="store_true", help="print the profiles")
    ap.add_argument("--trim", type=int, default=0,
                    help="drop this many rows at each end (interior-only fit)")
    ap.add_argument("--decay", action="store_true",
                    help="FAILED DESIGN, kept as evidence: measures an ACOUSTIC "
                         "mode, not a viscous one (see run_decay docstring).  Do "
                         "not quote its slope as a viscosity.")
    ap.add_argument("--nz", type=int, default=32, help="axial cells for --decay")
    ap.add_argument("--every", type=int, default=20,
                    help="sample interval for --decay (1 = every step)")
    args = ap.parse_args()

    fp = ti.f64 if args.fp == "64" else ti.f32
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False, default_fp=fp)

    def run(n, streaming):
        if args.mode == "ax":
            return run_ax(n, args.nu, args.steps, streaming, trim=args.trim,
                          bc=args.bc)
        return run_2d(n, args.nu, args.steps, streaming, trim=args.trim)

    res = [int(x) for x in args.res.split(",")]
    print("mode=%s bc=%s streaming=%s nu=%r fp=%s steps=%d"
          % (args.mode, args.bc, args.streaming, args.nu, args.fp, args.steps))

    if args.decay:
        print("decay mode: axial mode k = 2*pi/%d = %.6f, declared nu = %r"
              % (args.nz, 2.0 * np.pi / args.nz, args.nu))
        print("%-5s %-14s %-14s %-10s %-12s"
              % ("n", "nu_declared", "nu_eff", "ratio", "radial spread"))
        for n in res:
            out = run_decay(n, args.nz, args.nu, args.steps,
                            _STREAM[args.streaming], sample_every=args.every)
            ratio = out["nu_eff"] / args.nu if args.nu else float("nan")
            print("%-5d %-14.6e %-14.6e %-10.4f %-12.3e"
                  % (n, args.nu, out["nu_eff"], ratio, out["spread"]))
            print("      IC mismatch before stepping = %.3e  (u0 = %.3e) -> %s"
                  % (out["ic_err"], out["u0"],
                     "IC TOOK" if out["ic_err"] < 1e-6 * max(out["u0"], 1e-30)
                     else "IC DID NOT TAKE (reading is invalid)"))
            print("      slope=%.6e  k^2=%.6e  (expected slope = -nu*k^2 = %.6e)"
                  % (out["slope"], out["k"]**2, -args.nu * out["k"]**2))
            print("      amplitude history: "
                  + ", ".join("%d:%.4e" % (t, a) for t, a, _ in out["hist"][:70]))
        return 0

    if args.pair:
        print("%-5s %-14s %-14s %-12s %-12s"
              % ("n", "mutualL2", "mutualLinf", "u_max SLBM", "u_max AB"))
        for n in res:
            ab = run(n, _STREAM["AB"])
            sl = run(n, _STREAM[args.streaming])
            if not (np.all(np.isfinite(ab["profile"]))
                    and np.all(np.isfinite(sl["profile"]))):
                print("%-5d %-14s %-14s %-12s %-12s" % (n, "NaN", "NaN", "NaN", "NaN"))
                continue
            ml2, mlinf = _mutual(sl["profile"], ab["profile"], sl["weight"],
                                 trim=args.trim)
            print("%-5d %-14.4e %-14.4e %-12.4e %-12.4e"
                  % (n, ml2, mlinf, sl["umax"], ab["umax"]))
        return 0

    print("%-5s %-8s %-14s %-12s %-12s %-12s"
          % ("n", "u_max", "amp", "shapeL2", "shapeLinf", "fit-vs-exact"))
    for n in res:
        out = run(n, _STREAM[args.streaming])
        print("%-5d %-8.5e %-14.6f %-12.4e %-12.4e %-12.4f"
              % (n, out["umax"], out["amp"], out["l2"], out["linf"],
                 out["amp"] / max(out["exact"].max(), 1e-300)))
        if args.show:
            for i in range(n):
                print("    %-6.2f %-16.6e %-16.6e"
                      % (i, out["profile"][i], out["exact"][i]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
