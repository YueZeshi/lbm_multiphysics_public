"""ax AB (strict): localise the registered high-nu divergence.

WHY THIS EXISTS
---------------
`slbm_lattice_control.py` measured, on the shared Poiseuille fixture, that ax
AB (strict) returns NaN at nu = 0.4 (tau = 1.7, omega = 0.588 -- comfortably
inside the derived BGK bound omega < 2) at both n = 16 and n = 24, while nu = 0.3
is finite (shape error 8.5920e-03).  That is backwards from the usual intuition:
raising nu raises damping, and this fixture's body force is held FIXED
(a = 2e-4/n^2), so a higher nu means a *slower* flow.  Divergence there is
therefore suspicious rather than expected, and it is in the PRODUCTION lane
(AB+BGK), not the research one.

WHAT THIS MEASURES
------------------
For a given nu and force setting:
  * whether the run stays finite, and if not, the FIRST bad step;
  * the state one step earlier (max|u|, rho range) so the blow-up has a
    magnitude rather than just a flag;
  * the cell where it first goes non-finite;
  * the same with the body force OFF, to separate "the force drives it" from
    "the scheme is unstable on its own".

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

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402


def run(n, nu, steps, force_on=True, nz=8, check_every=1, axis_bc=None,
        zbc="periodic", dump_at=(), seed_ur=0.0, track=False, dump_amp=0.0):
    accel = (2e-4 / n**2) if force_on else 0.0
    s = LBM2DAxialSolver(Lx=float(n - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    z_face = BC_FLOW.periodic if zbc == "periodic" else BC_FLOW.wall
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, z_face, z_face]
    s.visco = nu
    if axis_bc is not None:
        # The live knob for face 0 (bc[0] itself is ignored by AB).
        s.set_axis_bc(axis_bc)
    s.ext_f[None] = ti.Vector([0.0, accel, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    if seed_ur:
        # A genuine RADIAL flow, so the Rong2010 source's u_r-proportional term
        # has something to act on (it is provably inert when u_r == 0, which is
        # why a z-driven channel cannot test it).  Zero at both radial ends.
        prof = np.sin(np.pi * np.arange(n) / (n - 1.0)) * seed_ur
        v = s.v_raw.to_numpy()
        v[:, :, 0] = prof[:, None]
        s.v_raw.from_numpy(v)
        v2 = s.v.to_numpy()
        v2[:, :, 0] = prof[:, None]
        s.v.from_numpy(v2)

    prev = None
    dumps = {}
    trace = []
    amp_dumped = False
    for step in range(1, steps + 1):
        s.step()
        if track or dump_amp:
            # The instability is a u_r mode (z-uniform, axis-centred), so its
            # amplitude is max|u_r| over the interior.  Recorded every step so
            # the LINEAR growth rate can be fitted before the nonlinear blow-up.
            ur = s.v_raw.to_numpy()[:, 1:-1, 0]
            amp_now = float(np.max(np.abs(ur)))
            trace.append((step, amp_now))
            if dump_amp and not amp_dumped and amp_now > dump_amp:
                # Dump at MATCHED amplitude across nu, so the shapes are
                # comparable: if they differ, the "gain" is a mixture of modes
                # rather than one eigenvalue, and fitting it is meaningless.
                dumps["amp@%.1e" % dump_amp] = (
                    s.rho.to_numpy()[:, 0].copy(),
                    s.v_raw.to_numpy()[:, 0, 0].copy())
                amp_dumped = True
        if step in dump_at:
            # The mode is z-uniform (measured: identical across nz and zbc), so
            # the j=0 column carries it.  Printing rho and u_r there gives the
            # radial SHAPE of the growing mode, not just the blow-up step.
            dumps[step] = (s.rho.to_numpy()[:, 0].copy(),
                           s.v_raw.to_numpy()[:, 0, 0].copy())
        if step % check_every == 0:
            rho = s.rho.to_numpy()
            uz = s.v_raw.to_numpy()[:, :, 1]
            ur = s.v_raw.to_numpy()[:, :, 0]
            if not (np.all(np.isfinite(rho)) and np.all(np.isfinite(uz))
                    and np.all(np.isfinite(ur))):
                bad = np.argwhere(~np.isfinite(uz))
                where = tuple(int(x) for x in bad[0]) if len(bad) else None
                return dict(ok=False, step=step, where=where, prev=prev,
                            dumps=dumps, trace=trace)
            # Report BOTH components separately: the mode is radial, so a single
            # "max|u|" that silently means u_z (the axial component) is exactly
            # the mislabelling that made an earlier reading look inconsistent.
            prev = (float(np.max(np.abs(uz))), float(np.max(np.abs(ur))),
                    float(rho.min()), float(rho.max()))
    return dict(ok=True, step=steps, where=None, prev=prev, dumps=dumps,
                trace=trace)


def fit_rate(trace, lo=1e-12, hi=1e-4):
    """Linear growth rate from the exponential window of a mode amplitude.

    The mode starts from round-off, so only the window between `lo` and `hi` is
    linear; outside it the reading is either floor noise or already nonlinear.
    Returns (rate, n_points, first_step, last_step).
    """
    pts = [(t, a) for t, a in trace if lo < a < hi]
    if len(pts) < 10:
        return float("nan"), len(pts), None, None
    t = np.array([p[0] for p in pts], dtype=float)
    a = np.array([p[1] for p in pts], dtype=float)
    return (float(np.polyfit(t, np.log(a), 1)[0]), len(pts),
            int(t[0]), int(t[-1]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nu", default="0.3,0.35,0.4,0.45")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--fp", default="64", choices=["32", "64"])
    ap.add_argument("--axis-bc", default=None, choices=["specular", "bb"],
                    help="face-0 treatment (the live knob; bc[0] is ignored)")
    ap.add_argument("--zbc", default="periodic", choices=["periodic", "wall"],
                    help="axial faces 2/3; the bad cell always had j=0")
    ap.add_argument("--nz", type=int, default=8)
    ap.add_argument("--dump-at", default="",
                    help="comma-separated steps at which to print rho[:,0]")
    ap.add_argument("--seed-ur", type=float, default=0.0,
                    help="initial radial velocity amplitude (radial-flow test)")
    ap.add_argument("--track", action="store_true",
                    help="fit the mode's LINEAR growth rate (max|u_r| window)")
    ap.add_argument("--dump-amp", type=float, default=0.0,
                    help="dump rho[:,0]/u_r[:,0] at MATCHED mode amplitude")
    ap.add_argument("--trace-every", type=int, default=0,
                    help="print the max|u_r| history every N steps")
    args = ap.parse_args()
    dump_at = tuple(int(x) for x in args.dump_at.split(",") if x.strip())

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False,
            default_fp=(ti.f64 if args.fp == "64" else ti.f32))
    print("ax AB strict, n=%d nz=%d steps=%d fp=%s axis_bc=%s zbc=%s"
          % (args.n, args.nz, args.steps, args.fp, args.axis_bc, args.zbc))
    print("%-8s %-8s %-8s %-10s %-34s %-14s"
          % ("nu", "force", "finite", "first bad",
             "state before (max|u_z|, max|u_r|, rho min-max)", "bad cell"))
    for nu in [float(x) for x in args.nu.split(",")]:
        for force_on in (True, False):
            out = run(args.n, nu, args.steps, force_on=force_on,
                      axis_bc=args.axis_bc, zbc=args.zbc, nz=args.nz,
                      dump_at=dump_at, seed_ur=args.seed_ur, track=args.track,
                      dump_amp=args.dump_amp)
            if args.track:
                rate, npts, t0, t1 = fit_rate(out["trace"])
                print("      LINEAR rate = %+.6e /step   (npts=%d, steps %s-%s)"
                      % (rate, npts, t0, t1))
            if args.trace_every:
                print("      amplitude trace (step:max|u_r|):")
                pts = [p for p in out["trace"]
                       if p[0] % args.trace_every == 0]
                for k in range(0, len(pts), 6):
                    print("        " + "  ".join("%d:%.3e" % p
                                                 for p in pts[k:k + 6]))
            state = ("-" if out["prev"] is None
                     else "%.3e, %.3e, %.6f-%.6f" % out["prev"])
            print("%-8.3f %-8s %-8s %-10s %-34s %-14s"
                  % (nu, "on" if force_on else "off", out["ok"],
                     out["step"] if not out["ok"] else "-", state,
                     str(out["where"])))
            for st in sorted(out["dumps"], key=str):
                rho_r, ur_r = out["dumps"][st]
                print("      %s rho[:,0] = %s" % (st, np.array2string(
                    rho_r, precision=10, max_line_width=200)))
                print("      %s u_r[:,0] = %s" % (st, np.array2string(
                    ur_r, precision=10, max_line_width=200)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
