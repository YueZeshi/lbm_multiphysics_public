"""ax SLBM+BGK Poiseuille probe -- does the lane run, and at the viscosity it declares?

WHY THIS EXISTS
---------------
The ax combination matrix accepted only AB+BGK for verification (ruling), so every ax SLBM leg is parked behind a module-level skip and no
ax-SLBM test module exists at all (the SLBM-named test modules are 2D/3D:
tests/flow/test_lbm2d_slbm*.py, tests/flow/test_slbm3d.py).  Before un-parking
anything, the lane needs a reading of its own -- against a control on the very
same fixture, because "SLBM is off by 10 %" is only a statement about SLBM if AB
is not off by 10 % there too.

Fixture (the one the AA convergence gate uses): axis at i=0, halfway wall at
R = nr*dx, z-periodic, body force a = 2e-4/nr**2 so the analytic amplitude
5e-5/nu is resolution independent.  u(r) = a*nr**2/(4*nu) * (1 - (r/nr)**2),
error in the same r-weighted norm the convergence gate uses.

WHY nu IS NOT 0.0833 HERE
-------------------------
`_slbm.py` relaxes with `omega = 1/max(tau, SLBM_TAU_FLOOR)`, so a run below
`SLBM_NU_EFF_FLOOR` = 0.18333 would silently execute at the floor; since that is a REFUSAL (`_io._check_slbm_tau_floor`).  The probe therefore
defaults to nu just above the floor and prints both numbers, and `--compare`
runs AB at the SAME nu so the comparison holds viscosity fixed.

ASCII-only prints (the Windows console is GBK).
"""
from __future__ import annotations

import argparse
import pathlib
import sys


def _find_root() -> pathlib.Path:
    """Locate the repo root by marker, never by `parents[N]`.

    A wrong root does not fail loudly: a one-shot applier sitting at a worktree
    ROOT resolved `parents[2]` to the MAIN checkout and rewrote test files in
    another session's working tree.  Walk to the marker instead.
    """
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
from LBM.util.constant import SLBM_NU_EFF_FLOOR, SLBM_TAU_FLOOR  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

_STREAMS = {"AB": STREAMING_MODEL.AB, "AA": STREAMING_MODEL.AA,
            "SLBM": STREAMING_MODEL.SLBM}


def run(nr: int, nu: float, steps: int, streaming, nz: int = 8,
        accel_ref: float = 2e-4):
    accel = accel_ref / nr**2
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK,
                         single_buffer_aa=(streaming == STREAMING_MODEL.AA))
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = nu
    s.ext_f[None] = ti.Vector([0.0, accel, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    if streaming != STREAMING_MODEL.SLBM:
        # SLBM is distribution-free and is NOT a strict-flow mode
        # (`_core.py`: strict_flow = streaming_model != SLBM), so only the
        # distribution-carrying streams take the strict init path.
        s.flow.init_flow_strict()
        s.set_time_lattice(1.0)
    for _ in range(steps):
        s.step()
    r = np.arange(nr, dtype=float) + 0.5
    profile = s.v_raw.to_numpy()[:, 1:-1, 1].mean(1)
    exact = accel * nr**2 / (4.0 * nu) * (1.0 - (r / nr) ** 2)
    amp = float(np.sum(r * profile * exact) / np.sum(r * exact**2))
    shape = float(np.sqrt(np.sum(r * (profile - amp * exact) ** 2)
                          / np.sum(r * exact**2)))
    return dict(rho=s.rho.to_numpy(), profile=profile, exact=exact, r=r,
                amp=amp, shape=shape, accel=accel,
                umax=float(np.max(np.abs(profile))))


def _finite(out) -> bool:
    return bool(np.all(np.isfinite(out["rho"]))
                and np.all(np.isfinite(out["profile"])))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nr", type=int, default=8)
    ap.add_argument("--nu", type=float, default=SLBM_NU_EFF_FLOOR * 1.1)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--streaming", default="SLBM", choices=sorted(_STREAMS))
    ap.add_argument("--compare", action="store_true",
                    help="run AB and --streaming across resolutions and tabulate")
    ap.add_argument("--resolutions", default="8,12,16")
    args = ap.parse_args()
    # Solver construction creates Taichi fields immediately, so the runtime must
    # exist first (same call as ax_aa_poiseuille_nan_probe.py).
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False)

    print("tau floor      : %r  (nu effective floor %r)" % (SLBM_TAU_FLOOR,
                                                           SLBM_NU_EFF_FLOOR))
    print("requested nu   : %r   (tau = %r, omega = %r)"
          % (args.nu, 3 * args.nu + 0.5, 1.0 / max(3 * args.nu + 0.5,
                                                   SLBM_TAU_FLOOR)))
    print("below floor?   : %s" % (args.nu < SLBM_NU_EFF_FLOOR))
    print()

    if args.compare:
        names = ["AB", args.streaming] if args.streaming != "AB" else ["AB"]
        res = [int(x) for x in args.resolutions.split(",")]
        print("%-5s %-6s %-8s %-14s %-12s %-12s"
              % ("nr", "mode", "finite", "u_max", "best-fit amp", "shape err"))
        for nr in res:
            for name in names:
                out = run(nr, args.nu, args.steps, _STREAMS[name])
                print("%-5d %-6s %-8s %-14.6e %-12.6f %-12.4e"
                      % (nr, name, _finite(out), out["umax"], out["amp"],
                         out["shape"]))
        return 0

    out = run(args.nr, args.nu, args.steps, _STREAMS[args.streaming])
    print("streaming      : %s" % args.streaming)
    print("nr=%d steps=%d" % (args.nr, args.steps))
    print("finite         : %s" % _finite(out))
    print("rho min/max    : %.8f / %.8f" % (out["rho"].min(), out["rho"].max()))
    print("u_max          : %.6e" % out["umax"])
    print("analytic u_max : %.6e" % out["exact"].max())
    print("best-fit amp   : %.6f   (1.0 = exact amplitude)" % out["amp"])
    print("shape err      : %.4e" % out["shape"])
    print()
    print("%-6s %-16s %-16s" % ("r", "u_num", "u_exact"))
    for i in range(len(out["profile"])):
        print("%-6.2f %-16.6e %-16.6e"
              % (i + 0.5, out["profile"][i], out["exact"][i]))
    return 0 if _finite(out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
