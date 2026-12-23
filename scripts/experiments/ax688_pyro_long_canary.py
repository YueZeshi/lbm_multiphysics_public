"""Arbitrary-length ledger canary for the ax thick-particle pyrolysis case.

WHY THIS EXISTS.  `cli --verify` is the line of work's standard canary, but `_run_verify`
caps its step count at 10 000 (`n_steps = min(n_steps, 10000)`, runner.py:667) -- i.e.
t = 25 s at DT = 5e-3 s, while the anchor this family reports (te10) lives at t ~ 250-400 s.
The ledger itself is not verify-only: `_print_diagnostic` and `_species_mass_totals` are
module-level functions in `LBM.run.runner`, so a normal runner plus those two calls reproduces
the EXACT line the verify mode prints, at any step count.  That is what this script does, with
the same ledger (`lb.mass0_groups` set before the first step, as `_run_verify` does).

WHAT IT IS FOR (measured).  A four-tree canary showed the ax pyrolysis case moving
only with `feat/ax-idealgas-expansion-source`'s physics batch, and not with anything else in
develop: the gas ledger read 130.61 % on the pre-merge tree and 99.65 % after it.  This script
extends that reading past the 10 000-step cap so the shift can be followed toward the te10
anchor, and so a single fix can be isolated from its sibling (the batch contains two: the
analytic-sphere radiation area, and the per-family radial-FV substep booking).

ASCII output only.  Run it with `PYTHONIOENCODING=utf-8`: `_print_diagnostic`'s failure path
logs an emoji, and this case's ledger line goes through `logging`, which the repository's
GBK print scanner does not cover.

Usage (one tree per process; the repository's rule for accumulated Taichi solvers):
    $env:PYTHONPATH = "src"; python <this file> --config <cfg.yaml> --steps 50000
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
# DO NOT put this file's own tree on sys.path: the whole point of the runner is to be pointed
# at a WORKTREE, and `sys.path.insert(0, ROOT/"src")` beats the caller's PYTHONPATH -- the
# first version did that and every worktree leg silently ran the MAIN tree's code (measured:
# leg B printed "LBM from D:\YZS\lbm\src\LBM\__init__.py").  The caller supplies the tree via
# PYTHONPATH; the guard is the `[canary] LBM from ...` line below, which must name that tree.

from LBM.run.runner import (  # noqa: E402
    SimulationRunner,
    _print_diagnostic,
    _species_mass_totals,
)


def face_flux_lu(lb, j: int) -> float:
    """Ring-weighted axial flux through column j: `sum_i (r_i/dx) * rho_i * u_z(i,j)`.

    The book is the one this repository already fixes for ax (AGENTS, directed z-face section:
    the macroscopic ring integral `sum_i r_i rho u_z` equals the population moment to 5 digits,
    while a face flux `pos(j) - neg(j+1)` is a THIRD quantity).  `r_field` carries metres, so it
    is divided by dx to make the sum lattice-consistent; only RATIOS of this number are quoted
    downstream, where the unit cancels either way.

    Why it is on the ledger line: the source-demand projection holds `phi = 0` on the z faces
    whose velocity the BC prescribes, which lets it ADD normal velocity there.  The armed 50k
    leg reads N2 11683 against a disarmed 12941 at the same index, i.e. it loses ~28 % of the
    carrier inventory where the baseline loses ~1 %.  Whether that is the projection overriding
    the stamped inlet or the physics simply exporting gas is decided by THIS column pair
    (inlet vs outlet) against the same pair on the disarmed leg.
    """
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    r_lu = np.asarray(lb.r_field.to_numpy(), dtype=np.float64) / float(lb.dx)
    # ax fields are (nr, nz) with i = RADIAL row and j = axial column, and v adds a
    # 3-component tail.  The flux through column j is a sum over i, so the slice must be
    # (nr) -- my first version wrote `(r[:, None] * rho * v[:, j, 1]).sum()`, which pairs an
    # (nr, nz) product with an (nr,) slice and raises.  Same broadcast family as the divergence
    # helpers in report section 8: assert the shapes, do not let numpy answer the question.
    assert rho.ndim == 2, f"rho shape {rho.shape}"
    assert v.shape == rho.shape + (3,), f"v shape {v.shape}, expected {rho.shape + (3,)}"
    assert r_lu.shape == (rho.shape[0],), f"r_field shape {r_lu.shape}"
    return float((r_lu * rho[:, j] * v[:, j, 1]).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--every", type=int, default=5000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--proj", default=None, choices=["true", "false"],
                    help="override basic.pyroVolumeProjection")
    ap.add_argument("--proj-demand", default=None, choices=["residual", "source"],
                    help="override basic.pyroVolumeProjectionDemand")
    ap.add_argument("--proj-expansion", default=None, choices=["true", "false"],
                    help="override basic.pyroVolumeExpansion (needs demand=source)")
    ap.add_argument("--proj-mobility", default=None, choices=["true", "false"],
                    help="override basic.pyroVolumeProjectionMobility (needs demand=source)")
    ap.add_argument("--proj-iters", type=int, default=None)
    ap.add_argument("--faces", action="store_true",
                    help="extra sampled line: ring-weighted axial flux just inside each open z "
                         "face and their ratio.  Host reads only, taken after step(); the ax "
                         "thermochem family measured sampling probes as trajectory-neutral "
                         "(688_probehot vs 688_asphere_dry: 13 matched times, d = 0.00e+00).")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    log = logging.getLogger("long_canary")
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.setLevel(logging.INFO)

    for key, val in (("pyroVolumeProjection", args.proj),
                     ("pyroVolumeProjectionDemand", args.proj_demand),
                     ("pyroVolumeExpansion", args.proj_expansion),
                     ("pyroVolumeProjectionMobility", args.proj_mobility),
                     ("pyroVolumeProjectionIters", args.proj_iters)):
        if val is not None:
            cfg.setdefault("basic", {})[key] = (val == "true" if isinstance(val, str)
                                                and val in ("true", "false") else val)
    # EVERY knob that distinguishes a leg must be in the echoed line, including the ones left
    # unset.  A table of arms whose difference is invisible in the log is how two legs end up
    # being read as one (AGENTS: "把「哪条腿在哪个口径上」写成读数的一部分而不是缺省的函数").
    over = {k: cfg["basic"].get(k, "<unset>") for k in (
        "pyroVolumeProjection", "pyroVolumeProjectionDemand",
        "pyroVolumeExpansion", "pyroVolumeProjectionMobility")
        if k in cfg.get("basic", {}) or k == "pyroVolumeProjection"}
    if over:
        print(f"[canary] overrides {over}")

    import LBM
    print(f"[canary] tag={args.tag}  LBM from {LBM.__file__}")
    print(f"[canary] steps={args.steps} (t = {args.steps * float(cfg['timeControl']['DT']):.1f} s)")

    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    if getattr(lb, "chemistry", False):
        lb.mass0_groups = _species_mass_totals(lb)

    t0 = time.perf_counter()
    # INDEXING MATCHES `_run_verify` EXACTLY: it prints at the TOP of the iteration whose index
    # is a multiple of 5000, i.e. after index+1 steps have been taken.  Printing after `n`
    # steps instead is a one-step sampling offset, which matters because u_max is a ~1 %
    # transient quantity (measured: 0.08136 with the offset, 0.08066 without, against the
    # anchored 0.08066).  The ledger is insensitive to it at the printed precision, so a
    # canary validated on the ledger alone would have carried the offset unnoticed.
    for n in range(args.steps):
        # `_run_verify` applies the config's ramps before every step; skipping it also changes
        # the trajectory, and the case has a ramp.
        runner._apply_ramps(lb)
        lb.step()
        if n % args.every and n != args.steps - 1:
            continue
        ok = _print_diagnostic(lb, n, lb.dt, log)
        if args.faces:
            # two columns past the face: the face row itself is BC-stamped and its flux is
            # therefore not an independent reading.
            q_in = face_flux_lu(lb, 1)
            q_out = face_flux_lu(lb, lb.nz - 2)
            print(f"        faces: Q(j=1)={q_in:.6e}  Q(j=nz-2)={q_out:.6e}  "
                  f"Q_out/Q_in={q_out / q_in if q_in else float('nan'):.4f}  "
                  f"umax={float(np.abs(np.asarray(lb.v.to_numpy())).max()):.5f}")
        sys.stdout.flush()
        if not ok:
            print(f"[canary] ABORTED at step index {n} (NaN)")
            return 1
    print(f"[canary] SURVIVED {args.steps} steps in {time.perf_counter() - t0:.0f} s")
    if getattr(lb, "chemistry", False):
        s_now, g_now = _species_mass_totals(lb)
        s0, g0 = lb.mass0_groups
        print(f"[canary] FINAL solid={s_now:.1f} [{100.0 * s_now / s0:.2f}%] "
              f"gas={g_now:.1f} [{100.0 * g_now / g0:.2f}%]")
    v = np.asarray(lb.v.to_numpy())
    print(f"[canary] finite={bool(np.isfinite(v).all())}  |v|max={float(np.abs(v).max()):.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
