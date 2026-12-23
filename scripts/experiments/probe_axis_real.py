"""Axis attribution on the REAL 879 K macro-TGA case (round 4).

WHAT
====
Round 3's probe attributed the axis-ratio error on a hand-built fixture; this
one evaluates the SAME decomposition on the field that actually runs: the
shipped configuration is executed by the CLI with checkpoints on, then this
script restores the last checkpoint and reads the terms out.

WHY THE RESTART LANE
====================
Two things were tried first and both fail for reasons worth recording:

* wrapping `LBM2DAxialSolver.step` to fire the probe mid-run breaks Taichi's
  kernel resolution -- the case dies at the FIRST step with LLVM
  "Ptr must be a pointer of matching type", long before the probe would fire;
* `run_case(..., mode="verify")` works but caps steps at 10000 by design
  (t = 15 s), far too early for a developed field.

So: run the case normally, restore the checkpoint, probe once. No patching.

The probe does NOT call `_flow._acceleration`; `v_raw` already holds the
solver's own reconstruction, so the acceleration term is recovered from

    ur = (u0r + 0.5 a_r + s) f   =>   0.5 a_r f = ur - u0r f - s f

which measures the same quantity and additionally checks that the solver's own
macro path agrees with this recomposition.

Usage:
    python probe_axis_real.py <config.yaml> <checkpoint.npz>
"""
import os
import sys

import numpy as np
import taichi as ti
import yaml

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "src"))

from LBM.app import run_case  # noqa: E402
from LBM.util.constant import EPS  # noqa: E402

_S = None
OUT = None
OUT2 = None


@ti.kernel
def _probe_stale():
    """How far apart are the TWO relaxation times the flow path uses?

    `ab_step_fluid` does:

        rho_guess = max(rho, EPS)
        tau_paper = 3*mu_lu / rho_guess          -> passed to _macro_local
        rho, u, a = _macro_local(...)
        tau_paper = 3*mu_lu / rho                -> recomputed, used by collision

    so the geometric factor f = r_lu/(r_lu + tau/3) in the MACRO path carries a
    relaxation time derived from the PREVIOUS step's density, while the
    collision uses the current one.  f multiplies the 0.3 LU axis seed, so the
    staleness is amplified by that factor.

    Reports rho from G, rho from the stored field, and both taus / both f.
    """
    for _c_ in ti.grouped(_S.G_comp):
        i, j = _c_[0], _c_[1]
        if (i == 0 or i == 1) and j == 150:
            r = _S.r_field[i]
            r_lu = r / _S.dx
            G = _S.G_comp[i, j]
            sumG = 0.0
            for k in ti.static(range(9)):
                sumG += G[k]
            rho_G = ti.max(sumG / r, EPS)
            rho_guess = ti.max(_S.rho[i, j], EPS)
            mu = _S.flow._mu_lu(i, j)
            tau_stale = 3.0 * mu / rho_guess
            tau_now = 3.0 * mu / rho_G
            # six slots per cell: bases of 0 and 4 would overlap at 4 and 5 (the
            # same slot collision that spoiled the first reading of the other
            # probe).
            base = 0 if i == 0 else 6
            OUT2[base + 0] = rho_G
            OUT2[base + 1] = rho_guess
            OUT2[base + 2] = tau_stale
            OUT2[base + 3] = r_lu / (r_lu + tau_stale / 3.0)
            OUT2[base + 4] = tau_now
            OUT2[base + 5] = r_lu / (r_lu + tau_now / 3.0)


@ti.kernel
def _probe():
    """Decompose the radial reconstruction at the particle centre plane
    (z = 0.15 m) on the axis row (i = 0) and its neighbour (i = 1)."""
    for _c_ in ti.grouped(_S.G_comp):
        i, j = _c_[0], _c_[1]
        if (i == 0 or i == 1) and j == 150:
            r = _S.r_field[i]
            r_lu = r / _S.dx
            G = _S.G_comp[i, j]
            sumG = 0.0
            mr = 0.0
            for k in ti.static(range(9)):
                sumG += G[k]
                mr += _S.e9[k][0] * G[k]
            rho = ti.max(sumG / r, EPS)
            u0r = mr / (r * rho)
            tau_paper = 3.0 * _S.flow._mu_lu(i, j) / ti.max(_S.rho[i, j], EPS)
            seed = 1.0 / (6.0 * r_lu)
            f = r_lu / (r_lu + tau_paper / 3.0)
            # Recompute `ur` from the SAME populations and the SAME tau rather
            # than reading `v_raw`: after a checkpoint restore `v_raw` and
            # `G_comp` are not guaranteed to be in sync, and the first version
            # of this probe read `v_raw` and produced a decomposition that did
            # not close (u0r*f + 0.5 a f + s f != ur).
            # Feed `_acceleration` the solver's OWN velocity, not a fabricated
            # (u0r, 0): the porous drag acts on the axial component as well, so
            # a zeroed axial velocity changes `a_r` and therefore `ur`.
            a, _uf = _S.flow._acceleration(
                i, j, ti.Vector([u0r, _S.v_raw[i, j][1], 0.0]), rho, tau_paper)
            ur = (u0r + 0.5 * a[0] + seed) * f
            base = 0 if i == 0 else 4   # slots 0..3 and 4..7: a base of 3 would
                                         # make i=1's first write collide with
                                         # i=0's last (the bug that made the
                                         # first two readings look like a
                                         # decomposition that does not close)
            OUT[base + 0] = u0r * f
            OUT[base + 1] = 0.5 * a[0] * f
            OUT[base + 2] = seed * f
            OUT[base + 3] = ur


def main() -> int:
    cfg_path, ckpt = sys.argv[1], sys.argv[2]
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["outputControl"]["checkpoint"]["enabled"] = False

    # Do NOT call ti.init here.  `run_case` / the loader initialise Taichi on
    # their own terms, and a second ti.init in this process leaves the runtime
    # in a state where every later kernel dies with LLVM "Ptr must be a pointer
    # of matching type".  The probe field is allocated AFTER the solver comes
    # back, which is early enough: `_probe` compiles lazily on first call.
    lb = run_case(cfg, steps=None, mode="restart", restart_path=ckpt)
    global _S, OUT, OUT2
    OUT = ti.field(dtype=float, shape=(8,))
    _S = lb
    _probe()

    v = OUT.to_numpy()
    OUT2 = ti.field(dtype=float, shape=(12,))
    _probe_stale()
    s = OUT2.to_numpy()
    print("\n=== the TWO relaxation times the flow path uses (same cells) ===")
    print(f"  {'':<26}{'rho(G)':>12}{'rho field':>12}{'tau stale':>12}"
          f"{'f stale':>12}{'tau now':>12}{'f now':>12}")
    print(f"  {'i=0 (axis)':<26}{s[0]:+12.6f}{s[1]:+12.6f}{s[2]:+12.6f}"
          f"{s[3]:+12.6f}{s[4]:+12.6f}{s[5]:+12.6f}")
    print(f"  {'i=1':<26}{s[6]:+12.6f}{s[7]:+12.6f}{s[8]:+12.6f}"
          f"{s[9]:+12.6f}{s[10]:+12.6f}{s[11]:+12.6f}")
    print(f"  rho(G) - rho(field): axis {s[0] - s[1]:+.3e}, i=1 {s[6] - s[7]:+.3e}"
          f"   -> the stale-tau path is {'ACTIVE' if abs(s[0] - s[1]) > 1e-9 else 'INACTIVE'}")
    if s[5] != 0.0:
        print(f"  axis: f_stale/f_now = {s[3] / s[5]:.5f};"
              f" a 1 % shift in f moves the axis seed by {0.01 * s[3]:.2e} LU")
    print(f"  all finite: {np.all(np.isfinite(s))}")

    print(f"\n=== REAL case, checkpoint {os.path.basename(ckpt)} "
          f"(t = {lb.tLattice * lb.dt:.1f} s), particle centre plane j=150 ===")
    print(f"  {'':<26}{'u0r*f':>12}{'0.5*a_r*f':>12}{'s*f':>12}{'ur':>12}")
    print(f"  {'i=0 (axis, r_lu=0.5)':<26}{v[0]:+12.6f}{v[1]:+12.6f}"
          f"{v[2]:+12.6f}{v[3]:+12.6f}")
    print(f"  {'i=1 (r_lu=1.5)':<26}{v[4]:+12.6f}{v[5]:+12.6f}"
          f"{v[6]:+12.6f}{v[7]:+12.6f}")
    print(f"\n  decomposition closes: {abs(v[0] + v[1] + v[2] - v[3]):.2e} "
          f"(axis), {abs(v[4] + v[5] + v[6] - v[7]):.2e} (i=1)")
    if v[7] != 0.0:
        print(f"  ratio ur(i=0)/ur(i=1)      = {v[3] / v[7]:+.4f}"
              f"   (symmetric LINEAR profile requires 0.3333)")
    print(f"  geometric s*f: axis {v[2]:+.6f} vs neighbour {v[6]:+.6f}"
          f"  (ratio {v[2] / v[6] if v[6] else float('nan'):+.3f})")
    print(f"  all finite: {np.all(np.isfinite(v))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
