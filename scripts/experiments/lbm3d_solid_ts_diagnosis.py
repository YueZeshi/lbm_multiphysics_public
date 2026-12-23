r"""Is 3D's solid conduction wrong, or is my slab fixture wrong? Decide it.

Trigger: the first calibration run of tests/core/test_lbm3d_conduction_analytic.py
read RMS = 0.176 / 0.275 / 0.535 / 1.144 at Fo = 0.03 / 0.05 / 0.1 / 0.2, while the
ax gate on the same protocol and the same geometry reads 0.012-0.025 behind a 0.06
gate.  Worse than the magnitude: theta at the insulated back face reads up to 3.23,
which through the affine band map is T ~ -977 K -- a cell COOLING below its initial
value in a slab heated from one side and insulated on the other.  That is a broken
discrete maximum principle, not a truncation error, and it grows with time.

This repository's standing rule before blaming a solver for a number an instrument
produced: show the instrument can see a known-good case and can fail a known-bad
one ("通用规矩：某格式某角色行数为 0 在复核仪器解析力之前不构成缺位证据"; the case where an assert-message bug looked like a solver regression).  So
the controls below separate three hypotheses that the RMS alone cannot tell apart:

  H1 the operator is fine and the Dirichlet/zeroGradient fixture is wrong
     -> a sine decay under ALL-PERIODIC boundaries (no BC at all) must match the
        analytic decay rate D*k^2;
  H2 the far-face closure is the defect
     -> making face 5 periodic instead of zeroGradient must remove the runaway;
  H3 the solid TS transport itself is unstable/mis-normalised
     -> the runaway survives both, and the total solid energy will show whether
        it is a source leak or a redistribution.

Also read out: does the growth depend on the diffusivity (an instability scales
with omega) and is the field even finite at the end.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "core"))

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402
from conduction_oracle import profile_coordinates, rms_error  # noqa: E402
from test_lbm3d_conduction_analytic import (  # noqa: E402
    NX,
    NY,
    NZ,
    S0,
    S1,
    build,
    theta,
)

PHYS = 1700.0     # T_SCALE: physical K per unit S
T_REF = 300.0


def describe(tag: str, end: np.ndarray, solver) -> None:
    """Print the shape, the physical extremes, and the energy bookkeeping.

    theta is the reduced temperature, not the normalized state: S = S1 +
    theta*(S0-S1) and T = T_REF + S*PHYS.  Conflating the two printed a
    "temperature" 1300 K off on the first run of this probe, which is exactly
    the kind of number that gets quoted.
    """
    T = T_REF + (S1 + end * (S0 - S1)) * PHYS
    prof = solver.TS.S.to_numpy().astype(np.float64)
    # solid energy in the solver's own units: capacity CONSTANT, so sum(S)
    # is the enthalpy up to a positive factor -- and it must not grow.
    print(f"  {tag}")
    print(f"     theta  min={end.min():+.4f} max={end.max():+.4f} "
          f"mean={end.mean():.4f}")
    print(f"     T(K)   min={T.min():12.3f} max={T.max():12.3f} "
          f"(band: 300 initial, 873 stamped)")
    print(f"     sum(S)={prof.sum():.6e}   finite={bool(np.all(np.isfinite(prof)))}")
    print(f"     theta(z) head={np.round(end[:4], 4).tolist()} "
          f"tail={np.round(end[-4:], 4).tolist()}")


def run(steps: int, nz: int = NZ, alpha: float = 0.05, face5: str = "zeroGradient",
        seed: str = "uniform", k_mode: int = 1, all_periodic: bool = False,
        flow_z: str = "periodic", closure: str = "wrapped"):
    """Build the slab, re-seed it, step it, return (theta(z), solver).

    ``all_periodic`` is the eigenmode case: BOTH z faces go periodic, so no
    boundary is in the picture at all and only the transport operator is under
    test.

    ``flow_z`` exists because of what run A vs B showed: the pure-solid TS
    streaming decides its out-of-bounds behaviour from the FLOW boundary
    (`self.bc[...]`, `_evolution.py:1666-1700`), not from the scalar field's own
    BC.  With the z flow faces periodic the populations wrap across the seam AND
    the scalar closure writes the same face -- two writers, and A read a cold
    tail at total enthalpy unchanged, i.e. enthalpy moved rather than created.
    Setting the z flow faces to wall makes the transport bounce (adiabatic) and
    leaves the scalar closure as the only writer, which is the protocol the
    analytic slab actually describes.

    The BC types are compile-time (``ti.static(field.BC[...])``), so the
    populations are re-seeded through ``init_kernel()`` after any BC change --
    otherwise the previously stamped face keeps leaking into the run.
    """
    from LBM.util.flag import BC, BC_FLOW

    # closure="wrapped" keeps every flow face periodic at init_simulation time,
    # which is the geometry sections A/B/C/D interrogate; "declared_bc" makes the
    # z faces wall inside build(), i.e. the production loader's order, and is
    # what section E uses to test whether E's earlier null reading was this
    # instrument's construction order rather than the solver's.
    s = build(nz=nz, alpha=alpha, name=f"diag_{closure}_{seed}_{face5}_{nz}",
              closure=closure)
    if flow_z == "wall" and closure == "wrapped":
        s.set_BC(4, BC_FLOW.wall)
        s.set_BC(5, BC_FLOW.wall)
    if all_periodic:
        s.set_TS_BC(4, BC.periodic)
        s.set_TS_BC(5, BC.periodic)
    elif face5 == "periodic":
        s.set_TS_BC(5, BC.periodic)

    if seed == "sine":
        # A TRUE periodic eigenmode: full period over the nz cells, so the
        # injected field is one Fourier component of the domain the transport
        # actually sees.  (The first version used sin(mode*pi*z), a HALF sine
        # with mean 2/pi, which is not an eigenmode of the periodic Laplacian --
        # it is a kink-rich superposition that decays far faster than mode 1,
        # and it made a correct operator look 7x too diffusive.)
        idx = np.arange(nz, dtype=np.float64) / nz
        prof = S0 + 0.05 * np.sin(k_mode * 2.0 * np.pi * idx)
        tile = np.broadcast_to(
            prof[None, None, :], (NX, NY, nz)).astype(np.float32).copy()
        s.TS.S.from_numpy(tile)
    s.init_kernel()

    t0 = time.time()
    for _ in range(steps):
        s.step()
    print(f"     ({steps} steps in {time.time() - t0:.1f}s)")
    return theta(s), s


def sec_a():
    print("\n=== A. H1/H2: the published slab protocol, profile and energy ===")
    end, s = run(4608)
    describe("Fo=0.1 slab (Dirichlet z-lo, zeroGradient z-hi)", end, s)


def sec_b():
    print("\n=== B. control on the far-face closure: same run, z-hi PERIODIC ===")
    end_p, s_p = run(4608, face5="periodic")
    describe("Fo=0.1 slab, face5 periodic", end_p, s_p)


def sec_c():
    print("\n=== C. does it grow with the diffusivity? (omega = 1/(4D+0.5)) ===")
    # alpha=0.05 is rung A already; keep the process small (this repo has an
    # access-violation ceiling at ~9 solvers in one process).
    for alpha in (0.5, 0.0139):
        end_a, s_a = run(4608, alpha=alpha)
        describe(f"alpha={alpha} (omega={1.0 / (4 * alpha + 0.5):.4f})", end_a, s_a)


def sec_d():
    print("\n=== D. H1: all-periodic sine eigenmode, no boundary in the picture ===")
    # Decay of a periodic diffusion eigenmode: amplitude ~ exp(-D k^2 n) with
    # k = 2*pi*mode/nz in lattice units (the domain is nz cells, wrapping).
    nz, alpha, steps, mode = 49, 0.05, 2000, 1
    end_d, s_d = run(steps, nz=nz, alpha=alpha, seed="sine", k_mode=mode,
                     all_periodic=True)
    describe(f"sine mode {mode}, {steps} steps, alpha={alpha}", end_d, s_d)
    prof_d = s_d.TS.S.to_numpy().astype(np.float64).mean(axis=(0, 1))
    amp = (prof_d.max() - prof_d.min()) / 2.0
    k = mode * 2.0 * np.pi / nz
    expect = float(np.exp(-alpha * k * k * steps))
    print(f"     amplitude={amp:.6f} (injected 0.05)  ratio={amp / 0.05:.6f}   "
          f"analytic exp(-D k^2 n)={expect:.6f}   measured/analytic="
          f"{amp / 0.05 / expect:.4f}")


def sec_e():
    print("\n=== E. does the ORDER in which the z faces go non-periodic matter? ===")
    # Three ways to end up with 'wall flow + declared fixedValue' on the hot face:
    #   late_flip  -- built all-periodic, faces 4/5 switched to wall afterwards
    #                 (this is what produced the earlier 'nothing heats' reading);
    #   from_start -- build() itself sets the z faces to wall, i.e. the order a
    #                 config loaded through the loader sees;
    #   stamped    -- from_start plus the gate's per-step population stamp.
    # If late_flip is inert while from_start heats, the 'declared thermalSolid
    # does nothing' reading was this instrument's construction order and NOT a
    # production defect -- and the real question becomes which order the loader
    # actually produces.
    variants = (
        ("late_flip (wall applied after build)", dict(flow_z="wall")),
        ("from_start (wall set inside build)", dict(closure="declared_bc")),
    )
    for fo, st in ((0.03, 1382), (0.1, 4608)):
        for tag, kw in variants:
            end_e, s_e = run(st, **kw)
            rms_e = rms_error(end_e, profile_coordinates(NZ, NZ - 1), fo)
            print(f"  {tag}, Fo={fo}")
            print(f"     theta head={end_e[0]:.5f} mid={end_e[len(end_e)//2]:.5f} "
                  f"tail={end_e[-1]:.5f}   RMS={rms_e:.5f}   "
                  f"sum(S)={float(s_e.TS.S.to_numpy().astype(np.float64).sum()):.4e}")
        print("     (ax reference 0.012-0.025 behind a 0.06 gate; the wrapped "
              "closure A gave 0.176/0.535 at the same Fo)")


def sec_f():
    """Two books of account at the stamped face: does S say 873 K while the
    populations still carry 300 K?

    That split is what the ax gate's own comment describes -- "an S-only stamp
    never enters the transport", which is why it re-writes TS_g_comp AND
    TS_G_comp every step.  Read both books before deciding which one is wrong.
    """
    print("\n=== F. stamped face: S vs the population inventory sum(g) ===")
    for tag, kw in (("wrapped + declared BC", dict()),
                    ("late-flip wall + declared BC", dict(flow_z="wall")),
                    ("from_start wall + declared BC",
                     dict(closure="declared_bc"))):
        end_f, s_f = run(20, **kw)      # 20 steps: pre-transient
        st = s_f.TS.S.to_numpy().astype(np.float64)
        gsum = np.zeros_like(st)
        for q in range(7):
            gsum += s_f.TS.g_comp[q].to_numpy().astype(np.float64)
        face = (slice(None), slice(None), 0)
        nb = (slice(None), slice(None), 1)
        print(f"  {tag}")
        print(f"     S   face={st[face].mean():.6f} neighbour={st[nb].mean():.6f} "
              f"(s_BC={float(s_f.TS.s_BC[4]):.6f}, S0=0, S1={S1:.6f})")
        print(f"     Sg  face={gsum[face].mean():.6f} neighbour="
              f"{gsum[nb].mean():.6f}")
        print(f"     books agree at face: "
              f"{abs(st[face].mean() - gsum[face].mean()) < 1e-6}")


SECTIONS = {"A": sec_a, "B": sec_b, "C": sec_c, "D": sec_d, "E": sec_e, "F": sec_f}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="A,B,C,D,E",
                    help="comma list of sections to run (letters above)")
    args = ap.parse_args(argv)

    names = [n.strip().upper() for n in str(args.sections).split(",") if n.strip()]
    unknown = [n for n in names if n not in SECTIONS]
    if unknown:
        print(f"unknown sections {unknown}; known: {sorted(SECTIONS)}")
        return 2

    ti.init(arch=ti.cpu, cpu_max_num_threads=1)
    print(f"band: S0={S0} (300 K)  S1={S1:.5f} (873 K)  1 unit of S = {PHYS} K")
    print("running sections: " + ",".join(names))
    for n in names:
        SECTIONS[n]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
