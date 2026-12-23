"""Axis ratio per VTK frame: does it decay toward the cylindrical-shell value?

THEORY (round 7)
-----------------
Two competing expectations for `u_r(0.5mm)/u_r(1.5mm)` on a cell-centred
axisymmetric grid:

  (A) steady, source-driven, no drag:  u_r ∝ r.  But the axis cell is a
      cylindrical SHELL 0..dr, not a point, and its volume-weighted effective
      radius is (2/3)dr, while cell 1's (dr..2dr) is (14/9)dr.  So the correct
      DISCRETE reference is (2/3)/(14/9) = **0.4286**, not the continuum 1/3.

  (B) impulsive, right after a uniform volumetric source switches on: a cell
      must expel q*V_i in time tau, through area A_i = 2*pi*r_i*dz, and
      V_i = 2*pi*r_i*dr*dz -- both scale with r_i, so the required velocity is
      **independent of r**.  The ratio then goes to **1.0**.

So the ratio is a clock: it starts near 1 (impulsive) and relaxes to 0.4286 as
the global continuity establishes.  The boundary-driven control (reactions
off) has no impulsive phase and should sit at 0.4286 from the start.

Measured so far: no-chem 0.413 (= reference A), uniform source 0.725,
production 0.788 -- all consistent with this picture if the source-driven legs
are still in the impulsive phase.

Usage:
    python axis_ratio_timeline.py <vtk_dir> [<vtk_dir> ...]
"""

import glob
import os
import re
import sys

import numpy as np
import pyvista as pv

NR, NZ, DT = 54, 300, 1.5e-3
SHELL_A = (2.0 / 3.0) / (14.0 / 9.0)  # 0.4286, the discrete reference


def frames(d):
    paths = glob.glob(os.path.join(d, "*.vts")) + glob.glob(os.path.join(d, "*.vtu"))
    keyed = []
    for p in paths:
        nums = re.findall(r"(\d+)", os.path.basename(p))
        keyed.append((int(nums[-1]) if nums else 0, p))
    keyed.sort()
    return keyed


def axis_ratio(path):
    mesh = pv.read(path)
    if isinstance(mesh, pv.MultiBlock):
        mesh = mesh.combine()
    vel = np.asarray(mesh.point_data["velocity"], dtype=np.float64)[: NR * NZ]
    ur = np.ascontiguousarray(vel.reshape((NR, NZ, 3), order="F")[:, :, 0])
    jc = 150  # particle centre plane
    return float(ur[0, jc]), float(ur[1, jc]), float(abs(ur[:13, jc]).mean())


def particle_field(path):
    """Radial + axial velocity over the particle rows: the settling metric."""
    mesh = pv.read(path)
    if isinstance(mesh, pv.MultiBlock):
        mesh = mesh.combine()
    vel = np.asarray(mesh.point_data["velocity"], dtype=np.float64)[: NR * NZ]
    vel = vel.reshape((NR, NZ, 3), order="F")
    return np.ascontiguousarray(vel[:13, 130:170, :2])


def main() -> int:
    print(
        f"discrete reference for a linear u_r on a cell-centred axis grid: "
        f"{SHELL_A:.4f}   (continuum 1/3 = 0.3333, impulsive limit 1.0)"
    )
    print()
    print("NOTE: the ratio divides two sign-changing numbers, so it crosses zero")
    print("      when the radial flow at the axis REVERSES -- which is physical")
    print("      (before ignition the heating particle draws gas IN).  The")
    print("      settling metric is the frame-to-frame change of the whole")
    print("      intra-particle velocity field; it stays meaningful through a")
    print("      reversal and is what answers 'has it settled'.")
    print()
    for d in sys.argv[1:]:
        print(f"--- {d}")
        print(
            f"  {'t (s)':>8}{'u_r(0.5mm)':>14}{'u_r(1.5mm)':>14}"
            f"{'ratio':>9}{'regime':>10}{'mean|u_r|ins':>14}{'settling dU':>14}"
        )
        prev = None
        for step, p in frames(d):
            a, b, mean_ins = axis_ratio(p)
            ratio = a / b if b != 0.0 else float("nan")
            regime = "outflow" if a > 0 else "INFLOW"
            cur = particle_field(p)
            if prev is None:
                settle = float("nan")
            else:
                denom = float(np.linalg.norm(prev))
                settle = float(np.linalg.norm(cur - prev)) / denom if denom > 0 else float("nan")
            print(
                f"  {step * DT:8.1f}{a:+14.6f}{b:+14.6f}{ratio:9.4f}"
                f"{regime:>10}{mean_ins:14.6f}{settle:14.4f}"
            )
            prev = cur
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
