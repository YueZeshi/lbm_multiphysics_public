"""Kernel probe: attribute the axis-cell radial velocity, term by term.

WHY
---
The axis row is cell-centred (`r_field = (i+0.5)*dx`, so the axis cell sits at
`r_lu = 0.5`).  `_flow._macro_local` reconstructs

    ur = (u0r + 0.5*a_r + s) * f ,  s = 1/(6 r_lu) ,  f = r_lu/(r_lu + tau/3)

and BOTH the geometric seed `s` and the geometric part of the acceleration
(`_source`: `at_r = a_r + (1/3)(1/r_lu)(1 - 2 s_f u_r/r_lu)`) are O(1/3) to O(1)
at `r_lu = 0.5` -- i.e. **several times the whole physical velocity field**.  The
measured output shows no such magnitude, so something cancels them; this probe
reads the individual terms out of the kernel so the residual can be attributed
instead of guessed.

Measured symptom being attributed (879 K macro-TGA, 150 s):
    u_r(0.5 mm)/u_r(1.5 mm) = 0.79   (a symmetric linear profile requires 0.33)
    = 0.41 with the reactions switched off
    = 0.73 with a uniform (Ea = 0) source

Usage:
    python probe_axis_attribution.py
"""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.constant import EPS
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 12, 12
DX = 1.0
DT = 1.0

_S = None
# Allocated inside main() AFTER ti.init(): a module-level ti.field is created at
# import time, which raises "Cannot create field, maybe you forgot to call
# ti.init()" for a script run directly (tests/conftest.py inits taichi for the
# pytest lane, so that path never sees it).
OUT6 = None


def _build(source_lu):
    """Fully solid porous cell column (eps = 0.4) with a uniform density source,
    so the probe sees exactly the situation being attributed."""
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=DX, dt=DT,
        isPoro=True, isThermal=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.visco = 0.05
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.solid.fill(0.6)              # porosity 0.4
    s.coefDarcy.fill(2.5)          # D_c in 1/DX^2 units
    s.coefForchheimer.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_fluid_Trange([250.0, 2300.0])
    s.set_solid_Trange([250.0, 2300.0])
    S = np.float32((700.0 - 250.0) / 2050.0)
    s.TF_S.from_numpy(np.full((s.nr, s.nz), S, dtype=np.float32))
    s.TS_S.from_numpy(np.full((s.nr, s.nz), S, dtype=np.float32))
    s.init_simulation()
    s.set_gas_state(101325.0, 287.05)
    s.set_pyro_mass_source(True)
    return s


@ti.kernel
def _probe2():
    for _c_ in ti.grouped(_S.G_comp):
        i, j = _c_[0], _c_[1]
        if (i == 0 or i == 1) and j == 6:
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
            a, _uf = _S.flow._acceleration(
                i, j, ti.Vector([u0r, 0.0, 0.0]), rho, tau_paper)
            seed = 1.0 / (6.0 * r_lu)
            f = r_lu / (r_lu + tau_paper / 3.0)
            ur = (u0r + 0.5 * a[0] + seed) * f
            base = 0 if i == 0 else 3
            OUT6[base + 0] = u0r
            OUT6[base + 1] = a[0]
            OUT6[base + 2] = ur


def report(label, src):
    global _S
    _S = _build(src)
    for _ in range(60):
        # `ab_inject_pyro_mass` READS AND ZEROES `drho` every step, so a one-shot
        # fill gives exactly ONE step of source and then nothing -- which is why
        # the first version of this probe reported identical numbers for every
        # source level.  Refill every step to get a sustained radial source.
        if src > 0.0:
            _S.drho.fill(src)
        _S.step()
    _probe2()
    v = OUT6.to_numpy()
    u0_0, a_0, ur_0 = v[0], v[1], v[2]
    u0_1, a_1, ur_1 = v[3], v[4], v[5]
    print(f"\n=== {label}  (drho = {src:g} LU/step) ===")
    print(f"  i=0 (axis, r_lu=0.5): u0r={u0_0:+.6f}  a_r={a_0:+.6f}  ur={ur_0:+.6f}")
    print(f"  i=1 (r_lu=1.5)      : u0r={u0_1:+.6f}  a_r={a_1:+.6f}  ur={ur_1:+.6f}")
    if ur_1 != 0.0:
        print(f"  ratio ur(i=0)/ur(i=1) = {ur_0 / ur_1:+.4f}"
              f"   (a symmetric LINEAR profile requires 0.3333)")
    print(f"  raw-moment ratio      = {u0_1 / u0_0 if u0_0 else float('nan'):+.4f}"
          f"   <- before the seed/acceleration terms")


def main() -> int:
    global OUT6
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f64)
    OUT6 = ti.field(dtype=float, shape=(9,))
    report("no source", 0.0)
    report("uniform source", 3.0e-4)
    report("stronger uniform source", 1.2e-3)
    print("\nRead: if `a_r` at i=0 is O(1) and `ur` at i=0 is small, something")
    print("cancels the geometric terms at the axis and the residual is what the")
    print("ratio is measuring.  If `ur(i=0)` tracks `a_r`, the cancellation is")
    print("not happening for the source-driven case.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
