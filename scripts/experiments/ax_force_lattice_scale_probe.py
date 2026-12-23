"""ax body-force lattice-scale invariance probe (strict is the only flow format).

History: until this probe built both legs with ``build_case(...)``
WITHOUT forwarding ``dx`` — so the "physical-unit leg" silently kept DX=1 (and
DT=1e-5), while its viscosity was scaled as if DX=2e-3.  Every number it printed
was meaningless, yet it was the source of the AGENTS record "三格式体力路径全破
legacy 70% / strict 222% / plain 42%".  That record is void; this file is the
corrected instrument, and the measurement it now reports says the opposite.

Fixture design (both matter — the old one failed on both):
* AXIAL drive ``body_force=[0, fz, 0]`` with a no-slip wall develops a real
  Poiseuille flow (U_max ~1e-4..1e-2 LU).  The old RADIAL drive in a closed box
  only rings acoustically at ~1e-7, i.e. at the f32 floor, where the answer is
  decided by rounding (that is the "① 夹具驱动力低于 f32 响应地板" item).
* The unit-scale legs must express the SAME dimensionless lattice problem:
  cell counts fixed, ``nu_lu`` fixed (physical viscosity scaled by dx, dt = dx),
  ``ext_f`` fixed (it is already a lattice acceleration).

Control that arbitrates "units leak vs float noise": a missing/extra ``dx``
factor is a systematic, amplitude-independent relative error, so it must
reproduce for ANY dx ≠ 1.  Comparing against exactly-representable steps
(dx = 1, 2, 2**-9 — where ``r_field = (i+0.5)*dx`` is bit-exact) separates the
two: what remains at messy dx (2e-3, 5e-4) is only the ≤1-ulp representation
error of the volumetric radius, amplified by the geometric ``1/r_lu`` terms.
Note 2e-3 = 4 * 5e-4 in f32 (same mantissa), which is why those two legs come
out bit-identical to each other while differing from the exact legs.

Verdict : the exact-dx legs are bit-identical for all three formats —
the body-force path has NO dx leak.  What the same investigation did find is a
format-to-format difference in injection WEIGHT that is visible at dx = 1 too
(legacy's trapezoidal (1 − ω/2) margin on an unshifted velocity), and that is a
separate matter with its own gate:
``tests/axisym/test_ax_body_force_injection_parity.py``.

Usage:  .venv/Scripts/python.exe scripts/experiments/ax_force_lattice_scale_probe.py

(`basic.flowFormat` was removed: the strict transformed Guo 2009 family is the only
axisymmetric format, so the `fmt` legs this probe used to sweep no longer exist.)
"""
import numpy as np

from LBM.app import run_case
from LBM.config._case_factory import build_case

_AX_BC = {"left": "symmetric", "right": "wall", "up": "periodic", "down": "periodic"}
NU_LU = 0.02
EXACT_DX = (1.0, 2.0, 2.0 ** -9)     # r_field = (i+0.5)*dx is bit-exact
MESSY_DX = (2e-3, 5e-4)              # <=1 ulp off; 2e-3 == 4*5e-4 in f32


def case(dx, fz, steps, name):
    cfg = build_case(dim=2, axisym=True, nx=24, ny=12, arch="cpu", dx=dx, dt=dx,
                     viscosity=NU_LU * dx, body_force=[0.0, fz, 0.0],
                     bc=_AX_BC)
    cfg["basic"]["name"] = name
    cfg["timeControl"]["steps"] = steps
    cfg["outputControl"]["vtk"]["interval"] = 10**9
    cfg["outputControl"]["log"]["interval"] = 10**9
    return cfg


def centreline(lb):
    """Radial profile of the wall-parallel velocity at the mid-z row."""
    v = np.array(lb.v.to_numpy(), dtype=np.float64)
    return v[:, v.shape[1] // 2, 1]


def probe(fz, steps):
    print(f"===== fz={fz:g} steps={steps} nu_lu={NU_LU} =====")
    base = None
    for dx in EXACT_DX + MESSY_DX:
        # read the field immediately: the next run_case() re-inits Taichi
        prof = centreline(run_case(case(dx, fz, steps, f"dx{dx:g}"), steps=steps))
        umax = float(np.abs(prof).max())
        if base is None:
            base, ref = prof.copy(), umax
            print(f"  dx={dx:<12.7g} U_max={umax:.7e}  (reference)")
            continue
        d = float(np.abs(prof - base).max())
        print(f"  dx={dx:<12.7g} U_max={umax:.7e}  ratio={umax / ref:.7f}  "
              f"max|Δuz|={d:.3e}  rel={d / ref:.2e}")


if __name__ == "__main__":
    # (fz, steps): both well above the f32 floor; the weak leg is run longer
    # to show the mismatch does not grow with time.
    for fz, steps in ((1e-4, 400), (1e-6, 4000)):
        probe(fz, steps)
