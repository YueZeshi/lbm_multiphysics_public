"""Drop the spurious `1/rho_L` from ax's kinematic-viscosity uses.

WHY (dimensional analysis, and it is not close)
-----------------------------------------------
``set_viscosity`` receives ``flowProperties.viscosity.value`` in **m2/s**
(``SharedIOMixin._checked_constant_viscosity`` says so in its own error text)
and stores ``visco = value * dt / dx**2``.  That factor is the KINEMATIC
conversion and nothing else:

    [m^2/s] * [s] / [m^2] = dimensionless      == nu in units of dx^2/dt

Feed the same number a dynamic viscosity and the product carries kg/m^3 -- a
density, not a viscosity.  So ``visco`` IS the lattice kinematic viscosity
``nu_lu``, and the D2Q9 relaxation is the textbook

    tau = 3 nu_lu + 0.5

``LBM2D._flow.tau`` (line 83) and LBM3D both write exactly that.  ax kernels
wrote ``3 * visco / rho_L``, i.e. they treated a kinematic viscosity as if it
were a dynamic one -- a category error that happens to be invisible at
``rho_L == 1``.

Two independent confirmations, neither of which needs the dimension argument:

1. **ax disagrees with itself.**  ``_sync_mrt_shear_rates`` already builds
   ``tau_col = 3.0 * visco + 0.5`` (no rho) and hands it to the MRT shear rates.
   Same solver, same config: MRT relaxes at 3 nu_lu + 0.5 and BGK at
   3 nu_lu/rho_L + 0.5.
2. **The two formats that were checked against each other** (2D, 3D) agree with
   the no-rho form.

Not touched: ``_step_sources.py:554`` computes the fluid thermal diffusivity
``D = visco / (rho * Pr)`` = nu/Pr.  THAT division by rho is required -- alpha is
kinematic-viscosity over Pr, and Pr already carries the density.  Different
quantity, correct as written.

Usage: python ax_kinematic_viscosity_fix.py [--apply]
"""
import io
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TARGETS = [
    os.path.join(REPO, "src", "LBM", "LBM_ax", "_flow.py"),
    os.path.join(REPO, "src", "LBM", "LBM_ax", "_slbm.py"),
]

# 3.0 * self._mu_lu(<args>) / <density-expr>
RE_MU = re.compile(
    r"(3\.0 \* self\._mu_lu\([^()]*\)) / ti\.max\([^()]*?, EPS\)")
RE_MU_BARE = re.compile(
    r"(3\.0 \* self\._mu_lu\([^()]*\)) / (?:rho_guess|rho1_guess|rho2_guess"
    r"|rho1|rho2|rho)\b")
RE_VISCO = re.compile(
    r"(3\.0 \* lbm\.visco) / ti\.max\([^()]*?, EPS\)")
# the two Darcy-drag reads of the same quantity
RE_DRAG_NU = re.compile(
    r"(nu = self\._mu_lu\(i, j\)) / ti\.max\(rho, EPS\)")
RE_DRAG_BETA = re.compile(
    r"(eps \* self\._mu_lu\(i, j\)) / ti\.max\(rho, EPS\)")

RULES = [
    ("mu over ti.max(.., EPS)", RE_MU),
    ("mu over bare rho", RE_MU_BARE),
    ("lbm.visco over ti.max(.., EPS)", RE_VISCO),
    ("Darcy nu", RE_DRAG_NU),
    ("Darcy beta", RE_DRAG_BETA),
]

# The `rho*_guess` locals existed only to guard the division just removed, so
# they die with it.  They are `EPS` guards on a divisor that no longer exists --
# leaving them would be dead numerics that still look load-bearing.
RE_DEAD_GUESS = re.compile(
    r"^[ \t]*(?:rho_guess|rho1_guess|rho2_guess) = ti\.max\([^\n]*\)\n",
    re.MULTILINE)


def patch(text):
    total = 0
    for label, rx in RULES:
        text, n = rx.subn(r"\1", text)
        total += n
        print(f"  {label:<34} {n}")
    text, n = RE_DEAD_GUESS.subn("", text)
    total += n
    print(f"  {'dead rho*_guess guards':<34} {n}")
    return text, total


def main() -> int:
    apply = "--apply" in sys.argv
    grand = 0
    for path in TARGETS:
        with io.open(path, encoding="utf-8") as fh:
            src = fh.read()
        out, n = patch(src)
        print(f"{os.path.relpath(path, REPO)}: {n} site(s)")
        grand += n
        if n and apply:
            with io.open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(out)
    print(f"TOTAL {grand} site(s){'' if apply else ' (dry run; pass --apply)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
