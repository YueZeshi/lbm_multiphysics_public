"""Judge the 3D species CAPACITY-gradient stencil against analytic derivatives.

The mass-fraction constitutive law cancels ``Y * grad(capacity)`` inside the
collision, so the whole "no spurious density-gradient flux" claim rests on how
accurately ``_capacity_gradient`` (``LBM3D/_core.py``) samples ``grad(rho)`` (or
``grad(R)``) at every transport cell — including the cells sitting against a
non-periodic face, where a centered difference has no partner.

Why a probe and not only a test: two failure modes are predicted by reading the
stencil and each needs a DIFFERENT reference number, so the legs print every
candidate and say which one the kernel actually produced.

  * phantom periodic wrap — the 3D stencil wraps out-of-range indices
    UNCONDITIONALLY, so on a closed channel the face cell's "left neighbour" is
    the opposite face.  If the reading matches that reference, the gradient is
    silently assuming a periodicity the case does not have.
  * stencil ORDER at the boundary — the 2D stencil falls back to the three-point
    one-sided form ``(-3 f0 + 4 f1 - f2)/2`` (exact for a quadratic) when one
    side is unusable; the 3D first version dropped it, leaving the two-point
    ``f1 - f0`` (O(dx)).

Oracle: ``rho = rho0 + amp * xhat**2`` with ``xhat = i/(n-1)``.  For a quadratic
BOTH the centered difference and the second-order one-sided form equal the
analytic derivative EXACTLY (no truncation term at all), so the target is
``d rho / d i = 2*amp*i/(n-1)**2`` cell by cell and any stencil defect shows up
as an O(dx) — or O(amp), for the wrap — residual rather than the f32 floor.
A linear ramp is the companion leg: it is exact for every one-sided variant, so
it isolates the wrap from the order.

PRE-REGISTERED PREDICTIONS (written from the stencil source before any run; the
readings below must not be reinterpreted afterwards):
  * ``wall_quadratic`` on the CURRENT 3D stencil (unconditional wrap, two-point
    one-sided) = DEFECT localized at the two face cells with magnitude ~amp/2
    = 5e-2 (the wrap reference), interior cells at the f32 floor.
  * After the fix (face-BC-aware periodicity + 2D's three-point one-sided):
    every cell EXACT, max err < 1e-6, and the interior readings do not move.
  * ``linear_ramp`` = same face-cell defect (~amp/2), interior exact — proving
    the defect is the wrap and not only the stencil order.
  * ``blocked_far``: with i=2 solid, cell i=0 loses its far sample and must
    degrade to the two-point forward difference (4.444e-4 at n=16, amp=0.1);
    cell i=3 (left blocked, right and far free) must read the FORWARD
    three-point form = the analytic derivative 2.667e-3, while the current
    two-point forward gives 3.111e-3.

Legs (positional args, or ``all``):
    interior        periodic box         -> centered exactness baseline
    wall_quadratic  closed walls         -> the discriminating leg (wrap + order)
    linear_ramp     closed walls, linear -> isolates the wrap
    blocked_far     closed walls + solid at i=2 -> far-point fallback
    contrast        face-cell reading vs all three references (diagnosis)

Serial CPU, small grids, no time stepping (the stencil is a start-of-step read).
Run:
    .venv/Scripts/python.exe scripts/experiments/lbm3d_capacity_gradient_stencil.py all
"""

from __future__ import annotations

import copy
import os
import sys

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

from LBM.app import run_case  # noqa: E402
from LBM.config._case_factory import build_case  # noqa: E402
from LBM.config._config_validator import validate_config  # noqa: E402

FACES = ("left", "right", "down", "up", "forward", "back")


def solver(n=16, ny=4, nz=4, faces="wall", form="mass_fraction", diffusion=0.05):
    """3D AB BGK chemistry solver with every face of one type (config path)."""
    cfg = build_case(
        dim=3, nx=n, ny=ny, nz=nz, dx=1.0 / n, dt=1.0 / n**2,
        name="capacity_gradient_probe", chemistry=True, temperature=False,
        viscosity=0.05, bc=dict.fromkeys(FACES, faces),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chemical = cfg["chemicalProperties"]
    template = copy.deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": diffusion}
    chemical["species"] = {k: copy.deepcopy(template) for k in ("N2", "A", "B")}
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = []
    chemical["diffusionForm"] = form
    for entry in cfg["boundaryCondition"].values():
        entry["chemical"] = ({"type": "periodic"} if faces == "periodic"
                             else {"type": "zeroGradient"})
    assert validate_config(cfg, dim=3) == 0, "probe config must be a legal case"
    lb = run_case(cfg, steps=0)
    assert lb.species_diffusion_form == form, "the form must reach the solver"
    return lb


def grad_x(lb, rho_1d, solid_1d=None):
    """Write rho (and optionally solids), run the pre-pass, return grad.x.

    ``_species_capacity_grad`` is derived state produced by the step-opening
    pre-pass kernel, so reading it isolates the STENCIL from the collision, the
    face reconstruction and the flow evolution.  The stencil works in lattice
    units: a difference per lattice step, no ``dx`` division.
    """
    nx, ny, nz = int(lb.nx), int(lb.ny), int(lb.nz)
    rho = np.broadcast_to(rho_1d[:, None, None], (nx, ny, nz)).astype(np.float32)
    lb.rho.from_numpy(rho)
    lb.v.fill(0)
    solid = np.zeros((nx, ny, nz), dtype=np.float32)
    if solid_1d is not None:
        solid[:, 0, 0] = solid_1d
    lb.solid.from_numpy(solid)
    lb.init_kernel()
    lb._prepare_species_transport_step()
    g = lb._species_capacity_grad.to_numpy()[:nx, :ny, :nz]
    column = g[:, 0, 0, 0].astype(np.float64)
    # Activity self-check: a dead pre-pass would leave the field at zero and
    # every "exact" reading below would be an artifact of an untouched buffer.
    assert float(np.abs(column).max()) > 1e-12, "capacity gradient never moved"
    return column


def compare(name, values, target, atol):
    err = np.abs(values - target)
    worst = float(err.max())
    where = int(err.argmax())
    verdict = "EXACT" if worst < atol else "DEFECT"
    print(f"[{name}] max|err| = {worst:.6e} at i={where} "
          f"(tol {atol:.1e}) -> {verdict}")
    return worst, err


def quadratic(n, rho0=1.3, amp=0.1):
    i = np.arange(n, dtype=np.float64)
    return rho0 + amp * (i / (n - 1)) ** 2, 2.0 * amp * i / (n - 1) ** 2


def linear(n, rho0=1.3, amp=0.1):
    i = np.arange(n, dtype=np.float64)
    return rho0 + amp * i / (n - 1), np.full(n, amp / (n - 1))


def leg_interior(n=16):
    lb = solver(n=n, faces="periodic")
    rho, exact = quadratic(n)
    g = grad_x(lb, rho)
    print(f"interior n={n}: periodic box, quadratic rho.  Seam cells legitimately "
          f"wrap a discontinuous field -> judged on 1..{n - 2} only.")
    compare("periodic-interior", g[1:-1], exact[1:-1], atol=1e-6)
    print(f"    seam readings (NO target — a quadratic is not a periodic field, "
          f"so wrapping legitimately sees the jump): i=0 {g[0]:.6e}, "
          f"i={n - 1} {g[-1]:.6e}")


def leg_wall_quadratic(n=16):
    lb = solver(n=n, faces="wall")
    rho, exact = quadratic(n)
    g = grad_x(lb, rho)
    print(f"wall_quadratic n={n}: closed channel, quadratic rho.  Every cell has "
          f"an exact target (centered inside, second-order one-sided at faces).")
    worst, err = compare("wall-quadratic-all", g, exact, atol=1e-6)
    print(f"    face cells: i=0 reading {g[0]:.6e} target {exact[0]:.6e} "
          f"err {err[0]:.6e}; i={n - 1} reading {g[-1]:.6e} target "
          f"{exact[-1]:.6e} err {err[-1]:.6e}")
    print(f"    interior max err = {err[1:-1].max():.6e}; overall = {worst:.6e}")


def leg_linear_ramp(n=16):
    lb = solver(n=n, faces="wall")
    rho, exact = linear(n)
    g = grad_x(lb, rho)
    print(f"linear_ramp n={n}: linear rho is exact for centered AND for both "
          f"one-sided variants -> any residual is the wrap, not the order.")
    compare("linear-all", g, exact, atol=1e-6)


def leg_blocked_far(n=16):
    lb = solver(n=n, faces="wall")
    rho, exact = quadratic(n)
    solid = np.zeros(n)
    solid[2] = 1.0
    g = grad_x(lb, rho, solid_1d=solid)
    print("blocked_far: solid at i=2 removes the far sample behind i=0, and the "
          "LEFT neighbour of i=3.")
    two_point_0 = float(rho[1] - rho[0])
    three_point_0 = float(0.5 * (-3 * rho[0] + 4 * rho[1] - rho[2]))
    print(f"    i=0 reading {g[0]:.6e}; two-point forward {two_point_0:.6e}; "
          f"three-point forward (needs i=2) {three_point_0:.6e}; "
          f"analytic {exact[0]:.6e}")
    assert abs(g[0] - two_point_0) < 1e-6, "i=0 must degrade to two-point forward"
    assert abs(g[0] - three_point_0) > 1e-6, "i=0 must NOT reach across the solid"
    two_point_3 = float(rho[4] - rho[3])
    three_point_3 = float(0.5 * (-3 * rho[3] + 4 * rho[4] - rho[5]))
    print(f"    i=3 reading {g[3]:.6e}; two-point forward {two_point_3:.6e}; "
          f"three-point forward {three_point_3:.6e}; analytic {exact[3]:.6e}")
    # Whichever branch the kernel takes must not use the blocked i=2 at all.
    assert abs(g[3] - two_point_3) < 1e-6 or abs(g[3] - three_point_3) < 1e-6, \
        "i=3 must use only cells 3, 4, 5"


def leg_contrast(n=16):
    lb = solver(n=n, faces="wall")
    rho, exact = quadratic(n)
    g = grad_x(lb, rho)
    print(f"contrast n={n}: which reference does each face cell match?")
    phantom_lo = 0.5 * (rho[1] - rho[n - 1])       # i=0 wrapped: opposite face
    phantom_hi = 0.5 * (rho[0] - rho[n - 2])       # i=n-1 wrapped: opposite face
    cand = {
        "i=0": {"phantom wrapped centered": phantom_lo,
                "two-point one-sided": rho[1] - rho[0],
                "three-point one-sided": 0.5 * (-3 * rho[0] + 4 * rho[1] - rho[2]),
                "analytic": exact[0]},
        f"i={n - 1}": {"phantom wrapped centered": phantom_hi,
                       "two-point one-sided": rho[n - 1] - rho[n - 2],
                       "three-point one-sided": 0.5 * (3 * rho[n - 1]
                                                       - 4 * rho[n - 2]
                                                       + rho[n - 3]),
                       "analytic": exact[n - 1]},
    }
    for label, reading in (("i=0", g[0]), (f"i={n - 1}", g[n - 1])):
        options = cand[label]
        best = min(options, key=lambda k: abs(options[k] - reading))
        spread = max(options.values()) - min(options.values())
        print(f"    {label}: reading {reading:.6e} -> matches '{best}' "
              f"({options[best]:.6e}); candidate spread = {spread:.6e}")
    print("    'phantom wrapped centered' on a closed case uses the value from "
          "the OPPOSITE face — the periodic assumption the pre-fix stencil made.")


LEGS = (leg_interior, leg_wall_quadratic, leg_linear_ramp, leg_blocked_far,
        leg_contrast)


def main(argv):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, advanced_optimization=True)
    want = set(argv) or {"all"}
    if "all" in want:
        selected = LEGS
    else:
        selected = [leg for leg in LEGS if leg.__name__.removeprefix("leg_") in want]
        assert selected, f"unknown leg(s) {argv}; choose from " \
                         f"{[leg.__name__.removeprefix('leg_') for leg in LEGS]}"
    for leg in selected:
        print(f"\n=== {leg.__name__} ===")
        leg()


if __name__ == "__main__":
    main(sys.argv[1:])
