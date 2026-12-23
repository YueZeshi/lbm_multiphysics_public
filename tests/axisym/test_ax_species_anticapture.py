"""ax 物种质量分数形式的**强反捕获契约**：均匀 Y + ∇ρ ⇒ 零物种通量。

WHY THIS FILE EXISTS.  The contract's job is to state what "correct" means for the
mass-fraction flux, and ax had no such gate: `test_ax_species_mass_fraction.py` pins only
(i) setter validation, (ii) the DEGENERATE leg ∇ρ = 0 ⇒ the two forms are bit-identical, and
(iii) a reservoir smoke -- while its own docstring substitutes "aligned 生产腿的稳定性
(`_tmp/axgrid/REPORT.md` Part 5)" for the contract, and that file is gitignored (`.gitignore`
`_tmp/`), so the substitute is not in version control and cannot be re-run.  The 2D/3D
formats DO carry the contract (`tests/scalar/test_mass_fraction_3d.py:186-212` and its 2D
reference), with an absolute floor and a 10x-vs-uncorrected ratio, plus a second-order
refinement leg.  This ports it to ax.

THE PHYSICS.  With rho = rho(x) prescribed and the composition UNIFORM, the mass-fraction
flux is rho*D*grad(Y) = 0 for every species, whatever its D.  The concentration form instead
diffuses grad(C) = grad(rho*Y) = Y*grad(rho) + rho*grad(Y), which is NON-zero on exactly this
state -- the production/thermal density excursion acting as a diffusion driving force.  Two
species with DIFFERENT D are required for teeth: with one D the two forms' errors share a
common mode; the uncorrected drift goes as ~(D_k - <D>)*t*grad^2(rho)*Y
(`tests/scalar/test_mass_fraction_3d.py:190-193`).

TWO LEGS, ONE PER DISCRETISATION CHANNEL.  ax spreads the correction over two channels whose
discretisation differs (`src/LBM/LBM_ax/_step_sources.py`):
  * radial  -> the per-link F_des FV booking, `F_des += d_lu*r_face*Y_face*(rho - rho_nb)`
    (`:1075-1091`, substep twin `:1270-1278`);
  * axial   -> a post-collision cell-local source, `H_collided[q] +=
    (1-0.5*omega)*w5[q]*S_local*(e5[q][1]*grad_rho_z)*r` (`:994-1014`).
A contract leg that varies rho only along z exercises only the second channel and vice versa,
which is why both are here: the repository's own bisect measured the two channels' growth
rates separately (0.149/s F_des-only, 0.247/s z-only, 0.151/s both;
`:293-306`).

THE FIXTURE IS SELF-CHECKED.  Storage convention differs by form (mass_fraction stores Y;
concentration stores the inventory C = rho*Y), so the same PHYSICAL state is written twice,
and the t=0 deviation must read ~0 in both -- that is the "did the instrument read anything"
leg; without it a zero field would pass silently.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

NR, NZ, STEPS = 12, 24, 300
D_A, D_B, D_INERT = 0.05, 0.015, 0.02
Y_A, Y_B = 0.2, 0.1
Y_INERT = 1.0 - Y_A - Y_B


@pytest.fixture(autouse=True)
def _taichi():
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    yield


def _rho_profile(axis: str) -> np.ndarray:
    """rho with a symmetric bump: zero normal gradient on BOTH walls of the varying axis.

    `r` : i is the radial index, axis at i = 0 and wall at i = NR-1 (both slopes vanish).
    `z` : down/up are periodic in this fixture, so a periodic cosine is the consistent field.
    """
    rho = np.full((NR, NZ), 1.3)
    if axis == "r":
        rho += 0.2 * np.cos(np.pi * np.arange(NR)[:, None] / (NR - 1))
    else:
        rho += 0.2 * np.cos(2 * np.pi * np.arange(NZ)[None, :] / NZ)
    return rho


def _solver(form: str, rho: np.ndarray):
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=False, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.solid.fill(0.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_specie("A", False, 28.0)
    s.set_specie("B", False, 44.0)
    s.set_specie("N2", False, 28.0)
    s.set_specie_diff("A", D_A)
    s.set_specie_diff("B", D_B)
    s.set_specie_diff("N2", D_INERT)
    s.set_inert_specie("N2")
    s.set_species_diffusion_form(form)

    # Stamp the PHYSICAL state, then let init_simulation seed the distributions from S
    # (CONTRIBUTING.md "Temperature Init Order (CRITICAL)": S before init_simulation()).
    s.rho.from_numpy(rho.copy())
    for idx, y in ((0, Y_A), (1, Y_B), (2, Y_INERT)):
        stored = (np.full((NR, NZ), y) if form == "mass_fraction" else rho * y)
        s.sp_S[idx].from_numpy(np.ascontiguousarray(stored))
    s.init_simulation()
    s.set_time_lattice(1.0)  # step() re-runs the t=0 IC branch and would wipe the state
    return s


def _y(s, idx: int, form: str) -> np.ndarray:
    """Physical mass fraction Y_k from whatever the form stores."""
    stored = s.sp_S[idx].to_numpy()
    if form == "mass_fraction":
        return stored
    return stored / np.maximum(s.rho.to_numpy(), 1e-30)


def _deviations(axis: str) -> dict:
    rho = _rho_profile(axis)
    out = {}
    for form in ("mass_fraction", "concentration"):
        s = _solver(form, rho)
        at0 = float(np.abs(_y(s, 0, form) - Y_A).max())
        for _ in range(STEPS):
            s.step()
        dev = float(np.abs(_y(s, 0, form) - Y_A).max())
        assert np.isfinite(_y(s, 0, form)).all()
        # the fixture's own "did I read anything" leg: t=0 must already be the uniform state
        assert at0 < 1e-6, (axis, form, at0)
        out[form] = dev
        print(f"UNIFORM_Y_DEV axis={axis} form={form} dev={dev:.6e} t0={at0:.2e}")
    return out


@pytest.mark.parametrize("axis", ["r", "z"])
@pytest.mark.xfail(
    strict=True,
    reason="MEASURED RED 2026-10-09, and it is the whole point of the file: on a clean "
           "fixture (no chemistry, no production, 300 steps, 12x24) uniform Y with a "
           "prescribed density bump drifts by 4.38e-2 (rho along r -> the F_des radial "
           "booking channel alone) and 5.47e-2 (rho along z -> the collision-side local "
           "source channel alone), against a 5e-4 floor -- i.e. ~100x the contract -- while "
           "the UNCORRECTED concentration control drifts LESS (3.56e-2 / 4.62e-2). So the "
           "armed mass-fraction form is not the fix for the concentration form's spurious "
           "rho-driven flux: both of its channels anti-correct. This is the same defect the "
           "line's own bisect recorded as 'same-sign anti-diffusion' with growth rates "
           "0.149/s (F_des only) and 0.247/s (z only) "
           "(tests/docs/experiments/ax_uncapped_of_benchmark_2026-09-28.md:293-306), here "
           "reproduced in 2 minutes without a production leg. The fix needs the derivation "
           "that report already names -- flux form plus discrete Chapman-Enskog for the "
           "fused ax kernel, both channels from one operator -- plus the BC capacity factor "
           "(_step_sources.py:1419 stamps S without rho, where the 2D twin uses "
           "rho[i]*values[face]). Strict xfail on purpose: when the derivation lands, these "
           "legs XPASS and the marker must come off.",
)
def test_uniform_y_with_density_gradient_carries_no_species_flux(axis: str) -> None:
    """Uniform Y + ∇ρ ⇒ the mass-fraction form must not move Y; the control may.

    Bounds are the 2D/3D contract, not tuned here: absolute floor 5e-4 on Y, and the
    corrected form within 1/10 of the uncorrected one.
    """
    dev = _deviations(axis)
    assert dev["mass_fraction"] < 5e-4, (axis, dev)
    assert dev["mass_fraction"] < 0.1 * dev["concentration"], (axis, dev)
