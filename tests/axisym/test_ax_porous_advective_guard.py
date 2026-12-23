"""Regression: the porous advective-stress guard (``_geq`` 1/eps cap + advisory).

Root cause pinned by :
``_geq`` divides the WHOLE second-order group by eps, so the equilibrium momentum
flux carries ``rho*u*u/eps`` — inside a low-porosity body the advective strength
is ``Re_adv = U*L/(eps*nu_lu)``, and the eps jump at its interface goes unstable
above Re_adv ~ 4-5.  That instability survives ``coefDarcy = 0`` (it diverges
FASTEST there), so it is not a Darcy/Brinkman limit; the drag is only a damper
at rate ``beta/2``.

Two things are guaranteed here, and neither changes the physics:

1. ``scale = 1/eps`` is capped at 1e6 — the same cap the legacy ax kernels
   (``_flow.py:1201/1319``) and LBM2D/LBM3D already carry.  It binds only for
   eps < 1e-6, so every validated case (eps >= 0.05) is bit-identical; what it
   removes is the 1/EPS = 1e12 amplification of the second-order equilibrium in
   a near-solid cell that carries a non-zero seeded velocity.
2. The first flow step warns (once) when a DECLARED velocity scale puts the run
   outside the measured window — and stays silent when no scale is decidable
   (a pyrolysis-driven case has none), so it never claims safety.
"""
import logging

import numpy as np
import pytest
import taichi as ti

pytest.importorskip("taichi")

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

MARKER = "AX porous advection window"
LOGGER = "LBM.LBM_ax._io"


def _porous_solver(porosity, shape=(12, 12)):
    """strict-ready ax solver, whole domain porous at `porosity`, no drag/force."""
    nr, nz = shape
    s = LBM2DAxialSolver(
        Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
        isThermal=True, isPoro=True,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_porous_solid(np.ones((s.nr, s.nz), dtype=np.float32),
                       porosity, 400.0, 100.0, 1000.0)
    s.visco = 0.1
    s.rho.fill(1.0)
    s.v.fill(0.0)
    return s


def _seed_and_init_strict(s, seed_u=(4e-3, 1e-3)):
    """Non-zero radial+axial seed => the 1/eps-scaled group is actually live."""
    seed = np.zeros((s.nr, s.nz, 3), dtype=np.float32)
    seed[..., 0], seed[..., 1] = seed_u
    s.v_raw.from_numpy(seed)
    s.flow.init_flow_strict()
    return s


def _advisory_text(s, caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        s._warn_porous_advective_window()
    return " ".join(r.getMessage() for r in caplog.records
                    if MARKER in r.getMessage())


# ── 1. the cap ─────────────────────────────────────────────────────────────

def test_geq_scale_capped_below_one_millionth_porosity():
    """A near-solid cell with a seeded velocity must not see scale = 1/EPS."""
    s = _porous_solver(1e-9)          # f32: solid == 1.0 -> eps floors at EPS
    _seed_and_init_strict(s)
    G = s.G_comp.to_numpy()
    assert np.isfinite(G).all()
    # Uncapped, the (4.5(e.u)^2 - 1.5 u^2)/eps group carries scale 1e12 and
    # |G| lands at ~1e7; with the 1e6 cap it stays at ~1e1.
    assert np.abs(G).max() < 1e4, (
        "the 1/eps cap is not binding — a near-solid cell amplified the "
        f"second-order equilibrium by 1/EPS (max|G| = {np.abs(G).max():.3e})"
    )


def test_geq_cap_equalizes_porosities_below_the_cap():
    """5e-7 and 1e-9 both clamp to scale = 1e6, so their fields must agree.

    Not run at porosity 1e-6: solid is float32, so ``1 - 0.999999`` floors out at
    ~1.2e-6 (just ABOVE the cap) and the two legs would legitimately differ.
    """
    a = _porous_solver(5e-7)
    _seed_and_init_strict(a)
    b = _porous_solver(1e-9)
    _seed_and_init_strict(b)
    np.testing.assert_allclose(
        a.G_comp.to_numpy(), b.G_comp.to_numpy(), rtol=1e-5, atol=1e-6,
    )


def test_geq_cap_inert_at_validated_porosities():
    """eps >= 1e-2 sits two orders below the cap: the raw 1/eps must survive."""
    fine = _porous_solver(0.05)
    _seed_and_init_strict(fine)
    coarser = _porous_solver(0.5)
    _seed_and_init_strict(coarser)
    G1, G2 = fine.G_comp.to_numpy(), coarser.G_comp.to_numpy()
    # scale 20 vs 2 — if the cap bound here the two fields would collapse onto
    # each other, which is exactly the silent-downgrade failure to avoid.
    assert not np.allclose(G1, G2, rtol=1e-4)
    assert np.isfinite(G1).all() and np.isfinite(G2).all()


# ── 2. the advisory ────────────────────────────────────────────────────────

def test_advisory_fires_on_declared_inlet_velocity(caplog):
    s = _porous_solver(0.05)
    s.bc_v = [[0.0, 0.05, 0.0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]   # LU, as declared
    msg = _advisory_text(s, caplog)
    assert MARKER in msg
    assert "coefDarcy" in msg        # the advice must NOT be "retune the drag"


def test_advisory_silent_inside_the_window(caplog):
    s = _porous_solver(0.5)
    s.bc_v = [[0.0, 1e-5, 0.0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert _advisory_text(s, caplog) == ""


def test_advisory_silent_without_a_declared_scale(caplog):
    """Production pyrolysis (all walls, no body force): nothing decidable, quiet."""
    s = _porous_solver(0.4)
    assert _advisory_text(s, caplog) == ""


def test_advisory_uses_darcy_terminal_velocity_for_a_body_force(caplog):
    s = _porous_solver(0.05)
    s.set_poro_Darcy(np.ones((s.nr, s.nz), dtype=np.float32), 5.0)
    s.ext_f[None] = ti.Vector([0.0, 1e-2, 0.0])
    assert MARKER in _advisory_text(s, caplog)


def test_advisory_not_fooled_by_the_darcy_estimate_at_low_drag(caplog):
    """Drag balance |ext_f|/(nu*Dc) is meaningless before the drag dominates.

    At Dc -> 0 that estimate runs to ~1 LU while the real velocity is the
    viscous/Poiseuille balance; the advisory must take the tighter of the two,
    otherwise every creeping body-force case gets a false alarm.  Kept inside
    the calibrated porosity range (eps <= 0.1) so the window itself cannot be
    what silences it.
    """
    s = _porous_solver(0.05)
    s.set_poro_Darcy(np.ones((s.nr, s.nz), dtype=np.float32), 1e-5)
    s.ext_f[None] = ti.Vector([0.0, 1e-6, 0.0])
    # Darcy-only estimate would give Re_adv ~ 1.0/(0.05*0.1)*L >> window;
    # the viscous bound gives ~0.16 and stays silent.
    assert _advisory_text(s, caplog) == ""


def test_silent_outside_the_calibrated_porosity_domain(caplog):
    """The `thin_layer_tube_ax` counterexample: huge Re_adv at eps=0.5 must NOT fire.

    The whole-repo survey (scripts/experiments/ax_re_adv_survey.py) found that
    validated baseline reporting Re_adv = 113..127 at eps=0.5, i.e. Re_adv does
    not separate known-good from the diverging eps=0.05 fixture.  The advisory is
    therefore scoped to eps <= RE_ADV_CALIBRATED_EPS and stays quiet elsewhere —
    silence here is "not calibrated", never "safe".
    """
    s = _porous_solver(0.5)
    s.bc_v = [[0.0, 5.0, 0.0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]   # absurdly large on purpose
    re_adv_check = 5.0 * 6.0 / (0.5 * 0.1)
    assert re_adv_check > s.RE_ADV_WINDOW          # would fire if eps were in range
    assert s.solid.to_numpy().max() == pytest.approx(0.5)
    assert _advisory_text(s, caplog) == ""


def test_advisory_ignores_hard_solid_zones(caplog):
    """`porosity: 0` geometry never collides (solid >= 1) -> nothing to warn about.

    Counting those cells would floor eps at EPS and report a 1e12 amplification
    on validated configs that are simply impermeable solids.
    """
    s = _porous_solver(0.0)                       # solid == 1.0 everywhere
    s.bc_v = [[0.0, 0.05, 0.0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert np.isclose(s.solid.to_numpy().max(), 1.0)
    assert _advisory_text(s, caplog) == ""


def test_advisory_reads_eps_from_the_soft_porous_cells(caplog):
    """Mixed wall (solid=1) + body (eps=0.05): the body sets eps_min and fires."""
    s = _porous_solver(0.05)
    solid = s.solid.to_numpy()
    solid[:, : s.nz // 2] = 1.0                   # half the domain: hard wall
    s.solid.from_numpy(solid.astype(np.float32))
    s.bc_v = [[0.0, 0.05, 0.0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    msg = _advisory_text(s, caplog)
    assert MARKER in msg
    assert "eps_min=5.000e-02" in msg             # not 1e-12 from the wall half


@pytest.mark.slow
def test_advisory_fires_once_per_run(caplog):
    """Step-level: the warning is one-shot, not per-step spam."""
    s = _porous_solver(0.05, shape=(8, 8))
    s.bc_v = [[0.0, 0.05, 0.0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    _seed_and_init_strict(s)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        s.step()
        s.step()
    assert sum(MARKER in r.getMessage() for r in caplog.records) == 1


def test_porous_eq_superficial_flag_reaches_solver():
    """flowProperties.porousEquilibriumSuperficial → set_porous_eq_superficial
    （ superficial 平衡修复的配置管线；NaN 验收 =
    axgrid_superficial 腿，死亡窗 342–381 s 干净穿过）。"""
    import logging

    import yaml as _yaml

    from LBM.config._config_loader import load_flow_properties
    from LBM.LBM_ax import LBM2DAxialSolver

    cfg = _yaml.safe_load("""
basic:
  axisym: true
flowProperties:
  eos: incompressible
  viscosity:
    type: constant
    # MUST be >= OMEGA_BGK_NU_FLOOR (3.3333e-05 LU) since: this leg
    # goes through load_flow_properties -> set_viscosity, and the derived BGK
    # stability bound (tau > 0.5) now REFUSES a below-floor nu instead of
    # silently clamping omega (the old behaviour ran this fixture at 2.2x the
    # requested viscosity).  The value is incidental to what this leg tests --
    # that porousEquilibriumSuperficial reaches the solver -- so it is set to a
    # comfortably valid operating point rather than the previous 1.5e-5.
    value: 1.0e-3
  porousEquilibriumSuperficial: true
""")
    solver = LBM2DAxialSolver(8, 3, 3, dx=1.0, dt=1.0,
                              isChemical=False, isThermal=False)
    log = logging.getLogger("t")
    log.addHandler(logging.NullHandler())
    load_flow_properties(cfg, solver, log)
    assert solver.porous_eq_superficial is True
