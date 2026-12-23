"""LBM2D Rosseland radiative conductivity — 2D port parity.

Rosseland conduction was implemented for LBM3D (``LBM3D/_thermal.py``) and
LBM_ax (``LBM_ax/_core.py`` + ``LBM_ax/_flow.py``) and ported to LBM2D from the
``feat/rosseland-radiation`` branch. These tests pin the ported contract:

- ``set_radiation(RADIATION_MODEL.ROSSELAND, dp)`` arms ``TS.rosseland_model``
  and ``TS.rosseland_particle_dp`` (the 3D/ax API) and no longer trips over a
  missing ``TS.radiation_model`` attribute;
- ``TS.conductivity()`` gains exactly ``32·σ·dp·T³ / (9·(1−ε_bed))`` while armed,
  where ``1−ε_bed`` is the **bed solid fraction** (``LBM.solid``) — NOT the
  surface emissivity. porous-thermal audit P1: the denominator used
  to read ``TS.emissivity`` (wrong quantity; the tell is k_rad→∞ as
  emissivity→1, whereas the Rosseland limit there is a bounded n² absorption
  gain).  The two old legs are flipped, not deleted (R86): solid fraction now
  enters the denominator, and emissivity provably does not;
- the 2D shape-factor correction applies to the molecular part only, so the
  radiative term is additive on top of ``cond · shapeFactor`` — matching the
  unscaled additive term used by the 3D and axial paths;
- the untouched SURFACE_UNIFORM path still behaves as before.

Marked ``slow``: solver construction + probe kernels JIT-compile.
"""

import pytest
import taichi as ti

from LBM.util.constant import SIGMA
from LBM.util.flag import RADIATION_MODEL

DX = 1e-3
DT = 1e-5
T_REF = 300.0
T_SCALE = 1000.0
S_INIT = 0.5
T_PHYS = T_REF + T_SCALE * S_INIT  # 800 K
EMISSIVITY = 0.5
SOLID_FRAC = 0.5  # 床固体份额 1−ε_bed（孔隙率 0.5）
DP = 1e-3
COND_SOLID = 0.2  # common/_thermal_base.py ThermalSolidMixin default
CELL = (1, 1, 0)  # interior cell of the 3x3x1 fixture grid


def _make_solver(name, solid_frac=SOLID_FRAC, emissivity=EMISSIVITY, shape_factor=1.0):
    """Small radiated 2D solver (3x3x1) with a known solid temperature."""
    from LBM.LBM2D import LBM2DSolver

    s = LBM2DSolver(
        X=3 * DX,
        Y=3 * DX,
        Z=DX,
        dx=DX,
        dt=DT,
        name=name,
        isThermal=True,
        isRadiation=True,
    )
    s.set_solid_Trange((T_REF, T_REF + T_SCALE))
    s.set_fluid_Trange((T_REF, T_REF + T_SCALE))
    s.TS.S.fill(S_INIT)
    s.TF.S.fill(S_INIT)
    s.rhos.fill(500.0)
    s.init_simulation()
    s.init_kernel()
    # Bed geometry AFTER init: the Rosseland denominator reads LBM.solid, so the
    # probe must see the parametrized fraction regardless of init internals.
    s.solid.fill(solid_frac)
    s.TS.emissivity.fill(emissivity)
    s.TS.shapeFactor[None] = shape_factor
    return s


def _kappa(s, cell=CELL):
    """Evaluate TS.conductivity() at one cell (kernel -> scalar readback)."""
    out = ti.field(float, shape=())

    @ti.kernel
    def probe():
        out[None] = s.TS.conductivity(cell)

    probe()
    return float(out[None])


def _k_rosseland(solid_frac=SOLID_FRAC, dp=DP, t_phys=T_PHYS):
    """Analytic Rosseland radiative conductivity: 32·σ·dp·T³/(9·(1−ε_bed)).

    ``1−ε_bed`` is the bed solid fraction (``LBM.solid``), the complement of
    porosity — NOT the surface emissivity (audit P1).
    """
    return 32.0 * SIGMA * dp * t_phys**3 / (9.0 * solid_frac)


@pytest.mark.slow
@pytest.mark.scalar
def test_conductivity_unchanged_without_rosseland():
    """Baseline: with the model off, conductivity is cond · shapeFactor."""
    s = _make_solver("ross_off", shape_factor=1.0)
    assert s.TS.rosseland_model is False
    assert _kappa(s) == pytest.approx(COND_SOLID, rel=1e-5)


@pytest.mark.slow
@pytest.mark.scalar
def test_set_radiation_rosseland_arms_model():
    """set_radiation(ROSSELAND, dp) sets the 3D/ax-style switch and dp."""
    s = _make_solver("ross_arm")
    s.set_radiation(RADIATION_MODEL.ROSSELAND, DP)
    assert s.TS.rosseland_model is True
    assert s.TS.rosseland_particle_dp == pytest.approx(DP)
    assert s.TS.radiation_model == RADIATION_MODEL.ROSSELAND


@pytest.mark.slow
@pytest.mark.scalar
def test_rosseland_conductivity_matches_analytic():
    """conductivity() gains exactly the analytic radiative term."""
    s = _make_solver("ross_analytic")
    k_base = _kappa(s)
    s.set_radiation(RADIATION_MODEL.ROSSELAND, DP)
    k_rad = _kappa(s)
    assert k_rad - k_base == pytest.approx(_k_rosseland(), rel=1e-4)
    assert _k_rosseland() > 0.0


@pytest.mark.slow
@pytest.mark.scalar
def test_shape_factor_scales_molecular_part_only():
    """Radiative term is additive on top of cond · shapeFactor."""
    s = _make_solver("ross_shape", shape_factor=0.5)
    k_base = _kappa(s)
    assert k_base == pytest.approx(0.5 * COND_SOLID, rel=1e-5)
    s.set_radiation(RADIATION_MODEL.ROSSELAND, DP)
    assert _kappa(s) == pytest.approx(k_base + _k_rosseland(), rel=1e-4)


@pytest.mark.slow
@pytest.mark.scalar
def test_bed_solid_fraction_enters_denominator():
    """(1−ε_bed) enters as the bed solid fraction: a denser bed gives a
    smaller k_rad (flipped polarity of the old emissivity leg, R86). audit P1: the denominator used to read TS.emissivity, so this
    leg used to assert "higher emissivity → larger k_rad".  The correct
    quantity is the bed solid fraction ``LBM.solid``; a denser bed (larger
    solid fraction) means a larger extinction coefficient β_R and therefore a
    SMALLER radiative conductivity.
    """
    dilute = _make_solver("ross_solid_low", solid_frac=0.1)  # ε_bed = 0.9
    dilute.set_radiation(RADIATION_MODEL.ROSSELAND, DP)
    dense = _make_solver("ross_solid_high", solid_frac=0.9)  # ε_bed = 0.1
    dense.set_radiation(RADIATION_MODEL.ROSSELAND, DP)

    k_dilute = _kappa(dilute)
    k_dense = _kappa(dense)
    assert k_dilute > k_dense
    assert k_dilute == pytest.approx(COND_SOLID + _k_rosseland(solid_frac=0.1), rel=1e-4)
    assert k_dense == pytest.approx(COND_SOLID + _k_rosseland(solid_frac=0.9), rel=1e-4)


@pytest.mark.slow
@pytest.mark.scalar
def test_emissivity_does_not_enter_denominator():
    """Negative control for audit P1: the surface emissivity must NOT move
    k_rad — it only feeds the SURFACE_UNIFORM source.

    Two solvers identical except emissivity (0.1 vs 0.9), same bed solid
    fraction: the radiative conductivity must be bit-comparable.  If a future
    refactor re-feeds emissivity into the Rosseland denominator, this leg
    fails (the old code failed it by construction: 9x spread).
    """
    low = _make_solver("ross_emit_low", emissivity=0.1)
    low.set_radiation(RADIATION_MODEL.ROSSELAND, DP)
    high = _make_solver("ross_emit_high", emissivity=0.9)
    high.set_radiation(RADIATION_MODEL.ROSSELAND, DP)

    k_low = _kappa(low)
    k_high = _kappa(high)
    assert k_high == pytest.approx(k_low, rel=1e-6)
    assert k_low == pytest.approx(COND_SOLID + _k_rosseland(), rel=1e-4)


@pytest.mark.slow
@pytest.mark.scalar
def test_surface_uniform_path_unaffected():
    """The pre-existing SURFACE_UNIFORM path must not be disturbed."""
    s = _make_solver("ross_uniform")
    s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, 900.0)
    assert s.TS.radiation_model == RADIATION_MODEL.SURFACE_UNIFORM
    assert s.TS.Tambient[None] == pytest.approx(900.0)
    assert s.TS.rosseland_model is False
    assert _kappa(s) == pytest.approx(COND_SOLID, rel=1e-5)


@pytest.mark.slow
@pytest.mark.scalar
def test_bed_empty_guarded():
    """F10: an empty bed (solid→0, ε_bed→1) must not divide by zero — the
    ti.max(1−ε, 1e-12) floor.

    必须是 max 形式：f32 + LLVM 重结合会把 `(solid+1e-12)` 之类重排吞掉
    1e-12 得精确 0（ 实测）。物理上 ε_bed→1 是 Rosseland 光学厚
    假设的失效点（空床无散射体），公式发散，地板只防inf/NaN。"""
    import numpy as np

    s = _make_solver("ross_solid_zero", solid_frac=0.0)
    s.set_radiation(RADIATION_MODEL.ROSSELAND, DP)
    k = _kappa(s)
    assert np.isfinite(k)
    assert k == pytest.approx(COND_SOLID + 32.0 * SIGMA * DP * T_PHYS**3 / (9.0 * 1e-12), rel=1e-5)
