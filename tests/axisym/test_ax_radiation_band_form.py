"""``radiationProperties.bandForm``: surface flux vs the P1 volumetric driver.

WHY THE ARM EXISTS
------------------
The border-layer band carries the same ``(a_s, lambda)`` pair in two deposition
forms that are NOT interchangeable on the 879 K Park pellet (measured):

=============================================  ====================================
``surfaceFlux`` (historical, default)          ``q = eps*sigma*(S/V)*(Tamb^4 - T^4)``,
                                               ``S/V = a_s*lambda/dx``; integrated
                                               22 W on ``A_eff = 0.33*4*pi*R^2`` =>
                                               surface 458 K at 50 s
``volumetric`` (new)                           ``q = 4*a_s*sigma*(Tamb^4 - T^4)``, the
                                               P1 driver ``a_s*(G - 4*sigma*T^4)`` with
                                               ``G = 4*sigma*Tamb^4``; ~60 W =>
                                               surface 650-700 K at 50 s
=============================================  ====================================

The experiment sits at 717 K and OpenFOAM's ``heterogeneousP1`` at 805 K, i.e. the
volumetric dose is the one the experiment is on.  The gas/solid exchange is not a
free parameter here: ``Ts - Tf`` stays within 1-15 K at the surface, so the
shortfall really is deposited power (see
````).

WHAT IS PINNED
--------------
1. The default stays ``surfaceFlux`` -- arming the new form is a measurement, not
   a silent change of every archived band leg.
2. The loader contract: ``volumetric`` needs ``deposition: band`` and a positive
   ``a_s``, and an unknown spelling fails loudly by name (AGENTS R16).
3. The two formulas live in the SAME kernel branch pair, so a future edit cannot
   quietly drop one of them and keep the flag doing nothing.
4. The arithmetic of the 2.67x: it is ``4 / (lambda/dx)``, so it is a statement
   about the band resolution, not a fitted constant -- the leg recomputes both
   powers from ``(a_s, lambda, dx, R, T)`` and checks the ratio.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/LBM/LBM_ax/_step_sources.py"
SHARED_IO = ROOT / "src/LBM/common/_shared_io.py"
CORE = ROOT / "src/LBM/LBM_ax/_core.py"
APP = ROOT / "src/LBM/app.py"
LEG_DIR = ROOT / "benchmarks/park3_ax/radform_879_2026-10-24"

SIGMA = 5.67e-8
A_S = 180.0        # 1/m, OpenFOAM borderAs
LAMBDA = 1.5e-3    # m,   OpenFOAM borderL
DX = 1.0e-3        # m,   production axial dx
R_PELLET = 0.0127  # m,   Park 2010 pellet radius
T_AMB = 879.0
T_S = 305.0


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ── 1. the physics arithmetic ─────────────────────────────────────────────

def test_the_volumetric_form_is_four_over_the_band_thickness_in_cells():
    """LEGACY book (``bandEnergyBook: zukEq22``): ``q_vol/q_surf == 4/(lambda/dx)``.

    In the legacy book surfaceFlux deposits ``sigma*(S/V)*dT4`` with
    ``S/V = a_s*lambda/dx``; volumetric deposits ``4*a_s*sigma*dT4``.  Their
    ratio is a geometric statement about the band resolution -- if someone
    changes lambda or dx the power ratio changes with it, which is why this leg
    computes it instead of hard-coding 2.67 in a comment.  Since the
    DEFAULT book is ``physical`` (fixed integrated power G*A); this arithmetic
    still describes the opt-in legacy arm, which is what archived legs used.
    """
    dT4 = T_AMB ** 4 - T_S ** 4
    q_surf = SIGMA * (A_S * LAMBDA / DX) * dT4
    q_vol = 4.0 * A_S * SIGMA * dT4
    ratio = q_vol / q_surf
    assert ratio == pytest.approx(4.0 / (LAMBDA / DX), rel=1e-12)
    assert ratio == pytest.approx(2.6666667, rel=1e-6)


def test_the_deposited_power_brackets_the_experiment():
    """LEGACY book: ~22 W (surface flux) vs ~59 W (volumetric) on the same band.

    Both arms are integrated over the SAME solid volume of the border band, so
    the ratio is the pure per-cell factor.  ``V_eff`` is the solid volume the
    band occupies, back-solved from the measured 22.4 W of the shipped
    ``ax_rad_bench_879.py`` reading (``A_eff = 0.33*4*pi*R^2``): it is a
    fixture constant here, not a free parameter.

    The default ``physical`` book replaces both arms by ONE dose,
    ``G*A*sigma*dT4`` with ``G = 1-exp(-a_s*lambda) = 0.2366`` — on the same
    pellet that is ``0.2366*4*pi*R^2*sigma*dT4``, i.e. the OpenFOAM border
    model (``1-exp(-0.27) = 0.237``) and NOT 22 W or 59 W.
    """
    dT4 = T_AMB ** 4 - T_S ** 4
    sv = A_S * LAMBDA / DX                      # 270 1/m, the band's S/V
    v_eff = 2.44e-6                             # m^3, band solid volume (measured)
    p_surf = SIGMA * sv * dT4 * v_eff
    p_vol = 4.0 * A_S * SIGMA * dT4 * v_eff
    assert p_surf == pytest.approx(22.0, rel=0.1), p_surf
    assert p_vol == pytest.approx(58.7, rel=0.1), p_vol
    assert p_vol / p_surf == pytest.approx(4.0 * DX / LAMBDA, rel=1e-12)


# ── 2. the two formulas live in one branch pair ────────────────────────────

def test_the_volumetric_branch_sits_before_the_surface_flux_branch():
    """One kernel, one ``ti.static`` switch, both formulas kept side by side."""
    text = _read(SRC)
    switch = "if ti.static(self.LBM._p_rad_volumetric):"
    assert text.count(switch) == 1, "the bandForm switch must be a single site"
    head = text.index(switch)
    vol = text.index("* self.LBM.TS_rad_abs_coeff[None]", head)
    surf = text.index("* self.LBM.TS_radiation_surface[i, j]", head)
    assert head < vol < surf, "the volumetric arm must precede the else branch"
    vol_arm = text[head:surf]          # the volumetric half only
    assert "4.0" in vol_arm
    assert vol_arm.count("quartic_exchange(TS_phys, Tamb)") == 1


def test_both_radiation_forms_share_the_quartic_driver():
    """Exactly two uses of the driver: one per form, in the same block."""
    text = _read(SRC)
    assert text.count("quartic_exchange(TS_phys, Tamb)") == 2


# ── 3. the loader contract (R16 loud failure) ─────────────────────────────

@pytest.mark.parametrize("bad", ["Volumetric", "surface", "p1", 1, ""])
def test_an_unknown_band_form_is_named(bad):
    import logging

    from LBM.app import _resolve_radiation_deposition

    log = logging.getLogger("test")
    cfg = {"deposition": "band", "bandForm": bad,
           "bandThickness": LAMBDA, "bandAbsorption": A_S}
    with pytest.raises(ValueError) as exc:
        _resolve_radiation_deposition(cfg, log)
    msg = str(exc.value)
    assert "bandForm" in msg and "surfaceFlux | volumetric" in msg


def test_volumetric_without_a_band_is_rejected():
    import logging

    from LBM.app import _resolve_radiation_deposition

    log = logging.getLogger("test")
    with pytest.raises(ValueError) as exc:
        _resolve_radiation_deposition({"bandForm": "volumetric"}, log)
    msg = str(exc.value)
    assert "deposition: band" in msg and "bandForm" in msg


def test_explicit_surface_flux_is_accepted_and_needs_no_band():
    import logging

    from LBM.app import _resolve_radiation_deposition

    log = logging.getLogger("test")
    _resolve_radiation_deposition({"bandForm": "surfaceFlux"}, log)


def test_the_shared_io_setter_rejects_a_bad_form_and_a_non_positive_as():
    from LBM.common._shared_io import SharedIOMixin

    dummy = SharedIOMixin.__new__(SharedIOMixin)  # no fields: format-agnostic checks
    with pytest.raises(ValueError) as exc:
        dummy.set_radiation_band_form("volumetric!", 180.0)
    assert "unknown form" in str(exc.value)
    with pytest.raises(ValueError) as exc:
        dummy.set_radiation_band_form("volumetric", 0.0)
    assert "absorption_coeff > 0" in str(exc.value)
    # a format without the axial band field must fail loudly instead of no-op
    with pytest.raises(NotImplementedError):
        dummy.set_radiation_band_form("volumetric", 180.0)


# ── 4. default inertness and corpus scope ────────────────────────────────

def test_the_default_is_the_historical_surface_flux_arm():
    core = _read(CORE)
    assert re.search(r"self\._p_rad_volumetric\s*=\s*False", core)
    assert re.search(r"self\.TS_rad_abs_coeff\s*=\s*ti\.field\(float, shape=\(\)\)", core)


def test_only_the_radform_legs_declare_the_new_key():
    """The key must not leak into the frozen baseline families."""
    hits = []
    for p in list((ROOT / "configs").rglob("*.yaml")) + list((ROOT / "benchmarks").rglob("*.yaml")):
        text = _read(p).lower()
        if "bandform:" in text:
            hits.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    assert hits, "NO TEETH: the corpus scan found no bandForm at all"
    allowed = {
        "benchmarks/park3_ax/radform_879_2026-10-24/ax_T879_radform_vol.yaml",
        # 2026-10-30 ladder diagnostic: the volumetric arm measured against the
        # OF anchor (te50 = 35.6 s vs OF 98.7 s — it OVER-absorbs by ~1.5x and
        # concentrates the whole dose in the ~98 shell cells).  Kept as evidence
        # for the report, not as a production leg.
        "configs/park3_ax3r_2026-10-29/T879_rad_volumetric.yaml",
    }
    assert set(hits) == allowed, f"unexpected bandForm legs: {sorted(set(hits) - allowed)}"
