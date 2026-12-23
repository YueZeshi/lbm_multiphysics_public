"""LBM2D scalar/BC audit — regression tests for the bug sweep.

Branch fix/lbm2d-scalar-bc-audit pins four fixes:

  - B1 (AA/ET/RegAA scalar corner coverage): the AA-family y-face sweeps ran
    ``range(1, nx-1)``, so bottom/top scalar BCs never reached the corner
    columns (i=0, nx-1). AB / NEBB-AA / BOUZIDI-AA always covered them.
    Pre-fix: in x-periodic Dirichlet conduction the AA corner columns sit
    far below the hot-wall Dirichlet value pinned at every interior column.
  - B2 (AA temperature upper clamp): AB macro recovery clamps TF.S/TS.S to
    [0, 1] (753d535); the AA/ET kernel only clipped at 0, and its comment
    claimed AB had no upper clip either. An inflated state stayed > 1 in
    AA while AB pinned it.
    **INVERTED**: the clamp itself was retired (2D Trange linear
    map, then 3D).  B2's original question — "does AA pin like AB?" — is now
    the wrong question: neither mode may pin, and a mode that does is the
    bug.  The leg below now asserts the affine map in BOTH modes, so it still
    guards the original AA/AB divergence, with the correct polarity.
  - B3 (flux_BC dead API): ``set_s_BC_flux`` stored a value no kernel ever
    read (2D/3D/ax) — a configured Neumann flux silently did nothing.
    The setter now warns once (mirrors the convective downgrade warning).
  - B4 (Rosseland blackbody endpoint): ``32σ·dp·T³/(9(1−ε))`` divides by
    zero at ε=1 → inf/nan conductivity (audit F10). ``ti.max(1−ε, 1e-6)``
    keeps it finite; byte-identical for ε ≤ 0.999999.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.util.flag import BC, BC_FLOW, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow]

NX, NY = 30, 20
DX, DT = 1e-3, 1e-5
T_REF, T_SCALE = 300.0, 1000.0


# ── B1: y-face scalar BC must reach the corner columns ───────────────


def _run_conduction(streaming, steps=5000):
    """Dirichlet conduction: hot bottom (800 K), cold top (300 K), x periodic.

    Same recipe as test_lbm2d_scalar_fixes.py S2 — with x periodic the corner
    columns are ordinary periodic points, so the bottom/top Dirichlet stamp
    must cover them (it did in AB, never in AA pre-fix).
    """
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    from LBM.LBM2D import LBM2DSolver

    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT,
        name=f"b1_corner_{streaming.name}",
        isThermal=True, isChemical=False,
        streaming_model=streaming,
    )
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_thermal_diff(3e-3)
    s.set_solid_thermal_diff(3e-3)
    s.TF._D_phys = 3e-3
    s.TS._D_phys = 3e-3
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.TF.set_BC(2, BC.fixedValue)
    s.TF.set_BC(3, BC.fixedValue)
    s.TF.set_BC(0, BC.periodic)
    s.TF.set_BC(1, BC.periodic)
    s.TF.set_s_BC_value(2, 800.0)
    s.TF.set_s_BC_value(3, 300.0)
    s.init_simulation()
    for _ in range(steps):
        s.step()
    return s.TF.S.to_numpy()[..., 0]


class TestScalarCornerCoverage:
    """B1: bottom/top Dirichlet pins the FULL row, corners included."""

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
    def test_corner_columns_hit_dirichlet(self, streaming):
        tf = _run_conduction(streaming)
        for i in (0, NX - 1):
            assert abs(tf[i, 0] - 0.5) < 1e-3, (
                f"{streaming.name}: bottom corner column i={i} at "
                f"{tf[i, 0] * T_SCALE + T_REF:.2f} K, expected the 800 K "
                "Dirichlet pin (y-face scalar BC skipped corners)"
            )
            assert abs(tf[i, NY - 1]) < 1e-3, (
                f"{streaming.name}: top corner column i={i} at "
                f"{tf[i, NY - 1] * T_SCALE + T_REF:.2f} K, expected 300 K"
            )
        # Interior columns keep the exact pin too (pre-existing behaviour).
        assert abs(tf[NX // 2, 0] - 0.5) < 1e-3
        assert abs(tf[NX // 2, NY - 1]) < 1e-3


# ── B2: AA temperature affine map (AB parity) ────────────────────────


def _make_thermal(streaming):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    from LBM.LBM2D import LBM2DSolver

    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT,
        name=f"b2_clamp_{streaming.name}",
        isThermal=True, isChemical=False,
        streaming_model=streaming,
    )
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    for f in range(4):
        s.set_BC(f, BC_FLOW.periodic)
    for f in range(4):
        s.TF.set_BC(f, BC.periodic)
    s.init_simulation()
    return s


class TestAATemperatureUpperClamp:
    """B2: an inflated temperature must stay inflated in AA *and* AB.

    Original contract (753d535): AB pinned the state to S ≤ 1 and AA did
    not — a mode divergence.  The clamp is gone from both (Trange is an
    affine map), so the divergence this gate was born to catch reappears in
    the opposite direction if either mode re-introduces a rail.  Both
    parametrised legs assert the same affine-map property.
    """

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
    def test_inflated_state_is_not_pinned(self, streaming):
        s = _make_thermal(streaming)
        # Inflate Σg to ≈2 (normalized 1300 K+): g_comp ← 2× equilibrium.
        s.TF.S.fill(2.0)
        s.TF.init_g_from_S()
        for _ in range(3):
            s.step()
        tf = s.TF.S.to_numpy()
        assert np.all(np.isfinite(tf))
        assert float(tf.max()) > 1.0 + 1e-5, (
            f"{streaming.name}: TF.S max={float(tf.max()):.4f} <= 1 — the state "
            "field is pinned at the band ceiling. Trange is an affine map, not "
            "a rail; an exothermic overshoot above the declared band is physical."
        )


# ── B3: flux_BC setter must warn about the unimplemented BC ──────────


class TestFluxBCWarning:
    """B3: a configured Neumann flux must not be silent (no kernel reads it)."""

    def test_set_s_bc_flux_warns(self):
        ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
        from LBM.LBM2D import LBM2DSolver

        s = LBM2DSolver(
            X=3 * DX, Y=3 * DX, Z=DX, dx=DX, dt=DT,
            name="b3_flux_warn",
            isThermal=True, isChemical=False,
        )
        s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
        s.set_solid_Trange([T_REF, T_REF + T_SCALE])
        s.init_simulation()
        with pytest.warns(RuntimeWarning, match="flux"):
            s.TF.set_s_BC_flux(0, 100.0)
        # Value stored for future implementation, warning fires once per field.
        assert float(s.TF.flux_BC[0]) == 100.0
        import warnings as _w

        with _w.catch_warnings():
            _w.simplefilter("error")
            s.TF.set_s_BC_flux(1, 200.0)  # no second warning


# ── B4: Rosseland conductivity stays finite at the ε=1 endpoint ──────


class TestRosselandEndpoint:
    """B4: the degenerate Rosseland endpoint must not produce inf/nan conductivity (audit F10). 审计 P1：分母由 emissivity 改床体固体份额 solid（=1−ε_bed），
    退化端点随之翻极性——空床 solid→0（ε_bed→1）时 9·solid=0 除零，地板
    必须兜住。emissivity 不再进分母（表面发射率只服务 SURFACE_UNIFORM 源），
    填 1.0 也不再触发地板（该腿由 test_bed_empty_guarded 在
    test_lbm2d_rosseland.py 中接管）。"""

    def test_conductivity_finite_at_empty_bed(self):
        ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
        from LBM.LBM2D import LBM2DSolver
        from LBM.util.flag import RADIATION_MODEL

        s = LBM2DSolver(
            X=3 * DX, Y=3 * DX, Z=DX, dx=DX, dt=DT,
            name="b4_ross_endpoint",
            isThermal=True, isRadiation=True,
        )
        s.set_solid_Trange([T_REF, T_REF + T_SCALE])
        s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
        s.TS.S.fill(0.5)
        s.TF.S.fill(0.5)
        s.rhos.fill(500.0)
        s.init_simulation()
        s.init_kernel()
        s.solid.fill(0.0)  # 空床端点：1−ε_bed = 0 pre-fix
        s.set_radiation(RADIATION_MODEL.ROSSELAND, 1e-3)
        out = ti.field(float, shape=())

        @ti.kernel
        def probe():
            out[None] = s.TS.conductivity((1, 1, 0))

        probe()
        kappa = float(out[None])
        assert np.isfinite(kappa), f"TS conductivity at solid=0 is {kappa} (inf/nan)"
        # ...and the valid range is untouched (floor is byte-identical): the
        # exact analytic sum cond·shapeFactor + rosseland(solid=0.5).
        # 注意：本腿的 solid=0.5 与审计 P1 前该处 emissivity=0.5 数值相同，
        # 期望值巧合地不变——语义已换（分母读床体固体份额，非表面发射率）。
        s.solid.fill(0.5)
        probe()
        k05 = float(out[None])
        from LBM.util.constant import SIGMA

        k_rad = 32.0 * SIGMA * 1e-3 * 800.0**3 / (9.0 * 0.5)
        assert k05 == pytest.approx(0.2 + k_rad, rel=1e-4)
