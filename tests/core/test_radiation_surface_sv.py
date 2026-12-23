"""test_radiation_surface_sv.py — radiation S/V decoupled from heat-exchange surface.

app.py::_load_radiation_props (c03728bf): ``radiationProperties.surfaceSV``
overrides the solid's ``exchangeSurface`` for the radiation term only, so the
Zuk (OF) split — strong convective exchange (Sigma_conv) + weak surface-layer
radiation (ab=180) — is expressible without the shared-knob trade-off
( §10/§11.2).

Pure stub-level tests (no Taichi fields, no JIT): only the volumetricSV
default path of the loader is exercised.
"""

import logging

import numpy as np
import pytest

from LBM.app import _load_radiation_props


@pytest.fixture
def logger():
    return logging.getLogger("test_radiation_surface_sv")


class _RecordingLb:
    """Stub solver recording set_radiation_surface calls."""

    dx = 1.0  # only read by the border-layer branch

    def __init__(self):
        self.calls = []

    def set_radiation_surface(self, mask, sv, emis, *args):
        self.calls.append((np.array(mask, copy=True), sv, float(emis), args))


def _args(solid, config, logger):
    s = np.ones((2, 2, 2))
    return dict(
        solid=solid,
        lb=_RecordingLb(),
        config=config,
        logger=logger,
        s=s,
        border=np.zeros_like(s),
        dist=1.0,
        emis=0.6,
    )


class TestSurfaceSvDecoupling:
    """radiationProperties.surfaceSV overrides solid exchangeSurface (radiation only)."""

    def test_explicit_surface_sv_wins(self, logger):
        kwargs = _args(
            {"exchangeSurface": 100},
            {"radiationProperties": {"type": "mean_temp", "surfaceSV": 13}},
            logger,
        )
        _load_radiation_props(**kwargs)
        assert kwargs["lb"].calls[0][1] == 13.0

    def test_fallback_to_exchange_surface(self, logger):
        kwargs = _args(
            {"exchangeSurface": 100},
            {"radiationProperties": {"type": "mean_temp"}},
            logger,
        )
        _load_radiation_props(**kwargs)
        assert kwargs["lb"].calls[0][1] == 100.0

    def test_inherited_zero_warns(self, logger, caplog):
        """exchangeSurface=0 must not kill the radiation source in silence."""
        kwargs = _args(
            {"exchangeSurface": 0},
            {"radiationProperties": {"type": "mean_temp"}},
            logger,
        )
        with caplog.at_level(logging.WARNING):
            _load_radiation_props(**kwargs)
        assert kwargs["lb"].calls[0][1] == 0.0
        assert "radiation source is identically 0" in caplog.text

    def test_explicit_zero_does_not_warn(self, logger, caplog):
        kwargs = _args(
            {"exchangeSurface": 100},
            {"radiationProperties": {"type": "mean_temp", "surfaceSV": 0}},
            logger,
        )
        with caplog.at_level(logging.WARNING):
            _load_radiation_props(**kwargs)
        assert kwargs["lb"].calls[0][1] == 0.0
        assert "radiation source is identically 0" not in caplog.text

    def test_default_when_neither_set(self, logger):
        kwargs = _args({}, {}, logger)
        _load_radiation_props(**kwargs)
        assert kwargs["lb"].calls[0][1] == 1.0

    def test_mask_and_emissivity_forwarded(self, logger):
        kwargs = _args({"exchangeSurface": 100}, {"radiationProperties": {"surfaceSV": 13}}, logger)
        _load_radiation_props(**kwargs)
        mask, sv, emis, extra = kwargs["lb"].calls[0]
        assert np.array_equal(mask, np.ones((2, 2, 2)))
        assert emis == 0.6
        assert extra == ()

    def test_absorption_path_keeps_surface_sv(self, logger):
        kwargs = _args(
            {"exchangeSurface": 100},
            {"radiationProperties": {"surfaceSV": 13, "absorptionCoeff": 180}},
            logger,
        )
        _load_radiation_props(**kwargs)
        mask, sv, emis, extra = kwargs["lb"].calls[0]
        assert sv == 13.0
        assert extra == (180.0, 1.0)


class TestSilentRadiationOffAdvisory:
    """台账 A4：`exchangeSurface` 兼作辐射 S/V 缺省值 ⇒ 归零换热会**连带关掉辐射**。

    该组合已有显式 warning（`_load_radiation_props`，763a78be），本类把它钉成契约：
    只有「缺省回退」这一种情形报警；写 `surfaceSV: 0` 是显式退出，不该刷屏。
    """

    def test_absent_surface_sv_with_zero_exchange_surface_warns(self, logger, caplog):
        kwargs = _args({"exchangeSurface": 0}, {"radiationProperties": {}}, logger)
        with caplog.at_level(logging.WARNING):
            _load_radiation_props(**kwargs)
        assert kwargs["lb"].calls[0][1] == 0.0  # 辐射源确实恒 0
        assert any("surfaceSV absent" in r.message and "identically 0" in r.message
                   for r in caplog.records), "静默降级口未报警"

    def test_explicit_zero_surface_sv_stays_silent(self, logger, caplog):
        kwargs = _args(
            {"exchangeSurface": 0}, {"radiationProperties": {"surfaceSV": 0}}, logger,
        )
        with caplog.at_level(logging.WARNING):
            _load_radiation_props(**kwargs)
        assert not any("identically 0" in r.message for r in caplog.records)


class TestFluidExchangeSurfaceCapability:
    """fluidExchangeSurface 仅 2D 内核消费（能力探针 = _split_macro_temperature）。

    非 2D 求解器：跳过写入 + 警告（不静默失效，H8）；2D 求解器：写入流体补集。
    """

    def test_skipped_with_warning_on_non_2d(self, logger, caplog):
        kwargs = _args(
            {"exchangeSurface": 100},
            {"radiationProperties": {"fluidExchangeSurface": 50}},
            logger,
        )
        with caplog.at_level(logging.WARNING):
            _load_radiation_props(**kwargs)
        assert len(kwargs["lb"].calls) == 1  # 仅固体写入，流体补集跳过
        assert any("fluidExchangeSurface" in r.message and "ignored" in r.message
                   for r in caplog.records)

    def test_written_on_2d(self, logger):
        class _Lb2D(_RecordingLb):
            def _split_macro_temperature(self, i):  # 能力探针命中
                raise AssertionError("probe only")

        kwargs = _args(
            {"exchangeSurface": 100},
            {"radiationProperties": {"fluidExchangeSurface": 50}},
            logger,
        )
        kwargs["lb"] = _Lb2D()
        _load_radiation_props(**kwargs)
        assert len(kwargs["lb"].calls) == 2
        fluid_mask, fluid_sv, _, _ = kwargs["lb"].calls[1]
        assert fluid_sv == 50.0
        # 流体补集 = 1 - 固体 mask
        assert np.array_equal(fluid_mask, np.zeros((2, 2, 2)))


class TestSurfaceSvValidation:
    def test_negative_surface_sv_raises(self, logger):
        kwargs = _args(
            {"exchangeSurface": 100},
            {"radiationProperties": {"surfaceSV": -1}},
            logger,
        )
        with pytest.raises(ValueError, match="surfaceSV must be >= 0"):
            _load_radiation_props(**kwargs)


class TestSurfaceAreaModeAuto:
    """默认解析：显式配置 > PLIC strict > 单球 analyticSphere > volumetric+警告。 起默认改为表面辐射（只作用于表面格点）——S/V 作用于全部
    多孔格的体积辐射（基线 7.5× 过强、te 偏快 36% 的根因）降为回退路径。
    """

    def _geo(self, plic=True):
        metrics = {"interface_area": np.zeros((2, 2, 2))} if plic else {"mesh_volume_m3": 1.0}
        return {"z1": (np.ones((2, 2, 2)), None, None, metrics)}

    def _resolve(self, solid, config, geo_dict, logger):
        from LBM.app import _resolve_surface_area_mode

        return _resolve_surface_area_mode(solid, config, geo_dict, logger)

    def test_explicit_mode_wins(self, logger):
        for mode in ("volumetricSV", "strictGeometry", "analyticSphere"):
            solid = {"zone": "z1", "radiationSurfaceAreaMode": mode}
            assert self._resolve(solid, {}, self._geo(True), logger) == mode

    def test_plic_zones_auto_strict(self, logger, caplog):
        with caplog.at_level(logging.INFO):
            mode = self._resolve({"zone": "z1"}, {}, self._geo(True), logger)
        assert mode == "strictGeometry"
        assert any("strictGeometry" in r.message for r in caplog.records)

    def test_single_sphere_auto_analytic(self, logger):
        config = {"geometry": {"ball": {"type": "sphere", "center": [0.02, 0.02, 0.017],
                                        "radius": 0.0127}}}
        assert self._resolve({"zone": "ball"}, config, {}, logger) == "analyticSphere"

    def test_multi_sphere_falls_back_with_warning(self, logger, caplog):
        config = {"geometry": {
            "a": {"type": "sphere", "radius": 0.001},
            "b": {"type": "sphere", "radius": 0.001},
        }}
        with caplog.at_level(logging.WARNING):
            mode = self._resolve({"zone": ["a", "b"]}, config, {}, logger)
        assert mode == "volumetricSV"
        assert any("volumetricSV fallback" in r.message for r in caplog.records)

    def test_no_geometry_falls_back_with_warning(self, logger, caplog):
        with caplog.at_level(logging.WARNING):
            mode = self._resolve({}, {}, None, logger)
        assert mode == "volumetricSV"
        assert any("volumeFraction: true" in r.message for r in caplog.records)

    def test_non_plic_metrics_do_not_trigger_strict(self, logger):
        solid = {"zone": "z1"}
        assert self._resolve(solid, {}, self._geo(plic=False), logger) == "volumetricSV"


class TestAutoStrictIntegration:
    """auto → strictGeometry 全链路：patch 只分布到表面格点，Σ S/V·V = A。"""

    def test_plic_auto_route_sets_surface_sv(self, logger):
        class _Lb3D(_RecordingLb):
            nx = ny = nz = 2
            dx = 1e-3

        patch = np.zeros((2, 2, 2))
        patch[1, 1, 1] = 0.5  # m² cut-cell interface patch in one cell
        geo_dict = {"z1": (np.ones((2, 2, 2)), None, None, {"interface_area": patch})}
        kwargs = _args({"zone": "z1", "type": "poro"}, {}, logger)
        kwargs["lb"] = _Lb3D()
        kwargs["geo_dict"] = geo_dict
        _load_radiation_props(**kwargs)
        mask, sv, _, _ = kwargs["lb"].calls[0]
        assert mask[1, 1, 1] == 1.0
        assert sv[1, 1, 1] == pytest.approx(0.5 / 1e-9)  # A_cell / V_cell
        assert np.count_nonzero(mask) == 1  # 仅表面格点


class TestBorderLayerRadiation:
    """Zuk 2022 Eq.22 边界层辐射沉积（**legacy book**）：S/V = ab,actual·λ/dx。：这条书只有在 ``bandEnergyBook: zukEq22`` 显式选择时才成立。
    它的逐格光深 ``a_s·λ`` 与 dx 无关，但**壳层积分功率 ∝ 1/dx**（等效吸收
    面积 0.405×A @dx=1 mm、0.81×A @0.5 mm），正是网格加密时表面过热的来源；
    默认书已换成 ``physical``（见 TestBorderLayerPhysicalBook）。
    """

    AB = 180.0  # Zuk Table 6: a_s^{b,actual} [m^-1]
    LAMBDA = 1.5e-3  # Zuk Table 6: λ [m]
    LEGACY = {"bandEnergyBook": "zukEq22"}

    def _kwargs(self, s, dist, rad_cfg, logger, dx=5e-4):
        class _Lb(_RecordingLb):
            pass

        _Lb.dx = dx
        return dict(
            solid={"exchangeSurface": 1e5},
            lb=_Lb(),
            config={"radiationProperties": dict(rad_cfg)},
            logger=logger,
            s=s,
            border=np.zeros_like(s),
            dist=dist,
            emis=0.6,
            geo_dict=None,
        )

    def test_shell_selection_and_strength(self, logger):
        # one row of cells at distance 0(fluid)/1/2/3/4/5 from the surface
        dist = np.arange(6, dtype=float).reshape(1, 1, 6)
        s = (dist > 0).astype(float)
        kwargs = self._kwargs(
            s, dist, {"deposition": "band", "bandAbsorption": self.AB,
                      "bandThickness": self.LAMBDA, **self.LEGACY}, logger
        )
        _load_radiation_props(**kwargs)
        mask, sv, emis, extra = kwargs["lb"].calls[0]
        assert emis == 0.6
        assert extra == ()  # surface API, not the exponential absorption path
        # λ/dx = 3 cells → dist 1,2,3 in, 4,5 out, fluid out
        assert np.array_equal(mask, np.array([[[0, 1, 1, 1, 0, 0]]], dtype=float))
        assert np.array_equal(sv, np.where(mask > 0, self.AB * self.LAMBDA / 5e-4, 0.0))
        assert sv[0, 0, 1] == pytest.approx(540.0)

    def test_per_cell_optical_depth_is_grid_independent(self, logger):
        """a^b·dx = ab,actual·λ 与 dx 无关（Eq.22 的自述目的——只是逐格量）。"""
        dist = np.arange(1, 9, dtype=float).reshape(1, 1, 8)
        s = np.ones_like(dist)
        strengths = {}
        for dx in (1e-3, 5e-4, 2.5e-4):
            kwargs = self._kwargs(
                s, dist, {"deposition": "band", "bandAbsorption": self.AB,
                          "bandThickness": self.LAMBDA, **self.LEGACY},
                logger, dx=dx
            )
            _load_radiation_props(**kwargs)
            _, sv, _, _ = kwargs["lb"].calls[0]
            strengths[dx] = sv.ravel()[0] * dx
        assert strengths[1e-3] == pytest.approx(self.AB * self.LAMBDA, rel=1e-12)
        assert strengths[5e-4] == pytest.approx(strengths[1e-3], rel=1e-12)
        assert strengths[2.5e-4] == pytest.approx(strengths[1e-3], rel=1e-12)

    def test_zero_layer_keeps_exponential_path(self, logger):
        dist = np.arange(1, 5, dtype=float).reshape(1, 1, 4)
        s = np.ones_like(dist)
        kwargs = self._kwargs(
            s, dist, {"surfaceAreaMode": "volumetricSV",
                      "absorptionCoeff": self.AB,
                      "absorptionLayerThickness": 0}, logger
        )
        _load_radiation_props(**kwargs)
        mask, sv, emis, extra = kwargs["lb"].calls[0]
        assert np.array_equal(mask, s)
        assert sv == 1e5  # solid exchangeSurface (unused by the absorption path)
        assert emis == 0.6
        assert extra[0] == self.AB
        assert np.array_equal(extra[1], dist)

    def test_requires_absorption_coeff(self, logger):
        dist = np.ones((1, 1, 3))
        kwargs = self._kwargs(
            dist.copy(), dist, {"surfaceAreaMode": "volumetricSV",
                                "absorptionLayerThickness": self.LAMBDA}, logger
        )
        with pytest.raises(ValueError, match="needs absorptionCoeff"):
            _load_radiation_props(**kwargs)

    def test_negative_layer_raises(self, logger):
        dist = np.ones((1, 1, 3))
        kwargs = self._kwargs(
            dist.copy(), dist, {"surfaceAreaMode": "volumetricSV",
                                "absorptionCoeff": self.AB,
                                "absorptionLayerThickness": -1e-3}, logger
        )
        with pytest.raises(ValueError, match="absorptionLayerThickness must be >= 0"):
            _load_radiation_props(**kwargs)

    def test_missing_distance_field_raises(self, logger):
        s = np.ones((1, 1, 3))
        kwargs = self._kwargs(
            s, np.zeros_like(s), {"surfaceAreaMode": "volumetricSV",
                                  "absorptionCoeff": self.AB,
                                  "absorptionLayerThickness": self.LAMBDA}, logger
        )
        with pytest.raises(ValueError, match="selected no solid cell"):
            _load_radiation_props(**kwargs)

    @pytest.mark.parametrize("mode", ["analyticSphere", "strictGeometry"])
    def test_surface_modes_reject_with_actionable_hint(self, logger, mode):
        dist = np.ones((1, 1, 3))
        kwargs = self._kwargs(
            dist.copy(), dist, {"surfaceAreaMode": mode,
                                "absorptionCoeff": self.AB,
                                "absorptionLayerThickness": self.LAMBDA}, logger
        )
        with pytest.raises(ValueError, match="surfaceAreaMode: volumetricSV"):
            _load_radiation_props(**kwargs)


class TestBorderLayerPhysicalBook:
    """Default ``bandEnergyBook: physical`` — grid-independent absorbed power.

    The shell absorbs the fraction ``G = 1 - exp(-a_s*lambda)`` of the blackbody
    exchange over the body's TRUE interface area ``A``:

        P = G * A * sigma * (T_amb^4 - T^4)      [W],

    implemented as ``S/V = G*A/V_shell`` (uniform, ``surfaceFlux``) or a
    Beer-Lambert split of the same total (``volumetric``).  Unlike the legacy
    ``a_s*lambda/dx`` book (whose integrated power scales as 1/dx) this is a
    plain discretisation: refining dx keeps P fixed and only sharpens A.
    """

    AB = 180.0
    LAMBDA = 1.5e-3

    def _run(self, s, dist, logger, dx, band_form=None, book=None):
        class _Lb(_RecordingLb):
            pass

        _Lb.dx = dx
        rad = {
            "deposition": "band",
            "bandAbsorption": self.AB,
            "bandThickness": self.LAMBDA,
        }
        if band_form is not None:
            rad["bandForm"] = band_form
        if book is not None:
            rad["bandEnergyBook"] = book
        kwargs = dict(
            solid={"exchangeSurface": 1e5},
            lb=_Lb(),
            config={"radiationProperties": rad},
            logger=logger,
            s=s,
            border=np.zeros_like(s),
            dist=dist,
            emis=0.6,
            geo_dict=None,
        )
        _load_radiation_props(**kwargs)
        mask, sv, _emis, _extra = kwargs["lb"].calls[0]
        return mask, sv

    @staticmethod
    def _sphere(n, radius_cells):
        """Solid sphere of radius ``radius_cells`` [cells] on an n^3 lattice."""
        idx = np.arange(n, dtype=float) - (n - 1) / 2.0
        x, y, z = np.meshgrid(idx, idx, idx, indexing="ij")
        r = np.sqrt(x * x + y * y + z * z)
        s = (r <= radius_cells).astype(float)
        # depth from the surface in cells: 0.5 for the outermost shell, 1.5 next
        dist = np.where(s > 0, np.maximum(radius_cells - r, 1e-3), 0.0)
        return s, dist

    @staticmethod
    def _staircase_area_3d(mask, dx):
        """Same measurable the loader uses: exposed face area of the mask."""
        m = np.asarray(mask) > 0
        faces = (
            np.count_nonzero(m[:-1, :, :] != m[1:, :, :])
            + np.count_nonzero(m[:, :-1, :] != m[:, 1:, :])
            + np.count_nonzero(m[:, :, :-1] != m[:, :, 1:])
        )
        return dx * dx * float(faces)

    def test_the_shell_integrates_to_the_true_area_times_the_gain(self, logger):
        """Σ_i (S/V)_i V_i == G*A: the per-cell split must not change the total."""
        n, dx, radius_cells = 21, 5e-4, 12
        s, dist = self._sphere(n, radius_cells)
        _mask, sv = self._run(s, dist, logger, dx)
        volume = np.full(s.shape, dx**3)
        a_disc = self._staircase_area_3d(s, dx)
        gain = 1.0 - np.exp(-self.AB * self.LAMBDA)
        assert gain == pytest.approx(0.2366, abs=1e-3)  # 1 - e^{-0.27}
        # the book integrates EXACTLY to G*A(disc)
        assert float(np.sum(sv * volume)) == pytest.approx(gain * a_disc, rel=1e-12)
        # and the discretised area is a plain approximation of the sphere's
        a_true = 4.0 * np.pi * (radius_cells * dx) ** 2
        assert 0.75 < a_disc / a_true < 1.15

    def test_the_absorbed_power_is_grid_independent(self, logger):
        """Refine dx by 2x: Σ sv·V stays put (the legacy book grew as 1/dx)."""
        totals = {}
        radius = 6.0e-3
        for dx in (1e-3, 5e-4):
            n = int(round(5.0 * radius / dx)) | 1  # odd, ~5 radii across
            s, dist = self._sphere(n, radius / dx)
            _mask, sv = self._run(s, dist, logger, dx)
            volume = np.full(s.shape, dx**3)
            totals[dx] = float(np.sum(sv * volume))
        assert totals[1e-3] > 0.0
        # staircase area converges; the physical book keeps the total within a few %
        assert totals[5e-4] == pytest.approx(totals[1e-3], rel=0.06)

    def test_the_two_forms_share_the_same_total(self, logger):
        """bandForm changes WHERE the power lands, never HOW MUCH."""
        n, dx = 21, 5e-4
        s, dist = self._sphere(n, 12)
        volume = np.full(s.shape, dx**3)
        totals = {}
        for form in ("surfaceFlux", "volumetric"):
            _mask, sv = self._run(s, dist, logger, dx, band_form=form)
            totals[form] = float(np.sum(sv * volume))
        assert totals["surfaceFlux"] > 0.0
        assert totals["volumetric"] == pytest.approx(totals["surfaceFlux"], rel=1e-12)

    def test_the_volumetric_form_decays_into_the_band(self, logger):
        """Beer-Lambert: the outermost shell cell carries more than the deepest."""
        n, dx = 21, 5e-4
        s, dist = self._sphere(n, 12)
        _mask, sv = self._run(s, dist, logger, dx, band_form="volumetric")
        shell = (dist > 0) & (dist <= self.LAMBDA / dx + 1e-9)
        assert np.count_nonzero(shell) > 2
        order = np.argsort(dist[shell])
        assert np.all(np.diff(sv[shell][order]) <= 1e-9)

    def test_an_unknown_book_is_refused(self, logger):
        n, dx = 9, 5e-4
        s, dist = self._sphere(n, 3)
        with pytest.raises(ValueError, match="bandEnergyBook"):
            self._run(s, dist, logger, dx, book="not-a-book")

    def test_the_legacy_book_stays_reachable(self, logger):
        """R86: the pre- formula must remain opt-in reproducible."""
        n, dx = 9, 5e-4
        s, dist = self._sphere(n, 3)
        _mask, sv = self._run(s, dist, logger, dx, book="zukEq22")
        shell = sv > 0
        assert np.count_nonzero(shell) > 0
        assert np.allclose(sv[shell], self.AB * self.LAMBDA / dx)



class TestPhysicalBookSolidShare:
    """The physical book shares the band power by SOLID, not by cell volume.

    A PLIC sphere leaves its outermost band cells partially filled (solid can
    be 0.7 % in a cell the band still covers).  A volume-proportional share
    deposits the same power into 1/100 of the mass and drove the 879 K pellet
    skin to 858 K within 20 s (docs: park_macro_tga_scan_ section
    7.11).  The physical book must therefore weight every cell by the solid it
    contains, keeping the total exactly ``G*A``.
    """

    DX = 1.0e-3
    AREA = 1.0e-3
    AB = 180.0
    LAYER = 1.5e-3

    @staticmethod
    def _fields():
        """One-column grid: two shell cells (solid 0.25 / 1.0) + bulk."""
        import numpy as np

        s = np.zeros((6, 1))
        s[0] = 0.25
        s[1] = 1.0
        s[2] = 0.6  # outside the band (dist 2.5 cells > layer)
        dist = np.zeros((6, 1))
        dist[0] = 0.5  # cell units, as the caller passes it
        dist[1] = 1.5
        dist[2] = 2.5
        return s, dist

    def _lb(self):
        class _Lb:
            dx = TestPhysicalBookSolidShare.DX

        return _Lb()

    def test_the_share_is_proportional_to_the_solid_and_the_total_is_kept(self):
        import numpy as np

        from LBM.app import _band_sv_physical

        s, dist = self._fields()
        sv, shell, diag = _band_sv_physical(
            self._lb(),
            s,
            dist,
            self.DX,
            self.AB,
            self.LAYER,
            "surfaceFlux",
            area=self.AREA,
        )
        shell = np.asarray(shell)[:, 0]
        assert shell[0] and shell[1] and not shell[2]
        vols = (self.DX * self.DX) * np.ones_like(s)
        gain = 1.0 - np.exp(-self.AB * self.LAYER)
        total = float(np.sum(sv * vols))
        assert abs(total - gain * self.AREA) <= 1e-12 * gain * self.AREA
        # per-unit-solid strength is uniform over the band
        v0 = float(sv[0, 0]); v1 = float(sv[1, 0])
        s0 = float(s[0, 0]); s1 = float(s[1, 0])
        assert abs(v0 / s0 - v1 / s1) <= 1e-12 * (v1 / s1)
        assert abs(v0 - 0.25 * v1) <= 1e-12 * v1
        assert abs(diag["solid_volume"] - (0.25 + 1.0) * self.DX * self.DX) <= 1e-18
        assert abs(diag["volume"] - 2.0 * self.DX * self.DX) <= 1e-18

    def test_the_volume_weighted_book_would_be_off_by_4x(self):
        import numpy as np

        from LBM.app import _band_sv_physical

        s, dist = self._fields()
        sv, _, diag = _band_sv_physical(
            self._lb(),
            s,
            dist,
            self.DX,
            self.AB,
            self.LAYER,
            "surfaceFlux",
            area=self.AREA,
        )
        gain = 1.0 - np.exp(-self.AB * self.LAYER)
        # the volume book divided by V_shell and gave BOTH cells the same S/V;
        # the solid book divides by V_solid and gives the 1/4-solid cell a 1/4
        # strength, i.e. 4x less power per unit solid than the old book would
        # have landed on it
        old_uniform = gain * self.AREA / diag["volume"]
        new_full = gain * self.AREA / diag["solid_volume"]
        v0 = float(sv[0, 0])
        v1 = float(sv[1, 0])
        assert abs(v1 - new_full) <= 1e-12 * new_full
        assert abs(v0 - 0.25 * v1) <= 1e-12 * v1
        assert old_uniform < v1 <= 2.0 * old_uniform


class TestPhysicalBookAreaShare:
    """The power arrives at the SURFACE, so the band shares it by interface area.

    The solid-weight book (previous class) fixed the mass per cell but pushed
    the deposit 0.5...1.5 mm deep: at 100 s the outer band cells ran ~58 K
    cooler than OpenFOAM's boundary absorption, and with Ea/R = 17800 K that is
    a factor ~30 in the local kinetics (report section 7.13/7.14).  When the
    strict-geometry patches give per-cell areas, those areas now carry the
    share; the solid weight remains the fallback for callers without patches.
    """

    DX = TestPhysicalBookSolidShare.DX
    AB = TestPhysicalBookSolidShare.AB
    LAYER = TestPhysicalBookSolidShare.LAYER
    AREA = TestPhysicalBookSolidShare.AREA

    def _solve(self, areas, band_form="surfaceFlux"):
        import numpy as np

        from LBM.app import _band_sv_physical

        s, dist = TestPhysicalBookSolidShare()._fields()
        sv, shell, diag = _band_sv_physical(
            TestPhysicalBookSolidShare()._lb(),
            s,
            dist,
            self.DX,
            self.AB,
            self.LAYER,
            band_form,
            area=self.AREA,
            area_cells=areas,
        )
        return np.asarray(sv), np.asarray(shell)[:, 0], diag

    def test_the_share_is_proportional_to_the_interface_area(self):
        import numpy as np

        vols = self.DX * self.DX * np.ones((6, 1))
        areas = np.zeros((6, 1))
        areas[0, 0] = 3.0 * self.DX
        areas[1, 0] = 1.0 * self.DX
        sv, shell, diag = self._solve(areas)
        gain = 1.0 - np.exp(-self.AB * self.LAYER)
        assert shell[0] and shell[1] and not shell[2]
        assert diag["share"] == "interface_area"
        # area_sum is the SOLID-WEIGHTED patch area : the absorbed
        # power is proportional to interface area TIMES the solid content of
        # the cell, so the raw patch measure is scaled by s in every cell.
        assert 0.0 < diag["area_sum"] <= 4.0 * self.DX * (1.0 + 1e-18)
        total = float(np.sum(sv * vols))
        assert abs(total - gain * self.AREA) <= 1e-12 * gain * self.AREA
        v0 = float(sv[0, 0])
        v1 = float(sv[1, 0])
        # (fourth band fix): the absorbed power is proportional to
        # interface area TIMES the solid content of the cell (Beer-Lambert on
        # the solid), so a 3:1 area ratio is a 3*s0:s1 power ratio.
        s, _dist = TestPhysicalBookSolidShare()._fields()
        s0 = float(np.clip(s[0, 0], 0.0, 1.0))
        s1 = float(np.clip(s[1, 0], 0.0, 1.0))
        assert abs(v0 * s1 - 3.0 * s0 * v1) <= 1e-12 * max(abs(v0 * s1), 1.0)

    def test_the_area_book_keeps_the_total_in_both_forms(self):
        import numpy as np

        vols = self.DX * self.DX * np.ones((6, 1))
        areas = np.zeros((6, 1))
        areas[0, 0] = 7.0 * self.DX
        areas[1, 0] = 0.5 * self.DX
        gain = 1.0 - np.exp(-self.AB * self.LAYER)
        for form in ("surfaceFlux", "volumetric"):
            sv, _, diag = self._solve(areas, band_form=form)
            assert diag["share"] == "interface_area"
            total = float(np.sum(sv * vols))
            assert abs(total - gain * self.AREA) <= 1e-12 * gain * self.AREA
            # the skin cell (largest area) must be the strongest in both forms
            assert float(sv[0, 0]) > float(sv[1, 0])

    def test_without_areas_the_solid_share_is_the_fallback(self):
        sv, shell, diag = self._solve(None)
        assert shell[0] and shell[1]
        assert diag["share"] == "solid"
        assert abs(float(sv[0, 0]) - 0.25 * float(sv[1, 0])) <= 1e-12 * float(sv[1, 0])

class TestBandBookCoversEveryPlicPatch:
    """Every PLIC patch takes its share, even patches the EDT band misses.

    Regression : the band shell was ``(s > 0) & (0 < dist <= L)``.
    A PLIC cut cell can sit outside that band because the geometry's own
    distance field is 0 for the cells its hard mask calls fluid, so the patch
    area of those cells was silently dropped: on the 879 K park3 pellet only
    34 of 51 cut cells were covered (upper cap 11/26 against 23/25 below),
    sum(sv*V) = 0.76 * G*A and the leeward pole stayed ~390 K colder than the
    windward one (report section 7.24).  The shell must be the union of the
    EDT band and every cell that carries a patch.
    """

    DX = 1.0e-3
    AB = 180.0
    LAYER = 1.5e-3

    @staticmethod
    def _lb():
        class _AxLb:
            dx = TestBandBookCoversEveryPlicPatch.DX
            nr = 5

        lb = _AxLb()
        lb.r_field = np.array([0.5, 1.5, 2.5, 3.5, 4.5]) * lb.dx
        return lb

    def _solve(self, s, dist, areas):
        from LBM.app import _band_sv_physical

        sv, shell, diag = _band_sv_physical(
            self._lb(),
            s,
            dist,
            self.DX,
            self.AB,
            self.LAYER,
            "surfaceFlux",
            area=float(np.sum(areas)),
            area_cells=areas,
        )
        return np.asarray(sv), np.asarray(shell), diag

    @staticmethod
    def _caps(bottom_dist, top_dist):
        """Two mirrored cut-cell rows with equal patches on a 5 x 8 ax lattice."""
        nr, nz = 5, 8
        s = np.zeros((nr, nz))
        dist = np.zeros((nr, nz))
        areas = np.zeros((nr, nz))
        for j in (2, 5):
            s[:, j] = 0.5
            areas[:, j] = 4.0e-3
        s[:, 1] = 0.5  # solid band cell with no patch: must not take a share
        s[:, 6] = 0.5
        areas[:, 1] = 0.0
        areas[:, 6] = 4.0e-3
        dist[:, 2] = bottom_dist
        dist[:, 5] = top_dist
        # j = 6 is outside the EDT band in both variants (mirror of the top cap)
        return s, dist, areas

    def test_a_patch_outside_the_edt_band_still_takes_its_share(self):
        s, dist, areas = self._caps(bottom_dist=1.0, top_dist=0.0)
        sv, shell, diag = self._solve(s, dist, areas)
        vols = 2.0 * np.pi * self._lb().r_field[:, None] * self.DX * self.DX
        gain = 1.0 - np.exp(-self.AB * self.LAYER)
        assert diag["share"] == "interface_area"
        # upper cap (dist == 0) is covered anyway
        assert bool(np.all(shell[:, 5]))
        assert float(np.min(sv[:, 5])) > 0.0
        # the patch-free cell keeps zero share
        assert float(np.max(sv[:, 1])) == 0.0
        # the book integrates exactly to G*A on the PLIC measure
        total = float(np.sum(sv * vols))
        #: the book still hands out exactly gain*area in total; the
        # weights are the SOLID-WEIGHTED patch areas (area x solid fraction).
        book_area = float(diag["area"])
        assert abs(total - gain * book_area) <= 1e-12 * (gain * book_area)
        weighted = float(np.sum(areas * np.clip(s, 0.0, 1.0)))
        assert diag["area_sum"] == pytest.approx(weighted, rel=1e-15)

    def test_missing_top_cap_patch_is_what_broke_the_symmetry(self):
        """With every patch covered the two mirrored rows deliver the same power."""
        s, dist, areas = self._caps(bottom_dist=1.0, top_dist=0.0)
        sv, _shell, _diag = self._solve(s, dist, areas)
        assert np.allclose(sv[:, 2], sv[:, 5], rtol=0.0, atol=0.0)

    def test_the_area_book_reports_the_gain_times_the_measured_area(self):
        s, dist, areas = self._caps(bottom_dist=1.0, top_dist=1.0)
        sv, shell, diag = self._solve(s, dist, areas)
        hats = np.zeros((5, 8), dtype=bool)
        hats[:, 2] = hats[:, 5] = True
        assert bool(np.all(shell[hats]))
        assert diag["gain"] == pytest.approx(1.0 - np.exp(-self.AB * self.LAYER), rel=1e-12)
        assert diag["area"] == pytest.approx(float(np.sum(areas)), rel=1e-15)

class TestBandPowerPerSolid:
    """Fourth band fix : power ~ area x solid, nothing into voids."""

    DX = 1.0e-3
    LAYER = 1.5e-3
    AB = 180.0
    AREA = 4.0 * 3.141592653589793 * (1.27e-2) ** 2

    def _lb(self):
        return TestPhysicalBookSolidShare()._lb()

    def test_a_void_cell_absorbs_nothing_and_the_power_per_solid_is_uniform(self):
        import numpy as np

        from LBM.app import _band_sv_physical

        s = np.zeros((6, 1))
        s[0, 0] = 0.60
        s[1, 0] = 0.20
        s[2, 0] = 0.05
        s[3, 0] = 0.00  # void inside the shell: must not absorb
        dist = np.zeros((6, 1))
        dist[0:4, 0] = 1.0
        areas = np.zeros((6, 1))
        areas[0:4, 0] = 1.0 * self.DX
        sv, shell, diag = _band_sv_physical(
            self._lb(), s, dist, self.DX, self.AB, self.LAYER, "surfaceFlux",
            area=self.AREA, area_cells=areas,
        )
        sv = np.asarray(sv)
        vols = self.DX * self.DX * np.ones((6, 1))
        assert diag["share"] == "interface_area"
        # the void patch cell is covered but receives no power
        assert float(sv[3, 0]) == 0.0
        # power per unit solid is uniform over the cells that do hold solid
        per_solid = [float(sv[i, 0] * vols[i, 0]) / float(s[i, 0]) for i in range(3)]
        assert abs(per_solid[0] - per_solid[1]) <= 1e-12 * per_solid[0]
        assert abs(per_solid[0] - per_solid[2]) <= 1e-12 * per_solid[0]
        # and the book still integrates to G*A
        gain = 1.0 - np.exp(-self.AB * self.LAYER)
        total = float(np.sum(sv * vols))
        assert abs(total - gain * self.AREA) <= 1e-12 * gain * self.AREA

class TestPhysicalBookExposedArea:
    """``P = eps * f * A * sigma * dT^4``: f is GEOMETRY, not a fitted gain.

    ``bandAbsorption/absorptionLayerThickness`` are optics
    (``G = 1-exp(-a_s*lambda)``), ``emissivity`` is the material, and the share
    of the particle that actually sees the furnace is a measured geometric
    fraction: for the Park TGA rig our heat-path note measured
    ``A_rad = 6.718 cm^2 = 0.33 * 4*pi*R^2`` (ax_early_heatpath_
    section 3).  Keeping the three factors separate means no leg has to carry a
    fitted "G".  ``f`` defaults to 1.0, which reproduces the previous book.
    """

    DX = TestPhysicalBookSolidShare.DX
    AB = TestPhysicalBookSolidShare.AB
    LAYER = TestPhysicalBookSolidShare.LAYER
    AREA = TestPhysicalBookSolidShare.AREA

    def _solve(self, fraction):
        from LBM.app import _band_sv_physical

        s, dist = TestPhysicalBookSolidShare()._fields()
        sv, shell, diag = _band_sv_physical(
            TestPhysicalBookSolidShare()._lb(),
            s,
            dist,
            self.DX,
            self.AB,
            self.LAYER,
            "surfaceFlux",
            area=self.AREA,
            area_cells=None,
            area_fraction=fraction,
        )
        return np.asarray(sv), np.asarray(shell)[:, 0], diag

    def test_the_fraction_scales_the_total_and_is_echoed(self):
        vols = self.DX * self.DX * np.ones((6, 1))
        sv1, shell, d1 = self._solve(1.0)
        assert shell.any()
        assert float(np.sum(sv1 * vols)) == pytest.approx(d1["gain"] * self.AREA, rel=1e-9)
        assert d1["area_fraction"] == 1.0
        sv5, _, d5 = self._solve(0.5)
        assert d5["area_fraction"] == 0.5
        assert float(np.sum(sv5 * vols)) == pytest.approx(0.5 * float(np.sum(sv1 * vols)), rel=1e-9)

    def test_a_non_physical_fraction_is_refused(self):
        for bad in (0.0, -0.2, 1.5):
            with pytest.raises(ValueError, match="exposedAreaFraction"):
                self._solve(bad)
