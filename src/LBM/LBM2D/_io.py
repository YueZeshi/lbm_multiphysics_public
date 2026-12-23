"""LBM2D input module - solver-side BC / IC / property setters.

Role:
    LBM2DInput: boundary/initial-condition/property setters for the
    2D solver. Shared setters come from SharedIOMixin; the output side
    (VTK/PVD/checkpoint) lives in _io_output.py.
Callers:
    __init__.py (base of the solver class); the config loader and tests
    drive it through the solver instance.

Setters not defined in this class are inherited from SharedIOMixin.
"""
import warnings

import numpy as np

from ..common._shared_io import SharedIOMixin, check_Trange
from ..GEO.STL import StlReader
from ..util.constant import OMEGA_BGK_MAX
from ..util.flag import (
    BC,
    BC_FLOW,
    COLLISION_MODEL,
    PORO_MODEL,
    STREAMING_MODEL,
    TEMPERATURE_PROFILE,
    VISCOSITY_MODEL,
)
from ..util.validation import require_temperature_segments, require_unit_interval
from ._core import LBM2DBase
from ._io_output import LBM2DOutput  # noqa: F401


class LBM2DInput(LBM2DBase, SharedIOMixin):
    """User-facing 2D LBM input/configuration interface.
    """

    def set_vtk_path(self, path) -> None:
        self.exportPath = path
        self.PVD.exportPath = path


    def init_field3(self, field, param1, param2, param3) -> None:
        self.init_field(field, param1, param2, param3)

    def set_heat_exchange_coef(self, coef) -> None:
        """Set solid/fluid heat exchange coefficient distribution."""
        self.init_field(self.TS.exchangeCoef, coef)

    def set_viscosity(self, mu: float) -> None:
        """Set constant viscosity. ``mu`` is physical viscosity (m²/s), auto-converted to lattice units."""
        mu = self._checked_constant_viscosity(mu, "flowProperties.viscosity")
        self.visco[None] = mu * self.dt / self.dx**2
        self.viscosity_model = VISCOSITY_MODEL.CONSTANT
        # Front-end half of the omega clamp: warn early so the user raises DX/DT
        # instead of silently getting a larger effective viscosity (the kernel
        # ti.min stays as last resort).
        omega = 1.0 / (3.0 * self.visco[None] + 0.5)
        if self.collision_model == COLLISION_MODEL.BGK and omega > OMEGA_BGK_MAX:
            warnings.warn(
                f"viscosity {mu:.3e} m²/s gives lattice ω={omega:.2f} > "
                f"OMEGA_BGK_MAX={OMEGA_BGK_MAX}: BGK collision will clamp "
                f"ω to {OMEGA_BGK_MAX} (effective ν differs from the requested value). "
                "Increase DX or DT to bring ω under the cap.",
                RuntimeWarning,
            )
        # Sync MRT shear rates with the new viscosity (MRT momentum injection
        # otherwise keeps the stale init rate). SLBM exempt: init_slbm overrides
        # all rates, so this setup would only warn spuriously.
        if (
            self.collision_model == COLLISION_MODEL.MRT
            and hasattr(self, "setup_mrt_rates")
            and getattr(self, "streaming_model", None) != STREAMING_MODEL.SLBM
        ):
            self.setup_mrt_rates()  # no tau → auto-compute from self.visco

    def set_viscosity_sutherland(self, As: float, Ts: float, dynamic: bool = False) -> None:
        """Enable Sutherland viscosity model with parameters ``As``, ``Ts``.

        ``dynamic`` is the ``flowProperties.viscosity.basis`` book the loader always
        passes.  ``dynamic=False`` (``basis: kinematic``) is the book the 2D kernel
        implements: ``mu = As T^1.5/(T + Ts)`` is read straight into the LU viscosity
        (`viscosity()` converts it with ``dt/dx**2``) -- exactly the historical ax
        kinematic arm.

        ``dynamic=True`` (OpenFOAM sutherlandTransport, As = DYNAMIC mu) records the
        basis on the solver; ``kinetic_viscosity()`` then divides the polynomial by
        the PHYSICAL gas density ``_rho_phys`` (= P0/(R_mix T)) instead of the lattice
        rho. It needs ``flowProperties.gasState``: without it there is no rho_g, and
        ``init_simulation`` refuses the combination loudly rather than reading a
        dynamic mu as a kinematic nu (which is rho_g too large a viscosity).
        """
        self._p_visc_basis_dynamic = bool(dynamic)
        self.sutherland_coef = [As, Ts]
        self.viscosity_model = VISCOSITY_MODEL.SUTHERLAND

    def set_viscosity_mixture(self) -> None:
        self.viscosity_model = VISCOSITY_MODEL.MIXTURE

    def set_guo_velocity_shift(self, flag: bool = True) -> None:
        """Guo 力注入完整权重的墓碑 setter（恒开）。

        完整注入是唯一口径：BGK 用偏移速度 u* = v + F/2 配梯形权重 (1−ω/2)，
        MRT/SLBM 源权重 1.0，单步代数和恰为 F（判据 d⟨u⟩/dt = 1.00000·g）。
        True 为 no-op；False 已移除，传入即抛 ValueError（R21/R86）——历史逃生舱
        用未偏移速度配梯形权重，τ=0.65 时注入缺 77%。
        """
        if not bool(flag):
            raise ValueError(
                "set_guo_velocity_shift(False) was removed: force injection always "
                "uses the full weight (BGK u*=u+F/2, MRT source weight 1.0); "
                "the legacy trapezoid under-injected by 0.23076*g (R21/R86)"
            )

    def set_scalar_trt(self, flag: bool = True, magic_lambda: float = 0.25) -> None:
        """标量（D2Q5）TRT 碰撞开关（默认 False = 跟随流动碰撞模型）。
        """
        self._scalar_mrt5 = bool(flag)
        self._scalar_trt_lambda = float(magic_lambda) if flag else None
        if flag:
            import numpy as _np

            self.M5.from_numpy(
                _np.array(
                    [
                        [1.0, 1.0, 1.0, 1.0, 1.0],  # m0 = sum(g) — conserved (GS v0)
                        [0.0, 1.0, 0.0, -1.0, 0.0],  # m1 = x-flux
                        [0.0, 0.0, 1.0, 0.0, -1.0],  # m2 = y-flux
                        [-4.0 / 0.9, 0.5 / 0.9, 0.5 / 0.9, 0.5 / 0.9, 0.5 / 0.9],
                        # m3 = energy-like (GS w5-orthogonal)
                        [0.0, 1.0, -1.0, 1.0, -1.0],  # m4 = diagonal
                    ],
                    dtype=_np.float32,
                )
            )
            self.invM5.from_numpy(
                _np.array(
                    [
                        [1.0 / 9.0, 0.0, 0.0, -1.0 / 5.0, 0.0],  # g0
                        [2.0 / 9.0, 0.5, 0.0, 1.0 / 20.0, 0.25],  # g1 (east)
                        [2.0 / 9.0, 0.0, 0.5, 1.0 / 20.0, -0.25],  # g2 (north)
                        [2.0 / 9.0, -0.5, 0.0, 1.0 / 20.0, 0.25],  # g3 (west)
                        [2.0 / 9.0, 0.0, -0.5, 1.0 / 20.0, -0.25],  # g4 (south)
                    ],
                    dtype=_np.float32,
                )
            )

    def set_nee_wall_second_order(self, flag: bool = True) -> None:
        """NEE 壁面二阶非平衡外推开关（默认 True，仅 AB 流场 NEE 壁面）。

        True：fneq_wall = 2·fneq₁ − fneq₂（Guo 式；第二格越界或为固体时回退
        一阶），消掉一阶闭合的均匀速度偏移残差。False = 一阶旧行为（逃生舱）。
        MRT 恒一阶：该外推假设 BGK 单松弛，MRT 多模态松弛会在热壁算例上指数
        放大伪电流，故分派处按 ``collision_model == BGK`` 编译期门控。编译期
        分支：必须在 init_kernel() 之前调用。
        门：tests/flow/test_nee_wall_second_order_mrt.py。
        """
        self.nee_wall_second_order = bool(flag)

    def set_nee_regularized_bc(self, flag: bool = True) -> None:
        """NEE 流场边界正则化（stress-based）重建开关（默认 False）。

        ⚠ 打开会破坏无滑移壁面：只重建 3 个入流方向，其余 6 个保留流动后的
        粒子，动量不闭合 ⇒ 壁面 |u| 从机器零退化到 1.76e-3，5 个 Poiseuille
        测试由 pass 变 fail。仅作实验/对照用。
        """
        self._nee_regularized_bc = bool(flag)

    def set_vdw_parameters(self, a: float, b: float) -> None:
        """Set van der Waals parameters (LATTICE UNITS) for eos==VANDERWAALS.

        p(ρ) = ρRT/(1−bρ) − aρ² with isothermal RT = cs² = 1/3 LU. ``b·ρ_max``
        must stay well below 1 (single-phase weakly-compressible only, no
        coexistence/critical point). Pure-Python setup-time call; fields are
        device-side so changing them needs no re-JIT.
        """
        if a < 0.0 or b < 0.0:
            raise ValueError(f"van der Waals parameters must be non-negative, got a={a!r}, b={b!r}")
        if b == 0.0 and a != 0.0:
            # b=0,a>0 仍非理想（缺排斥项）但 1−bρ 无奇点，允许；(0,0) = 关闭。
            pass
        self.vdw_a[None] = float(a)
        self.vdw_b[None] = float(b)

    ## Equation of state
    #: 2D paths carrying porous drag only via the explicit Guo force, one-step map
    #: ``m = 1 - beta`` (beta = eps*nu_lu*coefDarcy_lu) measured by
    #: ``scripts/experiments/lbm2d3d_darcy_one_step_map_probe.py``. Membership is
    #: earned by measurement; SLBM is out (implicit ``u /= 1 + beta``).
    _EXPLICIT_DRAG_STREAMING: frozenset = frozenset(
        {STREAMING_MODEL.AB, STREAMING_MODEL.AA, STREAMING_MODEL.ET}
    )
    _DRAG_REMEDY: str = (
        "2D has an implicit large-Darcy channel: raise the drag onto it "
        "(initialCondition.solid.<zone>.porousModel: darcy-high, or "
        "porousMedia.model: darcy-high; admitted on AB, AA and ET) which is "
        "unconditionally stable at any coefDarcy; otherwise lowering DT, "
        "lowering coefDarcy, or raising the local porosity are the only routes."
    )

    def set_poro_Darcy(self, s: int | float | np.ndarray, coefDarcy: float) -> None:
        """Set Darcy resistance and merge it with existing porous zones.

        The explicit-drag stability advisory is **not** raised here: ``solid`` is
        routinely written after this call and the ``porousMedia.darcy`` config
        path never reaches a setter, so the check lives at the first ``step()``.
        """
        s_arr = np.asarray(s, dtype=np.float32)
        require_unit_interval("porosity distribution", s_arr)
        self.poro_model = PORO_MODEL.DARCY
        target = np.asarray(coefDarcy * self.dx**2 * s_arr, dtype=np.float32)
        merged = np.maximum(self.coefDarcy.to_numpy(), target)
        self.init_field(self.coefDarcy, merged)

    def set_poro_Darcy_high(
        self, s: int | float | np.ndarray, coefDarcy: float
    ) -> None:
        """Set large-Darcy implicit porous resistance (DARCY_HIGH) on 2D AB/AA/ET.

        **显式力禁用、隐式无条件稳定**：阻力全部经 Guo 力通道隐式注入
        （``_flow.py::darcy_force`` 的 DARCY_HIGH 分支，在梯形中点速度
        ``v + F_out/2`` 处取值 ``F_drag = −rate·u*/(1 + rate/2)``，``rate`` =
        ``eps·nu_lu·coefDarcy_lu``）——逐步放大因子 ``(1−rate/2)/(1+rate/2) ≤ 1``，
        任意 coef 稳定；显式 ``−rate·v`` 力不参与（``beta`` 过 2 必爆）。稳态动量闭合
        ``u = F_out/(eps·ν·coef)`` 精确；恢复修正无分支（``ab_macro_flow`` 与 AA/ET 的
        ``_fp_*`` 折返都不再除 ``1+β``），动量移除只走力通道，由构造防双计数（R27）。

        流式准入只有 SLBM 被拒：它没有分布函数力通道（唯一的阻力路线是恢复态整除，
        那条路只承载显式律）。AA/ET 与 AB 走同一个 ``force(i)`` 通道、注入同一份
        全力，隐式档已在 rate = 10（显式档 |1−rate| = 9 必爆的档位）实测闭合到
        ±0.04 %：``scripts/experiments/poro_darcy_high_aa_et_2d_probe.py``。

        算术与 3D ``LBM3D/_io.py::set_poro_Darcy_high`` 同一份（R13）：两处只差
        维度，改动必须同步。3D 仍是 AB-only（AA 的单步双次施力尚未在那里验证）。

        ``s`` = activation mask (0/1, porosity read from ``self.solid`` at runtime);
        ``coefDarcy`` is physical ``[1/m²]`` and may be large (1e4–1e8 LU).
        """
        s_arr = np.asarray(s, dtype=np.float32)
        require_unit_interval("porosity distribution", s_arr)
        if self.streaming_model == STREAMING_MODEL.SLBM:
            # 不静默降级：SLBM 没有分布函数力通道，选中隐式档只会拿到「无阻力」。
            raise NotImplementedError(
                "DARCY_HIGH (set_poro_Darcy_high) needs a Guo force channel; 2D "
                "SLBM has none (its only drag route is the recovery division, "
                "which carries the explicit law). Use AB/AA/ET, or "
                "porousModel: darcy"
            )
        self.poro_model = PORO_MODEL.DARCY_HIGH
        target = np.asarray(coefDarcy * self.dx**2 * s_arr, dtype=np.float32)
        target[self.wall_mask.to_numpy() > 0.0] = 0.0
        merged = np.maximum(self.coefDarcy.to_numpy(), target)
        self.init_field(self.coefDarcy, merged)

    def set_poro_Darcy_Forchheimer(
        self, s: int | float | np.ndarray, coefDarcy: float, coefForchheimer: float
    ) -> None:
        s_arr = np.asarray(s, dtype=np.float32)
        require_unit_interval("porosity distribution", s_arr)
        if self.streaming_model == STREAMING_MODEL.SLBM:
            # 不静默降级（镜像 3D 守卫）：2D SLBM 无力通道，宏观二次根整除已随
            # 单通道化移除 ⇒ 静默零阻力。用 AB/AA/ET。
            raise NotImplementedError(
                "2D SLBM streaming has no Forchheimer drag channel "
                "(the macro quadratic-root division was removed with the "
                "single-channel unification); use AB/AA/ET"
            )
        self.poro_model = PORO_MODEL.DARCYFORCHHEIMER
        darcy = np.asarray(coefDarcy * self.dx**2 * s_arr, dtype=np.float32)
        forchheimer = np.asarray(coefForchheimer * self.dx * s_arr, dtype=np.float32)
        self.init_field(self.coefDarcy, np.maximum(self.coefDarcy.to_numpy(), darcy))
        self.init_field(
            self.coefForchheimer,
            np.maximum(self.coefForchheimer.to_numpy(), forchheimer),
        )

    # Fluid/solid thermal property setters (diffusivity, Prandtl, conductivity,
    # capacity, NASA7/poly/mixture, Trange) live in SharedIOMixin.

    def set_solid_Trange(self, Trange) -> None:
        self.TS.v_ref, self.TS.v_scale = check_Trange(
            Trange, "thermalPropertiesSolid.normalize.Trange"
        )

    def set_solid_shape_factor(self, factor) -> None:
        """Solid: cylinder→sphere conduction correction (1.0 = none).
        """
        self.TS.shapeFactor[None] = float(factor)



    def set_BC(
        self, i: int, bc: BC_FLOW
    ) -> None:  # v and rho can't be fixed together - overconstrain
        """Set flow single boundary type (0:west, 1:east, 2:south, 3:north) and
        auto-configure the matching scalar BC (TF/TS/species): inlet → temperature
        fixed (needs a value) with solid zeroGradient; outlet/wall/symmetric →
        zeroGradient (wall = adiabatic default); periodic → periodic."""
        self.bc[i] = bc
        self._wall_flag[i] = 1 if bc == BC_FLOW.wall else 0
        self._apply_flow_bc_preset(i, bc)
        # Species BC: 2D inlet fixes the concentration of mobile (non-fixed,
        # non-inert) species. Legacy asymmetry: skipped for inlet_flow and in 3D.
        if bc == BC_FLOW.inlet and hasattr(self, "species"):
            for sp in self.species:
                if not sp.fix and not sp.isInert:
                    sp.BC[i] = BC.fixedValue

    def set_BCs(self, BCs) -> None:
        for i in range(4):
            self.set_BC(i, BCs[i])

    def set_T_BC(self, i, bc) -> None:
        """Set fluid temperature single boundary condition type (0:west, 1:east, 2:south, 3:north)."""
        if hasattr(self, "TF") and self.TF is not None:
            self.TF.BC[i] = bc
        if hasattr(self, "TS") and self.TS is not None:
            self.TS.BC[i] = bc

    def set_T_BCs(self, BCs) -> None:
        for i in range(4):
            self.set_T_BC(i, BCs[i])

    def set_T_BC_value(self, i, T) -> None:
        """Set fluid temperature single boundary value (normalized)."""
        if hasattr(self, "TF") and self.TF is not None:
            self.TF.s_BC[i] = T
        if hasattr(self, "TS") and self.TS is not None:
            self.TS.s_BC[i] = T

    def set_T_BCs_value(self, Ts) -> None:
        for i in range(4):
            self.set_T_BC_value(i, Ts[i])

    def set_v_BCs_value(self, vs) -> None:
        for i in range(4):
            self.set_v_BC_value(i, vs[i])

    def set_rho_BCs_value(self, rhos) -> None:
        for i in range(4):
            self.set_rho_BC_value(i, rhos[i])

    def set_flow_BCs_value(self, fs) -> None:
        for i in range(4):
            self.set_flow_BC_value(i, fs[i])


    def set_TS_BCs(self, BCs) -> None:
        self.TS.set_BCs(BCs)

    def set_TF_BCs(self, BCs) -> None:
        self.TF.set_BCs(BCs)

    def set_TF_temperature_profile_segments(self, face: int, segments: list[tuple[float, float]]):
        """Set a multi-segment linear temperature profile on a fluid T boundary.
        """
        require_temperature_segments(segments)
        self.TF_profile[face] = TEMPERATURE_PROFILE.PIECEWISE_LINEAR
        self.TF_bc_seg_count[face] = len(segments)
        for i, (t_end, T) in enumerate(segments):
            self.TF_bc_seg_times[face, i] = t_end
            self.TF_bc_seg_temps[face, i] = T
        self.TF.set_s_BC_value(face, segments[0][1])

    def set_specie_BC(self, name: str, i: int, BC: BC) -> None:
        specie = self.species[self.specieName.index(name)]
        specie.set_BC(i, BC)

    def set_specie_BCs(self, specie, BCs) -> None:
        self.species[self.specieName.index(specie)].set_BCs(BCs)

    def set_species_BCs(self, BCs) -> None:
        for specie in self.species:
            specie.set_BCs(BCs)

    def set_species_BC_value(self, i, vals) -> None:
        """All species: set one face's value uniformly. vals: {name: value} dict or
        a single value applied to all non-FIX species."""
        if isinstance(vals, dict):
            for name, v in vals.items():
                self.species[self.specieName.index(name)].set_s_BC_value(i, v)
        else:
            for sp in self.species:
                if not sp.fix and not sp.isInert:
                    sp.set_s_BC_value(i, vals)

    def set_specie_BC_value(self, name, i, S) -> None:
        specie = self.species[self.specieName.index(name)]
        specie.set_s_BC_value(i, S)

    def set_specie_BCs_value(self, name, Ss) -> None:
        self.species[self.specieName.index(name)].set_s_BCs_value(Ss)

    def set_specie_BC_flux(self, name, i, f) -> None:
        self.species[self.specieName.index(name)].set_s_BC_flux(i, f)

    def set_specie_BCs_flux(self, name, fs) -> None:
        self.species[self.specieName.index(name)].set_s_BCs_flux(fs)

    def load_stl(
        self, stl_path, scale: list = None, translate: list = None, rotate: list = None, **kwargs
    ):
        stlReader = StlReader(self.X, self.Y, self.dx, self.dx, 2, logger=kwargs["logger"])
        return stlReader.voxel_stl(
            stl_path,
            scale,
            translate,
            rotate,
            strict_geometry=kwargs.get("strict_geometry", False),
            geometry_metrics=kwargs.get("geometry_metrics", False),
            axisymmetric=False,
            target_measure=kwargs.get("target_measure"),
            target_area=kwargs.get("target_area"),
        )
        # returns (mesh_array, surface_array, distance_array)
