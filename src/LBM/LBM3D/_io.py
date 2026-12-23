"""LBM3D input module - solver-side BC / IC / property setters.

Role:
    LBM3DInput: boundary/initial-condition/property setters for the 3D solver.
    Shared setters come from SharedIOMixin; the output side (VTK/PVD/checkpoint)
    lives in _io_output.py (re-exported below).
Callers:
    __init__.py (base of the solver class); the config loader and tests drive it
    through the solver instance.
"""

import numpy as np
from ruamel.yaml import YAML

from ..common._shared_io import SharedIOMixin, check_Trange
from ..GEO.STL import StlReader
from ..util import constant
from ..util.flag import (
    BC_FLOW,
    COLLISION_MODEL,
    PORO_MODEL,
    SPECIE_UNIT,
    STREAMING_MODEL,
    TEMPERATURE_PROFILE,
    VISCOSITY_MODEL,
)
from ..util.validation import (
    require_number,
    require_temperature_segments,
    require_unit_interval,
)
from ._core import LBM3DBase
from ._io_output import LBM3DOutput  # noqa: F401


# NOTE: intentionally NOT @ti.data_oriented -- only LBM3DSolver + LBM3DBase carry the
# binding hook (each data-oriented MRO class adds a __getattribute__ hop); see __init__.py.
class LBM3DInput(LBM3DBase, SharedIOMixin):
    """User-facing 3D LBM input/configuration interface.

    Configures output paths, initial fields, physical properties and boundary conditions. Field
    shapes default to ``(nx, ny, nz)``, Fortran-order.
    """

    def set_vtk_path(self, path) -> None:
        """Set VTK export directory (.vts/.pvd files are written there)."""
        self.exportPath = path
        self.PVD.exportPath = path

    # Field initialization (shared via SharedIOMixin: _param_to_ndarray, init_field)

    def init_field3(self, field, param1, param2, param3) -> None:
        """Deprecated, use ``init_field(field, p1, p2, p3)`` instead."""
        self.init_field(field, param1, param2, param3)

    def init_field_comp(self, field_comp, param) -> None:
        """Initialize an SOA component field list (e.g. f_comp, F_comp) with scalar or file.

        Numeric param fills all components; a str is a text file path (one component per column); an
        ndarray must already have the matching 4D shape.
        """
        if isinstance(param, (int, float)):
            for k in range(len(field_comp)):
                self.init_field(field_comp[k], param)
        elif isinstance(param, str):
            in_dat = np.loadtxt(param, dtype=np.float32)
            for k in range(len(field_comp)):
                comp = np.reshape(in_dat[:, k], (self.nx, self.ny, self.nz), order="F")
                field_comp[k].from_numpy(comp)
        elif isinstance(param, np.ndarray):
            for k in range(len(field_comp)):
                field_comp[k].from_numpy(param[..., k])

    # Physical field properties (add_solid / add_rho_solid / set_heat_exchange_surface: SharedIOMixin)
    def set_heat_exchange_coef(self, coef) -> None:
        """Set solid/fluid heat exchange coefficient distribution."""
        self.init_field(self.TS.exchangeCoef, coef)

    def set_guo_velocity_shift(self, flag: bool = True) -> None:
        """墓碑（R16/R86）：Guo 力注入恒用完整式，False 逃生舱已移除（3D）。

        True 为 no-op；False 抛 ValueError。力注入现在无条件用完整权重：BGK 用 u*=u+F/2，
        MRT 用矩空间逐模梯形 (1−s_i/2)；旧梯形少注入 0.23076·g（R21/R86）。
        """
        if not bool(flag):
            raise ValueError(
                "set_guo_velocity_shift(False) was removed: force injection always "
                "uses the full weight (BGK u*=u+F/2, MRT moment-space per-mode trapezoid); "
                "the legacy trapezoid under-injected by 0.23076*g (R21/R86)"
            )

    def set_viscosity(self, niu) -> None:  # set constant viscosity
        """Set constant viscosity model. ``niu`` is **physical** ν [m²/s]: the next line converts it
        to lattice units (`ν_lu = ν·dt/dx²`), so with dx=dt=1 the two coincide -- pass physical ν.
        """
        niu = self._checked_constant_viscosity(niu, "flowProperties.viscosity")
        self.visco[None] = niu * self.dt / self.dx**2  # physical→lattice
        self._visco_host = float(self.visco[None])  # mirror the stored f32/f64 value exactly
        self.viscosity_model = VISCOSITY_MODEL.CONSTANT
        # Keep D3Q19 MRT rates fresh with the new viscosity (LBM2D/LBM_ax parity). Pass explicit tau:
        # the auto-branch of setup_mrt_rates() is skipped once s_mrt_D3Q19[2] != 0.
        if self.collision_model == COLLISION_MODEL.MRT and hasattr(self, "setup_mrt_rates"):
            tau_lu = 3.0 * self.visco[None] + 0.5
            self.setup_mrt_rates(tau=tau_lu)

    def set_viscosity_sutherland(self, As, Ts, dynamic: bool = False) -> None:
        """Enable Sutherland viscosity model with parameters ``As``, ``Ts``.

        ``dynamic`` is the ``flowProperties.viscosity.basis`` book the loader always
        passes (``_config_loader.load_flow_properties``).  ``dynamic=False``
        (``basis: kinematic``) is the book the 3D kernel implements: the polynomial
        ``mu = As T^1.5/(T + Ts)`` is read straight into the LU viscosity
        (`viscosity()` converts it with ``dt/dx**2``), i.e. exactly the historical ax
        kinematic arm.

        ``dynamic=True`` (``basis: dynamic``, OpenFOAM sutherlandTransport where As is
        the DYNAMIC mu [Pa s]) is now implemented instead of rejected: the kernel
        divides by ``_rho_phys(i)`` (``= rho_lat*P0/(R*T)``, the gas-state book), i.e.
        ``nu = mu*R*T/P0``, exactly the conversion `LBM_ax/_flow.py:210-214` performs.
        It requires ``flowProperties.gasState``: the loader validates that once the gas
        state has loaded, and ``init_simulation`` re-checks it for direct-API users.
        Reading the dynamic mu as a kinematic nu would under-predict nu by rho_g
        (2.58x at 879 K) -- that failure mode is why this used to raise.
        """
        As = require_number("set_viscosity_sutherland: As", As, positive=True)
        Ts = require_number("set_viscosity_sutherland: Ts [K]", Ts, positive=True)
        self.sutherland_coef = [float(As), float(Ts)]
        self._p_visc_basis_dynamic = bool(dynamic)
        self.viscosity_model = VISCOSITY_MODEL.SUTHERLAND

    def set_viscosity_mixture(self) -> None:
        """Enable mixture viscosity model (for multi-species cases)."""
        self.viscosity_model = VISCOSITY_MODEL.MIXTURE

    #: Streaming paths whose porous drag was **measured** to be the explicit map ``m = 1 - beta``
    #: (beta = eps*nu_lu*coefDarcy_lu) by `scripts/experiments/lbm2d3d_darcy_one_step_map_probe.py`;
    #: membership is earned by measurement. 3D AA enters with a per-cell exemption: unarmed AA tracks
    #: ``1 - beta`` to 6 decimals, armed AA reads the Pade ``(1 - beta/2)/(1 + beta/2)``.
    _EXPLICIT_DRAG_STREAMING: frozenset = frozenset(
        {STREAMING_MODEL.AB, STREAMING_MODEL.AA}
    )
    _DRAG_REMEDY: str = (
        "3D has an implicit large-Darcy channel: porousMedia.model: darcy-high "
        "(set_poro_Darcy_high) is unconditionally stable on AB -- or lower DT, "
        "lower coefDarcy, or raise the local porosity of that cell."
    )

    def _drag_implicit_arm_mask(self):
        """Cells whose explicit drag is diverted by an implicit recovery division.

        **Nothing is armed any more** (2026-11-26 审计，e-2026-11-26-33): the AA/ET
        恢复态的 `1/(c0 + sqrt(c0²+c1|v|))` 除数已删（那是 SPHERICAL /
        DARCYFORCHHEIMER 的第二份阻力，−44.3 %），而线性 DARCY **从来没有**过
        `v /= 1 + eps*nu*coef/2` 这条分支（`porous_fraction` 只有 `set_geometry_roles`
        一个写者，且不参与任何动量运算）。所以 3D 的每一条显式 lane 都落在实测的
        `1 − beta` 图上，包括 `materialRole: porous` 的那些格 —— 掩膜必须返回 `None`，
        否则会把这些格从稳定性告警里豁免掉。

        `porous_fraction` 保留为几何覆盖率输出（`_io_output`），不再有物理含义。
        """
        return None

    def set_poro_Darcy(self, s, coefDarcy) -> None:  # L-2
        """Set Darcy resistance (explicit drag).

        ``s`` is the activation mask (0=inactive, 1=active); the local porosity is taken from
        ``self.solid`` and applied once at runtime. ``coefDarcy`` is multiplied by ``dx**2`` internally.

        The stability advisory is NOT raised here: ``solid`` is routinely written after this call and
        the ``porousMedia.darcy`` config path fills ``coefDarcy`` without reaching a setter, so the
        check lives at the first ``step()`` (``SharedIOMixin._warn_explicit_drag_stability``). Edge is
        ``beta >= 2`` <=> ``coef_LU >= 2/(eps*nu_lu)`` (measured map: ``_EXPLICIT_DRAG_STREAMING``);
        ``configs/park_macro_3d_688_parkphys.yaml`` sits at ``beta = 360`` and exploded at step 6.
        """
        s_arr = np.asarray(s, dtype=np.float32)
        require_unit_interval("porosity distribution", s_arr)
        if self.streaming_model == STREAMING_MODEL.SLBM:
            # 不静默降级：SLBM 流场步未接入多孔阻力（_slbm.py 无 darcy/poro 分支），实测阻力完全失效
            # （vv_ladder SLBM Darcy u 超理论 200×）。接线前显式拒绝。
            raise NotImplementedError(
                "3D SLBM streaming does not implement porous drag "
                "(set_poro_Darcy / set_poro_Darcy_Forchheimer); use AB or AA"
            )
        self.poro_model = PORO_MODEL.DARCY
        target = np.asarray(coefDarcy * self.dx**2 * s_arr, dtype=np.float32)
        target[self.wall_mask.to_numpy() > 0.0] = 0.0
        self.init_field(self.coefDarcy, np.maximum(self.coefDarcy.to_numpy(), target))

    def set_poro_Darcy_high(self, s, coefDarcy) -> None:  # L-2
        """Set large-Darcy implicit porous resistance (DARCY_HIGH).

        **3D AB 专属、显式力禁用、隐式无条件稳定**：阻力全部经 Guo 力通道隐式注入（``darcy_force``
        的 DARCY_HIGH 分支，梯形中点速度 ``v + F_ext/2`` 处取值），逐步放大因子
        ``(1−rate/2)/(1+rate/2) ≤ 1``，任意 coef 稳定；显式 ``−rate·v`` 力不参与（parkphys coef 6e4
        LU 于 step 6 爆）。稳态动量闭合 ``u = F_ext/(eps·ν·coef)`` 精确；恢复修正无分支：动量移除只
        走力通道，由构造防双计数。``s`` = activation mask, porosity from ``self.solid``; ``coefDarcy`` is
        multiplied by ``dx**2`` and may be very large (1e4--1e8 LU).
        """
        s_arr = np.asarray(s, dtype=np.float32)
        require_unit_interval("porosity distribution", s_arr)
        if self.streaming_model == STREAMING_MODEL.SLBM:
            # 不静默降级：SLBM 未接多孔阻力（_slbm.py 无 darcy/poro 分支），选中会得到零阻力。
            raise NotImplementedError(
                "3D SLBM streaming does not implement porous drag "
                "(set_poro_Darcy_high); use AB"
            )
        if self.streaming_model == STREAMING_MODEL.AA:
            # 不静默降级：DARCY_HIGH 的隐式力分支只在 AB 生产内核验证过；AA 单缓冲 interleaved 读写
            # 下的力注入时序未经验证，显式拒绝。不要在这里许诺「换个写法就稳」：AA 没有任何隐式
            # 通道（2026-11-26 审计删掉了恢复态的除数，`materialRole: porous` 也不再arm 出 Padé 图），
            # AA 上的 DARCY 一律是实测的 1 − beta，β ≥ 2 发散。
            raise NotImplementedError(
                "DARCY_HIGH implicit drag is validated on 3D AB streaming "
                "only. 3D AA has no implicit drag channel on any path "
                "(recovery divisions were removed on 2026-11-26; "
                "materialRole: porous no longer makes AA implicit), so AA "
                "DARCY stays on the explicit 1 - beta map and diverges past "
                "beta = 2. Use AB for DARCY_HIGH, or lower coefDarcy/DT."
            )
        self.poro_model = PORO_MODEL.DARCY_HIGH
        target = np.asarray(coefDarcy * self.dx**2 * s_arr, dtype=np.float32)
        target[self.wall_mask.to_numpy() > 0.0] = 0.0
        self.init_field(self.coefDarcy, np.maximum(self.coefDarcy.to_numpy(), target))

    def set_poro_Darcy_Forchheimer(self, s, coefDarcy, coefForchheimer) -> None:
        """Set Darcy-Forchheimer resistance (linear + quadratic terms)."""
        s_arr = np.asarray(s, dtype=np.float32)
        require_unit_interval("porosity distribution", s_arr)
        if self.streaming_model == STREAMING_MODEL.SLBM:
            raise NotImplementedError(
                "3D SLBM streaming does not implement porous drag "
                "(set_poro_Darcy / set_poro_Darcy_Forchheimer); use AB or AA"
            )
        self.poro_model = PORO_MODEL.DARCYFORCHHEIMER
        darcy = np.asarray(coefDarcy * self.dx**2 * s_arr, dtype=np.float32)
        forchheimer = np.asarray(coefForchheimer * self.dx * s_arr, dtype=np.float32)
        wall = self.wall_mask.to_numpy() > 0.0
        darcy[wall] = 0.0
        forchheimer[wall] = 0.0
        self.init_field(self.coefDarcy, np.maximum(self.coefDarcy.to_numpy(), darcy))
        self.init_field(
            self.coefForchheimer,
            np.maximum(self.coefForchheimer.to_numpy(), forchheimer),
        )

    # (shared via SharedIOMixin) fluid/solid thermal diff, Prandtl, conductivity, capacity
    # (const/poly/NASA7/mixture) and Trange setters

    def set_solid_Trange(self, Trange) -> None:
        """Solid: set reference temperature range ``[T_ref, T_max]`` for normalization."""
        self.TS.v_ref, self.TS.v_scale = check_Trange(
            Trange, "thermalPropertiesSolid.normalize.Trange"
        )


    ## Concentration fields (species density)
    # (shared via SharedIOMixin) add_species(_batch), set_specie(_viscosity, _NASA7, _diff, _enthalpy,
    # _capacity), init_specie; ## reactions: add_reaction
    def set_BC(self, i, bc) -> None:
        """Set flow field single boundary type (3D: 6 faces: x-/x+/y-/y+/z-/z+).
        Automatically configures scalar field BC (TF/TS/species) to match flow physics:
          - inlet: temperature fixed (needs value), solid zeroGradient
          - outlet/wall/symmetric: temperature/solid zeroGradient (adiabatic default); periodic: periodic
        """
        self.bc[i] = bc
        self._face_periodic[i] = 1 if bc == BC_FLOW.periodic else 0
        # Preset lives in SharedIOMixin. Legacy asymmetry: the 3D inlet does not couple species BC (2D does).
        self._apply_flow_bc_preset(i, bc)

    def set_BCs(self, BCs) -> None:
        """Batch set six flow field boundary types."""
        for i in range(6):
            self.set_BC(i, BCs[i])

    def set_v_BCs_value(self, vs) -> None:
        """Batch set velocity boundary values (length should be 6)."""
        for i in range(6):
            self.set_v_BC_value(i, vs[i])

    def set_rho_BCs_value(self, rhos) -> None:
        """Batch set density boundary values (length should be 6)."""
        for i in range(6):
            self.set_rho_BC_value(i, rhos[i])

    def set_flow_BCs_value(self, fs) -> None:
        """Batch set flow boundary values (current implementation only supports first 4 faces)."""
        for i in range(6):
            self.set_flow_BC_value(i, fs[i])



    def set_TS_BCs(self, BCs) -> None:
        """Solid temperature field: batch set six face boundary types."""
        self.TS.set_BCs(BCs)

    def set_TF_BCs(self, BCs) -> None:
        """Fluid temperature field: batch set six face boundary types."""
        self.TF.set_BCs(BCs)


    def set_TF_temperature_profile_segments(self, face: int, segments: list[tuple[float, float]]):
        """Set multi-segment linear temperature profile on a fluid temperature boundary face.

        ``face``: 0=x-, 1=x+, 2=y-, 3=y+, 4=z-, 5=z+. ``segments`` is a list of ``(t_end, T)`` in
        ascending time order; the first segment starts at ``(t=0, T=segments[0][1])``. Example
        ``[(60, 303), (600, 353), (1200, 353), (1800, 773)]``: 0->60s isothermal 303K, 60->600s ramp to
        353K, 600->1200s isothermal 353K, 1200->1800s ramp to 773K.
        """
        require_temperature_segments(segments)
        self.TF_profile[face] = TEMPERATURE_PROFILE.PIECEWISE_LINEAR
        self.TF_bc_seg_count[face] = len(segments)
        for i, (t_end, T) in enumerate(segments):
            self.TF_bc_seg_times[face, i] = t_end
            self.TF_bc_seg_temps[face, i] = T
        self.TF.set_s_BC_value(face, segments[0][1])


    def set_specie_BC(self, specie, i, BC) -> None:
        """Single species: set boundary type."""
        self.species[self.specieName.index(specie)].set_BC(i, BC)

    def set_specie_BCs(self, specie, BCs) -> None:
        """Single species: batch set six-face boundary types."""
        self.species[self.specieName.index(specie)].set_BCs(BCs)

    # (shared via SharedIOMixin) set_species_BC
    def set_species_BCs(self, BCs) -> None:  # define BCs for all species
        """All species: batch set six-face boundary types."""
        for specie in self.species:
            specie.set_BCs(BCs)

    def set_specie_BC_value(self, specie, i, S) -> None:
        """Single species: set boundary value."""
        self.species[self.specieName.index(specie)].set_s_BC_value(i, S)

    def set_specie_BCs_value(self, specie, Ss) -> None:
        """Single species: batch set boundary values."""
        self.species[self.specieName.index(specie)].set_s_BCs_value(Ss)

    def set_specie_BC_flux(self, specie, i, f) -> None:
        """Single species: set boundary flux."""
        self.species[self.specieName.index(specie)].set_s_BC_flux(i, f)

    def set_specie_BCs_flux(self, specie, fs) -> None:
        """Single species: batch set boundary fluxes."""
        self.species[self.specieName.index(specie)].set_s_BCs_flux(fs)

    def load_stl(
        self, stl_path, scale: list = None, translate: list = None, rotate: list = None, **kwargs
    ):
        """Voxelize an STL into the simulation domain; returns voxel grid + surface arrays.

        ``stl_path``: STL file. ``scale/translate/rotate``: list[float] transforms. ``logger`` is
        passed via ``kwargs['logger']``.
        """
        stlReader = StlReader(self.X, self.Y, self.Z, self.dx, 3, logger=kwargs.get("logger"))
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

    def load_cantera(self, file: str) -> None:
        """Load species and reactions from a cantera YAML mechanism file.

        ``file``: ``cantera``-compatible mechanism YAML path. The 3D version uses `set_specie_mole` to
        register molar masses.
        """
        yaml = YAML()
        with open(file, "r") as f:
            data = yaml.load(f)
            for specie_info in data["species"]:
                name = specie_info["name"]
                mmass = 0.0
                for elem, number in specie_info["composition"].items():
                    mmass += number * constant.MOLEMASS[elem]
                if name.endswith("(S)"):
                    self.add_species(name, fixed=True, molar_mass=mmass)
                else:
                    self.add_species(name, fixed=False, molar_mass=mmass)
                self.set_specie_NASA7(
                    name, specie_info["thermo"]["temperature-ranges"], specie_info["thermo"]["data"]
                )

            for reaction_info in data["reactions"]:
                # float(): an integer A above 2**31 becomes an i32 literal in the
                # generated kernel and fails compile (see common/_shared_io.py).
                A = float(reaction_info["rate-constant"]["A"])
                Ea = float(reaction_info["rate-constant"]["Ea"])
                b = float(reaction_info["rate-constant"]["b"])
                self.add_reaction(
                    reaction_info["equation"], A, Ea, b, unit=SPECIE_UNIT.MOLE, fixDH=False
                )


# Output / Visualization: the output side lives in _io_output.py; this module re-exports
# LBM3DOutput so `from ._io import LBM3DOutput` keeps working. Do not redefine the class here --
# a local definition would shadow the re-exported one (R12).
