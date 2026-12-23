"""LBM3D base class — grid, fields, and lattice constants.

Role:
    LBM3DBase: grid, fields, lattice constants (D3Q19 / D3Q7), the factories that attach optional
    physics objects, and (unlike 2D) the composition root for the workers self.slbm and self.reactions.
    Owns state layout and allocation, no stepping kernels.
Callers:
    __init__.py plus the six mixins that inherit it (_boundary, _evolution, _info, _initialize, _io, _step_sources).
"""

import numpy as np
import taichi as ti

from visualization_tool.PVD import PVDWriter

from ..common._evolution_udf import PorousEvolutionMixin
from ..common._porous_transport import (
    require_porous_diffusion_basis,
    require_static_porous_flux,
    resolve_porous_transport_fields,
)
from ..common._reaction_base import Reactions
from ..common._snode import snode as _snode
from ..util.constant import EPS
from ..util.field_buffers import FieldBuffers
from ..util.flag import (
    BC,
    BC_FLOW,
    BC_MODEL,
    COLLISION_MODEL,
    FLUID_STATE_EQUATION,
    PORO_MODEL,
    STREAMING_MODEL,
    TEMPERATURE_PROFILE,
    VISCOSITY_MODEL,
    ForceModel,
)
from ..util.sync_policy import StepSyncTicker
from ..util.validation import require_fraction_on_active, require_zero_net_reaction
from ._chemical import Specie
from ._slbm import SlbmSolver3D
from ._thermal import TemperatureFluid, TemperatureSolid


class _SoAFieldView:
    """Checkpoint-only view over the 19 SOA population fields.

    ``s.f`` / ``s.F`` keep their public ``shape``, ``to_numpy()`` and
    ``from_numpy(arr)`` surface, but no dense ``(nx, ny, nz, 19)`` AOS Taichi
    field is resident: reads go through ``reader`` (the solver's sparse-safe
    ``_logical_arr``) and writes go through ``writer`` (``_pad_logical_arr``)
    before the last axis is split into the component fields.
    """

    __slots__ = ("fields", "shape", "reader", "writer")

    def __init__(self, fields, shape, reader, writer):
        self.fields = fields
        self.shape = tuple(shape)
        self.reader = reader
        self.writer = writer

    def to_numpy(self):
        """Stack the 19 logical components as ``(nx, ny, nz, 19)``."""
        return np.stack([self.reader(field) for field in self.fields], axis=-1)

    def from_numpy(self, arr):
        """Write a ``(nx, ny, nz, 19)`` array back into the SOA components."""
        padded = self.writer(np.asarray(arr), tuple(self.fields[0].shape) + (19,))
        for k, field in enumerate(self.fields):
            field.from_numpy(np.ascontiguousarray(padded[..., k]))


@ti.data_oriented
class LBM3DBase(PorousEvolutionMixin):
    """LBM3D solver base class.

    X / Y / Z (m, default 0.1), dx (m, default 0.001), dt (s, default 0.001), name (default "LBM").
    isThermal / isChemical / isPoro / isRadiation: enable D3Q7 temperature, D3Q7 species group, porous
    media, radiative heat transfer (requires isThermal); all default False.
    collision_model: BGK (default) or MRT.  streaming_model: AB (dual-array, default), AA (in-place,
    halved memory) or SLBM (distribution-free).
    """

    #: OI-15 interface-conductance mode (`thermalPropertiesSolid.interfaceConductance`),
    #: set by the config loader before the first step.  False = `gas` (2*k_g/dx, historical
    #: default, bit-identical); True = `series` (gas + solid half-cell resistance).
    _solid_interface_series = False

    @ti.func
    def ibm_read_v(self, i: ti.i32, j: ti.i32, k: ti.i32):
        """IBM velocity accessor (unified cross-format interface)."""
        return self.v[i, j, k]

    @ti.func
    def ibm_read_rho(self, i: ti.i32, j: ti.i32, k: ti.i32):
        """IBM density accessor (unified cross-format interface)."""
        return self.rho[i, j, k]

    def __init__(
        self,
        X=0.1,
        Y=0.1,
        Z=0.1,
        dx=0.001,
        dt=0.001,
        name="LBM",
        isThermal=False,
        isChemical=False,
        isPoro=False,
        isRadiation=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=None,
    ):
        self._step_sync_ticker = StepSyncTicker()
        self._init_params(X, Y, Z, dx, dt, name, collision_model, streaming_model)
        self._init_lattice()
        self._init_fields()
        self._init_flow_distributions()
        self._init_boundary_conditions()
        self._init_scalar_physics(isThermal, isChemical, isPoro, isRadiation)

        self.default_init()
        self.static_init_kernel()
        if self.temperature:
            self.TS.default_init()
            self.TF.default_init()
        if self.chemistry:
            for specie in self.species:
                specie.default_init()

        self.PVD = PVDWriter(name=self.name)
        self.exportPath = "vtk"
        self.snapshotPath = "snapshot.yaml"
        self.even_step[None] = 0
        # Host mirror of the AA step parity: the Python side is authoritative
        # and the field is rewritten for the kernel (a device read is a sync).
        self._even_step_host = False
        if self.temperature:
            self.TF_delay[None] = 0.0
            self.TS_delay[None] = 0.0
        if self.chemistry:
            self.chemistry_field_delay[None] = 0.0


    def _init_params(self, X, Y, Z, dx, dt, name, collision_model, streaming_model):
        """Basic solver parameters, model enums, and grid dimensions."""
        self.name = name
        self.t = ti.field(float, shape=())
        self.tol = 1e-8
        self.X = float(X)
        self.Y = float(Y)
        self.Z = float(Z)
        self.tLattice: int = 0
        # Python-side lattice clock (see _evolution._advance_time).
        self._t_host: float = 0.0
        self.dx = float(dx)
        self.dt = float(dt)
        self.nx = np.round(self.X / self.dx).astype(int)
        self.ny = np.round(self.Y / self.dx).astype(int)
        self.nz = np.round(self.Z / self.dx).astype(int)
        self.max_v = ti.field(float, shape=())
        self.viscosity_model = VISCOSITY_MODEL.NONE
        self.visco = ti.field(float, shape=())
        self.visco[None] = 1e-5
        # Host mirror of visco[None]: SLBM's per-step step() needs this scalar on
        # the Python side; a field[None] read there forces a device→host sync
        # (~120 µs/step). Captured from the field at every write site so the value
        # is exactly the f32/f64-stored one (no truncation drift). Kept in sync by
        # set_viscosity(); SLBM rejects Sutherland/MIXTURE so no other writer.
        self._visco_host = float(self.visco[None])
        # thermalPropertiesSolid.capacityReference: reaction heat uses the initial solid mass; default preserves history.
        self._p_capacity_ref = False
        self.sutherland_coef = [1.6e-6, 170]
        # `flowProperties.viscosity.basis`: False = kinematic (the polynomial IS nu),
        # True = dynamic (OpenFOAM sutherlandTransport, the polynomial is mu [Pa s]).
        # Compile-time: `kinetic_viscosity()` branches on it with ti.static, so it must
        # be settled before the first step. Divider is `_rho_phys(i)` (the gas state
        # book), exactly as `LBM_ax/_flow.py:210-214` converts nu = mu*R*T/P0.
        self._p_visc_basis_dynamic = False
        # Pyrolysis mass-source BIRTH-ENTHALPY companion (defect 9, parity with
        # LBM_ax `_pyro_mass_enthalpy`, ax `_chemical.py:665-686`): the gas born
        # by a reaction carries the sensible heat it had in the solid, i.e.
        # `TF.dS += (T_s - T_f) * drho / (rho * v_scale)`. Default OFF keeps every
        # archived 2D/3D digit; legs that declare
        # `basic.pyroMassSourceEnthalpy: true` get the ax book.
        self._pyro_mass_enthalpy = False
        self.boundary_condition_model = BC_MODEL.NEE
        # AA wall closure (explicit opt-in, AA only): "nee" = current all-19 NEE
        # wall + AA corner equilibrium; "nebb" = no-slip walls use the NEBB
        # bounce-back closure and the AA corner equilibrium is skipped.  Evidence:
        # docs/devlog/2026-12/2026-12-09.md#e-2026-12-09-aa-hybrid-wall-corners.
        self.aa_wall_closure = "nee"
        self.eos = FLUID_STATE_EQUATION.COMPRESSIBLE
        self.collision_model = collision_model
        if streaming_model is None:
            streaming_model = STREAMING_MODEL.AA
        self.streaming_model = streaming_model

    def _init_lattice(self):
        """Lattice constants (D3Q19/D3Q7), coordinate arrays, and mesh."""
        self.e19 = ti.Vector.field(3, int, shape=(19))
        self.w19 = ti.field(float, shape=(19))
        self.LR = [0, 2, 1, 4, 3, 6, 5, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15]
        self.e7 = ti.Vector.field(3, int, shape=(7))
        self.w7 = ti.field(float, shape=(7))
        # Sticky flag raised by `assert_lattice_tables_consistent` when the D3Q19 table stops satisfying
        # sum_q e_q*w_q == 0 (the (0,-1,-1)→(0,-1,0) corruption is 1/36, invisible in a trajectory diff).
        self._lattice_table_error = ti.field(ti.i32, shape=())
        self.x = np.arange(self.nx, dtype=np.float64) * self.dx
        self.y = np.arange(self.ny, dtype=np.float64) * self.dx
        self.z = np.arange(self.nz, dtype=np.float64) * self.dx
        self.ext_f = ti.Vector.field(3, float, shape=())
        # Thermal pressure coupling (T -> p -> flow): _thermal_T_ref <= 0 (default) is bit-identical OFF.
        self._thermal_T_ref = ti.field(float, shape=())
        # No shapeFactor: 3D has no kernel reader and ``set_solid_shape_factor`` raises from ``SharedIOMixin``.
        self.force_term_model = ForceModel.NONE
        # Guo 力注入恒用完整式：feq/源项使用偏移速度 u* = u + F/2，均匀体积力注入 d⟨u⟩/dt = g。
        # False 逃生舱已删除；字段保留为 vestigial 常量（IBM 仍读取），不再驱动任何内核分支。
        self.guo_shift = True
        self.meshX, self.meshY, self.meshZ = np.meshgrid(self.x, self.y, self.z, indexing="ij")

    def _init_fields(self):
        """Macroscopic fields (rho, v, solid), sparse iterator, DPM coupling.

        3D 统一：宏量场（rho/drho/v）与 _sparse_iter 挂 3D 根节点 ``_cell_root``；solid 始终稠密（激活模板）。"""
        # 稀疏开关必须在 __init__ 之前由工厂预置（tests 用 __new__+预设），否则这里会覆盖用户预置值。
        if not hasattr(self, "sparse_grid"):
            self.sparse_grid = False
        self._sparse_blk = 4
        if self.sparse_grid:
            # S3 守卫：pointer 子节点总数落入 Taichi 1.7.4 漏访坏集合即拒绝（静默漏访 = 部分流体格点每步冻结）。
            from ..common._snode import check_sparse_pointer_count

            check_sparse_pointer_count(
                self.nx, self.ny, self.nz, self._sparse_blk, name=self.name
            )
        self._cell_root = _snode(
            ti.ijk, self.sparse_grid, self._sparse_blk, self.nx, self.ny, self.nz
        )
        self.rho = ti.field(float)
        self.drho = ti.field(float)
        self.v = ti.Vector.field(3, float)
        # Gas state (flowProperties.gasState) -- declared by the loader through
        # set_gas_state(); all-zero means "no gas state", which keeps every
        # _rho_phys consumer an identity (archived legs bit-identical). The
        # pressure ledger defaults live here, not in _pressure.py, because the
        # mixin has no __init__ of its own (the leaf calls LBM3DBase.__init__).
        self._gas_p0 = 0.0
        self._gas_R = 0.0
        self._gas_T_ref = 0.0
        # Gas heat-capacity density book (thermalPropertiesFluid.capacityDensity).
        # OFF = cp*rho_lattice (archived 2D/3D legs bit-identical); ON = cp*_rho_phys,
        # the same volumetric capacity LBM_ax uses when its campaign configs say
        # `physical`. Read by common/_thermal_base.volumetric_heat_capacity_fluid.
        self._fluid_capacity_density_physical = False
        # Gas capacity on the PORE volume (basic.fluidCapacityVolumetric): OF builds the
        # gas exchange capacity as rho_g*Cp_g*phi, so ON multiplies the gas capacity by
        # eps = 1 - solid (same arithmetic as LBM_ax/_step_sources.py::fluid_capacity).
        # Default OFF keeps every archived 2D/3D digit; the park6 3D legs declare the key
        # and were calibrated against ax, whose default is ON. Read by
        # common/_thermal_base.volumetric_heat_capacity_fluid via ti.static, so it must be
        # settled before the kernels compile (the loader does it before init_simulation).
        self._fluid_capacity_volumetric = False
        self._pres_on = False
        self._pres_source_momentum = True
        self._pres_seeded = False
        self._p_source_density_ref = False
        self._p_source_density_fixed = False
        self._p_rho_g_ref = 0.0
        self.solid = ti.field(float, shape=(self.nx, self.ny, self.nz))
        # t=0 apparent solid density, frozen for the `derived` solid diffusivity — the kernel divides by the
        # density the tabulated k was paired with (common/_thermal_base.py::solid_diff_coefficient).
        self.rhos_ref = ti.field(float, shape=(self.nx, self.ny, self.nz))
        # Density book of the DERIVED solid diffusivity denominator (config key
        # `thermalPropertiesSolid.diffusivityDensity`, ax parity): False = the frozen
        # t=0 rhos_ref (archived default), True = the instantaneous rhos(t) the solid
        # heat sources use. Compile-time (kernels dispatch on it via ti.static).
        self._solid_diffusivity_density_instantaneous = False
        # conversion-driven property UDFs (porosityEvolution/darcyUdf/emissivityUdf; host-numpy refresh).
        self._init_porous_evolution()
        self.wall_mask = ti.field(float, shape=(self.nx, self.ny, self.nz))
        # Fixed-temperature wall cells (README 8.78): flagged cells do NOT solve the solid energy
        # equation -- they act as a Dirichlet temperature boundary for the gas only, so their heat
        # capacity is effectively infinite and their temperature holds the value stamped each step.
        self.is_fixed_wall = ti.field(ti.i8, shape=(self.nx, self.ny, self.nz))
        self.fixed_wall_temperature = ti.field(float, shape=())
        # Number of flagged cells and the physical wall temperature: the step skips the stamp kernel
        # entirely while this stays 0 (default), so a case without the key is bit-identical.
        self._fixed_wall_count = 0
        self._fixed_wall_k = 0.0
        # Gas/solid interface heat channel on `solid>=1` faces (`_apply_solid_interface_flux`,
        # audit B1): the one-shot host census below decides whether the kernel is launched at
        # all, so a case with no such face stays bit-identical and pays no launch.
        self._solid_face_exchange = None
        self.porous_fraction = ti.field(float, shape=(self.nx, self.ny, self.nz))
        self._sparse_iter = ti.field(float)
        self._cell_root.place(self._sparse_iter, self.rho, self.drho, self.v)
        # 两阶段激活标记（稀疏 IC）：0 = 首次激活写 rho=1/v=0；1 = app 已预写用户 IC，只按当前宏量重播种。
        self._sparse_defaults_done = ti.field(int, shape=())
        self.dpm = None
        self._has_dpm = False
        self.dem = None
        self._has_dem = False
        # IBM: manager created eagerly (2D parity); kernels stay inert until enable_ibm() flips _has_ibm.
        from ..common._ibm import IBManager
        from ..common._psc import PSCManager

        self.ibm = IBManager(self)
        self._has_ibm = False
        self.psc = PSCManager(self)
        self._has_psc = False

    def _init_flow_distributions(self):
        """D3Q19 flow distribution functions (AB dual-array).

        逐格场挂同一 _cell_root：rhos/rhos0 + f_comp[19] + F_comp[19] 与宏量场共享块激活
        （公开的 f/F 是指向 SOA 工作场的轻量视图，仅为 checkpoint 保留）。"""
        self.rhos = ti.field(float)
        self.rhos0 = ti.field(float)
        self.f_comp = [ti.field(float) for _ in range(19)]
        self.F_comp = [ti.field(float) for _ in range(19)]
        self._cell_root.place(self.rhos, self.rhos0, *self.f_comp, *self.F_comp)
        # Public f/F keep their checkpoint surface (shape/to_numpy/from_numpy) as
        # cheap views over the SOA working fields; no 19-component AOS mirror is
        # resident.  Both views exist in every streaming mode as before; only AB
        # actually reads/writes F (see _io_output.export_checkpoint).
        shape = (self.nx, self.ny, self.nz)
        self.f = _SoAFieldView(self.f_comp, shape, self._logical_arr, self._pad_logical_arr)
        self.F = _SoAFieldView(self.F_comp, shape, self._logical_arr, self._pad_logical_arr)
        # Buffer handles for the AB kernels: they take "current" and "next"
        # populations as ti.template() parameters instead of naming
        # f_comp/F_comp (see util/field_buffers.py).
        self._buf_f = FieldBuffers(self.f_comp)
        self._buf_F = FieldBuffers(self.F_comp)
        # Ping-pong state (LBM_AB_PINGPONG, default off; see _evolution._ab_buffers).
        self._ab_parity = 0
        self._ab_pp_active = False

    def _init_boundary_conditions(self):
        """Flow boundary condition fields (6 faces)."""
        self.bc = [BC_FLOW.periodic] * 6
        # 开放出口真出流：每面 flow BC 为 outlet 时非 FIX 物种越界 population 删除（质量真离开域）。
        self._species_outlet_drop = ti.field(int, shape=6)
        self.bc_v = [BC.periodic] * 6
        self.bc_rho = [BC.periodic] * 6
        # Runtime per-face periodic flag for AA reads/writes (1 = wrap, 0 = clamp/drop); crossed face is known only in-kernel.
        self._face_periodic = ti.field(ti.i32, shape=(6))
        self.v_BC = ti.Vector.field(3, float, shape=(6))
        self.rho_BC = ti.field(float, shape=(6))
        self.flow_BC = ti.field(float, shape=(6))
        # INLET_FLOW_CONTROL_NOT_IMPLEMENTED: the closed-loop `inlet_flowrate` inflow control is DECLARED AND
        # READ, BUT NEVER DRIVEN — nothing in `src/LBM` assigns flow_kp/flow_ki/flow_error_int, so `delta_u` in
        # `LBM3D/_boundary.py` is identically 0 (measured flow_error_int 1.110971e-02 while v_bc_profile[0]
        # stayed bit-identical). Gate: tests/core/test_inlet_flow_control_is_not_wired.py.
        self.flow_kp = ti.field(float, shape=(6))
        self.flow_ki = ti.field(float, shape=(6))
        self.flow_error_int = ti.field(float, shape=(6))
        self.flow_measure_plane = ti.field(float, shape=(6))
        self.conv_speed = ti.field(float, shape=(6))
        self.conv_alpha = ti.field(float, shape=(6))
        self.v_bc_profile = [
            ti.Vector.field(3, float, shape=(1, self.ny, self.nz)),
            ti.Vector.field(3, float, shape=(1, self.ny, self.nz)),
            ti.Vector.field(3, float, shape=(self.nx, 1, self.nz)),
            ti.Vector.field(3, float, shape=(self.nx, 1, self.nz)),
            ti.Vector.field(3, float, shape=(self.nx, self.ny, 1)),
            ti.Vector.field(3, float, shape=(self.nx, self.ny, 1)),
        ]
        # velocityProfile: per-face flag — v_bc_profile holds a loader-installed profile, never re-flattened from v_BC.
        self.v_bc_profile_active = ti.field(ti.u1, shape=(6))
        self.rho_bc_profile = [
            ti.field(float, shape=(1, self.ny, self.nz)),
            ti.field(float, shape=(1, self.ny, self.nz)),
            ti.field(float, shape=(self.nx, 1, self.nz)),
            ti.field(float, shape=(self.nx, 1, self.nz)),
            ti.field(float, shape=(self.nx, self.ny, 1)),
            ti.field(float, shape=(self.nx, self.ny, 1)),
        ]
        self.sideName = ["left", "right", "front", "back", "bottom", "top"]
        self.UpdateBCfunc: list[callable] = []
        self.GetVariableFunc: list[callable] = []

    # Python-level gate for the mass_fraction corruption net + fixedValue reconstruction kernels. Class
    # default False so pure-flow solvers (no ``species_diffusion_form``) can still evaluate the step gates.
    _species_transport_net_active: bool = False
    _species_fixed_face_reconstruction: bool = False
    # Same reason, for the form itself: the init-time porous readiness gate reads it on EVERY solver, so
    # without a class default a pure-flow restart died with AttributeError inside init_simulation.
    species_diffusion_form: str = "concentration"
    # Config-side porous request, staged for diffusionForm=mass_fraction_porous and consumed by
    # _auto_build_porous_fields. Default {} so a script-declared porous mode auto-builds (rho_g=1, q=0).
    _porous_config_request: dict = {}

    def set_aa_wall_closure(self, mode: str) -> None:
        """Select the AA wall closure before the first step (compile-time static).

        "nee" (default): all-19 NEE wall reconstruction + AA corner equilibrium.
        "nebb": no-slip walls use the NEBB bounce-back closure and the AA corner
        equilibrium is skipped.  Explicit opt-in only (R16: no silent fallback);
        AA streaming only.
        """
        if mode not in ("nee", "nebb"):
            raise ValueError(
                f"aa_wall_closure={mode!r}: use 'nee' (default) or 'nebb'")
        if mode == "nebb" and self.streaming_model != STREAMING_MODEL.AA:
            raise ValueError("aa_wall_closure='nebb' requires AA streaming")
        if getattr(self, "tLattice", 0):
            raise ValueError("Set aa_wall_closure before the first step (kernels are static)")
        if mode == "nebb" and hasattr(self, "v_bc_profile"):
            # The NEBB wall closure pins v=0; a moving/fixed-velocity wall would be
            # silently ignored, so reject it by name instead (R16).
            for face in range(6):
                if self.bc[face] == BC_FLOW.wall and self.bc_v[face] == BC.fixedValue:
                    prof = self.v_bc_profile[face].to_numpy()
                    if float(abs(prof).max()) > 0.0:
                        raise ValueError(
                            f"aa_wall_closure='nebb' supports stationary walls only; "
                            f"face {face} has a nonzero wall velocity")
        self.aa_wall_closure = mode

    def set_species_diffusion_form(self, form):
        """Declare the species transport semantics before kernels compile.

        "concentration" (default): g stores density, macro recovery normalizes by the emergent Yall.
        "mass_fraction": g stores C=rho*Y, collision adds the Y*grad(rho) counter-term, S=C/rho.
        "mass_fraction_porous": R=eps*rho_g capacity port (needs porous fields and AB streaming).
        Compile-time static: latched into `_compiled_species_diffusion_form` at init — the latch, not
        tLattice, is the lock, so restarts restoring tLattice>0 still pass.
        """
        if form not in ("concentration", "mass_fraction", "mass_fraction_porous"):
            raise ValueError(
                "species diffusion form must be concentration, mass_fraction or mass_fraction_porous")
        compiled = getattr(self, "_compiled_species_diffusion_form", form)
        if form != compiled:
            raise ValueError("Set diffusionForm before init_simulation; transport kernels are static")
        if form == "mass_fraction_porous":
            if self.streaming_model != STREAMING_MODEL.AB:
                raise ValueError("mass_fraction_porous requires AB streaming in 3D")
            if self.collision_model != COLLISION_MODEL.BGK:
                raise ValueError("mass_fraction_porous 3D first version is BGK-only")
            if not self.chemistry:
                raise ValueError("mass_fraction_porous requires chemistry")
            if self.temperature:
                # TF/TS share geq7 with species; routing temperature through porous_u would be a semantics error.
                raise ValueError("mass_fraction_porous 3D first version is species-only (temperature off)")
        if form == "mass_fraction":
            if self.streaming_model != STREAMING_MODEL.AB:
                raise ValueError("mass_fraction requires AB streaming in 3D")
            if self.collision_model != COLLISION_MODEL.BGK:
                raise ValueError("mass_fraction 3D first version is BGK-only")
            if not self.chemistry:
                raise ValueError("mass_fraction requires chemistry")
            inert = [sp for sp in self.species if sp.isInert]
            if (len(inert) != 1 or inert[0].fix
                    or self.inertSpecie is not inert[0]):
                raise ValueError(
                    "mass_fraction requires exactly one non-FIX inertSpecie registered via set_inert_specie")
            idx = self.species.index(inert[0])
            require_zero_net_reaction(
                "mass_fraction inertSpecie",
                (reaction.coefProduct[idx] - reaction.coefReactant[idx]
                 for reaction in self.reactions.reactions),
            )
            for sp in self.species:
                if not sp.fix:
                    for bc in sp.BC:
                        if bc not in (BC.periodic, BC.fixedValue, BC.zeroGradient, BC.noSlip):
                            raise ValueError("Unsupported mass_fraction species boundary condition")
        self.species_diffusion_form = form
        self._refresh_species_mode_flags()
        # Derived per-step capacity gradient; allocated only for the mass-fraction forms.
        if self._species_transport_net_active and not hasattr(self, "_species_capacity_grad"):
            self._species_capacity_grad = ti.Vector.field(3, dtype=float)
            self._cell_root.place(self._species_capacity_grad)

    @property
    def compiled_species_diffusion_form(self):
        """The species form the transport kernels were actually traced with.

        `set_species_diffusion_form` refuses to change the form after the latch, but a script can still write
        the attribute directly. Host-side step gates must follow the COMPILED code — otherwise a direct write
        plus any flag recompute silently drops the corruption net while the traced kernels keep the form.
        """
        return getattr(self, "_compiled_species_diffusion_form",
                       self.species_diffusion_form)

    def _refresh_species_mode_flags(self):
        """Single source of truth for the compile-time species gates.

        Three gates, two writers (`set_species_diffusion_form` and `set_porous_transport_fields`) — the
        porous mode is declared BEFORE its fields are injected, so both writers must recompute all three or
        they disagree (a half-applied constitutive law is the silent downgrade this repo forbids).
        These are `ti.static` inputs: values must be final before the first scalar kernel JIT."""
        form = getattr(self, "species_diffusion_form", "concentration")
        ready = bool(getattr(self, "_porous_field_ready", False))
        self._porous_species_mode_active = (form == "mass_fraction_porous" and ready)
        # Shared transport gate: plain mode is self-contained (capacity = flow rho); porous needs the fields.
        self._mass_fraction_species_active = (
            form == "mass_fraction"
            or (form == "mass_fraction_porous" and ready))
        self._species_transport_net_active = form in ("mass_fraction",
                                                      "mass_fraction_porous")
        # Both mass-fraction forms opt out of the in-step scalar NEE stamp and get the dedicated post-flow
        # fixedValue reconstruction (the kernel dispatches porous_R/porous_u — booking on the flow rho is a
        # silent rho/R−1 capacity error, measured 3.889e-1). Readiness conjunct included.
        self._species_fixed_face_reconstruction = (
            form == "mass_fraction"
            or (form == "mass_fraction_porous" and ready))

    _INFLOW_FACES = (BC_FLOW.inlet, BC_FLOW.inlet_flow, BC_FLOW.pressure_inlet)

    def _face_is_inflow(self, face):
        """Does this flow face drive fluid INTO the domain?

        Trace-time predicate folding into the `ti.static` dispatch of `_apply_mass_fraction_boundary`: the
        three inflow types prescribe the incoming state, the rest close/leave/wrap the domain. Gives an
        open-inflow `fixedValue` face the prescribed-characteristic closure instead of extrapolation.
        """
        return self.bc[face] in LBM3DBase._INFLOW_FACES

    def _species_fixed_face_present(self):
        """Does the dedicated post-flow boundary family need to run this step?

        Two triggers, both checked Python-side per step on purpose (a latch would go stale): (a) a
        transported species carries a fixedValue face; (b) a zeroGradient face on a flow OUTLET — the
        open-face rebuild needs the post-stream G_comp (plain form only; porous rejects it by name).
        """
        compiled = self.compiled_species_diffusion_form
        if compiled == "mass_fraction_porous":
            if not self._porous_field_ready:
                return False
        elif compiled != "mass_fraction":
            # Only the mass-fraction family gets the dedicated post-flow face kernels; the gate reads the
            # COMPILED form so a direct attribute write cannot silently disarm it.
            return False
        for sp in self.species:
            if not sp.fix and not sp.isInert:
                for face, bc in enumerate(sp.BC):
                    if bc == BC.fixedValue:
                        return True
                    if bc == BC.zeroGradient and self.bc[face] == BC_FLOW.outlet:
                        return True
        return False

    def _validate_species_boundary_contract(self):
        """Validate the completed face configuration, after app has loaded all BCs.

        Both mass-fraction forms: fixedValue faces are stamped against the CURRENT flow inventory, so they
        must reconstruct against a face the flow treats as a value source; zeroGradient/noSlip rely on the
        conservative link bounce-back, correct only against closed walls — with one exception, zeroGradient
        on a flow OUTLET **of the plain form**: the outgoing population leaves (F01 drop) and the never-
        written incoming slot is rebuilt by the dedicated kernel, so the face is a transparent convective
        outflow (ax `_open_z_scalar_missing` parity). The porous form is rejected by name there. noSlip
        stays wall-only in both forms.
        """
        form = getattr(self, "species_diffusion_form", "concentration")
        if form in ("mass_fraction", "mass_fraction_porous"):
            porous = form == "mass_fraction_porous"
            for sp in self.species:
                if not sp.fix:
                    for face, bc in enumerate(sp.BC):
                        flow_bc = self.bc[face]
                        if (bc == BC.periodic) != (flow_bc == BC_FLOW.periodic):
                            raise ValueError("mass_fraction species and flow periodic faces must match")
                        if bc in (BC.zeroGradient, BC.noSlip) and flow_bc != BC_FLOW.wall:
                            transparent_outlet = (bc == BC.zeroGradient
                                                  and flow_bc == BC_FLOW.outlet
                                                  and not porous)
                            if not transparent_outlet:
                                # one contract sentence, tail names the exact gap
                                if bc == BC.noSlip:
                                    why = "noSlip on an open face is not supported"
                                elif porous:
                                    why = ("the porous form has no open-face "
                                           "rebuild (the transparent "
                                           "zeroGradient-outlet closure is "
                                           "armed for the plain mass_fraction "
                                           "form only)")
                                else:
                                    why = ("zeroGradient is only transparent on a flow "
                                           "outlet, not on this face")
                                raise ValueError(
                                    "mass_fraction zeroGradient/noSlip requires a closed wall"
                                    " (" + why + ")")

    def _check_species_transport_error(self):
        """Read only one scalar; never hide invalid composition by clipping."""
        if self.compiled_species_diffusion_form in (
                "mass_fraction", "mass_fraction_porous"):
            error = int(self._species_transport_error[None])
            if error:
                raise RuntimeError(
                    f"mass_fraction species transport invalid (flags={error}): "
                    "1=nonpositive/nonfinite capacity, "
                    "2=negative/nonfinite species or inert, "
                    "4=gas source sum differs from drho or inert source is nonzero, "
                    "8=nonfinite velocity, "
                    "32=nonfinite/negative population"
                )

    def set_solid_conduction_face_flux(self, floor_factor=3.0e-3):
        """Removed tombstone (R14/R16/R86): the conservative face-flux operator is now
        unconditional for AB thermal.  The old opt-in flag produced uphill heat on a
        capacity step (L23, audit 5.45/5.60), so keeping it selectable was a physics bug.
        Set `thermalPropertiesSolid.solidConductionFloorFactor` in config instead."""
        raise ValueError(
            "set_solid_conduction_face_flux was removed: conservative face-flux "
            "conduction is unconditional for AB thermal (L23/R86); use config key "
            "thermalPropertiesSolid.solidConductionFloorFactor for the capacity floor")

    def _init_scalar_physics(self, isThermal, isChemical, isPoro, isRadiation):
        """Temperature, chemistry, porous, MRT matrices, and SLBM solver."""
        # 四个模块开关必须是真 bool：None 会流进 ti.static()，Taichi 报
        # ``Invalid constant scalar data type: <class 'NoneType'>``（指向内核某行，读不出是哪个键）。
        # 2D 一直这么写（``LBM2D/_core.py:762-765``），3D/ax 漏了 ⇒ 只开 module.temperature 不开
        # module.porous_media 的算例以不可读的 TaichiTypeError 死掉（2026-11-22 冒烟实测）。
        # Host mirrors of the per-step schedule gates (R13: same as 2D). A 0-D
        # field read is a device->host copy that syncs the device (~120 us,
        # grid-independent); the setters keep these in lock-step with the
        # fields, and kernels keep reading the fields.
        self._TF_delay_host = 0.0
        self._TS_delay_host = 0.0
        self._chem_delay_host = 0.0
        self._chem_subcycle_host = 1
        self._chem_step_counter_host = 0
        self.temperature = bool(isThermal) if isThermal is not None else False
        self.chemistry = bool(isChemical) if isChemical is not None else False
        self.poro = bool(isPoro) if isPoro is not None else False
        # porosity evolution（solid 每步从 FIX 物种重算）：solid = min(rho_sol/max(rho_matrix, EPS), 1.0)，无 0.01 地板。
        self.poro_evo = False
        self.radiation = (bool(isRadiation) if isRadiation is not None else False) and self.temperature
        # 流体相表面辐射开关。默认 False = 流体辐射块被 ti.static 编译期消除（多孔格 radiation_surface
        # 含固体值，仅凭 ≠0 判断会让 park 族意外激活）。app._load_radiation_props 在 fluidExchangeSurface>0 时置 True。
        self._fluid_radiation_active = False
        # Solid conduction is ALWAYS the conservative face-flux operator on AB thermal
        # (AGENTS L23 / audit 5.60).  The D3Q7 temperature step keeps running as a
        # shadow whose only job is to feed the source terms a temperature consistent
        # with the FV state.  `solidConduction: temperature` was removed; the floor
        # factor is the only remaining config knob.
        self.solid_conduction_floor_factor = 3.0e-3
        self.solid_fv = None
        self.M19 = ti.field(ti.f64, shape=(19, 19))
        self.invM19 = ti.field(ti.f64, shape=(19, 19))
        self.M7 = ti.field(ti.f64, shape=(7, 7))
        self.invM7 = ti.field(ti.f64, shape=(7, 7))
        self.s_mrt_q7 = ti.field(ti.f64, shape=(7))
        self.even_step = ti.field(dtype=ti.i32, shape=())

        if self.temperature:
            self.TF_delay = ti.field(float, shape=())
            self.TS_delay = ti.field(float, shape=())
            self.TF: TemperatureFluid = TemperatureFluid("Temperature of Fluid", self)
            self.TF.is_solid_temperature = False
            self.TS: TemperatureSolid = TemperatureSolid(
                "Temperature of Solid", self, isRadiation=self.radiation
            )
            # TS-specific boundary semantics: the solid matrix is stationary and carries volumetric sources,
            # so its zeroGradient BC must keep the cell's own amplitude + the booked dS.
            self.TS.is_solid_temperature = True
            self.min_T = ti.field(float, shape=())
            self.max_T = ti.field(float, shape=())
            self.TF_profile = [TEMPERATURE_PROFILE.FIXED] * 6
            self.TS_profile = [TEMPERATURE_PROFILE.FIXED] * 6
            self.TF_bc_start = ti.field(float, shape=(6,))
            self.TF_bc_end = ti.field(float, shape=(6,))
            self.TF_bc_rate = ti.field(float, shape=(6,))
            self.TF_bc_tstep = ti.field(float, shape=(6,))
            self.TS_bc_start = ti.field(float, shape=(6,))
            self.TS_bc_end = ti.field(float, shape=(6,))
            self.TS_bc_rate = ti.field(float, shape=(6,))
            self.TS_bc_tstep = ti.field(float, shape=(6,))
            self.TF_bc_seg_times = ti.field(float, shape=(6, 16))
            self.TF_bc_seg_temps = ti.field(float, shape=(6, 16))
            self.TF_bc_seg_count = ti.field(int, shape=(6,))
            self.TS_bc_seg_times = ti.field(float, shape=(6, 16))
            self.TS_bc_seg_temps = ti.field(float, shape=(6, 16))
            self.TS_bc_seg_count = ti.field(int, shape=(6,))

        if self.chemistry:
            self.chemistry_field_delay = ti.field(float, shape=())
            self.chem_subcycle_interval = ti.field(int, shape=())
            self.chem_subcycle_interval[None] = 1
            # 隔步调度计数器：化学反应只在 counter % interval == 0 的步施加一次 dt*interval 的量（否则放大 N 倍）。
            self._chem_step_counter = ti.field(int, shape=())
            self._chem_step_counter[None] = 0
            self.inertSpecie = None
            self._has_inert_specie = False
            # Species diffusion semantics: "concentration" (g stores density, S=phi/Yall) is the default;
            # mass_fraction_porous (R=eps*rho_g capacity, C=R*Y, gradR correction) is opt-in and AB-only.
            self.species_diffusion_form = "concentration"
            # Runtime corruption net (mass_fraction forms): kernels OR bit flags into this scalar; any nonzero state is a hard error.
            self._species_transport_error = ti.field(ti.i32, shape=())
            self._species_transport_error[None] = 0
            # drho 注入上限 (kg/m^3/步)：退休于 pyroVolumeProjection 落地：注入体积由投影经开面携带走。
            # 与 2D 一致：1e30（无操作）；未武装投影的闭炉算例会过载载体（ρ→NaN），这是预期行为。
            self.drho_cap = 1e30
            # 非 FIX 反应物浓度约定: 3D 的 S=phi/Yall，S·rho ≠ phi → update_dS 用 raw_S (=Σg, kg/m³) 作精确浓度。
            self.use_raw_S = True

        self.specieName = []
        self.species: list[Specie] = []
        if self.chemistry:
            self.reactions = Reactions(self)
            # 纯固格（solid>=1）不反应：与 ax 的 is_bnd（LBM_ax/_chemical.py:508）对齐。
            # 那种格子没有气相碰撞相，气相 dS 写进去没人消费而固相库存照样减少 ⇒ 质量
            # 凭空消失。判据与读数见 docs/audit/ax_vs_3d_pyrolysis_consistency_2026-11-18.md §4/B2。
            self.reactions.skip_pure_solid = True

        if self.poro:
            self.poro_model = PORO_MODEL.SPHERICAL
            self.coefDarcy = ti.field(float, shape=(self.nx, self.ny, self.nz))
            self.coefForchheimer = ti.field(float, shape=(self.nx, self.ny, self.nz))

        if self.collision_model == COLLISION_MODEL.MRT:
            self.s_mrt_D3Q19 = ti.field(ti.f64, shape=(19))
            visco_lu = self.visco[None] * self.dt / (self.dx**2)
            tau0 = 3.0 * visco_lu + 0.5
            omega = 1.0 / tau0
            S_MAGIC = 1.0  # critical damping — s>1.0 amplifies boundary reconstruction errors (matches setup_mrt_rates default)
            s_np = np.full(19, S_MAGIC, dtype=np.float64)
            s_np[0] = 0.0
            s_np[1] = 0.0
            s_np[3] = 0.0
            s_np[9] = 0.0
            s_np[2] = omega
            s_np[4] = omega
            s_np[6] = omega
            s_np[8] = omega
            s_np[10] = omega
            s_np[12] = omega
            s_np[14] = omega
            self.s_mrt_D3Q19.from_numpy(s_np)

        self.slbm = SlbmSolver3D(self)

    def __repr__(self):
        return self.__str__()

    def _init_scalar_mrt_rates(self):
        """Initialize per-field MRT D3Q7 relaxation rates for scalar fields.

        Each field uses its own diffusion coefficient: s[1,2,3] = ω from the field's D_phys; s[4,5,6] = 1.0.
        """
        if not hasattr(self, "TF"):
            return
        self.TF._init_mrt_rates()
        if hasattr(self, "TS"):
            self.TS._init_mrt_rates()
        if hasattr(self, "species"):
            for sp in self.species:
                if hasattr(sp, "_init_mrt_rates"):
                    sp._init_mrt_rates()

    def __call__(self):
        print(self)

    @ti.func
    def feq19_no_poro(self, s, i, j, k):
        pass

    def default_init(self):
        """Python-level default initialization (overridden by LBM3DInitialization)."""
        pass

    @ti.func
    def tau(self, i):
        """Get the relaxation time at lattice i (overridden by 3D evolution)."""
        return 300

    @ti.func
    def viscosity(self, i):
        """Kinematic viscosity ν at lattice i (overridden by 3D evolution)."""
        return 300

    @ti.func
    def eucken_dynamic_mu(self, i):
        """Dynamic viscosity [Pa·s] — the mu the Eucken gas conductivity multiplies.

        ``viscosity`` returns **kinematic** ν in lattice units (``ν_phys*dt/dx²``;
        CONSTANT is pre-converted by ``set_viscosity``), so ``*dx²/dt`` only gets
        back to ν_phys. The dynamic μ Eucken needs is ``μ = ρ_g·ν``; without the
        ρ_g factor the gas conductivity is short by ρ_g (≈1.18 for air) while
        ``fluid_diff_coefficient`` still divides by ρ_phys. ax multiplies by
        ``rho_mix`` at the same place. ``basis: dynamic`` is the one arm where
        ``viscosity()`` is already a μ (and is refused upstream unless combined
        with a gas state).

        Single accessor for both formats keeps the shared
        ``common/_thermal_base.py::eucken_conductivity`` format-agnostic (2D
        resolves viscosity through ``self.flow``, 3D owns it directly).
        """
        nu_or_mu = self.viscosity(i) * self.dx**2 / self.dt
        if ti.static(self._p_visc_basis_dynamic):
            return nu_or_mu
        return nu_or_mu * ti.max(self._rho_phys(i), EPS)

    @ti.func
    def get_TF(self, i):
        """Get the fluid temperature at lattice i (overridden by _thermal.py)."""
        return 300

    @ti.func
    def get_TS(self, i):
        """Get the solid temperature at lattice i (overridden by _thermal.py)."""
        return 300

    @ti.kernel
    def static_init_kernel(self):
        """Initialize compile-time static constants (overridden by LBM3DInitialization)."""
        pass

    @ti.func
    def boundary_condition(self):
        """Generic boundary condition (overridden by LBM3DBoundary)."""
        pass

    @ti.func
    def boundary_condition_nebb(self):
        """NEBB boundary condition (implemented by LBM3DBoundary mixin)."""
        pass

    @ti.func
    def boundary_condition_nee(self, f_buf: ti.template()):
        """NEE boundary condition (implemented by LBM3DBoundary mixin)."""
        pass

    @ti.func
    def boundary_condition_es(self):
        """ES boundary condition (implemented by LBM3DBoundary mixin)."""
        pass

    @ti.func
    def boundary_condition_nee_aa(self):
        """AA mode NEE boundary condition (implemented by LBM3DBoundary mixin)."""
        pass


    def set_porous_transport_fields(self, eps=None, rho_g=None, q=None, *,
                                    diffusion_basis="pore"):
        """Inject prescribed porous fields for the 3D mass_fraction_porous mode.

        3D port of the LBM2D contract: R=eps*rho_g is the gas inventory (flow rho is never the capacity),
        u=q/eps advects species, D3Q7 low-Mach bound |u|<cs=1/2. Static R with no bulk source requires
        discrete div(rho_g*q)=0 plus the Nyquist gate, checked at injection time only.
        """
        nx, ny, nz = int(self.nx), int(self.ny), int(self.nz)
        solid = self.solid.to_numpy().astype(np.float64)
        active = solid < 1
        eps, rho_g, q, R, u = resolve_porous_transport_fields(
            shape=(nx, ny, nz), solid=solid, eps=eps, rho_g=rho_g, q=q,
            active=active, dims=3, speed_bound=0.5, bound_text="1/2",
            boundary="D3Q7",
        )
        mass_flux = rho_g[..., None] * q
        require_static_porous_flux(
            mass_flux,
            self._porous_flux_divergence(mass_flux),
            self._porous_flux_checkerboard_ratio(mass_flux),
        )
        require_porous_diffusion_basis(
            diffusion_basis,
            ready=getattr(self, "_porous_field_ready", False),
            previous=getattr(self, "_porous_diffusion_basis", diffusion_basis),
        )
        if not getattr(self, "_porous_field_ready", False):
            self.porous_eps = ti.field(float, shape=(nx, ny, nz))
            self.porous_rho_g = ti.field(float, shape=(nx, ny, nz))
            self.porous_R = ti.field(float, shape=(nx, ny, nz))
            self.porous_q = ti.Vector.field(3, float, shape=(nx, ny, nz))
            self.porous_u = ti.Vector.field(3, float, shape=(nx, ny, nz))
        self.porous_eps.from_numpy(eps.astype(np.float32))
        self.porous_rho_g.from_numpy(rho_g.astype(np.float32))
        self.porous_R.from_numpy(R.astype(np.float32))
        self.porous_q.from_numpy(q.astype(np.float32))
        self.porous_u.from_numpy(u.astype(np.float32))
        self._porous_diffusion_basis = diffusion_basis
        if not hasattr(self, "_porous_dynamic_density"):
            self._porous_dynamic_density = False
        self._porous_field_ready = True
        # Kernel gate refresh: porous mode is declared before the fields exist, so every gate must be recomputed here.
        self._refresh_species_mode_flags()

    def _auto_build_porous_fields(self):
        """Build the prescribed porous fields from the staged config request.

        3D port of the LBM2D hook: called from init_simulation/init_python/init_kernel AFTER the solid ICs
        are loaded, so ``eps = 1 - solid`` reflects the configured porosity.
        """
        request = getattr(self, "_porous_config_request", None)
        if request is None:
            request = {}
        q = request.get("q")
        if q is not None:
            q = np.asarray(q, dtype=np.float64)
        self.set_porous_transport_fields(
            rho_g=request.get("rho_g", 1.0),
            q=q,
            diffusion_basis=request.get("diffusionBasis", "pore"),
        )

    def set_porous_dynamic_density(self, enabled: bool):
        """Route-A pressure coupling (3D): grow R=eps*rho_g by gas production.

        Same ledger as the 2D port: each macro-recovery step adds the active-species sources to porous_R and
        rebuilds rho_g = R/eps in-kernel BEFORE the per-species S=phi/R, so sum(Y)=1 holds exactly. drho is
        the same sum by construction; q/eps unchanged, so the low-Mach bound and gates stay valid.
        """
        if not getattr(self, "_porous_field_ready", False):
            raise ValueError("call set_porous_transport_fields before set_porous_dynamic_density")
        self._porous_dynamic_density = bool(enabled)

    def update_porous_eps(self, eps_new):
        """Prescribed dynamic porosity (3D): recompute R=eps*rho_g in place.

        Mass-conserving, as in the 2D port: the gas inventory C=R*Y is invariant (Y rescale by R_old/R_new,
        inert rebuilt), q/rho_g and the basis stay untouched, div/Nyquist gates are not re-checked, and the
        low-Mach bound is re-checked against the new eps.
        """
        if not getattr(self, "_porous_field_ready", False):
            raise ValueError("call set_porous_transport_fields before update_porous_eps")
        nx, ny, nz = int(self.nx), int(self.ny), int(self.nz)
        solid = self.solid.to_numpy().astype(np.float64)
        active = solid < 1
        eps_new = np.array(np.broadcast_to(np.asarray(eps_new, dtype=np.float64), (nx, ny, nz)))
        require_fraction_on_active("porous eps", "eps", eps_new, active)
        eps_old = self.porous_eps.to_numpy().astype(np.float64)
        rho_g = self.porous_rho_g.to_numpy().astype(np.float64)
        q = self.porous_q.to_numpy().astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = q / np.maximum(eps_new, 1e-300)[..., None]
        speed = np.linalg.norm(u, axis=-1)
        if (not np.isfinite(speed[active]).all()
                or np.any(speed[active] >= 0.5)):
            raise ValueError("u=q/eps exceeds the D3Q7 low-Mach bound (<1/2) after the eps update")
        R_old = eps_old * rho_g
        R_new = eps_new * rho_g
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(active, R_old / np.maximum(R_new, 1e-300), 1.0)
        y_sum_new = np.zeros((nx, ny, nz))
        for sp in self.species:
            if sp.fix or sp.isInert:
                continue
            s_arr = sp.S.to_numpy().astype(np.float64)
            sp.S.from_numpy((s_arr * scale).astype(np.float32))
            y_sum_new += s_arr * scale
        for sp in self.species:
            if sp.fix or not sp.isInert:
                continue
            s_arr = sp.S.to_numpy().astype(np.float64)
            sp.S.from_numpy(np.where(active, 1.0 - y_sum_new, s_arr).astype(np.float32))
        self.porous_eps.from_numpy(eps_new.astype(np.float32))
        self.porous_R.from_numpy(R_new.astype(np.float32))
        self.porous_u.from_numpy(u.astype(np.float32))

    @ti.func
    def _capacity_gradient(self, i, capacity: ti.template()):
        """Lattice gradient of the species CAPACITY field (3D port of the 2D stencil).

        ``capacity`` is ``porous_R = eps*rho_g`` for ``mass_fraction_porous`` and the flow ``rho`` for the
        plain form — the flux correction always cancels ``Y*grad(capacity)``.

        Centered difference inside the domain; outside it periodicity is a BOUNDARY fact, not an index fact:
        an axis wraps only when its flow face pair is ``periodic`` (wrapping every axis made the face cell of
        a CLOSED channel read the OPPOSITE face, ~amp/2 error). Unusable sides degrade to the second-order
        one-sided ``(-3 f_i + 4 f_nb - f_far)/2``, then to two-point; both exact for a quadratic. Caller:
        only ``_evolution._prepare_species_transport_step``.
        """
        gradient = ti.Vector([0.0, 0.0, 0.0])
        for axis in ti.static(range(3)):
            size = self.nx if axis == 0 else self.ny if axis == 1 else self.nz
            periodic = ti.static(self.bc[2 * axis] == BC_FLOW.periodic
                                 and self.bc[2 * axis + 1] == BC_FLOW.periodic)
            left = i
            right = i
            left[axis] -= 1
            right[axis] += 1
            if ti.static(periodic):
                if left[axis] < 0:
                    left[axis] = size - 1
                if right[axis] > size - 1:
                    right[axis] = 0
            valid_l = left[axis] >= 0 and left[axis] < size
            if valid_l:
                valid_l = self.solid[left] < 1
            valid_r = right[axis] >= 0 and right[axis] < size
            if valid_r:
                valid_r = self.solid[right] < 1
            if valid_l and valid_r:
                gradient[axis] = 0.5 * (capacity[right] - capacity[left])
            elif valid_r:
                gradient[axis] = capacity[right] - capacity[i]
                far = i
                far[axis] += 2
                if ti.static(periodic):
                    if far[axis] > size - 1:
                        far[axis] -= size
                if far[axis] >= 0 and far[axis] < size and far[axis] != i[axis]:
                    if self.solid[far] < 1:
                        gradient[axis] = 0.5 * (-3.0 * capacity[i]
                                                + 4.0 * capacity[right]
                                                - capacity[far])
            elif valid_l:
                gradient[axis] = capacity[i] - capacity[left]
                far = i
                far[axis] -= 2
                if ti.static(periodic):
                    if far[axis] < 0:
                        far[axis] += size
                if far[axis] >= 0 and far[axis] < size and far[axis] != i[axis]:
                    if self.solid[far] < 1:
                        gradient[axis] = 0.5 * (3.0 * capacity[i]
                                                - 4.0 * capacity[left]
                                                + capacity[far])
        return gradient

    def _porous_flux_divergence(self, mass_flux):
        """Discrete centered divergence of rho_g*q honoring 3D periodic faces."""
        divergence = np.zeros((int(self.nx), int(self.ny), int(self.nz)))
        for axis, (face_lo, face_hi) in enumerate(((0, 1), (2, 3), (4, 5))):
            periodic = (self.bc[face_lo] == BC_FLOW.periodic
                        and self.bc[face_hi] == BC_FLOW.periodic)
            flux = mass_flux[..., axis]
            plus = 0.5 * (flux + np.roll(flux, -1, axis=axis))
            minus = 0.5 * (flux + np.roll(flux, 1, axis=axis))
            if not periodic:
                edge = [slice(None)] * 3
                edge[axis] = -1
                plus[tuple(edge)] = 0.0
                edge[axis] = 0
                minus[tuple(edge)] = 0.0
            divergence += plus - minus
        return divergence

    def _porous_flux_checkerboard_ratio(self, mass_flux):
        """Worst-line Nyquist energy ratio of the prescribed 3D mass flux.

        A checkerboard q passes the centered-divergence gate exactly while still injecting oscillating mass
        cell by cell; the ratio approaches 1 only when a line's flux energy sits at the Nyquist frequency.
        """
        worst = 0.0
        for axis in range(3):
            flux = mass_flux[..., axis]
            denom = float(np.sum(np.abs(flux)))
            if denom <= 0.0:
                continue
            signs = np.ones(flux.shape[axis], dtype=np.float64)
            signs[1::2] = -1.0
            shape = [1, 1, 1]
            shape[axis] = flux.shape[axis]
            numer = float(np.abs(np.sum(flux * signs.reshape(shape))))
            worst = max(worst, numer / denom)
        return worst

    def update_bc(self, t):
        pass
