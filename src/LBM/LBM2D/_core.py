"""LBM2D base class — grid, fields, and lattice constants.

Role:
    LBM2DBase: grid, fields, lattice constants (D2Q9 / D2Q5) and the
    _create_* factories that attach optional physics objects (TF, TS,
    species, porosity, MRT rates). Owns state layout and allocation, no
    stepping kernels.
Callers:
    __init__.py plus the six mixins that inherit it (_boundary, _evolution,
    _info, _initialize, _io, _step_sources).
"""

import numpy as np
import taichi as ti

from visualization_tool.PVD import PVDWriter

from ..common._evolution_udf import PorousEvolutionMixin
from ..common._ibm import IBManager
from ..common._porous_transport import (
    require_porous_diffusion_basis,
    require_static_porous_flux,
    resolve_porous_transport_fields,
)
from ..common._psc import PSCManager
from ..common._reaction_base import Reactions
from ..common._snode import snode as _snode
from ..util.constant import EPS
from ..util.field_buffers import FieldBuffers
from ..util.flag import (
    BC,
    BC_FLOW,
    BC_MODEL,
    COLLISION_MODEL,
    DIFF_MODEL,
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
from ._thermal import TemperatureFluid, TemperatureSolid


class _NumpyProxy:
    """Minimal ``.to_numpy()`` carrier for the shared logical-shape helpers.

    With the dense AOS mirror gone there is no Ti field for ``_logical_arr``
    to read; this lets it trim a host array assembled from SOA components
    with the exact same sparse-padding rule as the real fields.
    """

    __slots__ = ("arr",)

    def __init__(self, arr):
        self.arr = arr

    def to_numpy(self):
        return self.arr


class _SoAFieldView:
    """Public ``s.f`` / ``s.F`` surface without the dense AOS Vector.field.

    ``shape``, ``to_numpy()`` and ``from_numpy()`` keep the removed Ti
    field's contract: reads assemble the (nx, ny, nz, 9) snapshot from the
    nine SOA ``f_comp`` / ``F_comp`` fields, writes scatter it back with
    logical→padded shape handling. Resident cost drops from 9*8 B/cell.
    """

    __slots__ = ("comps", "shape", "ncomp", "reader", "writer")

    def __init__(self, comps, shape, reader, writer, ncomp=9):
        self.comps = comps
        self.shape = tuple(shape)
        self.ncomp = ncomp
        self.reader = reader  # solver._logical_arr (sparse padding trim)
        self.writer = writer  # solver._pad_logical_arr (write-side padding)

    def to_numpy(self):
        nx, ny, nz = self.shape
        # (px, py, 9) SOA stack -> (px, py, 1, 9), broadcast over the single
        # 2D z layer, then reuse the solver's logical-shape trim.
        stacked = np.stack([c.to_numpy() for c in self.comps], axis=-1)
        stacked = stacked[:, :, None, :]
        if nz > 1:
            stacked = np.repeat(stacked, nz, axis=2)
        return self.reader(_NumpyProxy(stacked))

    def from_numpy(self, arr):
        arr = np.asarray(arr)
        if arr.ndim == 3:  # (nx, ny, 9) without the z axis
            arr = arr[:, :, None, :]
        target = tuple(self.comps[0].shape) + (self.shape[2], self.ncomp)
        padded = self.writer(arr, target)
        for k, comp in enumerate(self.comps):
            comp.from_numpy(np.ascontiguousarray(padded[:, :, 0, k]))

# Field registry — declarative conditional allocation groups.
# Each entry: (gate, create, discard). Gate true → create (hasattr-guarded);
# gate false → delete every attribute in discard. Order is load-bearing:
# rhos/rho1 are placed into _cell_root and must keep their placement order.


def _create_rho_solid(s: "LBM2DBase"):
    if not hasattr(s, "rhos"):
        s.rhos = ti.field(float)
        s._cell_root.place(s.rhos)
    if not hasattr(s, "rho1"):
        s.rho1 = ti.field(float)
        s._cell_root.place(s.rho1)


def _create_mrt_q5_scalars(s: "LBM2DBase"):
    if not hasattr(s, "s_mrt_q5"):
        s.s_mrt_q5 = ti.field(float, shape=(5))
    if not hasattr(s, "M5"):
        s.M5 = ti.field(float, shape=(5, 5))
    if not hasattr(s, "invM5"):
        s.invM5 = ti.field(float, shape=(5, 5))


def _create_mrt_rates_d2q9(s: "LBM2DBase"):
    if not hasattr(s, "s_mrt"):
        s.s_mrt = ti.field(float, shape=(9))


def _create_temperature(s: "LBM2DBase"):
    """TF/TS scalar fields, extrema trackers, and per-face BC schedule params."""
    if not hasattr(s, "TF"):
        s.TF = TemperatureFluid("Temperature of Fluid", s)
        s.TF.is_solid_temperature = False
    if not hasattr(s, "TS"):
        s.TS = TemperatureSolid("Temperature of Solid", s, isRadiation=s.radiation)
        # TS-specific boundary semantics: the solid matrix is stationary and
        # carries volumetric sources (exchange / reaction enthalpy / radiation), so
        # its zeroGradient BC must NOT snap the boundary-cell amplitude to the
        # neighbour — that deleted the booked source every step.
        s.TS.is_solid_temperature = True
    if not hasattr(s, "min_T"):
        s.min_T = ti.field(float, shape=())
        s.max_T = ti.field(float, shape=())
    if not hasattr(s, "TF_delay"):
        s.TF_delay = ti.field(float, shape=())
        s.TS_delay = ti.field(float, shape=())
        # Host mirrors of the two delay gates (2026-12-05): `_step_ab/_step_aa/
        # _step_et` test `t_phys >= delay` in Python every step, and each
        # `field[None]` read is a device→host copy that syncs the device (~120 µs
        # at any grid size). The setters (`set_TF_delay`/`set_TS_delay`) keep these
        # in lock-step with the fields; kernels keep reading the fields.
        s._TF_delay_host = 0.0
        s._TS_delay_host = 0.0
        s.TF_profile = [TEMPERATURE_PROFILE.FIXED] * 4
        s.TS_profile = [TEMPERATURE_PROFILE.FIXED] * 4
        s.TF_bc_start = ti.field(float, shape=(4,))
        s.TF_bc_end = ti.field(float, shape=(4,))
        s.TF_bc_rate = ti.field(float, shape=(4,))
        s.TF_bc_tstep = ti.field(float, shape=(4,))
        s.TS_bc_start = ti.field(float, shape=(4,))
        s.TS_bc_end = ti.field(float, shape=(4,))
        s.TS_bc_rate = ti.field(float, shape=(4,))
        s.TS_bc_tstep = ti.field(float, shape=(4,))
        s.TF_bc_seg_times = ti.field(float, shape=(4, 16))
        s.TF_bc_seg_temps = ti.field(float, shape=(4, 16))
        s.TF_bc_seg_count = ti.field(int, shape=(4,))
        s.TS_bc_seg_times = ti.field(float, shape=(4, 16))
        s.TS_bc_seg_temps = ti.field(float, shape=(4, 16))
        s.TS_bc_seg_count = ti.field(int, shape=(4,))


# Attributes freed when the temperature gate is off (order = legacy behavior).
_TEMP_DISCARD = (
    "TF", "TS", "min_T", "max_T", "TF_delay", "TS_delay",
    "TF_profile", "TS_profile",
    "TF_bc_start", "TF_bc_end", "TF_bc_rate", "TF_bc_tstep",
    "TS_bc_start", "TS_bc_end", "TS_bc_rate", "TS_bc_tstep",
    "TF_bc_seg_times", "TF_bc_seg_temps", "TF_bc_seg_count",
    "TS_bc_seg_times", "TS_bc_seg_temps", "TS_bc_seg_count",
)


def _create_chemistry(s: "LBM2DBase"):
    if not hasattr(s, "reactions"):
        s.reactions = Reactions(s)
    if not hasattr(s, "chemistry_field_delay"):
        s.chemistry_field_delay = ti.field(float, shape=())
    # Host mirrors of the chemistry gates (same reasoning as the temperature
    # delays above): `_step_*` reads the delay, the subcycle interval and the
    # step counter in Python every step; only the kernels need the fields.
    if not hasattr(s, "_chem_delay_host"):
        s._chem_delay_host = 0.0
        s._chem_subcycle_host = 1
        s._chem_step_counter_host = 0
    # drho 注入上限 (kg/m^3/步, 编译期常量): 2D 保持无上限 (转化率温和, 无失稳);
    # 3D 设为 1e-4 (与 LBM_ax 一致) 防止闭炉质量源正反馈膨胀 ()。
    if not hasattr(s, "drho_cap"):
        s.drho_cap = 1e30
    # 非 FIX 反应物浓度约定: 2D 的 S = phi/rho, S·rho = phi 精确 → 保持原路径
    # (update_dS 的 use_raw_S=False 分支, 数学等价 no-op; 3D 为 True)。
    if not hasattr(s, "use_raw_S"):
        s.use_raw_S = False
    # NOTE: subcycle state below is intentionally NOT in the discard list —
    # legacy behavior keeps it across chemistry toggles.
    if not hasattr(s, "chem_subcycle_interval"):
        s.chem_subcycle_interval = ti.field(int, shape=())
        s.chem_subcycle_interval[None] = 1
        s._chem_subcycle_host = 1
    if not hasattr(s, "_chem_step_counter"):
        s._chem_step_counter = ti.field(int, shape=())
        s._chem_step_counter[None] = 0
        s._chem_step_counter_host = 0
    if not hasattr(s, "_chem_active"):
        s._chem_active = ti.field(int, shape=())
        s._chem_active[None] = 1  # 1 = reactions active this step
        # Host mirror: the per-step publish writes the device field only when the
        # value changes (``_publish_chem_active``), so it is seeded here.
        s._chem_active_host = 1
    # The delay mirror is created with the delay field itself; older pickles may
    # have the field but not the mirror.
    if not hasattr(s, "_chem_delay_host"):
        s._chem_delay_host = 0.0


def _create_poro(s: "LBM2DBase"):
    """Porous-media model selector and resistance coefficient fields."""
    if not hasattr(s, "poro_model"):
        s.poro_model = PORO_MODEL.SPHERICAL
    if not hasattr(s, "coefDarcy"):
        s.coefDarcy = ti.field(float, shape=(s.nx, s.ny, s.nz))
    if not hasattr(s, "coefForchheimer"):
        s.coefForchheimer = ti.field(float, shape=(s.nx, s.ny, s.nz))


_FIELD_REGISTRY = (
    (lambda s: s.poro or s.chemistry or s.temperature, _create_rho_solid, ("rhos", "rho1")),
    (lambda s: True, _create_mrt_q5_scalars, ()),
    (lambda s: s.collision_model == COLLISION_MODEL.MRT, _create_mrt_rates_d2q9, ("s_mrt",)),
    (lambda s: s.temperature, _create_temperature, _TEMP_DISCARD),
    (lambda s: s.chemistry, _create_chemistry, ("reactions", "chemistry_field_delay")),
    (lambda s: s.poro, _create_poro, ("poro_model", "coefDarcy", "coefForchheimer")),
)


@ti.data_oriented
class LBM2DBase(PorousEvolutionMixin):
    """LBM2D solver base class.

    X/Y/Z: physical domain size (m), default 0.1 / 0.1 / 0.001 (Z is fixed to dx
    in 2D). dx/dt: lattice spacing (m) and time step (s), default 1e-3 each.
    name: solver name, used for output file naming, default "LBM".
    isThermal / isChemical / isPoro / isRadiation: optional physics gates, all
    default False (isRadiation requires isThermal).
    streaming_model: AB (dual-array alternation, default) | AA (in-place, halved
    memory) | SLBM (no distribution function).
    collision_model: BGK (single-relaxation, default) | MRT (multi-relaxation,
    more stable at high Re).
    """

    # Config: `thermalPropertiesSolid.interfaceConductance` (default "gas", so
    # the resolved solid/gas face flux stays bit-identical; "series" adds the
    # solid-side half-cell resistance, OI-15). Compile-time: the face kernels
    # dispatch on it via ti.static, so it must be set before the first step.
    _solid_interface_series = False

    @ti.func
    def ibm_read_v(self, i: ti.i32, j: ti.i32, k: ti.i32):

        return self.v[i, j, k]

    @ti.func
    def ibm_read_rho(self, i: ti.i32, j: ti.i32, k: ti.i32):

        return self.rho[i, j, k]

    def __init__(
        self,
        X=0.1,
        Y=0.1,
        Z=0.001,
        dx=0.001,
        dt=0.001,
        name="LBM",
        isThermal=False,
        isChemical=False,
        isPoro=False,
        isRadiation=False,
        streaming_model=None,
    ):
        self.species_diffusion_form = "concentration"
        self._step_sync_ticker = StepSyncTicker()
        self._species_transport_error = ti.field(ti.i32, shape=())
        self._species_transport_error[None] = 0
        # pressureEvolution ledger defaults: semantics in LBM2D/_pressure.py, fields
        # allocated in _init_fields, mode armed by set_pressure_evolution.
        self._gas_p0 = 0.0
        self._gas_R = 0.0
        # Reference temperature [K] of the affine pressure map
        # p = P0 + k(rho - 1), k = rho_ref u_ref^2/3; 0 = not declared.
        self._gas_T_ref = 0.0
        self._pres_on = False
        self._pres_source_momentum = True
        self._pres_seeded = False
        # Gas heat-capacity density book (thermalPropertiesFluid.capacityDensity).
        # OFF = cp*rho_lattice (archived legs bit-identical); ON = cp*_rho_phys, the
        # same volumetric capacity LBM_ax uses with `physical`. Read by
        # common/_thermal_base.volumetric_heat_capacity_fluid.
        self._fluid_capacity_density_physical = False
        # Gas capacity on the PORE volume (basic.fluidCapacityVolumetric): eps = 1 - solid
        # factor, the same arithmetic as LBM_ax/_step_sources.py::fluid_capacity. Default
        # OFF keeps archived 2D legs bit-identical; read by ti.static in
        # common/_thermal_base.volumetric_heat_capacity_fluid.
        self._fluid_capacity_volumetric = False
        # thermalPropertiesSolid.capacityReference: reaction heat uses the initial
        # solid mass when enabled; the default preserves the historical behaviour.
        # Declared on every family because common/_thermal_base.py reads it via
        # ti.static.
        self._p_capacity_ref = False
        self._p_ledger_seeded = ti.field(ti.i32, shape=())
        self._p_ledger_seeded[None] = 0
        self._init_params(X, Y, dx, dt, name, streaming_model)
        self._init_lattice()
        self._init_fields()
        self._init_flow_distributions()
        self._init_boundary_conditions()
        self._init_scalar_flags(isThermal, isChemical, isPoro, isRadiation)

        self._allocate_fields()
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

    def set_species_diffusion_form(self, form):
        if form not in ("concentration", "mass_fraction", "mass_fraction_porous"):
            raise ValueError(f"Unknown species diffusionForm: {form!r}")
        compiled = getattr(self, "_compiled_species_diffusion_form", form)
        if form != compiled:
            raise ValueError("Set diffusionForm before init_simulation; transport kernels are static")
        if form in ("mass_fraction", "mass_fraction_porous"):
            if (self.streaming_model != STREAMING_MODEL.AB
                    or self.collision_model != COLLISION_MODEL.BGK):
                raise ValueError("mass_fraction diffusion requires 2D AB BGK")
            inert = [sp for sp in self.species if sp.isInert]
            if (not self.chemistry or len(inert) != 1 or inert[0].fix
                    or self.inertSpecie is not inert[0]):
                raise ValueError("mass_fraction diffusion requires one non-FIX inertSpecie")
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
            # NOTE: mass_fraction_porous does NOT require the porous fields to
            # exist yet: the runner calls this setter before solid ICs load.
            # init_python() enforces readiness (auto-building from solid) right
            # before the transport kernels compile.
        self.species_diffusion_form = form

    def set_porous_transport_fields(self, eps=None, rho_g=None, q=None, *,
                                    diffusion_basis="pore"):
        """Inject the static prescribed porous fields for mass_fraction_porous.

        R=eps*rho_g is the physical gas inventory; flow rho is never the capacity
        and flow EOS semantics stay untouched. eps defaults to 1-solid on active
        cells (0<eps<=1 enforced there); rho_g is a field array or a constant; q is
        the superficial velocity, u=q/eps. Static R with no bulk source requires
        discrete div(rho_g*q)=0, checked here instead of silently creating mass.
        The config-level porous block declares only rho_g/diffusionBasis (see
        porous_species_volume_contract.md); eps and q enter here.
        """
        nx, ny = int(self.nx), int(self.ny)
        solid = self.solid.to_numpy().astype(np.float64)[..., 0]
        active = solid < 1
        eps, rho_g, q, R, u = resolve_porous_transport_fields(
            shape=(nx, ny), solid=solid, eps=eps, rho_g=rho_g, q=q,
            active=active, dims=2, speed_bound=1.0 / 3.0, bound_text="1/3",
            boundary="D2Q5",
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
            # Fields are allocated exactly once: Taichi kernels capture field
            # references at compile time, so re-injection must reuse the same
            # objects and only refresh their contents in place.
            self.porous_eps = ti.field(float, shape=(nx, ny, 1))
            self.porous_rho_g = ti.field(float, shape=(nx, ny, 1))
            self.porous_R = ti.field(float, shape=(nx, ny, 1))
            self.porous_q = ti.Vector.field(2, float, shape=(nx, ny, 1))
            # porous_u is a 3-vector (z=0) so it is type-identical to flow v
            # and interchangeable inside geq5 / the mass-fraction BC handler.
            self.porous_u = ti.Vector.field(3, float, shape=(nx, ny, 1))
        u3 = np.zeros((nx, ny, 3))
        u3[..., :2] = u
        self.porous_eps.from_numpy(eps.astype(np.float32)[:, :, None])
        self.porous_rho_g.from_numpy(rho_g.astype(np.float32)[:, :, None])
        self.porous_R.from_numpy(R.astype(np.float32)[:, :, None])
        self.porous_q.from_numpy(q.astype(np.float32)[:, :, None, :])
        self.porous_u.from_numpy(u3.astype(np.float32)[:, :, None, :])
        self._porous_diffusion_basis = diffusion_basis
        if not hasattr(self, "_porous_dynamic_density"):
            self._porous_dynamic_density = False  # route-A coupling opt-in
        self._porous_field_ready = True

    def set_porous_dynamic_density(self, enabled: bool):
        """Route-A pressure coupling: grow R=eps*rho_g by the gas production.
        """
        if not getattr(self, "_porous_field_ready", False):
            raise ValueError("call set_porous_transport_fields before set_porous_dynamic_density")
        self._porous_dynamic_density = bool(enabled)

    def update_porous_eps(self, eps_new):
        """Prescribed dynamic porosity: recompute R=eps*rho_g in place.
        """
        if not getattr(self, "_porous_field_ready", False):
            raise ValueError("call set_porous_transport_fields before update_porous_eps")
        nx, ny = int(self.nx), int(self.ny)
        solid = self.solid.to_numpy().astype(np.float64)[..., 0]
        active = solid < 1
        eps_new = np.array(np.broadcast_to(np.asarray(eps_new, dtype=np.float64), (nx, ny)))
        require_fraction_on_active("porous eps", "eps", eps_new, active)
        eps_old = self.porous_eps.to_numpy().astype(np.float64)[..., 0]
        rho_g = self.porous_rho_g.to_numpy().astype(np.float64)[..., 0]
        q = self.porous_q.to_numpy().astype(np.float64)[..., 0, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = q / np.maximum(eps_new, 1e-300)[..., None]
        speed = np.linalg.norm(u, axis=-1)
        if (not np.isfinite(speed[active]).all()
                or np.any(speed[active] >= 1.0 / 3.0)):
            raise ValueError("u=q/eps exceeds the D2Q5 low-Mach bound (<1/3) after the eps update")
        R_old = eps_old * rho_g
        R_new = eps_new * rho_g
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(active, R_old / np.maximum(R_new, 1e-300), 1.0)
        # Non-FIX active species: Y_new = Y_old * R_old/R_new (C invariant).
        # Inert: rebuilt from mixture normalization on active cells only in the
        # mass-fraction forms; in the concentration form it is transported like
        # any other species, so it is scaled (C invariant) instead.
        transported_inert = self.species_diffusion_form == "concentration"
        y_sum_new = np.zeros((nx, ny))
        for sp in self.species:
            if sp.fix or (sp.isInert and not transported_inert):
                continue
            s_arr = sp.S.to_numpy().astype(np.float64)
            s_new = s_arr * scale[..., None] if s_arr.ndim == 3 else s_arr * scale
            sp.S.from_numpy(s_new.astype(np.float32))
            if not sp.isInert:
                y_sum_new += s_new[..., 0] if s_arr.ndim == 3 else s_new
        for sp in self.species:
            if sp.fix or not sp.isInert or transported_inert:
                continue
            s_arr = sp.S.to_numpy().astype(np.float64)
            s0 = s_arr[..., 0] if s_arr.ndim == 3 else s_arr
            s_new = np.where(active, 1.0 - y_sum_new, s0)
            sp.S.from_numpy(
                (s_new[..., None] if s_arr.ndim == 3 else s_new).astype(np.float32))
        u3 = np.zeros((nx, ny, 3))
        u3[..., :2] = u
        self.porous_eps.from_numpy(eps_new.astype(np.float32)[:, :, None])
        self.porous_R.from_numpy(R_new.astype(np.float32)[:, :, None])
        self.porous_u.from_numpy(u3.astype(np.float32)[:, :, None, :])

    def _porous_flux_divergence(self, mass_flux):
        nx, ny = int(self.nx), int(self.ny)
        divergence = np.zeros((nx, ny))
        for axis, (face_lo, face_hi) in enumerate(((0, 1), (2, 3))):
            periodic = (self.bc[face_lo] == BC_FLOW.periodic
                        and self.bc[face_hi] == BC_FLOW.periodic)
            flux = mass_flux[..., axis]
            plus = 0.5 * (flux + np.roll(flux, -1, axis=axis))
            minus = 0.5 * (flux + np.roll(flux, 1, axis=axis))
            if not periodic:
                edge = [slice(None), slice(None)]
                edge[axis] = -1
                plus[tuple(edge)] = 0.0
                edge[axis] = 0
                minus[tuple(edge)] = 0.0
            divergence += plus - minus
        return divergence

    def _porous_flux_checkerboard_ratio(self, mass_flux):
        """Worst-line Nyquist energy ratio of the prescribed mass flux.
        """
        worst = 0.0
        for axis in range(2):
            flux = mass_flux[..., axis]
            lines = flux.T if axis == 0 else flux
            signs = np.empty(lines.shape[-1])
            signs[0::2] = 1.0
            signs[1::2] = -1.0
            energy = np.abs(lines).sum(axis=-1)
            nyquist = np.abs(lines @ signs)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(energy > 0, nyquist / energy, 0.0)
            worst = max(worst, float(np.max(ratio)))
        return worst

    def _auto_build_porous_fields(self):
        """Build porous fields from the staged config request (or defaults).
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

    def _validate_species_boundary_contract(self):
        if self.species_diffusion_form in ("mass_fraction", "mass_fraction_porous"):
            for sp in self.species:
                if not sp.fix:
                    for face, bc in enumerate(sp.BC):
                        flow_bc = self.bc[face]
                        if (bc == BC.periodic) != (flow_bc == BC_FLOW.periodic):
                            raise ValueError("mass_fraction species and flow periodic faces must match")
                        if bc in (BC.zeroGradient, BC.noSlip) and flow_bc != BC_FLOW.wall:
                            raise ValueError("mass_fraction zeroGradient/noSlip currently requires a closed wall")

    @property
    def compiled_species_diffusion_form(self):
        """The species form the transport kernels were actually traced with.

        set_species_diffusion_form refuses to change the declared form once
        init_python latched _compiled_species_diffusion_form, but a script can still
        write the attribute directly. Host-side step gates must follow the COMPILED
        code, not that attribute — a direct write otherwise silently drops the
        corruption net and the dedicated fixedValue reconstruction while the traced
        kernels keep mass_fraction semantics.
        """
        return getattr(self, "_compiled_species_diffusion_form",
                       self.species_diffusion_form)

    def transports_species(self, specie) -> bool:
        """True when this species carries its own D2Q5 populations.

        FIX species never do.  The inert does in the concentration form: it is an
        ordinary species whose absolute concentration is conserved by transport
        (the ax contract).  In the mass-fraction forms it stays an algebraic
        remainder (S = 1 - sum(Y_active)) and its populations are unused.
        """
        if specie.fix:
            return False
        if specie.isInert:
            return self.species_diffusion_form == "concentration"
        return True

    def species_correction_needed(self) -> bool:
        """True when the diffusive mass fluxes need a correction velocity.

        ``sum_i D_i grad(Y_i)`` vanishes only when every non-FIX species shares
        one constant diffusivity; then the correction is compiled out.  A
        state-dependent model, unequal diffusivities, or a porous capacity
        basis (D/eps varies with the local porosity) keeps it.
        """
        if self.species_diffusion_form == "mass_fraction_porous":
            return True
        diffusivities = set()
        for sp in self.species:
            if sp.fix:
                continue
            if getattr(sp, "diff_model", None) != DIFF_MODEL.CONSTANT:
                return True
            diffusivities.add(float(sp.diff))
        return len(diffusivities) > 1

    def _check_species_transport_error(self):
        """Read only one scalar; never hide invalid composition by clipping."""
        if self.compiled_species_diffusion_form in ("mass_fraction", "mass_fraction_porous"):
            error = int(self._species_transport_error[None])
            if error:
                raise RuntimeError(
                    f"mass_fraction species transport invalid (flags={error}): "
                    "1=nonpositive/nonfinite capacity (rho, or R in porous mode), "
                    "2=negative/nonfinite species or inert, "
                    "4=gas source sum differs from drho or inert source is nonzero, "
                    "8=invalid velocity or nonzero uz, 16=unsupported pure-solid chemistry, "
                    "32=negative/nonfinite population"
                )



    def _init_params(self, X, Y, dx, dt, name, streaming_model):
        """Basic solver parameters, model enums, and grid dimensions."""
        self.name = name
        self.tol = 1e-8
        self.X = X
        self.Y = Y
        self.Z = dx
        self.tLattice: int = 0
        # Python-side lattice clock (see _evolution._advance_time): the device
        # field `t` is only written when a kernel actually reads it.
        self._t_host: float = 0.0
        self.dx, self.dt = dx, dt
        self.nx = np.round(self.X / self.dx).astype(int)
        self.ny = np.round(self.Y / self.dx).astype(int)
        self.nz = 1
        self.max_v = ti.field(float, shape=())
        self.t = ti.field(float, shape=())
        self.viscosity_model = VISCOSITY_MODEL.NONE
        self.visco = ti.field(float, shape=())
        self.visco[None] = 2e-5  # physical m²/s
        self.sutherland_coef = [1.6e-6, 170]
        # `flowProperties.viscosity.basis: dynamic` book: the Sutherland polynomial is
        # a DYNAMIC mu [Pa s] and `kinetic_viscosity()` divides by the PHYSICAL gas
        # density `_rho_phys(i)` instead of the lattice one (rho ≈ 1). Compile-time
        # (`ti.static`), so it must be settled before the kernels compile; the loader
        # sets it from the config, and `init_simulation` refuses it without a gas state.
        self._p_visc_basis_dynamic = False
        # Pyrolysis mass-source BIRTH-ENTHALPY companion (defect 9, parity with
        # LBM_ax `_pyro_mass_enthalpy`, ax `_chemical.py:665-686`). Default OFF
        # keeps every archived 2D digit; opt in with
        # `basic.pyroMassSourceEnthalpy: true`.
        self._pyro_mass_enthalpy = False
        self.force_term_model = ForceModel.NONE
        # Guo 源项权重开关：定论，恒用完整注入（BGK 偏移速度 u*=u+F/2 配梯形
        #   权重 (1−ω/2)，MRT/SLBM 源权重 1.0）。完全周期均匀体积力判据
        #   d⟨u⟩/dt = 1.00000·g（5 位有效数字），稳态 Poiseuille 幅值恢复教科书
        #   g·H²/(8ν）。
        # 逃生舱已移除：set_guo_velocity_shift(False) 现在抛 ValueError（R21/R86）。
        # 历史 False 用未偏移速度配梯形权重，实测 d⟨u⟩/dt = 0.2308·g（τ=0.65），
        #   注入系统性缺失 77%；已删除，不再接受。
        self.guo_shift = True
        self.boundary_condition_model = BC_MODEL.NEE
        # NEE 壁面二阶非平衡外推（fneq_wall = 2·fneq₁ − fneq₂，Guo 式），默认开。
        # 一阶只从邻居复制一格 fneq，壁面剪切带带 O(Δx) 偏差 → 体力通道定常解有
        # 均匀速度偏移（40×20 工作点 −1.1% 幅值，剖面 −0.86%·u_max）；二阶外推对
        # 线性 fneq 近乎精确，偏移归零（−0.26%/+0.02% @ H=19/20）。
        # set_nee_wall_second_order(False) 是回到一阶行为的逃生舱。
        self.nee_wall_second_order = True
        # 标量（D2Q5）TRT/MRT5 开关，默认 False = 标量碰撞跟随流动碰撞模型
        # （BGK 流 → BGK 标量；k 依赖色散在 ω→2 显著，是 diffusion D 比 1.051 的
        # 根因）。True = 强制标量走 mrt_collide_D2Q5（GS 5 矩 = TRT ± 分解，奇矩
        # 通量率 ω⁺=1/τ，偶矩 ghost 率由 magic Λ 给出：ω⁻ = 1/(0.5 + Λ/(1/ω⁺ − 0.5))）。
        # 必须在 init_kernel 前调用（编译期分派 + M5/invM5 填充 + 速率初始化）。
        self._scalar_mrt5 = False
        self._scalar_trt_lambda = None
        # NEE 壁面 ρ 零梯度弛豫（动量中性质量再分配）开关，默认 True = 现行为；
        # False 供 vdW 静水定常性研究隔离「经壁面的慢质量漂移」项（研究钩子）。
        self._nee_wall_rho_relax = True
        # NEE 流场边界正则化（stress-based）重建开关。**默认 False**（实测裁定：
        # 打开会破坏无滑移壁面，代价远大于收益）。它本想修 2D 圆柱绕流上下外边界
        # 的「奇偶格子级振荡」（棋盘/辐条）：NEE 壁面对 9 个方向都拷贝原始 fneq，
        # 把壁面反弹的 Nyquist(mode-2) 模态原样回灌，角点另有纯 feq 重置造成非平衡
        # 间断。开启后 inlet/wall/outlet 改走 Regularized BC（只重建 3 个指向域内
        # 的方向，f^neq 由邻居 Π^neq 反演）并跳过角点 feq 重置。
        # ⚠ 实测代价（40x20 周期 x + 无滑移壁，与 test_validation_poiseuille_2d
        #   同构）：壁面 |u| 由 2.4e-17 退化为 1.76e-3，超 1e-4 门限 17 倍。根因：
        #   正则化只写 3 个入流方向，其余 6 个保留流动后的粒子，动量之和不为零；
        #   旧 all-9 路径把 9 个方向全按 u=0 重写，动量天然为零。⇒ 5 个 Poiseuille
        #   测试由 pass 变 fail（AA vs AB 偏差 11% > 6%）。
        # 正确修法（未实现，已登记）：**正则化 all-9**，9 个方向全写成
        #   f_q = feq(rho_b, u=0) + f_q^neq(Π^neq)；因对称投影的零阶/一阶矩为零，
        #   既滤掉 mode-2 又精确保住壁面零动量。不要只写 3 个方向。
        self._nee_regularized_bc = False
        self.eos = FLUID_STATE_EQUATION.COMPRESSIBLE
        # van der Waals 参数（格子单位），仅 eos==VANDERWAALS 时被内核读取
        # （ti.field 而非常量：运行期可改且不触发重 JIT）
        self.vdw_a = ti.field(float, shape=())
        self.vdw_b = ti.field(float, shape=())
        self.vdw_a[None] = 0.0
        self.vdw_b[None] = 0.0
        self.collision_model = COLLISION_MODEL.BGK
        if streaming_model is None:
            streaming_model = STREAMING_MODEL.AB
        self.streaming_model = streaming_model
        # 稀疏开关必须在 __init__ 之前由工厂预置（tests 用 __new__+预设），
        # 否则这里会覆盖用户预置值。
        if not hasattr(self, "sparse_grid"):
            self.sparse_grid = False
        self._sparse_blk = 4
        if self.sparse_grid:
            # S3 守卫：pointer 子节点总数落入 Taichi 1.7.4 漏访坏集合即拒绝。
            from ..common._snode import check_sparse_pointer_count

            check_sparse_pointer_count(
                self.nx, self.ny, 1, self._sparse_blk, name=self.name
            )

    def _init_lattice(self):
        self.e9 = ti.Vector.field(3, ti.i32, shape=(9))
        self.w9 = ti.field(float, shape=(9))
        self.LR = [0, 3, 4, 1, 2, 7, 8, 5, 6]
        self.e5 = ti.Vector.field(3, ti.i32, shape=(5))
        self.w5 = ti.field(float, shape=(5))
        self.x = np.linspace(0, self.X, self.nx)
        self.y = np.linspace(0, self.Y, self.ny)
        self.z = np.linspace(0, self.Z, self.nz)
        self.ext_f = ti.Vector.field(3, float, shape=())
        # Thermal pressure coupling (T -> p -> flow): the momentum equation wants
        # -grad(rho*cs^2*theta), theta = T_fluid/TRef; the force beyond the native
        # -cs^2*grad(rho) is injected by FlowSolver.thermal_pressure_force(i).
        # TRef <= 0 (default) means OFF and the per-cell term returns untouched
        # (bit-identical). Configured via flowProperties.thermalPressure {TRef}.
        self._thermal_T_ref = ti.field(float, shape=())
        # (no solver-level shapeFactor here: the configured factor lives on
        # TS.shapeFactor and is read only by conduction — a second solver-level
        # storage made the exchange multiply a permanent ×1.0. See
        # LBM2D/_thermal.py:conductivity.)
        self.inertSpecie = None
        self.meshX, self.meshY, self.meshZ = np.meshgrid(self.x, self.y, self.z, indexing="ij")

    def _init_fields(self):
        """Macroscopic fields (rho, v, solid), sparse iterator, DPM/IBM coupling.
        """
        self._cell_root = _snode(
            ti.ijk, self.sparse_grid, self._sparse_blk, self.nx, self.ny, self.nz
        )
        self.rho = ti.field(float)
        self.drho = ti.field(float)
        self.v = ti.Vector.field(3, float)
        # pressureEvolution ledger members (see LBM2D/_pressure.py).  Allocated
        # unconditionally so the one sparse-root `place()` call below covers
        # them; the mode itself stays OFF and the kernels never run.
        self._p_abs = ti.field(float)
        self._p_rho_g = ti.field(float)
        self._p_div = ti.field(float)
        self.solid = ti.field(float, shape=(self.nx, self.ny, self.nz))
        # t=0 apparent solid density (rhos at IC load), frozen for the `derived`
        # solid diffusivity: the kernel must divide by the density the tabulated k
        # was paired with, not by the mass pyrolysis later removes
        # (common/_thermal_base.py::solid_diff_coefficient).
        self.rhos_ref = ti.field(float, shape=(self.nx, self.ny, self.nz))
        # Density book of the DERIVED solid diffusivity denominator (config key
        # `thermalPropertiesSolid.diffusivityDensity`, 3D/ax parity): False = the frozen
        # t=0 rhos_ref (archived default), True = the instantaneous rhos(t) the solid
        # heat sources use. Compile-time (kernels dispatch on it via ti.static).
        self._solid_diffusivity_density_instantaneous = False
        # conversion-driven property UDFs (porosityEvolution/darcyUdf/
        # emissivityUdf; host-numpy refresh, ax parity — common._evolution_udf)
        self._init_porous_evolution()
        self.wall_mask = ti.field(float, shape=(self.nx, self.ny, self.nz))
        self.porous_fraction = ti.field(float, shape=(self.nx, self.ny, self.nz))
        self._sparse_iter = ti.field(float)
        self._cell_root.place(
            self._sparse_iter, self.rho, self.drho, self.v,
            self._p_abs, self._p_rho_g, self._p_div,
        )
        # 两阶段激活标记（稀疏 IC）：0 = 首次激活需写 rho=1/v=0 默认宏量；1 = 已写
        # 过，后续激活只按当前宏量重播种平衡分布。运行期标志。
        self._sparse_defaults_done = ti.field(int, shape=())
        self.dpm = None
        self._has_dpm = False
        self.dem = None
        self._has_dem = False
        self.ibm = IBManager(self)
        self._has_ibm = False
        self.psc = PSCManager(self)
        self._has_psc = False
        self._init_interface_heat_fields()

    def _init_flow_distributions(self):
        """D2Q9 flow distribution functions (mode depends on streaming_model).
        """
        if self.streaming_model == STREAMING_MODEL.AA:
            self.f_comp = [ti.field(float) for _ in range(9)]
            _snode(ti.ij, self.sparse_grid, self._sparse_blk, self.nx, self.ny).place(
                *self.f_comp
            )
            self.f = _SoAFieldView(
                self.f_comp, (self.nx, self.ny, self.nz),
                self._logical_arr, self._pad_logical_arr,
            )
        elif self.streaming_model == STREAMING_MODEL.AB:
            self.f_comp = [ti.field(float) for _ in range(9)]
            _snode(ti.ij, self.sparse_grid, self._sparse_blk, self.nx, self.ny).place(
                *self.f_comp
            )
            self.f = _SoAFieldView(
                self.f_comp, (self.nx, self.ny, self.nz),
                self._logical_arr, self._pad_logical_arr,
            )
            self.F_comp = [ti.field(float) for _ in range(9)]
            _snode(ti.ij, self.sparse_grid, self._sparse_blk, self.nx, self.ny).place(
                *self.F_comp
            )
            self.F = _SoAFieldView(
                self.F_comp, (self.nx, self.ny, self.nz),
                self._logical_arr, self._pad_logical_arr,
            )
            # Buffer handles for the AB kernels: they take "current" and "next"
            # populations as ti.template() parameters instead of naming
            # f_comp/F_comp (see util/field_buffers.py, ab_buffers()).
            self._buf_f = FieldBuffers(self.f_comp)
            self._buf_F = FieldBuffers(self.F_comp)
            # Which buffer is canonical for the NEXT AB step (ping-pong mode
            # only; copy mode keeps f_comp canonical by construction).
            self._ab_parity = 0
        elif self.streaming_model == STREAMING_MODEL.ET:
            # Esoteric Pull (Lehmann 2022 Listing A5): single array f_comp,
            # slot layout twisted by step parity (DDF d in slot LR[d] on even
            # phase, slot d on odd phase). Same allocation as AA.
            self.f_comp = [ti.field(float) for _ in range(9)]
            _snode(ti.ij, self.sparse_grid, self._sparse_blk, self.nx, self.ny).place(
                *self.f_comp
            )
            self.f = _SoAFieldView(
                self.f_comp, (self.nx, self.ny, self.nz),
                self._logical_arr, self._pad_logical_arr,
            )
            # Start-of-half snapshot of the first interior layer: the in-place ET
            # kernel's non-wall clamp reads would otherwise race with interior cells
            # streaming into that column/row.
            self._et_strip_x0 = ti.field(float, shape=(9, self.ny))
            self._et_strip_x1 = ti.field(float, shape=(9, self.ny))
            self._et_strip_y0 = ti.field(float, shape=(9, self.nx))
            self._et_strip_y1 = ti.field(float, shape=(9, self.nx))
        elif self.streaming_model == STREAMING_MODEL.SLBM:
            # u_slbm 用 3D 索引（_flow.py 中 u_slbm[idx]/u_slbm[0,j,k]），
            # 挂 _cell_root 与宏量场共享块激活。
            self.u_slbm = ti.Vector.field(3, float)
            self._cell_root.place(self.u_slbm)
            self._slbm_nu = ti.field(float, shape=())
            self._slbm_periodic_x = False
            self._slbm_periodic_y = False

    _INFLOW_FACES = (BC_FLOW.inlet, BC_FLOW.inlet_flow, BC_FLOW.pressure_inlet)

    def _face_is_inflow(self, face):
        """Does this flow face drive fluid INTO the domain?

        Trace-time predicate (a plain Python bool, so it folds into the
        `ti.static` dispatch). The 2D twin of `LBM3DBase._face_is_inflow`: at an
        open inflow face the incoming population is PRESCRIBED (the entering fluid
        carries its own composition), so a `fixedValue` face there must not be
        extrapolated from the interior — that extrapolation re-reads what this very
        face wrote one step earlier and goes negative (measured: flags=32 at step 1).
        """
        return self.bc[face] in LBM2DBase._INFLOW_FACES

    def _init_boundary_conditions(self):
        self.bc = [BC_FLOW.periodic] * 4
        self.bc_v = [BC.periodic] * 4
        self.bc_rho = [BC.periodic] * 4
        self._wall_flag = ti.field(ti.i32, shape=(4))
        self._wall_flag.fill(0)
        # AA read-side inlined NEE (experimental, feat/aa-inline-nee): when 1,
        # wall boundary reconstruction for the even substep happens inside the
        # AA kernel (fresh non-equilibrium) instead of the post-kernel NEE pass
        # (2-substep-stale non-equilibrium → the documented half-step delay).
        self._aa_inline_nee = ti.field(ti.i32, shape=())
        self._aa_inline_nee.fill(0)
        # Diagnostic: when 1, the post-kernel even-substep wall NEE keeps
        # running even with _aa_inline_nee (overwrites the inline write) — used
        # to isolate inline-write correctness from the skip-post logic.
        self._aa_inline_nee_post = ti.field(ti.i32, shape=())
        self._aa_inline_nee_post.fill(1)
        self.v_BC = ti.Vector.field(3, float, shape=(4))
        self.rho_BC = ti.field(float, shape=(4))
        self.flow_BC = ti.field(float, shape=(4))
        # INLET_FLOW_CONTROL_NOT_IMPLEMENTED: _initialize.py seeds flow_kp=0.5 /
        # flow_ki=0.05 / flow_measure_plane=3.0 but no 2D kernel reads them, so the
        # seed drives nothing. The inflow control that actually runs is the
        # proportional relaxation in _boundary.py (a = 0.01), which does not use this
        # family; the fields are still carried because the checkpoint round-trips
        # flow_kp/flow_ki. Gate: tests/core/test_inlet_flow_control_is_not_wired.py.
        self.flow_kp = ti.field(float, shape=(4))
        self.flow_ki = ti.field(float, shape=(4))
        self.flow_error_int = ti.field(float, shape=(4))
        self.flow_measure_plane = ti.field(float, shape=(4))
        self.conv_speed = ti.field(float, shape=(4))
        self.conv_cfl = ti.field(float, shape=(4))
        self.conv_alpha = ti.field(float, shape=(4))
        self.mrt_reset_counter = ti.field(dtype=ti.i32, shape=())
        self.mrt_reset_interval = 0
        self.use_f64_mrt = False
        self.v_bc_profile = [
            ti.Vector.field(3, float, shape=(1, self.ny, self.nz)),
            ti.Vector.field(3, float, shape=(1, self.ny, self.nz)),
            ti.Vector.field(3, float, shape=(self.nx, 1, self.nz)),
            ti.Vector.field(3, float, shape=(self.nx, 1, self.nz)),
        ]
        # velocityProfile: per-face flag telling init_boundary and update_bc_kernel
        # that v_bc_profile holds a loader-installed non-uniform profile and must
        # NOT be re-flattened from the scalar v_BC.
        self.v_bc_profile_active = ti.field(ti.u1, shape=(4))
        self.rho_bc_profile = [
            ti.field(float, shape=(1, self.ny, self.nz)),
            ti.field(float, shape=(1, self.ny, self.nz)),
            ti.field(float, shape=(self.nx, 1, self.nz)),
            ti.field(float, shape=(self.nx, 1, self.nz)),
        ]
        self.sideName = ["left", "right", "bottom", "top"]
        self.UpdateBCfunc = []
        self.GetVariableFunc = []

    def _init_scalar_flags(self, isThermal, isChemical, isPoro, isRadiation):
        self.temperature = bool(isThermal) if isThermal is not None else False
        self.chemistry = bool(isChemical) if isChemical is not None else False
        self.poro = bool(isPoro) if isPoro is not None else False
        self.radiation = bool(isRadiation) and self.temperature
        self.even_step = ti.field(dtype=ti.u1, shape=())
        # Host mirrors of the step parity and the MRT reset counter: the Python
        # side is authoritative and rewrites the 0-D fields (async) for the
        # kernels that read them, so no step pays a device read (~120 us).
        self._even_step_host = False
        self._mrt_reset_host = 0
        self.specieName = []
        self.species: list[Specie] = []



    def _allocate_fields(self):
        """Allocate/free fields based on current flags (registry-driven).
        """
        for gate, create, discard in _FIELD_REGISTRY:
            if gate(self):
                create(self)
            else:
                for attr in discard:
                    if hasattr(self, attr):
                        delattr(self, attr)



    def set_temperature(self, on: bool):
        was_on = self.temperature
        self.temperature = bool(on)
        self.radiation = self.radiation and self.temperature
        self._allocate_fields()
        if not was_on and self.temperature:

            self.TS.default_init()
            self.TF.default_init()

    def set_chemistry(self, on: bool):
        """Toggle chemical reactions. Automatically allocates/frees reactions and related fields."""
        self.chemistry = bool(on)
        self._allocate_fields()
        if self.chemistry:
            if hasattr(self, "reactions"):
                # dS 必须 shapeless+place：稀疏模式下 shape=rho.shape 会生成
                # padded 稠密场，破坏稀疏布局。
                if hasattr(self.reactions, "dS"):
                    del self.reactions.dS
                self.reactions.dS = ti.Vector.field(len(self.species) + 1, dtype=float)
                self._cell_root.place(self.reactions.dS)
                self.reactions.specieNum = len(self.species)
            for specie in self.species:
                specie.default_init()

    def set_porous(self, on: bool):
        self.poro = bool(on)
        self._allocate_fields()

    def set_collision_model(self, model):
        self.collision_model = model
        self._allocate_fields()
        self._init_scalar_mrt_rates()

        if model == COLLISION_MODEL.MRT:

            if hasattr(self, "setup_mrt_rates"):
                self.setup_mrt_rates(tau=0.501)

    def _init_scalar_mrt_rates(self):
        """Initialize per-field MRT D2Q5 relaxation rates for all scalar fields.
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


    def __repr__(self):
        return self.__str__()

    def __call__(self):
        print(self)

    # Three distribution-function usage modes:
    # ❶ single DF (D2Q9 flow only): f/f_comp (AA) or F/F_comp (AB), no TF/TS/species.
    # ❷ double DF (D2Q9 flow + D2Q5 scalars g/g_comp/G/G_comp in ScalarField): adds
    #    TF, TS and species; used whenever temperature or chemistry is on.
    # ❸ no-DF (SLBM): only macroscopic ρ/u (4 floats/cell), flow rebuilds f^eq from
    #    the neighbour ρ^eq; the scalar side still uses D2Q5 g (~10-15× speedup,
    #    GPU bandwidth-bound).
    # streaming_model picks the mode: AB → ❶/❷ (dual array f→F, g→G), AA → ❶/❷
    # (single array f_comp in place), SLBM → ❸.

    @ti.func
    def tau(self, i):
        """Placeholder only — **not** overridden on the solver.

        2D keeps the flow kernel in a separate object (`self.flow`, `FlowSolver2D`),
        so the live τ is ``self.flow.tau(i)``. Nothing in the 2D step path calls
        ``LBM.tau`` (verified by grep: `_flow.py` calls ``self.tau`` on the flow
        object, `_step_sources.py` calls ``field.tau`` on scalars); the 300 is a
        loud sentinel if a future caller ever does.
        """
        return 300

    @ti.func
    def viscosity(self, i):
        """Placeholder only — the live one is ``self.flow.viscosity(i)`` (see `tau`)."""
        return 300

    @ti.func
    def eucken_dynamic_mu(self, i):
        """Dynamic viscosity [Pa·s] — the mu the Eucken gas conductivity multiplies.

        ``flow.viscosity`` returns **kinematic** ν in lattice units
        (``ν_phys*dt/dx²``), so ``*dx²/dt`` only gets back to ν_phys; the dynamic μ
        Eucken needs is ``μ = ρ_g·ν`` with the gas-state density. Without that factor
        the gas conductivity was short by ρ_g (≈1.18 for air) while
        ``fluid_diff_coefficient`` still divided by ρ_phys — which is why
        ``init_simulation`` refuses ``eucken + basis: kinematic`` Sutherland outright
        (named guard). ax multiplies by ``rho_mix`` at the same place
        (`_flow.py::_eucken_dynamic_mu`, kinds 0/1), and CONSTANT/MIXTURE had no
        equivalent guard, so those two arms were silently ρ_g too small.
        ``basis: dynamic`` is the one arm where ``viscosity()`` is already a μ.

        Single accessor for both formats keeps the shared
        ``common/_thermal_base.py::eucken_conductivity`` format-agnostic (2D
        resolves viscosity through ``self.flow``, 3D owns it directly).
        """
        nu_or_mu = self.flow.viscosity(i) * self.dx**2 / self.dt
        if ti.static(self._p_visc_basis_dynamic):
            return nu_or_mu
        return nu_or_mu * ti.max(self._rho_phys(i), EPS)

    @ti.func
    def kinetic_viscosity(self, i):
        """Kinematic viscosity in LU (ν = μ/ρ for ideal gas).
        """
        return self.flow.kinetic_viscosity(i)

    @ti.func
    def get_TF(self, i):
        """Get fluid temperature at lattice i (overridden by TemperatureField in _thermal.py)."""
        return 300

    @ti.func
    def get_TS(self, i):
        return 300

    def default_init(self):

        pass

    @ti.kernel
    def static_init_kernel(self):

        pass

    @ti.func
    def boundary_condition_nebb(self):

        pass

    @ti.func
    def boundary_condition_nee(self):

        pass

    @ti.func
    def boundary_condition_es(self):

        pass

    @ti.func
    def boundary_condition_bouzidi(self):

        pass

    def update_bc(self, t):

        pass
