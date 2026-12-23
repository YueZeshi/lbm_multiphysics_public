"""
LBM_ax._core — Axisymmetric LBM base class.

Role:
    AxialLBMBase: grid, time, field allocation (sparse _snode), EOS / viscosity
    state, and the _ScalarFieldProxy bridge that maps the shared config attribute
    names onto the flat TS_* / TF_* fields. Owns state layout; no stepping kernels.
Callers:
    __init__.py (base of the solver) and _io.py (base of AxialInput / AxialOutput).

The flow (AxialFlowSolver, _flow.py), scalar (AxialScalarSolver, _step_sources.py)
and SLBM (SlbmAxialSolver, _slbm.py) workers do NOT inherit from this base -- they
are composition objects holding a `self.LBM` handle, built by _evolution.py.
"""

import os

import numpy as np
import taichi as ti

from ..common._ibm import IBManager
from ..util.constant import EPS, OMEGA_SCALAR_MAX, TAU_MIN
from ..util.flag import (
    BC,
    BC_FLOW,
    COLLISION_MODEL,
    CONDUCTIVITY_MODEL,
    FLUID_STATE_EQUATION,
    PORO_MODEL,
    RADIATION_MODEL,
    STREAMING_MODEL,
    TEMPERATURE_PROFILE,
    THERMAL_DIFF_MODEL,
    THERMO_MODEL,
    VISCOSITY_MODEL,
    ForceModel,
)

# D2Q9 lattice constants
W9 = [4.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0]
E9 = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6]
# Axial AA "LR" (last-released) slot permutation: the definition of the layout the
# AA docstrings refer to. No code reader (the `self.lr` attribute is gone) -- if AA
# slot arithmetic ever needs it again, read it from here, not from a second copy.
LR = [0, 3, 4, 1, 2, 7, 8, 5, 6]

# D2Q5 lattice constants (scalar transport)
W5 = [2.0/6.0, 1.0/6.0, 1.0/6.0, 1.0/6.0, 1.0/6.0]
E5 = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]

# Packed block size for sparse pointer+dense allocation
_BLK = 4

def _snode(axis, sparse, blk, *shape):
    """Allocate a pointer+dense (when ``sparse``) or a plain dense SNode.

    ``blk`` is the dense leaf block size, ``shape`` the full grid dimensions.
    """
    if sparse:
        nbx = (shape[0] + blk - 1) // blk
        nby = (shape[1] + blk - 1) // blk
        if len(shape) == 2:
            return ti.root.pointer(ti.ij, (nbx, nby)).dense(ti.ij, (blk, blk))
        else:
            nbz = (shape[2] + blk - 1) // blk
            return ti.root.pointer(ti.ijk, (nbx, nby, nbz)).dense(ti.ijk, (blk, blk, blk))
    else:
        return ti.root.dense(axis, shape)


class _ScalarFieldProxy:
    """Wrapper making the raw ax fields (TF_S/TS_S) match the LBM2D/LBM3D TF/TS API.

    Exposes .S and the get_normalized_value/get_physical_value pair for app.py.
    """

    def __init__(self, S_field, v_ref, v_scale, Tambient=None,
                 radiation_surface=None, emissivity=None, exchange_surface=None,
                 exchange_coef=None, lbm=None, is_solid=False, dS_field=None,
                 fluid_radiation_surface=None):
        """Wrap a raw scalar field with physical-unit conversion helpers.

        ``lbm``/``is_solid`` bridge the common ScalarField model attributes onto the
        ax TF_*/TS_* fields (see _MODEL_ATTRS), for 2D/3D config parity.
        """
        self.S = S_field
        self._dS = dS_field
        self.v_ref = v_ref
        self.v_scale = v_scale
        self._Tambient = Tambient
        self._radiation_surface = radiation_surface
        self._emissivity = emissivity
        # Gas-phase share of the radiating surface: separate field on purpose, since
        # the solid accumulator also holds the gas S/V on porous cells (double count).
        self._fluid_radiation_surface = fluid_radiation_surface
        self._exchange_surface = exchange_surface
        self._exchange_coef = exchange_coef
        self._lbm = lbm
        self._is_solid = is_solid

    # Bridge from the attribute names the shared config loaders write (the
    # LBM2D/LBM3D ScalarField names) onto the ax temperature-model fields. A name
    # absent here is written to the throwaway proxy and silently lost.
    _MODEL_ATTRS = {
        "capacity_model": ("TS_capacity_model", "TF_capacity_model"),
        "cm": ("TS_capacity", "TF_capacity"),
        "cm_poly": ("TS_cm_poly", "TF_cm_poly"),
        "Trange": ("TS_Trange", "TF_Trange"),
        "NASA_coef": ("TS_NASA_coef", "TF_NASA_coef"),
        "thermal_diff_model": ("TS_diff_model", "TF_diff_model"),
        "cond_model": ("TS_cond_model", "TF_cond_model"),
        # Shared setters write `conductivity_model`; without this key a POLYNOMIAL
        # kappa reached the kernel as CONSTANT (the model switch was dropped).
        "conductivity_model": ("TS_cond_model", "TF_cond_model"),
        "cond_poly": ("TS_cond_poly", "TF_cond_poly"),
        # Shared setters write `cond`; `conductivity` is a METHOD in LBM2D/LBM3D, so
        # bridging only that name dropped every constant conductivity silently.
        "cond": ("TS_conductivity", "TF_conductivity"),
        "conductivity": ("TS_conductivity", "TF_conductivity"),
        "Pr": ("TS_Pr", "TF_Pr"),
        # SharedIOMixin writes the ScalarField names below; without an alias the write
        # landed on the throwaway proxy and `conductivity.type: mixture` ran as CONSTANT.
        "thermal_diff": ("TS_thermal_diff", "TF_thermal_diff"),
    }

    def __getattr__(self, name):
        # only called when normal lookup fails
        if self.__dict__.get("_lbm") is not None and name in self._MODEL_ATTRS:
            solid_name, fluid_name = self._MODEL_ATTRS[name]
            return getattr(self._lbm, solid_name if self._is_solid else fluid_name)
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in self._MODEL_ATTRS and self.__dict__.get("_lbm") is not None:
            solid_name, fluid_name = self._MODEL_ATTRS[name]
            setattr(self._lbm, solid_name if self._is_solid else fluid_name, value)
            return
        object.__setattr__(self, name, value)

    @property
    def ambient(self):
        """0-d ambient-temperature field; AttributeError before allocation."""
        if self._Tambient is None:
            raise AttributeError("Tambient not allocated (thermal fields unallocated)")
        return self._Tambient

    # Deprecated PascalCase alias (P1 migration).
    Tambient = ambient

    @property
    def radiation_surface(self):
        """(nr,nz) radiation surface field (shared set_radiation_surface API)."""
        if self._radiation_surface is None:
            raise AttributeError("radiation_surface not allocated")
        return self._radiation_surface

    @property
    def emissivity(self):
        if self._emissivity is None:
            raise AttributeError("emissivity not allocated")
        return self._emissivity

    @property
    def fluid_radiation_surface(self):
        """(nr,nz) GAS-phase radiation surface field.

        Written by ``radiationProperties.fluidExchangeSurface``; read only by the opt-in
        ax gas-phase radiation block in ``_step_sources`` (zero unless configured).
        """
        if self._fluid_radiation_surface is None:
            raise AttributeError("fluid_radiation_surface not allocated")
        return self._fluid_radiation_surface

    @property
    def exchangeSurface(self):
        if self._exchange_surface is None:
            raise AttributeError("exchangeSurface not allocated")
        return self._exchange_surface

    @property
    def exchangeCoef(self):
        if self._exchange_coef is None:
            raise AttributeError("exchangeCoef not allocated")
        return self._exchange_coef

    @property
    def dS(self):
        """Source/pending field (SharedIOMixin export surface reads TF.dS/TS.dS)."""
        if self._dS is None:
            raise AttributeError("dS not allocated")
        return self._dS

    def get_normalized_value(self, T_phys):
        """Convert physical value to normalized [0,1] lattice units."""
        return (T_phys - self.v_ref) / self.v_scale

    def get_physical_value(self, S):
        """Convert normalized lattice value to physical units."""
        return S * self.v_scale + self.v_ref


class AxialLBMBase:
    """Base class for the axisymmetric volumetric LBM solver.

    Lx / Ly are the radial / axial domain lengths [m], nz the axial cell count
    (nr = nz defaults to the same), dx / dt the grid spacing [m] and time step [s].
    """

    #: OI-15 interface-conductance mode (`thermalPropertiesSolid.interfaceConductance`),
    #: set by the config loader before the first step.  False = `gas` (2*k_g/dx,
    #: historical default, bit-identical); True = `series` (gas + solid half-cell
    #: resistance, h = 2*k_g*k_s/(dx*(k_g+k_s))).
    _solid_interface_series = False

    @property
    def strict_flow(self) -> bool:
        """Read-only: True when the solver stores strict (G = r*f) populations.

        LBM_ax has exactly one flow format, so this is False only for SLBM, which keeps no
        directional populations. Checkpoint tags and the loader's drho-consumer checks read
        it; capability probe = hasattr(lb, "strict_flow").
        """
        return self.streaming_model != STREAMING_MODEL.SLBM

    def __init__(
        self,
        Lx: float,
        Ly: float,
        nz: int,
        dx: float,
        dt: float,
        name: str = "default_LBM",
        isThermal: bool = False,
        isChemical: bool = False,
        isPoro: bool = False,
        isRadiation: bool = False,
        streaming_model: STREAMING_MODEL | None = None,
        collision_model: int = 0,
        single_buffer_aa: bool | None = None,
        enable_async_streams: bool = False,
        num_async_streams: int = 2,
    ):
        self._init_params(
            Lx,
            Ly,
            nz,
            dx,
            dt,
            name,
            isThermal,
            isChemical,
            isPoro,
            isRadiation,
            streaming_model,
            collision_model,
            single_buffer_aa,
        )

        self._init_async_streams(enable_async_streams, num_async_streams)

        self._init_fields()
        self._init_lattice()
        self.ibm = IBManager(self)  # after nr/nz + r_field exist (ax shape detect)
        from ..common._psc import PSCManager

        self.psc = PSCManager(self)
        self._init_scalar_placeholders()
        self._init_porous()
        self._init_chemistry()

    # __init__ helpers

    def _init_params(
        self,
        Lx,
        Ly,
        nz,
        dx,
        dt,
        name,
        isThermal,
        isChemical,
        isPoro,
        isRadiation,
        streaming_model,
        collision_model,
        single_buffer_aa,
    ):
        """Grid dimensions, model enums, and streaming/collision mode."""
        self.Lr = Lx
        self.Lz = Ly
        self.dx = dx
        self.dt = dt
        self.nr = int(Lx / dx) + 1
        self.nz = nz
        self.bc = [BC_FLOW.periodic] * 4
        self.bc_v = [[0, 0, 0]] * 4
        self.bc_rho = [1.0] * 4
        self.name = name
        # 真 bool，理由同 3D（``LBM3D/_core.py`` 同处注释）：None 进 ti.static() 会以
        # ``Invalid constant scalar data type: <class 'NoneType'>`` 死在某个内核行上。
        self.temperature = bool(isThermal) if isThermal is not None else False
        self.chemistry = bool(isChemical) if isChemical is not None else False
        self.poro = bool(isPoro) if isPoro is not None else False
        self.poro_model = PORO_MODEL.DARCY
        self.radiation = bool(isRadiation) if isRadiation is not None else False
        # Deliberately INCOMPRESSIBLE here while the YAML loader (flowProperties.eos)
        # defaults to compressible: every config that omits the key relies on the loader
        # default, so the two must not be "unified" toward either side without a migration
        # pass. Neither default changes the strict/plain kernels (they read no eos).
        self.eos = FLUID_STATE_EQUATION.INCOMPRESSIBLE
        # Physical gas state (opt-in; 0/off = the identity accessor).
        # `rho` is a NORMALISATION, not a gas density: it is anchored so `sp_S` and `phi` are
        # numerically equal (rho = 1 is the ax closure convention). gasState.referencePressure
        # re-enables the ideal gas law only where an EXTERNAL physical quantity becomes lattice
        # units -- today the pyrolysis mass source (OF's `div u = mdot/rho_g(T)`); see
        # `_rho_phys`. OFF by default so every archived leg stays bit-identical.
        self._gas_p0 = 0.0
        # flowProperties.gasState.sourceDensity arm: False = divide the pyrolysis mass
        # source by the carrier's CURRENT gas density (rho_lat * P0/(R T)), True = by the
        # reference density at (P0, T) only. The difference is the rho_lat factor, i.e.
        # whether a filled-up carrier throttles further injection.
        self._p_source_density_ref = False
        # Plan D arm "fixed": normalise the pyrolysis mass source by a CONSTANT reference
        # gas density P0/(R*T_ref0), so temperature can no longer create or destroy mass
        # through the injection (the rho_g(T) drift).
        self._p_source_density_fixed = False
        # Opt-in bookkeeping repair for the default `sourceDensity: local` arm:
        # write the non-FIX species source with the SAME divisor used by the
        # flow injector (rho_phys = rho_lat * P0/(R*T)), instead of lambda.
        # Default False keeps every archived leg bitwise unchanged.
        self._p_species_source_book_flow = False
        # Opt-in inert closure: treat one registered non-FIX inert species as the
        # remainder rho - sum(active phi) after macro recovery, rebuilding both
        # g/G populations in ABSOLUTE concentration units H=r*w*phi (never the
        # legacy capped Y).  Default False keeps archived legs bitwise unchanged.
        self._p_inert_closure = False
        self._inert_nonfix_idx = -1
        # flowProperties.eqSplit (the ax PRESSURE arm). False = the density arm every archived
        # leg uses, where `rho` is simultaneously the mass and the pressure carrier
        # (p = cs^2 rho, so a 140 Pa pore delta-p would need rho ~ 2.7e4). True = the SPLIT arm:
        # the zeroth moment carries Theta = p/cs^2 (free amplitude), the first momentum rho0*Theta
        # with the CONSTANT `_p_eq_rho0`. OFF by default so archived legs stay bit-identical.
        self._p_eq_split_pressure = False
        # The constant MOMENTUM-CARRIER density of the split arm -- NOT a mass: it only
        # sets the PHYSICAL PRESSURE PER UNIT Theta (p = cs^2 rho_phys u_ref^2 Theta/rho0).
        # It is also the f32 conditioning knob: at 1.4e2 Pa the f32 ulp of Theta is 5e-4,
        # i.e. 2-4 % of the momentum, so the balanced choice is rho0 ~ 5e2. 1.0 stays the
        # default because it is the identity against the density arm's scaling.
        self._p_eq_rho0 = 1.0
        # thermalPropertiesSolid.capacityReference: reaction heat normalised with the t=0
        # reference solid mass instead of rhos(t).
        self._p_capacity_ref = False
        # flowProperties.viscosity.basis (OF transport parity): False = the historical
        # KINEMATIC book (Sutherland As read straight into nu), True = the OpenFOAM book
        # where the same As is the DYNAMIC mu and _mu_lu converts it with rho_g = P0/(R T).
        # At 736/879 K the kinematic book under-predicts nu by 2.16x/2.58x.
        self._p_visc_basis_dynamic = False
        # radiationProperties.bandForm. Both forms deposit the same (a_s, lambda) blackbody
        # exchange but are NOT interchangeable: False = one-sided surface flux
        # q = eps*sigma*(a_s*lambda/dx)*(Tamb^4 - T^4); True = volumetric absorption
        # q = 4*a_s*sigma*(Tamb^4 - T^4), the P1 driver (2.67x at lambda/dx = 1.5). Default
        # False keeps every archived leg bit-identical.
        self._p_rad_volumetric = False
        # Gas-phase radiation (2D/3D parity). Armed by
        # `radiationProperties.fluidExchangeSurface` in app._load_radiation_props, which
        # also writes TS_fluid_radiation_surface on the fluid complement of the solid mask.
        # Compile-time, so the ax gas block is eliminated when off.
        self._fluid_radiation_active = False
        self._p_rho_g_ref = 0.0            # kg/m3, P0/(R*T_ref0); 0 = arm off
        self._gas_R = 0.0             # J/(kg K), the carrier gas
        # Reference temperature [K] of the AFFINE pressure map p = P0 + k(rho-1),
        # k = rho_ref u_ref^2/3 with rho_ref = P0/(R T_ref): the temperature at which
        # rho = 1 IS the gas at (P0, T_ref). 0 = not declared; only
        # `basic.pressureEvolution` needs it, and it raises without it.
        self._gas_T_ref = 0.0
        # 产气体积源投影：False = OFF（缺省，核语句序列零接触 ⇒ 归档/战役腿逐位不变）。
        # True = 注入后跑 Jacobi-Poisson 投影（∇·(ρ∇φ)=d，δu=∇φ 以 Guo 二阶形式写回
        # G_buffer），使 div(ρu) 逐步携带本步注入体积（否则热腿产气源过载压强载体）。
        # φ 场在 setter 里惰性分配（setter 一定在 ti.init 之后被 loader 调用）。
        self._pyro_projection = False
        self._pyro_projection_iters = 300
        self._pyro_phi = None
        self._pyro_phi_new = None
        self._pyro_demand = None
        # Which demand the projection satisfies: 'residual' is the archived
        # d = drho - div(rho u); 'source' projects only this step's injection.
        # The residual demand is ~470x the gas source on a driven duct and its all-Neumann
        # solve cannot fix the boundary flux, so the two writers amplify to NaN.
        self._pyro_projection_demand = "residual"
        # Pore-gas thermal expansion as a DIVERGENCE demand (not a mass source). Requires
        # demand='source', else the residual form would cancel the expansion it adds.
        self._pyro_expansion = False
        self._pyro_T_prev = None
        # Drag capacity on the demand: hand the flow only the volume the local Darcy rate
        # can carry this step, 1/(1 + beta/2). It is exactly 1 without porous drag, so it is
        # inert on non-porous legs -- and it is NOT the amplitude control for the expansion
        # arm. Ruler: scripts/experiments/ax_expansion_drive_census.py.
        self._pyro_projection_mobility = False
        # Which z faces have a BC-prescribed velocity (Dirichlet phi) rather than a wall
        # (Neumann phi); set by the loader after set_pyro_projection.
        self._pyro_open_zmin = False
        self._pyro_open_zmax = False
        self.force_term_model = ForceModel.GUO
        self.viscosity_model = VISCOSITY_MODEL.NONE
        # Opt-in mass-conserving outlet_convective closure (compile-time dispatch).
        # OFF preserves the anchor-free historical outlet used by the jet family;
        # ON routes convective faces through open_z_missing_pop_bc so a strong
        # Darcy drag cannot pump the domain mass without bound. Set before the
        # first step by basic.outletConvectiveMassConserving.
        self._outlet_convective_mass_conserving = False
        # Immersed-boundary method (2D/3D parity): IBManager is created in __init__ AFTER
        # _init_fields (needs nr/nz + r_field for the ax shape detection).
        self.ibm = None
        self._has_ibm = False
        self._has_psc = False
        # Validate the enum-typed knobs at construction: the kernels dispatch with
        # `if ti.static(model == X) ... else <other>`, so an out-of-range value would
        # silently run the else branch (BGK) forever. Raw ints are coerced to the enum.
        if collision_model is None:
            collision_model = COLLISION_MODEL.BGK
        else:
            try:
                collision_model = COLLISION_MODEL(collision_model)
            except ValueError:
                raise ValueError(
                    f"unknown collision model {collision_model!r}; "
                    f"expected {[m.name for m in COLLISION_MODEL]}"
                ) from None
        self.collision_model = collision_model
        self.s_mrt = ti.field(float, shape=(9))
        # Wang-Guo-Zheng (2010) MRT rates, reference only for the opt-in set_mrt_rates_wang().
        # Independent ghost rates stay unusable on the axis row (i = 0): the geometric factor
        # (cs^2/r_lu)(1 - 2 sf u_r/r_lu) has no finite limit there. _sync_mrt_shear_rates()
        # overwrites these with all-omega on first step.
        _wang_rates = (0.0, 1.1, 1.0, 0.0, 1.2, 0.0, 1.2, 1.0, 1.0)
        for _k in range(9):
            self.s_mrt[_k] = _wang_rates[_k]
        self._mrt_use_wang = False  # opt-in: True restores published ghost rates
        # Axis-row (i = 0) regular source (section 5.3). OFF keeps every all-omega lane
        # bit-identical to BGK.
        self._mrt_axis_regular = False
        self.s_mrt_q5 = ti.field(float, shape=(5))
        self.s_mrt_q5[0] = 0.0
        self.s_mrt_q5[1] = 0.0
        self.s_mrt_q5[2] = 0.0
        self.s_mrt_q5[3] = 0.0
        self.s_mrt_q5[4] = 0.0
        if streaming_model is not None:
            self.streaming_model = streaming_model
        else:
            self.streaming_model = STREAMING_MODEL.AB
        self.sparse_grid = False
        inferred_single_buffer_aa = self.streaming_model == STREAMING_MODEL.AA
        if single_buffer_aa is None:
            self._single_buffer_aa = inferred_single_buffer_aa
        else:
            self._single_buffer_aa = bool(single_buffer_aa)
            if self._single_buffer_aa != inferred_single_buffer_aa:
                raise ValueError(
                    "single_buffer_aa must match STREAMING_MODEL.AA "
                    "(True for AA, False for AB/SLBM)"
                )
        self._sparse_blk = _BLK
        # Source mass-moment projection -- research hook, default OFF: subtract sum(S)*w9[k]
        # per cell, exactly mass-neutral, momentum preserved to first order.
        self._source_mass_projection = False
        # Pyrolysis gas mass source on the strict path: the chemistry writes net gas
        # production into drho and the flow ALWAYS consumes it -- a reactive strict case
        # that never reads it drops all produced gas from continuity. There is no OFF
        # switch: the old pyroMassSource: false arm was a non-conservative dead store.
        # Compile-time: the block is statically removed when chemistry is off.
        # Enthalpy companion: gas born in a cell carries its birth (solid) temperature, so
        # TF is credited T_s*drho/rho on the same step.
        self._pyro_mass_enthalpy = True

        # C2: density basis of the DERIVED fluid thermal diffusivity -- the lattice field
        # (archived, default) or _rho_phys = rho_lattice*P0/(R*T). False keeps every archived
        # leg bitwise identical.
        self._fluid_diff_density_basis_physical = False

        # P1 arm: solid thermal-conduction capacity book. The solid sources all use the
        # INSTANT cp_s*rhos(t), but the DERIVED solid diffusivity froze its denominator to
        # rhos_ref, so one leg mixes two books (736 K: rhos ~ 129 vs rhos_ref 630).
        # False = reference (archived, default); True = instantaneous rhos[i, j].
        # Gate: tests/axisym/test_ax_thermal_books.py.
        self._solid_diffusivity_density_instantaneous = False

        # Gas capacity volume book: count the PORE volume (eps = 1 - solid) or the whole
        # cell? The physical capacity is cp_f*rho_g*eps; the old book read cp_f*rho_lattice as
        # if the cell were all gas, overestimating gas thermal inertia by 1/eps (2.5x at
        # eps = 0.4). DEFAULT True (the old False was a parameter ERROR, not a modelling
        # choice). `basic.fluidCapacityVolumetric: false` restores the archived book.
        self._fluid_capacity_volumetric = True

        # P2 arm: gas capacity density book. `fluid_capacity` (shared by the LTNE gas-side
        # exchange and the gas reaction heat) reads cp_f*rho_lattice, which is NOT the gas mass
        # once gasState publishes rho_phys = rho_lattice*P0/(R*T) (736 K: 0.46362). False =
        # lattice (archived, default); True = _rho_phys; requires gasState, else _rho_phys is
        # the identity. Gate: tests/axisym/test_ax_thermal_books.py.
        self._fluid_capacity_density_physical = False
        # Tortuosity divisor on the gas diffusivity (1.0 = archived behaviour), from
        # DSH_AX_PORE_TORTUOSITY. The capvol branch also carries a convention switch: True
        # (default) D = k/(cp*rho*(1-solid)) = k/(cp*rho*phi), OF's gas alpha (0.98x OF at
        # 879 K); False D = k/(cp*rho), i.e. 2.5x SMALLER at eps = 0.4 (A/B only).
        self._capvol_diffusivity_keeps_eps = os.environ.get(
            "DSH_AX_CAPVOL_KEEPS_EPS", "1") == "1"

        # Recompute rhos from the solid FIX species sum every evo_refresh_interval steps
        # (DSH_AX_REFRESH_RHOS, ON by default). Three heat books divide by it, so it must track
        # the burning solid; _io.seed_rhos_refresh_envelope() supplies the solid mask when the
        # config declares no evolution zone. Gate: tests/axisym/test_ax_rhos_refresh_reach.py.
        self._ab_refresh_rhos = os.environ.get(
            "DSH_AX_REFRESH_RHOS", "1") == "1"

        self._ab_pore_tortuosity = float(
            os.environ.get("DSH_AX_PORE_TORTUOSITY", "1.0"))
        # Wall-stamp mass projection, default ON: the NEES stamp's H-sum matches physical
        # outflow only on the linear rest profile, so under Darcy drag the mismatch drains the
        # domain H-total linearly. ON rescales the three stamped slots to the wall cell's
        # outward post-collision H-sum (`wallMassProjection: false` keeps the archived stamp).
        self._wall_mass_projection = True
        # Axis-row physical drag -- research hook, default OFF: use the axial component only,
        # because the raw radial moment is seed-polarized at i = 0 while ur(0) = 0 by symmetry.
        self._axis_drag_physical = False
        # Drag velocity convention, default ON. The momentum reconstruction forces the raw radial
        # moment to -1/(6 r_lu) at the symmetric steady state, so drag built from that moment
        # inflates every inner row. ON makes drag act on ur = (u0r + 0.5*a_r + s)*f,
        # s = 1/(6 r_lu), f = r_lu/(r_lu + tau_paper/3). Constructor default stays False: the
        # h300 configs ride it, so a flip would move published anchors silently.
        self._drag_seed_compensation = False
        # Exact-exponential Darcy integrator -- research switch, default OFF. The algebraic
        # implicit solve u = v/(1+beta/2) with the Guo half-shift realizes (1-beta/2)/(1+beta/2),
        # which is NEGATIVE once beta > 2: the momentum reflects instead of damping. exp(-beta)
        # is the exact per-step decay, always in (0,1], same Darcy fixed point. Promotion was
        # rejected: the expint leg still goes NaN on the shipping floor.
        self._drag_exact_expint = False
        # Outer-wall closure for the strict AB path (compile-time, set via set_wall_bc BEFORE
        # the first step -- the branch is baked in at kernel compile): 0 = "nees" paper
        # Eq.(48)-(50) ghost-node NEE (default), 1 = "bb" halfway bounce-back, 4 = "neen"
        # node-radius G-consistent variant, 5 = "neebn" link-wise variant. The ghost-radius
        # "nee"/"neeb" modes 2/3 were removed: their mixed rw/r_iw weights were a mass source.
        self._wall_bc_mode = 0
        # Axis treatment: 0 = specular (exact symmetry map of the transformed
        # equation, default), 1 = full reversal "bb" — WRONG symmetry (kills
        # axial momentum crossing the axis), kept only as a control experiment.
        self._axis_bc_mode = 0
        # Experimental Guo half-step macro correction.  Keep OFF by default
        # while separating canonical Guo forcing from the ax viscosity study.
        self._guo_half_step_momentum = False
        # Injection weight of the unshifted-velocity Guo force path (SLBM). The (1-omega/2)
        # margin is neutral only when the equilibrium sits at the SHIFTED velocity; with the raw
        # first moment it is a pure loss -- force-driven flow spins up ~10x too slowly. True
        # takes the weight to 1.0. Default False keeps the archived SLBM amplitude
        # bit-identical; the strict Guo2009 format builds the shift into its own source.
        self._force_full_weight = False
        # ── 定向开口 z 面的输运标量闭合 = 标准路径，没有开关（2026-11-15 折入）──
        # 历史上有三个开关在这里叠着：`openZScalarBC`（透明缺失种群重建）、
        # `openZScalarSecondOrder`（重建的一阶/二阶形式）、
        # `scalarOutflowIncomingOnly`（物种侧的另一个竞争闭合）。折入的理由是
        # 它们**事实上都只有一个取值**，所谓「另一个分支」是缺陷而不是模型：
        #
        #   · `openZScalarBC` 在 279 个声明它的配置里**全部是 true**，0 个 false。
        #     false 的含义是：流送是 pull，域外到达的那个槽没有写入者
        #     （swap 之后 g[q_miss] 恒为 0），面列的宏观由一份永久亏空的库存
        #     里恢复 ⇒ 恒定冷汇（h300 生产腿实测出口 350 K vs 场内 688 K），
        #     且 zeroGradient 在 sync 里被映射成 periodic（no-op）。没有精确的
        #     守恒闭合可解（D2Q5 的 z 面自由度 1，流场侧 3），所以它不是
        #     「另一种离散」，而是缺一个边界条件。
        #   · `openZScalarSecondOrder` 的 false 分支写一阶平衡
        #     r·w·φ·(1+3e_z u_z)，而碰撞松弛向完整的二阶 D2Q5 平衡 ⇒ 差额是
        #     边界格上 O(Ma²) 的每步标量源，表现为虚假的面冷却。实测面亏空
        #     −8.55 → −2.73 K @15 s、−10.56 → −5.26 K @60 s，冷格退出边界列。
        #     一阶读数是**死的**，不该再作为回归基准引用。
        #   · `scalarOutflowIncomingOnly` 是同一想法的物种专用前身（只补 q4、
        #     保留已出流种群），只是把 φ 取邻居而不是本格。TF 从来没有这一支，
        #     于是同一个面在 TF 和物种上跑两套闭合。ZH 版是通用形式（两个面、
        #     TF + 全部物种），且静止极限更严：ZH I/I0 = 1.0000（精确无通量
        #     不动点）vs incoming-only 1.003485。
        #
        # 折叠后的判据是**逐标量的 BC 类型**，不是全局标志：
        #   面 = 流向的定向开口 z 面（`_Z_FACE_DIRECTED`）
        #   且 该标量在此面是 zeroGradient（fixedValue 面是真水库，仍走
        #   整列重播种 —— 旧开关是全局的，armed 时会把 Dirichlet 入口一起
        #   改成 ZH，是一个此前没人踩到的潜伏缺陷）。
        # 值型 BC 在**入流**侧优先（zeroGradient 镜像照旧施加），通量型闭合
        # 在**出流**侧优先（出口列不镜像，见 `apply_scalar_BC`）。
        # 编译期：`ti.static` 把上面的判据烤进 kernel。
        # 只在 AB 上成立（AA 的原地子步读反序 LR 布局，重建写 g_comp[q_miss]
        # 会有一半时间看不见），而树里没有任何配置声明 `streaming: aa`。
        # ── 内边界气固界面（收口锥/致密壁 = solid>=1 的内部几何）──────────
        # 这里修的是一个结构性缺陷：输运层的 TF 分布从来没有 `solid` 障碍判据
        # （`_ab_scalar_stream` 只处理域界/周期面/开口面），所以气相温度分布
        # 会**直接穿过**石英锥壁，以 alpha_g 而非 alpha_s 扩散。实测
        # (configs/ax_qz350_full_physics.yaml, 1000 K 壁)：锥内 TF 976–996 K
        # 而 TS 956 K，即壁里躺着一层「幽灵气相」。流场侧早已有正确做法
        # (`_flow.ab_step_fluid` 的 `solid>=1 → opp[k]` half-way bounce-back)，
        # 标量侧缺同一分支。
        #
        # 这条界面现在是**标准路径**，没有开关（2026-11-15 折入）：
        #   · 壁：TF/物种分布的流入/流出一律不过 solid>=1 界面——邻居侧反弹、
        #     本格出流丢弃，于是固相区内没有气相，壁面在热学上是「墙」而不是
        #     「洞」。TF_S 在 solid>=1 格上镜像 TS_S（换成 TF 的归一化），下游
        #     读 TF_S 的化学/物性/浮力因此看到固相温度而不是 0。
        #   · 面通量：bounce-back 给不了热流，界面本身会变成绝热。热流由
        #     q=h·A·(Tg−Ts)·dt 在气/固两侧各记一笔（同一函数、同一入参），
        #     所以能量逐位守恒。体积式换热在 solid=1 处**结构上恒为零**
        #     （`fluid_capacity` 的 max(1-solid,0)=0 ⇒ a=∞ ⇒ dH=0），所以这条面
        #     通量不是重复计入，而是唯一的通道。
        # 两者都只在 solid>=1 存在时才有非零作用 ⇒ 没有固相的配置逐位不变。
        #
        # 界面换热系数 [W/(m²K)]，可选覆盖。<0 = auto = 2*k_g/dx（气侧半格导热，
        # 即「界面无附加接触热阻」的共轭限；1 mm 石英壁的固相热阻在
        # dx=0.5 mm 下只占 2%）。
        self._solid_gas_h = -1.0

    def _init_async_streams(self, enabled: bool, num_streams: int):
        """Initialize the CUDA async stream manager (no-op unless the backend is CUDA).

        Args: enabled (default False for safety), num_streams (capped at 4).
        """
        from ..util.async_stream_manager import AsyncStreamManager

        if enabled and ti.containing_arch_is_cuda():
            try:
                self._async_mgr = AsyncStreamManager.from_dict({
                    'enabled': True,
                    'num_streams': min(num_streams, 4),
                })
                self._enable_async = True
                print(f"[AxialLBMBase] Async stream manager initialized with {self._async_mgr.config.num_streams} streams")
            except Exception as e:
                print(f"[AxialLBMBase] Failed to init async streams ({e}), falling back to synchronous")
                self._async_mgr = None
                self._enable_async = False
        else:
            self._async_mgr = None
            self._enable_async = False

    @property
    def nx(self):
        """Radial cell count alias: ax fields are stored as (nr, nz).

        Kept for the generic 2D/3D-shaped access paths (app.py, DPM, neighbor_table) that
        read ``lb.nx``/``lb.ny``.
        """
        return self.nr

    @property
    def ny(self):
        """Axial cell count alias: ax fields are stored as (nr, nz).

        Kept for the generic 2D/3D-shaped access paths (app.py, DPM, neighbor_table) that
        read ``lb.nx``/``lb.ny``.
        """
        return self.nz

    def _init_fields(self):
        """Macroscopic fields, flow distributions, and radial coordinate."""
        self.rho = ti.field(float, shape=(self.nr, self.nz))
        self.v = ti.Vector.field(3, float, shape=(self.nr, self.nz))
        # Raw first-moment velocity before optional Guo half-step reporting.
        self.v_raw = ti.Vector.field(3, float, shape=(self.nr, self.nz))
        self.drho = ti.field(float, shape=(self.nr, self.nz))
        self.max_v = ti.field(float, shape=())
        self.max_T = ti.field(float, shape=())
        self.G_comp = ti.Vector.field(9, float)
        _snode(ti.ij, self.sparse_grid, self._sparse_blk, self.nr, self.nz).place(self.G_comp)
        # True AA memory mode allocates only one full D2Q9 lattice. Compatibility
        # placeholders have one cell so legacy methods can still compile but
        # strict one-field kernels never address them.
        _buffer_shape = (1, 1) if self._single_buffer_aa else (self.nr, self.nz)
        self.G_buffer = ti.Vector.field(9, float, shape=_buffer_shape)
        self.G_buffer2 = ti.Vector.field(9, float, shape=_buffer_shape)
        # Diagnostic-only radial wall pair probes: slots map q=(1,5,8). The MEM readout
        # computes the delta host-side from these two.
        self.wall_pair_out = ti.Vector.field(3, float, shape=(self.nz,))
        self.wall_pair_ref = ti.Vector.field(3, float, shape=(self.nz,))
        # O(nz) boundary scratch for strict one-population-field AA. This is not
        # a second lattice population buffer; it stores only finalized outer
        # wall incoming links between collision and in-place AA permutation.
        self._aa_wall_post = ti.Vector.field(9, float, shape=(self.nz,))
        # Emission twin of _aa_wall_post. aa_prepare_wall_twisted writes here -- never into
        # _aa_wall_post -- so the stamp phase B's wall-row collision CONSUMES stays the one
        # the PREVIOUS phase emitted: AB's halfway one-step reflection delay. The freshly
        # computed stamp only feeds the scatter overwrite of the wall row's inward slots.
        self._aa_wall_post_emit = ti.Vector.field(9, float, shape=(self.nz,))
        self.r_field = ti.field(float, shape=(self.nr,))
        for i in range(self.nr):
            self.r_field[i] = (i + 0.5) * self.dx
        # velocityProfile (config/_velocity_profile.py): per-cell inlet velocity profiles.
        # Only the axial faces (2 = z=0, 3 = z=L) carry a meaningful profile -- face 0 is the
        # symmetry axis, face 1 the wall -- and the profile varies along the radius (index i),
        # exactly like the 2D/3D v_bc_profile varies along a face's tangential grid.
        # `v_bc_profile_active` keeps a non-uniform profile from being ignored in favour of
        # the scalar bc_v.
        self.v_bc_profile = [
            ti.Vector.field(3, float, shape=(self.nr,)) for _ in range(4)
        ]
        self.v_bc_profile_active = ti.field(ti.u1, shape=(4))
        self.ext_f = ti.Vector.field(3, float, shape=())
        # Thermal pressure coupling (T -> p -> flow): the key is name-rejected on ax, but
        # the field and the kernel block stay on purpose -- deleting them changes no
        # arithmetic, yet it moves the archived thermal legs (the axis-row radial mode
        # amplifies a 1.6e-9 seed to 9e-3 in 130 steps).
        self._thermal_T_ref = ti.field(float, shape=())
        # Under-relaxation of the pyro volume-source projection's correction `du = grad(phi)`.
        # 1.0 is the historical full correction (`1.0 * x == x`, so the default path stays
        # bit-identical); the loader's `basic.pyroVolumeProjectionRelaxation` lowers it when the
        # discrete div/grad pair has a loop gain above one (see `ab_pyro_projection_apply`).
        self._pyro_projection_alpha = 1.0
        # Explicit absolute-pressure / real-gas-density ledger (`basic.pressureEvolution`).
        # OFF is the historical caliber: `_rho_phys` is then the rho*P0/(R*T) map and
        # nothing reads the pressure scratch fields.  Armed, `_rho_phys` answers with
        # the SOLVED rho_g = p/(R_mix T) (LBM_ax/_pressure.py) and the pyrolysis
        # injector gives the newborn gas the local velocity.
        self._pres_on = False
        self._pres_source_momentum = False
        self.tol = EPS
        self.visco = 1.0 / 6.0
        # `geometry.<zone>.fixedWall` (same contract as 2D/3D): solid>=1 cells next to gas
        # are pinned at fixed_wall_temperature and act as an infinite-capacity reservoir.
        # The gas side is coupled by `_stamp_fixed_wall_temperature` (analytic_wall_heat);
        # both sides are excluded from the interface channel to avoid double counting.
        self.is_fixed_wall = ti.field(ti.i8, shape=(self.nr, self.nz))
        self.fixed_wall_temperature = ti.field(float, shape=())
        self._fixed_wall_count = 0
        self._fixed_wall_k = 0.0

    def _init_lattice(self):
        """D2Q9/D2Q5 lattice constants and direction tables."""
        self.e9 = ti.Vector.field(3, ti.i32, shape=(9))
        self.w9 = ti.field(float, shape=(9))
        self.e5 = ti.Vector.field(3, ti.i32, shape=(5))
        self.w5 = ti.field(float, shape=(5))
        w9_np = np.array(W9, dtype=np.float32)
        self.w9.from_numpy(w9_np)
        e9_np = np.array([(x, y, 0) for x, y in E9], dtype=np.int32)
        self.e9.from_numpy(e9_np)
        w5_np = np.array(W5, dtype=np.float32)
        self.w5.from_numpy(w5_np)
        e5_np = np.array([(x, y, 0) for x, y in E5], dtype=np.int32)
        self.e5.from_numpy(e5_np)
        self.opp = ti.Vector(OPP)
        self.spec_r = ti.Vector([0, 3, 2, 1, 4, 6, 5, 8, 7])

    def _init_scalar_placeholders(self):
        """Temperature/scalar field placeholders and BC arrays."""
        self._scalar_fields_allocated = False
        self.TF_v_ref = 300.0
        self.TF_v_scale = 2000.0
        self.TS_v_ref = 300.0
        self.TS_v_scale = 2000.0
        self.TF_capacity = 1000.0
        self.TS_capacity = 1500.0
        # Capacity / conductivity / diffusivity models (shared 2D/3D parity): CONSTANT
        # (default), POLYNOMIAL (Horner), NASA7 (Cp/R 7-coeff), MIXTURE (per-species weighted
        # -- solid only). Model fields mirror common _thermal_base so the heat-exchange /
        # radiation / reaction-heat normalisation can use temperature-dependent cp.
        self.TF_capacity_model = THERMO_MODEL.CONSTANT
        self.TS_capacity_model = THERMO_MODEL.CONSTANT
        self.TF_cm_poly = [0.0] * 5
        self.TS_cm_poly = [0.0] * 5
        self.TF_Trange = [300.0, 1300.0, 0.0]
        self.TS_Trange = [300.0, 1300.0, 0.0]
        self.TF_NASA_coef = [[0.0] * 7 for _ in range(2)]
        self.TS_NASA_coef = [[0.0] * 7 for _ in range(2)]
        # Diffusivity / conductivity models: CONSTANT by default; DERIVED computes
        # D = k(T)/(rho*cp(T)) from the conductivity (CONSTANT or POLYNOMIAL) and the capacity
        # model, i.e. temperature-dependent transport like LBM2D/LBM3D.
        self.TF_diff_model = THERMAL_DIFF_MODEL.CONSTANT
        self.TS_diff_model = THERMAL_DIFF_MODEL.CONSTANT
        self.TF_cond_model = CONDUCTIVITY_MODEL.CONSTANT
        self.TS_cond_model = CONDUCTIVITY_MODEL.CONSTANT
        self.TF_cond_poly = [0.0] * 5
        self.TS_cond_poly = [0.0] * 5
        # Eucken gas conductivity (OpenFOAM sutherlandTransport parity).
        # `TF_cond_model == CONDUCTIVITY_MODEL.EUCKEN` is the switch the kernel reads;
        # `TF_eucken`/`_eucken_mode` keep the host-side reference bound
        # (`_io._reference_conductivity` / `_reference_dynamic_mu_mix`) honest.
        self.TF_eucken = False
        self._eucken_mode = False
        # NASA7 fluid-capacity band actually declared by the config: [Tmin, Tmid, Tmax].
        # `TF_Trange` alone cannot answer "was a full 3-point band given?" -- its default is
        # a 3-list too.
        self.TF_NASA_ranges = [200.0, 1000.0, 5000.0]
        # flowProperties.viscosity.type=mixture (per-species viscosity records, `_sp_visco`):
        # the dynamic-Sutherland flag is set by `validate_viscosity_mixture()` after the species
        # block is loaded and read by `ti.static` in `_flow._mu_lu`, i.e. it must be final
        # before the first step.
        self._viscosity_mixture_dynamic = False
        self._viscosity_has_dynamic_species = False
        # Prandtl number (fluid): D = ν/Pr under the PRANDTL diffusivity model.
        self.TF_Pr = 0.71
        self.TS_Pr = 0.71  # placeholder for the proxy bridge (solid uses DERIVED)
        # Rosseland radiative conduction (3D parity): k_rad = 32σ·dp·T³/(9(1−ε))
        # added to the solid conductivity under the ROSSELAND radiation model.
        self.TS_rosseland_model = False
        self.TS_rosseland_particle_dp = 0.0
        # Per-species solid properties for the mass-fraction-weighted mixture models
        # (Zuk Table 3: x_s = Σ_k Y_s,k·x_s,k; values from Zuk Table 6: moisture 4200/0.58,
        # wood 2400/0.25, char1 1500/0.2, char 1500/0.2). Set via
        # thermalPropertiesSolid.solidCp / solidCond (dict name->value); `_fix_cp` /
        # `_fix_cond` are the same table flattened onto sp_FIX_S order by _rebuild_fix_props().
        self.TS_species_cp = {
            "moisture": 4200.0, "wood": 2400.0, "intermediate": 1500.0, "char": 1500.0,
        }
        self.TS_species_cond = {
            "moisture": 0.58, "wood": 0.25, "intermediate": 0.2, "char": 0.2,
        }
        self._fix_cp: list[float] = []
        self._fix_cond: list[float] = []
        # Per-species solid conductivities (W/mK) for the composition-weighted effective k
        # of the DERIVED solid diffusivity. OpenFOAM solves one energy equation PER PHASE
        # with its own K (wood 0.341, char 0.156, both x(1-eps) -> 0.2046 / 0.0936); a single
        # k cannot make the char shell insulating, which is why the ax radial profile sits
        # ~12 % flatter than OF's during devolatilisation. Inactive until
        # `thermalPropertiesSolid.solidK` is configured (single-k path stays bit-identical).
        # 与上面的 MIXTURE 表是两条独立路径：solidK = DERIVED 分支里按相覆写 k，同配时后写生效。
        self.TS_k_species_active = False
        self.TS_k_wood = 0.0
        self.TS_k_inter = 0.0
        self.TS_k_char = 0.0
        # Scale k by the solid fraction (k *= solid/solid0). Now a **no-op**: the DERIVED
        # denominator is the FROZEN `rhos_ref`, so alpha = k/(cp*rhos_ref) is already OF's
        # K_/(rho_int*Cp) invariant. Arming it would multiply k by (1-phi) with the denominator
        # fixed, so alpha collapses with conversion (measured 1.084e-7 -> 2.168e-8 m2/s).
        # Kept only for config compatibility. Requires porosityEvolution (solid0 snapshot).
        self.TS_derived_k_solid_fraction = False
        self.TS_conductivity = 0.20487  # default solid k (W/mK); set via set_solid_conductivity
        # ^ CALIBRATED PLACEHOLDER, not a generic default: 0.20487 = Zuk/Park wood k=0.341
        # x (1-eps=0.6), the 688K macro-TGA family's value. A fallback only when no explicit
        # solid conductivity is configured; never treated as physics.
        self.TF_conductivity = 0.0258  # default fluid k (W/mK); set via config conductivity
        # (no TS_shapeFactor: ax has no kernel reader for a solid shape factor, and any future
        # wiring would silently multiply physics by zero. The config loader now gets an
        # explicit NotImplementedError from SharedIOMixin.set_solid_shape_factor.)
        self.TS_radiation_model = 0
        self.TS_isRadiation = False
        self.bc_TF = [BC.periodic] * 4
        self.bc_TS = [BC.periodic] * 4
        self.bc_sp = []
        self.sp_bc_val = []  # per-non-FIX-species BC value field (shape 4) — species fixedValue boundary
        # Porous equilibrium convention: False (default, archived parity) = the second-order
        # term carries the 1/eps amplification (rho*u*u/eps); True = the superficial-velocity
        # equilibrium (no 1/eps), the derived fix for the porous-advective blow-up (the 688 K
        # uncapped burst died in exactly this mode). Compile-time; set before the first step().
        self.porous_eq_superficial = False
        # Conservative face-flux solid conduction is unconditional on AB thermal
        # (AGENTS L23 / audit 5.60, 5.67).  The D2Q5 shadow keeps running and is
        # re-seeded from the FV state every step, exactly as in 3D.
        self.solid_conduction_floor_factor = 3.0e-3
        self.solid_fv = None

        # PD arm (the superficial/seepage book): the three eps multiplications in
        # `_flow._acceleration` (a *= eps, beta = eps*nu*dc, gamma = eps*fc). False = body drive
        # and both drag coefficients superficialised; True = seepage book (none multiplies eps).
        # The equilibrium's 1/eps is a SEPARATE switch (`porous_eq_superficial`); an A/B leg flips
        # both. Compile-time, set by flowProperties.porousMomentumBook.
        # Gate: tests/axisym/test_ax_porous_momentum_book.py.
        self._porous_momentum_seepage = False
        # Species diffusion constitutive form: "concentration" (flux -D grad phi, the historical
        # ax behaviour) or "mass_fraction" (flux rho*D grad Y -- the 2D form: collision-side
        # Y·grad rho correction + fraction-form F_des radial booking). Compile-time (baked at
        # trace); set via chemicalProperties.diffusionForm.
        self.species_diffusion_form = "concentration"
        self.bc_TF_val = ti.field(float, shape=(4))
        self.bc_TS_val = ti.field(float, shape=(4))
        self._sp_BC_map = []
        self.even_step = ti.field(int, shape=())
        # Vestigial: the legacy AA scalar substep flag. The legacy AA scalar transport was
        # removed; the field is kept allocated so existing checkpoint archives keep loading.
        self._scalar_even = ti.field(int, shape=())
        self.t = ti.field(float, shape=())
        self.TF_delay = ti.field(float, shape=())
        self.TS_delay = ti.field(float, shape=())
        self.s_mrt_q5_TF = ti.field(float, shape=(5))
        self.s_mrt_q5_TS = ti.field(float, shape=(5))

    # one-shot advisories / load-time guards (single once mechanism)
    # One registry instead of one lazily-created `_xxx_checked` bool per check: one place to
    # audit "what fires once, on what trigger". NOT a silent-degradation valve -- each caller
    # still names its gate explicitly and the fired set is per-solver-instance. Do NOT move a
    # raising guard behind a warning here: raise-before-first-kernel is load-bearing.
    def _fire_once(self, key: str) -> bool:
        """Claim ``key``; return True the first time (caller runs the body).

        Lazily creates the registry so it works regardless of which __init__ slice runs first;
        it is not serialized (survives checkpoint import).
        """
        fired = getattr(self, "_fired_advisories", None)
        if fired is None:
            fired = set()
            self._fired_advisories = fired
        if key in fired:
            return False
        fired.add(key)
        return True

    def _init_porous(self):
        """Porous media fields."""
        self.solid = ti.field(float, shape=(self.nr, self.nz))
        self.coefDarcy = ti.field(float, shape=(self.nr, self.nz))
        self.coefForchheimer = ti.field(float, shape=(self.nr, self.nz))
        self.rhos = ti.field(float, shape=(self.nr, self.nz))
        # Frozen copy of `rhos` at t = 0: the apparent bulk density the solid thermal
        # properties were tabulated at (Zuk Table 6 pairs k = 0.25 with rho_app = 630 at
        # eps = 0.4). The `derived` solid diffusivity divides by THIS, not by the evolving
        # `rhos`: OF composes k as K_*(1-phi) and storage as rho*Cp*(1-phi), so (1-phi)
        # cancels and alpha_s = K_/(rho_int*Cp) is an INTRINSIC CONSTANT
        # (0.2046/(630*1800) = 0.341/(1050*1800) = 1.804e-7 m2/s). The instantaneous `rhos`
        # would lift alpha by 1/(1-phi), 6.6x at this family's endpoint.
        self.rhos_ref = ti.field(float, shape=(self.nr, self.nz))
        # Porosity evolution (initialCondition.solid.particle.porosityEvolution): OFF (default) =
        # `solid` is a static initial mask. ON = after each chemistry dS the solid fraction is
        # recomputed from the remaining solid-phase species density, solid = rho_sol / rho_matrix
        # with rho_matrix = rho0/(1-eps0), so `_porosity` (Darcy beta, porous geq) and `rhos` evolve
        # together (Zuk Eq.24 family: eps 0.4 -> ~0.84 over full pyrolysis). `solid0` snapshots the
        # initial fraction; `sp_fix_is_solid` is a PLAIN LIST of bools read via ti.static at JIT.
        self.poro_evo = False
        self.solid0 = ti.field(float, shape=(self.nr, self.nz))
        # Reactive zone mask: 1.0 in cells that initially held a SOLID reactant
        # (e.g. biomass wood), 0.0 elsewhere (gas / inert porous like quartz
        # wool).  Chemistry runs ONLY here (see _chemical.update_dS).  This is
        # the fix for the COMSOL 6-reaction blowup: a fluid->solid reaction
        # (tar->char, R5) must never fire in a pure gas cell, where transported
        # tar accumulates — otherwise the deposited char would (a) be written
        # into sp_FIX_S of a non-biomass cell and (b) via the solid/rhos
        # refresh turn that cell porous and perturb the flow.  Seeded from the
        # initial solid-species IC in _io.init_specie.
        self.react_zone = ti.field(float, shape=(self.nr, self.nz))
        # 0-d host flag: 1 if ANY reactive zone was seeded (a solid reactant
        # was initialised).  When 0 (no biomass defined, e.g. a gas-phase-only
        # chemistry case) the gate falls back to the historical behaviour
        # (skip only full solids + boundaries) so such cases keep working.
        self.react_zone_any = ti.field(int, shape=())
        # Front-limited drying (P-M8, audit 5.257): per-cell weight 1/(1 + depth/L) applied to
        # the MOISTURE reaction only, so the latent sink sits near the exchange surface instead
        # of acting volumetrically through the bed. `moisture_front_on` is a host bool read via
        # ti.static, so an absent config key leaves every kernel bitwise unchanged; the weight
        # field is all ones until `_seed_moisture_front` arms it. depth is the SDF depth INSIDE
        # the solid mask (m), measured from the bed surface inward.
        self.moisture_front_on = False
        self.moisture_front_length = 0.0
        self.moisture_front_w = ti.field(float, shape=(self.nr, self.nz))
        # rho_matrix is PER-CELL (multi-zone cases: each evolution-enabled zone carries its own
        # skeletal density; 0 outside the zones) and _evo_mask scopes every refresh write to the
        # evolution-enabled zones ONLY -- an unscoped envelope write collapsed a thin-layer
        # case's wall/plug/plate solid to 0 (wall heat path dead, TS frozen at 300 K).
        self.rho_matrix = ti.field(float, shape=(self.nr, self.nz))
        self._evo_mask = ti.field(float, shape=(self.nr, self.nz))
        self._evo_solid0_taken = False  # solid0 snapshot once (first evolution setter)
        self.sp_fix_is_solid = []  # ti.static-enumerated; filled by set_specie
        # Permeability UDF (config: darcy as a formula string over the conversion degree X and
        # local porosity eps, e.g. "1/((1-X)/2.5e6 + X/1.25e4)" -- the Park B-linear law in the
        # Zuk Dc convention). OFF: static coefDarcy field.
        self.darcy_udf_on = False
        self.TS_darcy_udf = None  # holds the compiled ti.func reference
        # Conversion-field refresh: DEVICE-ONLY. It is a standalone elementwise kernel
        # (`AxialEvolution.refresh_evolution_fields`), so the step kernels still never see a UDF
        # call (Taichi 1.7.4 miscompile guard, LBM.common._udf); `refreshBackend` is accepted by
        # the loader as a deprecation shim. Refresh every N lattice steps (default 1 = every
        # step, verbatim history): porosity/permeability evolve on diffusion timescales.
        self.evo_refresh_interval = 1

    def _init_chemistry(self):
        """Chemistry species storage and reaction fields."""
        self.chemistry = False
        self.species_objs = []
        # Cross-format species surface (LBM2D/3D-compatible): each entry exposes
        # .name/.S/.dS/.fix/.isInert so app.py sampling and the runner work on
        # all three formats. The raw storage stays in sp_FIX_S/sp_S.
        self.species = []
        self.specieName = []
        self.inertSpecie = None
        self.reactions = None
        self.chemistry_field_delay = ti.field(float, shape=())
        self.chemistry_field_delay[None] = 0.0
        # Host mirrors of the per-step chemistry gates (see LBM_ax/_evolution.step).
        self._chem_delay_host = 0.0
        self._chem_subcycle_host = 1
        # Chemistry subcycle interval (shared 2D/3D convention): the analytical
        # exponential integration advances reactions over dt × subcycle.
        self.chem_subcycle_interval = ti.field(int, shape=())
        self.chem_subcycle_interval[None] = 1
        # Reaction scheduling state. Species transport still runs every lattice step, while
        # reaction sources are evaluated only on active subcycle steps (same as LBM2D/LBM3D).
        self._chem_step_counter = ti.field(int, shape=())
        self._chem_step_counter[None] = 0
        self._chem_active = ti.field(int, shape=())
        self._chem_active[None] = 1
        self._chem_active_host = 1
        # Pending source from the preceding active reaction step. In AX the reaction update
        # runs during macro recovery, after scalar collision, so its dS is consumed on the
        # following lattice step. Initialized ACTIVE: at t=0 the source fields are zero, and
        # this keeps step 1 -- and the first step after a checkpoint restart, where restored
        # sp_dS fields carry real pending sources -- on the same consume path as every step.
        self._chem_source_active = ti.field(int, shape=())
        self._chem_source_active[None] = 1
        self.sp_S = []
        self.sp_dS = []
        self.sp_g_comp = []
        self.sp_G_comp = []
        self.sp_s_mrt_q5 = []
        self.sp__D = []
        self.M5 = ti.field(ti.f64, shape=(5, 5))
        self.invM5 = ti.field(ti.f64, shape=(5, 5))
        self.sp_FIX_S = []
        self.sp_FIX_dS = []
        # T-driver audit probes (written by update_dS each step; chemistry
        # may be enabled without temperature, so allocate unconditionally)
        self.sp_FIX = []
        self.sp_isInert = []
        # Map non-FIX sp_S list index -> species_objs index (built in set_specie).
        self._nonfix_sp_idx: list[int] = []
        # Per-species viscosity records and specific gas constants, both indexed by the FULL
        # species_objs index (like sp__D). A record is `(kind, first, second, Tref)`:
        #   kind 0 — constant KINEMATIC viscosity ν [m²/s],      first = ν
        #   kind 1 — Sutherland KINEMATIC ν = As·T^1.5/(T+Ts),   first = As [m²/s·K^0.5]
        #   kind 2 — Sutherland DYNAMIC   μ [Pa·s],              first = As, second = Ts [K]
        # The kind distinction keeps the OpenFOAM dynamic As out of the kinematic `viscosity.type:
        # sutherland` path (which would silently mis-scale by rho). `_sp_gas_R` is Ru/M [J/(kg·K)].
        self._sp_visco: list = []
        self._sp_gas_R: list[float] = []
        # FIX species name -> compact sp_FIX_S index (built in set_specie; used
        # by the per-cell composition-weighted solid heat capacity).
        self._fix_name_idx: dict[str, int] = {}

    @ti.func
    def ibm_read_v(self, i: ti.i32, j: ti.i32, k: ti.i32):
        """IBM velocity accessor (unified cross-format interface; ax 2D field)."""
        return self.v_raw[i, j]

    @ti.func
    def ibm_read_rho(self, i: ti.i32, j: ti.i32, k: ti.i32):
        """IBM density accessor (unified cross-format interface; ax 2D field)."""
        return self.rho[i, j]

    @ti.func
    def _rho_phys(self, i, j):
        """Physical gas density [kg/m3] = rho_lattice * P0 / (R * T_local).

        The ONLY sanctioned conversion of a physical gas quantity into lattice units. Scope is
        narrow: sites converting an EXTERNALLY defined physical quantity, or mixing a mass with a
        density -- the pyrolysis mass source, the derived fluid diffusivity, the chemistry
        concentration conversion, the availability guard, the birth-enthalpy companion.

        Do NOT use it where a physical power is divided by a volumetric heat capacity
        (interphase gas side, gas reaction heat, PRANDTL branch): those read the LATTICE density,
        because the scalar field's normalisation defines what its "1" is a gas of. Substituting
        it there halves ``c_f`` and doubles the temperature increment (measured: a core 78 K
        above the furnace). With the gas state OFF (default) this is the identity.
        """
        if ti.static(self._gas_p0 > 0.0):
            # ONE book: the lattice's ``rho`` carries the mass the chemistry has already
            # injected, so the physical density is rho_lattice * P0/(R T). The published
            # p_abs/(R T) cannot see the accumulated lattice mass (p_abs = P0 + k(rho-1),
            # k/P0 ~ 6.1e-8) and differed by (rho_lattice - 1) -- 3.85 % on the 736 K leg.
            # The pressure ledger keeps publishing p_abs/rho_g as DIAGNOSTICS (_pressure.py).
            T = self.TF_v_ref + self.TF_S[i, j] * self.TF_v_scale
            if ti.static(self._p_eq_split_pressure):
                # PRESSURE arm (flowProperties.eqSplit: pressure): the lattice field carries
                # Theta = p/cs^2, NOT a mass, so the ideal-gas factor must not be multiplied by
                # it. The arm's mass carrier is the CONSTANT reference density (lattice 1.0), so
                # the physical gas density keeps the temperature map only.
                return self._gas_p0 / (self._gas_R * ti.max(T, EPS))
            return self.rho[i, j] * (self._gas_p0
                                     / (self._gas_R * ti.max(T, EPS)))
        return self.rho[i, j]

    # TF/TS API wrappers for cross-format compatibility
    @property
    def tf(self):
        """Fluid temperature field (proxy with get/set normalized value API)."""
        return _ScalarFieldProxy(
            self.TF_S if self._scalar_fields_allocated else ti.field(float, shape=(1,)),
            self.TF_v_ref,
            self.TF_v_scale,
            dS_field=self.TF_dS if self._scalar_fields_allocated else None,
            lbm=self,
            is_solid=False,
        )

    # Deprecated PascalCase alias (P1 migration).
    TF = tf

    @property
    def ts(self):
        """Solid temperature field (proxy with get/set normalized value API)."""
        return _ScalarFieldProxy(
            self.TS_S if self._scalar_fields_allocated else ti.field(float, shape=(1,)),
            self.TS_v_ref,
            self.TS_v_scale,
            Tambient=getattr(self, "TS_Tambient", None),
            radiation_surface=getattr(self, "TS_radiation_surface", None),
            emissivity=getattr(self, "TS_emissivity", None),
            exchange_surface=getattr(self, "TS_exchangeSurface", None),
            exchange_coef=getattr(self, "TS_exchangeCoef", None),
            dS_field=self.TS_dS if self._scalar_fields_allocated else None,
            lbm=self,
            is_solid=True,
            fluid_radiation_surface=getattr(
                self, "TS_fluid_radiation_surface", None),
        )

    # Deprecated PascalCase alias (P1 migration).
    TS = ts

    def allocate_scalar_fields(self):
        """Public wrapper for _allocate_scalar_fields (called by __init__.py)."""
        self._allocate_scalar_fields()

    def _allocate_scalar_fields(self):
        """Lazy allocation of temperature/scalar fields (called on first use)."""
        if self._scalar_fields_allocated:
            return
        self._scalar_fields_allocated = True
        nr, nz = self.nr, self.nz

        def _alloc_5():
            """Allocate 5 D2Q5 scalar distribution fields (sparse-aware)."""
            fields = [ti.field(float) for _ in range(5)]
            for f in fields:
                _snode(ti.ij, self.sparse_grid, self._sparse_blk, nr, nz).place(f)
            return fields

        # Initialize D2Q5 MRT matrices (only needed once, safe to init even if not allocated yet)
        if not hasattr(self, "_mrt_q5_inited"):
            M5_data = np.array(
                [
                    [1.0, 1.0, 1.0, 1.0, 1.0],
                    [0.0, 1.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0, -1.0],
                    [-4.0 / 0.9, 0.5 / 0.9, 0.5 / 0.9, 0.5 / 0.9, 0.5 / 0.9],
                    [0.0, 1.0, -1.0, 1.0, -1.0],
                ],
                dtype=np.float64,
            )
            invM5_data = np.array(
                [
                    [1.0 / 9.0, 0.0, 0.0, -1.0 / 5.0, 0.0],
                    [2.0 / 9.0, 0.5, 0.0, 1.0 / 20.0, 0.25],
                    [2.0 / 9.0, 0.0, 0.5, 1.0 / 20.0, -0.25],
                    [2.0 / 9.0, -0.5, 0.0, 1.0 / 20.0, 0.25],
                    [2.0 / 9.0, 0.0, -0.5, 1.0 / 20.0, -0.25],
                ],
                dtype=np.float64,
            )
            self.M5.from_numpy(M5_data)
            self.invM5.from_numpy(invM5_data)
            self._mrt_q5_inited = True

        # Temperature fields
        self.TF_thermal_diff = 2e-5  # default physical thermal diffusivity (m²/s)
        self.TS_thermal_diff = 2e-5  # default solid thermal diffusivity (m²/s)
        # Radial-FV substepping of the per-link scalar exchange closure: the per-link forcing makes
        # radial transport an EXPLICIT FV operator, stable only for d_lu*(dr+dz) <= 2, i.e.
        # d_lu <= 1/4. m = ceil(4*d_lu) substeps (each booking F_des/m) keep every scalar inside
        # the window WITHOUT reducing DT. Counts are refreshed by `_prepare_scalar_substeps`
        # (memoised in `_scalar_substep_counts`); a model the host cannot bound stays at m=1.
        self._ab_substeps_cache = (
            os.environ.get("DSH_AX_SUBSTEPS_CACHE", "1") == "1")
        self._scalar_substeps_TF = ti.field(ti.i32, shape=())
        self._scalar_substeps_TS = ti.field(ti.i32, shape=())
        self._scalar_substeps_SP = ti.field(ti.i32, shape=())
        # Index of the standalone substep currently being launched, 1..m_max-1. The launch loop
        # is driven by the FAMILY-WORST count m_max while every family divides its flux by ITS
        # OWN m: without this gate a family that needs no subcycling (m == 1) still receives
        # m_max-1 extra bookings at FULL F_des/m = F_des.
        self._scalar_substep_index = ti.field(ti.i32, shape=())
        self._scalar_substep_index.fill(0)
        for _sub_f in (
            self._scalar_substeps_TF,
            self._scalar_substeps_TS,
            self._scalar_substeps_SP,
        ):
            _sub_f.fill(1)
        # Scratch for the two-pass substep (flux pass -> book pass): a fused
        # read+book pass would race, because cell i's rest-slot booking lands
        # while cell i+1 is still summing cell i's slots for its face flux.
        self._scalar_substep_dH_TF = ti.field(float, shape=(nr, nz))
        self._scalar_substep_dH_TS = ti.field(float, shape=(nr, nz))
        self._sp_substep_dH = []  # per-species scratch, grown lazily (host)
        # T-driver audit probes (written by update_dS each step; chemistry
        # may be enabled without temperature, so allocate unconditionally)
        self.T_ts_dbg = ti.field(float, shape=(nr, nz))
        self.T_tf_dbg = ti.field(float, shape=(nr, nz))
        if self.temperature:
            self.TF_S = ti.field(float, shape=(nr, nz))
            self.TS_S = ti.field(float, shape=(nr, nz))
            self.TF_dS = ti.field(float, shape=(nr, nz))
            self.TS_dS = ti.field(float, shape=(nr, nz))
            self.TF_g_comp = _alloc_5()
            self.TS_g_comp = _alloc_5()
            self.TF_G_comp = _alloc_5()
            self.TS_G_comp = _alloc_5()
            # T-driver audit probes (written by update_dS each step)
            self.TS_exchangeCoef = ti.field(float, shape=(nr, nz))
            self.TS_exchangeSurface = ti.field(float, shape=(nr, nz))
            self.TS_emissivity = ti.field(float, shape=(nr, nz))
            self.TS_radiation_surface = ti.field(float, shape=(nr, nz))
            # Dedicated GAS-phase share of the radiating surface (2D/3D parity):
            # `radiationProperties.fluidExchangeSurface` writes sv*dx on the pure-fluid complement
            # of the solid mask. The gas consumer divides by dx again; reading the solid
            # accumulator instead would double count on porous cells.
            self.TS_fluid_radiation_surface = ti.field(float, shape=(nr, nz))
            self.TS_Tambient = ti.field(float, shape=())
            # a_s [1/m] of the border-layer band, needed by the volumetric (P1-equivalent)
            # deposition form -- the S/V field only carries a_s*lambda/dx, so the bare coefficient
            # has to travel separately. Written by set_radiation_band_form() when
            # bandForm: volumetric.
            self.TS_rad_abs_coeff = ti.field(float, shape=())
            # Emissivity UDF (config: emissivity as a formula string, e.g.
            # "0.6 + 0.32*min(max((T-450)/100, 0), 1)" -- Park Eq.15 family), compiled by
            # LBM.common._udf into a ti.func of the local physical temperature.
            # OFF (default): the per-cell TS_emissivity field is used as-is.
            self.emis_udf_on = False
            self.TS_emis_udf = None  # holds the compiled ti.func reference
            self.TS_radiation_model = RADIATION_MODEL.NONE
            self.TF_profile = [TEMPERATURE_PROFILE.FIXED] * 4
            self.TS_profile = [TEMPERATURE_PROFILE.FIXED] * 4
            # Per-field MRT rates for TF/TS
            for D_field, s_mrt_field in [
                (self.TF_thermal_diff, self.s_mrt_q5_TF),
                (self.TS_thermal_diff, self.s_mrt_q5_TS),
            ]:
                D_lu = D_field * self.dt / self.dx**2
                tau = ti.max(3.0 * D_lu + 0.5, TAU_MIN)
                omega = ti.min(1.0 / tau, OMEGA_SCALAR_MAX)
                arr = np.array([0.0, omega, omega, 1.0, 1.0], dtype=np.float32)
                s_mrt_field.from_numpy(arr)
            self.TF_bc_start = ti.field(float, shape=(4,))
            self.TF_bc_end = ti.field(float, shape=(4,))
            self.TF_bc_rate = ti.field(float, shape=(4,))
            self.TF_bc_tstep = ti.field(float, shape=(4,))
            self.TS_bc_start = ti.field(float, shape=(4,))
            self.TS_bc_end = ti.field(float, shape=(4,))
            self.TS_bc_rate = ti.field(float, shape=(4,))
            self.TS_bc_tstep = ti.field(float, shape=(4,))
            self.TF_bc_seg_times = ti.field(float, shape=(4, 16))
            self.TF_bc_seg_temps = ti.field(float, shape=(4, 16))
            self.TF_bc_seg_count = ti.field(int, shape=(4,))
            self.TS_bc_seg_times = ti.field(float, shape=(4, 16))
            self.TS_bc_seg_temps = ti.field(float, shape=(4, 16))
            self.TS_bc_seg_count = ti.field(int, shape=(4,))

    @ti.kernel
    def init_kernel(self):
        """Seed G_comp and G_buffer from the rho field (call set_rho_unity first).

        The statement sequence is the archived one VERBATIM. This kernel is the seeding entry
        of every direct-API ax fixture, so a statement change here is paid for by the archived
        legs while producing nothing.
        """
        for i, j in ti.ndrange(self.nr, self.nz):
            r = self.r_field[i]
            rho_i = self.rho[i, j]
            if ti.static(not self.sparse_grid) or self.solid[i, j] < 1:
                for k in ti.static(range(9)):
                    self.G_comp[i, j][k] = r * self.w9[k] * rho_i
                    self.G_buffer[i, j][k] = r * self.w9[k] * rho_i

    @ti.kernel
    def _activate_fluid_blocks(self):
        """Activate sparse pointer blocks for fluid, boundary, and ghost cells.

        Fluid cells plus solid cells adjacent to fluid (all 8 D2Q9 neighbor directions) must have
        allocated storage so streaming reads never hit unallocated pointer blocks.
        """
        for i, j in ti.ndrange(self.nr, self.nz):
            need_activate = False
            if i == 0 or i == self.nr - 1 or j == 0 or j == self.nz - 1:
                need_activate = True
            if not need_activate and self.solid[i, j] >= 1:
                for di, dj in ti.static(
                    ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
                ):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.nr and 0 <= nj < self.nz and self.solid[ni, nj] < 1:
                        need_activate = True
            if not need_activate and self.solid[i, j] < 1:
                need_activate = True
            if need_activate:
                self.G_comp[i, j][0] += 0.0  # 写入 = 激活
                if ti.static(self._scalar_fields_allocated):
                    if ti.static(self.temperature):
                        ti.static(self.TF_g_comp[0])[i, j] += 0.0
                        ti.static(self.TS_g_comp[0])[i, j] += 0.0
                    if ti.static(self.chemistry):
                        for sp_idx in ti.static(range(len(self.sp_S))):
                            ti.static(self.sp_g_comp[sp_idx][0])[i, j] += 0.0

    @ti.kernel
    def set_rho_unity(self):
        """Initialize rho to 1.0 (required for SLBM mode on first step)."""
        for i, j in ti.ndrange(self.nr, self.nz):
            self.rho[i, j] = 1.0

    @ti.kernel
    def cal_max_v(self):
        """Internal Taichi kernel: compute max velocity magnitude."""
        self.max_v[None] = -1e10
        for i, j in ti.ndrange(self.nr, self.nz):
            ti.atomic_max(self.max_v[None], self.v[i, j].norm())

    @ti.kernel
    def cal_max_T(self):
        """Internal Taichi kernel: compute max temperature."""
        self.max_T[None] = -1e10
        for i, j in ti.ndrange(self.nr, self.nz):
            ti.atomic_max(self.max_T[None], self.TF_S[i, j])

    def get_max_v(self):
        """Get maximum velocity magnitude (GPU scalar readback)."""
        self.cal_max_v()
        return self.max_v[None]

    def get_max_T(self):
        """Get maximum temperature (GPU scalar readback)."""
        self.cal_max_T()
        return self.max_T[None] * self.TF_v_scale + self.TF_v_ref

    def check_valid(self):
        """Cross-key consistency checks, run once by the runner after all config sections are
        loaded (before any init/step): a BC set *after* the setter, or a flag combination
        assembled through several loaders, is invisible to the format setters themselves.
        """
        return
