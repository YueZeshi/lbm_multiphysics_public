"""
_shared_io.py — 2D/3D identical IO methods mixin.

Every semantically identical method (field init, BC/property setters, checkpoint,
VTK surface) lives here; the 2D/3D IO modules keep only format-specific code.
Used as ``class LBM2DInput(SharedIOMixin, LBM2DBase)``; methods read ``self.*``.
The ``..LBM2D._chemical`` imports in add_reaction/add_species are intentional:
Specie/Reaction are defined identically in both formats.
"""

import json
import math
import os
import warnings
from typing import Any

import numpy as np
import taichi as ti
from ruamel.yaml import YAML

from ..util import constant
from ..util.flag import (
    BC,
    BC_FLOW,
    CONDUCTIVITY_MODEL,
    DIFF_MODEL,
    FLUID_STATE_EQUATION,
    PORO_MODEL,
    RADIATION_MODEL,
    SPECIE_UNIT,
    STREAMING_MODEL,
    TEMPERATURE_PROFILE,
    THERMAL_DIFF_MODEL,
    THERMO_MODEL,
    VISCOSITY_MODEL,
)
from ..util.validation import require_temperature_segments


def _occupancy_fraction(mask) -> np.ndarray:
    """Normalize a geometry occupancy mask to a float fraction in ``[0, 1]``.

    Masks are 0/1 unless ``geometry.<zone>.volumeFraction`` supplied the analytic
    cut-cell fraction; solid fraction/density/exchange all multiply by it, so the
    partial-cell weighting stays exact. Deliberately *not* ``(mask > 0) * 1.0``.
    """
    return np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)


def check_Trange(Trange, where="normalize.Trange"):
    """Validate a temperature normalization band; return ``(v_ref, v_scale)``.

    ``Trange = [T_lo, T_hi]`` is the affine map between lattice and physical
    temperature; macro recovery stores the sum UNCLAMPED, so values outside
    ``[0, 1]`` extrapolate ``T = v_ref + S*v_scale`` in both directions. A
    degenerate band (``T_hi == T_lo`` ⇒ ``v_scale`` zero ⇒ 0/0 in
    ``get_normalized_value``) or an inverted one (negative scale ⇒ hotter
    normalized means colder physical) kills the field; both are loud here.
    """
    if not isinstance(Trange, (list, tuple)) or len(Trange) < 2:
        raise ValueError(
            f"{where} must be [T_lower, T_upper] in physical units (K), got "
            f"{Trange!r} — the band is the affine map between lattice and "
            "physical temperature, so it cannot be omitted or partial."
        )
    try:
        lo, hi = float(Trange[0]), float(Trange[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{where} must hold two numbers, got {Trange!r} ({exc})"
        ) from exc
    if not (hi > lo):
        raise ValueError(
            f"{where} must be strictly increasing, got {Trange!r}: "
            "T_upper == T_lower divides by a zero scale when normalizing, and "
            "T_upper < T_lower yields a negative scale that inverts the map "
            "(hotter normalized values would mean colder temperatures)."
        )
    return lo, hi - lo


def check_ramp_rate(rate, where="ramp.rate"):
    """Validate a ramp rate against what the stepper can actually integrate.

    The runner advances ramps as ``val = start + rate*t`` then ``val = min(val,
    end)``. ``min`` is a ceiling, so it only binds an upward ramp: ``rate < 0``
    descends forever, ``end`` never applies, and a descending profile cannot be
    expressed. Reject instead of half-running it; a descending boundary is
    ``fixedValue`` plus a checkpoint. ``not rate >= 0.0`` also refuses NaN.
    Returns the float rate.
    """
    value = float(rate)
    if not value >= 0.0:
        raise ValueError(
            f"{where} = {rate!r} is not integrable by the ramp stepper: the "
            "value is clamped with min(val, end), so 'end' is a ceiling for an "
            "upward ramp only and a negative rate descends past it forever "
            "(and off the Trange floor, linearly extrapolating the "
            "normalization map). Use type: fixedValue for a "
            "descending boundary; a cooling ramp is not expressible here."
        )
    return value


def _effective_porosity(porous_fraction, material_porosity):
    """Return local porosity after applying a fractional porous occupancy."""
    fraction = np.clip(np.asarray(porous_fraction, dtype=np.float64), 0.0, 1.0)
    porosity = float(material_porosity)
    if not 0.0 <= porosity <= 1.0:
        raise ValueError("porosity must be in [0, 1]")
    return 1.0 - (1.0 - porosity) * fraction


def _merge_geometry_roles(geo_dict, zone_names, shape):
    """Merge geometry roles with impermeable walls taking precedence."""
    if zone_names == "ALL":
        names = list(geo_dict)
    elif isinstance(zone_names, (list, tuple)):
        names = list(zone_names)
    else:
        names = [zone_names]
    occupancy = np.zeros(shape, dtype=np.float64)
    porous = np.zeros(shape, dtype=np.float64)
    wall = np.zeros(shape, dtype=np.float64)
    for name in names:
        data = geo_dict[name]
        occupancy = np.maximum(occupancy, np.asarray(data[0], dtype=np.float64))
        metrics = data[3] if len(data) > 3 and data[3] else {}
        role = metrics.get("material_role", "porous")
        if role == "impermeable_wall":
            wall = np.maximum(wall, np.asarray(data[0], dtype=np.float64))
        elif role == "porous":
            porous = np.maximum(porous, np.asarray(data[0], dtype=np.float64))
    wall_mask = (wall > 1.0e-12).astype(np.float64)
    porous *= 1.0 - wall_mask
    return np.clip(occupancy, 0.0, 1.0), np.clip(porous, 0.0, 1.0), wall_mask


class SharedIOMixin:
    """2D/3D shared IO methods mixin.

    Host-attribute contract (mypy): the fields below are provided by the concrete
    solver; declared as bare class-level annotations so mypy checks the mixin
    without requiring a protocol (audit O5 — widens the mypy gate to common/).
    """

    nx: int
    ny: int
    nz: int
    dx: float
    dt: float
    temperature: bool
    rho: Any  # ti.Field (host-provided)
    v: Any  # ti.VectorField (host-provided)
    species: list
    specieName: list[str]
    # TF/TS are format-specific scalar-field classes accessed via duck typing
    # (radiation_surface / exchangeCoef / emissivity / profile arrays); Any
    # avoids an import cycle.
    TF: Any
    TS: Any
    TS_bc_seg_count: ti.Field
    TS_bc_seg_times: ti.Field
    TS_bc_seg_temps: ti.Field
    TS_profile: list
    n_temperature: int
    # Porous-drag advisory inputs (host-side reads at the first step; see
    # _warn_explicit_drag_stability).
    visco: Any
    solid: Any
    coefDarcy: Any
    viscosity_model: Any
    poro_model: Any
    eos: Any

    def _param_to_ndarray(self, param: int | float | str | np.ndarray) -> np.ndarray:
        """Convert scalar/path/array to ``(nx, ny, nz)`` ndarray."""
        if isinstance(param, (int, float)):
            return float(param) * np.ones((self.nx, self.ny, self.nz), dtype=np.float32)
        if isinstance(param, str):
            arr = np.loadtxt(param, dtype=np.float32)
            return np.reshape(arr, (self.nx, self.ny, self.nz), order="F")
        return np.asarray(param, dtype=np.float32)

    def add_reaction(
        self,
        formula,
        A,
        Ea,
        b=0,
        Tmin=0,
        deltaH=0,
        name="unnamed",
        unit=SPECIE_UNIT.MASS,
        fixDH=True,
        kinetics_unit=SPECIE_UNIT.MOLE,
        priority=0,
        lmh_K=0.0,
        elementary=False,
    ):
        """Register a single chemical reaction.

        ``A``/``Ea``/``b`` are Arrhenius coefficients, ``Tmin`` the activation
        temperature threshold. ``unit`` is the mass/mole basis; ``kinetics_unit``
        (SPECIE_UNIT.MASS=1, MOLE=2 — NOT 0/1) selects mass-fraction vs
        mole-fraction concentration correction. ``priority`` orders competitive
        reactions (0 = highest). ``lmh_K`` > 0 adds Langmuir–Hinshelwood
        saturation. ``elementary=True`` folds non-first reactant concentrations
        into the rate (frozen over dt_eff) and books products by mole
        stoichiometry; requires mole-based A units, (m3/mol)^(n-1)/s.
        """
        from ._reaction_base import Reaction

        self.reactions.add_reaction(
            Reaction(
                self, formula, A, Ea, b, Tmin, deltaH, name, unit, fixDH, kinetics_unit, priority,
                lmh_K, elementary,
            )
        )

    # Set boundary conditions

    def add_rho_solid(self, rhos):
        """Accumulate values into the solid density field, for layering solid density."""
        if not self.temperature:
            return
        s = self.rhos.to_numpy()
        s += rhos
        self.init_field(self.rhos, s)

    def invert_solid(self):
        """Flip the whole solid field: solid cells become fluid and vice versa.

        Pipe/duct shortcut: build the bore as a zone, invert once, and the
        surrounding domain becomes the wall. ``wall_mask`` must be flipped in
        lockstep: block activation and the evolution guards read
        ``wall_mask >= 1 or solid >= 1``, so leaving it pre-invert freezes the
        flow in the inverted bore (silent dead field). Porous fields are
        deliberately untouched — porous+invert mixing is undefined.
        """
        s = 1.0 - np.clip(self.solid.to_numpy(), 0.0, 1.0)
        self.init_field(self.solid, s.astype(np.float32))
        if hasattr(self, "wall_mask"):
            w = 1.0 - np.clip(self.wall_mask.to_numpy(), 0.0, 1.0)
            self.init_field(self.wall_mask, w.astype(np.float32))
        # 翻转后成为固体的格清零速度：旧流体区的残余速度既会在导出里显示
        # 成壁内假速度，也会经 NEE 邻居读取污染流体格的分布重构
        if hasattr(self, "v"):
            v = self._logical_arr(self.v).copy()
            v[s >= 1.0] = 0.0
            self.init_field(self.v, v)

    def add_solid(self, solid):
        """Accumulate solid fractions while enforcing the [0, 1] contract."""
        s = self.solid.to_numpy() + np.asarray(solid, dtype=np.float32)
        if np.any(s < 0.0) or np.any(s > 1.0):
            raise ValueError("solid fraction must remain in [0, 1]")
        self.init_field(self.solid, s)

    def add_species(self, name: str, *, fixed: bool = False, molar_mass: float = 1.0,
                    is_solid: bool = False) -> None:
        """Register a single species (recommended over ``set_specie``).

        ``fixed=True`` excludes the field from advection-diffusion.
        ``is_solid`` tags a FIXED species as solid-phase (wood vs char); consumed
        by the LBM_ax composition-weighted heat capacity, recorded on 2D/3D for
        config parity (no physics consumer there yet).
        """
        if self.nz > 1:
            from ..LBM3D._chemical import Specie
        else:
            from ..LBM2D._chemical import (  # type: ignore[assignment]  # 2D/3D Specie structurally identical
                Specie,
            )
        # 化学量纲（隐式假设）：molemass<=0 会让焓换算 enthalpy/M 与
        # 摩尔化学计量除以 1e-12 防护值 → 反应热虚增 ~1e12 倍。显式拒绝。
        if molar_mass is None or float(molar_mass) <= 0.0:
            raise ValueError(
                f"species {name!r}: molar_mass must be > 0 kg/mol "
                f"(got {molar_mass!r})"
            )
        self.species.append(Specie(name, self, Mmass=molar_mass, FIX=fixed))
        # boundary_condition_scalar reads this flag (False = plain scalar BC)
        self.species[-1].is_solid_temperature = False
        self.species[-1].is_solid = bool(is_solid)
        self.specieName.append(name)
        # Initialize per-field MRT rates for non-FIX species (FIX species have no transport)
        if not fixed and hasattr(self.species[-1], '_init_mrt_rates'):
            self.species[-1]._init_mrt_rates()

    @ti.kernel
    def cal_max_T(self):
        self.max_T[None] = -1e10
        for idx in ti.grouped(self.rho):
            ti.atomic_max(self.max_T[None], self.TF.S[idx])

    @ti.kernel
    def cal_max_v(self):
        self.max_v[None] = -1e10
        for idx in ti.grouped(self.rho):
            ti.atomic_max(self.max_v[None], self.v[idx].norm())

    @ti.kernel
    def cal_min_T(self):
        self.min_T[None] = 1e10
        for idx in ti.grouped(self.rho):
            ti.atomic_min(self.min_T[None], self.TF.S[idx])

    @ti.kernel
    def sum_field(self, field: ti.template()) -> ti.f32:  # type: ignore[valid-type]  # Taichi template param
        """Kernel reduction: total sum of a scalar field (diagnostics)."""
        total = 0.0
        for idx in ti.grouped(field):
            total += field[idx]
        return total

    @ti.kernel
    def has_nan_v(self) -> ti.i32:
        """Kernel scan: count of NaN entries in the velocity field (diagnostics)."""
        count = 0
        for idx in ti.grouped(self.rho):
            for c in ti.static(range(self.v.n)):
                count += ti.cast(ti.math.isnan(self.v[idx][c]), ti.i32)
        return count

    @ti.kernel
    def face_flux(
        self,
        field: ti.template(),  # type: ignore[valid-type]  # Taichi template param
        v: ti.template(),      # type: ignore[valid-type]  # Taichi template param
        rho: ti.template(),    # type: ignore[valid-type]  # Taichi template param
        face_ix: ti.i32,
        inlet: ti.i32,
        use_rho: ti.i32,
    ) -> ti.f32:
        """Kernel reduction: flux of `field` across the face at `face_ix`.

        Sums ``field * vx`` over the face, optionally rho-weighted; inlet faces
        count only inward (vx < 0) contributions. Units are applied by caller.
        """
        total = 0.0
        for j, k in ti.ndrange(self.ny, self.nz):
            S_val = field[face_ix, j, k]
            if use_rho:
                S_val *= rho[face_ix, j, k]
            vx = v[face_ix, j, k][0]
            if inlet:
                if vx < 0:
                    total += S_val * (-vx)
            else:
                total += S_val * vx
        return total

    def _logical_arr(self, field) -> np.ndarray:
        """Return ``field.to_numpy()`` trimmed to the logical domain ``(nx, ny, nz)``.

        稀疏模式：``_cell_root`` 上的宏量场 to_numpy() 返回含块 padding 的全形状数组
        （3D 根节点 z 块可能被 ``min(blk, nz)`` 截断），导出前裁剪到逻辑形状；稠密模式
        原样返回。Vector 场（4 维）裁剪后保留分量轴。
        """
        arr = field.to_numpy()
        if not getattr(self, "sparse_grid", False):
            return arr
        shape = (self.nx, self.ny, self.nz)
        if arr.shape[:3] == shape:
            return arr
        sl = tuple(slice(0, n) for n in shape)
        if arr.ndim == len(shape) + 1:
            sl = sl + (slice(None),)
        return arr[sl]

    @staticmethod
    def _checked_constant_viscosity(mu, where: str = "viscosity") -> float:
        """Validate a constant physical viscosity before it is turned into ω.

        ``set_viscosity`` stores ``mu*dt/dx²`` and derives ``ω = 1/(3ν+1/2)``.
        Non-positive/non-finite ``mu`` gives ω ≤ 0 or NaN, which slips past both
        the ``ω > OMEGA_BGK_MAX`` guard (it only catches small ν) and the kernel
        clamp, so the run proceeds with an unphysical rate and no diagnostic.
        Shared by all three formats so they cannot drift apart.
        """
        if isinstance(mu, bool) or not isinstance(mu, (int, float)):
            raise ValueError(
                f"{where} must be a number (physical viscosity in m²/s), got "
                f"{type(mu).__name__} ({mu!r})"
            )
        mu = float(mu)
        if not math.isfinite(mu) or mu <= 0.0:
            raise ValueError(
                f"{where} must be a positive finite viscosity, got {mu!r} — "
                "non-positive or non-finite μ yields a non-positive relaxation "
                "rate ω, which is not caught by the ω upper-bound clamp and "
                "would silently destroy the collision operator."
            )
        return mu

    #: Stability edge of the **explicit** porous-drag channel, as a bound on the
    #: dimensionless per-cell rate ``beta = eps * nu_lu * coefDarcy_lu``.
    #: Realized one-step amplification is ``m = 1 - beta`` — measured on an
    #: all-periodic uniform box (f64) by
    #: ``scripts/experiments/lbm2d3d_darcy_one_step_map_probe.py``: 2D AB/AA and
    #: 3D AB track ``1 - beta`` to 4 decimals over ``beta`` = 0.05..6, while 2D
    #: SLBM (only channel ``u /= 1 + eps*nu*coef``) never exceeds 1. ``|m| >= 1``
    #: from ``beta = 2``, so the edge bounds the *rate*, not ``coefDarcy``:
    #: ``beta`` is grid-scale invariant (``dx`` cancels, only ``dt`` moves it).
    EXPLICIT_DRAG_UNSTABLE_BETA: float = 2.0

    #: Streaming paths whose porous drag **is** the explicit-force map (measured
    #: ``m = 1 - beta``); the advisory fires only on these: 2D AB/AA/ET, 3D AB/AA.
    #: Deliberately absent: 2D SLBM and the ``DARCY_HIGH`` implicit lane
    #: (2D and 3D AB; that lane is selected by ``poro_model``, not by streaming,
    #: and it is filtered out below).
    #: **Nothing is armed any more** (2026-11-26 audit, e-2026-11-26-33): the AA/ET
    #: recovery divisions are gone, and linear DARCY never had one, so every
    #: explicit lane — armed by ``materialRole: porous`` or not — reads ``1 - beta``
    #: and :meth:`_drag_implicit_arm_mask` returns ``None`` everywhere.
    _EXPLICIT_DRAG_STREAMING: frozenset = frozenset()

    #: What to tell the user about *their* format when the band is crossed.
    _DRAG_REMEDY: str = ""

    #: Once-per-run latch (the advisory reads device fields; see the docstring).
    _drag_stability_checked: bool = False

    def _drag_implicit_arm_mask(self) -> np.ndarray | None:
        """Cells whose explicit drag is neutralised by an implicit division.

        ``None`` = nothing is armed. A format returns a mask only after measuring
        that its own path composes the implicit map; the advisory then excludes
        those cells rather than crying wolf on a stable channel.
        """
        return None

    def _warn_explicit_drag_stability(self) -> None:
        """Warn once when the explicit porous-drag rate passes ``EXPLICIT_DRAG_UNSTABLE_BETA``.

        Called from ``step()`` in LBM2D / LBM3D, **host numpy only** — step kernels
        are untouched and no trajectory can change. It runs at the first step
        because that is the only point where fields hold final values: the porous
        coefficient has two entry paths (``set_poro_Darcy`` and the
        ``porousMedia.darcy`` fill in ``_config_loader``, which bypasses the
        setter), and scripts write ``solid`` after the setter call.

        Silent unless the bound is provable on the host, so silence is a KNOWN
        BLIND SPOT, not an all-clear: ``viscosity_model`` NONE/CONSTANT only,
        ``eos`` INCOMPRESSIBLE only, ``poro_model`` DARCY/DARCYFORCHHEIMER only,
        only drag-bearing cells (``0 < solid < 1``), and the streaming path must
        be listed in ``_EXPLICIT_DRAG_STREAMING``.
        """
        if self._drag_stability_checked:
            return
        self._drag_stability_checked = True  # one host read per run, then free
        if getattr(self, "streaming_model", None) not in self._EXPLICIT_DRAG_STREAMING:
            return
        model = getattr(self, "poro_model", None)
        if model not in (PORO_MODEL.DARCY, PORO_MODEL.DARCYFORCHHEIMER):
            return
        if getattr(self, "viscosity_model", None) not in (
            VISCOSITY_MODEL.NONE,
            VISCOSITY_MODEL.CONSTANT,
        ):
            return
        if getattr(self, "eos", None) != FLUID_STATE_EQUATION.INCOMPRESSIBLE:
            return

        visco_lu = float(self.visco[None])
        if self.viscosity_model == VISCOSITY_MODEL.NONE:
            # stored as physical mu; the kernel converts at read time
            visco_lu = visco_lu * self.dt / self.dx**2
        coef = self._logical_arr(self.coefDarcy)
        solid = self._logical_arr(self.solid)
        drag_rate = (1.0 - solid) * visco_lu * coef          # beta, per cell
        drag_bearing = (solid > 0.0) & (solid < 1.0) & (coef > 0.0)
        implicit = self._drag_implicit_arm_mask()
        if implicit is not None:
            # implicit-division cells are off the measured explicit map
            drag_bearing &= ~implicit
        if not np.any(drag_bearing):
            return                                            # no drag anywhere
        beta = float(drag_rate[drag_bearing].max())
        if beta < self.EXPLICIT_DRAG_UNSTABLE_BETA:
            return
        where = np.unravel_index(
            int(np.argmax(np.where(drag_bearing, drag_rate, -np.inf))), coef.shape
        )

        extra = ""
        if model == PORO_MODEL.DARCYFORCHHEIMER:
            extra = (
                " The Forchheimer quadratic term adds -eps*coefForchheimer*|u| to "
                "the same rate, so the value above is a LOWER bound on the "
                "effective drag rate."
            )
        warnings.warn(
            f"porous drag exceeds the explicit-stability edge: worst drag-bearing "
            f"cell {tuple(int(k) for k in where)} has "
            f"beta = eps*nu_lu*coefDarcy_lu = {beta:.3g} >= "
            f"{self.EXPLICIT_DRAG_UNSTABLE_BETA:g}. The explicit Guo-force Darcy "
            f"channel maps each step as m = 1 - beta, so |m| >= 1: momentum is "
            f"amplified and alternates sign every step (period-2 divergence). The "
            f"Darcy fixed point F_ext/(eps*nu*coef) still exists, the run just "
            f"never reaches it. beta is grid-scale invariant (dx cancels between "
            f"coefDarcy_lu and nu_lu), so it moves with DT only: lower DT, lower "
            f"coefDarcy, or raise the local porosity of that cell.{extra} "
            f"{self._DRAG_REMEDY}",
            RuntimeWarning,
            stacklevel=2,
        )

    @staticmethod
    def _pad_logical_arr(arr: np.ndarray, shape) -> np.ndarray:
        """把逻辑形状数组补零到目标（可能含块 padding 的）形状。

        checkpoint 导入侧：稀疏场 ``from_numpy`` 要求形状精确匹配，导出存逻辑形状、
        导入前补零到场的实际形状；形状已一致时原样返回。"""
        shape = tuple(shape)
        if tuple(arr.shape) == shape:
            return arr
        if arr.ndim not in (3, 4) or len(shape) not in (3, 4):
            raise ValueError(
                f"_pad_logical_arr: cannot pad {arr.shape} to {shape} "
                "(only 3D/4D grid arrays)"
            )
        padded = np.zeros(shape, dtype=arr.dtype)
        sl = tuple(slice(0, n) for n in arr.shape[:3])
        padded[sl] = arr
        return padded

    def _from_np_padded(self, field, arr: np.ndarray) -> None:
        """稀疏安全的 ``field.from_numpy``：逻辑形状数组自动补零到场形状。

        Vector 场的 ``field.shape`` 不含分量轴，按数组维度自动补上。"""
        shape = tuple(field.shape)
        if arr.ndim == len(shape) + 1:
            shape = shape + (arr.shape[-1],)
        field.from_numpy(self._pad_logical_arr(arr, shape))

    def export_variable(self, name, iter):
        """Save ``get_variable(iter*dt)`` to ``result/{name}/{name}_{iter}.json``.

        The directory is created automatically if it does not exist.
        """
        path = os.path.join("result", name)
        os.makedirs(path, exist_ok=True)
        # encoding is explicit: with the locale default (cp936) a non-ASCII `name`
        # would land on disk as GBK bytes while every reader assumes UTF-8.
        with open(os.path.join(path, name + "_" + str(iter) + ".json"), "w", encoding="utf-8") as f:
            json.dump(self.get_variable(iter * self.dt), f)

    def get_data_pyevtk(self):  # get all data (dict)
        """Assemble pyevtk-friendly point data dictionary.

        Keys: `solid`, `rho`, `velocity` (three-component tuple), plus the same
        temperature/chemistry fields as `get_data_pyvista`; `Tf`/`Ts` are in
        physical units (K).
        """
        v = self._logical_arr(self.v).copy()
        # 纯固体格不携带速度：入口面与壁重叠时，固体格不显示假速度
        v[self.solid.to_numpy() >= 1.0] = 0.0
        data = {
            "solid": self.solid.to_numpy(),
            "rho": self._logical_arr(self.rho),
            "velocity": (
                np.ascontiguousarray(v[:, :, :, 0]),
                np.ascontiguousarray(v[:, :, :, 1]),
                np.ascontiguousarray(v[:, :, :, 2]),
            ),
        }
        if self.temperature:
            data["rho_solid"] = self._logical_arr(self.rhos)
            data["Tf"] = self.TF.get_physical_value(self._logical_arr(self.TF.S))
            data["Ts"] = self.TS.get_physical_value(self._logical_arr(self.TS.S))
            data["dTf"] = self._logical_arr(self.TF.dS)
            data["dTs"] = self._logical_arr(self.TS.dS)
            data["solid_fluid_exchange_surface"] = self.TS.exchangeSurface.to_numpy()
            data["solid_fluid_exchange_coef"] = self.TS.exchangeCoef.to_numpy()
            if self.radiation:
                data["radiation_surface"] = self.TS.radiation_surface.to_numpy()
                data["emissivity"] = self.TS.emissivity.to_numpy()
        if self.chemistry:
            for specie in self.species:
                if specie.fix and not specie.name.endswith("(S)"):
                    data[specie.name + "(S)"] = self._logical_arr(specie.S)
                else:
                    data[specie.name] = self._logical_arr(specie.S)
                    data["d " + specie.name] = self._logical_arr(specie.dS)
        data.update(self._pressure_ledger_data(ravelled=False))
        return data

    def _pressure_ledger_data(self, *, ravelled: bool) -> dict:
        """Per-cell pressure ledger arrays for the VTK exporters.

        ``basic.pressureEvolution`` publishes the ABSOLUTE pressure the lattice
        continuity already solves (``p = P0 + k(T)(rho - 1)``, [Pa]) and the REAL
        gas density ``rho_g = p/(R_mix T)`` [kg/m3], plus the dilatation ``div u``.
        Before this hook the only pressure on screen was the weak-compressibility
        proxy ``(rho - 1)/3`` — a *different* quantity once p and rho decouple.

        Load-bearing guards: ``_pres_on`` (only LBM2D/LBM_ax carry the ledger; the
        loader refuses the key for 3D) and ``hasattr(_p_abs)``
        (``set_pressure_evolution(enabled=False)`` returns before allocating). The
        fields are only written by ``_pressure_seed()`` before step 0, so an
        earlier frame would carry a uniformly ZERO pressure that looks like a flat
        field — force the "first use" seed here (idempotent via ``_pres_seeded``).

        Dtype is NOT narrowed here and the carriers disagree: LBM_ax writes f64,
        LBM2D declares ``ti.field(float)`` and casts down, whose 1e5 Pa ulp
        (~7.8e-3 Pa) exceeds a gentle source term's per-step increment; LBM2D also
        uses one global ``_gas_R``, so its ``rho_g`` differs in multi-species runs.
        """
        if not getattr(self, "_pres_on", False):
            return {}
        if not hasattr(self, "_p_abs"):
            return {}
        ensure = getattr(self, "_ensure_pressure_seeded", None)
        if callable(ensure):
            ensure()
        out = {
            "p_abs": self._logical_arr(self._p_abs),
            "rho_g": self._logical_arr(self._p_rho_g),
            "div_u": self._logical_arr(self._p_div),
        }
        if ravelled:
            return {k: v.ravel(order="F") for k, v in out.items()}
        return out

    def get_data_pyvista(self):
        """Assemble pyvista-friendly point data dictionary.

        Keys: `solid`, `rho`, `velocity` (N,3), and when temperature is on
        `rho_solid`, `Tf`, `Ts`, `dTf`, `dTs`, exchange and radiation fields; when
        chemistry is on each species `name` and `d name`. `Tf`/`Ts` in physical
        units (K). Arrays flattened in Fortran order to ``N = nx*ny*nz``.
        """
        solid = self.solid.to_numpy().ravel(order="F")
        v = self._logical_arr(self.v).reshape(-1, 3, order="F")
        # 纯固体格不携带速度：入口面与壁重叠时，固体格不显示假速度
        v[solid >= 1.0] = 0.0
        data = {
            "solid": solid,
            "rho": self._logical_arr(self.rho).ravel(order="F"),
            "velocity": v,
        }
        if self.temperature:
            data["rho_solid"] = self._logical_arr(self.rhos).ravel(order="F")
            data["Tf"] = self.TF.get_physical_value(self._logical_arr(self.TF.S).ravel(order="F"))
            data["Ts"] = self.TS.get_physical_value(self._logical_arr(self.TS.S).ravel(order="F"))
            data["dTf"] = self._logical_arr(self.TF.dS).ravel(order="F")
            data["dTs"] = self._logical_arr(self.TS.dS).ravel(order="F")
            data["solid_fluid_exchange_surface"] = self.TS.exchangeSurface.to_numpy().ravel(
                order="F"
            )
            data["solid_fluid_exchange_coef"] = self.TS.exchangeCoef.to_numpy().ravel(order="F")
            if self.radiation:
                data["radiation_surface"] = self.TS.radiation_surface.to_numpy().ravel(order="F")
                data["emissivity"] = self.TS.emissivity.to_numpy().ravel(order="F")
        if self.chemistry:
            for specie in self.species:
                if specie.fix and not specie.name.endswith("(S)"):
                    data[specie.name + "(S)"] = self._logical_arr(specie.S).ravel(order="F")
                else:
                    data[specie.name] = self._logical_arr(specie.S).ravel(order="F")
                    data["d " + specie.name] = self._logical_arr(specie.dS).ravel(order="F")
        data.update(self._pressure_ledger_data(ravelled=True))
        return data

    def get_max_T(self):
        """Return the maximum fluid temperature (physical units).

        Returns -1 when the temperature module is not enabled.
        """
        if self.temperature:
            self.max_T[None] = -1e10
            self.cal_max_T()
            return self.TF.get_physical_value(self.max_T[None])
        else:
            return -1

    def get_max_v(self):  # get max velocity, used to check model divergence
        """Return the maximum velocity magnitude in the domain (lattice units)."""
        # Use @ti.kernel reset to avoid Ti-scope __setitem__ assert
        self.cal_max_v()
        return self.max_v[None]

    def init_field(self, field, *params: int | float | str | np.ndarray) -> None:
        """Initialize a field with one or more data arrays (single or stacked channel).

        Single-channel field ``(nx, ny, nz)``, multi-channel ``(nx, ny, nz, N)``;
        each parameter is one channel (constant, file path or ndarray).
        """
        if not params:
            return
        arrays = [self._param_to_ndarray(p) for p in params]
        if len(arrays) == 1:
            field.from_numpy(arrays[0])
        else:
            data = np.concatenate(arrays, axis=3)
            field.from_numpy(data)

    def init_specie(self, name, param):
        """Initialize the specified species field, same semantics as `init_field`.
        Also syncs g_comp from S to prevent transient mass drift in AA mode."""
        idx = self.specieName.index(name)
        self.init_field(self.species[idx].S, param)
        if hasattr(self.species[idx], "init_g_from_S"):
            self.species[idx].init_g_from_S()

    def set_TF_BC(self, i, BC):
        self.TF.set_BC(i, BC)

    def set_TF_BC_value(self, i, T):
        self.TF.set_s_BC_value(i, T)

    def set_TF_BCs_value(self, Ts):
        self.TF.set_s_BCs_value(Ts)

    def set_TF_delay(self, delay):
        self.TF_delay[None] = delay
        self._TF_delay_host = float(delay)

    def set_TS_BC(self, i, BC):
        self.TS.set_BC(i, BC)

    def set_TS_BC_value(self, i, T):
        self.TS.set_s_BC_value(i, T)

    def set_TS_BCs_value(self, Ts):
        self.TS.set_s_BCs_value(Ts)

    def set_TS_delay(self, delay):
        self.TS_delay[None] = delay
        self._TS_delay_host = float(delay)

    def set_TS_temperature_profile_segments(self, face: int, segments: list[tuple[float, float]]):
        require_temperature_segments(segments)
        self.TS_profile[face] = TEMPERATURE_PROFILE.PIECEWISE_LINEAR
        self.TS_bc_seg_count[face] = len(segments)
        for i, (t_end, T) in enumerate(segments):
            self.TS_bc_seg_times[face, i] = t_end
            self.TS_bc_seg_temps[face, i] = T
        self.TS.set_s_BC_value(face, segments[0][1])

    def set_chemistry_delay(self, delay):
        self.chemistry_field_delay[None] = delay
        self._chem_delay_host = float(delay)

    def set_chemistry_subcycle(self, interval):
        if hasattr(self, "chem_subcycle_interval"):
            n = max(1, int(interval))
            self.chem_subcycle_interval[None] = n
            self._chem_subcycle_host = n

    def set_flow_BC_value(self, i, f):
        self.flow_BC[i] = f

    def set_fluid_Prandtl(self, Pr):
        self.TF.thermal_diff_model = THERMAL_DIFF_MODEL.PRANDTL
        self.TF.Pr = Pr

    def set_fluid_Trange(self, Trange: list) -> None:
        self.TF.v_ref, self.TF.v_scale = check_Trange(
            Trange, "thermalPropertiesFluid.normalize.Trange"
        )

    def set_fluid_capacity(self, value: float) -> None:
        self.TF.capacity_model = THERMO_MODEL.CONSTANT
        self.TF.cm = value

    def set_fluid_capacity_NASA7(self, Trange, data):
        self.TF.capacity_model = THERMO_MODEL.NASA7
        self.TF.Trange = Trange
        self.TF.NASA_coef = data

    def set_fluid_capacity_mixture(self):
        self.TF.capacity_model = THERMO_MODEL.MIXTURE

    def set_fluid_capacity_poly(self, poly):
        self.TF.capacity_model = THERMO_MODEL.POLYNOMIAL
        self.TF.cm_poly = poly

    def set_fluid_conductivity(self, value):
        self.TF.conductivity_model = CONDUCTIVITY_MODEL.CONSTANT
        self.TF.cond = value

    def set_fluid_conductivity_mixture(self):
        self.TF.conductivity_model = CONDUCTIVITY_MODEL.MIXTURE

    def set_fluid_conductivity_poly(self, poly):
        self.TF.conductivity_model = CONDUCTIVITY_MODEL.POLYNOMIAL
        self.TF.cond_poly = poly

    def set_fluid_conductivity_eucken(self):
        """``thermalPropertiesFluid.conductivity.type: eucken`` — modified Eucken gas k.

        Kernel arithmetic lives in ``common/_thermal_base.py::eucken_conductivity``:
        ``k = mu(T)*Cv(T)*(1.32 + 1.77*R/Cv)`` with ``Cv = cp - R`` (OpenFOAM
        ``sutherlandTransport``). This is the book the ax legs run; 3D used to refuse
        it, so every 3D-vs-ax comparison had to hand-fit a polynomial instead (the
        park6 3D coefficients give 0.178 W/(m·K) at 879 K against Eucken's 0.065 —
        2.75x, worth +47 K on the pellet surface at 30 s; devlog 2026-11-15).

        Prerequisites are checked at ``init_simulation`` (a gas state with R>0, else
        ``Cv = cp - R`` has no meaning): a setter cannot, because ``gasState`` is
        loaded from the flow section which may be parsed after the thermal one.
        """
        self.TF.conductivity_model = CONDUCTIVITY_MODEL.EUCKEN

    def set_fluid_thermal_diff(self, diff):
        self.TF.thermal_diff_model = THERMAL_DIFF_MODEL.CONSTANT
        self.TF.thermal_diff = diff
        self.TF._D_phys = diff
        if hasattr(self.TF, "_init_mrt_rates"):
            self.TF._init_mrt_rates()

    def set_fluid_thermal_diff_derived(self):
        self.TF.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED

    def set_heat_exchange_surface(self, surface):
        self.init_field(self.TS.exchangeSurface, surface)

    def set_rho_BC(self, i, bc):
        self.bc_rho[i] = bc

    # Flow-BC presets: BC_FLOW -> (v_BC, rho_BC, TF_BC, TS_BC). Shared by the
    # 2D/3D set_BC dispatchers (audit decomposition). Species coupling is
    # intentionally NOT here: only the 2D inlet branch fixes species BC.
    _FLOW_BC_PRESETS = {
        BC_FLOW.inlet: (BC.fixedValue, BC.zeroGradient, BC.fixedValue, BC.zeroGradient),
        BC_FLOW.outlet: (BC.zeroGradient, BC.fixedValue, BC.zeroGradient, BC.zeroGradient),
        BC_FLOW.symmetric: (BC.zeroGradient, BC.zeroGradient, BC.zeroGradient, BC.zeroGradient),
        BC_FLOW.wall: (BC.fixedValue, BC.zeroGradient, BC.zeroGradient, BC.zeroGradient),
        BC_FLOW.inlet_flow: (BC.fixedValue, BC.zeroGradient, BC.fixedValue, BC.zeroGradient),
        BC_FLOW.outlet_convective: (BC.convective, BC.convective, BC.convective, BC.convective),
    }

    def _apply_flow_bc_preset(self, i, bc):
        """Apply the v/rho/TF/TS preset for flow BC ``bc`` on face ``i``.

        Unknown bc values (e.g. periodic) leave v/rho/TF/TS untouched,
        matching the historical per-branch if-chains exactly."""
        preset = self._FLOW_BC_PRESETS.get(bc)
        if preset is None:
            return
        v_bc, rho_bc, tf_bc, ts_bc = preset
        self.set_v_BC(i, v_bc)
        self.set_rho_BC(i, rho_bc)
        if hasattr(self, "TF") and self.TF is not None:
            self.TF.BC[i] = tf_bc
        if hasattr(self, "TS") and self.TS is not None:
            self.TS.BC[i] = ts_bc

    def _ckpt_restore_stacked(self, ckpt, prefix, target_field, count):
        """Restore ``count`` per-direction arrays f'{prefix}{k}' stacked on the
        last axis into ``target_field``, only if all keys exist in the archive.

        Returns True when restored. Used by the 2D/3D import_checkpoint
        section loaders (audit decomposition)."""
        keys = [f"{prefix}{k}" for k in range(count)]
        if not all(k in ckpt for k in keys):
            return False
        target_field.from_numpy(np.stack([ckpt[k] for k in keys], axis=-1))
        return True

    @staticmethod
    def _ckpt_squeeze_legacy_scalar(arr, field):
        """Drop the trailing singleton axis of a legacy 2D per-direction slice.

        2D archives written before 2026-11-21 stored ``dense_mirror[:, :, :, k]``,
        i.e. ``(nx, ny, nz)`` with ``nz == 1``, while the live SOA field it now
        restores into is 2-D per direction. Squeezing keeps those archives
        loadable (their values were all zeros anyway: the mirror is only a
        per-step snapshot). 3D/ax arrays match their fields and pass through."""
        arr = np.asarray(arr)
        shape = tuple(field.shape)
        if arr.ndim == len(shape) + 1 and arr.shape[-1] == 1:
            return arr[..., 0]
        return arr

    def _ckpt_restore_scalar_gG(self, ckpt, prefix, scalar, q):
        """Restore stacked g (and AB-format G) distributions of a scalar field.

        ``prefix`` is e.g. 'TF_' or 'specie_N2_'; ``q`` is the scalar velocity
        set size (D2Q5 -> 5, D3Q7 -> 7). Skipped for fixed fields, matching
        the historical inline logic exactly.

        3D 存的/读的是 SOA 工作副本 `g_comp`/`G_comp`（`scalar.g`/`scalar.G` 是从不更新的稠密镜像）；
        2D/ax 仍然只有镜像。两条路都接受，按对象有没有 `g_comp` 分派，键名不变 ⇒ 老档照读（老档里
        镜像全是 0，读进来等价于「没存分布」，与修复前行为一致，不会更糟）。"""
        if scalar.fix:
            return
        comp = getattr(scalar, "g_comp", None)
        if comp is not None and all(f"{prefix}g_{k}" in ckpt for k in range(q)):
            for k in range(q):
                self._from_np_padded(
                    comp[k],
                    self._ckpt_squeeze_legacy_scalar(ckpt[f"{prefix}g_{k}"], comp[k]),
                )
            g_comp = getattr(scalar, "G_comp", None)
            if (self.streaming_model == STREAMING_MODEL.AB and g_comp is not None
                    and all(f"{prefix}G_{k}" in ckpt for k in range(q))):
                for k in range(q):
                    self._from_np_padded(
                        g_comp[k],
                        self._ckpt_squeeze_legacy_scalar(ckpt[f"{prefix}G_{k}"], g_comp[k]),
                    )
            return
        self._ckpt_restore_stacked(ckpt, f"{prefix}g_", scalar.g, q)
        if self.streaming_model == STREAMING_MODEL.AB and hasattr(scalar, "G"):
            self._ckpt_restore_stacked(ckpt, f"{prefix}G_", scalar.G, q)

    def set_rho_BC_value(self, i, r):
        self.rho_BC[i] = r

    def set_uconv_BC_value(self, i, u):
        self.conv_speed[i] = u

    def set_solid_capacity(self, value):
        self.TS.capacity_model = THERMO_MODEL.CONSTANT
        self.TS.cm = value

    def set_solid_capacity_NASA7(self, Trange, data):
        self.TS.capacity_model = THERMO_MODEL.NASA7
        self.TS.Trange = Trange
        self.TS.NASA_coef = data

    def set_solid_capacity_mixture(self):
        self.TS.capacity_model = THERMO_MODEL.MIXTURE

    def set_solid_capacity_poly(self, poly):
        self.TS.capacity_model = THERMO_MODEL.POLYNOMIAL
        self.TS.cm_poly = poly

    def set_solid_conductivity(self, value):
        self.TS.conductivity_model = CONDUCTIVITY_MODEL.CONSTANT
        self.TS.cond = value

    def set_solid_conductivity_mixture(self):
        self.TS.conductivity_model = CONDUCTIVITY_MODEL.MIXTURE

    def set_solid_conductivity_poly(self, poly):
        self.TS.conductivity_model = CONDUCTIVITY_MODEL.POLYNOMIAL
        self.TS.cond_poly = poly

    def set_solid_cp_species(self, cp_map):
        """Solid: per-species heat capacities [J/(kg·K)] for the MIXTURE model.

        ``cp_map`` = {species_name: cp}. Same contract as the ``LBM_ax`` setter of
        this name (Zuk Table 6 style mass-based values). On 2D/3D the mixture
        kernels read ``specie.capacity_m(T)``, so the value is written straight
        onto the species (``unit=MASS`` keeps ``capacity_m`` = the configured
        J/kgK verbatim, see ``common/_specie_base.py:77-78``,160-161).

        Why this exists on 2D/3D: the loader gates the species ``thermal`` map on
        ``hasattr(lb, "set_solid_cp_species")``; without the method every FIX
        species kept the constructor default (cp 100 J/kgK, k 1 W/mK), i.e.
        ``thermalPropertiesSolid.capacity: mixture`` ran ~18x too small with no
        warning at all (R16: silent fallback).
        """
        if not isinstance(cp_map, dict):
            raise TypeError(
                "thermalPropertiesSolid.solidCp must be a dict "
                f"{{species_name: value}}, got {type(cp_map).__name__}"
            )
        for name, value in cp_map.items():
            self.set_specie_capacity(name, float(value), SPECIE_UNIT.MASS)

    def set_solid_cond_species(self, cond_map):
        """Solid: per-species conductivities [W/(m·K)] for the MIXTURE model.

        ``cond_map`` = {species_name: k}; same contract/role as
        ``set_solid_cp_species`` above (the mixture kernel sums
        ``specie.conductivity(i)``, so the value is written onto the species).
        """
        if not isinstance(cond_map, dict):
            raise TypeError(
                "thermalPropertiesSolid.solidCond must be a dict "
                f"{{species_name: value}}, got {type(cond_map).__name__}"
            )
        for name, value in cond_map.items():
            self.set_specie_conductivity(name, float(value))

    def set_solid_thermal_diff(self, diff):
        self.TS.thermal_diff_model = THERMAL_DIFF_MODEL.CONSTANT
        self.TS.thermal_diff = diff
        self.TS._D_phys = diff
        if hasattr(self.TS, "_init_mrt_rates"):
            self.TS._init_mrt_rates()

    def set_solid_thermal_diff_derived(self):
        self.TS.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED

    def set_solid_shape_factor(self, factor) -> None:
        """Solid: cylinder→sphere conduction correction — **LBM2D only**.

        Refused here rather than silently ignored: the config loader calls this
        setter for *any* thermal-solid case (``shapeFactor``), and without an
        override a 3D/axial run would die on a bare ``AttributeError`` naming no
        mechanism — or, worse, accept the value into a field no kernel reads.
        Only LBM2D's ``TemperatureSolid.conductivity()`` multiplies by a shape
        factor; 3D and LBM_ax have no reader at all.
        Override in ``LBM2D/_io.py`` to write ``TS.shapeFactor``.
        """
        raise NotImplementedError(
            f"{type(self).__name__}: no kernel reads a solid shapeFactor in this "
            "format (only LBM2D applies it, to solid thermal conductivity). "
            "Remove `thermalPropertiesSolid.shapeFactor` or run it in LBM2D; "
            "the value would otherwise be accepted and never used."
        )

    def set_specie(self, specie, Fix=False, molemass=1.0, is_solid=False):
        """Deprecated, use ``add_species(name, fixed=..., molar_mass=...)`` instead."""
        self.add_species(specie, fixed=Fix, molar_mass=molemass, is_solid=is_solid)

    def set_inert_specie(self, specie_name: str) -> None:
        """Mark the specified species as inert component (mass fraction = 1 - sum(others))."""
        idx = self.specieName.index(specie_name)
        self.species[idx].isInert = True
        self.inertSpecie = self.species[idx]
        self._has_inert_specie = True

    def set_specie_NASA7(self, specieName: str, TRange: list[float], coef: list):
        """Set NASA7 specific heat model for the specified species."""
        specie = self.species[self.specieName.index(specieName)]
        # must flip the thermo model — thermo_model stays CONSTANT(0) by default
        # and capacity/enthalpy evaluators then read the zero values, ignoring
        # the NASA7 data (reaction enthalpies all ~0).
        specie.thermo_model = THERMO_MODEL.NASA7
        specie.Trange = TRange
        specie.NASAcoef = coef

    def set_specie_capacity(self, specieName, capacity, unit=None):  # mass heat capacity
        """Set species heat capacity.

        ``capacity``: float [J/(kg·K)] or list[5] polynomial coefficients
        ``c0 + T*(c1 + T*(c2 + T*(c3 + T*c4)))``. ``unit``: SPECIE_UNIT.MOLE or
        SPECIE_UNIT.MASS.
        """
        specie = self.species[self.specieName.index(specieName)]
        if unit is not None:
            specie.unit = unit
        if isinstance(capacity, (list, tuple)):
            specie.thermo_model = THERMO_MODEL.POLYNOMIAL
            specie.cm_poly = list(capacity)
        else:
            specie.thermo_model = THERMO_MODEL.CONSTANT
            specie.capa = capacity

    def set_specie_capacity_func(self, specieName, capacity_func):
        """Set species heat capacity as user-defined function.

        ``capacity_func`` must be a ``@ti.func`` with signature ``cp = func(self, i)``
        returning mass heat capacity at grid point i [J/(kg·K)].
        """
        # 结论：FUNC 目前没有任何内核消费者，
        # specie_capacity_mole 只有 CONSTANT/POLYNOMIAL/NASA7 分支，选中 FUNC
        # 会让 cp 静默落到 0。在内核接入用户函数调用之前显式拒绝，防静默错物理。
        raise NotImplementedError(
            "THERMO_MODEL.FUNC is not consumed by the capacity kernels yet "
            "(cp would silently evaluate to 0). Use CONSTANT, POLYNOMIAL, "
            "or NASA7 instead."
        )

    def set_specie_diff(self, specieName, diff):
        specie = self.species[self.specieName.index(specieName)]
        specie.diff_model = DIFF_MODEL.CONSTANT
        specie.diff = diff
        specie._D_phys = diff  # sync internal field for _init_mrt_rates + diff_coefficient
        # Recompute MRT relaxation rates now that _D_phys is set
        if hasattr(specie, '_init_mrt_rates'):
            specie._init_mrt_rates()

    def set_specie_diff_Schmidt(self, specieName, Sc):
        specie = self.species[self.specieName.index(specieName)]
        specie.diff_model = DIFF_MODEL.SCHMIDT
        specie.Sc = Sc

    def set_specie_enthalpy(self, specieName, enthalpy, unit=None):
        specie = self.species[self.specieName.index(specieName)]
        specie.thermo_model = THERMO_MODEL.CONSTANT
        specie.enthalpy = enthalpy
        if unit is not None:
            specie.unit = unit

    def set_specie_viscosity(self, specieName, value):
        specie = self.species[self.specieName.index(specieName)]
        specie.viscosity_type = VISCOSITY_MODEL.CONSTANT
        specie.visco = value

    def set_specie_viscosity_sutherland(self, specieName, coef):
        specie = self.species[self.specieName.index(specieName)]
        specie.viscosity_type = VISCOSITY_MODEL.SUTHERLAND
        specie.coefSutherland = coef

    def add_species_batch(self, species, FIX=None, molemass=None):
        """Batch register species (main entry).

        ``FIX`` defaults to all False, ``molemass`` to 0.028 kg/mol.
        """
        if FIX is None:
            FIX = [False] * len(species)
        if molemass is None:
            molemass = [0.028] * len(species)
        for i, name in enumerate(species):
            self.add_species(name, fixed=FIX[i], molar_mass=molemass[i])

    def set_species_BC(self, i, BC):
        for specie in self.species:
            specie.set_BC(i, BC)

    def set_v_BC(self, i, bc):
        self.bc_v[i] = bc

    def set_v_BC_value(self, i, v):
        self.v_BC[i] = v

    # set_v_bc_profile — per-cell inlet velocity profile
    # (boundaryCondition.<face>.flow.velocityProfile; grammar in
    # config/_velocity_profile.py). Unlike v_BC (one scalar per face) this is the
    # per-cell field the boundary handler already reads every step, so a
    # non-uniform inlet needs no new kernel path — only the init / per-step
    # re-flatten sites must respect the active flag installed here.
    def set_v_bc_profile(self, face, arr):
        """Install a per-cell velocity profile on one flow-BC face.

        ``arr`` must have shape ``v_bc_profile[face].shape + (3,)`` (multiplier
        grid times the lattice-unit velocity vector). The face is flagged active
        so init and the per-step BC update keep the per-cell values.
        """
        field = self.v_bc_profile[face]
        a = np.asarray(arr, dtype=np.float32)
        expected = tuple(int(d) for d in field.shape) + (3,)
        if a.shape != expected:
            raise ValueError(
                f"set_v_bc_profile(face={face}): array shape {a.shape} != "
                f"{expected} (field shape {tuple(int(d) for d in field.shape)}"
                " + 3 velocity components)"
            )
        field.from_numpy(a)
        self.v_bc_profile_active[face] = 1

    def set_geometry_roles(self, porous_fraction, wall_mask) -> None:
        """Install shared porous and impermeable-wall geometry fields."""
        porous = np.clip(np.asarray(porous_fraction, dtype=np.float32), 0.0, 1.0)
        wall = (np.asarray(wall_mask, dtype=np.float32) > 0.0).astype(np.float32)
        current_porous = np.clip(
            np.asarray(self.porous_fraction.to_numpy(), dtype=np.float32), 0.0, 1.0
        )
        current_wall = np.asarray(self.wall_mask.to_numpy(), dtype=np.float32)
        current_wall = np.maximum(current_wall, wall)
        self.init_field(self.wall_mask, current_wall)
        self.init_field(
            self.porous_fraction,
            np.maximum(current_porous, porous) * (1.0 - current_wall),
        )
        if hasattr(self, "coefDarcy"):
            darcy = self.coefDarcy.to_numpy()
            darcy[current_wall > 0.0] = 0.0
            self.init_field(self.coefDarcy, darcy)
        if hasattr(self, "coefForchheimer"):
            forchheimer = self.coefForchheimer.to_numpy()
            forchheimer[current_wall > 0.0] = 0.0
            self.init_field(self.coefForchheimer, forchheimer)

    def set_porous_solid(
        self, mask_s: np.ndarray, porosity: float, rhos: float,
        exchange_surface: float = 1.0, exchange_coef: float = 1.0,
    ) -> None:
        """Set porous solid from geometry mask: solid fraction, density, exchange.

        ``exchange_surface`` is a specific surface area (m²/m³ of solid),
        ``exchange_coef`` the heat transfer coefficient h (W/m²·K).
        """
        occupancy = _occupancy_fraction(mask_s)
        solid_frac = (1.0 - porosity) * occupancy
        self.add_solid(solid_frac)
        self.add_rho_solid(rhos * occupancy)
        # Freeze the t=0 apparent density for the `derived` solid diffusivity
        # (common/_thermal_base.py::solid_diff_coefficient): the kernel must keep
        # dividing by the density the tabulated k was paired with, not by the mass
        # pyrolysis later removes (an instantaneous denominator inflates alpha by
        # up to 6.6x). add_rho_solid ACCUMULATES, so re-seeding per zone converges
        # to the correct t=0 total; ax parity — LBM_ax/_io.py::set_porous_solid.
        if hasattr(self, "rhos_ref"):
            self.rhos_ref.from_numpy(self.rhos.to_numpy())
        if hasattr(self, "TS") and self.temperature:
            # OCCUPANCY IS APPLIED ONCE, ON THE AREA. `exchange_surface` is a
            # specific surface (m^2 per m^3 of SOLID), so the interfacial area
            # inside a cut cell is SAV*occupancy. `exchange_coef` is h (W/m^2K),
            # an INTENSIVE per-area coefficient: scaling it too made
            # h_sav = h*SAV*occ^2 against a storage of cp*rho*occ, i.e. dT/dt
            # proportional to occ. Measured on the 879 K park3 pellet the total
            # convective dose came out 907.8/924.3/944.1/965.5 W at
            # dx = 2.0/1.5/1.0/0.5 mm against the occupancy-correct 985 W.
            existing_surf = self.TS.exchangeSurface.to_numpy()
            self.TS.exchangeSurface.from_numpy(np.maximum(existing_surf, exchange_surface * occupancy))
            existing_coef = self.TS.exchangeCoef.to_numpy()
            self.TS.exchangeCoef.from_numpy(np.maximum(existing_coef, exchange_coef))

    def set_solid_density(self, mask_s: np.ndarray, rhos: float = 1.0) -> None:
        """Set solid phase from geometry mask (non-porous, e.g. concrete).

        ``rhos`` is the solid density (kg/m³).

        Also freezes ``rhos_ref`` = the t=0 apparent density, exactly like
        ``set_porous_solid``: ``solid_diff_coefficient`` divides by ``rhos_ref`` for
        ``thermalDiff: derived``, and with ``rhos_ref`` left at 0 the kernel's
        ``max(rhos_ref, tol)`` collapses the denominator to ``tol`` (1e-8), i.e.
        alpha_s ~1e7 m²/s and a frozen solid conductivity (omega -> 0).
        """
        occupancy = _occupancy_fraction(mask_s)
        self.add_solid(occupancy)
        self.add_rho_solid(rhos * occupancy)
        if hasattr(self, "rhos_ref"):
            self.rhos_ref.from_numpy(self.rhos.to_numpy())

    def apply_surface_convection(
        self, h_ext: float, border_mask: np.ndarray, exchange_surface: float
    ) -> None:
        """Apply external convection correction to exchange coefficients.

        Applied only on cells selected by ``border_mask``.
        """
        if not hasattr(self, "TS") or not self.temperature:
            return
        if not hasattr(self.TS, "radiation_surface"):
            raise AttributeError("temperature solid field lacks radiation_surface")
        rad_surf = self.TS.radiation_surface.to_numpy()
        coef_field = self.TS.exchangeCoef.to_numpy()
        coef_surf = h_ext * rad_surf / (self.dx * exchange_surface)
        coef_field[border_mask > 0] = coef_surf[border_mask > 0]
        self.TS.exchangeCoef.from_numpy(coef_field)

    def set_radiation_surface(
        self, mask_s: np.ndarray, exchange_sv: float | np.ndarray, emissivity: float,
        absorption_coeff: float = 0.0, distance: np.ndarray | None = None
    ) -> None:
        """Set radiation surface field for SURFACE_UNIFORM or volumetric radiation.

        ``radiation_surface`` is stored dimensionless: S/V · dx (divided by dx at
        use-time). ``exchange_sv`` is the exchange area per volume (m²/m³),
        uniform or cell-local (a local field preserves
        ``sum(exchange_sv * cell_volume)``). ``absorption_coeff`` > 0 enables the
        volumetric model; ``distance`` is then the distance to the surface.
        """
        if not hasattr(self, "TS"):
            return
        rad_surf = self.TS.radiation_surface.to_numpy()
        emis_fld = self.TS.emissivity.to_numpy()
        dx = self.dx
        if absorption_coeff > 0 and distance is not None:
            rad_weight = dx * absorption_coeff * np.exp(-absorption_coeff * distance * dx)
            rad_surf += rad_weight * mask_s
        else:
            rad_surf += exchange_sv * mask_s * dx
        emis_fld = np.maximum(emis_fld, mask_s * emissivity)
        self.TS.radiation_surface.from_numpy(rad_surf)
        self.TS.emissivity.from_numpy(emis_fld)


    def set_radiation_band_form(self, form: str, absorption_coeff: float) -> None:
        """Choose HOW the border-layer (band) radiation source is deposited.

        ``radiationProperties.bandForm``. The two arms are NOT interchangeable at
        the same ``(a_s, lambda)``: ``surfaceFlux`` (default) puts
        ``q = eps*sigma*(a_s*lambda/dx)*(Tamb^4 - T^4)`` on the outermost solid
        cells, ``volumetric`` uses ``q = 4*a_s*sigma*(Tamb^4 - T^4)`` per unit
        TOTAL volume (the P1 driver in the optically thin limit, 2.67x the surface
        form at ``lambda/dx = 1.5``).

        Both arms are off in opposite directions (park3 macro-TGA ladder): OF's
        ``heterogeneousP1`` makes several passes through the border layers, giving
        an effective absorbed fraction of 0.51-0.63 (inverted against the six OF
        te50 anchors, ``scripts/experiments/park3_rad_inverse.py``) ⇒ surfaceFlux
        under-absorbs by 2.2-2.7x, volumetric over-absorbs by 1.4-1.7x. The
        parameter-faithful arm stays the default; the offset is a documented
        model-form gap, not something to hide behind a fitted ``a_s``.

        Volumetric exists for the axisymmetric format only; 2D/3D band sources
        remain one-sided. ``absorption_coeff`` is ``a_s`` [1/m] of Zuk Eq.22.
        """
        if form != "volumetric":
            raise ValueError(
                f"set_radiation_band_form: unknown form {form!r}; use 'volumetric' "
                "(the historical surfaceFlux arm is the default and needs no call)"
            )
        if not absorption_coeff > 0.0:
            raise ValueError(
                "set_radiation_band_form('volumetric') needs absorption_coeff > 0 "
                f"[1/m] (Zuk Eq.22 a_s), got {absorption_coeff!r}"
            )
        if not hasattr(self, "TS_rad_abs_coeff") or not hasattr(self, "_p_rad_volumetric"):
            raise NotImplementedError(
                "radiationProperties.bandForm: volumetric is implemented for the "
                "axisymmetric format only (its band source lives in the axial "
                "scalar step); use bandForm: surfaceFlux in 2D/3D."
            )
        self._p_rad_volumetric = True
        self.TS_rad_abs_coeff[None] = float(absorption_coeff)

    def set_radiation_reemission(self, enabled) -> None:
        """Turn the band's own T^4 emission term off (bandReemission: off).

        The shipped source is eps*sigma*(S/V)*(Tamb^4 - T^4). With off the band absorbs
        eps*sigma*(S/V)*Tamb^4 and never re-emits. This is a sensitivity arm, NOT the
        OF8 heterogeneousP1 closure: OF8 keeps border emission through
        (as + borderAs*surfF)*(G - 4*sigma*Ts^4) and its dict `E 0.0` only zeroes the
        gas-phase extra source Ru = aG - E. Default on is bitwise unchanged. Wired for
        the 2-D / 3-D solid source only; the axisymmetric band source owns its own
        volumetric closure.
        """
        ts = getattr(self, "TS", None)
        if ts is None or not hasattr(ts, "band_reemission"):
            raise NotImplementedError(
                "radiationProperties.bandReemission is wired for LBM2D / LBM3D only "
                "(the axisymmetric band source has its own closure)"
            )
        ts.band_reemission = bool(enabled)

    def set_radiation(self, model, param) -> None:
            """Set radiation model.

            ``SURFACE_UNIFORM``: ``param`` is the ambient temperature;
            ``ROSSELAND``: ``param`` is the particle diameter dp (m).
            """
            if model == RADIATION_MODEL.SURFACE_UNIFORM:
                self.TS.radiation_model = model
                self.TS.Tambient[None] = float(param)
            elif model == RADIATION_MODEL.ROSSELAND:
                self.TS.radiation_model = model
                self.TS.rosseland_model = True
                self.TS.rosseland_particle_dp = float(param)
            else:
                # 不静默降级：P1_APPROACH / REAL_RADIATION 无内核实现，静默 no-op
                # 会让用户以为辐射生效了（P1 从未实现）。
                raise NotImplementedError(
                    f"radiation model {model!r} is not implemented; "
                    "supported: SURFACE_UNIFORM, ROSSELAND"
                )

    def set_pyro_mass_enthalpy(self, enabled: bool = True) -> None:
        """Credit the pyrolysis gas mass source with its BIRTH enthalpy (defect 9).

        Role: parity with ``LBM_ax.set_pyro_mass_enthalpy`` (ax ``_chemical.py:665-686``,
        the OpenFOAM ``heatUpGas`` book). Why: ax injects ``drho`` AND the sensible heat
        the newborn gas carried in the solid --
        ``TF.dS += (T_s - T_f) * drho / (rho * v_scale)`` -- while 2D/3D injected the
        mass only, so the gas channel received mass without energy and the gas/solid
        exchange ran cold by an amount that grows with the pyrolysis rate.

        Default OFF: turning it on changes digits, so only legs that declare
        ``basic.pyroMassSourceEnthalpy: true`` get the term (the loader routes the key
        here instead of warning "axisymmetric-only, ignored").
        """
        self._pyro_mass_enthalpy = bool(enabled)

    def set_fluid_capacity_volumetric(self, enabled: bool = True) -> None:
        """Book the gas heat capacity on the PORE volume (``basic.fluidCapacityVolumetric``).

        Role: parity with ``LBM_ax.set_fluid_capacity_volumetric``
        (``src/LBM/LBM_ax/_io.py:856``): OpenFOAM builds the gas exchange capacity as
        ``rho_g*Cp_g*phi`` (volPyrolysis.C:1305), and ax has this ON by default. 2D/3D
        used to answer "axisymmetric-only key, ignored" for it while every park6 3D
        config declares it -- a caliper mismatch that the parity twin generator billed
        as "same", so the porous shell booked the gas capacity of the WHOLE cell
        (eps = 0.4 => 2.5x too much gas heat capacity, and the LTNE exchange flux
        handed to the solid scaled with it).

        ON multiplies the gas volumetric capacity by ``eps = 1 - solid`` and divides the
        DERIVED fluid diffusivity by the same factor (the two sites must move together,
        as in ax). Default OFF keeps every archived 2D/3D digit.

        Compile-time (read via ``ti.static``): call it before ``init_simulation``; the
        loader applies it before the kernels compile.
        """
        self._fluid_capacity_volumetric = bool(enabled)

    def set_specie_capacity_poly(self, specieName, poly, unit=None) -> None:
            """Set species: polynomial heat capacity.

            ``poly`` = list[5], ``c0 + T*(c1 + T*(c2 + T*(c3 + T*c4)))``.
            """
            specie = self.species[self.specieName.index(specieName)]
            specie.cm_poly = list(poly)
            specie.thermo_model = THERMO_MODEL.POLYNOMIAL
            if unit is not None:
                specie.unit = unit

    def set_specie_conductivity(self, name, lamb) -> None:  # Thermal conductivity
            specie = self.species[self.specieName.index(name)]
            specie.cond_model = CONDUCTIVITY_MODEL.CONSTANT
            specie.cond = lamb

    def set_specie_conductivity_poly(self, name, poly) -> None:  # Thermal conductivity
            specie = self.species[self.specieName.index(name)]
            specie.cond_model = CONDUCTIVITY_MODEL.POLYNOMIAL
            specie.cond_poly = list(poly)

    def set_TF_temperature_profile(
            self,
            face: int,
            profile: TEMPERATURE_PROFILE,
            T_start: float,
            T_end: float = None,
            rate: float = None,
            t_step: float = None,
        ):
            """Set fluid temperature boundary time-temperature profile.

            ``face`` uses the format's own numbering (2D: 0=left, 1=right,
            2=bottom, 3=top; 3D: 0=x-, 1=x+, 2=y-, 3=y+, 4=z-, 5=z+).
            ``profile``: FIXED (constant T_start), LINEAR_RAMP (``rate`` [K/s],
            clamped at T_end), STEP (``t_step`` [s], T_end after), CONSTANT_RATE
            (``rate`` [K/s], unbounded).
            """
            self.TF_profile[face] = profile
            self.TF_bc_start[face] = T_start
            if profile == TEMPERATURE_PROFILE.FIXED:
                self.TF.set_s_BC_value(face, T_start)
            elif profile == TEMPERATURE_PROFILE.LINEAR_RAMP:
                self.TF_bc_end[face] = T_end if T_end is not None else T_start
                self.TF_bc_rate[face] = rate if rate is not None else 0.0
                self.TF.set_s_BC_value(face, T_start)
            elif profile == TEMPERATURE_PROFILE.STEP:
                self.TF_bc_end[face] = T_end if T_end is not None else T_start
                self.TF_bc_tstep[face] = t_step if t_step is not None else 0.0
                self.TF.set_s_BC_value(face, T_start)
            elif profile == TEMPERATURE_PROFILE.CONSTANT_RATE:
                self.TF_bc_rate[face] = rate if rate is not None else 0.0
                self.TF.set_s_BC_value(face, T_start)
            elif profile == TEMPERATURE_PROFILE.PIECEWISE_LINEAR:
                raise ValueError("Use set_TF_temperature_profile_segments() for PIECEWISE_LINEAR")

    def set_TS_temperature_profile(
            self,
            face: int,
            profile: TEMPERATURE_PROFILE,
            T_start: float,
            T_end: float = None,
            rate: float = None,
            t_step: float = None,
        ):
            """Set solid temperature boundary time-temperature profile.

            Same face numbering and profile modes as ``set_TF_temperature_profile``.
            """
            self.TS_profile[face] = profile
            self.TS_bc_start[face] = T_start
            if profile == TEMPERATURE_PROFILE.FIXED:
                self.TS.set_s_BC_value(face, T_start)
            elif profile == TEMPERATURE_PROFILE.LINEAR_RAMP:
                self.TS_bc_end[face] = T_end if T_end is not None else T_start
                self.TS_bc_rate[face] = rate if rate is not None else 0.0
                self.TS.set_s_BC_value(face, T_start)
            elif profile == TEMPERATURE_PROFILE.STEP:
                self.TS_bc_end[face] = T_end if T_end is not None else T_start
                self.TS_bc_tstep[face] = t_step if t_step is not None else 0.0
                self.TS.set_s_BC_value(face, T_start)
            elif profile == TEMPERATURE_PROFILE.CONSTANT_RATE:
                self.TS_bc_rate[face] = rate if rate is not None else 0.0
                self.TS.set_s_BC_value(face, T_start)
            elif profile == TEMPERATURE_PROFILE.PIECEWISE_LINEAR:
                raise ValueError("Use set_TS_temperature_profile_segments() for PIECEWISE_LINEAR")

    def load_cantera(self, file: str) -> None:
            """Load species and reactions from a cantera mechanism yaml file."""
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
                    # float() is load-bearing: a YAML A written as an integer
                    # literal (4_320_000_000) reaches Taichi as i32 and dies at
                    # kernel compile with "Integer literal ... exceeded the range
                    # of default_ip: i32". Coerced here, once, for every format.
                    A = float(reaction_info["rate-constant"]["A"])
                    Ea = float(reaction_info["rate-constant"]["Ea"])
                    b = float(reaction_info["rate-constant"]["b"])
                    self.add_reaction(
                        reaction_info["equation"], A, Ea, b, unit=SPECIE_UNIT.MOLE, fixDH=False
                    )
