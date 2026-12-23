"""IO mixin for the axisymmetric LBM solver.

Role:
    AxialInput / AxialOutput: the config-facing setters (BC, IC, properties,
    closure switches) and the axisym writers -- VTK / PVD, checkpoints, point
    probes. SharedIOMixin carries what 2D/3D agree on; this file owns what the
    (r, z) layout makes different (G = r*f, cell-centred r_field).
Callers:
    __init__.py (bases of LBM2DAxialSolver); the config loader and tests drive
    it through the solver instance.
"""

import os
import warnings

import numpy as np
import taichi as ti

from visualization_tool.PVD import PVDWriter

from ..common._shared_io import SharedIOMixin, _occupancy_fraction, check_Trange
from ..util.checkpoint import atomic_savez, find_latest_checkpoint, validate_ckpt_shapes
from ..util.constant import (
    EPS,
    OMEGA_BGK_MAX,
    OMEGA_BGK_NU_FLOOR,
    OMEGA_SCALAR_MAX,
    SLBM_NU_EFF_FLOOR,
    SLBM_TAU_FLOOR,
    TAU_MIN,
    R,
)
from ..util.flag import (
    BC_FLOW,
    COLLISION_MODEL,
    CONDUCTIVITY_MODEL,
    PORO_MODEL,
    RADIATION_MODEL,
    SPECIE_UNIT,
    STREAMING_MODEL,
    TEMPERATURE_PROFILE,
    THERMAL_DIFF_MODEL,
    THERMO_MODEL,
    VISCOSITY_MODEL,
)
from ..util.validation import require_number, require_temperature_segments
from ._core import AxialLBMBase
from ._eucken import eucken_conductivity
from ._flow import _Z_FACE_OPEN_PROJECTION


def require_temperature_module(solver):
    """Raise unless the thermal module is on: SUTHERLAND mu(T) reads TF there."""
    if getattr(solver, "temperature", False):
        return
    raise ValueError(
        "viscosity type=sutherland needs the temperature module "
        "(module.temperature: true): mu(T) is evaluated from the pore-gas TF "
        "field, which is never initialised without it. Use type: constant instead."
    )


class _AxSpecieProxy:
    """Cross-format species surface for LBM_ax.

    LBM_ax stores species in the raw sp_FIX_S / sp_S lists; this proxy exposes the
    name / S / dS / fix / isInert surface that app.py sampling and the run loop expect
    from the 2D/3D Specie objects.
    """

    def __init__(self, name: str, fix: bool, S, dS, molemass: float = 1.0):
        self.name = name
        self.fix = bool(fix)
        self.FIX = self.fix
        self.S = S
        self.dS = dS
        self.isInert = False
        self.molemass = molemass
        self.enthalpy = 0.0
        self.thermo_model = THERMO_MODEL.CONSTANT
        self.unit = SPECIE_UNIT.MASS  # default mass-based (shared convention)


class AxialInput(AxialLBMBase, SharedIOMixin):
    """Axisymmetric solver input configuration mixin."""

    def init_python(self):
        """Placeholder: initialize Python-level fields before kernel init."""
        pass

    def enable_ibm(self, model):
        """Enable Immersed Boundary coupling on the (r, z) meridional plane.

        Only strict AB is wired: the marker force enters the strict Guo acceleration
        channel (_acceleration / _acceleration_at_velocity) with kernel momentum weight
        W = 1. AA/SLBM reject loudly rather than no-op.
        """
        from ..util.flag import IBM_MODEL, STREAMING_MODEL

        if self.streaming_model != STREAMING_MODEL.AB:
            raise NotImplementedError(
                "ax IBM requires AB streaming (got streaming="
                f"{self.streaming_model!r}); AA/SLBM need their own derivation"
            )
        if model == IBM_MODEL.NONE:
            self._has_ibm = False
            self.ibm.ibm_model = IBM_MODEL.NONE
        elif model == IBM_MODEL.DIRECT_FORCING:
            self._has_ibm = True
            self.ibm.ibm_model = model
            self.ibm.update_guo_factor()
        else:
            raise ValueError(f"Unknown IBM model: {model}")

    def enable_psc(self):
        """Enable PSC / IMB coupling on the (r, z) meridional plane.

        Only strict AB + BGK is wired so far; AA/SLBM/MRT reject loudly rather
        than accept the switch and drop the solid coupling.
        """
        from ..util.flag import COLLISION_MODEL, STREAMING_MODEL

        if self._has_ibm:
            raise ValueError(
                "PSC and IBM cannot be enabled together: both couple the same "
                "immersed bodies. Choose one (basic.psc vs basic.ibm)."
            )
        if self.streaming_model not in (STREAMING_MODEL.AB, STREAMING_MODEL.SLBM):
            raise NotImplementedError(
                "ax PSC requires AB or SLBM streaming (got streaming="
                f"{self.streaming_model!r})"
            )
        if self.collision_model not in (COLLISION_MODEL.BGK, COLLISION_MODEL.MRT):
            raise NotImplementedError(
                f"ax PSC is implemented for BGK/MRT only so far (got {self.collision_model.name})"
            )
        self.psc.enable()
        self._has_psc = True

    def set_moisture_front_length(self, length_m: float) -> None:
        """Arm front-limited drying: rate x 1/(1 + depth/length_m) on the moisture reaction.

        ``length_m`` is the vapour-front penetration depth (m). Larger values approach the
        volumetric baseline (w -> 1); smaller values confine drying to a thin surface layer.
        The weight is seeded once, in ``init_simulation``, from the loaded solid mask.
        """
        length = float(length_m)
        if not (length > 0.0):
            raise ValueError(
                "chemicalProperties.moistureFrontLength must be > 0 [m], got "
                f"{length_m!r}"
            )
        self.moisture_front_length = length
        self.moisture_front_on = True

    def _seed_moisture_front(self) -> None:
        """Fill ``moisture_front_w`` from the solid-mask depth (no-op unless armed)."""
        if not self.moisture_front_on:
            return
        from ..GEO.sdf import sdf_from_mask

        solid = np.asarray(self.solid.to_numpy()) > 0.0
        if not solid.any():
            raise ValueError(
                "chemicalProperties.moistureFrontLength: no solid cell to measure the "
                "drying front depth from"
            )
        depth = np.clip(sdf_from_mask(solid, self.dx), 0.0, None)
        w = 1.0 / (1.0 + depth / self.moisture_front_length)
        self.moisture_front_w.from_numpy(np.ascontiguousarray(w, dtype=np.float32))

    def _param_to_ndarray(self, param):
        """Convert scalar/path/array to an ``(nr, nz)`` ndarray (ax fields are 2-D)."""
        if isinstance(param, (int, float)):
            return float(param) * np.ones((self.nr, self.nz), dtype=np.float32)
        if isinstance(param, str):
            arr = np.loadtxt(param, dtype=np.float32)
            return np.reshape(arr, (self.nr, self.nz), order="F")
        return np.asarray(param, dtype=np.float32)

    def init_specie(self, name, param):
        """Initialize a species field: FIX species -> sp_FIX_S, others -> sp_S.

        Maps the species_objs index to the per-list index; the shared version
        writes self.species[idx].S, which LBM_ax does not have.
        """
        arr = self._param_to_ndarray(param)
        fix_c = 0
        nonfix_c = 0
        for i, sp in enumerate(self.species_objs):
            if sp.name == name:
                if sp.FIX:
                    self.init_field(self.sp_FIX_S[fix_c], arr)
                    # Seed the reactive zone: any cell that starts with a
                    # solid reactant (biomass wood, etc.) is a chemistry host.
                    # Inert porous zones (quartz) and the gas stay 0 and are
                    # excluded by the update_dS gate — so a fluid->solid
                    # reaction can never deposit solid into a non-biomass
                    # cell.  (Only the positive footprint matters; the mask is
                    # OR-accumulated across all solid species ICs.)
                    if np.any(arr > 0.0):
                        self.react_zone.from_numpy(
                            np.maximum(
                                self.react_zone.to_numpy(),
                                (arr > 0.0).astype(np.float32),
                            )
                        )
                        self.react_zone_any[None] = 1
                else:
                    self.init_field(self.sp_S[nonfix_c], arr)
                return
            if sp.FIX:
                fix_c += 1
            else:
                nonfix_c += 1
        raise ValueError(f"Unknown species '{name}' in init_specie")

    def set_porous_solid(
        self, mask_s: np.ndarray, porosity: float, rhos: float,
        exchange_surface: float = 1.0, exchange_coef: float = 1.0,
    ) -> None:
        """Set porous solid from a geometry mask (axisymmetric fields).

        Overrides the shared version, which reaches TS.exchangeSurface / TS.exchangeCoef
        (2D/3D naming). The mask's exact cut-cell occupancy fraction must be preserved,
        not re-binarized.
        """
        occ = _occupancy_fraction(mask_s).astype(np.float32)
        solid_frac = (1.0 - porosity) * occ
        self.add_solid(solid_frac)
        self.add_rho_solid(rhos * occ)
        # Freeze the t=0 apparent density for the `derived` solid diffusivity
        # (see _step_sources.py::_solid_diffusivity): the kernel must keep
        # dividing by the density the tabulated k was paired with, not by the
        # mass that pyrolysis later removes.
        self.rhos_ref.from_numpy(self.rhos.to_numpy())
        if self.temperature:
            # OCCUPANCY IS APPLIED ONCE, ON THE AREA: h (W/m^2K) is an intensive
            # per-area coefficient and must NOT be scaled by the cut cell's
            # occupancy -- doing so made the convective dose 4.2 % low at dx = 1 mm
            # against 985 W, while the kernel divides by cp*rhos = cp*rho*occ.
            existing_surf = self.TS_exchangeSurface.to_numpy()
            self.TS_exchangeSurface.from_numpy(
                np.maximum(existing_surf, exchange_surface * occ)
            )
            existing_coef = self.TS_exchangeCoef.to_numpy()
            self.TS_exchangeCoef.from_numpy(
                np.maximum(existing_coef, exchange_coef)
            )
        # Snapshot the initial solid fraction unconditionally: the conversion
        # degree gamma = 1 - solid/solid0 must be defined even when
        # porosityEvolution itself is off.
        self.solid0.from_numpy(self.solid.to_numpy())

    def set_emissivity_udf(self, expr: str) -> None:
        """Emissivity as a UDF of the local physical temperature (Kelvin).

        The formula string is AST-whitelist-compiled into a taichi func plus a numpy twin
        by LBM.common._udf; the per-cell emissivity field is ignored while the UDF is
        active (the formula owns the base value too).
        """
        from LBM.common._udf import compile_expression

        self.TS_emis_udf, self.TS_emis_udf_np = compile_expression(expr, ["T"])
        self.emis_udf_on = True

    def set_darcy_udf(self, expr: str, mask=None) -> None:
        """Darcy coefficient as a UDF of X (conversion degree, 0..1) and eps.

        Refreshed every step: Taichi 1.7.4 mis-compiles UDF calls inside drag-path
        kernels, so the refresh runs in its own host path / standalone kernel. ``mask``
        scopes the refresh to the calling zone's cells -- multi-zone cases would
        otherwise overwrite wall/plug coefficients.
        """
        import numpy as np

        from LBM.common._udf import compile_expression

        self.TS_darcy_udf, self.TS_darcy_udf_np = compile_expression(expr, ["X", "eps"])
        if not self._evo_solid0_taken:
            # X needs the solid0 snapshot even in standalone-darcy configs
            self.solid0.from_numpy(self.solid.to_numpy())
            self._evo_solid0_taken = True
        if mask is not None:
            m = np.asarray(mask) > 0
            cur = self._evo_mask.to_numpy() > 0
            self._evo_mask.from_numpy((cur | m).astype(np.float32))
        elif not self.poro_evo and not self.darcy_udf_on:
            # standalone darcyUdf: scope to the whole solid envelope
            self._evo_mask.from_numpy((self.solid.to_numpy() > 0).astype(np.float32))
        self.darcy_udf_on = True

    def set_porosity_evolution(self, rho_matrix: float, mask=None) -> None:
        """Enable conversion-driven porosity evolution (AB path).

        ``rho_matrix = rho0/(1-eps0)`` is the constant true skeletal density (e.g.
        630/0.6 = 1050 kg/m^3). The per-step recompute lives in
        AxialEvolution.refresh_evolution_fields, NOT in the chemistry block. ``mask`` =
        the calling zone's cells; multi-zone cases MUST scope it or wall/plug cells are
        rewritten. Zones OR-accumulate masks.
        """
        import numpy as np

        solid_np = self.solid.to_numpy()
        m = (np.asarray(mask) > 0) if mask is not None else (solid_np > 0)
        if not self._evo_solid0_taken:
            self.solid0.from_numpy(solid_np)
            self._evo_solid0_taken = True
        if not self.poro_evo:
            self._evo_mask.from_numpy(m.astype(np.float32))
        else:
            # second evolution zone: OR the masks, fill its rho_matrix
            cur = self._evo_mask.to_numpy() > 0
            self._evo_mask.from_numpy((cur | m).astype(np.float32))
        rm = self.rho_matrix.to_numpy()
        rm[m] = float(rho_matrix)
        self.rho_matrix.from_numpy(rm.astype(np.float32))
        self.poro_evo = True

    def set_evolution_refresh_backend(self, backend: str) -> None:
        """Deprecated shim: the ax conversion-field refresh is device-only.

        "kernel" is accepted (now the only backend). "numpy" is accepted with a
        DeprecationWarning and mapped to the device kernel -- bitwise parity is pinned, so
        an archived config keeps its physics. Anything else raises.
        """
        if backend == "kernel":
            return
        if backend == "numpy":
            warnings.warn(
                "refreshBackend 'numpy' is deprecated and ignored: the ax "
                "conversion-field refresh is device-only since  "
                "(bitwise identical, ~95x cheaper). Use 'kernel' or drop the "
                "key.",
                DeprecationWarning,
                stacklevel=2,
            )
            return
        raise ValueError(
            f"evolution refresh backend must be 'kernel' (or the deprecated "
            f"'numpy'), got {backend!r}"
        )

    def set_evolution_refresh_interval(self, interval: int) -> None:
        """Refresh the conversion-driven fields every ``interval`` steps (default 1).

        Porosity/permeability evolve on diffusion timescales; N>1 amortizes the
        refresh on either backend.
        """
        interval = int(interval)
        if interval < 1:
            raise ValueError(f"evolution refresh interval must be >= 1, got {interval}")
        self.evo_refresh_interval = interval

    def seed_rhos_refresh_envelope(self) -> bool:
        """Give the ``rhos`` refresh a mask on configs that declare NO evolution zone.

        _evo_mask is written only by set_porosity_evolution / set_darcy_udf, so families
        declaring neither ran the refresh writing NOTHING. Guarded three times: only
        when the mask is empty (a declared zone keeps its scope), only when
        _ab_refresh_rhos is on, and only when the case HAS a solid FIX specie to sum
        (else rhos would be ZEROED inside the solid). Returns True when a mask was
        seeded.
        """
        if not self._ab_refresh_rhos:
            return False
        if not any(self.sp_fix_is_solid):
            return False  # no solid FIX specie to sum
        current = self._evo_mask.to_numpy() > 0
        if current.any():
            return False  # a declared evolution zone owns the scope
        envelope = self.solid.to_numpy() > 0
        if not envelope.any():
            return False
        self._evo_mask.from_numpy(envelope.astype(np.float32))
        # Host-only marker that the refresh can write `rhos` on this config: a
        # field read here would re-introduce the device round trip the
        # device-only refresh removed.
        self._seeded_rhos_envelope = True
        return True

    def load_stl(
        self, stl_path, scale: list = None, translate: list = None, rotate: list = None, **kwargs
    ):
        """Voxelize an STL mesh onto the axisymmetric (nr, nz) grid.

        The mesh is sampled on the y = 0 plane, i.e. the ax (r, z) plane: cell (i, j) is
        solid when the 3D point (x=r_i, y=0, z=z_j) lies inside the transformed mesh.
        The reader trims to (round(Lx/dx), round(Ly/dx)) while the grid is
        nr = int(Lx/dx) + 1, so masks are zero-padded at the far end.

        Returns (mesh_array, surface_array, distance_array), each (nr, nz).
        """
        from ..GEO.STL import StlReader

        # Axisymmetric rotation remap: the ax grid is the (r, z) half-plane, so
        # a tilt IN that plane is a rotation about the reader's Z axis. Users
        # write it as "about the axial direction" (rotate_y), which spins the
        # r-extent into the clipped theta slice: remap [y, z] -> [z, y].
        if rotate is not None and len(rotate) >= 3:
            rotate = [float(rotate[0]), float(rotate[2]), float(rotate[1])]

        stl_reader = StlReader(self.Lr, self.Lz, self.dx, self.dx, 2, logger=kwargs["logger"])
        # Forward the strict-geometry/metrics requests (geometry.<zone>.
        # volumeFraction: true). Dropping them silently degraded every ax zone
        # to a binary voxel mask -- interface_area=None broke
        # radiationProperties.surfaceAreaMode=strictGeometry.
        result = stl_reader.voxel_stl(
            stl_path,
            scale,
            translate,
            rotate,
            strict_geometry=bool(kwargs.get("strict_geometry", False)),
            geometry_metrics=bool(kwargs.get("geometry_metrics", False)),
            axisymmetric=bool(kwargs.get("axisymmetric", hasattr(self, "r_field"))),
            target_measure=kwargs.get("target_measure"),
            target_area=kwargs.get("target_area"),
        )
        voxel, surface, dist = result[:3]
        nr, nz = self.nr, self.nz
        nvx, nvy, _ = voxel.shape
        mesh_pad = np.zeros((nr, nz), dtype=np.float32)
        surf_pad = np.zeros((nr, nz), dtype=np.float32)
        dist_pad = np.zeros((nr, nz), dtype=np.float32)
        mesh_pad[:nvx, :nvy] = voxel[..., 0]
        surf_pad[:nvx, :nvy] = surface[..., 0]
        dist_pad[:nvx, :nvy] = dist[..., 0]
        if len(result) > 3 and result[3] is not None:
            return mesh_pad, surf_pad, dist_pad, result[3]
        return mesh_pad, surf_pad, dist_pad

    # Viscosity (overrides SharedIOMixin: LBM_ax uses plain float visco)
    def set_viscosity(self, mu: float) -> None:
        """Set constant viscosity: ``mu`` is the physical kinematic nu [m^2/s],
        stored as the lattice ``self.visco`` = mu*dt/dx**2; every consumer uses
        ``tau = 3*visco + 0.5``.

        Do NOT add a ``tau = 6*nu/rho`` compensation for the forced Guo scheme: no such
        compensation exists in src/ and _macro_local builds equilibrium on the
        half-shifted u0 + a/2, so restoring it would double-correct.
        """
        mu = self._checked_constant_viscosity(mu, "flowProperties.viscosity")
        self.visco = mu * self.dt / self.dx**2
        self.viscosity_model = VISCOSITY_MODEL.CONSTANT
        self._check_slbm_tau_floor()
        self._check_bgk_omega_floor()
        self._sync_mrt_shear_rates()

    # Single-sourced floor: see util/constant.py::SLBM_TAU_FLOOR for
    # provenance and retirement.
    _SLBM_TAU_FLOOR = SLBM_TAU_FLOOR
    _SLBM_NU_EFF_FLOOR = SLBM_NU_EFF_FLOOR

    def _bgk_omega_bound(self):
        """Does the derived BGK bound bind, and by how much? Single source.

        Returns (binds, factor) with factor = OMEGA_BGK_NU_FLOOR / nu_lu (> 1) or
        None when nu_lu <= 0. Both the load-time refusal and the one-shot
        advisory read this, so they cannot disagree. SLBM and Sutherland are
        excluded: SLBM has its own tighter floor, Sutherland evaluates nu per
        cell from T and cannot be judged here.
        """
        if getattr(self, "streaming_model", None) == STREAMING_MODEL.SLBM:
            return False, None
        if getattr(self, "viscosity_model", None) == VISCOSITY_MODEL.SUTHERLAND:
            return False, None
        nu_lu = float(getattr(self, "visco", 0.0))
        if nu_lu >= OMEGA_BGK_NU_FLOOR:
            return False, None
        return True, (OMEGA_BGK_NU_FLOOR / nu_lu) if nu_lu > 0.0 else None

    def _advise_bgk_omega_bound(self) -> None:
        """WARN when the in-kernel omega cap would silently inflate nu.

        A direct ``s.visco = X`` bypasses _check_bgk_omega_floor and the kernel's
        ti.min(omega, OMEGA_BGK_MAX) backstop then runs a larger viscosity
        (measured 3.33x at nu_lu=1e-5). Warns rather than refuses because the
        sub-floor direct assignments in the tree are scalar/conduction runs that
        use a tiny flow viscosity as a "flow irrelevant" idiom.
        """
        binds, factor = self._bgk_omega_bound()
        if not binds:
            return
        shown = f"{factor:.2f}x" if factor else "an unbounded multiple of"
        warnings.warn(
            f"ax BGK: nu_lu={float(getattr(self, 'visco', 0.0)):.5e} is below the "
            f"derived stability bound (tau > 0.5, omega < 2), so the in-kernel "
            f"omega cap runs {shown} the requested viscosity "
            f"(OMEGA_BGK_NU_FLOOR={OMEGA_BGK_NU_FLOOR:.5e}). This run set `visco` "
            "directly, which bypasses the load-time refusal in `set_viscosity`; "
            "call `set_viscosity` if this is a flow case.",
            RuntimeWarning, stacklevel=2,
        )

    def _check_bgk_omega_floor(self) -> None:
        """REFUSE an ax BGK run whose nu_lu the derived stability bound cannot carry.

        tau > 0.5 <=> omega < 2 <=> TAU_MIN, so nu_lu >= OMEGA_BGK_NU_FLOOR = 3.3333e-5
        LU; a request below it is a loud ERROR, never a silent substitution. Do NOT
        reintroduce an OMEGA_BGK_MAX clamp: it once pinned omega to 1.8 and ran
        nu_lu = 0.015 at +23.5 % viscosity. NOT covered: Sutherland (nu is per-cell from
        T) and SLBM (own tighter floor).
        """
        binds, factor = self._bgk_omega_bound()
        if not binds:
            return
        nu_lu = float(getattr(self, "visco", 0.0))
        shown = f"{factor:.1f}x" if factor else "an unbounded multiple of"
        raise ValueError(
            f"BGK: nu_lu={nu_lu:.5e} is below what the derived BGK stability "
            f"bound can carry at this dt/dx. The condition is tau > 0.5 "
            f"(omega < 2, TAU_MIN={TAU_MIN}), which bounds "
            f"nu_lu >= OMEGA_BGK_NU_FLOOR = {OMEGA_BGK_NU_FLOOR:.5e}. This is "
            "an ERROR, not a warning: the previous behaviour silently ran "
            f"{shown} the requested viscosity by "
            "clamping omega to OMEGA_BGK_MAX. Fix it by raising dx or dt so "
            "nu_lu lands at or above the floor."
        )

    def _check_slbm_tau_floor(self) -> None:
        """REFUSE an SLBM run whose requested viscosity the kernel cannot carry.

        _slbm.py relaxes with omega = 1/max(tau, SLBM_TAU_FLOOR) and pulls
        eff_rho = (1-omega)*rho_nb + omega*rho_local, so the floor pins the effective
        viscosity at SLBM_NU_EFF_FLOOR; below it the pull weight goes NEGATIVE and the
        reconstruction is unstable. The constructor default visco = 1/6 sits below the
        floor (1.10x).

        Do NOT port the 2D w = min(5.98*nu_lu, 0.95) pull: 5.98 is a 2D Cartesian
        calibration.
        """
        if getattr(self, "streaming_model", None) != STREAMING_MODEL.SLBM:
            return
        nu_lu = float(self.visco)
        floor = SLBM_NU_EFF_FLOOR
        if nu_lu >= floor:
            return
        pull = 1.0 - 1.0 / SLBM_TAU_FLOOR
        raise ValueError(
            f"SLBM: nu_lu={nu_lu:.5f} is below the in-kernel tau floor "
            f"{SLBM_TAU_FLOOR} (omega <= {1.0 / SLBM_TAU_FLOOR:.5f}), so the "
            f"effective viscosity would be pinned at {floor:.5f} LU^2/step = "
            f"{floor / nu_lu:.1f}x the requested value -- the neighbour pull "
            f"weight cannot fall below {pull:.5f} and the update degenerates to "
            "almost pure local equilibrium. This is an ERROR, not a warning: "
            "the previous behaviour silently ran the inflated viscosity (the "
            "constructor default visco=1/6 sits below the floor, so EVERY "
            "default-built SLBM solver ran at 1.10x). The floor is a real "
            "limit of the velocity-level reconstruction on this stream (it is "
            "unstable for omega > 1), NOT a tuning knob: LBM2D retired the same "
            "clamp on  but replaced it with a CALIBRATED pull "
            "(5.98*nu_lu; its derived value is 2*nu_lu) measured on 2D "
            "Cartesian geometry, which does not transfer to the ax radial "
            f"reconstruction. Fix it by raising dx or dt so nu_lu lands at or "
            f"above {floor:.5f}, or by using the AB/AA format."
        )

    def _check_axis_face_bc(self) -> None:
        """REFUSE an explicit face-0 BC the distribution-carrying formats ignore.

        Face 0 is the geometric symmetry axis (row at r = dx/2), so AB/AA always solve it
        as the axis and a stored bc[0] never reaches the kernel (axis/wall/symmetric give
        a BIT-IDENTICAL profile). The live knob is set_axis_bc("specular"|"bb").
        ``periodic`` is not refused (constructor default); SLBM is exempt because it DOES
        read bc[0].
        """
        if getattr(self, "streaming_model", None) == STREAMING_MODEL.SLBM:
            return
        bc = getattr(self, "bc", None)
        if not bc:
            return
        stored = int(bc[0])
        if stored in (int(BC_FLOW.axis), int(BC_FLOW.periodic)):
            return
        try:
            spelled = BC_FLOW(stored).name
        except ValueError:
            spelled = repr(stored)
        raise ValueError(
            f"ax face 0 is the geometric symmetry axis (r = 0 by construction), "
            f"but bc[0] = {spelled} was set on a distribution-carrying run "
            "(AB/AA).  Those formats always solve face 0 as the axis, so that "
            "value is SILENTLY IGNORED -- measured : axis / wall / "
            "symmetric at face 0 give a BIT-IDENTICAL strict-AB profile while "
            "set_axis_bc() does change it.  Set bc[0] = BC_FLOW.axis (or call "
            "set_BC(0, BC_FLOW.symmetric), which maps to it), and choose the "
            "axis treatment with set_axis_bc('specular' | 'bb').  This is an "
            "ERROR, not a warning."
        )

    def _sync_mrt_shear_rates(self) -> None:
        """Synchronize the axisymmetric MRT relaxation rates to the BGK rate.

        DEFAULT = the degenerate set, every mode at omega = 1/(3*nu + 0.5): with the
        force in moment space that IS the BGK branch, so archived ax MRT legs stay
        bit-identical. The conserved rows may NOT go to rate 0 -- _macro_local leaves the
        radial moment offset by -Phi3/2 and the geometric source feeds it back with
        gain > 1 at the axis row for nu > 1/6 (measured +0.134/step at nu = 0.25).

        MRT still buys the GHOST rows e/eps/q_r/q_z = 1.1/1.0/1.2/1.2. Cached on visco.
        """
        visco = self.visco
        if getattr(self, "_srt_visco_synced", None) == visco:
            return
        tau_col = 3.0 * visco + 0.5
        omega = min(1.0 / tau_col, OMEGA_BGK_MAX)
        if getattr(self, "_mrt_use_wang", False):
            wang = (omega, 1.1, 1.0, omega, 1.2, omega, 1.2, omega, omega)
            for _k in range(9):
                self.s_mrt[_k] = wang[_k]
        else:
            for _k in range(9):
                self.s_mrt[_k] = omega
        self._srt_visco_synced = visco

    def set_mrt_rates_wang(self) -> None:
        """Opt into the published Wang-Guo-Zheng (2010) independent GHOST rates.

        Independent is the ghost block only -- e 1.1, eps 1.0, q_r 1.2, q_z 1.2. Mass,
        the two momentum rows and the two shear rows stay at omega: a REQUIREMENT of the
        volumetric axisymmetric formulation (derivation in _sync_mrt_shear_rates).

        Call before the first step; the rates are a runtime field, so a later call is
        honoured.
        """
        self._mrt_use_wang = True
        self._srt_visco_synced = None  # force re-sync on next step

    def set_mrt_axis_closure(self) -> None:
        """EXPERIMENTAL, NOT ACCEPTED: axis-row regular source.

        Drops the geometric content from the axis row's radial drive (A_r = a_r, Phi_3 =
        Phi_4 = 0, Phi_5 = r0*rho*a_z). Measured: the NaN is gone but the rest state is
        destroyed (max|rho-1| settles at 0.776, driven pipe 31 % off the BGK profile).
        Kept only as the record of a falsified hypothesis; NOT wired to anything. MUST
        BE CALLED BEFORE THE FIRST STEP (flag read through ti.static).
        """
        self._mrt_axis_regular = True

    def set_viscosity_sutherland(
        self, As: float, Ts: float, dynamic: bool = False
    ) -> None:
        """Temperature-dependent viscosity: ``mu = As T^(3/2)/(T + Ts)``.

        ``dynamic=False`` (default, historical) reads As as a KINEMATIC nu [m^2/s].
        ``dynamic=True``: the same polynomial is OpenFOAM's DYNAMIC mu, converted with
        nu = mu/rho_g, rho_g = P0/(R_mix*T); without it nu is under-predicted by rho_g
        (2.16x at 736 K). Requires flowProperties.gasState.

        Rejected, never a silent fall-back: MRT (rates host-baked from the scalar visco)
        and SLBM (tau from the scalar visco).
        """
        As = require_number("set_viscosity_sutherland: As [Pa s / K^1.5]", As, positive=True)
        Ts = require_number("set_viscosity_sutherland: Ts [K]", Ts, positive=True)
        require_temperature_module(self)
        if self.collision_model == COLLISION_MODEL.MRT:
            raise ValueError(
                "set_viscosity_sutherland is not supported with MRT on ax: the "
                "shear rates s_mrt[7]/[8] are set on the host from the scalar "
                "visco (_sync_mrt_shear_rates) and would silently stay at the "
                "reference value while BGK-family collisions followed mu(T). "
                "Use collision: bgk, or keep viscosity type: constant.")
        if self.streaming_model == STREAMING_MODEL.SLBM:
            raise ValueError(
                "set_viscosity_sutherland is not supported with SLBM on ax: "
                "_slbm.py takes tau from the scalar visco and is not wired to "
                "mu(T). Use streaming: ab (or aa), or keep type: constant.")
        self.sutherland_coef = [float(As), float(Ts)]
        # The dynamic arm needs P0 and R_mix, loaded AFTER the viscosity block.
        # The setter records the arm; load_flow_properties validates it once
        # the gas state exists (loud, R16) instead of dividing by a zero here.
        self._p_visc_basis_dynamic = bool(dynamic)
        if hasattr(self, "viscosity_model"):
            self.viscosity_model = VISCOSITY_MODEL.SUTHERLAND

    def _sutherland_nu_range(self):
        """(nu_min, nu_max) in LU across the declared fluid Trange, else None.

        Under SUTHERLAND ``self.visco`` is not the cell value: mu(T) varies with the
        local pore-gas temperature and the lattice rho the kernel divides by is not
        known on the host. Each host gate takes its own conservative end of this bracket
        instead of quoting a reference value. mu = As T^(3/2)/(T+Ts) is monotone
        increasing for T > 0, so the band ends are the extrema.
        """
        if self.viscosity_model != VISCOSITY_MODEL.SUTHERLAND:
            return None
        require_temperature_module(self)
        As, Ts = float(self.sutherland_coef[0]), float(self.sutherland_coef[1])
        f = float(self.dt) / float(self.dx) ** 2
        vals = [As * T ** 1.5 / (T + Ts) * f
                for T in (float(self.TF_v_ref),
                          float(self.TF_v_ref) + float(self.TF_v_scale))]
        return min(vals), max(vals)

    def set_source_mass_projection(self, enabled: bool = True) -> None:
        """Project the flow source's mass moment to zero in the strict AB path.

        RESEARCH hook, default OFF. The porous source has a nonzero mass moment (per-cell
        dH -1.4e-2 at the axis, exactly zero at dc=0) that drains the domain H-total
        linearly. The projection subtracts sum(S)*w9[k] per cell, which is exactly
        mass-neutral.

        Must be set BEFORE the first ``step()`` (compile-time ti.static dispatch).
        """
        self._source_mass_projection = bool(enabled)

    def set_pyro_mass_source(self, enabled: bool = True) -> None:
        """REMOVED -- always raises: the flow always consumes the chemistry source.

        The old OFF arm was a non-conservative dead store (100 % of the produced
        gas stayed out of the pellet's continuity, report §29.3), so the switch
        itself was deleted rather than kept as a guarded option.
        """
        raise ValueError(
            "set_pyro_mass_source was removed: the flow always consumes the "
            "chemistry gas mass source (drho). Delete the call and the "
            "basic.pyroMassSource key."
        )


    def set_pyro_mass_tcalib(self, t_ref) -> None:
        """RETIRED -- raises: it multiplied the continuity source by T_local/T_ref.

        Replacements: :meth:`set_gas_state` (mass converted with the derived rho_g(T)) and
        the porous-side volume projection (div(rho*u) carries the injected volume
        exactly).
        """
        raise ValueError(
            "pyroMassSourceTCalib was retired on : it was a fitted "
            "multiplier whose sign is opposite to the ideal-gas volume response "
            "it claimed to implement, and it broke the species/continuity mass "
            "identity. Declare flowProperties.gasState.referencePressure "
            "instead — that is the derived form of the same physics. Drop the "
            "basic.pyroMassSourceTCalib key. (Legs that relied on the knob can "
            "no longer be reproduced bit-for-bit; their archived anchors are "
            "reproducible by re-running with the gas state declared and no "
            "multiplier.)"
        )

    def set_gas_state(self, p0, r_specific, t_ref=None) -> None:
        """Declare the physical gas state so the gas density can follow T.

        Without it the lattice density is only a normalisation and temperature cannot
        reach the flow field. Declaring it puts back rho_phys = rho_lattice*P0/(R*T) and,
        with basic.pressureEvolution, pins the affine density -> pressure slope
        (p_abs = P0 + k*(rho_lattice - 1), k = rho_ref*u_ref^2/3).

        ``p0`` [Pa] absolute; ``r_specific`` [J/(kg K)] = R_u/M; ``t_ref`` [K] mandatory
        for pressureEvolution (choosing T_ref is choosing rho_ref). Compile-time. A
        physics change, not bookkeeping.
        """
        p0 = float(p0)
        r_specific = float(r_specific)
        if not (p0 > 0.0):
            raise ValueError(f"gasState.referencePressure must be > 0 Pa (got {p0!r})")
        if not (r_specific > 0.0):
            raise ValueError(
                "gasState needs a positive carrier-gas specific gas constant "
                f"R = R_u/M (got {r_specific!r}); declare "
                "chemicalProperties.inertSpecie with a molemass, or pass it "
                "explicitly"
            )
        if t_ref is not None:
            t_ref = float(t_ref)
            if not (t_ref > 0.0):
                raise ValueError(
                    "gasState.referenceTemperature must be > 0 K "
                    f"(got {t_ref!r}); it is the temperature at which rho = 1 is "
                    "the gas at (referencePressure, referenceTemperature)"
                )
        self._gas_p0 = p0
        self._gas_R = r_specific
        self._gas_T_ref = float(t_ref) if t_ref is not None else 0.0

    def set_pyro_projection(self, enabled: bool = True,
                            iters: int = 300, demand: str = "residual",
                            expansion: bool = False,
                            mobility: bool = False) -> None:
        """Carry the injected gas volume in div(rho*u) via a Jacobi projection.

        Default OFF: archived anchors recorded the volume going to density. The injected
        gas has zero momentum, so the solve is div(rho*grad phi) = d with du =
        grad(phi) in Guo second-order form (sum_q dG = 0 exactly). ``demand``:
        "residual" (archived) d = drho - div(rho*u), "source" d = this step's injected
        volume (+ rho*(1/T)*DT/Dt with ``expansion``); ``mobility`` multiplies d by the
        local Darcy capacity 1/(1 + beta/2).

        SCOPE: strict AB only (reads/writes G_buffer); arm before the first step().
        """
        self._require_strict_population_path("pyroVolumeProjection")
        if bool(getattr(self, "_pres_on", False)):
            raise ValueError(
                "basic.pyroVolumeProjection and basic.pressureEvolution are two "
                "answers to the same volume question (the newborn gas has nowhere "
                "to go / it needs a velocity). Arming both counts it twice: pick "
                "the explicit pressure solve or the projection, not both."
            )
        iters = int(iters)
        if iters < 1:
            raise ValueError(
                f"pyroVolumeProjection iters must be >= 1, got {iters!r}"
            )
        demand = str(demand)
        if demand not in ("residual", "source"):
            raise ValueError(
                f"pyroVolumeProjection demand must be 'residual' or 'source', got {demand!r}"
            )
        if expansion and demand != "source":
            raise ValueError(
                "pyroVolumeExpansion adds a divergence demand to the projection's RHS; in "
                "the 'residual' form that RHS is measured as `drho - div(rho*u)` from the "
                "field, so the expansion term would be subtracted back out. Use "
                "demand='source' (basic.pyroVolumeProjectionDemand: source)."
            )
        if mobility and demand != "source":
            raise ValueError(
                "pyroVolumeProjectionMobility throttles the DEMAND, and the 'residual' "
                "demand is not the injected volume but the divergence the developed field "
                "already carries -- throttling that would silently change the archived "
                "form's reading without throttling anything physical. Arming it together "
                "with a form known to amplify (NaN inside tens of steps) would confound the "
                "two. Use demand='source' (basic.pyroVolumeProjectionDemand: source)."
            )
        if bool(enabled) and float(getattr(self, "_pyro_tcalib_ref", 0.0)) > 0.0:
            raise ValueError(
                "pyroVolumeProjection and pyroMassSourceTCalib both scale the "
                "injected gas volume and must not be armed together (the "
                "projection already measures the injected demand, so the "
                "T-calibration would double-count it). Set "
                "basic.pyroMassSourceTCalib: 0 (or omit it) when using the "
                "projection."
            )
        if enabled:
            # Lazy allocation: the loader runs setters after ti.init.
            self._pyro_phi = ti.field(ti.f32, shape=(self.nr, self.nz))
            self._pyro_phi_new = ti.field(ti.f32, shape=(self.nr, self.nz))
            self._pyro_demand = ti.field(ti.f32, shape=(self.nr, self.nz))
            # WHICH FACES MAY CARRY THE VOLUME OUT: a pure-Neumann Poisson is solvable
            # only when the demand integrates to zero over the domain, which an imposed
            # inlet flux never satisfies (measured: non-finite within 250 steps whatever
            # the Jacobi count). Open faces get Dirichlet phi = 0; closed faces keep the
            # Neumann clamp. The periodic face is NOT wrapped (registered limitation).
            self._pyro_open = ti.field(ti.i32, shape=4)
            # NOT computed here: the flow BCs are installed after this setter, so the
            # flags are resolved on FIRST USE by _refresh_pyro_open_faces().
            self._pyro_any_open = False
            self._pyro_flags_ready = False
            if expansion:
                # Thermal expansion is a per-step DIFFERENCE, so the potential needs the
                # temperature the field had at the START of the step.
                if not self.temperature:
                    raise ValueError(
                        "pyroVolumeExpansion reads the pore-gas temperature field; "
                        "declare module.temperature (or drop the expansion knob)"
                    )
                # NOT seeded here: initialCondition stamps TF_S later, so the FIRST step's
                # DT would become the whole temperature. Seeding lives in the first-step
                # block of _evolution._step_ab and is carried in the checkpoint.
                self._pyro_T_prev = ti.field(ti.f32, shape=(self.nr, self.nz))
        self._pyro_projection = bool(enabled)
        self._pyro_projection_iters = iters
        self._pyro_projection_demand = demand
        self._pyro_expansion = bool(expansion)
        self._pyro_projection_mobility = bool(mobility)

    def _refresh_pyro_open_faces(self) -> None:
        """Resolve which faces may carry the injected volume OUT (first use).

        Open = inlet / outlet / inlet_flow / outlet_convective / pressure_inlet: Dirichlet
        phi = 0. Closed = wall / axis / symmetric / periodic: the Neumann clamp. A
        periodic face is NOT wrapped here (registered limitation).
        """
        # ONE predicate set: `_Z_FACE_OPEN_PROJECTION` (LBM_ax/_flow.py) feeds both
        # the kernel's ti.static branches and the demand dispatch.
        flags = [int(self.bc[_f]) in _Z_FACE_OPEN_PROJECTION for _f in range(4)]
        for _f in range(4):
            self._pyro_open[_f] = 1 if flags[_f] else 0
        self._pyro_any_open = any(flags)
        # Python view of the SAME book for the compile-time dispatch.
        self._pyro_open_zmin = flags[2]
        self._pyro_open_zmax = flags[3]
        self._pyro_flags_ready = True

    def set_pyro_mass_enthalpy(self, enabled: bool = True) -> None:
        """Credit the gas birth enthalpy to the fluid temperature channel.

        The newborn mass carries sensible enthalpy; without a companion term the flushing
        drains TF at C_g*T*mdot/rho while nothing returns it (~5 W of artificial gas
        cooling on the 688 K leg). The TF channel already reproduces OF's advective half,
        so only the birth-temperature credit dT = T_solid*drho/rho is missing.

        Default ON; inert when the mass source is off. Compile-time.
        """
        self._pyro_mass_enthalpy = bool(enabled)

    def set_fluid_diff_density_basis(self, basis: str = "lattice") -> None:
        """Declare which density the DERIVED fluid thermal diffusivity divides by.

        alpha = k(T)/(cp(T)*rho): "lattice" (ARCHIVED default, rho = self.rho) or
        "physical" (rho_phys = rho_lattice*P0/(R*T), 1.365 at 250 K and 0.379 at 900 K).
        The fitted conductivity matches physical N2 at 305 K to +1.09 %, so "lattice"
        misses the ideal-gas factor.

        Default OFF: archived anchors were recorded on the lattice basis -- A/B first.
        """
        if basis not in ("lattice", "physical"):
            raise ValueError(
                "fluidDiffusivityDensityBasis must be 'lattice' or 'physical', "
                f"got {basis!r}"
            )
        self._fluid_diff_density_basis_physical = (basis == "physical")

    def set_fluid_capacity_volumetric(self, enabled: bool = True) -> None:
        """Does the fluid side's heat capacity count the PORE volume or the cell?

        OF weights both sides by volume (eps*rho_g*cp_g); the gas side here reads
        cp_f*rho_lattice with no factor. Enabled, eps = 1 - solid reaches all four
        gas-side sites (LTNE exchange, gas reaction heat, birth-enthalpy divisor,
        DERIVED fluid diffusivity denominator) and they must move together.

        Solid side needs no switch: its sources divide by cp_s*rhos, its diffusivity by
        the frozen rhos_ref. Do NOT divide solid diffusivity by rhos/solid. Default ON.
        """
        self._fluid_capacity_volumetric = bool(enabled)

    def set_species_diffusion_form(self, form: str) -> None:
        """Species diffusion constitutive law for the ax D2Q5 transport.

        "concentration" (default, archived parity): flux div(D*grad Y) on the absolute
        concentration, which carries a spurious flux wherever the flow density has a
        gradient (the dense-parcel anomaly). "mass_fraction": the 2D form ported to ax,
        flux rho*D*grad Y.

        Requires AB streaming + BGK collision. Compile-time; before first step().
        """
        form = str(form)
        if form not in ("concentration", "mass_fraction"):
            raise ValueError(
                f"set_species_diffusion_form: {form!r} — use 'concentration' "
                "or 'mass_fraction'"
            )
        if form == "mass_fraction":
            from ..util.flag import COLLISION_MODEL, STREAMING_MODEL

            if (self.streaming_model != STREAMING_MODEL.AB
                    or self.collision_model != COLLISION_MODEL.BGK):
                raise ValueError(
                    "set_species_diffusion_form('mass_fraction') requires "
                    "AB streaming + BGK collision; AA/MRT/plain species "
                    "kernels are not wired"
                )
        self.species_diffusion_form = form

    def set_porous_eq_superficial(self, enabled: bool = True) -> None:
        """Porous equilibrium convention (compile-time, before first step()).

        True = superficial-velocity equilibrium: the second-order term of ``_geq``
        carries NO 1/eps amplification. The historical 1/eps form (default, archived
        parity) amplifies the advective stress by 1/eps and was the root cause of the
        porous-advective blow-up.

        Not a stabilizer knob: it changes the modeled momentum constitutive law, so
        porous V&V must be re-checked.
        """
        self.porous_eq_superficial = bool(enabled)

    def set_wall_mass_projection(self, enabled: bool = True) -> None:
        """Rescale the NEES wall stamp to the wall cell's outward H-sum.

        The ghost-side stamp carries the wall cell's outward post-collision mass only on
        the linear rest profile; under a Darcy drag the extrapolated non-equilibrium is
        distorted and the mismatch drains the domain H-total linearly (dc=1.0: -31 %
        per 8k steps). ON scales the three stamped slots by m_out/m_in with the SAME
        collision ingredients as the interior formula.

        DEFAULT ON. SLBM/plain raise (no populations to stamp / bounce-back conserves).
        """
        self._require_strict_population_path("wallMassProjection")
        self._wall_mass_projection = bool(enabled)

    def set_axis_drag_physical(self, enabled: bool = True) -> None:
        """Compute the axis row's porous drag from the physical velocity.

        RESEARCH hook, default OFF. When ON, the i=0 row's drag (implicit linear Darcy +
        Forchheimer) is computed from the axial component only; dc=0 / no-porous runs
        stay bit-identical (the branch is inactive there).

        Strict porous path only; before the first step() (compile-time dispatch inside
        _acceleration). Excluded with dragSeedCompensation (raises).
        """
        if bool(enabled) and (self._drag_exact_expint
                              or self._drag_seed_compensation):
            raise ValueError(
                "axisDragPhysical cannot be combined with darcyExactIntegrator "
                "or dragSeedCompensation: the derived drag-velocity convention "
                "(dragSeedCompensation) already yields the physical drag "
                "velocity on every row including the axis, and combining the "
                "hooks used to silently drop one of them (A22-b). Enable "
                "exactly one drag-velocity hook. Note axisDragPhysical has no "
                "exact-integrator leg (its mask is the f=1 predecessor of the "
                "derived form), so if darcyExactIntegrator is armed you must "
                "call set_drag_exact_integrator(False) BEFORE this setter — "
                "the other order raises instead of silently dropping the hook."
            )
        self._axis_drag_physical = bool(enabled)

    def set_drag_exact_integrator(self, enabled: bool = True) -> None:
        """Use the exact exponential Darcy decay instead of the algebraic solve.

        RESEARCH SWITCH, default OFF. Do NOT promote: the promotion was pre-registered
        and REJECTED -- it fixes the reflection channel it was written for but does NOT
        cure the high-Darcy wall (that is dragSeedCompensation's job).

        The algebraic map (1-beta/2)/(1+beta/2) is NEGATIVE for beta > 2 (measured
        -0.59999 at beta=8); exp(-beta) never flips, same fixed point F/beta. Orthogonal
        to dragSeedCompensation; linear Darcy only.
        """
        self._require_strict_population_path("darcyExactIntegrator")
        if bool(enabled) and self._axis_drag_physical:
            raise ValueError(
                "darcyExactIntegrator cannot be combined with "
                "axisDragPhysical: that hook's velocity correction was derived "
                "for the algebraic implicit solve and has no exact-integrator "
                "leg. It is superseded by dragSeedCompensation, which DOES "
                "compose with this switch (radial rate beta*f). Disable one of "
                "them."
            )
        self._drag_exact_expint = bool(enabled)
        if not self._drag_exact_expint:
            return
        try:
            gamma_max = float(np.asarray(self.coefForchheimer.to_numpy()).max())
        except Exception:                       # field not materialized yet
            return
        if gamma_max > 0.0:
            import logging

            logging.getLogger(__name__).warning(
                "darcyExactIntegrator: coefForchheimer is non-zero "
                "(max %.3e); those cells keep the existing implicit quadratic "
                "drag solve — the exact exponential applies to the linear "
                "Darcy term only.", gamma_max,
            )

    def _require_strict_population_path(self, key: str) -> None:
        """Reject ax closure keys on paths where they cannot take effect.

        Both dragSeedCompensation and wallMassProjection are wired into the strict
        Guo2009 population kernels only. SLBM stores no distributions (blended-density
        scheme, macro velocity-override BCs, no Darcy drag solve), so on that path the
        flags would silently no-op -- rejected instead.
        """
        strict_populations = self.streaming_model in (
            STREAMING_MODEL.AB, STREAMING_MODEL.AA)
        if strict_populations:
            return
        raise ValueError(
            f"{key} applies only to the strict Guo2009 population paths "
            "(streaming AB/AA). The current streaming model "
            f"({self.streaming_model}) cannot honor it — use basic.streaming: ab "
            "or drop the key."
        )

    def set_drag_seed_compensation(self, enabled: bool = True) -> None:
        """Make the porous drag act on the derived physical velocity.

        Default OFF (constructor): archived legs recorded the seed offset still active.
        The darcy-high lane arms it itself; it cannot be combined with
        set_axis_drag_physical (raises -- the derived convention subsumes that hook's
        axis mask) but DOES compose with darcyExactIntegrator.

        u_drag_r = f*(u0r + 0.5*eps*ext_r + s)/(1 + beta*f/2) is exactly zero at the
        symmetric steady state on every row including the axis; the old +dx/(6 r_field)
        shift was its f = 1 approximation. Strict paths only.
        """
        self._require_strict_population_path("dragSeedCompensation")
        if bool(enabled) and self._axis_drag_physical:
            raise ValueError(
                "dragSeedCompensation cannot be combined with "
                "axisDragPhysical: the derived drag-velocity convention "
                "subsumes that hook's axis mask (combining them used to "
                "silently drop one — A22-b). darcyExactIntegrator is NOT part "
                "of this exclusion: it composes with this hook. "
                "Disable axisDragPhysical."
            )
        self._drag_seed_compensation = bool(enabled)

    def set_wall_bc(self, mode: str) -> None:
        """Outer-wall closure of the strict AB path (research switch).

        "nees" (default) -- paper Eq.(48)-(50) ghost-node non-equilibrium
        extrapolation. "bb" -- halfway bounce-back. "neen"/"neebn" -- node-radius
        (G-consistent) non-equilibrium extrapolation / link-wise non-equilibrium
        bounce-back. The ghost-radius "nee"/"neeb" variants were REMOVED (they inject
        (rw - r_iw)*rho/6 per step) and raise; their stable forms ARE "neen"/"neebn".

        Compile-time dispatch -- call BEFORE the first step().
        """
        mapping = {"nees": 0, "bb": 1, "neen": 4, "neebn": 5}
        if mode not in mapping:
            raise ValueError(
                f"unknown wall BC mode {mode!r}; expected {sorted(mapping)}. "
                'The ghost-radius "nee"/"neeb" variants were removed '
                "(rw/r_iw weight-mixing mass source); use "
                '"neen"/"neebn" instead.'
            )
        self._wall_bc_mode = mapping[mode]

    def set_axis_bc(self, mode: str) -> None:
        """Axis treatment of the strict AB path (research switch).

        "specular" (default) -- exact symmetry map of the axisymmetric equations at r=0
        (r-component flips, axial component preserved). "bb" -- full reversal, the WRONG
        symmetry (flips the axial component, a z-momentum sink on the axis); kept only
        as a control experiment for boundary-derivation arbitration.

        Compile-time dispatch -- must be called BEFORE the first step().
        """
        mapping = {"specular": 0, "bb": 1}
        if mode not in mapping:
            raise ValueError(
                f"unknown axis BC mode {mode!r}; expected {sorted(mapping)}"
            )
        self._axis_bc_mode = mapping[mode]

    def set_open_z_missing_pop_bc(self, enabled: bool) -> None:
        """Removed: the directed axial face has exactly one closure.

        The three incoming populations are always rebuilt from the exact mass +
        both momentum constraints. The removed ``False`` arm wrote no populations,
        so the inlet silently injected nothing.
        """
        raise ValueError(
            "set_open_z_missing_pop_bc was removed: strict directed axial faces "
            "have exactly one closure, the Zou-He missing-population "
            f"reconstruction (got enabled={enabled!r}). Delete the call."
        )

    def set_outlet_convective_mass_conserving(self, enabled: bool = True) -> None:
        """Arm the Zou-He closure for ``outlet_convective`` axial faces.

        OFF (default): the convective face stamps only macroscopic rho/u copied
        from the inboard cell. That has NO density anchor, so a strong Darcy
        drag freezes the outflow velocity and the inlet keeps injecting mass:
        measured domain mass 1 -> 16.14x in 10000 steps on the Darcy channel.

        ON: convective faces use the same missing-population reconstruction as
        ``outlet`` with the absolute anchor ``bc_rho[face]``. Measured to
        converge to the pressure-outlet leg bit for bit. Compile-time dispatch,
        so it MUST be set before the first step (the config loader does it).
        Trade-off: a pressure anchor can absorb a high-speed free jet, which is
        why the jet family keeps this OFF and the loader warns about it.
        """
        self._outlet_convective_mass_conserving = bool(enabled)

    def set_scalar_outflow_incoming_only(self, enabled: bool) -> None:
        """REMOVED -- 定向开口面的标量闭合只有一个（见 ``set_open_z_scalar_bc``）。"""
        raise ValueError(
            "set_scalar_outflow_incoming_only was removed: it was a species-only "
            "forerunner of the transparent open-face closure (rebuild only the "
            "incoming q4, keep the streamed outgoing populations), differing only "
            "in taking phi from the NEIGHBOUR column instead of the boundary "
            "cell's own state. TF never had that branch, so one face ran two "
            "closures depending on the array. The transparent closure is now the "
            "standard path for TF and every species, and its resting limit is "
            "stricter (I/I0 = 1.0000 exact no-flux fixed point against 1.003485). "
            "Its implementation (`_reseed_scalar_face_outflow`) was deleted with "
            f"it. Delete the call (got enabled={enabled!r})."
        )

    def set_plain_flow(self, enabled: bool = True) -> None:
        """REMOVED -- the plain-f Zhou (2008) format is gone.

        The name stays so old scripts fail LOUDLY and name the reason, instead
        of silently running strict and reporting numbers under a label that no
        longer describes the scheme that produced them.
        """
        raise ValueError(
            "the plain-f Zhou (2008) flow format was removed. LBM_ax runs "
            "exactly one format: the strict transformed Guo2009 family. Delete "
            "set_plain_flow(...) from the case; the strict kernels cover "
            "everything plain did, plus the porous closure and the directed "
            "axial faces that plain could not represent."
            + ("" if enabled else " (set_plain_flow(False) was never meaningful — "
                                  "plain has been the only plain mode.)")
        )

    def set_guo_half_step_momentum(self, enabled: bool = True) -> None:
        """Enable experimental Guo half-step macro momentum correction.

        Default OFF: the archived momentum anchors were recorded on the canonical Guo path
        without the half-step correction, and the forcing/viscosity relation still has to
        be re-derived. Set before first step.
        """
        self._guo_half_step_momentum = bool(enabled)

    def set_force_full_weight(self, enabled: bool = True) -> None:
        """Take the unshifted-velocity Guo injection weight to 1.0.

        The SLBM path injects with weight*w_k*(3eF + 9eu*eF - 3uF) while its equilibrium
        uses the RAW first moment, so the trapezoidal weight = 1 - omega/2 (which only
        cancels against Guo's SHIFTED velocity) is a pure loss: force-driven flow spins
        up at 0.1*F per step. Enabled, drho/dt = F holds.

        OFF by default (archived amplitudes used the trapezoid); strict Guo2009 formats
        ignore this flag.
        """
        self._force_full_weight = bool(enabled)

    def set_open_z_scalar_bc(self, enabled: bool = True) -> None:
        """REMOVED -- 透明开口面闭合现在是标准路径，没有开关。"""
        raise ValueError(
            "flowProperties.openZScalarBC was retired: the transparent "
            "missing-population closure at a directed-open z face is now the "
            "standard path for every transported scalar (TF + all species) whose "
            "BC on that face is zeroGradient, gated per-scalar on the BC type "
            "instead of a global flag. The switch had exactly one honest value -- "
            "279 configs declared it true and NONE declared false -- because false "
            "was not a model but a missing boundary condition: streaming is a "
            "pull, so the population arriving from outside has no writer, and the "
            "face column then recovers its macro from a permanently depleted "
            "inventory (h300 production leg: 350 K at the outlet against 688 K "
            "in the field). Delete the key from the config "
            f"(got enabled={enabled!r}). See docs/devlog/ for the retirement."
        )

    def set_open_z_scalar_second_order(self, enabled: bool = True) -> None:
        """REMOVED -- 重建用的是完整 D2Q5 平衡（二阶），没有一阶形式可选。"""
        raise ValueError(
            "flowProperties.openZScalarSecondOrder was retired: the open-face "
            "rebuild always uses the full D2Q5 equilibrium factor "
            "(1 + 3*e_z*u_z + 4.5*(e_z*u_z)^2 - 1.5*u.u). The first-order form "
            "left an O(Ma^2) per-step scalar source on the boundary cells, which "
            "acts as spurious face cooling (measured face deficit -8.55 -> -2.73 K "
            "at 15 s, -10.56 -> -5.26 K at 60 s). Those first-order readings are "
            "dead: do not quote them as a regression. Delete the key from the "
            f"config (got enabled={enabled!r})."
        )

    def set_solid_interior_temperature(self, mode: str = "none") -> None:
        """内部固相（``solid>=1``）的温度是**什么**。

        气固界面本身（固相里没有气相、界面传热 ``q=h·A·(Tg−Ts)·dt``）已经是
        标准路径，没有开关（2026-11-15 折入，见 `_core.py` 与 `_ab_scalar_stream`）。
        这里只剩一个真正需要建模判断的量：固相温度是被求解的还是被指定的。

        ``'none'``：交给求解器（固相导热 + 辐射 + 界面热流）。
        ``'wallBC'``：把每个 ``solid>=1`` 格当 Dirichlet 贴片，钉在 r=R 壁的热
        边界值（含 ramp，``bc_TF_val[1]``）。即「锥面温度 = 环境/炉温」模型：
        1 mm 石英在升温柔性炉里靠自身导热要 ``L²/alpha_s ≈ 1800 s`` 才响应，而
        算例只跑 100 s 量级 —— 不钉就永远跟不上 ramp（实测 10 s 时 316–401 K，
        壁已到 1000 K）。值每步重取，所以一条 ramp 同时驱动壁面和内部插入体。
        要求 r=R 面是 ``fixedValue``/``ramp``（否则拒绝 —— 陈旧的 ``bc_TF_val``
        会把锥静默钉在参考温度上）。

        Compile-time: set before the first ``step()``; ax only.
        """
        valid = ("none", "wallBC")
        if mode not in valid:
            raise ValueError(
                f"flowProperties.solidInteriorTemperature must be one of {valid}, "
                f"got {mode!r}")
        self._solid_gas_ts_from_wall = (mode == "wallBC")

    def set_solid_interface_h(self, h: float) -> None:
        """界面换热系数 [W/(m²K)] 覆盖。``h <= 0`` = auto = ``2*k_g/dx``。"""
        self._solid_gas_h = float(h)

    def _refresh_fixed_wall_temperature(self) -> None:
        """把 ``geometry.<zone>.fixedWall`` 的 Kelvin 值存进 TS 的归一化口径。"""
        if self._fixed_wall_count <= 0:
            return
        self.fixed_wall_temperature[None] = (
            self._fixed_wall_k - self.TS_v_ref) / self.TS_v_scale

    def set_fixed_wall_temperature(self, wall_temperature, mask=None) -> int:
        """把 solid>=1 的墙格钉在固定开尔文温度（无限容量水库），2D/3D 同一契约。

        ``mask`` 是 geometry zone 掩膜（``_field_mask_shape`` 的 (nr, nz) 形状）；
        ``None`` = 所有 solid>=1 格。命中的取 ``zone & (solid>=1)``：ax 没有 2D/3D 那种
        域边界 ghost 层（r=R / z=0 是**面**，不是额外一行格），所以不存在 "wall_mask"
        需要排除的 BC 层；轴行 r=dx/2 与最外行 r=R−dx/2 都是物理格，若是固体照常可钉。
        盖章（``_stamp_fixed_wall_temperature``）把墙格温度与 5 个 D2Q5 分布重播种，
        并让相邻气格按共享面注入解析热流；固/气两侧的界面面通道对墙格对排除，避免双计。

        返回被钉住的格数；0 格是错误（``fixedWall`` 声明在覆盖不到固体的 zone 上）。
        """
        if not self.temperature:
            raise ValueError(
                "geometry.<zone>.fixedWall requires the temperature module "
                "(set isThermal=True)")
        wall_k = float(wall_temperature)
        if not np.isfinite(wall_k) or wall_k <= 0.0:
            raise ValueError(
                "geometry.<zone>.fixedWall must be a positive Kelvin temperature, "
                f"got {wall_temperature!r}")
        solid = np.asarray(self.solid.to_numpy())
        if mask is None:
            zone = solid >= 1.0
        else:
            zone_arr = np.asarray(mask, dtype=bool)
            if zone_arr.shape != solid.shape:
                raise ValueError(
                    "geometry.<zone>.fixedWall zone mask shape "
                    f"{zone_arr.shape} does not match the solid mask "
                    f"{solid.shape}")
            zone = zone_arr
        flag = zone & (solid >= 1.0)
        n = int(flag.sum())
        if n == 0:
            raise ValueError(
                "geometry.<zone>.fixedWall covers no solid cell inside the "
                "domain: the zone mask must overlap solid>=1 cells that are "
                "not domain-boundary BC layers")
        self.is_fixed_wall.from_numpy(flag.astype(np.int8))
        self._fixed_wall_k = wall_k
        self._fixed_wall_count = n
        self._refresh_fixed_wall_temperature()
        return n

    set_force_half_step = set_guo_half_step_momentum
    # Raising alias kept so old scripts get the removal message.
    set_zhou2008_flow = set_plain_flow

    # Diffusivity models whose d_lu the kernels evaluate per cell at runtime
    # instead of reading the *_thermal_diff attribute.
    _RUNTIME_DIFF_MODELS = (THERMAL_DIFF_MODEL.DERIVED, THERMAL_DIFF_MODEL.PRANDTL)

    def _diffusivity_is_runtime(self, tag: str) -> bool:
        """True when TF/TS gets its diffusivity from the model, not the attribute."""
        return getattr(self, f"{tag}_diff_model") in self._RUNTIME_DIFF_MODELS

    def _reference_capacity(self, tag: str, T: float):
        """cp(T) [J/kgK] mirroring the solid / fluid capacity models in the kernels.

        None when the model needs per-cell species fields the host does not have."""
        model = getattr(self, f"{tag}_capacity_model")
        if model == THERMO_MODEL.CONSTANT:
            return float(getattr(self, f"{tag}_capacity"))
        if model == THERMO_MODEL.POLYNOMIAL:
            c = getattr(self, f"{tag}_cm_poly")
            return float(c[0] + T * (c[1] + T * (c[2] + T * (c[3] + T * c[4]))))
        if model == THERMO_MODEL.NASA7:
            coef = getattr(self, f"{tag}_NASA_coef")
            row = coef[0] if T < getattr(self, f"{tag}_Trange")[1] else coef[1]
            cp = row[0] + T * (row[1] + T * (row[2] + T * (row[3] + T * row[4])))
            return float(cp * R)
        return None

    def _reference_conductivity(self, tag: str, T: float):
        """kappa(T) [W/mK] mirroring the DERIVED branch of the diffusivity funcs.

        The EUCKEN branch mirrors the kernel with a CONSERVATIVE mu upper bound
        (_reference_dynamic_mu_mix), not the per-cell value; out-of-band T returns None so
        the family drops out of the runtime d_lu table.
        """
        model = getattr(self, f"{tag}_cond_model")
        if model == CONDUCTIVITY_MODEL.CONSTANT:
            return float(getattr(self, f"{tag}_conductivity"))
        if model == CONDUCTIVITY_MODEL.POLYNOMIAL:
            c = getattr(self, f"{tag}_cond_poly")
            return float(c[0] + T * (c[1] + T * (c[2] + T * (c[3] + T * c[4]))))
        if model == CONDUCTIVITY_MODEL.EUCKEN and tag == "TF":
            # Host mirror of the kernel's EUCKEN branch; mu is the CONSERVATIVE
            # upper bound from _reference_dynamic_mu_mix(T), not a per-cell value.
            mu = self._reference_dynamic_mu_mix(T)
            cp = self._reference_capacity("TF", T)
            gas_R = float(getattr(self, "_gas_R", 0.0))
            if mu is None or cp is None or gas_R <= 0.0:
                return None
            try:
                return eucken_conductivity(
                    mu, T, tuple(self.TF_NASA_ranges), self.TF_NASA_coef, gas_R
                )
            except ValueError:
                return None
        return None

    def _reference_dynamic_mu_mix(self, T: float):
        """Conservative dynamic-viscosity bound [Pa*s] at ``T`` for Eucken.

        Mirrors the kernel's mass-fraction weighted mixing but replaces the per-cell
        composition with a bound that cannot be violated inside the band: the mixture
        density from the LIGHTEST species' R (p0/(min R*T)) and the mixture mu by the
        largest species mu. None when Eucken is off, the gas state is missing, or no
        species has a viscosity record.
        """
        if not getattr(self, "_eucken_mode", False):
            return None
        p0 = float(getattr(self, "_gas_p0", 0.0))
        if p0 <= 0.0:
            return None
        R_values = [
            float(self._sp_gas_R[idx])
            for idx in self._nonfix_sp_idx
            if idx < len(self._sp_gas_R) and float(self._sp_gas_R[idx]) > 0.0
        ]
        if not R_values:
            return None
        T = max(float(T), 1e-12)
        rho_max = p0 / (min(R_values) * T)
        mu_values = []
        for idx in self._nonfix_sp_idx:
            if idx >= len(self._sp_visco):
                continue
            entry = self._sp_visco[idx]
            if entry is None:
                continue
            kind, first, second = entry[0], float(entry[1]), float(entry[2])
            if kind == 0:
                mu_values.append(first * rho_max)
            elif kind == 1:
                mu_values.append(first * T**1.5 / (T + second) * rho_max)
            elif kind == 2:
                mu_values.append(first * T**1.5 / (T + second))
        if not mu_values:
            return None
        return max(mu_values)

    def _rho_phys_reference(self, T: float) -> float:
        """Ideal-gas physical density at ``T`` from the declared gas state.

        rho_phys = rho_lattice*p0/(R*T); at the reference lattice density (1) this is just
        p0/(R*T). Used by the Eucken d_lu bound, whose alpha is k/(cp*rho_phys)
        (OpenFOAM basis), not the lattice-density basis.
        """
        p0 = float(getattr(self, "_gas_p0", 0.0))
        gas_R = float(getattr(self, "_gas_R", 0.0))
        if p0 <= 0.0 or gas_R <= 0.0:
            return 1.0
        return p0 / (gas_R * max(float(T), 1e-12))


    def _min_solid_density(self) -> float:
        """Smallest solid density the TS closure transports over (0 = none).

        _solid_diffusivity divides kappa by rhos, so the largest per-cell d_lu sits on
        the THINNEST solid cell. Only links with solid > 0 on both sides are booked, so
        pure-fluid cells (rhos clamped to EPS in the kernel) must not set the bound.
        Cached: rhos is written at init and afterwards only by the porosity-evolution
        refresh, whose configs the caller excludes.
        """
        cached = getattr(self, "_min_solid_density_cache", None)
        if cached is not None:
            return cached
        mask = self.solid.to_numpy() > 0.0
        vals = self.rhos.to_numpy()[mask] if mask.any() else np.zeros(0)
        out = float(vals.min()) if vals.size else 0.0
        self._min_solid_density_cache = out
        return out

    def _reference_runtime_dlu(self) -> dict:
        """``d_lu`` at the reference state for the RUNTIME diffusivity models.

        Under DERIVED / PRANDTL the kernels pick the diffusivity themselves, so
        _scalar_dlu_table would report the constructor default and the CFL advisory would
        be blind to the families that can leave the explicit window.

        Each number restates the kernel expression at the reference state, worst end of
        the band: TF DERIVED is kappa/cp, TS DERIVED is kappa/(cp*rhos) with the thinnest
        solid cell's rhos. Unboundable families stay out, named by the warning.
        """
        out = {}
        if not getattr(self, "temperature", False):
            return out
        ft = self.dt / self.dx**2

        if self.TF_diff_model == THERMAL_DIFF_MODEL.PRANDTL:
            Pr = getattr(self, "TF_Pr", None)
            if Pr is not None and float(Pr) > 0.0:
                # Mirrors the kernel verbatim, including the second dt/dx^2 that ax's
                # already-lattice ``visco`` picks up here and the 2D/3D PRANDTL branch
                # does not carry. No ax config uses this model.
                rng = self._sutherland_nu_range()
                nu_ref = float(self.visco) if rng is None else rng[1]
                out["TF"] = nu_ref / float(Pr) * ft
        elif self.TF_diff_model == THERMAL_DIFF_MODEL.DERIVED:
            worst = None
            for T in (self.TF_v_ref, self.TF_v_ref + self.TF_v_scale):
                k = self._reference_conductivity("TF", T)
                cp = self._reference_capacity("TF", T)
                if k is None or cp is None or cp <= 0.0:
                    worst = None
                    break
                # The archived DERIVED branch divides by the LATTICE density; the Eucken
                # channel divides by rho_phys, so its alpha is smaller (736 K N2: 0.464).
                if self.TF_cond_model == CONDUCTIVITY_MODEL.EUCKEN:
                    d_lu = k / (cp * self._rho_phys_reference(T)) * ft
                else:
                    d_lu = k / cp * ft
                worst = d_lu if worst is None else max(worst, d_lu)
            if worst is not None:
                out["TF"] = worst

        if self.TS_diff_model == THERMAL_DIFF_MODEL.DERIVED:
            rho_s = self._min_solid_density()
            if rho_s > 0.0 and not self.poro_evo \
                    and not getattr(self, "TS_rosseland_model", False):
                # The per-cell kappa is a wood/char mixture value the host cannot read off
                # TS_conductivity: bound it by the largest phase k instead.
                k_species = None
                if getattr(self, "TS_k_species_active", False):
                    k_species = max(float(self.TS_k_wood), float(self.TS_k_inter),
                                    float(self.TS_k_char))
                worst = None
                for T in (self.TS_v_ref, self.TS_v_ref + self.TS_v_scale):
                    k = k_species if k_species is not None \
                        else self._reference_conductivity("TS", T)
                    cp = self._reference_capacity("TS", T)
                    if k is None or cp is None or cp <= 0.0:
                        worst = None
                        break
                    d = k / (cp * rho_s) * ft
                    worst = d if worst is None else max(worst, d)
                if worst is not None:
                    out["TS"] = worst
        return out

    def _scalar_dlu_table(self) -> dict:
        """Best-effort lattice diffusion numbers ``d_lu = D*dt/dx^2`` per scalar.

        CONSTANT-configured diffusivities only: under the runtime models the attribute was
        never written and a stale default would read as "in window"
        (_reference_runtime_dlu reports those honestly).
        """
        table = {}
        ft = self.dt / self.dx**2
        if getattr(self, "temperature", False):
            for tag, attr in (("TF", "TF_thermal_diff"), ("TS", "TS_thermal_diff")):
                if self._diffusivity_is_runtime(tag):
                    continue
                val = getattr(self, attr, None)
                if val is not None:
                    table[tag] = float(val) * ft
        if getattr(self, "chemistry", False):
            names = getattr(self, "specieName", [])
            Dvals = getattr(self, "sp__D", None)
            for gidx in getattr(self, "_nonfix_sp_idx", []):
                if Dvals is None or gidx >= len(Dvals) or float(Dvals[gidx]) <= 0.0:
                    continue
                nm = names[gidx] if gidx < len(names) else f"#{gidx}"
                table[f"sp:{nm}"] = float(Dvals[gidx]) * ft
        return table

    def _warn_scalar_closure_cfl(self) -> None:
        """Warn when the scalar flux closure runs outside its CFL window.

        The per-link closure realises the cylindrical FV flux EXPLICITLY, so it inherits
        d_lu <= 1/4; above it the closure degrades into a growing period-2 radial mode
        (measured: TF at d_lu = 0.4 -> 1738 K against an 873 K boundary).

        CONSTANT families are covered by the radial-FV substeps (logged at INFO);
        uncovered ones warn with the reduce-DT guidance.
        """
        import logging

        log = logging.getLogger(__name__)
        counts = self._scalar_substep_counts()
        runtime = self._reference_runtime_dlu()
        table = self._scalar_dlu_table()
        for tag, d in runtime.items():
            table[tag] = d
        covered, uncovered = {}, {}
        for k, v in table.items():
            if v <= 0.25:
                continue
            m = counts["SP" if k.startswith("sp:") else k]
            if m > 1:
                covered[k] = (v, m)
            else:
                uncovered[k] = v
        opaque = [(t, getattr(self, f"{t}_diff_model"))
                  for t in ("TF", "TS")
                  if self._diffusivity_is_runtime(t) and t not in runtime]
        if covered:
            listing = ", ".join(
                f"{k}: d_lu={v:.3f} -> m={m} substeps" for k, (v, m) in sorted(covered.items())
            )
            log.info(
                "AX scalar closure: out-of-window families covered by "
                "radial-FV substepping: %s.", listing,
            )
        if uncovered:
            listing = ", ".join(f"{k}: d_lu={v:.3f}" for k, v in sorted(uncovered.items()))
            log.warning(
                "AX scalar closure used outside its explicit-CFL window "
                "(limit d_lu <= 0.25) WITHOUT substep coverage: %s. Reduce DT "
                "(or DX) so every transported scalar stays inside the window; "
                "the transport is otherwise unstable (growing period-2 radial "
                "mode).", listing,
            )
        if opaque:
            listing = ", ".join(
                f"{t} (diffusivity model {m!r})" for t, m in opaque
            )
            log.warning(
                "AX scalar closure: %s gets its diffusivity from a model the "
                "host cannot evaluate, so no d_lu is known and no radial-FV "
                "substep coverage can be armed (m stays 1). 'Reduce DT' is not "
                "advice you can check here -- either keep the configured "
                "kappa/cp small enough that kappa*dt/(cp*dx^2) stays under "
                "0.25, or set an explicit CONSTANT/POLYNOMIAL conductivity the "
                "host can bound. See "
                " "
                "section 11.a.", listing,
            )

    _AX_FACE_NAMES = {0: "axis (r=0)", 1: "wall (r=R)", 2: "z=0", 3: "z=L"}

    #: Threshold on re_adv = U*L/(eps_min*nu_lu); the warning uses re_adv
    #: directly, so only the human-readable provenance is in doubt here.
    #: For the measured on-axis half-disk body L = a/sqrt(2), so
    #: re_adv = Re_a/(sqrt(2)*eps_min).
    RE_ADV_WINDOW = 3.0

    #: The one porosity band with measurement behind the window (eps <= 0.1);
    #: outside it the advisory stays silent (thin_layer_tube_ax reports
    #: Re_adv = 113..127 at eps=0.5 and is stable).
    RE_ADV_CALIBRATED_EPS = 0.1

    def _porous_velocity_scale(self, L: float):
        """Declared LU velocity scale of the run, or ``0.0`` when undecidable.

        A face bc_v settles it. Otherwise a body force is bounded by whichever steady
        balance is TIGHTER: the Darcy balance |ext_f|/(nu_lu*D_lu) or the viscous
        (Poiseuille) balance |ext_f|*L^2/(4*nu_lu) -- at low coefDarcy the drag has
        balanced nothing and the Darcy-only estimate runs to ~1 LU. Pressure-driven and
        internally generated flow have no bound and return 0.0.
        """
        U = 0.0
        for face in self.bc_v:
            for comp in face:
                U = max(U, abs(float(comp)))
        if U > 0.0:
            return U, "face bc_v (LU)"
        f = float(np.hypot(float(self.ext_f[None][0]), float(self.ext_f[None][1])))
        if f <= 0.0:
            return 0.0, ""
        nu = float(self.visco)
        rng = self._sutherland_nu_range()
        if rng is not None:
            # smaller nu = larger velocity bound = the conservative end
            nu = rng[0]
        viscous = f * L * L / (4.0 * nu)
        dc = np.asarray(self.coefDarcy.to_numpy())
        dc = dc[dc > 0.0]
        if dc.size == 0:
            return viscous, "ext_f / viscous balance"   # no drag: pure viscous bound
        darcy = f / (nu * float(dc.max()))
        if darcy <= viscous:
            return darcy, "ext_f / Darcy balance"
        return viscous, "ext_f / viscous balance (drag not yet rate-limiting)"

    def _check_chemistry_T_domain(self) -> None:
        """Refuse a chemistry setup that can evaluate the rate law at T <= 0.

        The rate law is now evaluated directly (no Arrhenius LUT clamp), and
        `batch_arrhenius` only evaluates when T > r.Tmin, so with Ea >= 0 a band floor of
        0 K is fine. The overflow region is Tmin < T <= 0, reachable only when a
        reaction declares a NEGATIVE Tmin -- that combination is what gets refused,
        before any kernel of the step runs.
        """
        if not getattr(self, "chemistry", False):
            return
        rxns = getattr(self, "reactions", None)
        if rxns is None or not getattr(rxns, "reactions", None):
            return
        negative_tmin = [str(r.name) for r in rxns.reactions
                         if float(r.Tmin) < 0.0]
        if not negative_tmin:
            return
        floors = []
        for v_ref, v_scale in ((getattr(self, "TF_v_ref", None),
                                getattr(self, "TF_v_scale", None)),
                               (getattr(self, "TS_v_ref", None),
                                getattr(self, "TS_v_scale", None))):
            if v_ref is None or v_scale is None:
                continue
            floors.append(min(float(v_ref), float(v_ref) + float(v_scale)))
        if floors and min(floors) <= 0.0:
            raise ValueError(
                "LBM_ax: chemistry can be evaluated at a non-positive "
                f"temperature — reaction(s) {', '.join(negative_tmin)} declare "
                f"a negative Tmin, and the lowest representable temperature is "
                f"{min(floors):g} K. The Arrhenius rate is now evaluated "
                "directly as A*T**b*exp(-Ea/(R*T)) (the [300, 2500] K LUT clamp "
                "was retired on  because it plateaued cold cells "
                "instead of freezing them), and for Tmin < T <= 0 the exponent "
                "is unbounded above => overflow. Either set those reactions' "
                "Tmin >= 0 (the usual intent — 'off below this temperature') "
                "or raise the declared normalize.Trange lower bound above 0 K. "
                "See ."
            )

    def _warn_porous_advective_window(self) -> None:
        """Advisory: porosity amplifies the equilibrium ADVECTIVE stress by 1/eps.

        _geq divides the second-order group by eps, so the advective strength is
        Re_adv = U*L/(eps*nu_lu) (L = radius of the body's equal-area disk), not the drag
        number beta. The eps-discontinuity interface goes unstable above Re_adv ~ 4-5,
        and with coefDarcy = 0 the case diverges FASTEST -- drag only damps it. Fires
        only on a provable exceedance; remedy = lower Re_adv, not retune coefDarcy.
        """
        import logging

        solid = np.asarray(self.solid.to_numpy())
        # Only cells that actually collide carry the 1/eps-scaled equilibrium:
        # hard-solid cells bounce back instead, so they must not floor eps.
        porous = (solid > 0.0) & (solid < 1.0)
        if not porous.any():
            return
        eps_min = max(1.0 - float(solid[porous].max()), EPS)
        # Body size = radius of the equal-area disk, in cells (a bbox would halve
        # the common on-axis body and is undefined for a domain-wide zone).
        L = float(np.sqrt(np.count_nonzero(porous) / np.pi))
        nu = float(self.visco)
        rng = self._sutherland_nu_range()
        if rng is not None:
            # Re_adv is largest at the smallest nu: take that end.
            nu = rng[0]
        U, origin = self._porous_velocity_scale(L)
        if U <= 0.0 or nu <= 0.0 or L <= 0.0:
            return
        re_adv = U * L / (eps_min * nu)
        if re_adv <= self.RE_ADV_WINDOW or eps_min > self.RE_ADV_CALIBRATED_EPS:
            return
        logging.getLogger(__name__).warning(
            f"AX porous advection window exceeded: Re_adv = U*L/(eps*nu_lu) = "
            f"{re_adv:.2f} (U={U:.3e} LU from {origin}, L={L:.1f} cells, "
            f"eps_min={eps_min:.3e}, nu_lu={nu:.3g}) > {self.RE_ADV_WINDOW:.1f}. "
            f"The porous equilibrium carries the advective stress rho*u*u/eps, "
            f"so a body at eps_min={eps_min:.3e} is {1.0 / eps_min:g}x more "
            f"advective than the same flow at eps=1, and the eps jump at its "
            f"interface then goes unstable (measured growth 2.2e-3/step at "
            f"Re_adv=8, diverging even with coefDarcy=0 — Darcy drag only damps "
            f"it at rate beta/2). Raise porosity, lower the velocity scale, "
            f"raise nu_lu, or keep the drag at beta/2 >= the growth rate; do NOT "
            f"expect a smaller coefDarcy to help. This window is calibrated "
            f"only for eps <= {self.RE_ADV_CALIBRATED_EPS:g} (where the jump is "
            f">= {1 / self.RE_ADV_CALIBRATED_EPS:g}x) — no criterion is known at "
            f"larger eps, so runs there stay silent rather than claim safety. "
            f"See "
        )

    # Radial-FV substepping (explicit-CFL window of the closure)

    def _scalar_substep_counts(self) -> dict:
        """Per-family radial substep counts ``m = ceil(4*d_lu)`` (memoised).

        The per-link exchange closure realises the radial transport as an explicit FV
        operator; m substeps keep the per-stage diffusion number at d_lu/m <= 1/4
        without reducing DT. Families the host cannot mirror stay at m = 1 and are named
        by _warn_scalar_closure_cfl; species share the worst case.

        Inputs are load-time scalars plus _min_solid_density(), whose cache
        invalidate_scalar_substep_cache() drops. DSH_AX_SUBSTEPS_CACHE=0 recomputes.
        """
        if not getattr(self, "_ab_substeps_cache", True):
            return self._scalar_substep_counts_recompute()
        cached = getattr(self, "_scalar_substep_counts_cache", None)
        if cached is not None:
            return cached
        counts = self._scalar_substep_counts_recompute()
        self._scalar_substep_counts_cache = counts
        return counts

    def _scalar_substep_counts_recompute(self) -> dict:
        counts = {"TF": 1, "TS": 1, "SP": 1}
        table = self._scalar_dlu_table()
        table.update(self._reference_runtime_dlu())
        if self.temperature:
            for tag in ("TF", "TS"):
                if tag in table:
                    counts[tag] = max(1, int(np.ceil(4.0 * table[tag])))
        if self.chemistry:
            sp_vals = [v for k, v in table.items() if k.startswith("sp:")]
            if sp_vals:
                counts["SP"] = max(1, int(np.ceil(4.0 * max(sp_vals))))
        return counts

    def invalidate_scalar_substep_cache(self) -> None:
        """Drop the memoised substep counts and the min-solid-density cache.

        Both rest on the density book not moving after load. seed_rhos_refresh_envelope
        breaks that on configs with no evolution zone (the refresh then writes rhos every
        step). refresh_evolution_fields calls this whenever it actually wrote rhos, so
        the caller that can change the answer is the caller that drops the cache.
        """
        self._scalar_substep_counts_cache = None
        self._min_solid_density_cache = None

    def _prepare_scalar_substeps(self) -> None:
        """Refresh the device substep counts BEFORE the fused booking reads them.

        Host-side only (the counts come from Python scalars: no device read or sync).
        Writing is skipped when the counts did not change; the per-species scratch grows
        lazily. The one-shot advisories fire on the first scalar step.
        """
        counts = self._scalar_substep_counts()
        if counts != getattr(self, "_scalar_substep_counts_prev", None):
            self._scalar_substeps_TF[None] = counts["TF"]
            self._scalar_substeps_TS[None] = counts["TS"]
            self._scalar_substeps_SP[None] = counts["SP"]
            self._scalar_substep_counts_prev = counts
        if self._fire_once("scalar_closure_cfl"):
            self._warn_scalar_closure_cfl()
        while len(self._sp_substep_dH) < len(self.sp_S):
            self._sp_substep_dH.append(
                ti.field(float, shape=(self.nr, self.nz))
            )

    def step_radial_substeps(self) -> None:
        """Launch radial-FV substeps 1..m-1 (after the fused booking = substep 0).

        Each launch is a two-pass transaction (flux pass on the untouched buffers, then
        the rest-slot booking pass) so both endpoint cells of every link read identical
        pre-substep state and sum(H) is conserved exactly.

        MIXED-m: the loop runs to the worst m_max, but each family divides its flux by
        ITS OWN m, so family f books exactly m_f-1 standalones of F_des/m_f.
        """
        counts = getattr(self, "_scalar_substep_counts_prev", None)
        if counts is None:
            counts = self._scalar_substep_counts()
        m_max = max(counts.values())
        for _s in range(1, m_max):
            self._scalar_substep_index[None] = _s
            self.scalar._radial_substep_flux_pass()
            self.scalar._radial_substep_book_pass()

    def set_EOS(self, flag) -> None:
        """Set equation of state."""
        self.eos = flag

    # Porous media
    def set_poro_Darcy(self, s, coefDarcy) -> None:
        """Set Darcy porous media resistance.

        Per-zone MAX accumulation (np.maximum against the resident field): multi-zone
        cases call this once per zone, and whole-field replacement would zero every
        earlier zone's drag (the last zone wins).
        """
        if self.streaming_model == STREAMING_MODEL.SLBM:
            raise NotImplementedError(
                "SLBM Darcy resistance is unsupported because SLBM stores no distributions"
            )
        import numpy as np

        self.poro_model = PORO_MODEL.DARCY
        coefDarcy *= self.dx**2
        target = np.asarray(coefDarcy * s, dtype=np.float32)
        merged = np.maximum(self.coefDarcy.to_numpy(), target)
        self.init_field(self.coefDarcy, merged)

    def _check_darcy_high_admissible(self) -> None:
        """Admission guards for the darcy-high lane (format-agnostic wording).

        Both gates run BEFORE any field write so a rejected config leaves no
        half-applied lane: SLBM raises NotImplementedError (no distributions, no drag
        solve), and plain/legacy are covered by _require_strict_population_path.
        axisDragPhysical is the superseded f = 1 predecessor of the derived convention
        this lane arms.
        """
        if self.streaming_model == STREAMING_MODEL.SLBM:
            raise NotImplementedError(
                "SLBM darcy-high is unsupported because SLBM stores no "
                "distributions (set_poro_Darcy_high); use AB"
            )
        self._require_strict_population_path("darcyHigh")
        if self._axis_drag_physical:
            raise ValueError(
                "darcy-high cannot be combined with axisDragPhysical: the "
                "derived drag-velocity convention (dragSeedCompensation) "
                "subsumes that hook's axis mask, and combining them used to "
                "silently drop one of them (A22-b). Disable axisDragPhysical "
                "(set_axis_drag_physical(False)) before selecting darcy-high."
            )

    def arm_darcy_high_lane(self) -> None:
        """Arm the high-Darcy drag lane WITHOUT touching coefficients.

        Split out of set_poro_Darcy_high because the two config paths enter differently:
        the solid IC path calls the setter with the zone mask, while porousMedia.model
        fills coefDarcy itself and only sets lb.poro_model. ax dispatches its drag on the
        two FLAGS, so without this hook a darcy-high config would run the default Pade
        lane while calling itself darcy-high.
        """
        self._check_darcy_high_admissible()
        # Order matters: derived velocity first, then the integrator.
        self.set_drag_seed_compensation(True)
        self.set_drag_exact_integrator(True)
        self.poro_model = PORO_MODEL.DARCY_HIGH

    def set_poro_Darcy_high(self, s, coefDarcy) -> None:
        """Large-Darcy stable porous resistance on ax (``darcy-high``).

        NOT a port of the 3D DARCY_HIGH branch: ax's default drag already realises the
        same Pade factor (1-beta/2)/(1+beta/2), so what ax lacks is its own two failure
        modes -- the axis-row density collapse and the drag-velocity convention. The lane
        arms what ax derives for them: dragSeedCompensation (both integration legs go
        NaN with it OFF) plus darcyExactIntegrator (map exp(-beta)).

        Strict Guo2009 population paths only; ``s``/``coefDarcy`` follow
        set_poro_Darcy.
        """
        self._check_darcy_high_admissible()
        self.set_poro_Darcy(s, coefDarcy)          # sets poro_model = DARCY
        self.arm_darcy_high_lane()                 # flags + model id

    def set_poro_Darcy_Forchheimer(self, s, coefDarcy, coefForchheimer) -> None:
        """Set Darcy-Forchheimer porous media resistance.

        Per-zone max accumulation — see set_poro_Darcy."""
        if self.streaming_model == STREAMING_MODEL.SLBM:
            raise NotImplementedError(
                "SLBM Darcy resistance is unsupported because SLBM stores no distributions"
            )
        import numpy as np

        self.poro_model = PORO_MODEL.DARCYFORCHHEIMER
        s_arr = np.asarray(s, dtype=np.float32)
        self.init_field(self.coefDarcy,
                        np.maximum(self.coefDarcy.to_numpy(),
                                   np.asarray(coefDarcy * self.dx**2, dtype=np.float32) * s_arr))
        self.init_field(self.coefForchheimer,
                        np.maximum(self.coefForchheimer.to_numpy(),
                                   np.asarray(coefForchheimer * self.dx, dtype=np.float32) * s_arr))

    # Chemistry (overrides SharedIOMixin — LBM_ax uses its own reaction system)
    def add_reaction(self, formula, A, Ea, b=0, Tmin=0, deltaH=0,
                     name="unnamed", unit=None, fixDH=True,
                     kinetics_unit=None, priority=0, elementary=False):
        """Register a reaction with the LBM_ax chemistry engine.

        Overrides SharedIOMixin.add_reaction (which hardcodes the LBM2D Reaction import);
        delegates to ReactionsAxial.add_reaction. ``elementary`` enables multi-reactant
        kinetics: Reaction inherits common._reaction_base.Reaction, so the shared fold
        (rate = k(T)*prod [B_i]^n_i) and the mole-stoichiometry booking work on ax. A
        multi-reactant reaction WITHOUT ``elementary`` warns instead of silently
        consuming the wrong species.
        """
        if self.reactions is None:
            raise RuntimeError("Chemistry not enabled. Create solver with isChemical=True")
        self.reactions.add_reaction(
            formula, A, Ea, b, Tmin, deltaH,
            name, unit or 1, fixDH, kinetics_unit or 1, priority,
            elementary=elementary,
        )

    def set_BC(self, face: int, bc_type) -> None:
        """Set flow boundary type for a face.

        face 0=r=0, 1=r=R, 2=z=0, 3=z=L. Only stores the type; enforcement is in the
        streaming kernel. The r=0 face is the symmetry axis, so ``symmetric`` is mapped
        to the dedicated ``axis`` BC (u_r = 0 with direction fold-back).
        """
        if face == 0 and int(bc_type) == BC_FLOW.symmetric:
            bc_type = BC_FLOW.axis
        self.bc[face] = int(bc_type)

    def set_BCs(self, BCs) -> None:
        """Batch set all four flow boundary types (0-3)."""
        for i in range(4):
            self.set_BC(i, BCs[i])

    def set_v_BC_value(self, face: int, v) -> None:
        """Set prescribed velocity at a boundary face (store for reference)."""
        self.bc_v[face] = list(v) if hasattr(v, '__iter__') else [v, 0, 0]

    def set_v_BCs_value(self, vs) -> None:
        """Batch set velocity boundary values for all four faces."""
        for i in range(4):
            self.set_v_BC_value(i, vs[i])

    def set_rho_BC_value(self, face: int, rho: float) -> None:
        """Set prescribed density at a boundary face."""
        self.bc_rho[face] = rho

    def set_rho_BCs_value(self, rhos) -> None:
        """Batch set density boundary values for all four faces."""
        for i in range(4):
            self.set_rho_BC_value(i, rhos[i])

    def set_TF_BC(self, face: int, bc_type) -> None:
        self.bc_TF[face] = int(bc_type)

    def set_TS_BC(self, face: int, bc_type) -> None:
        self.bc_TS[face] = int(bc_type)

    def set_initial_temperature(self, T_phys: float) -> None:
        """Set both fluid and solid temperature fields to a uniform initial value.

        Required for closed-box cases where TS_S is not driven by porous heat exchange
        (isPoro=False, solid=0): without it TS_S stays at the v_ref default and T_core
        reports a wrong centre temperature.
        """
        T_norm = (T_phys - self.TF_v_ref) / self.TF_v_scale
        self.TF_S.fill(T_norm)
        T_norm_s = (T_phys - self.TS_v_ref) / self.TS_v_scale
        self.TS_S.fill(T_norm_s)
        # Keep the distribution state consistent if called after construction.
        if getattr(self, "_scalar_fields_allocated", False):
            self.scalar.init_scalar_g_from_S()
            self.scalar.copy_scalar_g_to_G()
            ti.sync()

    def set_TF_BC_value(self, face: int, T_phys: float) -> None:
        self.bc_TF_val[face] = (T_phys - self.TF_v_ref) / self.TF_v_scale

    def set_TS_BC_value(self, face: int, T_phys: float) -> None:
        self.bc_TS_val[face] = (T_phys - self.TS_v_ref) / self.TS_v_scale

    def set_T_profile(self, face: int, profile, T_start: float, T_end: float = None, rate: float = None, t_step: float = None):
        """Set temperature profile on a fluid temperature boundary face (0=r=0, 1=r=R, 2=z=0, 3=z=L)."""
        self.TF_profile[face] = profile
        self.TF_bc_start[face] = T_start
        if profile == TEMPERATURE_PROFILE.FIXED:
            self.set_TF_BC_value(face, T_start)
        elif profile == TEMPERATURE_PROFILE.LINEAR_RAMP:
            self.TF_bc_end[face] = T_end if T_end is not None else T_start
            self.TF_bc_rate[face] = rate if rate is not None else 0.0
            self.TF_bc_tstep[face] = t_step if t_step is not None else 0.0
            self.set_TF_BC_value(face, T_start)
        elif profile == TEMPERATURE_PROFILE.STEP:
            self.TF_bc_end[face] = T_end if T_end is not None else T_start
            self.TF_bc_tstep[face] = t_step if t_step is not None else 0.0
            self.set_TF_BC_value(face, T_start)
        elif profile == TEMPERATURE_PROFILE.CONSTANT_RATE:
            self.TF_bc_rate[face] = rate if rate is not None else 0.0
            self.set_TF_BC_value(face, T_start)
        elif profile == TEMPERATURE_PROFILE.PIECEWISE_LINEAR:
            raise ValueError("Use set_TF_temperature_profile_segments() for PIECEWISE_LINEAR")

    def set_TF_temperature_profile_segments(self, face: int, segments: list[tuple[float, float]]):
        """Multi-segment linear profile on a fluid temperature face.

        ``segments`` = list of (t_end [s], T [K]); face 0=r=0, 1=r=R, 2=z=0,
        3=z=L.
        """
        require_temperature_segments(segments)
        self.TF_profile[face] = TEMPERATURE_PROFILE.PIECEWISE_LINEAR
        self.TF_bc_seg_count[face] = len(segments)
        for i, (t_end, T) in enumerate(segments):
            self.TF_bc_seg_times[face, i] = t_end
            self.TF_bc_seg_temps[face, i] = T
        self.set_TF_BC_value(face, segments[0][1])

    def set_TS_profile(self, face: int, profile, T_start: float, T_end: float = None, rate: float = None, t_step: float = None):
        """Set temperature profile on a solid temperature boundary face (0=r=0, 1=r=R, 2=z=0, 3=z=L)."""
        self.TS_profile[face] = profile
        self.TS_bc_start[face] = T_start
        if profile == TEMPERATURE_PROFILE.FIXED:
            self.set_TS_BC_value(face, T_start)
        elif profile == TEMPERATURE_PROFILE.LINEAR_RAMP:
            self.TS_bc_end[face] = T_end if T_end is not None else T_start
            self.TS_bc_rate[face] = rate if rate is not None else 0.0
            self.TS_bc_tstep[face] = t_step if t_step is not None else 0.0
            self.set_TS_BC_value(face, T_start)
        elif profile == TEMPERATURE_PROFILE.STEP:
            self.TS_bc_end[face] = T_end if T_end is not None else T_start
            self.TS_bc_tstep[face] = t_step if t_step is not None else 0.0
            self.set_TS_BC_value(face, T_start)
        elif profile == TEMPERATURE_PROFILE.CONSTANT_RATE:
            self.TS_bc_rate[face] = rate if rate is not None else 0.0
            self.set_TS_BC_value(face, T_start)
        elif profile == TEMPERATURE_PROFILE.PIECEWISE_LINEAR:
            raise ValueError("Use set_TS_temperature_profile_segments() for PIECEWISE_LINEAR")

    def set_TS_temperature_profile_segments(self, face: int, segments: list[tuple[float, float]]):
        """Multi-segment linear profile on a solid temperature face.

        ``segments`` = list of (t_end [s], T [K]); face 0=r=0, 1=r=R, 2=z=0, 3=z=L. The
        segment COUNT must be written here too: without it the host-side reader runs with
        n == 0 and evaluates TS_bc_seg_temps[face, -1].
        """
        require_temperature_segments(segments)
        self.TS_profile[face] = TEMPERATURE_PROFILE.PIECEWISE_LINEAR
        self.TS_bc_seg_count[face] = len(segments)
        for i, (t_end, T) in enumerate(segments):
            self.TS_bc_seg_times[face, i] = t_end
            self.TS_bc_seg_temps[face, i] = T
        self.set_TS_BC_value(face, segments[0][1])

    # Thermal range / diffusivity (override shared — LBM_ax uses TF_v_ref/TF_v_scale directly)
    def set_fluid_Trange(self, Trange: list) -> None:
        """Fluid: set reference temperature range [T_ref, T_max] for normalization."""
        self.TF_v_ref, self.TF_v_scale = check_Trange(
            Trange, "thermalPropertiesFluid.normalize.Trange"
        )

    def set_solid_Trange(self, Trange) -> None:
        """Solid: set reference temperature range [T_ref, T_max] for normalization."""
        self.TS_v_ref, self.TS_v_scale = check_Trange(
            Trange, "thermalPropertiesSolid.normalize.Trange"
        )

    def _scalar_tau_omega(self, diff: float, label: str):
        """D2Q5 relaxation time and rate for a configured diffusivity.

        No clamp and no substitution: the requested diffusivity builds the relaxation
        time, and a request small enough to cross tau > 0.5 (omega < 2, TAU_MIN) is an
        ERROR at load time. The floor that follows is
        D_LU_FLOOR = (1/OMEGA_SCALAR_MAX - 0.5)/3 = 3.3333e-5, below both production
        legs' lattice diffusivities.
        """
        D_lu = diff * self.dt / self.dx**2
        d_floor = (1.0 / OMEGA_SCALAR_MAX - 0.5) / 3.0
        if D_lu < d_floor:
            raise ValueError(
                f"{label}: requested lattice diffusivity D_lu={D_lu:.4e} is below "
                f"what D2Q5 BGK can carry at this dt/dx: the stability condition "
                f"is tau > 0.5 (omega < 2, TAU_MIN={TAU_MIN}), which bounds "
                f"D_lu >= (1/OMEGA_SCALAR_MAX - 0.5)/3 = {d_floor:.4e}. This is "
                f"an error, not a warning: the previous behaviour silently ran "
                f"{d_floor / D_lu:.1f}x the requested diffusivity. Fix it by "
                f"raising dx or dt, or by declaring a larger diffusivity."
            )
        tau = 3.0 * D_lu + 0.5
        return tau, 1.0 / tau

    def set_fluid_thermal_diff(self, diff) -> None:
        """Fluid: set constant thermal diffusivity and MRT relaxation rates."""
        self.TF_thermal_diff = diff
        _, omega = self._scalar_tau_omega(diff, "set_fluid_thermal_diff(TF)")
        self.s_mrt_q5_TF.from_numpy(np.array([0.0, omega, omega, 1.0, 1.0], dtype=np.float32))

    def set_solid_thermal_diff(self, diff) -> None:
        """Set constant solid thermal diffusivity and MRT relaxation rates."""
        self.TS_thermal_diff = diff
        _, omega = self._scalar_tau_omega(diff, "set_solid_thermal_diff(TS)")
        self.s_mrt_q5_TS.from_numpy(np.array([0.0, omega, omega, 1.0, 1.0], dtype=np.float32))

    def set_solid_capacity(self, value) -> None:
        """Solid: set constant specific heat capacity (J/kgK).

        Stores the plain ``TS_capacity`` scalar used by the reaction-heat routing and the
        exchange/radiation sources; without this override thermalPropertiesSolid.capacity
        was silently ignored on ax (stuck at the constructor default 1500.0).
        """
        self.TS_capacity = float(value)
        self._rebuild_fix_props()

    def set_solid_cp_species(self, cp_map) -> None:
        """Solid: per-species heat capacities (J/kgK) for the MIXTURE model.

        ``cp_map`` = {species_name: cp} (Zuk Table 6: wood 2400, char1 1500, char 1500,
        moisture 4200). Names not present keep their current value; absent species fall
        back to the global TS_capacity.
        """
        self._apply_solid_species_prop(self.TS_species_cp, cp_map, "solidCp")

    def set_solid_cond_species(self, cond_map) -> None:
        """Solid: per-species conductivities (W/mK) for the MIXTURE model.

        Same dict semantics as set_solid_cp_species (Zuk Table 6: wood 0.25,
        char1 0.2, char 0.2, moisture 0.58).
        """
        self._apply_solid_species_prop(self.TS_species_cond, cond_map, "solidCond")

    def _apply_solid_species_prop(self, table, values, key) -> None:
        if not isinstance(values, dict):
            raise TypeError(
                f"thermalPropertiesSolid.{key} must be a dict "
                f"{{species_name: value}}, got {type(values).__name__}"
            )
        for name, value in values.items():
            table[name] = float(value)
        self._rebuild_fix_props()

    def _rebuild_fix_props(self) -> None:
        """Flatten the per-species solid property tables onto the sp_FIX_S index order.

        Kernels read them at compile time; called after species registration and after
        each setter because the loader may apply either first. FIX species not flagged
        solid get a 0 placeholder and are skipped by the weighting loop.
        """
        self._fix_cp = []
        self._fix_cond = []
        for k, sp in enumerate(self.species_objs):
            if not sp.FIX:
                continue
            solid = bool(self.sp_fix_is_solid[len(self._fix_cp)])
            self._fix_cp.append(
                self.TS_species_cp.get(sp.name, self.TS_capacity) if solid else 0.0
            )
            self._fix_cond.append(
                self.TS_species_cond.get(sp.name, self.TS_conductivity) if solid else 0.0
            )

    def set_solid_conductivity(self, value) -> None:
        """Solid: set constant thermal conductivity (W/mK).

        LBM_ax evolves TS through a lattice thermal DIFFUSIVITY (TS_thermal_diff), not k
        directly; conductivity is stored for reference / derived use.
        """
        self.TS_conductivity = float(value)
        self._rebuild_fix_props()

    def set_solid_conduction_face_flux(self, floor_factor=3.0e-3) -> None:
        """Removed tombstone (R14/R16/R86): the conservative face-flux operator is now
        unconditional for AB thermal.  The old opt-in flag produced uphill heat on a
        capacity step (L23, audit 5.45/5.60).  Set
        `thermalPropertiesSolid.solidConductionFloorFactor` in config instead."""
        raise ValueError(
            "set_solid_conduction_face_flux was removed: conservative face-flux "
            "conduction is unconditional for AB thermal (L23/R86); use config key "
            "thermalPropertiesSolid.solidConductionFloorFactor for the capacity floor")

    def set_solid_derived_k_solid_fraction(self, enabled: bool = True) -> None:
        """OF ``composedK`` convention: scale the DERIVED solid-k by the solid fraction.

        NO-OP -- and the retirement condition: the k-scaling is applied nowhere. The
        contract is delivered by the DENOMINATOR: the DERIVED solid diffusivity divides
        by the frozen t=0 apparent density rhos_ref, so alpha_s = k/(cp*rhos_ref) is
        already the intrinsic constant a composedK cancellation yields. Do NOT switch the
        divisor to the MATRIX density rhos/solid.

        Requires porosityEvolution and thermalDiff.type: derived. Compile-time.
        """
        if not enabled:
            self.TS_derived_k_solid_fraction = False
            return
        if getattr(self, "TS_diff_model") != THERMAL_DIFF_MODEL.DERIVED:
            raise ValueError(
                "thermalPropertiesSolid.thermalDiff.derivedK: solidFraction "
                "only takes effect with thermalDiff.type: derived (a "
                "constant diffusivity never reads k)"
            )
        # porosityEvolution precondition validated in init_simulation (the loader
        # applies thermalProperties BEFORE initialCondition).
        self.TS_derived_k_solid_fraction = True

    def set_solid_k_species(self, k_map) -> None:
        """Solid: per-species conductivities (W/mK) for the composition-weighted k.

        ``k_map`` = {wood|intermediate|char: k}. TWO CONVENTIONS ARE NOT THE SAME NUMBER:
        ``solidK`` (this key) is read by _step_sources._effective_solid_k only and the
        configs pass the POROUS-FOLDED value (wood 0.2046, char 0.0936 = matrix k times
        (1-eps)); ``solidCond`` feeds the MIXTURE model with the MATRIX value. solidK
        wins, so a config carrying both silently mixes conventions.

        All three names required, diffusivity must be ``derived``; the names are the
        pyrolysis phase roles. Unset = single-TS_conductivity path.
        """
        if not isinstance(k_map, dict):
            raise ValueError(
                "thermalPropertiesSolid.solidK must be a mapping "
                "{wood|intermediate|char: W/mK}, got "
                f"{type(k_map).__name__}"
            )
        missing = [n for n in ("wood", "intermediate", "char") if n not in k_map]
        unknown = [n for n in k_map if n not in ("wood", "intermediate", "char")]
        if missing or unknown:
            raise ValueError(
                "thermalPropertiesSolid.solidK needs exactly the keys "
                "wood/intermediate/char"
                + (f", missing {missing}" if missing else "")
                + (f", unknown {unknown}" if unknown else "")
            )
        if getattr(self, "TS_diff_model") != THERMAL_DIFF_MODEL.DERIVED:
            raise ValueError(
                "thermalPropertiesSolid.solidK only takes effect with "
                "thermalPropertiesSolid.thermalDiff.type: derived (a constant "
                "diffusivity bypasses k entirely)"
            )
        if getattr(self, "TS_cond_model") == CONDUCTIVITY_MODEL.POLYNOMIAL:
            raise ValueError(
                "thermalPropertiesSolid.solidK cannot be combined with "
                "conductivity.type: polynomial — the phase-weighted k would "
                "discard the temperature polynomial; pick one"
            )
        self.TS_k_wood = float(k_map["wood"])
        self.TS_k_inter = float(k_map["intermediate"])
        self.TS_k_char = float(k_map["char"])
        self.TS_k_species_active = True

    def set_fluid_conductivity_mixture(self) -> None:
        """Fluid: species-mixture conductivity -- not implemented on LBM_ax.

        _fluid_diffusivity handles CONSTANT/POLYNOMIAL kappa only; the 2D/3D MIXTURE
        branch has no ax counterpart. Reject rather than run on the stored constant.
        """
        raise NotImplementedError(
            "LBM_ax has no MIXTURE fluid conductivity model (CONSTANT / "
            "POLYNOMIAL only); use thermalDiff type=constant, or conductivity "
            "type=constant|polynomial with thermalDiff type=derived."
        )

    def set_fluid_capacity_NASA7(self, Trange, data) -> None:
        """Fluid NASA7 Cp -- ax override that pins the MASS-BASIS contract.

        The kernels evaluate cp = (a0 + a1*T + ...)*R with NO division by molar mass, so
        the coefficients must be mass-basis Cp/(Ru/M) with M in kg/mol. OpenFOAM janaf
        tabulates MOLAR coefficients: divide the first five by M first (M =
        molWeight/1000). Both bases run (molar ones give cp high by M ~ 28 for N2).

        Trange is [Tmin, Tmid] or [Tmin, Tmid, Tmax]; Eucken needs the three-point form.
        """
        bounds = [] if Trange is None else [float(b) for b in Trange]
        if len(bounds) not in (2, 3):
            raise ValueError(
                "thermalPropertiesFluid.capacity.Trange must have [Tmin, Tmid] "
                f"or [Tmin, Tmid, Tmax], got {Trange!r}"
            )
        if not all(bounds[i] < bounds[i + 1] for i in range(len(bounds) - 1)):
            raise ValueError(
                f"NASA7 Trange bounds must be strictly increasing, got {Trange!r}"
            )
        if bounds[0] <= 0.0:
            raise ValueError(
                f"NASA7 Trange lower bound must be > 0 K, got {bounds[0]!r}"
            )
        rows = [] if data is None else [list(row) for row in data]
        if len(rows) != 2 or any(len(row) != 7 for row in rows):
            raise ValueError(
                "NASA7 data must contain low/high rows with 7 coefficients "
                f"each, got {len(rows)} row(s)"
            )
        self.TF_capacity_model = THERMO_MODEL.NASA7
        self.TF_Trange = list(bounds)
        self.TF_NASA_ranges = (
            bounds if len(bounds) == 3 else [bounds[0], bounds[1], bounds[1]]
        )
        self.TF_NASA_coef = [[float(c) for c in row] for row in rows]

    def set_fluid_conductivity_eucken(self) -> None:
        """Fluid kappa from the species (OpenFOAM corrected Eucken, LBM_ax only).

        ``conductivity.type: eucken``: k = mu(T)*Cv(T)*(1.32 + 1.77*R_specific/Cv(T))
        with Cv = cp - R, mu from the per-species records and cp from NASA7. The runtime
        arithmetic lives in _step_sources._fluid_diffusivity (host mirror in _eucken).

        Structural checks run here; the per-species gate is validate_eucken, because the
        loader applies thermalProperties before chemicalProperties.
        """
        if self.TF_capacity_model != THERMO_MODEL.NASA7:
            raise ValueError(
                "Eucken conductivity requires thermalPropertiesFluid.capacity.type=NASA7 "
                "(the gas Cp enters k through Cv = cp - R); got "
                f"{self.TF_capacity_model!r}"
            )
        ranges = list(getattr(self, "TF_NASA_ranges", []))
        if len(ranges) != 3 or not (0.0 < ranges[0] < ranges[1] < ranges[2]):
            raise ValueError(
                "Eucken conductivity requires a full NASA7 Trange=[Tmin, Tmid, Tmax] "
                f"with strictly increasing positive bounds; got {ranges!r}"
            )
        if self.TF_diff_model != THERMAL_DIFF_MODEL.DERIVED:
            raise ValueError(
                "Eucken conductivity requires "
                "thermalPropertiesFluid.thermalDiff.type=derived (alpha = "
                "kappa/(rho_phys*cp)); a constant/Prandtl diffusivity would "
                "bypass the configured kappa entirely"
            )
        if not (float(getattr(self, "_gas_p0", 0.0)) > 0.0
                and float(getattr(self, "_gas_R", 0.0)) > 0.0):
            raise ValueError(
                "Eucken conductivity requires flowProperties.gasState (the "
                "physical density rho_phys = P0/(R*T) is part of "
                "alpha = kappa/(rho_phys*cp)); declare referencePressure and "
                "either inertSpecie (with a molar mass) or specificGasConstant"
            )
        self.TF_cond_model = CONDUCTIVITY_MODEL.EUCKEN
        self.TF_eucken = True
        self._eucken_mode = True

    def validate_eucken(self) -> None:
        """Per-species gate for the Eucken channel (call after chemistry load).

        set_fluid_conductivity_eucken runs from thermalProperties, before the species
        exist, so "every transported gas species has a viscosity record" is checked here
        (same loader slot as validate_viscosity_mixture).
        """
        if not getattr(self, "_eucken_mode", False):
            return
        if not self._nonfix_sp_idx:
            raise ValueError(
                "Eucken conductivity requires at least one FLUID "
                "(non-FIX) species with a viscosity record; none registered "
                f"(species: {[sp.name for sp in self.species_objs]})"
            )
        missing = []
        for idx in self._nonfix_sp_idx:
            entry = self._sp_visco[idx] if idx < len(self._sp_visco) else None
            if entry is None or int(entry[0]) not in (0, 1, 2):
                missing.append(self.species_objs[idx].name)
        if missing:
            raise ValueError(
                "Eucken conductivity requires viscosity for every fluid "
                "species; invalid: " + ", ".join(missing)
                + " (declare chemicalProperties.species.<name>.viscosity)"
            )
        if not (float(getattr(self, "_gas_p0", 0.0)) > 0.0
                and float(getattr(self, "_gas_R", 0.0)) > 0.0):
            raise ValueError(
                "Eucken conductivity requires a positive physical gas state "
                "(flowProperties.gasState.referencePressure + carrier R)"
            )
        cp_ref = self._reference_capacity("TF", float(self.TF_v_ref))
        if cp_ref is None or cp_ref <= 0.0:
            raise ValueError(
                "Eucken conductivity requires a positive NASA7 Cp at the band "
                f"reference T={self.TF_v_ref:g} K (got {cp_ref!r}); check that "
                "thermalPropertiesFluid.capacity.data are the MASS-BASIS "
                "Cp/Ru coefficients (molar janaf coefficients divided by "
                "M in kg/mol) and are non-zero"
            )

    # No ``set_solid_conductivity_mixture`` override on purpose: the inherited
    # setter writes TS.conductivity_model, which the _MODEL_ATTRS bridge lands
    # on TS_cond_model; the per-species table arrives via set_solid_cond_species
    # (yaml key solidCond). The FLUID MIXTURE rejection below stays: the ax
    # fluid kernel has no MIXTURE branch.

    def set_radiation(self, model, param) -> None:
        """Set the radiation model.

        SURFACE_UNIFORM: uniform surface radiation, ``param`` = ambient temperature.
        ROSSELAND: radiative conduction, adding k_rad = 32*sigma*dp*T^3/(9*(1-eps)) to
        the DERIVED solid diffusivity, ``param`` = particle diameter. Other models raise:
        no kernel exists.
        """
        if model == RADIATION_MODEL.SURFACE_UNIFORM:
            self.TS_radiation_model = model
            self.TS_Tambient[None] = float(param)
            self.TS_isRadiation = True
        elif model == RADIATION_MODEL.ROSSELAND:
            # Rosseland radiative conduction (3D parity): k_rad = 32*sigma*dp*T^3/
            # (9*(1-eps)) is added to the DERIVED solid diffusivity.
            self.TS_radiation_model = model
            self.TS_rosseland_model = True
            self.TS_rosseland_particle_dp = float(param)
        else:
            raise NotImplementedError(
                f"radiation model {model!r} is not implemented; "
                "supported: SURFACE_UNIFORM, ROSSELAND"
            )

    # Species management. Capability marker read by config._config_loader:
    # ax species carry host-side viscosity records and their own gas constant,
    # so viscosity.Tref / dynamic and diffusitivity.Tref are meaningful here.
    _species_schmidt_capable = True

    def add_species(self, name: str, *, fixed: bool = False, molar_mass: float = 1.0, is_solid: bool = False) -> None:
        if molar_mass <= 0.0:
            # Same gate as shared add_species: molar_mass 0 inflates the reaction-heat
            # per-mass factor ~1e12x, and the loader defaults mmass to 0.0.
            raise ValueError(
                f"species {name!r}: molar_mass must be > 0, got {molar_mass!r}"
            )
        self.specieName.append(name)
        self.species_objs.append(type('Sp', (), {'name': name, 'FIX': fixed, 'isInert': False, 'molemass': molar_mass, 'is_solid': is_solid})())
        self.sp_FIX.append(fixed); self.sp_isInert.append(False); self.bc_sp.append([0]*4)
        self.sp__D.append(0.0)  # physical diffusivity for all species (set via set_specie_diff)
        # Viscosity record (kind, first, second, Tref) and Ru/M [J/(kg K)]
        # (molar_mass is g/mol, so R*1000/M); None = not declared yet.
        self._sp_visco.append(None)
        self._sp_gas_R.append(float(R) * 1000.0 / float(molar_mass))
        if not fixed:
            self.sp_S.append(ti.field(float, shape=(self.nr, self.nz)))
            self.sp_dS.append(ti.field(float, shape=(self.nr, self.nz)))
            self.sp_bc_val.append(ti.field(float, shape=(4)))  # fixedValue boundary value per face
            self.sp_g_comp.append([ti.field(float, shape=(self.nr, self.nz)) for _ in range(5)])
            self.sp_G_comp.append([ti.field(float, shape=(self.nr, self.nz)) for _ in range(5)])
            smrt = ti.field(float, shape=(5))
            smrt.from_numpy(np.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32))  # ω=0 until D is set
            self.sp_s_mrt_q5.append(smrt)
            self.species.append(_AxSpecieProxy(name, fixed, self.sp_S[-1], self.sp_dS[-1], molar_mass))
        else:
            self.sp_FIX_S.append(ti.field(float, shape=(self.nr, self.nz)))
            self.sp_FIX_dS.append(ti.field(float, shape=(self.nr, self.nz)))
            self.sp_fix_is_solid.append(bool(is_solid))
            self.species.append(_AxSpecieProxy(name, fixed, self.sp_FIX_S[-1], self.sp_FIX_dS[-1], molar_mass))
        # non-fixed list index -> species_objs index (kernels read sp__D by the
        # latter but iterate the compact sp_S list).
        self._nonfix_sp_idx = [i for i, sp in enumerate(self.species_objs) if not sp.FIX]
        # fixed species name -> compact sp_FIX_S index (composition-weighted cp).
        self._fix_name_idx = {}
        fc = 0
        for sp in self.species_objs:
            if sp.FIX:
                self._fix_name_idx[sp.name] = fc
                fc += 1
        self._rebuild_fix_props()
        self._rebuild_sp_BC_map()

    def set_specie(self, name: str, FIX: bool = False, molemass: float = 1.0, is_solid: bool = False) -> None:
        """Deprecated positional wrapper around add_species."""
        self.add_species(name, fixed=FIX, molar_mass=molemass, is_solid=is_solid)

    def set_inert_specie(self, name: str) -> None:
        # An unknown name must raise: a misspelled species would otherwise leave a
        # silently inert configuration. The inert fraction is carried by sp_isInert
        # and species[i].isInert, both of which ARE read.
        for i, sp in enumerate(self.species_objs):
            if sp.name == name:
                self.inertSpecie = name
                self.sp_isInert[i] = True
                self.species[i].isInert = True
                if not self.sp_FIX[i]:
                    self._inert_nonfix_idx = i
                break
        else:
            raise ValueError(
                f"set_inert_specie: unknown species {name!r}; registered: "
                f"{[sp.name for sp in self.species_objs]}"
            )

    def set_inert_closure(self, enabled: bool = True) -> None:
        """Opt into the absolute-phi inert remainder closure (axisymmetric only).

        Requires ``set_inert_specie`` first with a non-FIX species.  The closure is
        applied after macro species recovery: phi_inert = rho - sum(active phi),
        then both g and G populations are rebuilt as H = r*w*phi_inert.  Default
        OFF preserves all archived digits.
        """
        if not hasattr(self, "_p_inert_closure") or not hasattr(self, "_inert_nonfix_idx"):
            raise NotImplementedError(
                "chemicalProperties.inertSpeciesClosure is implemented for the "
                "axisymmetric format only"
            )
        if bool(enabled):
            if self._inert_nonfix_idx < 0:
                raise ValueError(
                    "inertSpeciesClosure requires a non-FIX species declared by "
                    "chemicalProperties.inertSpecie"
                )
            self._p_inert_closure = True
        else:
            self._p_inert_closure = False

    def set_specie_BC(self, name: str, face: int, bc_type) -> None:
        if face not in (0, 1, 2, 3):
            raise ValueError(
                f"species {name!r} BC face must be 0..3, got {face!r}"
            )
        for i, sp in enumerate(self.species_objs):
            if sp.name == name: self.bc_sp[i][face] = int(bc_type); break
        else:
            raise ValueError(f"set_specie_BC: unknown species {name!r}")
        self._rebuild_sp_BC_map()

    def set_specie_BC_value(self, name: str, face: int, val: float) -> None:
        """Set a species fixedValue boundary value (mass fraction) for one face.

        Stored per non-FIX species in sp_bc_val, read by apply_scalar_BC. An unknown name
        raises (a misspelled species would otherwise produce no boundary value silently).
        A FIX species matches and is intentionally a no-op.
        """
        for i, sp in enumerate(self.species_objs):
            if sp.name == name:
                if not sp.FIX:
                    # sp_S order matches sp_bc_val (non-FIX only).
                    nf = sum(1 for s in self.species_objs[:i] if not s.FIX)
                    self.sp_bc_val[nf][face] = float(val)
                break
        else:
            raise ValueError(
                f"set_specie_BC_value: unknown species {name!r}; registered: "
                f"{[sp.name for sp in self.species_objs]}"
            )

    def set_species_BC(self, face: int, bc_type) -> None:
        for i in range(len(self.species_objs)):
            self.bc_sp[i][face] = int(bc_type)
        self._rebuild_sp_BC_map()

    def _rebuild_sp_BC_map(self) -> None:
        """Rebuild _sp_BC_map: one entry per non-FIX species (sp_S order), each
        carrying a .BC list so the kernel can do ti.static(sp_obj.BC[face]).
        """
        self._sp_BC_map = []
        for i, sp in enumerate(self.species_objs):
            if not sp.FIX:
                self._sp_BC_map.append(type('SpBC', (), {'BC': list(self.bc_sp[i])})())

    # Species viscosity + Schmidt. Every species property setter must be
    # overridden here: the shared implementations assign onto a
    # _AxSpecieProxy, i.e. a discarded object, so the call returns cleanly
    # and NOTHING reaches the kernel.
    # _sp_visco record = (kind, first, second, Tref):
    #   kind 0 = constant KINEMATIC nu [m^2/s]    (first = nu)
    #   kind 1 = Sutherland KINEMATIC nu [m^2/s]  (first = As, second = Ts)
    #   kind 2 = Sutherland DYNAMIC mu [Pa s]     (first = As, second = Ts)
    # OF's transport:sutherland As/Ts are DYNAMIC; only kind 2 is accepted
    # under viscosity.type: mixture, and the standalone path stays kinematic.

    def _sp_visco_slot(self, name: str) -> int:
        """Index of a registered species, or a loud error naming the species."""
        try:
            return self.specieName.index(name)
        except ValueError:
            raise ValueError(
                f"species {name!r} is not registered "
                f"(registered: {list(self.specieName)}); declare it under "
                "chemicalProperties.species before setting its viscosity"
            ) from None

    def set_viscosity_mixture(self, config=None) -> None:
        """Arm `flowProperties.viscosity.type: mixture` (per-species records).

        The records are set by set_specie_viscosity / _sutherland;
        validate_viscosity_mixture() runs at the end of the chemical block because the
        loader applies flowProperties before chemicalProperties.
        """
        if not self.chemistry:
            raise ValueError(
                "flowProperties.viscosity.type=mixture requires "
                "module.chemistry=true (the mixture is built from the "
                "chemicalProperties.species viscosity records)"
            )
        self.viscosity_model = VISCOSITY_MODEL.MIXTURE
        self._viscosity_mixture_dynamic = True
        self._nonfix_sp_idx = [
            i for i, fix in enumerate(self.sp_FIX) if not fix
        ]
        self._viscosity_has_dynamic_species = False

    def validate_viscosity_mixture(self) -> None:
        """Per-species gate for `viscosity.type: mixture` (call after chemistry).

        Raises when a transported species has no viscosity record, and when a dynamic
        (Pa*s) record is present without a physical gas state to turn mu into nu (the
        kernel then cannot form mu/rho_phys).
        """
        if not getattr(self, "_viscosity_mixture_dynamic", False):
            return
        dynamic_species = [
            idx for idx in self._nonfix_sp_idx
            if idx < len(self._sp_visco) and self._sp_visco[idx] is not None
            and int(self._sp_visco[idx][0]) == 2
        ]
        self._viscosity_has_dynamic_species = bool(dynamic_species)
        if dynamic_species and not (float(getattr(self, "_gas_p0", 0.0)) > 0.0
                                    and float(getattr(self, "_gas_R", 0.0)) > 0.0):
            raise ValueError(
                "dynamic species viscosity (viscosity.As in Pa s, "
                "dynamic: true) in flowProperties.viscosity.type=mixture "
                "requires flowProperties.gasState.referencePressure + carrier "
                "R: the kernel needs nu = mu/rho_phys with "
                "rho_phys = P0/(R_mix*T)"
            )
        missing = [
            self.species_objs[idx].name
            for idx in self._nonfix_sp_idx
            if idx >= len(self._sp_visco) or self._sp_visco[idx] is None
        ]
        if missing:
            raise ValueError(
                "flowProperties.viscosity.type=mixture requires viscosity for "
                "each fluid species; missing: " + ", ".join(missing)
                + " (declare chemicalProperties.species.<name>.viscosity)"
            )

    def set_specie_viscosity(self, name: str, value: float) -> None:
        """Constant KINEMATIC species viscosity nu [m^2/s] (mixture records)."""
        value = float(value)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"species {name!r}: viscosity must be a finite positive value "
                f"[m^2/s], got {value!r}"
            )
        slot = self._sp_visco_slot(name)
        if slot < len(self._sp_visco) and self._sp_visco[slot] is not None:
            raise ValueError(
                f"species {name!r}: viscosity was already configured"
            )
        if slot < len(self._sp_visco):
            self._sp_visco[slot] = (0, value, 0.0, 0.0)
            return
        raise ValueError(
            f"species {name!r}: internal slot {slot} is missing from _sp_visco "
            "(set_specie must append a record per species)"
        )

    def set_specie_viscosity_sutherland(self, name: str, coef,
                                        Tref=None, dynamic: bool = False) -> None:
        """Sutherland species viscosity.

        ``coef = [As, Ts]`` with mu_or_nu(T) = As*T**1.5/(T+Ts): kinematic (m^2/s) by
        default, DYNAMIC (Pa*s) when ``dynamic=True`` (OpenFOAM transport:sutherland
        basis, kind 2). ``Tref`` is the temperature that Schmidt = nu(Tref)/Sc resolves
        at.
        """
        As, Ts = (float(coef[0]), float(coef[1]))
        if not (np.isfinite(As) and As > 0.0):
            raise ValueError(
                f"species {name!r}: viscosity.As must be a finite positive "
                f"number, got {As!r}"
            )
        if not (np.isfinite(Ts) and Ts > 0.0):
            raise ValueError(
                f"species {name!r}: viscosity.Ts must be a finite positive "
                f"temperature [K], got {Ts!r}"
            )
        if Tref is not None:
            Tref = float(Tref)
            if not (np.isfinite(Tref) and Tref > 0.0):
                raise ValueError(
                    f"species {name!r}: viscosity.Tref must be a finite "
                    f"positive temperature [K], got {Tref!r}"
                )
        slot = self._sp_visco_slot(name)
        if slot < len(self._sp_visco) and self._sp_visco[slot] is not None:
            raise ValueError(
                f"species {name!r}: viscosity was already configured"
            )
        kind = 2 if dynamic else 1
        if slot < len(self._sp_visco):
            self._sp_visco[slot] = (kind, As, Ts, 0.0 if Tref is None else Tref)
            return
        raise ValueError(
            f"species {name!r}: internal slot {slot} is missing from _sp_visco "
            "(set_specie must append a record per species)"
        )

    def _specie_nu_ref(self, name: str, Tref=None) -> float:
        """Kinematic nu [m^2/s] of a species at ``Tref`` (Schmidt needs it)."""
        slot = self._sp_visco_slot(name)
        entry = self._sp_visco[slot] if slot < len(self._sp_visco) else None
        if entry is None:
            raise ValueError(
                f"species {name!r}: diffusivity.type=Schmidt needs a species "
                "viscosity (D = nu/Sc); declare "
                "chemicalProperties.species.<name>.viscosity"
            )
        kind, first, second, declared_Tref = (
            int(entry[0]), float(entry[1]), float(entry[2]), float(entry[3])
        )
        if kind == 0:
            return first
        T = Tref
        if T is None:
            T = declared_Tref
        if T is None:
            raise ValueError(
                f"species {name!r}: Schmidt diffusivity needs viscosity.Tref "
                "[K] because it resolves a single D = nu(Tref)/Sc."
            )
        T = float(T)
        if not (np.isfinite(T) and T > 0.0):
            raise ValueError(
                f"species {name!r}: viscosity.Tref must be a finite positive "
                f"temperature [K], got {T!r}"
            )
        mu_or_nu = first * T**1.5 / (T + second)
        if kind == 1:
            return mu_or_nu
        p0 = float(getattr(self, "_gas_p0", 0.0))
        # The MIXTURE (carrier) gas constant, not this species' own Ru/M: the
        # density a species diffuses through is rho = p0/(R_mix*T).
        gas_R = float(getattr(self, "_gas_R", 0.0))
        if p0 <= 0.0 or gas_R <= 0.0:
            raise ValueError(
                f"species {name!r}: dynamic species viscosity for Schmidt "
                "requires flowProperties.gasState.referencePressure and the "
                "carrier gas specific gas constant R = Ru/M (nu = mu/(P0/(R*T)))"
            )
        return mu_or_nu / (p0 / (gas_R * T))

    def set_specie_diff_Schmidt(self, name: str, Sc: float, Tref=None) -> None:
        """Schmidt diffusivity D = nu(Tref)/Sc (needs a species viscosity).

        OpenFOAM declares no species diffusivity in the reference case (it is a
        multiComponentMixture with its own transport table), so this key is the repo's
        conversion handle: give Sc and the viscosity record and D = mu/(rho*Sc) follows.
        Without a viscosity record D would stay 0 and the species would relax at
        tau = 0.5.
        """
        Sc = float(Sc)
        if not (np.isfinite(Sc) and Sc > 0.0):
            raise ValueError(
                f"species {name!r}: diffusivity.Schmidt must be a finite "
                f"positive number, got {Sc!r}"
            )
        self.set_specie_diff(name, self._specie_nu_ref(name, Tref) / Sc)


    def set_specie_capacity(self, name: str, capa: float, unit=None) -> None:
        """REJECTED on LBM_ax -- species heat capacity has no consumer.

        ax species are transported by D2Q5 with sp__D as their only property, so accepting
        this would silently discard the configured value. Phase capacities
        (thermalPropertiesFluid / Solid) do work on ax.
        """
        raise NotImplementedError(
            f"chemicalProperties.species.{name}.thermodynamic.capacity is not "
            "supported by LBM_ax: ax species are transported by D2Q5 with "
            "diffusivity as their only property and have no heat-capacity "
            "term in the scalar layer, so the value would be silently "
            "discarded. Phase capacities (thermalPropertiesFluid / Solid) do "
            "work on ax."
        )

    def set_specie_NASA7(self, name: str, Trange, data) -> None:
        """REJECTED on LBM_ax — see :meth:`set_specie_capacity`."""
        raise NotImplementedError(
            f"chemicalProperties.species.{name}.thermodynamic.type=NASA7 is "
            "not supported by LBM_ax: ax species have no heat-capacity model "
            "(see set_specie_capacity), so the coefficients would be "
            "silently discarded. Phase capacities (thermalPropertiesFluid / "
            "thermalPropertiesSolid, both of which accept NASA7 on ax) do."
        )

    def set_specie_capacity_poly(self, name: str, data, unit=None) -> None:
        """REJECTED on LBM_ax -- see :meth:`set_specie_capacity`.

        These and set_specie_conductivity used to be absent, so a config asking for them
        died with an AttributeError naming neither the format nor the alternative. All ax
        species-property setters now answer with one contract.
        """
        raise NotImplementedError(
            f"chemicalProperties.species.{name}.thermodynamic "
            "type=polynomial is not supported by LBM_ax: ax species have no "
            "heat-capacity model (see set_specie_capacity), so the "
            "coefficients would be silently discarded. Phase capacities "
            "(thermalPropertiesFluid / thermalPropertiesSolid) do work on ax."
        )

    def set_specie_conductivity(self, name: str, cond: float) -> None:
        """REJECTED on LBM_ax — see :meth:`set_specie_capacity_poly`."""
        raise NotImplementedError(
            f"chemicalProperties.species.{name}.conductivity is not supported "
            "by LBM_ax: ax species have no conductivity term in the scalar "
            "layer (see set_specie_capacity), so the value would be silently "
            "discarded. Phase conductivities (thermalPropertiesFluid / "
            "thermalPropertiesSolid) do work on ax."
        )

    def set_specie_diff(self, name: str, diff: float) -> None:
        """Set species diffusivity and update MRT rates.

        LBM_ax stores per-species diffusivity in sp__D (species_objs index) and
        the rates in the compact non-FIX sp_s_mrt_q5 list.
        """
        if diff < 0.0:
            raise ValueError(
                f"species {name!r}: diffusivity must be >= 0, got {diff!r}"
            )
        for sp_idx, sp in enumerate(self.species_objs):
            if sp.name == name:
                self.sp__D[sp_idx] = diff
                if not sp.FIX:
                    # sp_s_mrt_q5 is compact (non-FIX only); sp__D uses the full index.
                    nonfix_idx = self._nonfix_sp_idx.index(sp_idx)
                    _, omega = self._scalar_tau_omega(
                        diff, f"set_specie_diff({name!r})"
                    )
                    arr = np.array([0.0, omega, omega, 1.0, 1.0], dtype=np.float32)
                    self.sp_s_mrt_q5[nonfix_idx].from_numpy(arr)
                break

    def wall_momentum_flux(self) -> float:
        """r-weighted z-momentum the outer wall extracts per step (raw G-units).

        Pair source: the diagnostic kernel flow.wall_pair_probe() (AB strict), called
        after step(). out_z = G[5] - G[8], in_z = G[6] - G[7]; the extraction is
        out_z - in_z summed axially. Multiply by 2*pi*(r_face/r_iw) with r_iw = nr -
        0.5 for the physical force; the empty-duct self-closure against the exact
        body-force drive fixes the convention.
        """
        out = self.wall_pair_out.to_numpy()
        ref = self.wall_pair_ref.to_numpy()
        out_z = out[:, 1] - out[:, 2]
        in_z = ref[:, 2] - ref[:, 1]
        return float((out_z - in_z).sum())


class AxialOutput(AxialLBMBase):
    """Axisymmetric solver VTK/PVD output mixin."""

    def __init__(self):
        self.PVD = None
        self.exportPath = "vtk"
        from LBM.util.incremental_vtk_exporter import IncrementalVTKExporter
        self._incremental_exporter = IncrementalVTKExporter(
            base_path=self.exportPath,
            threshold_mode="relative",
            rel_threshold=1e-3
        )

    def output(self, file_name_prefix="result"):
        """Write VTK file for current timestep."""
        self._write_vtk(file_name_prefix)

    def _ax_export_coords(self):
        """The export geometry, from the SOLVER's own coordinates (single source).

        r is CELL-CENTRED, r_i = (i + 0.5)*dx, and the symmetry axis is the LEFT FACE of
        row 0 -- the first cell centre sits at dx/2, never at 0. z has no z_field:
        z_j = j*dx. Rebuilding the radial axis on the host as arange(nr)*dx would put
        the first CELL at r = 0 and shift every radial value by half a cell.
        """
        return (np.asarray(self.r_field.to_numpy(), dtype=np.float64),
                np.arange(self.nz) * self.dx)

    def _write_vtk(self, prefix):
        """Write a single ASCII VTK file (rho + velocity, full field).

        IncrementalVTKExporter is tried first when available, falling back to
        this full export on error.
        """
        os.makedirs(self.exportPath, exist_ok=True)

        if hasattr(self, '_incremental_exporter'):
            try:
                vtk_path = self._incremental_exporter.export_step(
                    self,
                    self.tLattice,
                    fields_to_export=['rho', 'v', 'TF.S' if self.temperature else None,
                                     'TS.S' if self.temperature else None]
                )
                return vtk_path
            except Exception as e:
                import logging
                logging.warning(f"Incremental VTK export failed ({e}), falling back to standard")

        path = os.path.join(self.exportPath, f"{prefix}.vtk")
        nx, ny, nz = self.nr, self.nz, 1

        # encoding is explicit: the machine locale (cp936) would emit GBK bytes and
        # the VTK ASCII reader wants UTF-8.
        with open(path, "w", encoding="utf-8") as f:
            f.write("# vtk DataFile Version 3.0\n")
            f.write("Axisymmetric LBM output\n")
            f.write("ASCII\n")
            f.write("DATASET STRUCTURED_POINTS\n")
            f.write(f"DIMENSIONS {nx} {ny} {nz}\n")
            # r is CELL-CENTRED: origin dx/2, axis = LEFT FACE of row 0. z origin 0.
            f.write(f"ORIGIN {self._ax_export_coords()[0][0]:g} 0 0\n")
            f.write(f"SPACING {self.dx} {self.dx} {self.dx}\n")
            f.write(f"POINT_DATA {nx * ny * nz}\n")

            rho_np = self.rho.to_numpy().reshape(-1)
            f.write("SCALARS rho float 1\n")
            f.write("LOOKUP_TABLE default\n")
            for v in rho_np:
                f.write(f"{v:.10e}\n")

            v_np = self.v.to_numpy().reshape(-1, 3)
            f.write("VECTORS velocity float\n")
            for vec in v_np:
                f.write(f"{vec[0]:.10e} {vec[1]:.10e} {vec[2]:.10e}\n")

    def write_pvd(self, timestep: int, file_name_prefix: str = "result"):
        """Write PVD file for Paraview time-series."""
        if self.PVD is None:
            # Fallback for direct script use (the config path creates it earlier).
            self.PVD = PVDWriter(path=self.exportPath, name=self.name)
        self.PVD.addVTK(timestep, f"{file_name_prefix}.vtk")
        self.PVD.writePVD()

    # RunnableSolverInterface surface: the run loop drives LBM2D/LBM3D/LBM_ax
    # through the common protocol, so ax exposes the same log/export/
    # checkpoint surface.

    def log_info(self):
        """Brief log line for the current step (mirrors the 2D/3D run-loop line)."""
        p = f"    t(LU)={self.tLattice} : Max velocity magnitude (LU) : {self.get_max_v():.7f}, "
        if self.temperature:
            p += f"Max temperature: {self.get_max_T():.7f} K"
        return p

    def export_snapshot(self, config):
        """Export a resumable state snapshot.

        When ``outputControl.snapshot.enabled`` (parsed into self.snapshot_enabled) is
        true, delegate to export_checkpoint; otherwise an explicit no-op so legacy configs
        do not dump full state every ``snap_int`` steps.
        """
        if not getattr(self, "snapshot_enabled", False):
            return
        self.export_checkpoint(self.snapshotPath)

    def export_VTK_pyvista(self):
        """Export the current state as a full-field `.vts` frame.

        Mirrors the 2D/3D pyvista pipeline so frame discovery and the field catalogue
        see the same surface for every format; the run loop drives this method (the
        legacy ASCII ``.vtk`` from :meth:`output` stays for direct scripts).

        Grid: logical (nr, nz) padded to (nr, nz, 1); the console reads ax frames as 2D
        slices with x = radial r, y = axial z.
        """
        import pyvista as pv  # lazy: keeps startup light (same as console readers)

        os.makedirs(self.exportPath, exist_ok=True)
        if self.PVD is None:
            self.PVD = PVDWriter(path=self.exportPath, name=self.name)
        filename = os.path.join(self.exportPath, f"{self.name}_{self.tLattice}.vts")
        # dims (nr, nz, 1): VTK X = radial r, VTK Y = axial z, so the console's 2D
        # slice views show the r-z half plane unchanged.
        mesh_r, mesh_z, mesh_d = np.meshgrid(
            *self._ax_export_coords(),
            [0.0],
            indexing="ij",
        )
        grid = pv.StructuredGrid(mesh_r, mesh_z, mesh_d)
        grid.point_data.update(self.get_data_pyvista())
        grid.save(filename)
        self.PVD.addVTK(self.tLattice * self.dt, os.path.basename(filename))
        self.PVD.writePVD()

    def export_checkpoint(self, checkpoint_dir):
        """Export complete solver state for checkpoint/restart.

        Writes {checkpoint_dir}/step_{tLattice:07d}.npz: volumetric D2Q9 G_comp (plus
        G_buffer in AB), macro fields, thermal D2Q5 distributions, species, porous
        coefficients and thermal BC state. Runtime configuration is not saved.

        Compatibility markers read back by import_checkpoint: ckpt_format,
        scalar_stream_mode = 20 (per-link exchange closure), flow_format (1 = strict
        G = r*f, 0 = SLBM), species_form, units, plus the drag lane and the pyrolysis
        projection state. An absent marker means a pre-tag archive.
        """
        os.makedirs(checkpoint_dir, exist_ok=True)
        path = os.path.join(checkpoint_dir, f"step_{self.tLattice:07d}.npz")
        data = {}

        data["tLattice"] = np.array([self.tLattice], dtype=np.int32)
        # Compatibility markers: a mismatch must raise before any field write.
        data["ckpt_format"] = "LBM_ax"
        # Scalar layout version: 20 = the per-link exchange closure (the only
        # behaviour since the stream-mode zoo was removed).
        data["scalar_stream_mode"] = np.array([20], dtype=np.int8)
        # Flow-format tag: 1 = strict (G = r*f), 0 = SLBM (no stored
        # populations). Absent key = pre-tag archive, accepted unchanged.
        data["flow_format"] = np.array(
            [1 if self.strict_flow else 0],
            dtype=np.int8,
        )
        data["even_step"] = self.even_step.to_numpy()
        data["scalar_even"] = self._scalar_even.to_numpy()
        data["aa_layout"] = np.array([int(self.streaming_model == STREAMING_MODEL.AA)], dtype=np.int8)
        data["t"] = self.t.to_numpy()
        if self.chemistry:
            data["chem_subcycle_interval"] = self.chem_subcycle_interval.to_numpy()
            data["chem_step_counter"] = self._chem_step_counter.to_numpy()
            data["chem_active"] = self._chem_active.to_numpy()
            data["chem_source_active"] = self._chem_source_active.to_numpy()

        data["rho"] = self.rho.to_numpy()
        data["drho"] = self.drho.to_numpy()
        data["solid"] = self.solid.to_numpy()
        # velocity: Vector.field(3) -> (nr, nz, 3)
        data["v"] = self.v.to_numpy()
        data["v_raw"] = self.v_raw.to_numpy()
        if self._single_buffer_aa:
            data["guo2009_aa_wall_post"] = self._aa_wall_post.to_numpy()

        # D2Q9 volumetric distribution: save SOA components
        G_np = self.G_comp.to_numpy()  # (nr, nz, 9)
        for k in range(9):
            data[f"G_{k}"] = G_np[:, :, k]
        # AA reads G_buffer on its odd substep: save both layouts.
        if self.streaming_model in (STREAMING_MODEL.AB, STREAMING_MODEL.AA) and not self._single_buffer_aa:
            Gb_np = self.G_buffer.to_numpy()
            for k in range(9):
                data[f"G_buffer_{k}"] = Gb_np[:, :, k]

        data["bc_TF_val"] = self.bc_TF_val.to_numpy()
        data["bc_TS_val"] = self.bc_TS_val.to_numpy()
        data["TF_delay"] = self.TF_delay.to_numpy()
        data["TS_delay"] = self.TS_delay.to_numpy()

        if self.temperature:
            for tag, S, dS, g_comp, G_comp in (
                ("TF", self.TF_S, self.TF_dS, self.TF_g_comp, self.TF_G_comp),
                ("TS", self.TS_S, self.TS_dS, self.TS_g_comp, self.TS_G_comp),
            ):
                data[f"{tag}_S"] = S.to_numpy()
                data[f"{tag}_dS"] = dS.to_numpy()
                g_np = np.stack([g_comp[k].to_numpy() for k in range(5)], axis=-1)
                for k in range(5):
                    data[f"{tag}_g_{k}"] = g_np[:, :, k]
                if self.streaming_model in (STREAMING_MODEL.AB, STREAMING_MODEL.AA):
                    Gs_np = np.stack([G_comp[k].to_numpy() for k in range(5)], axis=-1)
                    for k in range(5):
                        data[f"{tag}_G_{k}"] = Gs_np[:, :, k]
            data["rhos"] = self.rhos.to_numpy()
            # rhos_ref = the t=0 apparent density `_step_sources.py::_solid_diffusivity`
            # divides by for `thermalDiff: derived`. Seeded only by
            # `_io.py::set_porous_solid` (config path) and runner._load_initial skips the
            # config on a restart (src/LBM/run/runner.py:344-366) -- without this key the
            # field comes back 0, max(0, EPS) collapses the denominator and solid
            # conduction freezes (same defect as 3D, fixed 2026-11-21).
            if getattr(self, "rhos_ref", None) is not None:
                data["rhos_ref"] = self.rhos_ref.to_numpy()
            data["TS_exchangeCoef"] = self.TS_exchangeCoef.to_numpy()
            data["TS_exchangeSurface"] = self.TS_exchangeSurface.to_numpy()
            data["TS_emissivity"] = self.TS_emissivity.to_numpy()
            data["TS_Tambient"] = self.TS_Tambient.to_numpy()
            data["TS_radiation_surface"] = self.TS_radiation_surface.to_numpy()
            # Opt-in gas-phase radiation share; stored only when armed, so archived
            # checkpoints keep their old key set.
            if getattr(self, "_fluid_radiation_active", False):
                data["TS_fluid_radiation_surface"] = (
                    self.TS_fluid_radiation_surface.to_numpy()
                )
            data["TF_bc_start"] = self.TF_bc_start.to_numpy()
            data["TF_bc_end"] = self.TF_bc_end.to_numpy()
            data["TF_bc_rate"] = self.TF_bc_rate.to_numpy()
            data["TF_bc_tstep"] = self.TF_bc_tstep.to_numpy()
            data["TS_bc_start"] = self.TS_bc_start.to_numpy()
            data["TS_bc_end"] = self.TS_bc_end.to_numpy()
            data["TS_bc_rate"] = self.TS_bc_rate.to_numpy()
            data["TS_bc_tstep"] = self.TS_bc_tstep.to_numpy()
            data["TF_bc_seg_times"] = self.TF_bc_seg_times.to_numpy()
            data["TF_bc_seg_temps"] = self.TF_bc_seg_temps.to_numpy()
            data["TF_bc_seg_count"] = self.TF_bc_seg_count.to_numpy()
            data["TS_bc_seg_times"] = self.TS_bc_seg_times.to_numpy()
            data["TS_bc_seg_temps"] = self.TS_bc_seg_temps.to_numpy()
            data["TS_bc_seg_count"] = self.TS_bc_seg_count.to_numpy()

        if self.chemistry:
            data["chemistry_field_delay"] = self.chemistry_field_delay.to_numpy()
            nf = 0
            nfix = 0
            for sp_idx, name in enumerate(self.specieName):
                if self.sp_FIX[sp_idx]:
                    data[f"specie_{name}_S"] = self.sp_FIX_S[nfix].to_numpy()
                    data[f"specie_{name}_dS"] = self.sp_FIX_dS[nfix].to_numpy()
                    nfix += 1
                else:
                    data[f"specie_{name}_S"] = self.sp_S[nf].to_numpy()
                    data[f"specie_{name}_dS"] = self.sp_dS[nf].to_numpy()
                    g_np = np.stack([self.sp_g_comp[nf][k].to_numpy() for k in range(5)], axis=-1)
                    for k in range(5):
                        data[f"specie_{name}_g_{k}"] = g_np[:, :, k]
                    if self.streaming_model in (STREAMING_MODEL.AB, STREAMING_MODEL.AA):
                        Gs_np = np.stack([self.sp_G_comp[nf][k].to_numpy() for k in range(5)], axis=-1)
                        for k in range(5):
                            data[f"specie_{name}_G_{k}"] = Gs_np[:, :, k]
                    nf += 1

        # porous media (always allocated in LBM_ax)
        data["coefDarcy"] = self.coefDarcy.to_numpy()
        data["coefForchheimer"] = self.coefForchheimer.to_numpy()
        # Drag LANE, not just the coefficients: the porous drag's one-step map is
        # decided by three flags + the model id, and restoring only the fields would
        # resume a darcy-high run on the default (reflecting) lane.
        data["poro_model"] = np.array([int(self.poro_model)], dtype=np.int8)
        data["drag_lane"] = np.array(
            [int(self._drag_seed_compensation),
             int(self._drag_exact_expint),
             int(self._axis_drag_physical)],
            dtype=np.int8,
        )
        # Thermal expansion is a TIME DERIVATIVE: the previous-step temperature is
        # solver state, and seeding it only at tLattice == 0 would read the whole
        # temperature as one step's DT. Exported only when armed.
        if self._pyro_expansion and self._pyro_T_prev is not None:
            data["pyro_T_prev"] = self._pyro_T_prev.to_numpy()
        # Projection STATE (which demand kernel, whether the expansion term and the
        # Darcy-capacity throttle were on) is exported whenever either is armed; a
        # restart on another convention would continue a demand field computed on
        # a different book. 2-slot archives read the missing slot as OFF.
        if self._pyro_projection or self._pyro_expansion:
            data["pyro_projection_state"] = np.array(
                [1 if self._pyro_projection else 0,
                 1 if self._pyro_expansion else 0,
                 1 if self._pyro_projection_mobility else 0], dtype=np.int8)
            # The demand and the under-relaxation decide WHICH operator ran, so they
            # belong to the same book as the flags above (separate keys, so the legacy
            # 2-slot / 3-slot handling is unchanged). NOT dtype=object: the reader uses
            # np.load(allow_pickle=False), so an object array makes every projection-
            # armed checkpoint fail to import. The WORD is stored, not an int code.
            data["pyro_projection_demand"] = np.array([str(self._pyro_projection_demand)])
            data["pyro_projection_alpha"] = np.array(
                [float(self._pyro_projection_alpha)], dtype=np.float32)

        # atomic write: a crash mid-write must not corrupt the latest checkpoint.
        atomic_savez(path, **data)
        return path

    def import_checkpoint(self, path, config, logger):
        """Restore solver state from a ``.npz`` checkpoint file.

        Symmetric with export_checkpoint: every ti.field is written back via
        ``from_numpy``; ``config`` is accepted for API compatibility.

        Compatibility is verified BEFORE any field write: format / scalar-mode /
        drag-lane markers and core-field shapes raise a readable ValueError instead of a
        deep Taichi assertion.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        ckpt = np.load(path)
        logger.info(f"Restoring from checkpoint: {os.path.basename(path)}")

        validate_ckpt_shapes(
            ckpt,
            {
                "rho": self.rho.shape,
                "solid": self.solid.shape,
                # Vector.field(3): .shape 不含分量维度，to_numpy() 末尾多一列
                "v": tuple(self.v.shape) + (3,),
            },
            path,
        )

        # Section loaders keep the original key order exactly.
        self._ckpt_load_metadata(ckpt)
        self._ckpt_load_flow(ckpt)
        self._ckpt_load_bc_state(ckpt)
        if self.temperature:
            self._ckpt_load_temperature(ckpt)
        if self.chemistry:
            self._ckpt_load_chemistry(ckpt)
        self._ckpt_load_poro(ckpt)
        # Restored after the poro block so a pre- 2026-11-21 archive without the key can fall
        # back to the density that block just restored (see the export-site comment).
        if getattr(self, "rhos_ref", None) is not None:
            if "rhos_ref" in ckpt:
                self.rhos_ref.from_numpy(np.ascontiguousarray(ckpt["rhos_ref"], dtype=np.float32))
            else:
                self.rhos_ref.from_numpy(np.ascontiguousarray(self.rhos.to_numpy(), dtype=np.float32))
                logger.warning(
                    "  checkpoint has no 'rhos_ref' (pre- 2026-11-21 archive): freezing the "
                    "apparent solid density at the value this checkpoint restored. thermalDiff: "
                    "derived will under-conduct slightly; re-run from t=0 for an exact book."
                )

        ckpt.close()
        logger.info(f"Checkpoint restored at t(LU)={self.tLattice}")

    @staticmethod
    def find_latest_checkpoint(checkpoint_dir):
        """Latest readable checkpoint in ``checkpoint_dir`` (step-number order,
        skipping files truncated by a mid-write crash).
        """
        return find_latest_checkpoint(checkpoint_dir)

    def _ckpt_load_metadata(self, ckpt):
        """Restore tLattice / even_step / t from the checkpoint archive."""
        self.tLattice = int(ckpt["tLattice"][0])
        if "ckpt_format" in ckpt and str(ckpt["ckpt_format"]) != "LBM_ax":
            raise ValueError(
                f"Checkpoint was written by {str(ckpt['ckpt_format'])}, "
                f"but this solver is LBM_ax: {getattr(self, 'name', '')}"
            )
        expected_aa = self.streaming_model == STREAMING_MODEL.AA
        stored_aa = bool(ckpt["aa_layout"][0]) if "aa_layout" in ckpt else bool(ckpt["single_buffer_aa"][0]) if "single_buffer_aa" in ckpt else False
        if stored_aa != expected_aa:
            raise ValueError("checkpoint AA layout does not match solver streaming format")
        if "scalar_stream_mode" in ckpt:
            stored_mode = int(ckpt["scalar_stream_mode"][0])
            if stored_mode != 20:
                raise ValueError(
                    f"Checkpoint scalarStreamMode {stored_mode} was written by "
                    "a retired scalar stream mode; the stream-mode zoo was "
                    "removed and the axis scalar population layout differs — "
                    "a faithful restart is impossible. Re-run the case with "
                    "the current code instead."
                )
        if "flow_format" in ckpt:
            # 0 = pre-tag archive (accept), 1 = strict (G = r*f), 2 = plain (f): a
            # stored 2 cannot be reinterpreted under the same field names.
            stored_fmt = int(ckpt["flow_format"][0])
            current_fmt = 1 if self.strict_flow else 0
            if stored_fmt == 2:
                raise ValueError(
                    "This checkpoint was written by the plain-f Zhou (2008) "
                    "format, which was removed . Its populations "
                    "carry the plain-f meaning under the same field names, so "
                    "they cannot be reinterpreted as strict (G = r*f) — the "
                    "restart would silently change every population. Re-run the "
                    "case with the strict format."
                )
            if stored_fmt == 1 and current_fmt != 1:
                raise ValueError(
                    "Checkpoint flow format is strict (G = r*f) but this "
                    "solver is SLBM (no stored populations): the formats are "
                    "not interchangeable. Re-run the case with the matching "
                    "basic.streaming."
                )
        self.even_step.from_numpy(ckpt["even_step"])
        self._even_step_host = bool(int(self.even_step[None]))
        if "scalar_even" in ckpt:
            self._scalar_even.from_numpy(ckpt["scalar_even"])
        self.t.from_numpy(ckpt["t"])
        self._t_host = float(self.t[None])
        if self.chemistry:
            if "chem_subcycle_interval" in ckpt:
                self.chem_subcycle_interval.from_numpy(ckpt["chem_subcycle_interval"])
                self._chem_subcycle_host = max(1, int(self.chem_subcycle_interval[None]))
            if "chem_step_counter" in ckpt:
                self._chem_step_counter.from_numpy(ckpt["chem_step_counter"])
                self._chem_counter_host = int(self._chem_step_counter[None])
            if "chem_active" in ckpt:
                self._chem_active.from_numpy(ckpt["chem_active"])
                self._chem_active_host = int(self._chem_active[None])
            if "chem_source_active" in ckpt:
                self._chem_source_active.from_numpy(ckpt["chem_source_active"])

    def _ckpt_load_flow(self, ckpt):
        """Restore core flow fields and the D2Q9 volumetric distribution."""
        self.rho.from_numpy(ckpt["rho"])
        self.drho.from_numpy(ckpt["drho"])
        self.solid.from_numpy(ckpt["solid"])
        self.v.from_numpy(ckpt["v"])
        if "v_raw" in ckpt:
            self.v_raw.from_numpy(ckpt["v_raw"])
        else:
            self.v_raw.from_numpy(ckpt["v"])
        if self._single_buffer_aa and "guo2009_aa_wall_post" in ckpt:
            self._aa_wall_post.from_numpy(ckpt["guo2009_aa_wall_post"])
        self._ckpt_restore_stacked(ckpt, "G_", self.G_comp, 9)
        if self.streaming_model in (STREAMING_MODEL.AB, STREAMING_MODEL.AA) and not self._single_buffer_aa:
            self._ckpt_restore_stacked(ckpt, "G_buffer_", self.G_buffer, 9)

    def _ckpt_load_bc_state(self, ckpt):
        """Restore thermal BC values and delays."""
        self.bc_TF_val.from_numpy(ckpt["bc_TF_val"])
        self.bc_TS_val.from_numpy(ckpt["bc_TS_val"])
        self.TF_delay.from_numpy(ckpt["TF_delay"])
        self.TS_delay.from_numpy(ckpt["TS_delay"])

    def _ckpt_load_temperature(self, ckpt):
        """Restore TF/TS scalar fields, ramp schedules and exchange fields."""
        for tag, S, dS, g_comp, G_comp in (
            ("TF", self.TF_S, self.TF_dS, self.TF_g_comp, self.TF_G_comp),
            ("TS", self.TS_S, self.TS_dS, self.TS_g_comp, self.TS_G_comp),
        ):
            S.from_numpy(ckpt[f"{tag}_S"])
            dS.from_numpy(ckpt[f"{tag}_dS"])
            self._ckpt_restore_component_list(ckpt, f"{tag}_g_", g_comp, 5)
            if self.streaming_model == STREAMING_MODEL.AB:
                self._ckpt_restore_component_list(ckpt, f"{tag}_G_", G_comp, 5)
        self.rhos.from_numpy(ckpt["rhos"])
        self.TS_exchangeCoef.from_numpy(ckpt["TS_exchangeCoef"])
        self.TS_exchangeSurface.from_numpy(ckpt["TS_exchangeSurface"])
        self.TS_emissivity.from_numpy(ckpt["TS_emissivity"])
        self.TS_Tambient.from_numpy(ckpt["TS_Tambient"])
        self.TS_radiation_surface.from_numpy(ckpt["TS_radiation_surface"])
        # Optional key: old checkpoints lack it and the arm is off there.
        if getattr(self, "_fluid_radiation_active", False) and (
            "TS_fluid_radiation_surface" in ckpt
        ):
            self.TS_fluid_radiation_surface.from_numpy(
                ckpt["TS_fluid_radiation_surface"]
            )
        self.TF_bc_start.from_numpy(ckpt["TF_bc_start"])
        self.TF_bc_end.from_numpy(ckpt["TF_bc_end"])
        self.TF_bc_rate.from_numpy(ckpt["TF_bc_rate"])
        self.TF_bc_tstep.from_numpy(ckpt["TF_bc_tstep"])
        self.TS_bc_start.from_numpy(ckpt["TS_bc_start"])
        self.TS_bc_end.from_numpy(ckpt["TS_bc_end"])
        self.TS_bc_rate.from_numpy(ckpt["TS_bc_rate"])
        self.TS_bc_tstep.from_numpy(ckpt["TS_bc_tstep"])
        self.TF_bc_seg_times.from_numpy(ckpt["TF_bc_seg_times"])
        self.TF_bc_seg_temps.from_numpy(ckpt["TF_bc_seg_temps"])
        self.TF_bc_seg_count.from_numpy(ckpt["TF_bc_seg_count"])
        self.TS_bc_seg_times.from_numpy(ckpt["TS_bc_seg_times"])
        self.TS_bc_seg_temps.from_numpy(ckpt["TS_bc_seg_temps"])
        self.TS_bc_seg_count.from_numpy(ckpt["TS_bc_seg_count"])

    def _ckpt_load_chemistry(self, ckpt):
        """Restore species scalar fields and distributions."""
        self.chemistry_field_delay.from_numpy(ckpt["chemistry_field_delay"])
        self._chem_delay_host = float(self.chemistry_field_delay[None])
        nf = 0
        nfix = 0
        for sp_idx, name in enumerate(self.specieName):
            if self.sp_FIX[sp_idx]:
                self.sp_FIX_S[nfix].from_numpy(ckpt[f"specie_{name}_S"])
                self.sp_FIX_dS[nfix].from_numpy(ckpt[f"specie_{name}_dS"])
                nfix += 1
            else:
                self.sp_S[nf].from_numpy(ckpt[f"specie_{name}_S"])
                self.sp_dS[nf].from_numpy(ckpt[f"specie_{name}_dS"])
                self._ckpt_restore_component_list(
                    ckpt, f"specie_{name}_g_", self.sp_g_comp[nf], 5
                )
                if self.streaming_model in (STREAMING_MODEL.AB, STREAMING_MODEL.AA):
                    self._ckpt_restore_component_list(
                        ckpt, f"specie_{name}_G_", self.sp_G_comp[nf], 5
                    )
                nf += 1

    def _ckpt_load_poro(self, ckpt):
        """Restore porous-media coefficients AND the drag lane.

        The lane (model id + the three drag flags) is physics: ``darcy-high`` maps by
        exp(-beta) instead of the default Pade, so a checkpoint carrying only the
        coefficient fields would resume a high-Darcy run on the default lane. Conflict
        policy (mirrors 3D): a disagreeing lane raises, because the kernels are compiled
        from these values. Archives without the marker get the checkpoint's word plus a
        warning.
        """
        self.coefDarcy.from_numpy(ckpt["coefDarcy"])
        self.coefForchheimer.from_numpy(ckpt["coefForchheimer"])

        # Projection STATE (see export_checkpoint), validated BEFORE any restore and
        # ABOVE the poro_model early return, which would otherwise skip it.
        ck_proj = ckpt["pyro_projection_state"] if "pyro_projection_state" in ckpt else None
        if ck_proj is not None:
            if bool(ck_proj[0]) != bool(self._pyro_projection):
                raise ValueError(
                    f"checkpoint pyroVolumeProjection={bool(ck_proj[0])!r} vs configured "
                    f"{bool(self._pyro_projection)!r}: the demand kernel either runs or "
                    "does not, so a restart must not change it")
            if bool(ck_proj[1]) != bool(self._pyro_expansion):
                raise ValueError(
                    f"checkpoint pyroVolumeExpansion={bool(ck_proj[1])!r} vs configured "
                    f"{bool(self._pyro_expansion)!r}: the projection demand is compiled "
                    "from this flag and cannot switch mid-run")
            # Slot 2 (mobility) only exists in newer archives; a 2-slot archive was by
            # definition UNthrottled.
            ck_mob = bool(ck_proj[2]) if ck_proj.shape[0] > 2 else False
            if ck_mob != bool(self._pyro_projection_mobility):
                raise ValueError(
                    f"checkpoint pyroVolumeProjectionMobility={ck_mob!r} vs configured "
                    f"{bool(self._pyro_projection_mobility)!r}: the capacity factor is "
                    "applied while the demand is written, so the archived demand field "
                    "was computed on the other convention and continuing would mix them")
            # The demand and the gain are validated INSIDE this branch: the scope is
            # "does the archive know about the projection", not "is it armed".
            if self._pyro_projection:
                import logging
                _log = logging.getLogger(__name__)
                # No such key before, so an archive without it ran the default alpha = 1.
                if "pyro_projection_alpha" in ckpt:
                    archived_a = float(np.asarray(ckpt["pyro_projection_alpha"]).ravel()[0])
                    if abs(archived_a - float(self._pyro_projection_alpha)) > 1e-6:
                        raise ValueError(
                            f"checkpoint pyroVolumeProjectionRelaxation={archived_a:g} vs "
                            f"configured {float(self._pyro_projection_alpha):g}: the archived "
                            "displacement was under-relaxed by a different factor, so "
                            "continuing would apply a correction of a different size to the "
                            "same demand")
                elif float(self._pyro_projection_alpha) != 1.0:
                    _log.warning(
                        "checkpoint predates pyroVolumeProjectionRelaxation, so it ran the "
                        "full correction (alpha = 1.0); this restart under-relaxes it to %g. "
                        "The displacement applied from here on differs from the one that "
                        "produced the archived state.",
                        float(self._pyro_projection_alpha))
                # The demand is NOT derivable from an archive that lacks it: defaulting it
                # would make the checkpoint claim a match it never saw. Say so by name.
                if "pyro_projection_demand" in ckpt:
                    archived = str(np.asarray(ckpt["pyro_projection_demand"]).ravel()[0])
                    if archived != str(self._pyro_projection_demand):
                        raise ValueError(
                            f"checkpoint pyroVolumeProjectionDemand={archived!r} vs configured "
                            f"{self._pyro_projection_demand!r}: the two demands are solved by "
                            "different operators (cylindrical face book vs Cartesian index "
                            "book), so the archived demand field cannot be continued by the "
                            "other one")
                else:
                    _log.warning(
                        "checkpoint carries pyro_projection_state but no "
                        "pyroVolumeProjectionDemand, so the archive cannot say which operator "
                        "wrote its demand field; this restart runs demand=%r. Continuing an "
                        "archive produced by the OTHER demand mixes the cylindrical face book "
                        "with the Cartesian index book.",
                        str(self._pyro_projection_demand))
        elif self._pyro_projection or self._pyro_expansion:
            import logging
            logging.getLogger(__name__).warning(
                "pre- ax checkpoint: no pyro_projection_state marker, but this run "
                "arms the volume-source projection. The archive cannot say which demand or "
                "throttle it was written under, so the flags above were accepted as declared."
            )
        if self._pyro_expansion:
            if "pyro_T_prev" not in ckpt:
                raise ValueError(
                    "this run has basic.pyroVolumeExpansion armed, so it needs the "
                    "previous-step temperature to restart; the checkpoint carries none "
                    "(it predates the field, or the exporting run had the knob off). "
                    "Restarting anyway would read the whole temperature as one step's DT "
                    "and put the velocity straight on the limiter."
                )
            self._pyro_T_prev.from_numpy(ckpt["pyro_T_prev"])

        if "poro_model" not in ckpt:
            import logging
            logging.getLogger(__name__).warning(
                "pre- ax checkpoint: no drag-lane marker (poro_model / "
                "drag_lane); restoring the default lane. Fine for archives "
                "written before darcy-high existed on ax (it raised there), but "
                "such an archive cannot be a darcy-high run."
            )
            return
        ck_model = int(ckpt["poro_model"][0])
        ck_flags = ckpt["drag_lane"]
        ck_lane = (bool(ck_flags[0]), bool(ck_flags[1]), bool(ck_flags[2]))
        cfg_lane = (bool(self._drag_seed_compensation),
                    bool(self._drag_exact_expint),
                    bool(self._axis_drag_physical))
        if ck_model != int(self.poro_model) or ck_lane != cfg_lane:
            raise ValueError(
                f"Checkpoint drag lane (porousModel={PORO_MODEL(ck_model).name}, "
                f"seed={ck_lane[0]}, expint={ck_lane[1]}, axisPhysical={ck_lane[2]}) "
                f"conflicts with the configured one "
                f"(porousModel={PORO_MODEL(int(self.poro_model)).name}, "
                f"seed={cfg_lane[0]}, expint={cfg_lane[1]}, "
                f"axisPhysical={cfg_lane[2]}): the porous drag's one-step map is "
                "compiled from these values and cannot be silently switched — "
                "restart with the original porousMedia.model / drag-lane "
                "configuration."
            )
        self._drag_seed_compensation = ck_lane[0]
        self._drag_exact_expint = ck_lane[1]
        self._axis_drag_physical = ck_lane[2]

    @staticmethod
    def _ckpt_restore_component_list(ckpt, prefix, field_list, count):
        """Restore ``count`` per-direction arrays f'{prefix}{k}' into a list of fields.

        Counterpart of SharedIOMixin._ckpt_restore_stacked for the ax scalar
        distributions, which are stored as Python lists of component fields (TF_g_comp,
        sp_G_comp, ...) rather than one stacked field.
        """
        keys = [f"{prefix}{k}" for k in range(count)]
        if not all(k in ckpt for k in keys):
            return False
        for k in range(count):
            field_list[k].from_numpy(ckpt[f"{prefix}{k}"])
        return True

    def check_python(self):
        """Scan core fields for NaN/Inf/abnormal values (debug mode).

        Reports the first offending location for rho / velocity / temperature rather than
        dumping a VTK crash snapshot. Runs every 100 steps to avoid stalling the pipeline
        with frequent device -> host copies.
        """
        if self.tLattice % 100 != 0:
            return
        step = self.tLattice

        rho_np = self.rho.to_numpy()
        bad = np.isnan(rho_np) | np.isinf(rho_np)
        if np.any(bad):
            idx = np.argwhere(bad)[0]
            print(
                f"[NANCHECK step={step}] RHO: NaN/Inf at ({idx[0]},{idx[1]}) "
                f"v={rho_np[tuple(idx)]:.4e}"
            )
        if np.max(rho_np) > 100 or np.min(rho_np) < 0:
            print(f"[NANCHECK step={step}] RHO: range [{np.min(rho_np):.3f}, {np.max(rho_np):.3f}]")

        v_np = self.v.to_numpy()
        bad = np.isnan(v_np) | np.isinf(v_np)
        if np.any(bad):
            idx = np.argwhere(bad)[0]
            print(
                f"[NANCHECK step={step}] V: NaN/Inf at ({idx[0]},{idx[1]}) "
                f"comp={idx[2]} v={v_np[tuple(idx)]:.4e}"
            )
        v_mag = np.sqrt(np.sum(v_np**2, axis=2))
        if np.max(v_mag) > 10:
            idx = np.argwhere(v_mag == np.max(v_mag))[0]
            print(f"[NANCHECK step={step}] V: max speed {np.max(v_mag):.4f} LU at ({idx[0]},{idx[1]})")

        if self.temperature:
            TF_np = self.TF.get_physical_value(self.TF_S.to_numpy())
            bad = np.isnan(TF_np) | np.isinf(TF_np)
            if np.any(bad):
                idx = np.argwhere(bad)[0]
                print(
                    f"[NANCHECK step={step}] TF: NaN/Inf at ({idx[0]},{idx[1]}) "
                    f"T={TF_np[tuple(idx)]:.4e}K"
                )
            if np.max(TF_np) > 5000 or np.min(TF_np) < 0:
                print(f"[NANCHECK step={step}] TF: range [{np.min(TF_np):.1f}, {np.max(TF_np):.1f}] K")

            TS_np = self.TS.get_physical_value(self.TS_S.to_numpy())
            bad = np.isnan(TS_np) | np.isinf(TS_np)
            if np.any(bad):
                idx = np.argwhere(bad)[0]
                print(
                    f"[NANCHECK step={step}] TS: NaN/Inf at ({idx[0]},{idx[1]}) "
                    f"T={TS_np[tuple(idx)]:.4e}K"
                )
            if np.max(TS_np) > 5000 or np.min(TS_np) < 0:
                print(f"[NANCHECK step={step}] TS: range [{np.min(TS_np):.1f}, {np.max(TS_np):.1f}] K")
