"""LBM3D D3Q7 scalar transport module.

Role:
    ScalarField: the D3Q7 scalar-field object (storage, normalisation,
    per-field BC state, diffusivity-model resolution). Base class for the
    temperature and species objects -- not a step module.
Callers:
    _thermal.py / _chemical.py subclass it; _bchandler_scalar.py supplies its
    boundary formulas; common/_scalar_base.py carries the shared mixin.
"""

import warnings

import numpy as np
import taichi as ti

from ..common._eq import equilibrium_cs4
from ..common._scalar_base import ScalarBaseField
from ..util.constant import OMEGA_BGK_MAX, TAU_MIN
from ..util.flag import BC, STREAMING_MODEL
from . import _bchandler_scalar as bchandler


@ti.data_oriented
class ScalarField(ScalarBaseField):
    """D3Q7 scalar field."""

    def __init__(self, name, lb3d, FIX=False):
        self.name = name
        self.nx, self.ny, self.nz = lb3d.nx, lb3d.ny, lb3d.nz
        self.LBM = lb3d
        self.fix = FIX
        self.is_temperature = False  # temperature fields set True in _thermal.py
        # Solid-temperature semantics for the adiabatic branch: those faces keep raw_S + dS instead
        # of snapping to the neighbour. TS pins True; species registration pins False.
        self.is_solid_temperature = False
        self._D_phys = 0.0  # physical diffusion coeff, MUST be set by subclasses
        self.n_face = 6  # face order: left, right, down, up, forward, back
        # S/raw_S/dS 挂 LBM3D 的 _cell_root（与宏量场共享块激活）
        self.S = ti.field(float)
        self.raw_S = ti.field(float)  # raw (un-normalized) concentration
        self.dS = ti.field(float)
        self.LBM._cell_root.place(self.S, self.raw_S, self.dS)
        self.v_ref = 0.0
        self.v_scale = 1.0
        if not self.fix:
            self.g = ti.Vector.field(7, float, shape=(self.nx, self.ny, self.nz))
            # SOA layout for scalar field — 一次 place(*list) 挂 _cell_root
            self.g_comp = [ti.field(float) for _ in range(7)]
            self.LBM._cell_root.place(*self.g_comp)
            # AB post-collision buffer (conditional — saves memory for AA)
            if ti.static(self.LBM.streaming_model == STREAMING_MODEL.AB):
                self.G = ti.Vector.field(7, float, shape=(self.nx, self.ny, self.nz))
                self.G_comp = [ti.field(float) for _ in range(7)]
                self.LBM._cell_root.place(*self.G_comp)
            else:
                # AA/SLBM still need G_comp for macro recovery
                self.G = ti.Vector.field(7, float, shape=(self.nx, self.ny, self.nz))
                self.G_comp = [ti.field(float) for _ in range(7)]
                self.LBM._cell_root.place(*self.G_comp)
            self.BC = [BC.periodic] * 6
            self.flux_BC = ti.field(float, shape=(6))
            self.s_BC = ti.field(float, shape=(6))
            for i in range(6):
                self.flux_BC[i] = 0.0
                self.s_BC[i] = 0.0
        # Per-field MRT relaxation rates (D3Q7 scalar)
        self.s_mrt_q7 = ti.field(ti.f64, shape=(7))

    def _init_mrt_rates(self):
        """Per-field MRT rates from this field's own D_lu.

        s[1..3] = omega = 1/tau capped at OMEGA_BGK_MAX; s[4..6] = 1.0 (critical damping).
        D3Q7: tau = 4*D_lu + 0.5 (cs^2 = 1/4), floored at TAU_MIN.
        """
        # Same two diagnostics 2D emits (src/LBM/LBM2D/_scalarField.py:132-156): a field
        # with no diffusivity yet, and a diffusivity below the tau floor -- where the
        # floor silently raises D_eff and the field cannot be resolved on this grid.
        # 3D used to do neither, so a species 300x under the floor was over-diffused with
        # no log line (audit finding F5, docs/audit/heat_and_diffusion_audit_2026-11-15.md).
        if self._D_phys <= 0 and self.is_temperature and not self.fix:
            warnings.warn(
                f"ScalarField '{self.name}': _D_phys={self._D_phys} not set. "
                "Call set_*_thermal_diff() / set_specie_diff() before simulation.",
                RuntimeWarning,
            )
        D_lu = self._D_phys * self.LBM.dt / self.LBM.dx**2
        d_floor = (TAU_MIN - 0.5) / 4.0
        if 0.0 < D_lu < d_floor:
            warnings.warn(
                f"ScalarField '{self.name}': D_lu={D_lu:.6g} < {d_floor:.6g} — "
                f"diffusion floor at omega={OMEGA_BGK_MAX:.5f} (TAU_MIN={TAU_MIN:.6g}) "
                "raises the effective diffusivity; below it the field cannot be "
                "resolved on this grid.",
                RuntimeWarning,
            )
        tau = 4.0 * D_lu + 0.5
        tau = max(tau, TAU_MIN)
        omega = 1.0 / tau
        omega = min(omega, OMEGA_BGK_MAX)
        arr = np.array([0.0, omega, omega, omega, 1.0, 1.0, 1.0], dtype=np.float64)
        self.s_mrt_q7.from_numpy(arr)

    @ti.kernel
    def default_init(self):
        for i in range(6):
            self.flux_BC[i] = 0.0
            self.s_BC[i] = 0.0
        for i in ti.grouped(self.S):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            self.S[i] = 0.0
            if ti.static(not self.fix):
                for k in ti.static(range(7)):
                    self.g[i][k] = 0.0
            if ti.static(hasattr(self, "G")):
                for k in ti.static(range(7)):
                    self.G[i][k] = 0.0

    @ti.func
    def tau(self, i):
        return 4 * self.diff_coefficient(i) + 0.5

    @ti.func
    def diff_coefficient(self, i):
        """Return base diffusion coefficient in lattice units (overridden by subclasses)."""
        return 0.1

    @ti.func
    def geq7(self, k, S, x, y, z):
        """D3Q7 equilibrium; porous species mode advects with u = q/eps."""
        u = self.LBM.v[x, y, z]
        if ti.static(getattr(self.LBM, "_porous_species_mode_active", False)):
            u = self.LBM.porous_u[x, y, z]
        return equilibrium_cs4(k, S, u, self.LBM.w7, self.LBM.e7)

    @ti.kernel
    def init_g_from_S(self):
        """Seed g_comp from S; call after writing S or AA drifts mass transiently."""
        for i in ti.grouped(self.S):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if ti.static(not self.fix):
                s = self.S[i]
                u = self.LBM.v[i]
                if ti.static(getattr(self.LBM, "species_diffusion_form", "concentration") == "mass_fraction"
                             and not self.is_temperature):
                    # Plain mass_fraction: S=Y, the g inventory is C=rho*Y.
                    s = s * self.LBM.rho[i]
                for k in ti.static(range(7)):
                    self.g_comp[k][i] = equilibrium_cs4(k, s, u, self.LBM.w7, self.LBM.e7)

    @ti.func
    def boundary_condition_scalar(self, face: ti.template(), x, y, z):
        """AB scalar BC -- compile-time face dispatch for D3Q7.

        Periodic faces are skipped (streaming wraps). Both mass_fraction forms skip the in-step NEE
        stamp; a post-flow kernel rebuilds fixedValue faces.
        """
        if ti.static(getattr(self.LBM, "species_diffusion_form", "concentration")
                     in ("mass_fraction", "mass_fraction_porous")
                     and not self.is_temperature):
            pass
        elif ti.static(self.BC[face] == BC.periodic):
            pass
        else:
            # Convective scalar outlet is unimplemented -> zeroGradient fallback (pure advective outflow).
            bcz = ti.static(self.BC[face] == BC.zeroGradient
                            or self.BC[face] == BC.convective)
            bchandler.apply_NEE_scalar_face_AB(
                face,
                x,
                y,
                z,
                self.nx,
                self.ny,
                self.nz,
                self.S,
                self.g_comp,
                self.raw_S,
                self.s_BC,
                ti.static(self.BC[face] == BC.fixedValue),
                bcz,
                ti.static(self.BC[face] == BC.noSlip),
                ti.static(self.is_temperature),
                ti.static(self.is_solid_temperature),
                self.dS,
                self.LBM.e7,
                self.LBM.w7,
                self.LBM.v,
                self.LBM.rho,
            )

    @ti.func
    def boundary_condition_scalar_aa(self, face: ti.template(), x, y, z):
        """AA scalar BC -- compile-time face dispatch; periodic faces are skipped."""
        if ti.static(self.BC[face] == BC.periodic):
            pass
        else:
            # Convective scalar outlet is unimplemented -> zeroGradient fallback.
            bcz = ti.static(self.BC[face] == BC.zeroGradient
                            or self.BC[face] == BC.convective)
            bchandler.apply_NEE_scalar_AA_face(
                face,
                x,
                y,
                z,
                self.nx,
                self.ny,
                self.nz,
                self.S,
                self.g_comp,
                self.raw_S,
                self.s_BC,
                ti.static(self.BC[face] == BC.fixedValue),
                bcz,
                ti.static(self.BC[face] == BC.noSlip),
                self.LBM.even_step[None],
                self.LBM.e7,
                self.LBM.w7,
                self.LBM.v,
                ti.static(self.is_temperature),
                self.LBM.rho,
                self.LBM.LR,
            )
