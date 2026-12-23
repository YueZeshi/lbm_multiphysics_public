"""LBM2D D2Q5 scalar transport module.

Role:
    ScalarField: the D2Q5 scalar-field object (storage, normalisation,
    per-field BC state, diffusivity-model resolution). A base class for
    temperature and species objects -- not a step module.
Callers:
    _thermal.py and _chemical.py subclass it; _bchandler_scalar.py supplies
    its boundary formulas; common/_scalar_base.py carries the shared mixin.

Field object only: MRT rates, tau/diffusivity, geq5, from-S seeding
(default_init, init_g_from_S), and the per-face BC entry points
(boundary_condition_scalar and its _aa twin), whose formulas are delegated to
_bchandler_scalar.py.
"""

import warnings

import numpy as np
import taichi as ti

from ..common._scalar_base import ScalarBaseField
from ..common._snode import snode as _snode
from ..util.constant import TAU_SCALAR_MIN
from ..util.flag import BC, BC_FLOW, DIFF_MODEL, STREAMING_MODEL, THERMAL_DIFF_MODEL
from . import _bchandler_scalar as bchandler
from . import _collision as collision


@ti.data_oriented
class ScalarField(ScalarBaseField):
    """
    D2Q5 scalar field distribution function (Scalar DF: D2Q5)
    """

    def __init__(self, name, lb2d, FIX=False):
        """Initialize D2Q5 scalar field with distribution functions and BC storage."""
        self.name = name
        self.nx, self.ny, self.nz = lb2d.nx, lb2d.ny, lb2d.nz
        self.LBM = lb2d
        self.fix = FIX
        self.n_face = 4  # D2Q5: left, right, down, up
        self.is_temperature = False  # True for TF/TS (S=Σg), False for species (S=Σg/ρ)
        self._D_phys = 0.0  # physical diffusion coeff (m²/s), MUST be set by subclasses
        # S/dS 挂 LBM2D 的 3D _cell_root（与宏量场共享块激活）
        self.S = ti.field(float)
        self.dS = ti.field(float)
        self.LBM._cell_root.place(self.S, self.dS)
        self.v_ref = (
            0.0  # Python constant (not ti.field — Taichi resolves parent class fields incorrectly)
        )
        self.v_scale = 1.0  # Python constant; matching LBM3D pattern (_scalarField.py)
        self.thermo_model = 0  # 0=CONSTANT, 1=POLYNOMIAL, 2=NASA7, 3=FUNC
        self.capa = 100.0  # Used for CONSTANT
        self.cm_poly = [0.0] * 5  # Used for POLYNOMIAL
        self.Trange = [0.0, 0.0, 0.0]
        self.NASAcoef = [[0.0] * 7, [0.0] * 7]
        self.capacity_func = None  # Used for FUNC: externally injected @ti.func function
        self.enthalpy = 100.0  # J/kg
        if ti.static(not self.fix):
            # ⚑ g/g_comp (collision + AA), G/G_comp (AB buffer): one set each.
            self.g = ti.Vector.field(5, float, shape=(self.nx, self.ny, self.nz))
            # SOA layout for scalar field — 2D 树（D2Q5 g_comp 用 2D 索引）
            self.g_comp = [ti.field(float) for _ in range(5)]
            _snode(ti.ij, lb2d.sparse_grid, lb2d._sparse_blk, self.nx, self.ny).place(
                *self.g_comp
            )
            if ti.static(lb2d.streaming_model == STREAMING_MODEL.AB):
                self.G = ti.Vector.field(
                    5, float, shape=(self.nx, self.ny, self.nz)
                )  # AB streaming buffer
                self.G_comp = [ti.field(float) for _ in range(5)]
                _snode(ti.ij, lb2d.sparse_grid, lb2d._sparse_blk, self.nx, self.ny).place(
                    *self.G_comp
                )
            self.BC = [BC.periodic] * 4
            self.flux_BC = ti.field(float, shape=(4))
            self.s_BC = ti.field(float, shape=(4))
            for i in range(4):
                self.flux_BC[i] = 0.0
                self.s_BC[i] = 0.0
        self.s_mrt_q5 = ti.field(float, shape=(5))

    def _init_mrt_rates(self):
        """Initialize per-field MRT rates from the field's own diffusion coefficient.

        s[1], s[2] (flux moments) = ω = 1/τ, matching BGK scalar relaxation; τ is
        floored at TAU_SCALAR_MIN here and in tau(), so ω ≤ OMEGA_SCALAR_MAX by
        construction and no kernel-side clamp is needed. s[3], s[4] (ghost
        moments) = 1.0 for critical damping.
        """
        # Warn only for TF/TS with zero D; species/FIX get D later or are conserved.
        if self._D_phys <= 0 and self.is_temperature and not self.fix:
            warnings.warn(
                f"ScalarField '{self.name}': _D_phys={self._D_phys} not set. "
                "Call set_*_thermal_diff() / set_specie_diff() before simulation.",
                RuntimeWarning,
            )
        if self._D_phys <= 0:
            omega = 0.0  # no relaxation (conserved field)
        else:
            D_lu = self._D_phys * self.LBM.dt / self.LBM.dx**2
            # τ floored at TAU_SCALAR_MIN (ω ≤ OMEGA_SCALAR_MAX by construction).
            tau = max(3.0 * D_lu + 0.5, TAU_SCALAR_MIN)
            omega = 1.0 / tau
            d_floor = (TAU_SCALAR_MIN - 0.5) / 3.0
            if D_lu < d_floor:
                # Warn when the floor raises D_eff, naming values derived from the
                # constants (a diagnostic quoting a stale constant is worse than none).
                warnings.warn(
                    f"ScalarField '{self.name}': D_lu={D_lu:.6g} < {d_floor:.6g} — "
                    f"diffusion floor at ω={omega:.5f} "
                    f"(TAU_SCALAR_MIN={TAU_SCALAR_MIN:.6g}) raises the effective "
                    "diffusivity; below it the field cannot be resolved on this grid.",
                    RuntimeWarning,
                )
        arr = np.array([0.0, omega, omega, 1.0, 1.0], dtype=np.float32)
        # Scalar TRT: ghost (even-moment) rates from Λ = (1/ω⁺−1/2)(1/ω⁻−1/2)
        # instead of arbitrary 1.0 critical damping — kills the leading
        # k-dependent dispersion of the BGK scalar. Λ=1/4 = diffusion isotropy.
        lam = getattr(self.LBM, "_scalar_trt_lambda", None)
        if lam is not None and omega > 0.0:
            tau_plus = 1.0 / omega
            omega_minus = 1.0 / (0.5 + lam / (tau_plus - 0.5))
            arr[3] = omega_minus
            arr[4] = omega_minus
        self.s_mrt_q5.from_numpy(arr)

    @property
    def _mrt_local_flux_rate(self) -> bool:
        """Should ``mrt_collide_D2Q5`` relax the flux moments with this cell's own
        ``1/tau`` instead of the pre-baked ``s_mrt_q5[1..2]``?

        The bake is one number from ``_D_phys`` at call time, so it is only right
        for a CONSTANT diffusivity: CONSTANT, and FIX species (which carry no
        ``diff_model``), → False; every other model → True. Read as a property,
        never stored — the Schmidt / derived-thermal setters never re-bake, so a
        snapshot would go stale on exactly the legs that need the local rate.
        """
        tdm = getattr(self, "thermal_diff_model", None)
        if tdm is not None and tdm != THERMAL_DIFF_MODEL.CONSTANT:
            return True
        dm = getattr(self, "diff_model", None)
        return dm is not None and dm != DIFF_MODEL.CONSTANT

    @ti.kernel
    def default_init(self):
        """Reset scalar field, distribution functions, and BC arrays to zero."""
        for i in range(4):
            if ti.static(not self.fix):
                self.flux_BC[i] = 0.0
                self.s_BC[i] = 0.0
        for i in ti.grouped(self.S):
            self.S[i] = 0.0
            if ti.static(not self.fix):
                for k in ti.static(range(5)):
                    self.g[i][k] = 0.0
            if ti.static(hasattr(self, "G")):
                for k in ti.static(range(5)):
                    self.G[i][k] = 0.0

    @ti.func
    def tau(self, i):
        """Compute D2Q5 relaxation time from the local diffusion coefficient.

        Floored at TAU_SCALAR_MIN (ω ≤ OMEGA_SCALAR_MAX by construction) so no
        consumer ever sees the τ=0.5 → ω=2.0 exact-critical path (f32 NaN
        source); D below the floor keeps the same effective ω the old
        in-kernel clamp used to produce."""
        return ti.max(
            3.0 * self.diff_coefficient(i) + 0.5,
            TAU_SCALAR_MIN,
        )  # D2Q5: D=cs²·(τ-0.5), cs²=Σw·e_x²=1/3, τ=D/(1/3)+0.5=3D+0.5

    @ti.func
    def diff_coefficient(self, i):
        """Return base diffusion coefficient in lattice units (overridden by subclasses)."""
        # Lattice units: D_phys * dt / dx². Subclasses override; if this base
        # implementation runs with _D_phys = 0, _init_mrt_rates() asserts early.
        return self._D_phys * self.LBM.dt / self.LBM.dx**2

    @ti.func
    def geq5(self, k, S, x, y, z):
        """Compute D2Q5 equilibrium distribution for scalar field."""
        u = self.LBM.v[x, y, z]
        return collision.geq5(k, S, u, self.LBM.w5, self.LBM.e5)

    @ti.kernel
    def init_g_from_S(self):
        """Initialize g_comp from the current S field using this field's own
        equilibrium convention.

        Call after setting S so g_comp matches it — prevents transient mass drift
        in AA mode.  ``self.geq5`` is the same entry the transport kernels use, so
        the seeded moment matches the recovery: species carry rho*S (or R*S in the
        porous form), temperature carries S.  Using the bare ``collision.geq5``
        here seeded species with sum(g)=S while transport recovered S=sum(g)/rho.
        """
        for i in ti.grouped(self.S):
            if ti.static(not self.fix):
                s = self.S[i]
                for k in ti.static(range(5)):
                    value = self.geq5(k, s, i[0], i[1], i[2])
                    self.g_comp[k][i[0], i[1]] = value
                    if ti.static(self.LBM.streaming_model == STREAMING_MODEL.AB):
                        self.G_comp[k][i[0], i[1]] = value
                        self.g[i][k] = value
                        self.G[i][k] = value

    @ti.func
    def boundary_condition_scalar(self, face: ti.template(), x, y, z):
        """AB scalar BC — compile-time face dispatch (face is ti.template(), so
        self.BC[face] resolves at compile time). Periodic faces are skipped — the
        field wraps naturally via streaming."""
        if ti.static(self.LBM.species_diffusion_form in ("mass_fraction",
                                                         "mass_fraction_porous")
                     and not self.is_temperature):
            # Dedicated post-flow kernel reads an immutable current-time snapshot.
            pass
        elif ti.static(self.BC[face] == BC.periodic):
            pass
        else:
            # Convective scalar outlet unimplemented → zeroGradient fallback.
            bcz = ti.static(self.BC[face] == BC.zeroGradient
                            or self.BC[face] == BC.convective)
            bchandler.apply_NEE_scalar_face_AB(
                face,
                x,
                y,
                z,
                self.S,
                self.g_comp,
                self.G_comp,
                self.dS,
                self.s_BC,
                ti.static(self.BC[face] == BC.fixedValue),
                bcz,
                ti.static(self.BC[face] == BC.noSlip),
                ti.static(self.LBM.bc[face] == BC_FLOW.wall),
                ti.static(self.is_temperature),
                ti.static(self.is_solid_temperature),
                self.LBM.e5,
                self.LBM.w5,
                self.LBM.v,
                self.LBM.rho,
            )

    @ti.func
    def boundary_condition_scalar_aa(self, face: ti.template(), x, y, z):
        """AA scalar BC — compile-time face dispatch.
        Consolidated from 4 per-face functions (boundary_condition_scalar_AA_0..3).
        face is ti.template() so self.BC[face] and ti.static() resolve at compile time.
        Periodic faces are skipped."""
        if ti.static(self.BC[face] == BC.periodic):
            pass
        else:
            # Convective scalar outlet unimplemented → zeroGradient fallback.
            bcz = ti.static(self.BC[face] == BC.zeroGradient
                            or self.BC[face] == BC.convective)
            bchandler.apply_NEE_scalar_AA_face(
                face,
                x,
                y,
                z,
                self.S,
                self.g_comp,
                self.s_BC,
                ti.static(self.BC[face] == BC.fixedValue),
                bcz,
                ti.static(self.BC[face] == BC.noSlip),
                self.LBM.even_step[None],
                self.LBM.e5,
                self.LBM.w5,
                self.LBM.v,
                ti.static(self.is_temperature),
                self.LBM.rho,
                self.LBM.LR,
            )
