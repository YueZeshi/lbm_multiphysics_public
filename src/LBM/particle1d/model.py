"""Role: 1D spherical intra-particle pyrolysis model (offline reference, ``P0``).

Callers: ``LBM.particle1d.Particle1D`` / ``BatchedParticle1D``;
``scripts/experiments/particle1d_park_sweep.py``; tests under ``tests/particle1d``.

The model is the reference implementation that the online DPM thermal model (``P1``)
is validated against.  It is deliberately small and readable:

* one temperature per radial cell (lumped solid and trapped gas, no gas pressure
  equation), radial coordinate ``xi = r / R`` fixed at ``R`` (``shrinkage="none"``);
* implicit backward-Euler radial conduction with one of two surface closures
  (``Particle1DConfig.surface_mode``): ``robin`` = fluid film + grey-gas radiation with
  Picard iteration on the surface temperature, ``flux`` = prescribed inward surface heat
  flux (a pure Neumann face, no half-cell resistance);
* mass-based Arrhenius kinetics from :class:`~LBM.particle1d.kinetics.KineticsScheme`,
  integrated analytically per substep (the same closed form the solver uses);
* a conservative energy ledger.  ``U = cp * sum_i rho_i * T`` (``J/m3``) is advanced
  as ``U1 = U0 - heat - cp * T0 * volatiles_out`` where ``heat = deltaH * consumed``
  (positive = endothermic, matching ``Reaction.deltaH`` in the solver), so that
  ``U_final - U_initial = chemical + surface - outflow`` holds to round-off.

Example
-------
>>> cfg = Particle1DConfig(n_cells=32)                      # doctest: +SKIP
>>> particle = Particle1D(cfg, scheme, radius_m=0.0127)     # doctest: +SKIP
>>> particle.step(0.5, T_gas_K=688.0, h_W_m2K=300.0)        # doctest: +SKIP
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from LBM.util.constant import SIGMA

from .kinetics import T_MAX_K, T_MIN_K, KineticsScheme


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


#: Supported surface closures: ``robin`` (fluid film + grey-gas radiation) and
#: ``flux`` (prescribed inward heat flux, used by registry case ``V1.6``).
_SURFACE_MODES = ("robin", "flux")


@dataclass(frozen=True)
class RadialGrid:
    """Cell-centred spherical mesh; ``r_face_m[0] == 0`` and ``r_face_m[-1] == R``."""

    radius_m: float
    r_face_m: np.ndarray
    r_center_m: np.ndarray
    volume_m3: np.ndarray
    face_area_m2: np.ndarray


def radial_grid(radius_m: float, n_cells: int) -> RadialGrid:
    """Uniform (in ``r``) spherical mesh with exact shell volumes and face areas."""
    radius = float(radius_m)
    n = int(n_cells)
    _require(np.isfinite(radius) and radius > 0.0, f"radius_m must be positive, got {radius!r}")
    _require(n >= 3, f"n_cells must be >= 3, got {n!r}")
    faces = np.linspace(0.0, radius, n + 1)
    centers = 0.5 * (faces[:-1] + faces[1:])
    volumes = (4.0 / 3.0) * np.pi * (faces[1:] ** 3 - faces[:-1] ** 3)
    areas = 4.0 * np.pi * faces**2
    return RadialGrid(
        radius_m=radius,
        r_face_m=faces,
        r_center_m=centers,
        volume_m3=volumes,
        face_area_m2=areas,
    )


@dataclass(frozen=True)
class Particle1DConfig:
    """Material and discretization settings of one particle (SI units).

    ``surface_mode`` selects the boundary closure: ``"robin"`` (default; film
    coefficient plus grey-gas radiation) or ``"flux"`` (prescribed inward flux passed to
    :meth:`BatchedParticle1D.step` as ``q_surface_W_m2``).  Any other value raises.
    """

    k_s_W_mK: float = 0.15
    cp_s_J_kgK: float = 1500.0
    rho_s_kg_m3: float = 630.0
    porosity: float = 0.4
    T_init_K: float = 305.0
    emissivity: float = 0.7
    n_cells: int = 32
    shrinkage: str = "none"
    max_substeps: int = 20
    surface_mode: str = "robin"

    def __post_init__(self) -> None:
        _require(np.isfinite(self.k_s_W_mK) and self.k_s_W_mK > 0.0, "k_s_W_mK must be > 0")
        _require(np.isfinite(self.cp_s_J_kgK) and self.cp_s_J_kgK > 0.0, "cp_s_J_kgK must be > 0")
        _require(
            np.isfinite(self.rho_s_kg_m3) and self.rho_s_kg_m3 >= 0.0,
            "rho_s_kg_m3 must be >= 0",
        )
        _require(0.0 <= self.porosity < 1.0, "porosity must be in [0, 1)")
        _require(
            T_MIN_K <= self.T_init_K <= T_MAX_K,
            f"T_init_K={self.T_init_K} outside [{T_MIN_K}, {T_MAX_K}] K",
        )
        _require(0.0 <= self.emissivity <= 1.0, "emissivity must be in [0, 1]")
        _require(int(self.n_cells) == self.n_cells and self.n_cells >= 3, "n_cells must be >= 3")
        if self.shrinkage != "none":
            raise NotImplementedError(
                f"shrinkage={self.shrinkage!r} is not implemented in P0; use 'none'"
            )
        _require(int(self.max_substeps) >= 1, "max_substeps must be >= 1")
        if self.surface_mode not in _SURFACE_MODES:
            raise ValueError(
                f"surface_mode={self.surface_mode!r} is not supported; "
                f"use one of {sorted(_SURFACE_MODES)}"
            )


@dataclass
class Particle1DState:
    """Snapshot returned by :meth:`Particle1D.state` (``P=1``) or its batched twin.

    ``T_K`` and ``rho_i_kg_m3`` are ``(n_cells,)`` for one particle and
    ``(P, n_cells)`` / ``(P, n_solid, n_cells)`` for a batch.  ``conversion`` is
    ``1 - m_solid / m_solid_initial``.  ``q_surface_W`` is positive when the particle
    releases heat to the gas (single-particle convention).
    """

    T_K: np.ndarray
    rho_i_kg_m3: np.ndarray
    radius_m: np.ndarray | float
    mass_kg: np.ndarray | float
    conversion: np.ndarray | float
    T_surface_K: np.ndarray | float
    q_surface_W: np.ndarray | float
    m_volatiles_kg: np.ndarray


def _thomas_solve(
    lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    """Batched (``P x n``) Thomas solve; the operator is a symmetric M-matrix."""
    n = diag.shape[-1]
    c = np.empty_like(diag)
    d = np.empty_like(rhs)
    c[:, 0] = upper[:, 0] / diag[:, 0]
    d[:, 0] = rhs[:, 0] / diag[:, 0]
    for i in range(1, n):
        denom = diag[:, i] - lower[:, i - 1] * c[:, i - 1]
        if np.any(np.abs(denom) < 1.0e-300):
            raise RuntimeError("singular tridiagonal system in particle1d conduction")
        if i < n - 1:
            c[:, i] = upper[:, i] / denom
        d[:, i] = (rhs[:, i] - lower[:, i - 1] * d[:, i - 1]) / denom
    x = np.empty_like(rhs)
    x[:, -1] = d[:, -1]
    for i in range(n - 2, -1, -1):
        x[:, i] = d[:, i] - c[:, i] * x[:, i + 1]
    return x


class BatchedParticle1D:
    """``P`` independent spherical particles sharing one kinetics scheme.

    The reaction substep is vectorized over ``P x n_cells``; the conduction solve is a
    batched Thomas solve, so ``P=1`` is a special case of the same arithmetic.
    """

    def __init__(
        self,
        config: Particle1DConfig,
        scheme: KineticsScheme,
        radius_m: np.ndarray | list[float] | float,
        initial_composition: Mapping[str, float] | None = None,
    ) -> None:
        self.config = config
        self.scheme = scheme
        radius = np.atleast_1d(np.asarray(radius_m, dtype=float)).reshape(-1)
        _require(radius.size >= 1, "radius_m must contain at least one particle")
        _require(
            bool(np.all(np.isfinite(radius))) and bool(np.all(radius > 0.0)),
            "radius_m must be finite and positive",
        )
        self._radius = radius
        self._n_cells = int(config.n_cells)
        self._dxi = 1.0 / self._n_cells
        self._cp = float(config.cp_s_J_kgK)
        self._k = float(config.k_s_W_mK)
        self._eps = float(config.emissivity)
        n_parcel = radius.size
        faces = np.linspace(0.0, 1.0, self._n_cells + 1)[None, :] * radius[:, None]
        self._area = 4.0 * np.pi * faces**2
        self._vol = (4.0 / 3.0) * np.pi * (faces[:, 1:] ** 3 - faces[:, :-1] ** 3)
        n_solid = scheme.n_solid
        composition = (
            {scheme.solid_names[0]: config.rho_s_kg_m3}
            if initial_composition is None
            else dict(initial_composition)
        )
        rho = np.zeros((n_parcel, n_solid, self._n_cells))
        for name, value in composition.items():
            if name not in scheme.solid_names:
                raise ValueError(
                    f"initial_composition species {name!r} is not a solid of the scheme "
                    f"{list(scheme.solid_names)}"
                )
            density = float(value)
            if not np.isfinite(density) or density < 0.0:
                raise ValueError(f"initial_composition[{name!r}] must be >= 0, got {value!r}")
            rho[:, scheme.solid_names.index(name), :] = density
        if np.any(rho.sum(axis=1) <= 0.0):
            raise ValueError("initial_composition leaves at least one particle with zero mass")
        self.rho = rho
        self.T = np.full((n_parcel, self._n_cells), float(config.T_init_K))
        self.T_surface = np.full(n_parcel, float(config.T_init_K))
        self.m_vol = np.zeros((n_parcel, scheme.n_fluid))
        self.Q_surf = np.zeros(n_parcel)
        self.Q_chem = np.zeros(n_parcel)
        self.E_out = np.zeros(n_parcel)
        self._q_last = np.zeros(n_parcel)
        self._m0 = self._solid_mass()
        self._rho_scale = float(np.max(self.rho)) if self.rho.size else 1.0

    # ------------------------------------------------------------------ public
    def step(
        self,
        dt_s: float,
        T_gas_K: np.ndarray | float | None = None,
        h_W_m2K: np.ndarray | float | None = None,
        T_wall_K: np.ndarray | float | None = None,
        *,
        q_surface_W_m2: np.ndarray | float | None = None,
    ) -> None:
        """Advance every particle by ``dt_s`` seconds.

        ``robin`` mode (default) takes ``T_gas_K`` and ``h_W_m2K`` and defaults
        ``T_wall_K`` to ``T_gas_K`` (radiation to the gas temperature).  ``flux`` mode
        takes a prescribed inward surface flux ``q_surface_W_m2`` and rejects the film
        arguments so that a forgotten boundary condition cannot be silently reused.
        """
        dt = float(dt_s)
        _require(np.isfinite(dt) and dt > 0.0, f"dt_s must be finite and positive, got {dt_s!r}")
        n_parcel = self._radius.size
        gas: np.ndarray | None
        h: np.ndarray | None
        wall: np.ndarray | None
        flux: np.ndarray | None
        if self.config.surface_mode == "flux":
            if q_surface_W_m2 is None:
                raise ValueError("surface_mode='flux' requires q_surface_W_m2")
            if T_gas_K is not None or h_W_m2K is not None or T_wall_K is not None:
                raise ValueError(
                    "surface_mode='flux' does not use T_gas_K/h_W_m2K/T_wall_K; "
                    "pass them only in 'robin' mode"
                )
            flux = np.broadcast_to(np.asarray(q_surface_W_m2, dtype=float), (n_parcel,))
            if not np.all(np.isfinite(flux)):
                raise ValueError("q_surface_W_m2 must be finite")
            gas = h = wall = None
        else:
            if T_gas_K is None or h_W_m2K is None:
                raise ValueError("surface_mode='robin' requires T_gas_K and h_W_m2K")
            if q_surface_W_m2 is not None:
                raise ValueError("q_surface_W_m2 is only valid with surface_mode='flux'")
            gas = np.broadcast_to(np.asarray(T_gas_K, dtype=float), (n_parcel,))
            h = np.broadcast_to(np.asarray(h_W_m2K, dtype=float), (n_parcel,))
            wall = gas if T_wall_K is None else np.broadcast_to(
                np.asarray(T_wall_K, dtype=float), (n_parcel,)
            )
            for label, array in (("T_gas_K", gas), ("h_W_m2K", h), ("T_wall_K", wall)):
                if not np.all(np.isfinite(array)):
                    raise ValueError(f"{label} must be finite")
            if np.any(h < 0.0):
                raise ValueError("h_W_m2K must be >= 0")
            if np.any(gas <= 0.0) or np.any(wall <= 0.0):
                raise ValueError("gas and wall temperatures must be positive (K)")
            flux = None
        n_sub = self._substeps(dt)
        dt_sub = dt / n_sub
        for _ in range(n_sub):
            self._reaction_substep(dt_sub)
        capacity = self._cp * self.rho.sum(axis=1)
        if np.any(capacity <= 0.0):
            raise RuntimeError("particle lost all solid mass; conduction has no capacity")
        if self.config.surface_mode == "flux":
            assert flux is not None
            self._conduct(dt, capacity, None, None, None, flux)
        else:
            assert gas is not None and h is not None and wall is not None
            self._conduct(dt, capacity, gas, h, wall, None)

    def state(self) -> Particle1DState:
        return Particle1DState(
            T_K=self.T.copy(),
            rho_i_kg_m3=self.rho.copy(),
            radius_m=self._radius.copy(),
            mass_kg=self._solid_mass(),
            conversion=1.0 - self._solid_mass() / self._m0,
            T_surface_K=self.T_surface.copy(),
            q_surface_W=self._q_last.copy(),
            m_volatiles_kg=self.m_vol.copy(),
        )

    def energy_ledger(self) -> dict[str, np.ndarray]:
        """Book-keeping of the conservative energy form, per particle.

        ``internal_energy`` is ``cp * sum_i rho_i * T`` times cell volume (J).
        The exact identity is ``U - U0 = Q_chem + Q_surf - H_out``.
        """
        return {
            "internal_energy_J": self._cp * (self.rho * self.T * self._vol[:, None, :]).sum(axis=(1, 2)),
            "chemical_energy_J": self.Q_chem.copy(),
            "surface_heat_J": self.Q_surf.copy(),
            "outflow_enthalpy_J": self.E_out.copy(),
            "solid_mass_kg": self._solid_mass(),
            "volatile_mass_kg": self.m_vol.sum(axis=1),
            "initial_mass_kg": self._m0.copy(),
        }

    # ----------------------------------------------------------------- private
    def _solid_mass(self) -> np.ndarray:
        return (self.rho * self._vol[:, None, :]).sum(axis=(1, 2))

    def _substeps(self, dt: float) -> int:
        if self.scheme.n_reactions == 0:
            return 1
        rates = self.scheme.rate_constants(np.asarray([float(np.max(self.T))]))
        k_max = float(np.max(rates))
        if k_max <= 0.0:
            return 1
        wanted = int(np.ceil(dt * k_max / 0.25))
        return max(1, min(wanted, int(self.config.max_substeps)))

    def _reaction_substep(self, dt_sub: float) -> None:
        rho0 = self.rho
        T0 = self.T
        n_parcel, n_solid, n_cell = rho0.shape
        n_fluid = self.scheme.n_fluid
        flat_rho = np.ascontiguousarray(rho0.transpose(1, 0, 2)).reshape(n_solid, -1)
        drho_flat, dvol_flat, heat_flat = self.scheme.advance(flat_rho, T0.reshape(-1), dt_sub)
        drho = drho_flat.reshape(n_solid, n_parcel, n_cell).transpose(1, 0, 2)
        dvol = dvol_flat.reshape(n_fluid, n_parcel, n_cell).transpose(1, 0, 2)
        heat = heat_flat.reshape(n_parcel, n_cell)
        rho1 = rho0 + drho
        if np.any(rho1 < -1.0e-10 * self._rho_scale):
            raise RuntimeError(
                "kinetics drove a solid density negative beyond round-off; "
                "reduce dt or check the reaction set"
            )
        rho1 = np.maximum(rho1, 0.0)
        out = dvol.sum(axis=1)
        u0 = self._cp * (rho0 * T0).sum(axis=1)
        u1 = u0 - heat - self._cp * T0 * out
        capacity = self._cp * rho1.sum(axis=1)
        self.T = u1 / capacity
        self.rho = rho1
        self.E_out += np.sum(self._cp * T0 * out * self._vol, axis=1)
        self.m_vol += (dvol * self._vol[:, None, :]).sum(axis=2)
        self.Q_chem += -np.sum(heat * self._vol, axis=1)

    def _conduct(
        self,
        dt: float,
        cap_vol: np.ndarray,
        T_gas: np.ndarray | None,
        h_coef: np.ndarray | None,
        T_wall: np.ndarray | None,
        q_flux: np.ndarray | None = None,
    ) -> None:
        n_parcel, n_cell = self.T.shape
        area = self._area
        cap = cap_vol * self._vol
        g_int = self._k * area[:, 1:-1] / (self._radius[:, None] * self._dxi)
        lower = -g_int
        upper = -g_int
        diag = cap / dt
        diag[:, :-1] += g_int
        diag[:, 1:] += g_int
        rhs_base = cap / dt * self.T
        g_wall = self._k * area[:, -1] / (0.5 * self._radius * self._dxi)
        if q_flux is not None:
            # Prescribed inward flux: a pure Neumann face, no half-cell resistance.
            q_in = q_flux * area[:, -1]
            rhs = rhs_base.copy()
            rhs[:, -1] += q_in
            T_new = _thomas_solve(lower, diag, upper, rhs)
        else:
            assert T_gas is not None and h_coef is not None and T_wall is not None
            h_area = h_coef * area[:, -1]
            denom = 1.0 + h_area / g_wall
            diag[:, -1] += h_area / denom
            T_s = self.T[:, -1].copy()
            q_in = np.zeros(n_parcel)
            T_new = self.T
            converged = False
            for _ in range(100):
                q_rad = self._eps * SIGMA * area[:, -1] * (T_wall**4 - T_s**4)
                rhs = rhs_base.copy()
                rhs[:, -1] += (h_area * T_gas + q_rad) / denom
                T_new = _thomas_solve(lower, diag, upper, rhs)
                q_in = (h_area * (T_gas - T_new[:, -1]) + q_rad) / denom
                T_s_new = T_new[:, -1] + q_in / g_wall
                delta = float(np.max(np.abs(T_s_new - T_s)))
                T_s = T_s_new
                if delta <= 1.0e-9:
                    converged = True
                    break
            if not converged:
                raise RuntimeError("radiative surface iteration did not converge in 100 sweeps")
        self.T = T_new
        self.T_surface = T_new[:, -1] + q_in / g_wall
        self.Q_surf += q_in * dt
        self._q_last = -q_in


class Particle1D:
    """Single-particle facade over :class:`BatchedParticle1D` (``P=1``)."""

    def __init__(
        self,
        config: Particle1DConfig,
        scheme: KineticsScheme,
        radius_m: float,
        initial_composition: Mapping[str, float] | None = None,
    ) -> None:
        self.config = config
        self.scheme = scheme
        self._batch = BatchedParticle1D(config, scheme, [float(radius_m)], initial_composition)

    def step(
        self,
        dt_s: float,
        T_gas_K: float | None = None,
        h_W_m2K: float | None = None,
        T_wall_K: float | None = None,
        *,
        q_surface_W_m2: float | None = None,
    ) -> None:
        self._batch.step(
            dt_s,
            T_gas_K,
            h_W_m2K,
            T_wall_K,
            q_surface_W_m2=q_surface_W_m2,
        )

    def state(self) -> Particle1DState:
        batched = self._batch.state()
        return Particle1DState(
            T_K=batched.T_K[0],
            rho_i_kg_m3=batched.rho_i_kg_m3[0],
            radius_m=float(np.asarray(batched.radius_m)[0]),
            mass_kg=float(np.asarray(batched.mass_kg)[0]),
            conversion=float(np.asarray(batched.conversion)[0]),
            T_surface_K=float(np.asarray(batched.T_surface_K)[0]),
            q_surface_W=float(np.asarray(batched.q_surface_W)[0]),
            m_volatiles_kg=batched.m_volatiles_kg[0],
        )

    def energy_ledger(self) -> dict[str, Any]:
        led = self._batch.energy_ledger()
        out: dict[str, Any] = {}
        for key, value in led.items():
            array = np.asarray(value)
            out[key] = float(array[0]) if array.ndim == 1 else array[0]
        return out
