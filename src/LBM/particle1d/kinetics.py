"""Role: Mass-based Arrhenius kinetics shared by the offline 1D particle model.

Callers: ``LBM.particle1d.model.Particle1D`` / ``BatchedParticle1D``; tests under
``tests/particle1d``; ``scripts/experiments/particle1d_park_sweep.py``.

The arithmetic mirrors ``src/LBM/common/_reaction_base.py`` on purpose: the same
``_analytical_consumed`` branches (Taylor below ``k*dt = 1e-3``, closed form above),
the same competition-group joint integral (``1 - exp(-K*dt)`` split by ``k_r/K``),
the same ``dS /= nu_first`` normalization for multi-reactant reactions, and the same
scarcity rescaling.  A particle owned by the P1 DPM thermal model must be able to use
one scheme for both the offline oracle and the online path, so the two rate formulas
have to agree term by term -- ``tests/particle1d/test_kinetics_consistency.py`` is the
readable closed form that pins this file.

The scheme is deliberately conservative: gas-phase-only reactions, elementary
reactions, ``lmh`` kinetics, ``fixDH: false`` and mole-based units are rejected with
a message that names the offending key (R16) instead of being silently approximated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from LBM.util.constant import R

T_MIN_K = 300.0
T_MAX_K = 4216.0
_MASS_UNITS = frozenset({"mass", "mass-based", "massbased", "kg"})
_GROUP_RATE_EPS = 1.0e-3


def parse_equation(
    equation: str,
) -> tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]]:
    """Parse ``"0.65 char + 0.35 syngas"`` sides into stoichiometric tuples."""
    if not isinstance(equation, str) or "=>" not in equation:
        raise ValueError(f"reaction equation {equation!r} is missing '=>'")
    lhs, rhs = equation.split("=>", 1)
    return _parse_side(lhs), _parse_side(rhs)


def _parse_side(text: str) -> tuple[tuple[str, float], ...]:
    terms: list[tuple[str, float]] = []
    for raw in text.split("+"):
        token = raw.strip()
        if not token:
            raise ValueError(f"empty term in equation side {text!r}")
        parts = token.split()
        if len(parts) == 1:
            coef, name = 1.0, parts[0]
        elif len(parts) == 2:
            try:
                coef = float(parts[0])
            except ValueError as exc:
                raise ValueError(f"non-numeric coefficient in {token!r}") from exc
            name = parts[1]
        else:
            raise ValueError(f"cannot parse stoichiometric term {token!r}")
        if not np.isfinite(coef) or coef <= 0.0:
            raise ValueError(f"coefficient in {token!r} must be finite and positive")
        if "=>" in name or "+" in name or not name:
            raise ValueError(f"unsupported species name {name!r}")
        terms.append((name, coef))
    if not terms:
        raise ValueError(f"empty side {text!r}")
    return tuple(terms)


@dataclass(frozen=True)
class SpeciesSpec:
    """One species of a ``chemicalProperties`` block."""

    name: str
    is_solid: bool
    molemass_g_mol: float


@dataclass(frozen=True)
class ReactionSpec:
    """One mass-based reaction, normalized to ``kg/m3`` sources."""

    name: str
    formula: str
    reactants: tuple[tuple[str, float], ...]
    products: tuple[tuple[str, float], ...]
    A: float
    Ea_J_mol: float
    b: float
    deltaH_J_kg: float
    t_min_K: float

    @property
    def first_reactant(self) -> str:
        return self.reactants[0][0]

    @property
    def nu_first(self) -> float:
        return self.reactants[0][1]

    @property
    def n_reactants(self) -> int:
        return len(self.reactants)


def _as_species(name: str, entry: Mapping[str, Any]) -> SpeciesSpec:
    if not isinstance(entry, Mapping):
        raise ValueError(f"species {name!r}: expected a mapping, got {type(entry).__name__}")
    kind = entry.get("type", entry.get("state"))
    if kind is None:
        raise ValueError(f"species {name!r}: missing 'type' (or 'state')")
    kind_text = str(kind).strip().lower()
    if kind_text not in {"solid", "fluid"}:
        raise ValueError(f"species {name!r}: unknown type {kind!r}; expected 'solid' or 'fluid'")
    molemass = float(entry.get("molemass", 100.0))
    if not np.isfinite(molemass) or molemass <= 0.0:
        raise ValueError(f"species {name!r}: molemass must be positive, got {molemass!r}")
    return SpeciesSpec(name=name, is_solid=(kind_text == "solid"), molemass_g_mol=molemass)


def _as_reaction(name: str, entry: Mapping[str, Any], species: Mapping[str, SpeciesSpec]) -> ReactionSpec:
    if not isinstance(entry, Mapping):
        raise ValueError(f"reaction {name!r}: expected a mapping, got {type(entry).__name__}")
    formula = entry.get("equation")
    if not isinstance(formula, str):
        raise ValueError(f"reaction {name!r}: missing string 'equation'")
    reactants, products = parse_equation(formula)
    for unit_key in ("unit", "kinetics"):
        if unit_key in entry:
            unit = str(entry[unit_key]).strip().lower()
            if unit not in _MASS_UNITS:
                raise ValueError(
                    f"reaction {name!r}: {unit_key} {entry[unit_key]!r} is not mass-based; "
                    f"particle1d only supports {sorted(_MASS_UNITS)}"
                )
    if bool(entry.get("elementary", False)):
        raise ValueError(f"reaction {name!r}: elementary kinetics are not supported by particle1d")
    lmh = entry.get("lmh")
    if lmh not in (None, False, 0):
        raise ValueError(f"reaction {name!r}: lmh kinetics are not supported by particle1d")
    if entry.get("fixDH") is False:
        raise ValueError(f"reaction {name!r}: fixDH=false is not supported by particle1d")
    rate = entry.get("rate-constant", entry)
    if not isinstance(rate, Mapping):
        raise ValueError(f"reaction {name!r}: 'rate-constant' must be a mapping")
    for key in ("A", "Ea"):
        if key not in rate:
            raise ValueError(f"reaction {name!r}: missing rate-constant key {key!r}")
    A = float(rate["A"])
    Ea = float(rate["Ea"])
    b = float(rate.get("b", 0.0))
    deltaH = float(entry.get("deltaH", 0.0))
    t_min = float(entry.get("Tmin", entry.get("tMin", 0.0)))
    for label, value in (("A", A), ("Ea", Ea), ("b", b), ("deltaH", deltaH), ("Tmin", t_min)):
        if not np.isfinite(value):
            raise ValueError(f"reaction {name!r}: {label} must be finite, got {value!r}")
    if A < 0.0 or Ea < 0.0:
        raise ValueError(f"reaction {name!r}: A and Ea must be >= 0 (A={A}, Ea={Ea})")
    unknown = [n for n, _ in (*reactants, *products) if n not in species]
    if unknown:
        raise ValueError(
            f"reaction {name!r}: species {unknown} are not declared in chemicalProperties"
        )
    if not species[reactants[0][0]].is_solid:
        raise ValueError(
            f"reaction {name!r}: first reactant {reactants[0][0]!r} must be a solid species; "
            "gas-phase-only reactions cannot run inside a particle"
        )
    for other, _ in reactants[1:]:
        if not species[other].is_solid:
            raise ValueError(
                f"reaction {name!r}: reactant {other!r} is a fluid; a particle reaction may "
                "only consume solid species"
            )
    if t_min < 0.0:
        raise ValueError(f"reaction {name!r}: Tmin must be >= 0, got {t_min}")
    return ReactionSpec(
        name=name,
        formula=formula,
        reactants=reactants,
        products=products,
        A=A,
        Ea_J_mol=Ea,
        b=b,
        deltaH_J_kg=deltaH,
        t_min_K=t_min,
    )


def _iter_reactions(raw: Any) -> tuple[tuple[str, Mapping[str, Any]], ...]:
    """Normalise ``chemicalProperties.reactions`` (mapping keyed by name or ordered list)."""
    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        return tuple((str(name), entry) for name, entry in raw.items())
    if isinstance(raw, (list, tuple)):
        out: list[tuple[str, Mapping[str, Any]]] = []
        for i, entry in enumerate(raw):
            if not isinstance(entry, Mapping):
                raise ValueError(f"chemicalProperties.reactions[{i}] must be a mapping")
            name = str(entry.get("name", f"reaction_{i}"))
            out.append((name, entry))
        return tuple(out)
    raise ValueError(
        "chemicalProperties.reactions must be a mapping keyed by name or an ordered list"
    )


class KineticsScheme:
    """Batch of mass-based reactions evaluated on ``(n_solid, n_cells)`` inventories.

    Inventories are *solid* densities in ``kg/m3`` of the particle volume (the same
    convention as the solver's ``S`` field).  Volatile products are returned as
    ``(n_fluid, n_cells)`` densities in ``kg/m3``; the caller integrates them with the
    cell volume and removes them from the solid.
    """

    def __init__(self, species: tuple[SpeciesSpec, ...] | list[SpeciesSpec],
                 reactions: tuple[ReactionSpec, ...] | list[ReactionSpec]) -> None:
        self._species_list = tuple(species)
        self._reaction_list = tuple(reactions)
        names = [s.name for s in self._species_list]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate species names in {names}")
        if not self._species_list:
            raise ValueError("chemicalProperties declares no species")
        self._solid_names = tuple(s.name for s in self._species_list if s.is_solid)
        self._fluid_names = tuple(s.name for s in self._species_list if not s.is_solid)
        if not self._solid_names:
            raise ValueError("chemicalProperties declares no solid species")
        by_name = {s.name: s for s in self._species_list}
        self._solid_index = {name: i for i, name in enumerate(self._solid_names)}
        self._fluid_index = {name: i for i, name in enumerate(self._fluid_names)}
        rxn_names = [r.name for r in self._reaction_list]
        if len(set(rxn_names)) != len(rxn_names):
            raise ValueError(f"duplicate reaction names in {rxn_names}")
        self._A = np.array([r.A for r in self._reaction_list], dtype=float)
        self._b = np.array([r.b for r in self._reaction_list], dtype=float)
        self._Ea = np.array([r.Ea_J_mol for r in self._reaction_list], dtype=float)
        self._tmin = np.array([r.t_min_K for r in self._reaction_list], dtype=float)
        self._deltaH = np.array([r.deltaH_J_kg for r in self._reaction_list], dtype=float)
        self._nu_solid = np.zeros((len(self._reaction_list), len(self._solid_names)))
        self._nu_fluid = np.zeros((len(self._reaction_list), len(self._fluid_names)))
        for i, rxn in enumerate(self._reaction_list):
            for name, coef in rxn.reactants:
                if by_name[name].is_solid:
                    self._nu_solid[i, self._solid_index[name]] -= coef
                else:
                    self._nu_fluid[i, self._fluid_index[name]] -= coef
            for name, coef in rxn.products:
                if by_name[name].is_solid:
                    self._nu_solid[i, self._solid_index[name]] += coef
                else:
                    self._nu_fluid[i, self._fluid_index[name]] += coef
        grouped: dict[str, list[int]] = {}
        for i, rxn in enumerate(self._reaction_list):
            grouped.setdefault(rxn.first_reactant, []).append(i)
        self._groups = tuple(
            (self._solid_index[first], tuple(idx)) for first, idx in grouped.items() if len(idx) >= 2
        )
        self._singletons = tuple(idx[0] for idx in grouped.values() if len(idx) == 1)

    @classmethod
    def from_chemical_properties(cls, chemical_properties: Mapping[str, Any]) -> KineticsScheme:
        """Build a scheme from a ``chemicalProperties`` mapping (config / YAML).

        ``reactions`` may be a mapping keyed by reaction name or the ordered list the
        YAML loader produces (each entry carries its own ``name``); an empty section is
        a valid inert material.
        """
        if not isinstance(chemical_properties, Mapping):
            raise ValueError("chemicalProperties must be a mapping")
        raw_species = chemical_properties.get("species")
        raw_reactions = chemical_properties.get("reactions", {})
        if not isinstance(raw_species, Mapping) or not raw_species:
            raise ValueError("chemicalProperties.species must be a non-empty mapping")
        species = tuple(_as_species(name, entry) for name, entry in raw_species.items())
        by_name = {s.name: s for s in species}
        reactions = tuple(
            _as_reaction(name, entry, by_name)
            for name, entry in _iter_reactions(raw_reactions)
        )
        return cls(species, reactions)

    @property
    def reactions(self) -> tuple[ReactionSpec, ...]:
        return self._reaction_list

    @property
    def solid_names(self) -> tuple[str, ...]:
        return self._solid_names

    @property
    def fluid_names(self) -> tuple[str, ...]:
        return self._fluid_names

    @property
    def n_solid(self) -> int:
        return len(self._solid_names)

    @property
    def n_fluid(self) -> int:
        return len(self._fluid_names)

    @property
    def n_reactions(self) -> int:
        return len(self._reaction_list)

    def rate_constants(self, T_K: np.ndarray) -> np.ndarray:
        """Arrhenius rates ``[1/s]`` of shape ``(n_reactions, ...T_K.shape)``."""
        T = np.asarray(T_K, dtype=float)
        T_flat = T.reshape(-1)
        if T_flat.size == 0:
            raise ValueError("rate_constants received an empty temperature array")
        if not np.all(np.isfinite(T_flat)):
            raise ValueError("rate_constants received non-finite temperatures")
        low = float(T_flat.min())
        high = float(T_flat.max())
        if low < T_MIN_K or high > T_MAX_K:
            raise ValueError(
                f"temperature {low:.3f}..{high:.3f} K is outside the Arrhenius domain "
                f"[{T_MIN_K}, {T_MAX_K}] K"
            )
        if self.n_reactions == 0:
            out = np.zeros((0,) + T.shape)
            return out
        A = self._A[:, None]
        b = self._b[:, None]
        Ea = self._Ea[:, None]
        rates = A * np.power(T_flat[None, :], b) * np.exp(-Ea / (R * T_flat[None, :]))
        rates = np.where(T_flat[None, :] > self._tmin[:, None], rates, 0.0)
        return rates.reshape((self.n_reactions,) + T.shape)

    def advance(
        self, rho_i_kg_m3: np.ndarray, T_K: np.ndarray, dt_s: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance solid inventories by one step.

        Returns ``(drho_solid, dvol_fluid, heat)`` where ``drho`` has the input shape
        ``(n_solid, n_cells)``, ``dvol`` is ``(n_fluid, n_cells)`` in ``kg/m3`` and
        ``heat`` is ``deltaH * consumed`` in ``J/m3`` (positive = endothermic).
        """
        rho = np.asarray(rho_i_kg_m3, dtype=float)
        T = np.asarray(T_K, dtype=float)
        if T.ndim != 1:
            raise ValueError("T_K must be one-dimensional (one value per cell)")
        if rho.shape != (self.n_solid, T.size):
            raise ValueError(
                f"rho_i_kg_m3 shape {rho.shape} does not match (n_solid={self.n_solid}, "
                f"n_cells={T.size})"
            )
        if not np.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError(f"dt_s must be finite and positive, got {dt_s!r}")
        if not np.all(np.isfinite(rho)) or np.any(rho < 0.0):
            raise ValueError("rho_i_kg_m3 must be finite and non-negative")
        n_cell = T.size
        rates = self.rate_constants(T)
        drho = np.zeros_like(rho)
        dvol = np.zeros((self.n_fluid, n_cell))
        heat = np.zeros(n_cell)
        for first, idxs in self._groups:
            k = rates[list(idxs)]
            k_sum = k.sum(axis=0)
            phi = rho[first]
            active = (k_sum > 0.0) & (phi > 0.0)
            if not np.any(active):
                continue
            k_dt = k_sum[active] * dt_s
            consumed_total = -phi[active] * np.expm1(-k_dt)
            for row, r_idx in enumerate(idxs):
                consumed = np.zeros(n_cell)
                consumed[active] = consumed_total * (k[row, active] / k_sum[active])
                self._add_reaction(r_idx, consumed, drho, dvol, heat)
        for r_idx in self._singletons:
            rxn = self._reaction_list[r_idx]
            k = rates[r_idx]
            first = self._solid_index[rxn.first_reactant]
            phi = rho[first]
            if rxn.n_reactants > 1:
                for name, nu in rxn.reactants[1:]:
                    k = k * np.power(rho[self._solid_index[name]], nu)
                if rxn.nu_first > 1.0:
                    k = k * np.power(phi, rxn.nu_first - 1.0)
            active = (k > 0.0) & (phi > 0.0)
            if not np.any(active):
                continue
            x = k[active] * dt_s
            consumed_active = np.where(
                x < _GROUP_RATE_EPS,
                phi[active] * x,
                -phi[active] * np.expm1(-x),
            )
            consumed = np.zeros(n_cell)
            consumed[active] = consumed_active
            self._add_reaction(r_idx, consumed, drho, dvol, heat)
        self._apply_scarcity(drho, dvol, heat, rho)
        return drho, dvol, heat

    def _add_reaction(
        self,
        r_idx: int,
        consumed: np.ndarray,
        drho: np.ndarray,
        dvol: np.ndarray,
        heat: np.ndarray,
    ) -> None:
        rxn = self._reaction_list[r_idx]
        species_rate = consumed / rxn.nu_first if rxn.n_reactants > 1 else consumed
        drho += self._nu_solid[r_idx][:, None] * species_rate[None, :]
        dvol += self._nu_fluid[r_idx][:, None] * species_rate[None, :]
        heat += self._deltaH[r_idx] * consumed

    def _apply_scarcity(
        self,
        drho: np.ndarray,
        dvol: np.ndarray,
        heat: np.ndarray,
        rho: np.ndarray,
    ) -> None:
        violating = np.any((drho < -rho) & (rho > 0.0), axis=0)
        for cell in np.nonzero(violating)[0]:
            for j in range(self.n_solid):
                if drho[j, cell] < 0.0 and rho[j, cell] > 0.0 and drho[j, cell] < -rho[j, cell]:
                    scale = -rho[j, cell] / drho[j, cell]
                    drho[:, cell] *= scale
                    dvol[:, cell] *= scale
                    heat[cell] *= scale
