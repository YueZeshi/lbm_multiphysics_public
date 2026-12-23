"""
LBM_ax._chemical — Axisymmetric chemical reactions.

Role:
    Axisymmetric chemistry: ReactionsAxial (species bookkeeping, Arrhenius kinetics, per-cell
    dS source terms for TF / TS / species) and the Reaction record. Owns how fast mass turns
    over, not how it travels -- transport is _step_sources.py, injection is _evolution.py.
Callers:
    __init__.py builds it as solver.reactions; AxialEvolution and AxialScalarSolver reach it
    through that handle.

FIX and non-FIX species live in SEPARATE lists (sp_FIX_S/sp_FIX_dS = the solid book, sp_S/sp_dS
= every fluid book). The split follows the DECLARED PHASE (`type: solid` -> FIX), not a name
list: the inert carrier N2 is NON-FIX. Never file N2 under FIX.
Rate law: k = A*T**b*exp(-Ea/(R*T)), evaluated directly per cell per reaction (no LUT);
b = 0 and Ea >= 0, so a cold cell underflows to zero rate. Analytical exponential integration:
consumed = S_first*(1 - exp(-k_raw*dt_eff)).
Taichi: ti.static(is_FIX) is not supported as a @ti.func param, so both branches are inlined;
a variable set inside a ti.static branch must be pre-declared; `return`/`break` inside a
non-static if is unsupported.
For LBM_ax, call s.reactions.add_reaction() directly (NOT s.add_reaction()).
"""


import taichi as ti

from ..common._reaction_base import Reaction as _SharedReaction
from ..common._reaction_base import Reactions as _SharedReactions
from ..util.constant import EPS, R
from ..util.flag import SPECIE_UNIT, THERMO_MODEL
from ._collision import solid_capacity_model
from ._step_sources import fluid_capacity

# Rates are evaluated directly (see ReactionsAxial.batch_arrhenius); the only
# chemical-validity constraint left is a declared Trange floor above 0 K,
# enforced at load time by LBM_ax/_io.py::_check_chemistry_T_domain.


# species concentration accessors (module level so both Reaction and
# ReactionsAxial share ONE definition). They take the FIELD as a
# ``ti.template()`` because ``ti.static`` cannot accept a runtime ``@ti.func``
# argument and the FIX/non-FIX list index is a compile-time Python int.


@ti.func
def _ax_conc_fix(s_field: ti.template(), i, j):
    """Absolute concentration of a FIX (solid) species: sp_FIX_S is a density."""
    return ti.static(s_field)[i, j]


@ti.func
def _ax_conc_nonfix(g_comp: ti.template(), r_field: ti.template(), i, j, lam):
    """Absolute concentration of a fluid species (kg/m3): lam * sum(sp_g_comp)/r_field.

    NOT the mass-fraction ``sp_S``: sp_S = phi/rho is a fraction of the LOCAL gas
    density and carries the fraction bookkeeping, so a consumer that wants the
    absolute concentration must not read it back. ``lam = rho_real / rho_lattice``
    (``_ax_conc_lam``): 1.0 unless a gas state is declared, else the rate laws run
    at the LATTICE density (about 1/3 of the real gas density at 736 K).
    """
    c = 0.0
    for q in ti.static(range(5)):
        c += ti.static(g_comp[q])[i, j]
    return c * (1.0 / ti.static(r_field)[i]) * lam


@ti.func
def _ax_conc_lam(lbm, i, j):
    """``rho_real / rho_lattice`` at a cell: the species-book -> kg/m3 factor.

    ``_rho_phys`` is the single real-density accessor, so this factor is exactly 1.0
    on every archived leg and is the EOS conversion the concentrations would miss.
    """
    lam = 1.0
    if ti.static(float(getattr(lbm, "_gas_p0", 0.0)) > 0.0):
        lam = lbm._rho_phys(i, j) / ti.max(lbm.rho[i, j], EPS)
    return lam


@ti.func
def _ax_mass_lam(lbm, i, j):
    """Book-only scale used to convert a physical mass source into phi = rho_lat*Y.

    On archived legs this is identical to ``_ax_conc_lam``.  With
    ``flowProperties.gasState.sourceDensity: fixed`` it returns the CONSTANT
    ``P0/(R*sourceTRef)`` already used by ``_flow.pyro_lattice_increment``, so the
    species and continuity books gain the same lattice source per unit physical
    mass and the global gas-mass ledger closes.  Kinetics keep calling
    ``_ax_conc_lam``: temperature still drives the real-density rate laws and the
    radiation/heat feedback, only the mass bookkeeping scale is frozen.
    """
    lam = 1.0
    if ti.static(float(getattr(lbm, "_gas_p0", 0.0)) > 0.0):
        if ti.static(lbm._p_source_density_fixed):
            lam = lbm._p_rho_g_ref
        else:
            lam = lbm._rho_phys(i, j) / ti.max(lbm.rho[i, j], EPS)
        if ti.static(getattr(lbm, "_p_species_source_book_flow", False)):
            # Match the flow injector's divisor exactly.  With sourceDensity:
            # local that is rho_phys(i,j); with fixed/reference the two books
            # already agree, so this arm is a no-op.
            if not ti.static(lbm._p_source_density_fixed):
                if ti.static(lbm._p_source_density_ref):
                    lam = lbm._rho_phys(i, j) / ti.max(lbm.rho[i, j], EPS)
                else:
                    lam = lbm._rho_phys(i, j)
    return lam


class Reaction(_SharedReaction):
    """ax reaction record = shared base + the axisymmetric FIX/non-FIX index map.

    Inheriting ``common._reaction_base.Reaction`` buys one formula parser, the
    ``active_species`` / ``first_reactant_idx`` / ``n_reactants`` surface, the
    multi-reactant RuntimeWarning (without which a gas-solid reaction degrades to
    first order with no warning) and ``elementary`` kinetics. What stays
    ax-specific: the FIX/non-FIX index split (two field lists, so every accessor
    needs a list index + an is_FIX flag), the absolute-concentration read, and the
    2-D ``(i, j)`` analytical integration.
    """

    def __init__(self, lb, formula, A, Ea, b, Tmin, deltaH, name, unit, fixDH,
                 kinetics_unit, priority, elementary=False):
        # Base: parse_formula -> global-index coefficient fields + active_species
        # + has_solid_reactant + first_reactant_idx + n_reactants (+ its warning).
        super().__init__(lb, formula, A, Ea, b, Tmin, deltaH, name, unit,
                         fixDH, kinetics_unit, priority,
                         elementary=elementary)
        # Filled by resolve_indices(): (list_idx, is_FIX, coef) tuples plus the
        # side-lists the elementary / non-fixDH branches read.
        self.reactants = []
        self.products = []
        self._glob_reactants = []
        self._glob_products = []
        self._is_first_reactant = ()
        # P-M8: set True by resolve_indices() when a reactant is the moisture species.
        self.is_moisture = False
        self._reactant_molemass = ()
        self._product_molemass = ()

    def resolve_indices(self):
        """Resolve species names to (list_idx, is_FIX) pairs.

        Builds self.reactants / self.products as [(idx, is_FIX, coef), ...] plus
        the side-lists the elementary branch needs. The NAME lists are rebuilt
        from the base's coefficient fields rather than parsed a second time.
        """
        fix_map, nonfix_map = {}, {}
        fix_c = 0; nonfix_c = 0
        # Global species index (specieName order) -> molemass (species_objs) and
        # enthalpy (species proxy) for the non-fixDH branch.
        for i, sp in enumerate(self.LBM.species_objs):
            if self.LBM.sp_FIX[i]:
                fix_map[sp.name] = fix_c
                fix_c += 1
            else:
                nonfix_map[sp.name] = nonfix_c
                nonfix_c += 1

        names_r, names_p = [], []
        for j in range(self.specieNum):
            cr = float(self.coefReactant[j])
            cp = float(self.coefProduct[j])
            if cr > 0.0:
                names_r.append((self.LBM.specieName[j], cr))
            if cp > 0.0:
                names_p.append((self.LBM.specieName[j], cp))

        resolved_r = []
        glob_r = []
        for name, coef in names_r:
            if name in fix_map:
                resolved_r.append((fix_map[name], True, coef))
            elif name in nonfix_map:
                resolved_r.append((nonfix_map[name], False, coef))
            # Enthalpy per unit consumed, pre-computed on the PYTHON side:
            # mass-based is already J/kg; mole-based (J/mol) is divided by molemass.
            g_idx = self.LBM.specieName.index(name)
            sp = self.LBM.species[g_idx]
            if getattr(sp, "unit", None) == SPECIE_UNIT.MASS:
                h_unit = float(sp.enthalpy)
            else:
                h_unit = float(sp.enthalpy) / max(float(sp.molemass), 1e-30)
            # NASA7 species evaluate enthalpy_mole(T_rxn) in the kernel;
            # CONSTANT/POLYNOMIAL keep the pre-baked h_unit.
            glob_r.append((g_idx, coef, h_unit,
                           getattr(sp, "thermo_model", None) == THERMO_MODEL.NASA7,
                           getattr(sp, "unit", None) == SPECIE_UNIT.MASS))
        self.reactants = resolved_r
        self._glob_reactants = glob_r
        # First-reactant flag + molemass, aligned with self.reactants so the
        # elementary fold can use ti.static indices instead of runtime compares.
        # first_reactant_idx is the base's lowest-global-index reactant (shared 2D/3D).
        self._is_first_reactant = tuple(
            (self.LBM.specieName.index(name) == self.first_reactant_idx)
            for name, _ in names_r)
        self._reactant_molemass = tuple(
            float(self.LBM.species[self.LBM.specieName.index(name)].molemass)
            for name, _ in names_r)

        resolved_p = []
        glob_p = []
        for name, coef in names_p:
            if name in fix_map:
                resolved_p.append((fix_map[name], True, coef))
            elif name in nonfix_map:
                resolved_p.append((nonfix_map[name], False, coef))
            g_idx = self.LBM.specieName.index(name)
            sp = self.LBM.species[g_idx]
            if getattr(sp, "unit", None) == SPECIE_UNIT.MASS:
                h_unit = float(sp.enthalpy)
            else:
                h_unit = float(sp.enthalpy) / max(float(sp.molemass), 1e-30)
            glob_p.append((g_idx, coef, h_unit,
                           getattr(sp, "thermo_model", None) == THERMO_MODEL.NASA7,
                           getattr(sp, "unit", None) == SPECIE_UNIT.MASS))
        self.products = resolved_p
        self._glob_products = glob_p
        self._product_molemass = tuple(
            float(self.LBM.species[g_idx].molemass) for (g_idx, _, _, _, _) in glob_p)
        # P-M8 hook: is this the drying reaction? Detected at build time from the PARSED
        # reactant names, so the kernel needs only a ti.static flag (no string compare).
        self.is_moisture = any(name == "moisture" for name, _ in names_r)

    @ti.func
    def reaction_rate_analytical(self, i, j, kr, dt_eff, T_ts, T_tf):
        """Compute dS for all species using analytical exponential integration.

        consumed = S_first_reactant * (1 - exp(-kr_eff * dt_eff)), with
        kr_eff = kr / S_first_reactant. T_ts / T_tf are the reaction-phase
        temperatures (same phase convention as batch_arrhenius: has_solid_reactant
        -> TS). Returns dS_fix, dS_nonfix, dH.
        """
        dS_fix = ti.Vector([0.0] * ti.static(len(self.LBM.sp_FIX_S)))
        dS_nonfix = ti.Vector([0.0] * ti.static(len(self.LBM.sp_S)))
        dH = 0.0  # hoisted for Taichi scope rules (used in both if/else branches)

        # rho_real / rho_lattice: phi book -> kg/m3; 1.0 unless a gas state is set.
        lam = _ax_conc_lam(self.LBM, i, j)

        # First reactant concentration, ABSOLUTE (kg/m3) for both FIX (sp_FIX_S is a density) and
        # non-FIX (sum g_comp / r). The caller's kr_eff uses the same absolute concentrations, so
        # kr_first = kr_eff / S_first cancels the first reactant exactly and consumed / dS stay in
        # absolute mass units. ONLY the formula's first reactant is considered (shared 2D/3D rule:
        # j_react = first_reactant_idx). A "last reactant with a positive concentration" scan was a
        # silent physics switch -- with char at 0 it promoted O2 to the consumed species and
        # drained the oxidant with no carbon to burn.
        # `found_first` replaces a `break`, which Taichi does not accept in @ti.func.
        S_first = 0.0
        first_coef = 1.0
        found_first = 0
        for k in ti.static(range(len(self.reactants))):
            r = ti.static(self.reactants[k])
            r_idx = ti.static(r[0]); r_fix = ti.static(r[1]); r_c = ti.static(r[2])
            f_val = 0.0
            if ti.static(self._is_first_reactant[k]):
                if ti.static(r_fix):
                    f_val = _ax_conc_fix(ti.static(self.LBM.sp_FIX_S[r_idx]), i, j)
                else:
                    f_val = _ax_conc_nonfix(
                        ti.static(self.LBM.sp_g_comp[r_idx]),
                        ti.static(self.LBM.r_field), i, j, lam)
                if f_val > EPS:
                    S_first = f_val
                    first_coef = r_c
                    found_first = 1

        if not found_first or kr <= 0.0:
            # No reactants consumed -> leave the zeros (else path avoids 'return inside if')
            pass
        else:
            # Analytical consumption of the first reactant
            kr_first = kr / (S_first + 1e-20)
            k_dt = kr_first * dt_eff
            consumed = 0.0
            if k_dt < 1e-3:
                # Taylor: 1 - exp(-x) ≈ x - x²/2 + O(x³)
                consumed = S_first * k_dt
            else:
                consumed = S_first * (1.0 - ti.exp(-k_dt))

            # Elementary (multi-reactant) bookkeeping is by MOLE, the shared
            # 2D/3D rule: ds_j = nu_j * (M_j / M_first) * consumed / coefR_first.
            # The legacy single-reactant branch keeps the coefficient form, which
            # is bit-identical to the pre-refactor ax code.
            # M_first is hoisted out of both loops (Taichi: a variable assigned
            # inside a loop body is not visible after it).
            M_first = 1.0
            if ti.static(self.elementary and self.n_reactants > 1):
                M_first = ti.static(self._reactant_molemass[0])

            # First reactant: -consumed. Other reactants: -consumed*r_c/first_coef.
            # Products: +consumed*p_c/first_coef.
            for k in ti.static(range(len(self.reactants))):
                r = ti.static(self.reactants[k])
                r_idx = ti.static(r[0]); r_fix = ti.static(r[1]); r_c = ti.static(r[2])
                delta = -consumed * r_c / first_coef
                if ti.static(self.elementary and self.n_reactants > 1):
                    # ds_j = (-nuR_j + nuP_j) * (M_j / M_first) * consumed / coefR_first
                    # (the shared rule); the nu factor is the formula COEFFICIENT.
                    delta = (-consumed * r_c
                             * ti.static(self._reactant_molemass[k])
                             / (M_first * first_coef))
                if ti.static(r_fix):
                    dS_fix[r_idx] += delta
                else:
                    dS_nonfix[r_idx] += delta

            for k in ti.static(range(len(self.products))):
                p = ti.static(self.products[k])
                p_idx = ti.static(p[0]); p_fix = ti.static(p[1]); p_c = ti.static(p[2])
                delta = consumed * p_c / first_coef
                if ti.static(self.elementary and self.n_reactants > 1):
                    delta = (consumed * p_c
                             * ti.static(self._product_molemass[k])
                             / (M_first * first_coef))
                if ti.static(p_fix):
                    dS_fix[p_idx] += delta
                else:
                    dS_nonfix[p_idx] += delta

            if ti.static(self.isFixDH):
                # dH = deltaH * consumed. deltaH is per kg of the FIRST REACTANT
                # consumed and `consumed` is exactly that mass (kg/m³), so the
                # stoichiometric coefficient must NOT reappear here: the legacy ax
                # branch carried an extra `* first_coef`, which inflated the heat of
                # every first_coef != 1 formula ("2 char + H2O", "2 wood + O2") by
                # that factor while the shared 2D/3D path used deltaH*consumed.
                # Removed 2026-11-18 (audit B6); identical for every first_coef == 1
                # formula, i.e. bitwise unchanged for all archived single-reactant legs.
                dH = self.deltaH * consumed
            else:
                # Computed (non-fixDH) enthalpy: sum over species of
                # (net coef / first_coef) * (mass-specific h, J/kg) * consumed.
                # CONSTANT/POLYNOMIAL use the pre-baked h_unit (J/kg as-is, J/mol
                # divided by molemass); NASA7 evaluate enthalpy_mole(T_rxn). Phase
                # temperature matches the rate (has_solid_reactant -> TS).
                T_rxn = T_ts if ti.static(self.has_solid_reactant) else T_tf
                for r in ti.static(self._glob_reactants):
                    r_c = ti.static(r[1]); h_mass = ti.static(r[2])
                    h_use = h_mass
                    if ti.static(r[3]):
                        sp_o = ti.static(self.LBM.species[ti.static(r[0])])
                        H = sp_o.enthalpy_mole(T_rxn)
                        if ti.static(r[4]):
                            h_use = H
                        else:
                            h_use = H / ti.max(sp_o.molemass, 1e-30)
                    dH += (-r_c / first_coef) * h_use * consumed
                for p in ti.static(self._glob_products):
                    p_c = ti.static(p[1]); h_mass = ti.static(p[2])
                    h_use = h_mass
                    if ti.static(p[3]):
                        sp_o = ti.static(self.LBM.species[ti.static(p[0])])
                        H = sp_o.enthalpy_mole(T_rxn)
                        if ti.static(p[4]):
                            h_use = H
                        else:
                            h_use = H / ti.max(sp_o.molemass, 1e-30)
                    dH += (p_c / first_coef) * h_use * consumed
        return dS_fix, dS_nonfix, dH


class ReactionsAxial(_SharedReactions):
    """Axisymmetric reaction manager = shared base + the ax-specific kernels.

    Inherits ``common._reaction_base.Reactions`` for the container scaffolding and
    overrides the two places where ax genuinely differs: ``batch_arrhenius``
    (direct evaluation instead of a temperature-binned LUT) and ``update_dS``
    (two FIX/non-FIX field lists, 2-D (i, j) index, plus the ``drho`` gas mass
    source and its birth-enthalpy companion).

    Native-Python subclass of a ``@ti.data_oriented`` base: the derived class does
    NOT inherit Taichi's data-oriented marker.
    """

    def __init__(self, lb):
        # reactions / dS / _competition_groups / heat_cap_k / LUT slots.
        # No LUT is built here -- see batch_arrhenius.
        super().__init__(lb)

    def set_heat_cap_k(self, cap_k: float) -> None:
        """Set per-phase per-step reaction-temperature cap (K); 0 disables."""
        self.heat_cap_k = float(cap_k)

    def add_reaction(self, formula, A, Ea, b=0, Tmin=0, deltaH=0,
                     name="unnamed", unit=1, fixDH=True, kinetics_unit=1,
                     priority=0, elementary=False):
        if not fixDH:
            import warnings

            warnings.warn(
                "LBM_ax: non-fixDH (computed enthalpy) — reaction heat is "
                "computed from the per-species thermodynamic enthalpy "
                "(chemicalProperties.species.<n>.thermodynamic.enthalpy, "
                "CONSTANT model). Ensure every reactant/product has an "
                "enthalpy set, else the net reaction heat is 0 for that "
                "species. For a fixed per-reaction heat use fixDH=True "
                "(configured deltaH).",
                RuntimeWarning,
            )
        rxn = Reaction(self.LBM, formula, A, Ea, b, Tmin, deltaH,
                       name, unit, fixDH, kinetics_unit, priority,
                       elementary=elementary)
        rxn._rxn_idx = len(self.reactions)
        rxn.resolve_indices()
        self.reactions.append(rxn)
        self.reactions.sort(key=lambda x: x.priority)
        # Re-index after the sort so `_rxn_idx` doubles as the slot in the
        # batch_arrhenius vector (the base's contract).
        self._assign_indices()

    @ti.func
    def batch_arrhenius(self, T_ts, T_tf):
        """Arrhenius rate k = A * T**b * exp(-Ea/(R*T)) for every reaction.

        Solid-phase reactions (any FIX solid reactant) use T_ts; pure gas-phase reactions use
        T_tf -- the shared 2D/3D convention. Direct evaluation, no lookup table: the retired LUT
        reproduced this to 2.9e-14 inside its [300, 2500] K domain, so its only real effect was
        the truncation, and that truncation is a RATE PLATEAU, not a guard (with b = 0 a cell
        below 300 K reacted at exactly the 300 K rate).

        Overflow safety: the `T > r.Tmin` gate keeps T positive and Ea >= 0 keeps the exponent
        <= 0, so a cold cell underflows to ZERO rate. A non-positive declared Trange floor is
        refused at load time by `_check_chemistry_T_domain` (`LBM_ax/_io.py`).
        """
        kr_all = ti.Vector([0.0] * ti.static(len(self.reactions)))
        for r in ti.static(self.reactions):
            T = T_ts if ti.static(r.has_solid_reactant) else T_tf
            if T > r.Tmin:
                kr_all[r._rxn_idx] = r.A * (T ** r.b) * ti.exp(-r.Ea / (R * T))
        return kr_all

    @ti.func
    def _scarcity_scale(self, total_dS_fix, total_dS_non, i, j):
        """Reactant-scarcity scale factor (<1 when any reactant is over-consumed).

        Multiple reactions consuming the same reactant each compute from the FULL
        concentration; at high-T runaway their sum exceeds the available amount and
        the products gain mass the reactant never lost -> unbounded growth -> NaN.
        Replays the historical sequential application on local copies so the
        caller's single application reproduces the old behaviour. Returns 1.0 when
        nothing is deficient. FIX uses S; non-FIX uses rho*S.
        """
        dS_fix = total_dS_fix
        dS_non = total_dS_non
        scale = 1.0
        for fi in ti.static(range(ti.static(len(self.LBM.sp_FIX_S)))):
            if dS_fix[fi] < 0.0:
                avail = ti.static(self.LBM.sp_FIX_S[fi])[i, j]
                if avail > 0.0 and dS_fix[fi] < -avail:
                    r = -avail / dS_fix[fi]
                    scale *= r
                    for k in ti.static(range(ti.static(len(self.LBM.sp_FIX_S)))):
                        dS_fix[k] *= r
                    for k in ti.static(range(ti.static(len(self.LBM.sp_S)))):
                        dS_non[k] *= r
        # sp_S is a MASS FRACTION, so the available mass is S * (gas density);
        # with a gas state that is S * rho_real, matching the kg/m3 dS above.
        rho_cell = ti.max(self.LBM._rho_phys(i, j), EPS)
        for ni in ti.static(range(ti.static(len(self.LBM.sp_S)))):
            if dS_non[ni] < 0.0:
                avail = ti.static(self.LBM.sp_S[ni])[i, j] * rho_cell
                if avail > 0.0 and dS_non[ni] < -avail:
                    r = -avail / dS_non[ni]
                    scale *= r
                    for k in ti.static(range(ti.static(len(self.LBM.sp_FIX_S)))):
                        dS_fix[k] *= r
                    for k in ti.static(range(ti.static(len(self.LBM.sp_S)))):
                        dS_non[k] *= r
        return scale

    @ti.func
    def _effective_solid_cp(self, i, j):
        """Per-cell effective solid heat capacity (J/kgK).

        Delegates to the single shared definition, _collision.solid_capacity_model,
        so reaction-heat routing and the transport sources can never normalise two
        different cp values. Under THERMO_MODEL.MIXTURE it is the mass-fraction-
        weighted value (Zuk Table 3: virgin wood 2400, char 1500).
        """
        T_ts = self.LBM.TS_v_ref + self.LBM.TS_S[i, j] * self.LBM.TS_v_scale
        return solid_capacity_model(self.LBM, T_ts, i, j)

    @ti.func
    def _route_reaction_heat(self, dH_solid, dH_gas, i, j):
        """Route the scaled reaction heat to TS/TF source terms.

        Energy-conserving by default (heat_cap_k == 0): every joule of reaction
        enthalpy enters the phase normalised by its volumetric heat capacity rho*cp
        read from the configured fields. The +-cap_k K/step clamp is opt-in via
        `chemicalProperties.heatCapK` -- a stability escape hatch only; it discards
        reaction enthalpy and breaks energy conservation.
        """
        cap_k = self.heat_cap_k
        if ti.static(self.LBM.temperature):
            if dH_solid != 0.0:
                rhos = ti.max(self.LBM.rhos[i, j], EPS)
                cp_s = ti.max(self._effective_solid_cp(i, j), EPS)
                dT = -dH_solid / (cp_s * rhos * self.LBM.TS_v_scale)
                if cap_k > 0.0:
                    dT = ti.max(dT, -cap_k / self.LBM.TS_v_scale)
                    if dT > 0:
                        dT = ti.min(dT, cap_k / self.LBM.TS_v_scale)
                self.LBM.TS_dS[i, j] += dT
            if dH_gas != 0.0:
                # LATTICE gas density on purpose: the gas-phase volumetric heat
                # capacity must agree with what the TF field's normalisation means.
                # The pore-volume factor, when armed, lives in
                # `AxialScalarSolver._fluid_capacity` (the ONE definition shared with
                # the LTNE exchange); the birth-enthalpy companion below does not
                # come through here (cp cancels there).
                TF_phys = self.LBM.TF_v_ref + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale
                # 除数地板，理由同 `_step_sources` 里的气固换热：phi==0 的
                # 纯固格气相热容恰为 0，不设地板会让反应热变成 inf/NaN。
                cap_f = ti.max(fluid_capacity(self.LBM, TF_phys, i, j), self.LBM.tol)
                dT = -dH_gas / (cap_f * self.LBM.TF_v_scale)
                if cap_k > 0.0:
                    dT = ti.max(dT, -cap_k / self.LBM.TF_v_scale)
                    if dT > 0:
                        dT = ti.min(dT, cap_k / self.LBM.TF_v_scale)
                self.LBM.TF_dS[i, j] += dT

    @ti.func
    def update_dS(self, i, j):
        """Compute chemical source terms + reaction heat for cell (i,j).

        Uses the direct Arrhenius law + analytical exponential integration.
        Writes sp_FIX_dS, sp_dS, TS_dS, TF_dS, drho. i = radial, j = axial.
        """
        # Chemistry runs ONLY in the reactive zone (cells that initially held
        # a solid reactant — the biomass).  Pure gas cells (solid==0) and inert
        # porous cells (quartz wool, react_zone==0) are excluded so a
        # fluid->solid reaction (tar->char, R5 in the COMSOL 6-reaction set)
        # can never deposit solid into a non-biomass cell.  Such a deposit
        # would otherwise (a) be written into sp_FIX_S of a gas/inert cell and
        # (b) through the solid/rhos refresh turn that cell porous and perturb
        # the flow — exactly the blowup seen in the 6-reaction bed leg
        # (char 6.79e16 at a solid==0 gas cell).  When no reactive zone is
        # defined at all (react_zone_any==0, e.g. a gas-phase-only case) we
        # fall back to the historical behaviour and skip only full solids +
        # boundaries, preserving that capability.
        zone_ok = (self.LBM.react_zone_any[None] == 0) or (self.LBM.react_zone[i, j] > 0.0)
        is_bnd = (i >= self.LBM.nr-1 or j <= 0 or j >= self.LBM.nz-1
                  or self.LBM.solid[i, j] >= 1 or (not zone_ok))
        n_fix = ti.static(len(self.LBM.sp_FIX_S))
        n_non = ti.static(len(self.LBM.sp_S))

        # Total dS accumulators
        total_dS_fix = ti.Vector([0.0] * ti.static(n_fix))
        total_dS_non = ti.Vector([0.0] * ti.static(n_non))

        if is_bnd:
            for fi in ti.static(range(n_fix)):
                ti.static(self.LBM.sp_FIX_dS[fi])[i, j] = 0.0
            for ni in ti.static(range(n_non)):
                ti.static(self.LBM.sp_dS[ni])[i, j] = 0.0
            self.LBM.drho[i, j] = 0.0
        else:
            # Arrhenius temperatures: solid-phase reactions (any FIX solid
            # reactant) are driven by TS, pure gas-phase reactions by TF (shared
            # 2D/3D convention). The 600.0 literals are the no-thermal-module
            # placeholders -- an isothermal driver in the middle of the pyrolysis
            # window, not a calibrated case value; extend the config surface
            # instead of editing this line.
            T_tf = 600.0  # ISOTHERMAL_CHEM_DRIVER_K placeholder (temperature off)
            T_ts = 600.0  # ISOTHERMAL_CHEM_DRIVER_K placeholder (temperature off)
            if ti.static(self.LBM.temperature):
                T_tf = self.LBM.TF_v_ref + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale
                T_ts = self.LBM.TS_v_ref + self.LBM.TS_S[i, j] * self.LBM.TS_v_scale

            # T-driver audit probes (host-side readback for diagnostics)
            self.LBM.T_ts_dbg[i, j] = T_ts
            self.LBM.T_tf_dbg[i, j] = T_tf

            # Batch compute raw Arrhenius rates (per-phase T)
            kr_raw_all = self.batch_arrhenius(T_ts, T_tf)

            # dt_eff = dt x subcycle (shared 2D/3D: the analytical exponential
            # integration advances the reaction over the subcycle interval).
            dt_eff = self.LBM.dt * self.LBM.chem_subcycle_interval[None]

            # S_rem for FIX and non-FIX competition tracking (for legacy r_scale fallback)
            S_rem_fix = ti.Vector([0.0] * ti.static(n_fix))
            for fi in ti.static(range(n_fix)):
                S_rem_fix[fi] = ti.static(self.LBM.sp_FIX_S[fi])[i, j]
            S_rem = ti.Vector([0.0] * ti.static(n_non))
            for ni in ti.static(range(n_non)):
                S_rem[ni] = ti.static(self.LBM.sp_S[ni])[i, j]

            total_gas = 0.0
            # rho_real / rho_lattice: the rate-law concentrations above are real
            # (kg/m3) while the species field still stores phi = rho_lattice*Y.
            lam = _ax_conc_lam(self.LBM, i, j)
            # Book-only divisor for the species source. Equal to `lam` on every
            # archived run; frozen with gasState.sourceDensity: fixed so that the
            # species and continuity books share one conversion (see _ax_mass_lam).
            lam_book = _ax_mass_lam(self.LBM, i, j)
            # Reaction heat per phase, routed AFTER the scarcity scaling (shared 2D/3D).
            dH_solid = 0.0
            dH_gas = 0.0

            for r in ti.static(self.reactions):
                kr_raw = kr_raw_all[ti.static(r._rxn_idx)]

                # Concentration correction, two deliberate branches:
                #  * LEGACY (not `elementary`): kr_eff = kr_raw * prod_r [S_r]^coef_r with the first
                #    reactant divided back out downstream by `kr_first = kr_eff / S_first`. Every
                #    reaction in the repo is single-reactant, for which this is exactly kr_raw; its
                #    one defect is that a MULTI-reactant reaction silently becomes first order on
                #    the wrong species.
                #  * ELEMENTARY: the shared 2D/3D fold, rate = k(T)*prod_i [B_i]^n_i with [B] in
                #    mol/m3, folding only the NON-first reactants.
                kr_eff = kr_raw
                if ti.static(r.elementary and r.n_reactants > 1):
                    for rct in ti.static(r.reactants):
                        k = ti.static(r.reactants.index(rct))
                        r_idx = ti.static(rct[0])
                        r_fix = ti.static(rct[1])
                        r_c = ti.static(rct[2])
                        M_r = ti.static(r._reactant_molemass[k])
                        # hoisted: a var set inside a ti.static if/else is not visible after it
                        conc = 0.0
                        if ti.static(r_fix):
                            conc = _ax_conc_fix(ti.static(self.LBM.sp_FIX_S[r_idx]), i, j)
                        else:
                            conc = _ax_conc_nonfix(
                                ti.static(self.LBM.sp_g_comp[r_idx]),
                                ti.static(self.LBM.r_field), i, j, lam)
                        # mol/m3; M_r cancels in the neighbours, only M_first shows.
                        if ti.static(r._is_first_reactant[k]):
                            kr_eff *= (conc / M_r) ** ti.static(r_c - 1.0)
                        else:
                            kr_eff *= (conc / M_r) ** ti.static(r_c)
                else:
                    for rct in ti.static(r.reactants):
                        r_idx = ti.static(rct[0]); r_fix = ti.static(rct[1]); r_c = ti.static(rct[2])
                        r_val = 0.0
                        if ti.static(r_fix):
                            r_val = _ax_conc_fix(ti.static(self.LBM.sp_FIX_S[r_idx]), i, j)
                        else:
                            r_val = _ax_conc_nonfix(
                                ti.static(self.LBM.sp_g_comp[r_idx]),
                                ti.static(self.LBM.r_field), i, j, lam)
                        if r_val > EPS:
                            kr_eff *= r_val ** ti.cast(r_c, ti.f32)
                        else:
                            kr_eff = 0.0

                # Front-limited drying (P-M8): scale the drying rate by 1/(1 + depth/L).
                # Applies to the MOISTURE reaction only; every other reaction is untouched.
                if ti.static(self.LBM.moisture_front_on and r.is_moisture):
                    kr_eff *= self.LBM.moisture_front_w[i, j]

                # Skip zero-rate reactions (else branch, not `continue` -- Taichi).
                if kr_eff > 0.0:
                    # Analytical exponential integration via reaction_rate_analytical
                    dS_f, dS_n, dH = r.reaction_rate_analytical(
                        i, j, kr_eff, dt_eff, T_ts, T_tf
                    )

                    # Apply to accumulators
                    for fi in ti.static(range(n_fix)):
                        total_dS_fix[fi] += dS_f[fi]
                        S_rem_fix[fi] += dS_f[fi]
                    for ni in ti.static(range(n_non)):
                        total_dS_non[ni] += dS_n[ni]
                        S_rem[ni] += dS_n[ni]
                        # Gas-phase mass source for the flow: NET change over ALL
                        # non-FIX species, inert included -- a reaction can put its
                        # mass into the inert species (`moisture => N2`), and
                        # continuity only cares that mass appeared, not whether a
                        # molecule reacted.
                        total_gas += dS_n[ni]

                    # Enthalpy feedback: phase by REACTION type (r.has_solid_reactant
                    # -> TS; gas-phase -> TF), the shared 2D/3D convention, NOT the
                    # cell phase (solid[i,j]>0 heated TS with tar-cracking heat).
                    if ti.static(self.LBM.temperature):
                        if dH != 0.0:
                            if ti.static(r.has_solid_reactant):
                                dH_solid += dH
                            else:
                                dH_gas += dH

            # Reactant-scarcity scaling: every reaction's dS uses the FULL
            # concentration, so at runaway their sum can exceed the available
            # amount (see _scarcity_scale).
            scale = self._scarcity_scale(total_dS_fix, total_dS_non, i, j)
            if scale < 1.0:
                for k in ti.static(range(n_fix)):
                    total_dS_fix[k] *= scale
                for k in ti.static(range(n_non)):
                    total_dS_non[k] *= scale
                dH_solid *= scale
                dH_gas *= scale

            # Route the scaled reaction heat. No limiter by default: heat_cap_k
            # defaults to 0, so the full dH is injected and reaction energy is
            # conserved exactly. heat_cap_k > 0 clamps the per-step increment to
            # |cap_k| K/step and therefore DISCARDS reaction enthalpy (the loader
            # logs "energy NOT conserved"); it is a stability escape hatch.
            self._route_reaction_heat(dH_solid, dH_gas, i, j)

            # Write dS to fields. FIX species are densities already (kg/m3). The
            # non-FIX book is phi = rho_lattice*Y while total_dS_non is kg/m3 from
            # the real-density rate law: divide by lam so sp_S = phi/rho_lattice
            # stays a mass fraction.
            for fi in ti.static(range(n_fix)):
                ti.static(self.LBM.sp_FIX_dS[fi])[i, j] = total_dS_fix[fi]
            for ni in ti.static(range(n_non)):
                if ti.static(float(getattr(self.LBM, "_gas_p0", 0.0)) > 0.0):
                    ti.static(self.LBM.sp_dS[ni])[i, j] = total_dS_non[ni] / lam_book
                else:
                    ti.static(self.LBM.sp_dS[ni])[i, j] = total_dS_non[ni]
            # Gas-phase mass source for the flow: NET change, incl. negative
            # (tar->char removes gas mass). UNCAPPED: a symmetric +-1e-4 clamp
            # passed ~3.7 % of the burn-window production to the flow while species
            # and heat ran at full strength -- a hidden throttle. Coverage: the 600 s
            # acceptance leg + test_ax_pyro_mass_source. NB `limit_velocity_axial` is
            # applied on the STRICT AB path only; AA and SLBM write v_raw unlimited.
            drho_final = total_gas * scale
            self.LBM.drho[i, j] = drho_final
            # Enthalpy companion of the mass source: the gas born here carries
            # sensible heat at its BIRTH temperature (the solid it came from) --
            # OpenFOAM's heatUpGas. dT = (T_s - T_f)*drho/rho, normalised like the
            # reaction heat above (cp cancels). Gated on the stored-population
            # format: SLBM keeps no distributions and never consumes drho.
            if ti.static(self.LBM.temperature
                         and self.LBM.strict_flow
                         and self.LBM._pyro_mass_enthalpy):
                if drho_final != 0.0:
                    # Birth enthalpy of the newborn gas, MIXING form: the gas
                    # already in the cell sits at T_f, so the newborn drho only costs
                    # (T_s - T_f)*drho of energy -- exactly OpenFOAM's heatUpGas. cp
                    # CANCELS (the gas channel stores temperature at fixed capacity),
                    # so the divisor is rho, not cp*rho.
                    T_tf = (self.LBM.TF_v_ref
                            + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale)
                    denom = ti.max(self.LBM._rho_phys(i, j), EPS)
                    if ti.static(self.LBM._fluid_capacity_volumetric):
                        denom = denom * ti.max(1.0 - self.LBM.solid[i, j], EPS)
                    self.LBM.TF_dS[i, j] += ((T_ts - T_tf) * drho_final
                                             / (denom * self.LBM.TF_v_scale))
