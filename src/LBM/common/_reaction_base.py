"""Shared Reaction and Reactions classes for 2D and 3D chemistry.

Both formats had identical implementations; the classes operate exclusively
through ``self.LBM`` (the ``lb`` passed to the constructor).

batch_arrehnius uses an exponent LUT (89 bins, 300-4216 K) storing
-Ea/(R·T), which is linear in 1/T, so it is interpolated in 1/T (exact) with one
ti.exp() per reaction per cell (the old linear-in-T interpolation of exp(-Ea/RT)
had up to +50.8% error in the Park range).
"""
import warnings

import taichi as ti

from ..util.constant import R as GAS_CONSTANT
from ..util.flag import BC_FLOW, REACTION_TYPE, SPECIE_UNIT

# Arrhenius LUT configuration.  T_MAX 4216 K covers H2/O2 flames (~3700 K);
# 89 bins keep DT exactly 44 K/bin, so every bin node at T <= 2500 is bit-identical
# to the old 50-bin table; the extension only removes the old rate freeze.
ARRHENIUS_T_MIN = 300.0
ARRHENIUS_T_MAX = 4216.0
ARRHENIUS_BINS = 89
ARRHENIUS_DT = (ARRHENIUS_T_MAX - ARRHENIUS_T_MIN) / ARRHENIUS_BINS  # 44 K/bin
# Per-phase, per-step reaction-temperature source cap (K, physical units).
# RETIRED (energy conservation): the clamp discarded reaction enthalpy; default
# is UNCAPPED. `chemicalProperties.heatCapK` > 0 is a stability-only escape hatch.


@ti.data_oriented
class Reaction:

    def __init__(
        self,
        lb,
        formula,
        A,
        Ea,
        b=0,
        Tmin=0,
        deltaH=0,
        name="unnamed reaction",
        unit=SPECIE_UNIT.MASS,
        fixDH=True,
        kinetics_unit=SPECIE_UNIT.MOLE,
        priority=0,
        lmh_K=0.0,
        elementary=False,
    ):
        """Initialize reaction with Arrhenius parameters.

        lmh_K > 0 启用 Langmuir–Hinshelwood 饱和：速率 =
        k(T)·φ_ads/(1 + K·φ_ads)，φ_ads 为第一反应物浓度（kinetics_unit 约定）。

        elementary=True：速率 = k(T)·Π[B_i]^{b_i}（非首反应物浓度折入速率，B_i 在
        dt_eff 内冻结），产物按摩尔化学计量 ξ·ν_j·M_j 入账。A 的单位
        (m³/mol)^(n−1)/s，Ea J/mol；反应热走 NASA7 焓（不给 deltaH -> fixDH=False）。"""
        self.elementary = bool(elementary)
        self.lmh_K = float(lmh_K)
        self.reactionType = REACTION_TYPE.LMH if lmh_K > 0.0 else REACTION_TYPE.ARREHNIUS
        self.formula = formula
        self.name = name
        self.A = A
        self.b = b
        self.Ea = Ea
        self.Tmin = Tmin
        self.deltaH = deltaH
        self.LBM = lb
        self.unit = unit
        self.isFixDH = fixDH
        self.kinetics_unit = kinetics_unit
        self.priority = priority
        self.specieNum = len(self.LBM.species)
        self.coefProduct = ti.field(float, shape=(self.specieNum))
        self.coefReactant = ti.field(float, shape=(self.specieNum))
        self.coefRate = ti.field(float, shape=(self.specieNum))
        self._rxn_idx = 0
        self.parse_formula(formula)
        self.active_species = []
        for j in range(self.specieNum):
            cr = self.coefReactant[j] if hasattr(self, "coefReactant") else 0
            cp = self.coefProduct[j] if hasattr(self, "coefProduct") else 0
            if cr > 0 or cp > 0:
                self.active_species.append(j)
        self.ref_mmass = 0.028
        for i in range(len(self.LBM.species)):
            if self.coefReactant[i] > 0:
                self.ref_mmass = self.LBM.species[i].molemass
                break
        self.has_solid_reactant = False
        for j in self.active_species:
            if self.coefReactant[j] > 0 and self.LBM.species[j].fix:
                self.has_solid_reactant = True
                break
        self.first_reactant_idx = -1
        for j in self.active_species:
            if self.coefReactant[j] > 0:
                self.first_reactant_idx = j
                break
        # update_dS integrates the FIRST reactant analytically (exponential in its own
        # concentration) while the other reactants only multiply the rate through their
        # current concentration^ν (they are frozen over dt_eff). That is the shared
        # 2D/3D/ax power-law convention, but it is NOT an elementary rate law: a true
        # elementary reaction needs the mole-based multi-reactant fold and the shared
        # progress variable. Warn so a multi-reactant case is not silently run as a
        # power law with frozen co-reactants.
        self.n_reactants = sum(1 for j in self.active_species if self.coefReactant[j] > 0)
        if self.n_reactants > 1 and not self.elementary:
            warnings.warn(
                f"Reaction '{self.name}' ({self.formula}) has {self.n_reactants} reactants; "
                "the analytical exponential step consumes the FIRST reactant and freezes "
                "the co-reactants over dt_eff (their concentration only multiplies the "
                "rate) — production rates are a power-law approximation. Use kinetics: "
                "elementary for an elementary multi-reactant rate law.",
                RuntimeWarning,
            )

    def parse_formula(self, formula: str):
        formula = formula.replace("<=>", "|").replace("=>", "|").replace("=", "|")
        reactant_side, product_side = formula.split("|")
        reactant: list[str] = [specie.strip() for specie in reactant_side.split("+")]
        product: list[str] = [specie.strip() for specie in product_side.split("+")]
        # host-side static copies (ti.field reads must not appear in ti.static)
        self._coefRate_host = [0.0] * self.specieNum
        for term in reactant:
            terms = term.split()
            if len(terms) == 2:
                coef = float(terms[0])
                name = terms[1]
            else:
                coef = 1.0
                name = terms[0]
            j = list(self.LBM.specieName).index(name)
            self.coefReactant[j] = coef
            self._coefRate_host[j] = coef
        for term in product:
            terms = term.split()
            if len(terms) == 2:
                coef = float(terms[0])
                name = terms[1]
            else:
                coef = 1.0
                name = terms[0]
            j = list(self.LBM.specieName).index(name)
            self.coefProduct[j] = coef

    def __str__(self):
        return (
            f"Reaction: {self.formula}  A={self.A:.3e}  Ea={self.Ea:.3e}  b={self.b:.3f}, "
            f"Tmin={self.Tmin:.3f}  deltaH={self.deltaH:.3e}  unit={self.unit}"
        )

    def __repr__(self):
        return self.__str__()

    @ti.func
    def arrhenius(self, T):
        return self.A * (T ** self.b) * ti.exp(-self.Ea / T / GAS_CONSTANT)

    @ti.func
    def _lmh_phi_ads(self, i):
        """LMH 吸附物种（第一反应物）浓度，按 kinetics_unit 约定。"""
        phi = 0.0
        j = ti.static(self.first_reactant_idx)
        if ti.static(j >= 0):
            if ti.static(self.kinetics_unit == SPECIE_UNIT.MASS):
                if ti.static(self.LBM.species[j].fix):
                    phi = self.LBM.species[j].S[i]
                else:
                    phi = self.LBM.species[j].S[i] * self.LBM.rho[i]
            else:
                if ti.static(self.LBM.species[j].fix):
                    phi = self.LBM.species[j].S[i] / self.LBM.species[j].molemass
                else:
                    phi = (self.LBM.species[j].S[i] * self.LBM.rho[i]
                           / self.LBM.species[j].molemass)
        return phi

    @ti.func
    def reaction_with_kr_analytical(self, i, kr_eff, dt_eff):
        # update_dS 解析指数积分路径唯一调用。exp 已在上游 kr_eff = consumed/dt_eff
        # 中用过，此处只按消耗量分配 dS/dH，不能再 exp 一次。
        """Compute reaction rates with pre-computed kr_eff and explicit dt_eff.

        Used by analytical exponential integration in update_dS where
        kr_eff = consumed/dt_eff (not the raw rate constant) and
        consumed = phi_reactant*(1 - exp(-k_raw*dt_eff)). dH is in J/kg and scales
        linearly with consumed.
        """
        dS = ti.Vector([0.0] * (self.specieNum + 1))
        dH = 0.0
        if ti.static(self.isFixDH):
            # dH [J/m³] = deltaH [J/kg] × consumed [kg/m³]. No molemass conversion
            # applies: `dH *= ref_mmass` for MASS unit + MOLE kinetics scaled the heat
            # ~36× and `dH /= ref_mmass` for MASS+MASS inflated it ~36×.
            dH = self.deltaH * kr_eff * dt_eff
        for idx in ti.static(range(len(self.active_species))):
            j = ti.static(self.active_species[idx])
            coef = -self.coefReactant[j] + self.coefProduct[j]
            ds = 0.0
            if coef != 0.0:
                # consumed is already a mass amount (phi_reactant = S*rho or S), so ds
                # is purely stoichiometric; the molemass factor belongs to the legacy
                # explicit-Euler paths (reaction / reaction_with_kr).
                ds = kr_eff * coef * dt_eff
                if ti.static(self.elementary and self.n_reactants > 1):
                    # elementary 多反应物：摩尔进度 ξ = consumed/(coefR_first·M_first)，
                    # ds_j = ν_j·(M_j/M_first)·consumed/coefR_first。
                    # 产热走 not isFixDH 分支，必须用换算后的 ds。
                    ds *= (
                        self.LBM.species[j].molemass
                        / (
                            self.LBM.species[self.first_reactant_idx].molemass
                            * self._coefRate_host[self.first_reactant_idx]
                        )
                    )
                elif ti.static(self.n_reactants > 1 and self.first_reactant_idx >= 0):
                    # 非基元多反应物（审计 B4/B6，2026-11-18）：consumed 是**首反应物**的质量
                    # 消耗（_analytical_consumed 的 phi 就是它），而化学计量系数 ν 以反应进度
                    # 为单位 ⇒ ds_j = consumed·(ν_P−ν_R)/ν_R,first。ax 的 legacy 支路一直这么
                    # 写（_chemical.py:262 的 -consumed*r_c/first_coef）；共享实现漏了这个除法，
                    # 首反应物系数不为 1 时会把质量消耗放大 ν_R,first 倍。
                    ds /= ti.static(self._coefRate_host[self.first_reactant_idx])
                dS[j] = ds
                if ti.static(not self.isFixDH):
                    # 反应热按当步进度入账：dH = Σ ds/M·h(T) = Σν·h(T)·ξ。T 是反应
                    # 温度（固相 TS、气相 TF 的物理 K），不是格点索引。
                    T_rxn = (
                        self.LBM.get_TS(i)
                        if ti.static(self.has_solid_reactant)
                        else self.LBM.get_TF(i)
                    )
                    dH += (
                        ds
                        * self.LBM.species[j].enthalpy_mole(T_rxn)
                        / ti.max(self.LBM.species[j].molemass, 1e-12)
                    )
        if ti.static(self.LBM.temperature):
            dS[self.specieNum] = dH
        return dS


@ti.data_oriented
class Reactions:

    def __init__(self, lbm):
        self.LBM = lbm
        self.dS: ti.MatrixField
        self.reactions: list[Reaction] = []
        # F06 竞争组：add_reaction 时重建；直接填 reactions 列表的夹具靠空缺省
        # 保证内核编译不炸（= 无竞争组）。
        self._competition_groups: tuple = ()
        self._rxn_in_group: list = []
        self.specieNum = 0
        # Per-phase per-step reaction-temperature cap (K, physical units); 0 = uncapped
        # (energy-conserving, the default). See the module-header escape hatch.
        self.heat_cap_k: float = 0.0
        self._arrhenius_lut: ti.Field | None = None
        self._lut_ready = ti.field(int, shape=())  # 0=no LUT, 1=LUT ready
        self._lut_ready[None] = 0
        # 纯固格（solid>=1）不反应：那种格子没有气相碰撞相，反应写出的气相 dS 不会被消费
        # （固相库存却单向减少 ⇒ 质量凭空消失），且 ax 的 is_bnd 本就把 solid>=1 排除
        # （LBM_ax/_chemical.py:508）。3D 在 _core.py 里把本开关置 True 以对齐 ax；
        # 2D 保持 False（尚未量过 2D 的纯固格行为，见 OI-09）。
        self.skip_pure_solid = False

    def set_heat_cap_k(self, cap_k: float) -> None:
        self.heat_cap_k = float(cap_k)

    def _assign_indices(self):
        for idx, r in enumerate(self.reactions):
            r._rxn_idx = idx

    def _build_arrhenius_lut(self):
        """Precompute the Arrhenius exponent -Ea/(R·T) per bin.

        Called once after all reactions are added. batch_arrehnius interpolates it
        linearly in 1/T (exact) and applies one ti.exp() per cell.
        """
        n = len(self.reactions)
        if n == 0:
            return
        if self._arrhenius_lut is not None:
            import gc
            del self._arrhenius_lut
            gc.collect()
        self._arrhenius_lut = ti.field(float, shape=(n, ARRHENIUS_BINS + 1))
        for ri, r in enumerate(self.reactions):
            for ti_bin in range(ARRHENIUS_BINS + 1):
                T_k = ARRHENIUS_T_MIN + ti_bin * ARRHENIUS_DT
                self._arrhenius_lut[ri, ti_bin] = -r.Ea / T_k / GAS_CONSTANT
        self._lut_ready[None] = 1

    @ti.func
    def batch_arrhenius(self, TF, TS):
        """Batch compute Arrhenius rates for all reactions using the LUT.

        The bin index comes from T (bins are uniform in T) but the weight comes from
        the 1/T values of the two bracketing bins, so the exponent is exact.
        """
        kr_all = ti.Vector([0.0] * ti.static(len(self.reactions)))
        for r in ti.static(self.reactions):
            T = TS
            if ti.static(not r.has_solid_reactant):
                T = TF
            if T > r.Tmin:
                ri = ti.static(r._rxn_idx)
                # Clamp T and the bin index so the interpolation never reads past the
                # last bin; the extra top bin at T_MAX makes bin_f == BINS-1 exact.
                T_clamped = ti.max(ARRHENIUS_T_MIN, ti.min(T, ARRHENIUS_T_MAX))
                bin_f = (T_clamped - ARRHENIUS_T_MIN) / ARRHENIUS_DT
                bin_f = ti.min(bin_f, ARRHENIUS_BINS - 1)
                bin_lo = ti.cast(bin_f, ti.i32)
                invT_lo = 1.0 / (ARRHENIUS_T_MIN + ti.cast(bin_lo, float) * ARRHENIUS_DT)
                invT_hi = 1.0 / (ARRHENIUS_T_MIN + (ti.cast(bin_lo, float) + 1.0) * ARRHENIUS_DT)
                w_inv = (1.0 / T_clamped - invT_lo) / (invT_hi - invT_lo)
                ln_val = (
                    (1.0 - w_inv) * self._arrhenius_lut[ri, bin_lo]
                    + w_inv * self._arrhenius_lut[ri, bin_lo + 1]
                )
                kr_all[ri] = r.A * (T ** r.b) * ti.exp(ln_val)
        return kr_all

    def __str__(self):
        description = "Reactions:\n"
        for r in self.reactions:
            description += f" - {r.name}\n"
            description += "   " + r.__str__() + "\n"
        description += f"{len(self.reactions)} reaction(s) in total.\n"
        return description

    def __repr__(self):
        return self.__str__()

    def add_reaction(self, reaction):
        self.reactions.append(reaction)
        self.reactions.sort(key=lambda r: r.priority)
        self._assign_indices()
        self._build_arrhenius_lut()
        self._rebuild_competition_groups()

    def _rebuild_competition_groups(self):
        """预计算竞争反应组。

        同一首反应物的非 elementary、非 LMH 支路构成一组，update_dS 用联合解析积分：
        K=Σk_r、总消耗 phi·(1−exp(−K·dt))、各支路按 k_r/K 分配。逐支全库存积分 + 全局
        稀缺缩放会给错答案（A→B/C 各 k=ln2、dt=1：逐支得 A=0、B=C=1/2，联合解得
        A=1/4、B=C=3/8）。LMH/elementary 保持逐支路径；单反应组不入组（单支时恒等）。
        """
        by_reactant = {}
        for idx, r in enumerate(self.reactions):
            if getattr(r, "elementary", False):
                continue
            if getattr(r, "lmh_K", 0.0):
                continue
            j = getattr(r, "first_reactant_idx", -1)
            if j is None or j < 0:
                continue
            by_reactant.setdefault(j, []).append(idx)
        # 组元组直接携带 Reaction 对象（ti.static 迭代只认可迭代元素，不支持下标表达式）。
        self._competition_groups = tuple(
            (j, tuple(self.reactions[ix] for ix in idxs))
            for j, idxs in sorted(by_reactant.items())
            if len(idxs) >= 2
        )
        in_group = [False] * len(self.reactions)
        for _j, rxns in self._competition_groups:
            for r in rxns:
                in_group[r._rxn_idx] = True
        self._rxn_in_group = in_group

    def description(self):
        return self.__str__()

    @ti.func
    def _is_wall_boundary(self, i):
        """True if cell i touches a non-periodic (physical wall) boundary face.

        Periodic faces wrap, so only wall faces zero reaction sources. The 3D z-faces
        (bc[4]/bc[5]) are checked only when the solver has a 6-element bc list."""
        is_boundary = False
        if ti.static(self.LBM.bc[0] != BC_FLOW.periodic):
            if i[0] == 0:
                is_boundary = True
        if ti.static(self.LBM.bc[1] != BC_FLOW.periodic):
            if i[0] == self.LBM.nx - 1:
                is_boundary = True
        if ti.static(self.LBM.bc[2] != BC_FLOW.periodic):
            if i[1] == 0:
                is_boundary = True
        if ti.static(self.LBM.bc[3] != BC_FLOW.periodic):
            if i[1] == self.LBM.ny - 1:
                is_boundary = True
        if ti.static(len(self.LBM.bc) >= 6):
            if ti.static(self.LBM.bc[4] != BC_FLOW.periodic):
                if i[2] == 0:
                    is_boundary = True
            if ti.static(self.LBM.bc[5] != BC_FLOW.periodic):
                if i[2] == self.LBM.nz - 1:
                    is_boundary = True
        return is_boundary

    @ti.func
    def _analytical_consumed(self, phi_reactant, kr_raw, dt_eff, lmh_K: float = 0.0):
        """Exact first-order consumption phi·(1 − exp(−k·dt_eff)).

        lmh_K > 0 switches to the Langmuir–Hinshelwood Newton branch below. A Taylor
        branch handles small k·dt_eff, where 1.0 − exp(−x) cancels in float32."""
        k_dt = kr_raw * dt_eff
        consumed = 0.0
        if lmh_K > 0.0:
            # Langmuir–Hinshelwood: dφ/dt = −k·φ/(1+K·φ) 的隐式解满足
            # ln(φ1/φ0) + K(φ1−φ0) + k·dt = 0，Newton 解 φ1（单调凸，必收敛）。
            phi1 = phi_reactant
            for _ in range(6):
                fn = ti.log(phi1 / phi_reactant) + lmh_K * (phi1 - phi_reactant) + k_dt
                fp = 1.0 / phi1 + lmh_K
                phi1 = phi1 - fn / fp
                phi1 = ti.max(phi1, 1.0e-30)
            consumed = phi_reactant - phi1
        else:
            if k_dt < 1e-3:
                consumed = phi_reactant * k_dt
            else:
                consumed = phi_reactant * (1.0 - ti.exp(-k_dt))
        return consumed

    @ti.func
    def _route_reaction_heat(self, i, has_solid: ti.template(), dH_rxn):
        # 解析积分路径的被消耗量分配（唯一调用点）；heat_cap_k 见模块头。
        """Route reaction heat to the phase hosting the dominant reactant.

        Solid-phase reactions (pyrolysis) heat TS, gas-phase ones heat TF. Convention
        (must match add_reaction deltaH): dH < 0 exothermic (warms the phase), dH > 0
        endothermic (cools it); the source is -dH normalised by the phase volumetric
        heat capacity ρ·cp. No per-step clamp by default (heat_cap_k == 0) so every
        joule enters the phase; the legacy ±5 K/step clamp discarded enthalpy and is
        opt-in for pathological runaways only."""
        cap_k = self.heat_cap_k
        if has_solid and self.LBM.solid[i] > 0:
            dT = -dH_rxn / (
                self.LBM.TS.volumetric_heat_capacity(i) * self.LBM.TS.v_scale
            )
            # Symmetric per-step temperature bound (opt-in, default off): without it the
            # fast endothermic wood→volatiles step drains TS to the floor (→ NaN).
            if cap_k > 0.0:
                dT = ti.max(dT, -cap_k / self.LBM.TS.v_scale)
                if dT > 0:
                    dT = ti.min(dT, cap_k / self.LBM.TS.v_scale)
            self.LBM.TS.dS[i] += dT
        elif not has_solid:
            # Gas-phase reaction heat at a pure-solid cell (solid == 1) cannot heat TF
            # (not evolved there) — route it to TS instead of dropping it.
            if self.LBM.solid[i] < 1:
                dT = -dH_rxn / (
                    self.LBM.TF.volumetric_heat_capacity(i) * self.LBM.TF.v_scale
                )
                if cap_k > 0.0:
                    dT = ti.max(dT, -cap_k / self.LBM.TF.v_scale)
                    if dT > 0:
                        dT = ti.min(dT, cap_k / self.LBM.TF.v_scale)
                self.LBM.TF.dS[i] += dT
            else:
                dT = -dH_rxn / (
                    self.LBM.TS.volumetric_heat_capacity(i) * self.LBM.TS.v_scale
                )
                if cap_k > 0.0:
                    dT = ti.max(dT, -cap_k / self.LBM.TS.v_scale)
                    if dT > 0:
                        dT = ti.min(dT, cap_k / self.LBM.TS.v_scale)
                self.LBM.TS.dS[i] += dT

    @ti.func
    def update_dS(self, i):
        """Compute reaction source terms at cell i using batch kinetics.

        dt_eff = dt * chem_subcycle_interval; a first-order reaction A → products with
        rate k_cons consumes ΔS_A = S_A*(1 - exp(-k_cons*dt_eff)), passed to
        reaction_with_kr_analytical times dt_eff so product stoichiometry distributes
        correctly (``reaction_with_kr`` is the DEAD legacy Euler path).
        Chemistry-subcycle gate (LBM3D): sources are booked only where
        ``_chem_step_counter % chem_subcycle_interval == 0``; quiet steps write ZERO
        sources instead of skipping, because species dS is assignment-based and a bare
        skip would let the next collision re-apply the stale dS (LBM2D gates at its call
        sites; ax keeps every-step via the hasattr guard).
        dH goes to TS if solid[i] > 0 else TF, no second sign flip:
        dT = -dH_rxn/(rho*cp). Periodic boundaries are NOT zeroed."""
        skip = False
        if ti.static(hasattr(self.LBM, "_chem_step_counter")):
            skip = (
                self.LBM._chem_step_counter[None]
                % self.LBM.chem_subcycle_interval[None]
                != 0
            )
        # 化学延迟未到 → 写零源（dS 是赋值语义，裸跳过会重放上一反应步的陈旧 dS）。
        if ti.static(hasattr(self.LBM, "chemistry_field_delay")):
            skip = skip or (
                self.LBM.t[None] < self.LBM.chemistry_field_delay[None]
            )
        # 纯固格：与 ax 的 is_bnd 对齐（solid>=1 ⇒ 不反应、写零源）。ti.static 分派，
        # 开关为 False 的格式（2D）连这次比较都不生成。
        if ti.static(self.skip_pure_solid):
            if self.LBM.solid[i] >= 1.0:
                skip = True
        if self._is_wall_boundary(i) or skip:
            self.dS[i] = ti.Vector([0.0] * (self.specieNum + 1))
            for j in ti.static(range(self.specieNum)):
                self.LBM.species[j].dS[i] = 0.0
        else:
            TF = 600.0
            TS = 600.0
            if ti.static(self.LBM.temperature):
                TF = self.LBM.get_TF(i)
                TS = self.LBM.get_TS(i)
            k_all = self.batch_arrhenius(TF, TS)
            dS_local = ti.Vector([0.0] * (self.specieNum + 1))
            dt_eff = self.LBM.dt * self.LBM.chem_subcycle_interval[None]
            # Reaction heat is accumulated per phase and routed AFTER the scarcity
            # scaling, so the routed heat uses the same scaled dH as the dS.
            dH_solid = 0.0
            dH_gas = 0.0
            # F06 竞争组联合解析积分：K=Σk_r、总消耗 phi·(1−exp(−K·dt))、按 k_r/K 分配
            # （组员跳过下方逐支积分）。单支时恒等；lmh/elementary 不入组。
            for g in ti.static(self._competition_groups):
                j_grp = ti.static(g[0])
                phi_grp = 0.0
                if ti.static(not self.LBM.species[j_grp].fix):
                    if ti.static(self.LBM.use_raw_S):
                        phi_grp = ti.max(self.LBM.species[j_grp].raw_S[i], 0.0)
                    else:
                        phi_grp = (
                            ti.max(self.LBM.species[j_grp].S[i], 0.0) * self.LBM.rho[i]
                        )
                else:
                    phi_grp = ti.max(self.LBM.species[j_grp].S[i], 0.0)
                K_sum = 0.0
                for r in ti.static(g[1]):
                    K_sum += k_all[ti.static(r._rxn_idx)]
                if K_sum > 0.0 and phi_grp > 0.0:
                    consumed_total = phi_grp * (1.0 - ti.exp(-K_sum * dt_eff))
                    for r in ti.static(g[1]):
                        k_r = k_all[ti.static(r._rxn_idx)]
                        if k_r > 0.0:
                            consumed_r = consumed_total * (k_r / K_sum)
                            kr_effective = consumed_r / ti.max(dt_eff, self.LBM.tol)
                            dS_rxn = r.reaction_with_kr_analytical(i, kr_effective, dt_eff)
                            for j2 in ti.static(range(self.specieNum)):
                                dS_local[j2] += dS_rxn[j2]
                            if ti.static(self.LBM.temperature):
                                dH_rxn = dS_rxn[self.specieNum]
                                dS_local[self.specieNum] += dH_rxn
                                if ti.static(r.has_solid_reactant):
                                    dH_solid += dH_rxn
                                else:
                                    dH_gas += dH_rxn
            for r in ti.static(self.reactions):
                if ti.static(not self._rxn_in_group[r._rxn_idx]):
                    kr_raw = k_all[ti.static(r._rxn_idx)]
                    j_react = ti.static(r.first_reactant_idx)
                    if j_react >= 0 and kr_raw > 0:
                        phi_reactant = 0.0
                        if ti.static(not self.LBM.species[j_react].fix):
                            # 非 FIX 反应物浓度 (kg/m³): 3D 的 S 是 Yall 归一化分数，
                            # S·rho ≠ phi — 必须用 raw_S (=Σg)；2D 的 S=phi/rho。
                            if ti.static(self.LBM.use_raw_S):
                                phi_reactant = ti.max(self.LBM.species[j_react].raw_S[i], 0.0)
                            else:
                                phi_reactant = (
                                    ti.max(self.LBM.species[j_react].S[i], 0.0)
                                    * self.LBM.rho[i]
                                )
                        else:
                            phi_reactant = ti.max(self.LBM.species[j_react].S[i], 0.0)
                        # elementary 折叠：速率 = k(T)·Π[B_i]^{b_i}，非首反应物在
                        # dt_eff 内冻结；浓度 mol/m³（elementary 约定 MOLE）。
                        kr_folded = kr_raw
                        if ti.static(r.elementary):
                            for idx in ti.static(range(len(r.active_species))):
                                j = ti.static(r.active_species[idx])
                                if ti.static(j != r.first_reactant_idx):
                                    # reaction orders are compile-time constants
                                    # (parse_formula); coefRate stays 0 here
                                    if ti.static(r._coefRate_host[j] > 0):
                                        c_j = (
                                            ti.max(self.LBM.species[j].S[i], 0.0)
                                            * self.LBM.rho[i]
                                            / self.LBM.species[j].molemass
                                        )
                                        kr_folded *= c_j ** ti.static(
                                            r._coefRate_host[j])
                            # first reactant with own order > 1 ("2 OH + ..."): the
                            # analytical consumption is linear in phi_A, so fold the
                            # remaining powers in as well
                            if ti.static(r._coefRate_host[r.first_reactant_idx] > 1):
                                kr_folded *= (
                                    phi_reactant
                                    ** (r._coefRate_host[r.first_reactant_idx] - 1.0)
                                )
                        else:
                            if ti.static(r.n_reactants > 1 and r.first_reactant_idx >= 0):
                                # 非基元多反应物（审计 B4，2026-11-18）：ax 的 legacy 支路
                                # 把**每个**反应物按化学计量系数折进速率
                                # （_chemical.py:596-608），再把首反应物的一次方除回去
                                # （kr_first = kr_eff/S_first）⇒ 有效速率
                                # k·S_first^{ν_first−1}·Π_others S^{ν_j}，浓度是绝对
                                # kg/m³。共享实现原来只折首反应物，于是
                                # 「2 char + H2O」「2 wood + O2」这类反应退化成只看
                                # 首反应物的假一级（gasifier 两个算例真在用）。
                                for idx in ti.static(range(len(r.active_species))):
                                    j = ti.static(r.active_species[idx])
                                    if ti.static(j != r.first_reactant_idx):
                                        if ti.static(r._coefRate_host[j] > 0):
                                            c_j = 0.0
                                            if ti.static(not self.LBM.species[j].fix):
                                                if ti.static(self.LBM.use_raw_S):
                                                    c_j = ti.max(
                                                        self.LBM.species[j].raw_S[i], 0.0)
                                                else:
                                                    c_j = (
                                                        ti.max(self.LBM.species[j].S[i], 0.0)
                                                        * self.LBM.rho[i])
                                            else:
                                                c_j = ti.max(self.LBM.species[j].S[i], 0.0)
                                            kr_folded *= c_j ** ti.static(
                                                r._coefRate_host[j])
                                if ti.static(r._coefRate_host[r.first_reactant_idx] > 1):
                                    kr_folded *= (
                                        phi_reactant
                                        ** (r._coefRate_host[r.first_reactant_idx] - 1.0)
                                    )
                        consumed = self._analytical_consumed(phi_reactant, kr_folded, dt_eff, r.lmh_K)
                        kr_effective = consumed / ti.max(dt_eff, self.LBM.tol)
                        dS_rxn = r.reaction_with_kr_analytical(i, kr_effective, dt_eff)
                        for j in ti.static(range(self.specieNum)):
                            dS_local[j] += dS_rxn[j]
                        if ti.static(self.LBM.temperature):
                            dH_rxn = dS_rxn[self.specieNum]
                            dS_local[self.specieNum] += dH_rxn
                            if ti.static(r.has_solid_reactant):
                                dH_solid += dH_rxn
                            else:
                                dH_gas += dH_rxn
            # Reactant-scarcity scaling: several first-order reactions consuming the
            # SAME reactant each use the FULL concentration, so their sum can exceed the
            # available amount at high T (closed-furnace runaway → products gain more
            # mass than the reactant loses → NaN). Scales the whole dS vector (species +
            # heat) per deficient reactant; at Park-validated conditions (k·dt ≪ 1) ~1.
            for j in ti.static(range(self.specieNum)):
                if dS_local[j] < 0.0:
                    avail = self.LBM.species[j].S[i]
                    if ti.static(not self.LBM.species[j].fix):
                        if ti.static(self.LBM.use_raw_S):
                            avail = ti.max(self.LBM.species[j].raw_S[i], 0.0)
                        else:
                            avail *= self.LBM.rho[i]
                    if avail > 0.0 and dS_local[j] < -avail:
                        scale = -avail / dS_local[j]
                        for k in ti.static(range(self.specieNum)):
                            dS_local[k] *= scale
                        dS_local[self.specieNum] *= scale
                        dH_solid *= scale
                        dH_gas *= scale
            # cap 触发时同步缩放全部物种 dS 与反应热：只截断流动 drho 会让物种
            # 照拿全额源项（增的质量凭空不进 ρ）。必须在 _route_reaction_heat 之前做。
            total_gas_source = 0.0
            for j in ti.static(range(self.specieNum)):
                if ti.static(not self.LBM.species[j].fix and not self.LBM.species[j].isInert):
                    total_gas_source += dS_local[j]
            if total_gas_source > self.LBM.drho_cap or total_gas_source < -self.LBM.drho_cap:
                scale_f05 = self.LBM.drho_cap / ti.abs(total_gas_source)
                for j in ti.static(range(self.specieNum)):
                    dS_local[j] *= scale_f05
                dS_local[self.specieNum] *= scale_f05
                dH_solid *= scale_f05
                dH_gas *= scale_f05
                total_gas_source *= scale_f05
            self.dS[i] = dS_local
            for j in ti.static(range(self.specieNum)):
                self.LBM.species[j].dS[i] = dS_local[j]
            if ti.static(self.LBM.temperature):
                if dH_solid != 0.0:
                    self._route_reaction_heat(i, True, dH_solid)
                if dH_gas != 0.0:
                    self._route_reaction_heat(i, False, dH_gas)
            # Density source for the flow solver: total gas-phase (non-FIX, non-inert)
            # mass change from reactions (solid→gas transfer). Consumed and zeroed by the
            # flow collision kernel each step. Capped at solver.drho_cap (kg/m^3/step),
            # 1e30 (no-op) in 2D/3D now that 3D pyroVolumeProjection carries the injected
            # volume away; LBM_ax has no cap. The cap is SYMMETRIC ±: the old positive-only
            # cap left the negative branch (tar→char / gas consumption) uncapped, and a
            # volatile-accumulation runaway drained the gas density (rho_mean→−0.575).
            #
            # UNIT CONVERSION (gas state): with `flowProperties.gasState` declared the
            # source is a PHYSICAL kg/m3 and the injector divides by rho_g(T) -- the same
            # single definition ax uses (`LBM_ax/_flow.py::pyro_lattice_increment`). Without
            # a gas state the lattice density is a normalisation and this is the identity,
            # so every archived 2D/3D leg keeps its digits.
            self.LBM.drho[i] = self.LBM.pyro_lattice_increment(i, total_gas_source)
            # Birth-enthalpy companion of that mass source (defect 9, mirror of
            # LBM_ax `_chemical.py:665-686` / OpenFOAM `heatUpGas`): the gas born
            # here carries the sensible heat it had in the solid, so the gas energy
            # channel gets `(T_s - T_f) * drho / (rho * v_scale)` on top of the mass.
            # The gas channel stores temperature at fixed capacity, hence cp cancels
            # and the divisor is the density alone -- but it must be the density the
            # CAPACITY book uses (physical vs lattice), times eps on the pore-volume
            # book; see the branch below. Compile-time gated: OFF leaves the
            # pre-2026-11 digits untouched.
            if ti.static(self.LBM.temperature
                         and getattr(self.LBM, "_pyro_mass_enthalpy", False)):
                if total_gas_source != 0.0:
                    # The numerator and the divisor must live in the SAME mass book
                    # as `volumetric_heat_capacity_fluid`: `capacityDensity: physical`
                    # bills cp*rho_phys, so the source is the physical kg/m3 and the
                    # divisor rho_phys; the lattice book bills cp*rho_lat, so both
                    # sides are converted to lattice units. On top of that the
                    # PORE-VOLUME book (`basic.fluidCapacityVolumetric`) divides by
                    # eps -- exactly ax's `_chemical.py:682-684`. Getting this wrong
                    # is a factor 1/(rho_phys*eps) ~ 6.4x at the park6 particle
                    # (rho_g = 0.388 at 879 K, eps = 0.4).
                    d_rho = self.LBM.rho[i]
                    d_source = self.LBM.pyro_lattice_increment(i, total_gas_source)
                    if ti.static(self.LBM._fluid_capacity_density_physical):
                        d_rho = self.LBM._rho_phys(i)
                        d_source = total_gas_source
                    if ti.static(self.LBM._fluid_capacity_volumetric):
                        d_rho = d_rho * ti.max(1.0 - self.LBM.solid[i], 0.0)
                    self.LBM.TF.dS[i] += (
                        (self.LBM.TS.physical_value(self.LBM.TS.S[i])
                         - self.LBM.TF.physical_value(self.LBM.TF.S[i]))
                        * d_source
                        / (ti.max(d_rho, self.LBM.tol) * self.LBM.TF.v_scale)
                    )
