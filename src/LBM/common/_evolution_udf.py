"""_evolution_udf.py — 转化驱动多物理场演化的 2D/3D 共享接入（与 LBM_ax 同语义）。

键（编译器 LBM.common._udf；ax 见 LBM_ax._io / LBM_ax._evolution）：``porosityEvolution``
（``solid = min(rho_sol/rho_matrix, 1)``、``rhos = rho_sol``；``rho_matrix = rho0/(1-eps0)``
恒定骨架密度；``rho_sol`` = 全部 ``is_solid`` FIX 物种浓度之和）、``darcyUdf``（``coefDarcy =
Dc(X, eps)·dx²``；yaml ``darcy:`` 键作种子且 X=0 时逐位一致，只刷 ``solid0>0`` 包络）、
``emissivityUdf``（ε(T)，靠逐步刷新 ``TS.emissivity`` 生效，只刷已播种的 >0 格，辐射 kernel
零接触）。刷新走独立 elementwise 核或宿主 numpy，步进 kernel 零语句接触（1.7.4 防护同款）。
"""

import numpy as np
import taichi as ti

from ..util.constant import EPS


class PorousEvolutionMixin:
    """Conversion-driven property UDFs for the 2D/3D solvers (ax parity).

    Needs ``self.solid``+``self.dx``; optional ``rhos``/``coefDarcy`` (porous), ``TS.emissivity``."""

    def _init_porous_evolution(self):
        self.poro_evo = False
        self.solid0 = ti.field(float, shape=self.solid.shape)
        # per-cell skeletal density + evolution-zone mask — multi-zone cases (thin biomass
        # layer + wall + plugs) must scope every refresh write to evolution-enabled zones;
        # unscoped writes zeroed the no-wood wall cells' solid and froze the wall heat path.
        self.rho_matrix = ti.field(float, shape=self.solid.shape)
        self._evo_mask = ti.field(float, shape=self.solid.shape)
        self._evo_solid0_taken = False
        self.darcy_udf_on = False
        self.TS_darcy_udf = None  # compiled ti.func reference (ax-parity attr)
        self.TS_darcy_udf_np = None
        self.emis_udf_on = False
        self.TS_emis_udf = None
        self.TS_emis_udf_np = None
        self.evo_refresh_backend = "numpy"
        self.evo_refresh_interval = 1
        self._evo_steps = 0  # python step counter (no device reads)
        self._evo_fix_solid_S = []  # FIX+is_solid species S fields (set_porosity_evolution)
        self._has_rhos_field = hasattr(self, "rhos")  # rhos field exists on this format

    def _evo_take_mask(self, mask):
        import numpy as np

        m = (np.asarray(mask) > 0) if mask is not None else (self.solid.to_numpy() > 0)
        if not self._evo_solid0_taken:
            self.solid0.from_numpy(self.solid.to_numpy())
            self._evo_solid0_taken = True
        cur = self._evo_mask.to_numpy() > 0
        self._evo_mask.from_numpy((cur | m).astype(np.float32))


    def set_porosity_evolution(self, rho_matrix: float, mask=None) -> None:
        """Enable conversion-driven solid-fraction evolution.

        ``rho_matrix = rho0/(1-eps0)`` (1050 kg/m^3 for Zuk Table-6 wood) per-cell on ``mask``."""
        self._evo_take_mask(mask)
        rm = self.rho_matrix.to_numpy()
        m = self._evo_mask.to_numpy() > 0
        rm[m] = float(rho_matrix)
        self.rho_matrix.from_numpy(rm.astype(np.float32))
        self.poro_evo = True
        # Record the FIX+is_solid species S fields: 2D/3D store ABSOLUTE concentration in S.
        self._evo_fix_solid_S = [
            sp.S for sp in getattr(self, "species", [])
            if getattr(sp, "fix", getattr(sp, "FIX", False))
            and getattr(sp, "is_solid", False)
        ]
        # Fail fast: needs >=1 FIX+is_solid species, else the kernel sums rho_sol = 0 and
        # collapses solid to 0 on every refresh.
        if not self._evo_fix_solid_S:
            raise ValueError(
                "porosityEvolution: no FIX species tagged is_solid=True "
                "(set_specie(..., is_solid=True))"
            )
        # rhos exists on some configs only; re-probe here (it may be allocated after
        # _init_porous_evolution ran).
        self._has_rhos_field = hasattr(self, "rhos")

    def set_darcy_udf(self, expr: str, mask=None) -> None:
        """Darcy coefficient as a UDF of ``X`` (conversion) and ``eps`` (porosity).

        ``darcy:`` seeds ``coefDarcy``; at X=0 the formula must reproduce it bitwise; ``mask``
        scopes the refresh to the calling zone."""
        if not hasattr(self, "coefDarcy"):
            raise ValueError("darcyUdf requires the porous-media module (coefDarcy field)")
        from LBM.common._udf import compile_expression

        self.TS_darcy_udf, self.TS_darcy_udf_np = compile_expression(expr, ["X", "eps"])
        if mask is None and (self._evo_mask.to_numpy() > 0).any():
            pass  # a previous setter already scoped the mask — inherit it
        else:
            self._evo_take_mask(mask)
        self.darcy_udf_on = True

    def set_emissivity_udf(self, expr: str) -> None:
        """Emissivity as a UDF ε(T) (Park Eq.15 family), refreshed into ``TS.emissivity``
        each step; only cells already seeded (>0) are updated."""
        if not (hasattr(self, "TS") and hasattr(self.TS, "emissivity")):
            raise ValueError("emissivityUdf requires the radiation module (TS.emissivity field)")
        from LBM.common._udf import compile_expression

        self.TS_emis_udf, self.TS_emis_udf_np = compile_expression(expr, ["T"])
        self.emis_udf_on = True
        # No band is cached here on purpose: both backends read the DECLARED affine band
        # (``TS.v_ref``/``TS.v_scale``) when they run, so config order cannot bake a stale
        # pair and the capacity setter's ``TS.Trange`` is never used as a temperature map
        # (audit F11: it is [0, 0] until a capacity model is set).

    def set_evolution_refresh_backend(self, backend: str) -> None:
        """``"numpy"`` (host, default) or ``"kernel"`` (standalone elementwise @ti.kernel)."""
        if backend not in ("numpy", "kernel"):
            raise NotImplementedError(
                f"evolution refresh backend {backend!r} not supported; "
                "use 'numpy' or 'kernel'"
            )
        self.evo_refresh_backend = backend

    def set_evolution_refresh_interval(self, interval: int) -> None:
        """Refresh the conversion-driven fields every ``interval`` steps (default 1)."""
        interval = int(interval)
        if interval < 1:
            raise ValueError(f"evolution refresh interval must be >= 1, got {interval}")
        self.evo_refresh_interval = interval


    def _solid_phase_density(self):
        """Σ concentration of ``is_solid`` FIX species (kg/m³).

        FIX species store ABSOLUTE concentration in ``S``; ``raw_S`` is only synced for
        TRANSPORT species, so reading it here yields 0 silently."""
        rho_sol = None
        for sp in getattr(self, "species", []):
            fix = getattr(sp, "FIX", None)
            if fix is None:
                fix = getattr(sp, "fix", False)  # 2D/3D Specie: lowercase attr
            if not fix or not getattr(sp, "is_solid", False):
                continue
            term = sp.S.to_numpy()
            rho_sol = term if rho_sol is None else rho_sol + term
        return rho_sol

    def refresh_evolution_fields(self):
        """Refresh conversion-driven fields (host-numpy twin, else device kernel).

        Both write in the same order — porosity (solid + rhos), then Darcy reading the UPDATED
        solid, then emissivity — all scoped to ``_evo_mask``; the device kernel is standalone
        elementwise, never inlined into the step path (1.7.4 guard holds)."""
        if getattr(self, "evo_refresh_backend", "numpy") == "kernel":
            # The affine band is passed as RUNTIME scalars, exactly like the numpy twin
            # reads ``TS.v_ref``/``TS.v_scale`` every call.  Baking them into the kernel
            # ``normalize.Trange`` was applied after ``set_emissivity_udf``, and read the
            # capacity setter's ``Trange`` instead of the declared band (audit F11).
            self._refresh_evolution_fields_kernel(
                float(getattr(self.TS, "v_ref", 0.0)),
                float(getattr(self.TS, "v_scale", 1.0)),
            )
        else:
            self._refresh_evolution_fields_numpy()

    def _refresh_evolution_fields_numpy(self):
        env = self._evo_mask.to_numpy() > 0
        if self.poro_evo:
            rho_sol = self._solid_phase_density()
            if rho_sol is None:
                raise ValueError(
                    "porosityEvolution: no FIX species tagged is_solid=True "
                    "(set_specie(..., is_solid=True))"
                )
            solid_new = np.where(
                env,
                np.minimum(
                    rho_sol / np.maximum(self.rho_matrix.to_numpy(), EPS), 1.0
                ),
                self.solid.to_numpy(),
            ).astype(np.float32)
            if self._has_rhos_field:
                rhos = self.rhos.to_numpy()
                self.rhos.from_numpy(np.where(env, rho_sol, rhos).astype(np.float32))
            self.solid.from_numpy(solid_new)
        if self.darcy_udf_on:
            solid = self.solid.to_numpy()  # UPDATED solid (ax ordering parity)
            s0 = self.solid0.to_numpy()
            X = np.clip(1.0 - solid / np.maximum(s0, EPS), 0.0, 1.0)
            dc_si = self.TS_darcy_udf_np(X, np.maximum(1.0 - solid, EPS))
            dc_lu = dc_si * self.dx**2
            dc_cur = self.coefDarcy.to_numpy()
            self.coefDarcy.from_numpy(np.where(env, dc_lu, dc_cur).astype(np.float32))
        if self.emis_udf_on:
            TS = self.TS
            s = TS.S.to_numpy()
            # Physical temperature through the CANONICAL affine map (T = v_ref + S*v_scale),
            # NOT ``TS.Trange``: that list is written only by the capacity setters, so a thermal
            # config without a capacity model leaves it at [0.0, 0.0] and the UDF then evaluates
            # at the cold end of every ramp silently. v_ref/v_scale come from `check_Trange`.
            t_phys = TS.v_ref + s * TS.v_scale
            emis = TS.emissivity.to_numpy()
            seeded = emis > 0.0
            if not seeded.any():
                # Only cells the scalar already seeded are rewritten (that mask IS the
                # surface-deposition mask); an all-zero field would arm eps(T) with eps = 0 and
                # switch radiation off silently. LBM_ax evaluates the UDF in-kernel instead.
                raise ValueError(
                    "emissivityUdf is armed but the TS.emissivity field is zero "
                    "everywhere: the field-refresh path only updates cells that a "
                    "declared `emissivity` seeded, so radiation would silently run "
                    "with eps = 0.  Declare `emissivity` (a nonzero surface seed, "
                    "e.g. Park eps_w = 0.7) alongside `emissivityUdf`.")
            emis_new = self.TS_emis_udf_np(np.maximum(t_phys, 0.0))
            TS.emissivity.from_numpy(np.where(seeded, emis_new, emis).astype(np.float32))

    @ti.kernel
    def _refresh_evolution_fields_kernel(self, tr_lo: ti.f32, tr_scale: ti.f32):
        """Device-side refresh of the conversion-driven fields (2D/3D port of ax's kernel).
        Same semantics and ordering as the numpy twin:
          1. porosity: solid = min(Σ is_solid FIX S / max(rho_matrix, EPS), 1), rhos = ρ_sol
          2. darcy: X = clip(1 - solid/solid0, 0, 1); coefDarcy = Dc(X, max(1-solid, EPS))·dx²
          3. emissivity: ε(T) = UDF(tr_lo + S·tr_scale) — only seeded cells (emis > 0),
             with ``tr_lo``/``tr_scale`` the DECLARED affine band passed in as runtime
             scalars (NOT the capacity setter's ``TS.Trange``, audit F11).
        UDF evaluation stays inside this standalone kernel (never inlined ⇒ 1.7.4 guard holds);
        rhos written only when _has_rhos_field; ti.grouped so one source serves 2D and 3D
        (both (nx, ny, nz))."""
        for idx in ti.grouped(self.solid0):
            env = self._evo_mask[idx] > 0
            s0 = self.solid0[idx]
            s = self.solid[idx]
            if ti.static(self.poro_evo):
                rho_sol = 0.0
                fix_fields = ti.static(self._evo_fix_solid_S)
                for k in ti.static(range(len(fix_fields))):
                    rho_sol += fix_fields[k][idx]
                if env:
                    # Solid fraction lives in its PHYSICAL domain [0, 1]: no floor above 0.
                    # A positive lower rail (the 2D inline path used 0.01 until 2026-11-10)
                    # would leave 1 % solid behind after complete pyrolysis and make the
                    # cell keep conducting solid heat / dividing gas props by (1 - solid).
                    s_new = ti.max(0.0, ti.min(rho_sol / ti.max(self.rho_matrix[idx], EPS), 1.0))
                    self.solid[idx] = s_new
                    s = s_new  # read updated solid for the Darcy arm below
                    if ti.static(self._has_rhos_field):
                        self.rhos[idx] = rho_sol
            if ti.static(self.darcy_udf_on):
                if env:
                    X = ti.min(ti.max(1.0 - s / ti.max(s0, EPS), 0.0), 1.0)
                    dc_si = self.TS_darcy_udf(X, ti.max(1.0 - s, EPS))
                    self.coefDarcy[idx] = dc_si * self.dx**2
            if ti.static(self.emis_udf_on):
                if env and self.TS.emissivity[idx] > 0.0:
                    T = tr_lo + self.TS.S[idx] * tr_scale
                    self.TS.emissivity[idx] = self.TS_emis_udf(ti.max(T, 0.0))

    def maybe_refresh_evolution(self):
        if not (self.poro_evo or self.darcy_udf_on or self.emis_udf_on):
            return
        self._evo_steps += 1
        if (self._evo_steps - 1) % self.evo_refresh_interval != 0:
            return
        self.refresh_evolution_fields()
