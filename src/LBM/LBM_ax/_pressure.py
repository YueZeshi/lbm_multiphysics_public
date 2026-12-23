"""LBM_ax._pressure — absolute pressure and REAL gas density for the ax source.

Role:
    ``AxialPressure`` publishes the two thermodynamic quantities the ax lattice already
    carries, in physical units: ``p_abs = P0 + k(T)·(lattice density - 1)`` with
    ``k = rho_ref(T) u_ref^2/3`` (the lattice density is an AFFINE image of the pressure),
    and ``rho_g = p_abs/(R_mix T)`` -- the REAL gas density. The lattice continuity IS the
    pressure equation (``rho`` IS the pressure variable), integrated EXPLICITLY by
    streaming: no Poisson solve, one launch per step.
Callers:
    ``_io.set_pressure_evolution`` arms the fields; ``_evolution._step_ab`` seeds them on
    the first step and calls ``ab_pressure_evolution_step`` once per user step after
    ``apply_scalar_BC``; ``_core._rho_phys`` reads ``rho_g`` while armed.
"""

import taichi as ti

from ..common._pressure_ledger import ledger_p_abs, ledger_pressure_scale, ledger_rho_g
from ..util.constant import EPS


class AxialPressure:
    """Explicit absolute-pressure / gas-density ledger for the ax format."""

    def set_pressure_evolution(self, enabled=True, source_momentum=True):
        """Arm the real p / rho_g solve (default OFF; ax strict AB only).

        ``flowProperties.gasState`` declares ``P0`` and ``R``, so the lattice density is
        the normalisation and the physical gas density follows T through a MAP, not an
        equation. ``source_momentum=True`` makes the injection carry the local velocity
        (``w (1 + 3 e.u/theta)``) instead of diluting it. Not default ON: archived legs are
        anchored on the "rho is a normalisation" caliber, so this is a physics change
        needing a fresh A/B. CONTRACT: needs ``flowProperties.gasState``, a temperature
        field and the strict Guo2009 AB path; ``gasState.referenceTemperature`` is
        OPTIONAL; mutually exclusive with ``basic.pyroVolumeProjection`` (same volume
        question -> counted twice).
        """
        self._require_strict_population_path("pressureEvolution")
        if not (float(getattr(self, "_gas_p0", 0.0)) > 0.0
                and float(getattr(self, "_gas_R", 0.0)) > 0.0):
            raise ValueError(
                "basic.pressureEvolution solves the ABSOLUTE gas pressure, so it needs "
                "the declared gas state: set flowProperties.gasState.referencePressure "
                "(Pa) and a carrier gas whose R = Ru/M the loader can derive "
                "(chemicalProperties.inertSpecie, or an explicit gasState.R)."
            )
        if not self.temperature:
            raise ValueError(
                "basic.pressureEvolution evolves p through the pore-gas temperature "
                "it reads from TF_S, so it needs the temperature module "
                "(modules.temperature / isThermal). Chemistry alone does not "
                "allocate the temperature field this kernel reads."
            )
        if bool(getattr(self, "_pyro_projection", False)):
            raise ValueError(
                "basic.pressureEvolution and basic.pyroVolumeProjection are two "
                "answers to the same volume question (the newborn gas has nowhere to "
                "go / it needs a velocity). Arming both counts it twice: pick the "
                "pressure solve (explicit, no Poisson) or the projection, not both."
            )
        if not bool(enabled):
            self._pres_on = False
            return
        self._pres_on = True
        self._pres_source_momentum = bool(source_momentum)
        self._pres_seeded = False
        # Lazy allocation (same reason as set_pyro_projection): the loader arms
        # setters after ti.init, the constructor does not.
        self._p_abs = ti.field(ti.f64, shape=(self.nr, self.nz))
        self._p_rho_g = ti.field(ti.f64, shape=(self.nr, self.nz))
        self._p_div = ti.field(float, shape=(self.nr, self.nz))
        # 0 until `_pressure_seed` has stamped the fields; `_rho_phys` falls back to
        # the historical map while it is 0 (unseeded `rho_g` = 0 -> 1/EPS).
        self._p_seeded = ti.field(ti.i32, shape=())
        self._p_seeded.fill(0)

    @ti.func
    def _p_mix_gas_constant(self, i, j):
        """Local mixture gas constant [J/(kg K)] from the species mass fractions.

        Same book as ``_flow.py``'s ``R_mix = sum_k Y_k R_k``.
        """
        R_mix = ti.max(self._gas_R, EPS)
        if ti.static(self.chemistry and len(self._nonfix_sp_idx) > 0):
            # INDEX BOOK: ``sp_S`` is indexed over the NON-FIXED species, while
            # ``_sp_gas_R``/``_sp_visco`` are fleet-wide (they hold solid entries
            # too), so map ``n -> _nonfix_sp_idx[n]``; ``sp_S[sp_idx]`` is out of range.
            y_sum = 0.0
            for n in ti.static(range(len(self._nonfix_sp_idx))):
                y_sum += ti.max(self.sp_S[n][i, j], 0.0)
            if y_sum > EPS:
                R_acc = 0.0
                for n in ti.static(range(len(self._nonfix_sp_idx))):
                    sp_idx = ti.static(self._nonfix_sp_idx[n])
                    Y = ti.max(self.sp_S[n][i, j], 0.0) / y_sum
                    R_acc += Y * ti.static(self._sp_gas_R[sp_idx])
                R_mix = R_acc
        return ti.max(R_mix, EPS)

    @ti.kernel
    def ab_pressure_evolution_step(self):
        """Publish ``p_abs`` and the REAL gas density ``rho_g`` once per step.

        Per cell::

            p_abs = P0 + k(T) (rho_lattice - 1)  (the lattice continuity IS the p equation)
            k(T)  = rho_ref(T) u_ref^2 / 3       (rho_ref = P0/(R_mix T), the cell's own gas)
            rho_g = p_abs / (R_mix T)           (ideal gas; the real density)

        WHY NO PRESSURE PDE HERE: an explicit low-Mach pressure equation was tried and
        DIVERGED with ``drho = 0`` (p: 1.0e5 -> 7.9e10 Pa max / 26 Pa min in 400 steps,
        688 K Park leg). Structural: the velocity has no pressure feedback, so a heated
        open cell integrates the SEALED-cell ``p/T = const`` and walks away from the flow;
        fixing it needs a pressure-based low-Mach LBM whose zeroth moment IS the pressure
        (Hosseini 2022, arXiv:2207.11567).

        ``rho_g`` equals the archived ``gasState`` map by construction, so
        ``source_momentum=False`` is a bit-level no-op against a gasState-only leg.
        """
        dx = ti.static(float(self.dx))
        p0 = ti.static(float(self._gas_p0))
        u_ref = ti.static(float(self.dx) / float(self.dt))
        for i, j in self._p_abs:
            T = ti.cast(self.TF_v_ref + self.TF_S[i, j] * self.TF_v_scale,
                        ti.f64)   # ceiling handled by ledger_rho_g
            R_mix = ti.cast(self._p_mix_gas_constant(i, j), ti.f64)

            # cylindrical divergence of the macroscopic velocity
            im = ti.max(i - 1, 0)
            ip = ti.min(i + 1, self.nr - 1)
            jm = ti.max(j - 1, 0)
            jp = ti.min(j + 1, self.nz - 1)
            u = self.v[i, j]
            u_r_f = 0.5 * (u[0] + self.v[ip, j][0])       # face i+1/2
            u_r_b = 0.5 * (u[0] + self.v[im, j][0])       # face i-1/2
            u_r_f = ti.select(i >= self.nr - 1, 0.0, u_r_f)   # outer wall: no inflow
            u_r_b = ti.select(i <= 0, 0.0, u_r_b)             # axis face has r = 0
            r_cell = (i + 0.5) * dx
            r_f = (i + 1.0) * dx
            r_b = i * dx
            u_z_f = 0.5 * (u[1] + self.v[i, jp][1])
            u_z_b = 0.5 * (u[1] + self.v[i, jm][1])
            div_u = ti.cast(((r_f * u_r_f - r_b * u_r_b) / (r_cell * dx)
                             + (u_z_f - u_z_b) / dx), ti.f64)

            p_new = ledger_p_abs(p0, self.rho[i, j],
                                 ledger_pressure_scale(p0, R_mix, T, u_ref))
            self._p_abs[i, j] = p_new
            self._p_rho_g[i, j] = ledger_rho_g(p_new, R_mix, T)
            self._p_div[i, j] = div_u

    @ti.kernel
    def _pressure_seed(self):
        """Stamp ``p_abs`` and ``rho_g = p_abs/(R T)`` before step 0.

        Seeded on FIRST USE, not in the setter: the loader arms setters before
        ``initialCondition`` stamps ``TF_S``/``rho``, so a seed taken there would publish
        the pre-IC state for one step.
        """
        p0 = ti.static(float(self._gas_p0))
        u_ref = ti.static(float(self.dx) / float(self.dt))
        for i, j in self._p_abs:
            T = ti.cast(self.TF_v_ref + self.TF_S[i, j] * self.TF_v_scale,
                        ti.f64)   # ceiling handled by ledger_rho_g
            R_mix = ti.cast(self._p_mix_gas_constant(i, j), ti.f64)
            p = ledger_p_abs(p0, self.rho[i, j],
                             ledger_pressure_scale(p0, R_mix, T, u_ref))
            self._p_abs[i, j] = p
            self._p_rho_g[i, j] = ledger_rho_g(p, R_mix, T)
            self._p_div[i, j] = 0.0
        self._p_seeded[None] = 1

    def _ensure_pressure_seeded(self):
        """Seed once, before the first evolved step (host-side helper)."""
        if not getattr(self, "_pres_seeded", False):
            self._pressure_seed()
            self._pres_seeded = True

    def pressure_summary(self):
        """Host-side readout for logs/reports (diagnostic, never in a kernel)."""
        if not getattr(self, "_pres_on", False):
            return {"enabled": False}
        p = self._p_abs.to_numpy()
        rho = self._p_rho_g.to_numpy()
        return {
            "enabled": True,
            "reference_temperature": float(getattr(self, "_gas_T_ref", 0.0)),
            "p_min": float(p.min()), "p_max": float(p.max()),
            "rho_g_min": float(rho.min()), "rho_g_max": float(rho.max()),
            "div_abs_max": float(abs(self._p_div.to_numpy()).max()),
            "source_momentum": bool(self._pres_source_momentum),
        }
