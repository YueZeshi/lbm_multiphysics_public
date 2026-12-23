"""LBM2D._pressure -- planar-2D half of the explicit p / rho_g ledger.

Role:
    ``PressureLedger2D``: ``p_abs = P0 * rho`` [Pa] (the lattice
    continuity already integrates it, no Poisson solve),
    ``rho_g = p_abs / (R_mix T)`` [kg/m3] (follows 1/T, not the lattice
    carrier's few-percent band), and the momentum-source weight.
    The arithmetic lives ONCE in ``LBM.common._pressure_ledger`` (3D/ax same
    role); this module owns only the 2D field/setter/hook plumbing.
Callers:
    ``LBM2D/__init__.py`` composes the mixin into ``LBM2DSolver``;
    ``_evolution.py::_step_ab`` seeds it on step 0 and calls
    ``ab_pressure_ledger_step`` once per step after ``step_ab_macro_scalar``;
    ``_flow.py`` reads ``ledger_source_weight`` at the injection sites;
    ``LBM.config._config_loader`` arms it from ``basic.pressureEvolution``.

Scope boundary: 2D has no pyrolysis gas source (``drho`` is an EXTERNAL
injection channel in lattice units), so the ``rho_g`` conversion and its
``_rho_phys`` accessor stay ax-side until such a source exists.
"""

import taichi as ti

from ..common._pressure_ledger import (
    ledger_p_abs,
    ledger_pressure_scale,
    ledger_rho_g,
    ledger_source_weight,  # re-exported for the injectors
)
from ..util.constant import EPS
from ..util.flag import STREAMING_MODEL
from ._core import LBM2DBase

__all__ = ["PressureLedger2D", "ledger_source_weight"]


class PressureLedger2D(LBM2DBase):
    """Explicit absolute-pressure / gas-density ledger for the planar 2D format."""

    def set_gas_state(self, p0, r_specific, t_ref=None) -> None:
        """Declare the absolute reference pressure and the carrier gas constant.
        """
        p0 = float(p0)
        r_specific = float(r_specific)
        if not p0 > 0.0:
            raise ValueError(
                f"flowProperties.gasState.referencePressure must be > 0 Pa (got {p0!r})"
            )
        if not r_specific > 0.0:
            raise ValueError(
                "flowProperties.gasState.specificGasConstant must be > 0 J/(kg K) "
                f"(got {r_specific!r})"
            )
        if t_ref is not None:
            t_ref = float(t_ref)
            if not t_ref > 0.0:
                raise ValueError(
                    "flowProperties.gasState.referenceTemperature must be > 0 K "
                    f"(got {t_ref!r})"
                )
        self._gas_p0 = p0
        self._gas_R = r_specific
        self._gas_T_ref = float(t_ref) if t_ref is not None else 0.0

    def set_pressure_evolution(self, enabled: bool = True,
                               source_momentum: bool = True) -> None:
        """Arm the explicit p / rho_g ledger (default OFF; planar 2D AB only).
        """
        if not bool(enabled):
            self._pres_on = False
            return
        if not (float(getattr(self, "_gas_p0", 0.0)) > 0.0
                and float(getattr(self, "_gas_R", 0.0)) > 0.0):
            raise ValueError(
                "basic.pressureEvolution solves the ABSOLUTE gas pressure, so it "
                "needs the declared gas state: set "
                "flowProperties.gasState.referencePressure (Pa) and a carrier gas "
                "whose R = Ru/M the loader can derive "
                "(chemicalProperties.inertSpecie, or an explicit gasState.R)."
            )
        if not self.temperature:
            raise ValueError(
                "basic.pressureEvolution publishes p and rho_g through the gas "
                "temperature it reads from TF_S, so it needs the temperature "
                "module (modules.temperature / isThermal)."
            )
        if self.streaming_model != STREAMING_MODEL.AB:
            raise ValueError(
                "basic.pressureEvolution on the planar 2D solver is wired into the "
                "AB step (the per-step publish runs after step_ab_macro_scalar); "
                "AA/ET would publish a stale pressure every step. Use AB streaming."
            )
        self._pres_on = True
        self._pres_source_momentum = bool(source_momentum)
        self._pres_seeded = False

    @ti.func
    def _rho_phys(self, i):
        """Physical gas density [kg/m3] = rho_lattice * P0 / (R * T_local).

        Same formula and scope as ``LBM_ax._core._rho_phys`` / ``LBM3D._pressure``: the
        ONE conversion of an externally defined physical gas quantity into lattice units.
        With the gas state OFF (default) this is the identity.
        """
        if ti.static(self._gas_p0 > 0.0):
            T = ti.max(self.TF.v_ref + self.TF.S[i] * self.TF.v_scale, EPS)
            return self.rho[i] * self._gas_p0 / (self._gas_R * T)
        return self.rho[i]

    @ti.func
    def pyro_lattice_increment(self, i, drho_phys):
        """Physical gas mass [kg/m3] -> the lattice density increment the injector adds.

        2D Cartesian implements the ``sourceDensity: local`` arm only: divide by
        ``rho_phys``. The ``fixed``/``reference`` arms of 3D and ax are NOT
        available here; the loader rejects them by name instead of letting this
        accessor silently fall back to local. Without ``flowProperties.gasState``
        this is the identity.
        """
        if ti.static(self._gas_p0 > 0.0):
            return drho_phys / ti.max(self._rho_phys(i), EPS)
        return drho_phys

    @ti.kernel
    def ab_pressure_ledger_step(self):
        """Publish ``p_abs``, the REAL gas density ``rho_g`` and the dilatation.
        """
        dx = ti.static(float(self.dx))
        p0 = ti.static(float(self._gas_p0))
        u_ref = ti.static(float(self.dx) / float(self.dt))
        for i in ti.grouped(self._sparse_iter):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            T = ti.max(self.TF.v_ref + self.TF.S[i] * self.TF.v_scale, EPS)
            p = ledger_p_abs(p0, self.rho[i],
                             ledger_pressure_scale(p0, self._gas_R, T, u_ref))
            # f64 -> f32 on purpose: the ledger arithmetic is f64 while the
            # field shares rho/v's sparse root (single dtype). Explicit cast
            # keeps Taichi's "may lose precision" warning out of the log.
            self._p_abs[i] = ti.cast(p, ti.f32)
            self._p_rho_g[i] = ti.cast(ledger_rho_g(p, self._gas_R, T), ti.f32)
            ip = ti.min(i[0] + 1, self.nx - 1)
            im = ti.max(i[0] - 1, 0)
            jp = ti.min(i[1] + 1, self.ny - 1)
            jm = ti.max(i[1] - 1, 0)
            div_u = ((self.v[ip, i[1], i[2]][0] - self.v[im, i[1], i[2]][0])
                     + (self.v[i[0], jp, i[2]][1] - self.v[i[0], jm, i[2]][1])) / (2.0 * dx)
            self._p_div[i] = div_u

    @ti.kernel
    def _pressure_ledger_seed(self):
        """Stamp ``p_abs`` and ``rho_g = p_abs/(R T)`` before the first step.
        """
        p0 = ti.static(float(self._gas_p0))
        u_ref = ti.static(float(self.dx) / float(self.dt))
        for i in ti.grouped(self._sparse_iter):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            T = ti.max(self.TF.v_ref + self.TF.S[i] * self.TF.v_scale, EPS)
            p = ledger_p_abs(p0, self.rho[i],
                             ledger_pressure_scale(p0, self._gas_R, T, u_ref))
            self._p_abs[i] = ti.cast(p, ti.f32)
            self._p_rho_g[i] = ti.cast(ledger_rho_g(p, self._gas_R, T), ti.f32)
            self._p_div[i] = 0.0
        self._p_ledger_seeded[None] = 1

    def _ensure_pressure_seeded(self) -> None:
        if not getattr(self, "_pres_seeded", False):
            self._pressure_ledger_seed()
            self._pres_seeded = True

    def pressure_summary(self):
        """Host-side readout for logs/reports (diagnostic, never in a kernel)."""
        if not getattr(self, "_pres_on", False):
            return {"enabled": False}
        p = self._p_abs.to_numpy()
        rho = self._p_rho_g.to_numpy()
        return {
            "enabled": True,
            "p_min": float(p.min()), "p_max": float(p.max()),
            "rho_g_min": float(rho.min()), "rho_g_max": float(rho.max()),
            "div_abs_max": float(abs(self._p_div.to_numpy()).max()),
            "source_momentum": bool(self._pres_source_momentum),
        }
