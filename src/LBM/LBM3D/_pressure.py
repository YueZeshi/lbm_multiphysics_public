"""LBM3D._pressure -- gas state and the explicit p / rho_g ledger for D3Q19.

Role:
    ``PressureLedger3D`` publishes the two thermodynamic quantities the 3D lattice
    already carries, in physical units: ``p_abs = P0 + k(T)·(rho_lattice - 1)`` with
    ``k = rho_ref(T) u_ref^2/3`` (the lattice density is an AFFINE image of the
    pressure), and ``rho_g = p_abs/(R_mix T)`` -- the REAL gas density. It also owns
    ``_rho_phys`` and ``pyro_lattice_increment``: the ONE conversion from a physical
    pyrolysis gas mass [kg/m3] to the lattice density increment the injector adds.
Callers:
    ``LBM.config._config_loader`` arms it from ``flowProperties.gasState`` and
    ``basic.pressureEvolution``; ``_evolution._step_ab`` seeds it on the first step and
    calls ``ab_pressure_evolution_step`` once per user step; ``common/_reaction_base``
    routes every reaction's gas mass through ``pyro_lattice_increment``.

Scope boundary (why this exists at all): without a gas state the lattice density is a
normalisation (rho = 1 stands for the initial gas) and 3D's injected gas volume is
``1/rho_g(T)`` times ax's, because ax divides the same kg/m3 source by
``rho_g = P0/(R T)`` (``LBM_ax/_flow.py::pyro_lattice_increment``). Arming a gas state
makes the two formats read the same mass source the same way. With the gas state off
(default) every accessor here is the identity, so archived legs stay bit-identical.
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
from ._core import LBM3DBase

__all__ = ["PressureLedger3D", "ledger_source_weight"]


class PressureLedger3D(LBM3DBase):
    """Explicit absolute-pressure / gas-density ledger for the 3D format."""

    def set_gas_state(self, p0, r_specific, t_ref=None) -> None:
        """Declare the absolute reference pressure and the carrier gas constant.

        ``p0`` [Pa] and ``r_specific`` [J/(kg K)] must be positive; ``t_ref`` [K] is an
        optional declaration (the pressure map follows the LOCAL temperature).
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
        """Arm the explicit p / rho_g ledger (default OFF; 3D AB only).

        ``source_momentum`` is accepted for signature parity with ax/2D but has no 3D
        consumer yet: 3D injects through ``drho`` in the fused AB kernel, whose Guo
        channel already carries the local velocity. Asking for the ax-style weighted
        injection here would be a silent no-op, so it is rejected (R16).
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
                "basic.pressureEvolution on the 3D solver is wired into the AB step "
                "(the per-step publish runs after the macro scalar recovery); "
                "AA/ET would publish a stale pressure every step. Use AB streaming."
            )
        if not bool(source_momentum):
            self._pres_source_momentum = False
        else:
            self._pres_source_momentum = True
        self._pres_on = True
        self._pres_seeded = False
        # Lazy allocation (the loader arms setters after ti.init; the constructor does
        # not allocate these). Dense: the ledger is a per-step diagnostic publish, not a
        # sparse-carried state, and 3 fields on an 843k-cell grid are ~10 MB.
        if not hasattr(self, "_p_abs"):
            self._p_abs = ti.field(ti.f32, shape=(self.nx, self.ny, self.nz))
            self._p_rho_g = ti.field(ti.f32, shape=(self.nx, self.ny, self.nz))
            self._p_div = ti.field(ti.f32, shape=(self.nx, self.ny, self.nz))
            self._p_seeded = ti.field(ti.i32, shape=())
            self._p_seeded.fill(0)

    @ti.func
    def _rho_phys(self, i):
        """Physical gas density [kg/m3] = rho_lattice * P0 / (R * T_local).

        Same formula and same scope as ``LBM_ax._core._rho_phys``: the ONE conversion
        of an externally defined physical gas quantity into lattice units. Do NOT use it
        where a physical power is divided by a volumetric heat capacity -- those read the
        LATTICE density, because the scalar field's normalisation defines what its "1"
        is a gas of. With the gas state OFF (default) this is the identity.
        """
        if ti.static(self._gas_p0 > 0.0):
            T = ti.max(self.TF.v_ref + self.TF.S[i] * self.TF.v_scale, EPS)
            return self.rho[i] * self._gas_p0 / (self._gas_R * T)
        return self.rho[i]

    @ti.func
    def pyro_lattice_increment(self, i, drho_phys):
        """Physical gas mass [kg/m3] -> the lattice density increment the injector adds.

        Mirror of ``LBM_ax/_flow.py::pyro_lattice_increment`` (single definition, same
        three arms). Without ``flowProperties.gasState`` this is the identity: 3D's
        ``drho`` is already a lattice increment.
        """
        if ti.static(self._gas_p0 > 0.0):
            if ti.static(self._p_source_density_fixed):
                return drho_phys / ti.max(self._p_rho_g_ref, EPS)
            if ti.static(self._p_source_density_ref):
                return drho_phys / (
                    self._rho_phys(i) / ti.max(self.rho[i], EPS)
                )
            return drho_phys / ti.max(self._rho_phys(i), EPS)
        return drho_phys

    @ti.kernel
    def ab_pressure_evolution_step(self):
        """Publish ``p_abs``, the REAL gas density ``rho_g`` and the dilatation."""
        dx = ti.static(float(self.dx))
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
            ip = ti.min(i[0] + 1, self.nx - 1)
            im = ti.max(i[0] - 1, 0)
            jp = ti.min(i[1] + 1, self.ny - 1)
            jm = ti.max(i[1] - 1, 0)
            kp = ti.min(i[2] + 1, self.nz - 1)
            km = ti.max(i[2] - 1, 0)
            div_u = ((self.v[ip, i[1], i[2]][0] - self.v[im, i[1], i[2]][0])
                     + (self.v[i[0], jp, i[2]][1] - self.v[i[0], jm, i[2]][1])
                     + (self.v[i[0], i[1], kp][2] - self.v[i[0], i[1], km][2])) / (2.0 * dx)
            self._p_div[i] = div_u

    @ti.kernel
    def _pressure_evolution_seed(self):
        """Stamp ``p_abs`` and ``rho_g = p_abs/(R T)`` before the first step."""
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
        self._p_seeded[None] = 1

    def _ensure_pressure_seeded(self) -> None:
        if not getattr(self, "_pres_seeded", False):
            self._pressure_evolution_seed()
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
