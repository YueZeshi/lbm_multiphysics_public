"""LBM2D temperature interface heat: solid/gas face flux and fixed-temperature walls.

Role:
    LBM2DInterfaceHeat: hosts the face-centred temperature exchange channel
    between gas cells (solid < 1) and pure-solid cells (solid >= 1), the optional
    gas/solid series contact resistance (``thermalPropertiesSolid.interfaceConductance:
    series``, OI-15), and the fixed-temperature wall (``geometry.<zone>.fixedWall``)
    reservoir fields + stamping kernel for LBM2D. Mirrors the LBM3D
    ``_solid_face_heat`` / ``_apply_solid_interface_flux`` /
    ``_stamp_fixed_wall_temperature`` trio so the three formats share one
    arithmetic (R13) instead of 2D silently lacking a face channel.
Callers:
    LBM2DSolver inherits this mixin; ``LBM2DBase._init_fields`` allocates the
    fields, ``LBM2DInitialization.init_simulation`` refreshes the wall
    temperature after init, ``LBM2DEvolution._step_ab/_step_aa`` launch
    ``_stamp_fixed_wall_temperature`` / ``apply_solid_interface_flux`` after the
    scalar macro recovery, and ``app._load_fixed_wall_temperature`` drives
    ``set_fixed_wall_temperature``.
"""

import numpy as np
import taichi as ti

from ..common._thermal_base import (
    analytic_exchange_heat,
    analytic_wall_heat,
    series_interface_factor,
)
from ..util.constant import EPS
from ..util.flag import STREAMING_MODEL
from ._core import LBM2DBase


class LBM2DInterfaceHeat(LBM2DBase):
    """Face heat flux between gas and pure-solid cells + fixed-temperature walls."""

    def _init_interface_heat_fields(self):
        """Allocate the fixed-wall bookkeeping (dense, like ``solid``)."""
        self.is_fixed_wall = ti.field(ti.i8, shape=(self.nx, self.ny, self.nz))
        self.fixed_wall_temperature = ti.field(float, shape=())
        self._fixed_wall_count = 0
        self._fixed_wall_k = 0.0
        self._solid_face_exchange = None

    def _refresh_fixed_wall_temperature(self):
        """Write the normalised pinned temperature (3D parity, ``_initialize``)."""
        if self._fixed_wall_count <= 0:
            return
        self.fixed_wall_temperature[None] = (
            self._fixed_wall_k - self.TS.v_ref
        ) / self.TS.v_scale

    def set_fixed_wall_temperature(self, wall_temperature, mask=None) -> int:
        """Pin the solid cells selected by ``mask`` at ``wall_temperature`` [K].

        The flagged cells become reservoirs: they do not solve the solid energy
        equation (heat capacity = infinite) and are re-stamped every macro step
        as a gas-side temperature boundary. Cells covered by ``wall_mask`` are
        excluded -- a wall BC face is already a boundary and stamping it would
        double-book the same heat.

        Returns the number of flagged cells; a mask matching no solid cell is a
        loud error (R16) because it silently means "fixedWall does nothing".
        """
        if not self.temperature:
            raise ValueError(
                "geometry.<zone>.fixedWall requires a temperature module "
                "(thermalPropertiesFluid/thermalPropertiesSolid); the solved "
                "case has no temperature field."
            )
        wall_k = float(wall_temperature)
        if not np.isfinite(wall_k) or wall_k <= 0.0:
            raise ValueError(
                "geometry.<zone>.fixedWall must be a plain Kelvin temperature "
                f"(> 0), got {wall_temperature!r}."
            )
        solid = self.solid.to_numpy()
        wall = self.wall_mask.to_numpy()
        if mask is None:
            zone = solid >= 1.0
        else:
            zone_arr = np.asarray(mask)
            if zone_arr.shape != solid.shape:
                raise ValueError(
                    "geometry.<zone>.fixedWall mask shape "
                    f"{zone_arr.shape} does not match the solid mask "
                    f"{solid.shape}."
                )
            zone = zone_arr > 0.5
        flag = zone & (solid >= 1.0) & (wall < 1.0)
        n = int(flag.sum())
        if n == 0:
            raise ValueError(
                f"geometry.<zone>.fixedWall at {wall_k:g} K covers no solid "
                "cell inside the domain: a boundary-condition face is already "
                "a wall (excluded), and fixedWall only pins interior solid."
            )
        self.is_fixed_wall.from_numpy(flag.astype(np.int8))
        self._fixed_wall_k = wall_k
        self._fixed_wall_count = n
        self._refresh_fixed_wall_temperature()
        return n

    def _ensure_solid_face_exchange(self):
        """Host census: is there any non-wall solid cell facing a gas cell?

        Cached like LBM3D; when False the interface kernel is not launched, so
        solids with no gas-facing face stay bit-identical.
        """
        if self._solid_face_exchange is not None:
            return self._solid_face_exchange
        solid = self.solid.to_numpy()
        fixed = self.is_fixed_wall.to_numpy()
        walls = (solid >= 1.0) & (fixed == 0)
        gas = solid < 1.0
        hit = np.zeros(gas.shape, dtype=bool)
        for axis in range(2):
            for shift in (-1, 1):
                hit |= np.roll(walls, shift, axis=axis)
        self._solid_face_exchange = bool(np.any(hit & gas))
        return self._solid_face_exchange

    @ti.func
    def _solid_face_heat(self, gas_idx, solid_idx):
        """One gas/solid face: return (q, C_gas, C_solid) in J per unit depth.

        ``q`` is positive when the gas is hotter (the gas then loses it). Both
        capacities are cell heat capacities per unit depth so the analytic
        update's ``a = dt*hA*(1/C_g + 1/C_s)`` stays dimensionless.
        """
        _cv_g = self.TF.volumetric_heat_capacity(gas_idx)
        _alpha_g = self.TF.diff_coefficient(gas_idx) * self.dx * self.dx / self.dt
        _c_g = _cv_g * self.dx * self.dx
        _c_s = self.TS.volumetric_heat_capacity(solid_idx) * self.dx * self.dx
        # h = 2 k_g / dx on a face of area dx (per unit depth): hA = 2 k_g.
        _h_a = 2.0 * _alpha_g * _cv_g
        if ti.static(self._solid_interface_series):
            # series gas/solid half-cell resistance: h = h_gas * k_s/(k_g+k_s)
            _h_a *= series_interface_factor(_alpha_g * _cv_g, self.TS.conductivity(solid_idx))
        _q = analytic_exchange_heat(
            self.TF.physical_value(self.TF.S[gas_idx])
            - self.TS.physical_value(self.TS.S[solid_idx]),
            _h_a,
            self.dt,
            _c_g,
            _c_s,
        )
        return ti.Vector([_q, _c_g, _c_s])

    @ti.kernel
    def apply_solid_interface_flux(self):
        """Book the solid/gas face heat into both ``dS`` ledgers (energy exact).

        Gas cells and solid cells are handled by the same kernel without any
        cross-cell write, mirroring the LBM3D kernel. The solid-side role is
        skipped for fixed-wall cells (they are reservoirs: stamped instead).
        """
        if ti.static(self.temperature):
            for i in ti.grouped(self.rho):
                if self.solid[i] < 1.0:
                    for q in ti.static(range(1, 5)):
                        ip = i + self.e5[q]
                        if (ip[0] >= 0 and ip[0] < self.nx
                                and ip[1] >= 0 and ip[1] < self.ny):
                            if (self.solid[ip] >= 1.0
                                    and self.is_fixed_wall[ip] == 0):
                                ex = self._solid_face_heat(i, ip)
                                self.TF.dS[i] -= ex[0] / (
                                    ti.max(ex[1], EPS) * self.TF.v_scale
                                )
                else:
                    if self.is_fixed_wall[i] == 0:
                        for q in ti.static(range(1, 5)):
                            ip = i + self.e5[q]
                            if (ip[0] >= 0 and ip[0] < self.nx
                                    and ip[1] >= 0 and ip[1] < self.ny):
                                if self.solid[ip] < 1.0:
                                    ex = self._solid_face_heat(ip, i)
                                    self.TS.dS[i] += ex[0] / (
                                        ti.max(ex[2], EPS) * self.TS.v_scale
                                    )

    @ti.kernel
    def _stamp_fixed_wall_temperature(self):
        """Re-pin fixed-wall cells and inject their heat into adjacent gas cells.

        Runs after the scalar macro recovery, mirroring LBM3D: the wall cell's
        ``S`` and D2Q5 populations are overwritten with the wall temperature and
        every adjacent gas cell receives the analytic wall flux for the faces it
        shares with a pinned cell (one face mode: gas side only).
        """
        if ti.static(self.temperature):
            s_wall = self.fixed_wall_temperature[None]
            wall_phys = self.TS.v_ref + s_wall * self.TS.v_scale
            for i in ti.grouped(self.rho):
                if self.is_fixed_wall[i] == 1:
                    self.TS.S[i] = s_wall
                    for q in ti.static(range(5)):
                        self.TS.g_comp[q][i[0], i[1]] = self.TS.geq5(
                            q, s_wall, i[0], i[1], i[2]
                        )
                    if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                        # AB macro recovery reads G_comp first: keep it in sync
                        # with the pinned populations so the next step decodes
                        # exactly s_wall instead of the stale buffer.
                        for q in ti.static(range(5)):
                            self.TS.G_comp[q][i[0], i[1]] = self.TS.geq5(
                                q, s_wall, i[0], i[1], i[2]
                            )
                elif self.solid[i] < 1.0:
                    n_wall = 0
                    for q in ti.static(range(1, 5)):
                        ip = i + self.e5[q]
                        if (ip[0] >= 0 and ip[0] < self.nx
                                and ip[1] >= 0 and ip[1] < self.ny):
                            if self.is_fixed_wall[ip] == 1:
                                n_wall += 1
                    if n_wall > 0:
                        _cv = self.TF.volumetric_heat_capacity(i)
                        _alpha = self.TF.diff_coefficient(i) * self.dx * self.dx / self.dt
                        _c_g = _cv * self.dx * self.dx
                        # one shared face per pinned 4-neighbour: hA = 2 k_g each
                        _h_a = 2.0 * _alpha * _cv * n_wall
                        _q = analytic_wall_heat(
                            self.TF.physical_value(self.TF.S[i]) - wall_phys,
                            _h_a,
                            self.dt,
                            _c_g,
                        )
                        self.TF.dS[i] -= _q / (ti.max(_c_g, EPS) * self.TF.v_scale)

    def _boundary_heat_post_step(self):
        """Stamp fixed walls and book the resolved solid/gas face channel.

        Called at the end of `_step_ab`/`_step_aa` (after the scalar macro
        recovery, so `S` is final for the step) and kept out of the step
        pipelines so their complexity stays below the gate. A no-op on pure
        flow runs; matches LBM3D's order (stamp before the interface flux).
        """
        if not self.temperature:
            return
        if self._fixed_wall_count > 0:
            self._stamp_fixed_wall_temperature()
        if self._ensure_solid_face_exchange():
            self.apply_solid_interface_flux()
