"""
LBM_ax._slbm — Simplified LBM (SLBM) for axisymmetric flow.

Role:
    SlbmAxialSolver: distribution-free flow worker (stores only rho and u, rebuilds
    equilibrium from neighbour macro each step). Research path -- the ax combination
    matrix accepts only AB + BGK for verification.
Callers:
    _evolution.py composes it as self.slbm and dispatches to it from step().

*** THE CYLINDRICAL RADIAL WEIGHT IS NOT IMPLEMENTED. *** The implemented update is the
Cartesian ``eff_rho = (1 - omega)*rho_nb + omega*rho_local``: measured shape error
8.4x / 13.6x / 18.8x the AB row at n = 8/12/16 (order ~0.85 vs AB's ~1.9).

*** LANE PARKED. *** The r-ratio form is the volumetric one retired for destroying mass
(-7.5 % inlet-to-outlet flux decay), and a correct strict transformed formulation needs
STORED distributions, which SLBM does not keep. Do NOT un-park the legs on a code change
alone: ``tests/axisym/strict/test_guo2009_slbm_accuracy_gate.py`` is a strict xfail.
"""

import taichi as ti

from ..LBM2D._collision import mrt_collide_D2Q9
from ..util.constant import EPS, INV_POROSITY_MAX, SLBM_TAU_FLOOR
from ..util.flag import BC_FLOW, FLUID_STATE_EQUATION, ForceModel
from ._collision import guo_half_step_velocity


@ti.data_oriented
class SlbmAxialSolver:
    """SLBM solver for axisymmetric flow (no distribution storage).

    Uses Cartesian feq9 (rho, u are physical) and applies NO r-ratio; see module docstring.
    """

    def __init__(self, lb):
        self.LBM = lb

    def step_bgk(self):
        """SLBM single-step (BGK): BC → reconstruct → BGK collide → write ρ,u."""
        lbm = self.LBM
        self._slbm_apply_bc()
        self._step_bgk_kernel()
        lbm._advance_time()
        lbm.tLattice += 1

    @ti.kernel
    def _step_bgk_kernel(self):
        """SLBM BGK kernel — port of LBM2D ``_slbm_flow_point_BGK``.

        Blended-density scheme (mass-conserving by construction): eff_rho = (1-ω)·rho_nb +
        ω·rho_local; then the Guo body force is added and rho, u are recovered.
        """
        for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
            lbm = self.LBM
            # Skip boundary cells — axis (i=0), wall (i=nr-1), inlet (j=0),
            # outlet (j=nz-1) are all handled by _slbm_apply_bc().
            if i < 1 or i >= lbm.nr - 1:
                continue
            if j < 1 or j >= lbm.nz - 1:
                continue
            # Skip solid cells — eps=0 → scale=1e6 amplifies velocity² terms
            # in feq → non-conserving distributions → garbage leaks to fluid
            if lbm.solid[i, j] >= 1:
                continue

            rho_local = lbm.rho[i, j]
            ul = lbm.v_raw[i, j]
            # Pyrolysis mass source (drho) — read + zero once per cell
            drho_local = lbm.drho[i, j]
            lbm.drho[i, j] = 0.0

            # tau = 3*visco + 0.5 -- visco is the KINEMATIC lattice viscosity
            # (AxialFlowSolver._mu_lu). The floor is NOT a tuning knob: reconstruction is
            # unstable for omega > 1 (at nu_lu = 0.02 the pull weight 1-omega is -0.786), but
            # it pins the effective viscosity at 0.18333 LU^2/step, 9.2x the value at
            # nu_lu = 0.02 (host reports when it binds, AxialInput._check_slbm_tau_floor).
            tau = 3.0 * lbm.visco + 0.5
            omega = 1.0 / ti.max(tau, SLBM_TAU_FLOOR)
            eps = 1.0 - lbm.solid[i, j]
            scale = 1.0 / (eps + EPS)
            scale = ti.min(scale, INV_POROSITY_MAX)

            rho_new = 0.0
            rho_u_new = ti.Vector([0.0, 0.0, 0.0])
            for q in ti.static(range(9)):
                ni = i - lbm.e9[q][0]
                nj = j - lbm.e9[q][1]
                # Axial periodic wrap in z
                if nj < 0:
                    nj += lbm.nz
                if nj >= lbm.nz:
                    nj -= lbm.nz
                # Neighbor macro (fallback to local at radial boundary)
                rho_nb = rho_local
                un = ul
                if 0 <= ni < lbm.nr:
                    rho_nb = lbm.rho[ni, nj]
                    un = lbm.v_raw[ni, nj]
                eun = lbm.e9[q].dot(un)
                uvn = un.dot(un)
                invar = 0.0
                if ti.static(lbm.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    invar = lbm.w9[q] * (1.0 + 3.0 * eun + (4.5 * eun * eun - 1.5 * uvn) * scale)
                else:
                    invar = lbm.w9[q] * (1.0 + 3.0 * eun + 4.5 * eun * eun - 1.5 * uvn)
                eff_rho = (1.0 - omega) * rho_nb + omega * rho_local
                f_total = invar * eff_rho
                rho_new += f_total
                rho_u_new += ti.cast(lbm.e9[q], ti.f32) * f_total

            # Pyrolysis mass source: inject for COMPRESSIBLE only (matches LBM2D SLBM).
            if ti.static(lbm.eos == FLUID_STATE_EQUATION.COMPRESSIBLE):
                if drho_local != 0.0:
                    rho_new += drho_local
                    rho_u_new += drho_local * ul

            # Guo body force is a physical momentum source; unlike the volumetric
            # G=r*f paths, SLBM must not multiply it by the local radius.
            if ti.static(lbm.force_term_model == ForceModel.GUO):
                F_body = lbm.ext_f[None]
                guo_margin = 1.0
                if ti.static(not lbm._force_full_weight):
                    guo_margin = 1.0 - 0.5 * omega
                uF = F_body.dot(ul)
                rho_force = rho_new
                for q in ti.static(range(9)):
                    eu = lbm.e9[q].dot(ul)
                    eF = lbm.e9[q].dot(F_body)
                    guo_term = 0.0
                    if ti.static(lbm.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                        guo_term = (
                            guo_margin
                            * lbm.w9[q]
                            * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                        )
                    else:
                        guo_term = (
                            guo_margin
                            * rho_force
                            * lbm.w9[q]
                            * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                        )
                    rho_u_new += ti.cast(lbm.e9[q], ti.f32) * guo_term

            if ti.static(lbm._has_psc):
                # SLBM stores no populations: momentum-level PSC,
                # rho*u += B*rho*(u_s - u)/tau.  The ring-weighted force uses
                # r_lu because the exchange is per cell volume.
                psc_b = lbm.psc.b[i, j]
                if psc_b > 0.0:
                    bid = lbm.psc.body_id[i, j]
                    us = lbm.psc.u_s[i, j]
                    u_cur = rho_u_new / ti.max(rho_new, EPS)
                    us2 = ti.Vector([us[0], us[1], 0.0])
                    d_mom = psc_b * rho_new * (us2 - u_cur) / (3.0 * lbm.visco + 0.5)
                    rho_u_new += d_mom
                    r_lu = lbm.r_field[i] / lbm.dx
                    for c in ti.static(range(2)):
                        ti.atomic_add(
                            lbm.psc.force[bid][c],
                            -(2.0 * ti.math.pi * r_lu) * d_mom[c],
                        )

            lbm.rho[i, j] = ti.max(rho_new, EPS)
            u_raw = rho_u_new / ti.max(rho_new, EPS)
            lbm.v_raw[i, j] = ti.Vector([u_raw[0], u_raw[1], 0.0])
            u_report = u_raw
            if ti.static(lbm._guo_half_step_momentum and lbm.force_term_model == ForceModel.GUO):
                u_report += guo_half_step_velocity(rho_new, lbm.ext_f[None], lbm.eos)
            lbm.v[i, j] = ti.Vector([u_report[0], u_report[1], 0.0])

    @ti.kernel
    def _slbm_apply_bc(self):
        """Apply boundary conditions for SLBM (macro-level only).

        wall (velocity override), axis (u_r=0), periodic (face-pair copy), inlet/outlet.
        """
        lbm = self.LBM
        nr, nz = lbm.nr, lbm.nz

        # Face 0 (left, r=0) and Face 1 (right, r=R)
        for j in range(nz):
            if ti.static(lbm.bc[0] == BC_FLOW.periodic and lbm.bc[1] == BC_FLOW.periodic):
                lbm.rho[0, j] = lbm.rho[nr - 2, j]
                lbm.v_raw[0, j] = lbm.v_raw[nr - 2, j]
                lbm.v[0, j] = lbm.v_raw[0, j]
            else:
                self._slbm_bc_face(0, 0, j)
            if ti.static(lbm.bc[1] == BC_FLOW.periodic and lbm.bc[0] == BC_FLOW.periodic):
                lbm.rho[nr - 1, j] = lbm.rho[1, j]
                lbm.v_raw[nr - 1, j] = lbm.v_raw[1, j]
                lbm.v[nr - 1, j] = lbm.v_raw[nr - 1, j]
            else:
                self._slbm_bc_face(1, nr - 1, j)

        # Face 2 (z=0) and Face 3 (z=top)
        for i in range(1, nr - 1):
            if ti.static(lbm.bc[2] == BC_FLOW.periodic and lbm.bc[3] == BC_FLOW.periodic):
                lbm.rho[i, 0] = lbm.rho[i, nz - 2]
                lbm.v_raw[i, 0] = lbm.v_raw[i, nz - 2]
                lbm.v[i, 0] = lbm.v_raw[i, 0]
            else:
                self._slbm_bc_face(2, i, 0)
            if ti.static(lbm.bc[3] == BC_FLOW.periodic and lbm.bc[2] == BC_FLOW.periodic):
                lbm.rho[i, nz - 1] = lbm.rho[i, 1]
                lbm.v_raw[i, nz - 1] = lbm.v_raw[i, 1]
                lbm.v[i, nz - 1] = lbm.v_raw[i, nz - 1]
            else:
                self._slbm_bc_face(3, i, nz - 1)

    @ti.func
    def _slbm_bc_face(self, face: ti.template(), i, j):
        """Apply BC at a single boundary cell (face: 0=left, 1=right, 2=bottom, 3=top)."""
        lbm = self.LBM
        # Interior neighbour index, inline per branch (ti.static scoping).
        ni = i
        nj = j
        if ti.static(face == 0):
            ni = i + 1
            nj = j
        elif ti.static(face == 1):
            ni = i - 1
            nj = j
        elif ti.static(face == 2):
            ni = i
            nj = j + 1
        else:
            ni = i
            nj = j - 1

        if ti.static(lbm.bc[face] == BC_FLOW.wall):
            lbm.v_raw[i, j] = ti.Vector([lbm.bc_v[face][0], lbm.bc_v[face][1], 0.0])
            lbm.v[i, j] = lbm.v_raw[i, j]
            lbm.rho[i, j] = lbm.rho[ni, nj]
        elif ti.static(lbm.bc[face] == BC_FLOW.axis):
            lbm.rho[i, j] = lbm.rho[ni, nj]
            u_raw = lbm.v_raw[ni, nj]
            u_raw[0] = 0.0
            lbm.v_raw[i, j] = u_raw
            lbm.v[i, j] = u_raw
        elif ti.static(lbm.bc[face] == BC_FLOW.inlet or lbm.bc[face] == BC_FLOW.inlet_flow):
            lbm.rho[i, j] = lbm.bc_rho[face]
            # velocityProfile: per-cell profile overrides bc_v; i is the radius index.
            if lbm.v_bc_profile_active[face] != 0:
                lbm.v_raw[i, j] = lbm.v_bc_profile[face][i]
            else:
                lbm.v_raw[i, j] = ti.Vector([lbm.bc_v[face][0], lbm.bc_v[face][1], 0.0])
            lbm.v[i, j] = lbm.v_raw[i, j]
        elif ti.static(lbm.bc[face] == BC_FLOW.outlet):
            lbm.rho[i, j] = lbm.bc_rho[face]
            lbm.v_raw[i, j] = lbm.v_raw[ni, nj]
            lbm.v[i, j] = lbm.v_raw[i, j]
        elif ti.static(lbm.bc[face] == BC_FLOW.outlet_convective):
            lbm.rho[i, j] = lbm.rho[ni, nj]
            lbm.v_raw[i, j] = lbm.v_raw[ni, nj]
            lbm.v[i, j] = lbm.v_raw[i, j]
        elif ti.static(lbm.bc[face] == BC_FLOW.symmetric):
            lbm.rho[i, j] = lbm.rho[ni, nj]
            u_raw = lbm.v_raw[ni, nj]
            if ti.static(face <= 1):
                u_raw[0] = 0.0
            else:
                u_raw[1] = 0.0
            lbm.v_raw[i, j] = u_raw
            lbm.v[i, j] = u_raw
        # periodic: handled by caller

    def step_mrt(self):
        """SLBM single-step (MRT): reconstruct → MRT collide → BC."""
        lbm = self.LBM
        self._step_mrt_kernel()
        self._slbm_apply_bc()
        lbm._advance_time()
        lbm.tLattice += 1

    @ti.kernel
    def _step_mrt_kernel(self):
        """SLBM MRT kernel — blended-density reconstruction + MRT collision (= BGK path,
        then full MRT via mrt_collide_D2Q9; Guo force added post-collision).
        """
        for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
            lbm = self.LBM
            # Skip boundary cells -- handled by _slbm_apply_bc().
            if i < 1 or i >= lbm.nr - 1:
                continue
            if j < 1 or j >= lbm.nz - 1:
                continue
            # Skip solid cells -- eps=0 -> scale=1e6 amplifies velocity² terms in feq.
            if lbm.solid[i, j] >= 1:
                continue

            rho_local = lbm.rho[i, j]
            ul = lbm.v_raw[i, j]
            # Pyrolysis mass source (drho) — read + zero once per cell
            drho_local = lbm.drho[i, j]
            lbm.drho[i, j] = 0.0
            eps = 1.0 - lbm.solid[i, j]
            scale = 1.0 / (eps + EPS)
            scale = ti.min(scale, INV_POROSITY_MAX)
            # tau = 3*visco + 0.5 (same kinematic form as AB/AA BGK). `tau` goes UNCAPPED to
            # the MRT collide while `omega` (neighbour-blend weight, Guo trapezoidal margin) is
            # CAPPED: the two relaxation parameters disagree and which wins depends on
            # mrt_collide_D2Q9's internals. Registered, not unified (that changes results).
            tau = 3.0 * lbm.visco + 0.5
            omega = 1.0 / ti.max(tau, SLBM_TAU_FLOOR)

            # Blended-density reconstruction (mass-conserving, same as BGK)
            f_local = ti.Vector([0.0] * 9)
            rho_new = 0.0
            rho_u_new = ti.Vector([0.0, 0.0, 0.0])
            for q in ti.static(range(9)):
                ni = i - lbm.e9[q][0]
                nj = j - lbm.e9[q][1]
                if nj < 0:
                    nj += lbm.nz
                if nj >= lbm.nz:
                    nj -= lbm.nz
                rho_nb = rho_local
                un = ul
                if 0 <= ni < lbm.nr:
                    rho_nb = lbm.rho[ni, nj]
                    un = lbm.v_raw[ni, nj]
                eun = lbm.e9[q].dot(un)
                uvn = un.dot(un)
                invar = 0.0
                if ti.static(lbm.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    invar = lbm.w9[q] * (1.0 + 3.0 * eun + (4.5 * eun * eun - 1.5 * uvn) * scale)
                else:
                    invar = lbm.w9[q] * (1.0 + 3.0 * eun + 4.5 * eun * eun - 1.5 * uvn)
                eff_rho = (1.0 - omega) * rho_nb + omega * rho_local
                f_local[q] = invar * eff_rho
                rho_new += f_local[q]
                rho_u_new += ti.cast(lbm.e9[q], ti.f32) * f_local[q]

            # Recover pre-collision velocity
            ux = rho_u_new[0] / ti.max(rho_new, EPS)
            uy = rho_u_new[1] / ti.max(rho_new, EPS)

            # MRT collision
            f_collided = mrt_collide_D2Q9(
                f_local, rho_new, ux, uy, tau, eps, 0.0, lbm.s_mrt, lbm.eos, lbm.e9, lbm.w9,
                ti.f32,
            )

            # Guo force + recover ρ,u
            if ti.static(lbm.force_term_model == ForceModel.GUO):
                F_body = lbm.ext_f[None]
                guo_margin = 1.0
                if ti.static(not lbm._force_full_weight):
                    guo_margin = 1.0 - 0.5 * omega
                v_local = ti.Vector([ux, uy, 0.0])
                uF = F_body.dot(v_local)
                rho_force = rho_new
                rho_u_new = ti.Vector([0.0, 0.0, 0.0])
                rho_new = 0.0
                for q in ti.static(range(9)):
                    fq = f_collided[q]
                    eu = lbm.e9[q].dot(v_local)
                    eF = lbm.e9[q].dot(F_body)
                    guo_term = 0.0
                    if ti.static(lbm.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                        guo_term = (
                            guo_margin
                            * lbm.w9[q]
                            * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                        )
                    else:
                        guo_term = (
                            guo_margin
                            * rho_force
                            * lbm.w9[q]
                            * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                        )
                    fq += guo_term
                    rho_new += fq
                    rho_u_new += ti.cast(lbm.e9[q], ti.f32) * fq
            else:
                rho_new = 0.0
                rho_u_new = ti.Vector([0.0, 0.0, 0.0])
                for q in ti.static(range(9)):
                    rho_new += f_collided[q]
                    rho_u_new += ti.cast(lbm.e9[q], ti.f32) * f_collided[q]

            # Pyrolysis mass source: inject for COMPRESSIBLE only (matches LBM2D SLBM).
            if ti.static(lbm.eos == FLUID_STATE_EQUATION.COMPRESSIBLE):
                if drho_local != 0.0:
                    rho_new += drho_local
                    rho_u_new += drho_local * ul

            lbm.rho[i, j] = ti.max(rho_new, EPS)
            u_raw = rho_u_new / ti.max(rho_new, EPS)
            lbm.v_raw[i, j] = ti.Vector([u_raw[0], u_raw[1], 0.0])
            u_report = u_raw
            if ti.static(lbm._guo_half_step_momentum and lbm.force_term_model == ForceModel.GUO):
                u_report += guo_half_step_velocity(rho_new, lbm.ext_f[None], lbm.eos)
            lbm.v[i, j] = ti.Vector([u_report[0], u_report[1], 0.0])
