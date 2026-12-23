"""LBM2D step sources — AB scalar collision+streaming + macro recovery.

Role:
    LBM2DStepSources mixin: the AB scalar kernels split out of _evolution.py
    (task B3) -- scalar collide + stream, macro recovery, solid-phase
    streaming. Kernels only; the dispatch stays in _evolution.py.
Callers:
    __init__.py (first base of LBM2DSolver, so its methods resolve ahead of
    the evolution mixin).

Provides step_ab_scalar_sources / step_ab_macro_scalar (@ti.kernel) plus the
_split_chemistry_*, _split_temperature_* and _split_macro_* helpers (@ti.func).
"""
import taichi as ti

from ..common._thermal_base import analytic_exchange_heat, quartic_exchange
from ..util.constant import EPS, RHO_INVENTORY_FLOOR, SIGMA, TAU_SCALAR_MIN
from ..util.flag import BC, BC_FLOW, COLLISION_MODEL, RADIATION_MODEL
from . import _collision as collision
from ._core import LBM2DBase


class LBM2DStepSources(LBM2DBase):
    """AB scalar source terms — chemistry collision/streaming + temperature macro recovery."""

    @ti.func
    def _periodic_wrap(self, neighbor):
        ip = neighbor
        wrapped = 0
        if ti.static(self.bc[0] == BC_FLOW.periodic and self.bc[1] == BC_FLOW.periodic):
            if ip[0] < 0:
                ip = ti.Vector([ip[0] + self.nx, ip[1], ip[2]])
                wrapped = 1
            elif ip[0] >= self.nx:
                ip = ti.Vector([ip[0] - self.nx, ip[1], ip[2]])
                wrapped = 1
        if ti.static(self.bc[2] == BC_FLOW.periodic and self.bc[3] == BC_FLOW.periodic):
            if ip[1] < 0:
                ip = ti.Vector([ip[0], ip[1] + self.ny, ip[2]])
                wrapped = 1
            elif ip[1] >= self.ny:
                ip = ti.Vector([ip[0], ip[1] - self.ny, ip[2]])
                wrapped = 1
        return ip, wrapped

    @ti.func
    def _species_density_gradient(self, i):
        """Old-rho lattice gradient: centered, one-sided, or zero if isolated.
        """
        gradient = ti.Vector([0.0, 0.0, 0.0])
        for axis in ti.static(range(2)):
            left = i
            right = i
            left[axis] -= 1
            right[axis] += 1
            left, unused_l = self._periodic_wrap(left)
            right, unused_r = self._periodic_wrap(right)
            valid_l = (left[0] >= 0 and left[0] < self.nx
                       and left[1] >= 0 and left[1] < self.ny)
            valid_r = (right[0] >= 0 and right[0] < self.nx
                       and right[1] >= 0 and right[1] < self.ny)
            if valid_l:
                valid_l = self.solid[left] < 1
            if valid_r:
                valid_r = self.solid[right] < 1
            if valid_l and valid_r:
                gradient[axis] = 0.5 * (self.rho[right] - self.rho[left])
            elif valid_r:
                gradient[axis] = self.rho[right] - self.rho[i]
                far = i
                far[axis] += 2
                far, unused_far = self._periodic_wrap(far)
                if 0 <= far[0] < self.nx and 0 <= far[1] < self.ny:
                    if self.solid[far] < 1 and far[axis] != i[axis]:
                        gradient[axis] = 0.5 * (-3.0 * self.rho[i] + 4.0 * self.rho[right] - self.rho[far])
            elif valid_l:
                gradient[axis] = self.rho[i] - self.rho[left]
                far = i
                far[axis] -= 2
                far, unused_far = self._periodic_wrap(far)
                if 0 <= far[0] < self.nx and 0 <= far[1] < self.ny:
                    if self.solid[far] < 1 and far[axis] != i[axis]:
                        gradient[axis] = 0.5 * (3.0 * self.rho[i] - 4.0 * self.rho[left] + self.rho[far])
        return gradient

    @ti.func
    def _porous_R_gradient(self, i):
        """R=eps*rho_g lattice gradient: same stencil as the rho gradient but on
        the prescribed porous inventory (carries both rho_g and eps gradients)."""
        gradient = ti.Vector([0.0, 0.0, 0.0])
        for axis in ti.static(range(2)):
            left = i
            right = i
            left[axis] -= 1
            right[axis] += 1
            left, unused_l = self._periodic_wrap(left)
            right, unused_r = self._periodic_wrap(right)
            valid_l = (left[0] >= 0 and left[0] < self.nx
                       and left[1] >= 0 and left[1] < self.ny)
            valid_r = (right[0] >= 0 and right[0] < self.nx
                       and right[1] >= 0 and right[1] < self.ny)
            if valid_l:
                valid_l = self.solid[left] < 1
            if valid_r:
                valid_r = self.solid[right] < 1
            if valid_l and valid_r:
                gradient[axis] = 0.5 * (self.porous_R[right] - self.porous_R[left])
            elif valid_r:
                gradient[axis] = self.porous_R[right] - self.porous_R[i]
                far = i
                far[axis] += 2
                far, unused_far = self._periodic_wrap(far)
                if 0 <= far[0] < self.nx and 0 <= far[1] < self.ny:
                    if self.solid[far] < 1 and far[axis] != i[axis]:
                        gradient[axis] = 0.5 * (-3.0 * self.porous_R[i]
                                                + 4.0 * self.porous_R[right]
                                                - self.porous_R[far])
            elif valid_l:
                gradient[axis] = self.porous_R[i] - self.porous_R[left]
                far = i
                far[axis] -= 2
                far, unused_far = self._periodic_wrap(far)
                if 0 <= far[0] < self.nx and 0 <= far[1] < self.ny:
                    if self.solid[far] < 1 and far[axis] != i[axis]:
                        gradient[axis] = 0.5 * (3.0 * self.porous_R[i]
                                                - 4.0 * self.porous_R[left]
                                                + self.porous_R[far])
        return gradient

    @ti.func
    def _species_gradient(self, specie: ti.template(), i):
        """Lattice gradient of the stored mass fraction S with the stencil of
        _species_density_gradient: centered, second-order one-sided at open
        boundaries, zero when isolated."""
        gradient = ti.Vector([0.0, 0.0, 0.0])
        for axis in ti.static(range(2)):
            left = i
            right = i
            left[axis] -= 1
            right[axis] += 1
            left, unused_l = self._periodic_wrap(left)
            right, unused_r = self._periodic_wrap(right)
            valid_l = (left[0] >= 0 and left[0] < self.nx
                       and left[1] >= 0 and left[1] < self.ny)
            valid_r = (right[0] >= 0 and right[0] < self.nx
                       and right[1] >= 0 and right[1] < self.ny)
            if valid_l:
                valid_l = self.solid[left] < 1
            if valid_r:
                valid_r = self.solid[right] < 1
            if valid_l and valid_r:
                gradient[axis] = 0.5 * (
                    specie.S[right] - specie.S[left])
            elif valid_r:
                here = specie.S[i]
                right_v = specie.S[right]
                gradient[axis] = right_v - here
                far = i
                far[axis] += 2
                far, unused_far = self._periodic_wrap(far)
                if 0 <= far[0] < self.nx and 0 <= far[1] < self.ny:
                    if self.solid[far] < 1 and far[axis] != i[axis]:
                        gradient[axis] = 0.5 * (
                            -3.0 * here + 4.0 * right_v
                            - specie.S[far])
            elif valid_l:
                here = specie.S[i]
                left_v = specie.S[left]
                gradient[axis] = here - left_v
                far = i
                far[axis] -= 2
                far, unused_far = self._periodic_wrap(far)
                if 0 <= far[0] < self.nx and 0 <= far[1] < self.ny:
                    if self.solid[far] < 1 and far[axis] != i[axis]:
                        gradient[axis] = 0.5 * (
                            3.0 * here - 4.0 * left_v
                            + specie.S[far])
        return gradient

    @ti.func
    def _effective_species_diffusivity(self, specie: ti.template(), i):
        """Lattice D the collision actually sees (porous bulk basis converted)."""
        d_lu = specie.diff_coefficient(i)
        if ti.static(self.species_diffusion_form == "mass_fraction_porous"):
            if ti.static(self._porous_diffusion_basis == "bulk"):
                d_lu = d_lu / ti.max(self.porous_eps[i], EPS)
        return d_lu

    @ti.func
    def _species_correction_velocity(self, i):
        """u_c, the common velocity that makes the diffusive mass fluxes sum to zero.

        concentration (J_i = -D_i grad C_i):  u_c = sum_j D_j grad C_j / rho
        mass_fraction (J_i = -rho D_i grad Y_i): u_c = sum_j D_j grad Y_j

        Every non-FIX species enters, the dependent inert included: its Y is the
        complement, so its gradient is minus the active sum and the identity
        stays exact for the N-1 independent species equations.
        """
        uc = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.species_diffusion_form == "concentration"):
            # grad(C) = rho grad(S) + S grad(rho), then normalize by rho.
            rho_local = self.rho[i]
            grad_rho = self._species_density_gradient(i)
            for sp in ti.static(list(self.species)):
                if ti.static(not sp.fix):
                    uc += self._effective_species_diffusivity(sp, i) * (
                        rho_local * self._species_gradient(sp, i)
                        + sp.S[i] * grad_rho)
            uc *= 1.0 / ti.max(rho_local, EPS)
        else:
            for sp in ti.static(list(self.species)):
                if ti.static(not sp.fix):
                    uc += self._effective_species_diffusivity(sp, i) * self._species_gradient(
                        sp, i)
        return uc

    @ti.func
    def _validate_chem_ledger(self, i):
        """dS ↔ drho ledger check on active chemistry steps.
        External bulk-mass injection (all gas dS zero, inert dS zero, drho
        nonzero) is a legal pure flow-ledger move for both mass_fraction forms
        (porous_species_volume_contract.md, flag-4 scope): the delayed-chemistry
        gate keeps drho pending across inactive steps and the activating step
        consumes it flow-side only. Every other mismatch still sets flag 4, and a
        nonzero inert source is never accepted."""
        source = 0.0
        source_scale = 0.0
        for sp in ti.static(list(self.species)):
            if ti.static(not sp.fix and not sp.isInert):
                source += sp.dS[i]
                source_scale += ti.abs(sp.dS[i])
        external = (source == 0.0 and self.drho[i] != 0.0
                    and self.inertSpecie.dS[i] == 0.0)
        if (not external
                and (ti.abs(source - self.drho[i]) > 1e-6 * ti.max(1e-12, ti.max(source_scale, ti.abs(self.drho[i])))
                     or ti.math.isnan(source) or ti.math.isinf(source)
                     or ti.math.isnan(self.drho[i]) or ti.math.isinf(self.drho[i])
                     or self.inertSpecie.dS[i] != 0.0)):
            ti.atomic_or(self._species_transport_error[None], 4)

    @ti.func
    def _validate_species_fluid_point(self, i):
        """Fluid-cell branch of the species transport validation."""
        for axis in ti.static(range(3)):
            if ti.math.isnan(self.v[i][axis]) or ti.math.isinf(self.v[i][axis]):
                ti.atomic_or(self._species_transport_error[None], 8)
        if self.v[i][2] != 0.0:
            ti.atomic_or(self._species_transport_error[None], 8)
        # Porous mode: R=eps*rho_g is the capacity; flow rho is not.
        capacity = self.rho[i]
        if ti.static(self.species_diffusion_form == "mass_fraction_porous"):
            capacity = self.porous_R[i]
        if capacity <= 0.0 or ti.math.isnan(capacity) or ti.math.isinf(capacity):
            ti.atomic_or(self._species_transport_error[None], 1)
        total = 0.0
        for sp in ti.static(list(self.species)):
            if ti.static(not sp.fix and not sp.isInert):
                phi = 0.0
                for q in ti.static(range(5)):
                    population = ti.static(sp.g_comp[q])[i[0], i[1]]
                    phi += population
                    if population < 0.0 or ti.math.isnan(population) or ti.math.isinf(population):
                        ti.atomic_or(self._species_transport_error[None], 32)
                total += phi
                if phi < 0.0 or ti.math.isnan(phi) or ti.math.isinf(phi):
                    ti.atomic_or(self._species_transport_error[None], 2)
        if total > capacity or ti.math.isnan(total):
            ti.atomic_or(self._species_transport_error[None], 2)
        if self._chem_active[None]:
            self._validate_chem_ledger(i)

    @ti.func
    def _validate_species_solid_point(self, i):
        """Solid-cell branch: passive impermeable solids are supported; reactive
        solid release uses a different legacy inventory convention (not certified)."""
        if ti.static(len(self.reactions.reactions) > 0):
            ti.atomic_or(self._species_transport_error[None], 16)
        for sp in ti.static(list(self.species)):
            if sp.dS[i] != 0.0:
                ti.atomic_or(self._species_transport_error[None], 16)
            if ti.static(sp.fix):
                if sp.S[i] != 0.0:
                    ti.atomic_or(self._species_transport_error[None], 16)
            elif ti.static(not sp.isInert):
                for q in ti.static(range(5)):
                    if ti.static(sp.g_comp[q])[i[0], i[1]] != 0.0:
                        ti.atomic_or(self._species_transport_error[None], 16)

    @ti.kernel
    def _validate_species_transport_state(self):
        for i in ti.grouped(self.rho):
            if self.solid[i] < 1:
                self._validate_species_fluid_point(i)
            else:
                self._validate_species_solid_point(i)

    @ti.func
    def _split_chemistry_collide(self, specie: ti.template(), i, v_local, u_corr):
        """AB D2Q5 collision for one species (subcycle-aware dS) → collided distribution."""
        g_local = ti.Vector([0.0] * 5)
        phi_local = 0.0
        for q in ti.static(range(5)):
            g_local[q] = ti.static(specie.g_comp[q])[i[0], i[1]]
            phi_local += g_local[q]
        g_collided = ti.Vector([0.0] * 5)
        # When chemistry subcycle skips, dS=0 (pure advection-diffusion)
        dS_active = specie.dS[i]
        if self._chem_active[None] == 0:
            dS_active = 0.0
        # Porous mode advects with u=q/eps and relaxes on the pore-basis
        # diffusivity (bulk input converted Dp=Deff/eps); non-porous modes keep
        # the flow velocity and specie.tau(i).
        u_coll = v_local
        tau_local = specie.tau(i)
        if ti.static(self.species_diffusion_form == "mass_fraction_porous"):
            d_lu = specie.diff_coefficient(i)
            if ti.static(self._porous_diffusion_basis == "bulk"):
                d_lu = d_lu / ti.max(self.porous_eps[i], EPS)
            # Same TAU_SCALAR_MIN floor as ScalarField.tau ⇒ ω ≤ OMEGA_SCALAR_MAX.
            tau_local = ti.max(3.0 * d_lu + 0.5, TAU_SCALAR_MIN)
            u_coll = self.porous_u[i]
        # The correction velocity is part of the advective velocity seen by the
        # equilibrium: it carries the diffusive mass-flux imbalance with the
        # same higher moments as an advective term (an explicit linear source
        # was measurably worse: ratio-100 mixture error 6.5 vs 0.198, blob NaN).
        u_coll += u_corr
        if ti.static(self.collision_model == COLLISION_MODEL.MRT
                    or self._scalar_mrt5):
            g_collided = collision.mrt_collide_D2Q5(
                g_local, phi_local, u_coll,
                tau_local, dS_active,
                self.w5, self.e5, self.M5, self.invM5,
                specie.s_mrt_q5,
                ti.static(specie._mrt_local_flux_rate),
            )
        else:
            g_collided = collision.bgk_collide_D2Q5(
                g_local, phi_local, u_coll,
                tau_local, dS_active,
                self.w5, self.e5,
            )
        if ti.static(self.species_diffusion_form in ("mass_fraction",
                                                     "mass_fraction_porous")):
            # Zero zeroth moment; first moment B=cs2*Y*grad(capacity density), which
            # matches the collision relaxation ⇒ D_eff*Y*grad(R) at CE order.
            # tau_local is floored at TAU_SCALAR_MIN at its sources, so no clamp.
            omega = 1.0 / tau_local
            # Pre-declared: Taichi hides vars declared inside ti.static branches.
            y_local = 0.0
            gradient = ti.Vector([0.0, 0.0, 0.0])
            if ti.static(self.species_diffusion_form == "mass_fraction_porous"):
                y_local = phi_local / ti.max(self.porous_R[i], EPS)
                gradient = self._porous_R_gradient(i)
            else:
                y_local = phi_local / ti.max(self.rho[i], EPS)
                gradient = self._species_density_gradient(i)
            for q in ti.static(range(5)):
                g_collided[q] += ((1.0 - 0.5 * omega) * self.w5[q]
                                 * y_local * self.e5[q].dot(gradient))
            # Preserve the prescribed zeroth moment despite f32 force/eq sums.
            moving = 0.0
            for q in ti.static(range(1, 5)):
                moving += g_collided[q]
            g_collided[0] = (phi_local + dS_active) - moving
            for q in ti.static(range(5)):
                if g_collided[q] < 0.0 or ti.math.isnan(g_collided[q]) or ti.math.isinf(g_collided[q]):
                    ti.atomic_or(self._species_transport_error[None], 32)
        else:
            # clip 只在 moving 槽（k≥1）上做：对 k=0 自剪（翻倍再置零）= 注入 |g₀|
            # （物种 AB blob 实测 +0.855 %）；rest 槽负值如实保留。
            for k in ti.static(range(1, 5)):
                if g_collided[k] < 0.0:
                    g_collided[0] += g_collided[k]
                    g_collided[k] = 0.0
        return g_collided

    @ti.func
    def _split_chemistry_stream(self, specie: ti.template(), i, g_collided):
        """AB D2Q5 streaming for one species (periodic wrap + solid/noSlip bounce-back)."""
        for k in ti.static(range(5)):
            neighbor = i + self.e5[k]
            if (neighbor[0] >= 0 and neighbor[0] < self.nx
                    and neighbor[1] >= 0 and neighbor[1] < self.ny):
                ip = neighbor
                if self.solid[ip] < 1:
                    ti.static(specie.G_comp[k])[ip[0], ip[1]] = g_collided[k]
                else:
                    ti.static(specie.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]
            else:
                ip, wrapped = self._periodic_wrap(neighbor)
                if wrapped and self.solid[ip] < 1:
                    ti.static(specie.G_comp[k])[ip[0], ip[1]] = g_collided[k]
                else:
                    if ti.static(self.species_diffusion_form in ("mass_fraction",
                                                                 "mass_fraction_porous")):
                        if wrapped:
                            ti.static(specie.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]
                    if neighbor[0] < 0:
                        if ti.static(specie.BC[0] == BC.noSlip
                                     or specie.BC[0] == BC.zeroGradient):
                            ti.static(specie.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]
                    elif neighbor[0] >= self.nx:
                        if ti.static(specie.BC[1] == BC.noSlip
                                     or specie.BC[1] == BC.zeroGradient):
                            ti.static(specie.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]
                    elif neighbor[1] < 0:
                        if ti.static(specie.BC[2] == BC.noSlip
                                     or specie.BC[2] == BC.zeroGradient):
                            ti.static(specie.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]
                    elif neighbor[1] >= self.ny:
                        if ti.static(specie.BC[3] == BC.noSlip
                                     or specie.BC[3] == BC.zeroGradient):
                            ti.static(specie.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]

    @ti.func
    def _split_chemistry_point(self, i, v_local, solid_local):
        """AB: chemical species D2Q5 collision+source+streaming (single point).
        When subcycling skips reaction (_chem_active == 0) species still advect and
        diffuse, but with dS=0 (no reaction source)."""
        if ti.static(self.chemistry):
            if solid_local < 1:
                u_corr = ti.Vector([0.0, 0.0, 0.0])
                if ti.static(getattr(self, "_correction_needed", True)):
                    u_corr = self._species_correction_velocity(i)
                for specie in ti.static(list(self.species)):
                    if ti.static(self.transports_species(specie)):
                        g_collided = self._split_chemistry_collide(specie, i, v_local, u_corr)
                        self._split_chemistry_stream(specie, i, g_collided)

    @ti.func
    def _split_chemistry_solid_stream(self, i):
        """AB: stream transported species from solid cells to fluid neighbors."""
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(self.transports_species(specie)):
                    g_local = ti.Vector([0.0] * 5)
                    phi_local = 0.0
                    for q in ti.static(range(5)):
                        g_local[q] = ti.static(specie.g_comp[q])[i[0], i[1]]
                        phi_local += g_local[q]
                    if phi_local > 0.0:
                        # 只扣实际逸出量：rest 方向（k=0）population 是本格库存，
                        # 指向纯固邻格/越界的分量无处可去：旧实现无条件清零全部
                        # g_comp，把这份挥发物凭空丢掉（从未到达流体就消失）。
                        escaped = 0.0
                        for k in ti.static(range(5)):
                            if ti.static(k == 0):
                                continue
                            neighbor = i + self.e5[k]
                            if (neighbor[0] >= 0 and neighbor[0] < self.nx
                                    and neighbor[1] >= 0 and neighbor[1] < self.ny):
                                ip = neighbor
                                if self.solid[ip] < 1:
                                    ti.static(specie.G_comp[k])[ip[0], ip[1]] = g_local[k]
                                    escaped += g_local[k]
                        # 未逸出库存写回 S（下一 macro 重新广播再试逸出）。接收端
                        # 保持覆盖语义（见 step_ab_solid_stream 的竞态说明）。
                        remain = phi_local - escaped
                        # S 用完整分组索引（稀疏变体 S 是 dim-3，g_comp 是 dim-2）
                        specie.S[i] += remain
                    for q in ti.static(range(5)):
                        ti.static(specie.g_comp[q])[i[0], i[1]] = 0.0

    @ti.func
    def _split_temperature_collide(self, field: ti.template(), i, u_coll):
        g_local = ti.Vector([0.0] * 5)
        S_local = 0.0
        for q in ti.static(range(5)):
            g_local[q] = ti.static(field.g_comp[q])[i[0], i[1]]
            S_local += g_local[q]
        g_collided = ti.Vector([0.0] * 5)
        if ti.static(self.collision_model == COLLISION_MODEL.MRT
                    or self._scalar_mrt5):
            g_collided = collision.mrt_collide_D2Q5(
                g_local, S_local, u_coll,
                field.tau(i), field.dS[i],
                self.w5, self.e5, self.M5, self.invM5,
                field.s_mrt_q5,
                ti.static(field._mrt_local_flux_rate),
            )
        else:
            g_collided = collision.bgk_collide_D2Q5(
                g_local, S_local, u_coll,
                field.tau(i), field.dS[i],
                self.w5, self.e5,
            )
        return g_collided

    @ti.func
    def _split_temperature_stream(self, field: ti.template(), i, g_collided, is_solid: ti.template()):
        """AB D2Q5 streaming for a temperature field with solid-confined bounce-back.
        TS streams only into solid neighbours, TF only into fluid ones; otherwise
        the population reflects to the LR slot, so heat cannot leak across the
        solid-fluid interface."""
        for k in ti.static(range(5)):
            neighbor = i + self.e5[k]
            if (neighbor[0] >= 0 and neighbor[0] < self.nx
                    and neighbor[1] >= 0 and neighbor[1] < self.ny):
                ip = neighbor
                if ti.static(is_solid):
                    if self.solid[ip] > 0:
                        ti.static(field.G_comp[k])[ip[0], ip[1]] = g_collided[k]
                    else:
                        ti.static(field.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]
                else:
                    if self.solid[ip] < 1:
                        ti.static(field.G_comp[k])[ip[0], ip[1]] = g_collided[k]
                    else:
                        ti.static(field.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]
            else:
                ip, wrapped = self._periodic_wrap(neighbor)
                if ti.static(is_solid):
                    if wrapped and self.solid[ip] > 0:
                        ti.static(field.G_comp[k])[ip[0], ip[1]] = g_collided[k]
                    else:
                        ti.static(field.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]
                else:
                    if wrapped and self.solid[ip] < 1:
                        ti.static(field.G_comp[k])[ip[0], ip[1]] = g_collided[k]
                    if wrapped and self.solid[ip] >= 1:
                        # TF: bounce-back at a wrapped solid neighbor (mirrors in-bounds case).
                        ti.static(field.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]
                    if not wrapped:
                        # Bounce-back at a non-periodic boundary: reflect the outgoing
                        # population to the LR slot of the same cell instead of dropping
                        # it — dropping was a per-step mass sink, so AB scalar converged
                        # to a spurious exponential-decay steady state instead of the
                        # linear profile. AA already does this; apply_NEE_scalar_face_AB
                        # then re-imposes the physical boundary value on top.
                        ti.static(field.G_comp[self.LR[k]])[i[0], i[1]] = g_collided[k]

    @ti.func
    def _split_temperature_point(self, i, v_local, solid_local):
        if ti.static(self.temperature):
            # Dual temperature fields: TF (fluid), TS (solid)
            for tf, ts in ti.static([(self.TF, self.TS)]):
                for field, is_solid in ti.static([(tf, False), (ts, True)]):
                    #   TF: only in fluid cells (solid_local < 1)
                    #   TS: only where solid_local > 0 — the solid-matrix temperature;
                    #       evolving it domain-wide let D2Q5 diffusion dilute particle
                    #       radiation heat into the fluid (a spurious heat sink).
                    if (is_solid and solid_local > 0) or (not is_solid and solid_local < 1):
                        # TS is stationary — no advection (matches TemperatureSolid.geq5,
                        # u=0); TF advects with the flow velocity v_local.
                        u_coll = v_local
                        if is_solid:
                            u_coll = ti.Vector([0.0, 0.0, 0.0])
                        g_collided = self._split_temperature_collide(field, i, u_coll)
                        self._split_temperature_stream(field, i, g_collided, is_solid)

    @ti.kernel
    def step_ab_scalar_sources(self):
        """AB — Kernel 2: temperature + species collision+streaming to G.
        """
        for i in ti.grouped(self.rho):
            if self.is_fixed_wall[i] == 1:
                # fixedWall reservoirs do not solve the solid energy equation:
                # the stamp kernel re-pins S/g_comp and injects the gas-side
                # flux, so colliding/streaming here would double-book the heat.
                continue
            v_local = self.v[i]
            solid_local = self.solid[i]
            self._split_chemistry_point(i, v_local, solid_local)
            self._split_temperature_point(i, v_local, solid_local)

    @ti.kernel
    def step_ab_solid_stream(self):
        """AB — Kernel 2b: stream species from solid cells to fluid neighbours.
        """
        if ti.static(self.chemistry):
            for i in ti.grouped(self.rho):
                if self.solid[i] >= 1 and self.is_fixed_wall[i] == 0:
                    self._split_chemistry_solid_stream(i)

    @ti.kernel
    def step_ab_macro_scalar(self):
        """AB — Kernel 4: scalar macro + sources (species/temp G→S, exch, rad, rxn).

        One pass over the grid: zero the temperature sources, recover the
        scalar macros from the streamed populations, then run the species and
        temperature macro closures for the same cell.  Every closure reads only
        the cell it visits (exchange and radiation are cell-local; reactions are
        pointwise), so the per-cell order is the same as the old three-launch
        sequence — verified bitwise on the CPU A/B probe.
        """
        for i in ti.grouped(self.rho):
            if ti.static(self.temperature):
                # Zero temperature dS before accumulation — reaction heat is
                # recomputed fresh in update_dS each macro step; the collision
                # kernel already consumed the old dS in step_ab_scalar_sources.
                self.TS.dS[i] = 0.0
                self.TF.dS[i] = 0.0
                # Temperature recovery must precede update_dS (it reads the
                # current T); the recovery is a pure function of G_comp, so it
                # is idempotent and the later re-recovery is bitwise the same.
                ts_G = 0.0
                for s in ti.static(range(5)):
                    ts_g = ti.static(self.TS.G_comp[s])[i[0], i[1]]
                    ti.static(self.TS.g_comp[s])[i[0], i[1]] = ts_g
                    ts_G += ts_g
                # Trange is a LINEAR MAP, not a physical limit: S outside [0, 1]
                # extrapolates T = v_ref + S*v_scale in BOTH directions — no floor,
                # no ceiling. Rate reading stays clamped (Arrhenius LUT); exchange/
                # radiation/capacity are continuous in T.
                self.TS.S[i] = ts_G
                if self.solid[i] < 1:
                    tf_G = 0.0
                    for s in ti.static(range(5)):
                        tf_g = ti.static(self.TF.G_comp[s])[i[0], i[1]]
                        ti.static(self.TF.g_comp[s])[i[0], i[1]] = tf_g
                        tf_G += tf_g
                    self.TF.S[i] = tf_G
            if self.solid[i] < 1:
                self._split_macro_species(i)
                self._split_macro_temperature(i)
            else:
                self._split_macro_solid_only(i)

    @ti.func
    def _macro_fix_inventory_step(self, i):
        for specie in ti.static(list(self.species)):
            if ti.static(specie.fix):
                if self._chem_active[None]:
                    dS_local = specie.dS[i]
                    if dS_local < 0.0 and -dS_local > specie.S[i]:
                        dS_local = -specie.S[i]
                    specie.S[i] = ti.min(specie.S[i] + dS_local, ti.max(self.rho1[i], RHO_INVENTORY_FLOOR))

    @ti.func
    def _macro_porous_rhos_sum(self, i):
        for specie in ti.static(list(self.species)):
            if ti.static(specie.fix):
                if ti.static(self.poro):
                    self.rhos[i] = 0.0
                    for s2 in ti.static(list(self.species)):
                        if ti.static(s2.fix):
                            self.rhos[i] += s2.S[i]
                    break

    @ti.func
    def _macro_porous_capacity_grow(self, i):
        """Route-A pressure coupling: gas production grows the capacity.
        dS[i] is the source already consumed into phi this step, so
        dR = sum(dS_active) keeps the ledger closed (inert dS is forced zero, so
        only Y redistributes) and rho_g = R/eps follows. MUST run before the
        per-species S=phi/R below, so every mass fraction divides by the updated
        capacity and ΣY=1."""
        dR = 0.0
        for specie in ti.static(list(self.species)):
            if ti.static(not specie.fix and not specie.isInert):
                dR += specie.dS[i]
        self.porous_R[i] += dR
        self.porous_rho_g[i] = self.porous_R[i] / ti.max(self.porous_eps[i], EPS)

    @ti.func
    def _macro_species_one(self, specie: ti.template(), i, r):
        phi = 0.0
        for s in ti.static(range(5)):
            g_val = ti.static(specie.G_comp[s])[i[0], i[1]]
            ti.static(specie.g_comp[s])[i[0], i[1]] = g_val
            phi += g_val
            # Per-population guard: boundary NEE reconstruction and wrapped
            # bounce-back write G_comp outside the collide kernel's per-q check.
            if (g_val < 0.0 or ti.math.isnan(g_val)
                    or ti.math.isinf(g_val)):
                ti.atomic_or(self._species_transport_error[None], 32)
        if ti.static(self.species_diffusion_form in ("mass_fraction",
                                                     "mass_fraction_porous")):
            # Pre-declared: Taichi hides vars declared inside ti.static branches.
            r_cap = r
            if ti.static(self.species_diffusion_form == "mass_fraction_porous"):
                r_cap = ti.max(self.porous_R[i], EPS)
            specie.S[i] = phi / r_cap
            if phi < 0.0 or ti.math.isnan(phi) or ti.math.isinf(phi):
                ti.atomic_or(self._species_transport_error[None], 2)
        else:
            # No clamp: a negative moment is a real (unphysical) state and must
            # stay visible. Hiding it here used to turn a diverging run into
            # "all species zero, inert = 1" because the inert took the remainder.
            specie.S[i] = phi / r
        return phi, specie.dS[i]

    @ti.func
    def _macro_inert_residual(self, i, r, raw_phi, raw_idx):
        total_phi = 0.0
        for slot in range(raw_idx):
            total_phi += raw_phi[slot]
        # Pre-declared for the same ti.static scoping reason.
        r_cap = r
        residual = 0.0
        if ti.static(self.species_diffusion_form == "mass_fraction_porous"):
            # R already grew above (before S=phi/R): both r_cap and residual use it.
            r_cap = ti.max(self.porous_R[i], EPS)
            residual = self.porous_R[i] - total_phi
        else:
            residual = r - total_phi
        self.inertSpecie.S[i] = residual / r_cap
        if residual < 0.0 or ti.math.isnan(residual) or ti.math.isinf(residual):
            ti.atomic_or(self._species_transport_error[None], 2)
        if ti.static(self.species_diffusion_form == "mass_fraction_porous"):
            R_val = self.porous_R[i]
            if R_val <= 0.0 or ti.math.isnan(R_val) or ti.math.isinf(R_val):
                ti.atomic_or(self._species_transport_error[None], 1)
        else:
            if self.rho[i] <= 0.0 or ti.math.isnan(self.rho[i]) or ti.math.isinf(self.rho[i]):
                ti.atomic_or(self._species_transport_error[None], 1)

    @ti.func
    def _macro_species_mrt_correction(self, i, r, dS_old_slot):
        self._macro_fix_inventory_step(i)
        dS_old_idx = 0
        for specie in ti.static(list(self.species)):
            if ti.static(not specie.fix and not specie.isInert):
                dS_old = dS_old_slot[dS_old_idx]
                dS_new = specie.dS[i]
                correction = (dS_new - dS_old) / r
                if correction < 0.0 and -correction > specie.S[i]:
                    correction = -specie.S[i]
                specie.S[i] += correction
                dS_old_idx += 1

    @ti.func
    def _split_macro_species(self, i):
        """AB chemical macro recovery + preparation of the next reaction source.
        """
        if ti.static(self.chemistry):
            r = ti.max(self.rho[i], EPS)
            if ti.static(self.collision_model == COLLISION_MODEL.BGK):
                self._macro_fix_inventory_step(i)
            self._macro_porous_rhos_sum(i)
            # Registered species bound the active subset; keep an empty mixture valid.
            n_slots = ti.static(max(1, len(self.species)))
            dS_old_slot = ti.Vector([0.0] * n_slots)
            dS_old_idx = 0
            raw_phi = ti.Vector([0.0] * n_slots)
            raw_idx = 0
            if ti.static(self.species_diffusion_form == "mass_fraction_porous"
                         and getattr(self, "_porous_dynamic_density", False)):
                self._macro_porous_capacity_grow(i)
            for specie in ti.static(list(self.species)):
                if ti.static(self.transports_species(specie)):
                    phi, dS_old = self._macro_species_one(specie, i, r)
                    raw_phi[raw_idx] = phi
                    raw_idx += 1
                    dS_old_slot[dS_old_idx] = dS_old
                    dS_old_idx += 1
            if ti.static(self.species_diffusion_form in ("mass_fraction",
                                                         "mass_fraction_porous")):
                self._macro_inert_residual(i, r, raw_phi, raw_idx)
            # Reaction sources only on active chemistry steps; on subcycle-inactive
            # steps species advect/diffuse without reaction.
            if self._chem_active[None]:
                self.reactions.update_dS(i)
            if ti.static(self.collision_model != COLLISION_MODEL.BGK):
                self._macro_species_mrt_correction(i, r, dS_old_slot)
            if ti.static(self.poro):
                if self.rho1[i] > 0:
                    self.solid[i] = ti.max(0.0, ti.min(1.0, self.rhos[i] / self.rho1[i]))

    @ti.func
    def _split_macro_temperature(self, i):
        if ti.static(self.temperature):
            Tf = 0.0
            Ts = 0.0
            for s in ti.static(range(5)):
                tf_G = ti.static(self.TF.G_comp[s])[i[0], i[1]]
                ts_G = ti.static(self.TS.G_comp[s])[i[0], i[1]]
                ti.static(self.TF.g_comp[s])[i[0], i[1]] = tf_G
                ti.static(self.TS.g_comp[s])[i[0], i[1]] = ts_G
                Tf += tf_G
                Ts += ts_G
            self.TF.S[i] = Tf
            self.TS.S[i] = Ts
            # LINEAR MAP, no [0,1] clamp — same as the early recovery in
            # step_ab_macro_scalar; runaway protection is not a clamp here.
            if self.solid[i] > 0 and self.rhos[i] > self.tol:
                TS_phys = self.TS.physical_value(Ts)
                TF_phys = self.TF.physical_value(Tf)
                # No shape factor on h·S_v: ``shapeFactor`` is a *conduction*
                # correction (cylinder→sphere) read only by ``TS.conductivity()``.
                # Whether a cut-cell's S/V should also carry a shape correction is
                # an open physics question, deliberately not answered here.
                h_sav = self.TS.exchangeCoef[i] * self.TS.exchangeSurface[i]
                # 保能解析交换：温差按 exp(−a) 衰减，q 两侧同值入账（a≪1 时与
                # 旧显式一阶同值）。TF 热归一化统一到 lattice rho，与同一 TF
                # 方程的气相反应热及 DERIVED 扩散同口径；旧 rho·rho0 口径使同一
                # 方程内两种 C 并存（能量残差 0.156·dH），换算属跨格式统一项。
                q_ex = analytic_exchange_heat(
                    TF_phys - TS_phys,
                    h_sav,
                    self.dt,
                    self.TF.volumetric_heat_capacity(i),
                    self.TS.volumetric_heat_capacity(i),
                )
                self.TS.dS[i] += q_ex / self.TS.volumetric_heat_capacity(i) / self.TS.v_scale
                self.TF.dS[i] += -q_ex / self.TF.volumetric_heat_capacity(i) / self.TF.v_scale
            if ti.static(self.radiation):
                if self.rhos[i] > self.tol:
                    self.TS.dS[i] += (self.TS.radiation(i) * self.dt / self.TS.volumetric_heat_capacity(i)
                                      / self.TS.v_scale)
                # Fluid-phase radiation: the hot furnace also radiates onto the gas.
                # Without it TF in the particle wake stays cold and tar cracking (R6,
                # gas-phase, uses TF) never reaches its rate. No-op where the fluid
                # surface field is zero. Must use the FLUID temperature: TS.radiation()
                # reads TS.S, which stays at v_ref (300 K) in pure-fluid cells and
                # would apply constant maximum power → runaway overheating.
                # Reads the gas-only `fluid_radiation_surface` (the pure-fluid share
                # written by `fluidExchangeSurface`), not the solid-accumulated
                # `radiation_surface`, which also holds solid S/V in porous cells —
                # the gas phase eating it whole double counts (F07). Same as 3D.
                if ti.static(self.TS.radiation_model == RADIATION_MODEL.SURFACE_UNIFORM):
                    if self.rho[i] > self.tol:
                        q_rad = (self.TS.emissivity[i] * SIGMA
                                 * self.TS.fluid_radiation_surface[i]
                                 / self.dx
                                 * quartic_exchange(self.TF.physical_value(self.TF.S[i]),
                                                    self.TS.Tambient[None]))
                        # 分母统一 lattice rho（同上注）
                        self.TF.dS[i] += (q_rad * self.dt / self.TF.volumetric_heat_capacity(i)
                                          / self.TF.v_scale)

    @ti.func
    def _split_macro_solid_only(self, i):
        """Pure solid region: TS recovery + radiation + FIX & non-FIX species from dS.
        Non-FIX (gas) species in solid cells are pyrolysis volatiles: after dS
        accumulation the gas content is broadcast to g_comp (equilibrium) and S is
        zeroed, so the cell streams its whole volatile content out next pass. Solids
        do not advect; gas generated inside diffuses/convects outward from the cell
        boundary. Reaction sources only on active chemistry steps (_chem_active)."""
        if ti.static(self.chemistry and self.species_diffusion_form == "concentration"):
            if self._chem_active[None]:
                self.reactions.update_dS(i)
            for specie in ti.static(list(self.species)):
                if ti.static(specie.fix):
                    if self._chem_active[None]:
                        dS_local = specie.dS[i]
                        if dS_local < 0.0 and -dS_local > specie.S[i]:
                            dS_local = -specie.S[i]
                        specie.S[i] = ti.min(specie.S[i] + dS_local, ti.max(self.rho1[i], RHO_INVENTORY_FLOOR))
                elif ti.static(self.transports_species(specie)):
                    if self._chem_active[None]:
                        dS_local = specie.dS[i]
                        if dS_local < 0.0 and -dS_local > specie.S[i]:
                            dS_local = -specie.S[i]
                        specie.S[i] += dS_local
            for specie in ti.static(list(self.species)):
                if ti.static(self.transports_species(specie)):
                    for k in ti.static(range(5)):
                        ti.static(specie.g_comp[k])[i[0], i[1]] = specie.S[i] * self.w5[k]
                    # Zero S after g_comp regeneration — the cell streams all its
                    # mobile content out, so the next step starts fresh.
                    specie.S[i] = 0.0
        if ti.static(self.poro):
            self.rhos[i] = 0.0
            for s2 in ti.static(list(self.species)):
                if ti.static(s2.fix):
                    self.rhos[i] += s2.S[i]
            if self.rho1[i] > 0:
                self.solid[i] = ti.max(0.0, ti.min(1.0, self.rhos[i] / self.rho1[i]))
        if ti.static(self.temperature):
            Ts = 0.0
            for s in ti.static(range(5)):
                ts_G = ti.static(self.TS.G_comp[s])[i[0], i[1]]
                ti.static(self.TS.g_comp[s])[i[0], i[1]] = ts_G
                Ts += ts_G
            self.TS.S[i] = Ts
            if ti.static(self.radiation):
                if self.rhos[i] > self.tol:
                    self.TS.dS[i] += (self.TS.radiation(i) * self.dt / self.TS.volumetric_heat_capacity(i)
                                      / self.TS.v_scale)
            # LINEAR MAP, no [0,1] clamp (see step_ab_macro_scalar).
