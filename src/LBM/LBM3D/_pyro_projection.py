"""Role: 3D volume-projection pass (pyroVolumeProjection) -- the mass-source
volume-carry mechanism that keeps the weakly-compressible pressure carrier from
overloading on gas-producing legs (closed furnace: rho -> 2.6 -> 8e7).

Callers: LBM3DSolver MRO via LBM3DEvolution's step() AB branch (demand prepare +
T_prev seed) and ab_step_fluid() (solve + apply); the config loader's 3D branch
(set_pyro_projection). Opt-in (`basic.pyroVolumeProjection`, default OFF) and
wired into the AB path only; unarmed runs are untouched.

Demand: residual `d = drho - div(rho*u)` (3D 6-face, /2) or source
`d = drho [+ rho*dT/T expansion]`; then Jacobi on div(rho*grad phi) = d,
phi_new = (rr*sum(phi_nb) - d)/(6*rr), rr = max(rho, 0.05), Dirichlet phi = 0 on
open faces; then displace the streamed F_comp by du = alpha*grad(phi).

DEVIATION FROM AX: ax half-weights the displacement and tolerates the resulting
mass leak because its macro recovery reads the stored rho; 3D re-sums F_comp, so
it uses the standard Guo form delta_g = w*rho*[3(e.du) + 9(e.u)(e.du) - 3(u.du)]
(mass book 0 exactly, momentum book rho*du => recovered velocity gains du).

Not ported (loud setter rejections, R16): mobility arm, porous media, non-AB
streaming (AA/SLBM), closed / periodic domains (no open face to carry volume).
"""

import taichi as ti

from ..util.flag import BC_FLOW, STREAMING_MODEL

_PYRO_RHO_FLOOR = 0.05
_PYRO_FACE_OPEN = frozenset({
    1,    # BC_FLOW.inlet
    2,    # BC_FLOW.outlet (alias outlet_pressure)
    5,    # BC_FLOW.inlet_flow
    6,    # BC_FLOW.outlet_convective
    8,    # BC_FLOW.pressure_inlet
})


class LBM3DPyroProjection:
    """Volume-projection pass for the 3D AB streaming path (opt-in).

    Class-level defaults keep direct construction (tests, scripts) working; the
    taichi fields are allocated only when the pass is armed.
    """

    # config attributes (defaults: armed = off)
    _pyro_proj_armed = False
    _pyro_projection_demand = "residual"
    _pyro_expansion = False
    _pyro_projection_mobility = False
    _pyro_projection_alpha = 1.0

    @ti.kernel
    def _pyro_projection_seed_T_prev(self):
        """First-step seeding of the expansion reference temperature.

        Runs exactly once per run (called under `if self.tLattice == 0:`);
        checkpoint restore sets tLattice > 0, so restarts skip the re-seed.
        """
        for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
            self._pyro_T_prev[i, j, k] = self.TF.S[i, j, k]

    @ti.kernel
    def _pyro_projection_prepare_demand(self):
        """Build `_pyro_demand` for this step.

        Must run BEFORE ab_step_fluid consumes and zeroes drho (the residual form
        reads drho itself). Also refreshes the per-face open-face book `_pyro_open`
        every step, so BC changes after arming are picked up automatically.
        """
        # Per-face open book (compile-time; BC may change after arming).
        self._pyro_open[0] = 1 if ti.static(self.bc[0] in _PYRO_FACE_OPEN) else 0
        self._pyro_open[1] = 1 if ti.static(self.bc[1] in _PYRO_FACE_OPEN) else 0
        self._pyro_open[2] = 1 if ti.static(self.bc[2] in _PYRO_FACE_OPEN) else 0
        self._pyro_open[3] = 1 if ti.static(self.bc[3] in _PYRO_FACE_OPEN) else 0
        self._pyro_open[4] = 1 if ti.static(self.bc[4] in _PYRO_FACE_OPEN) else 0
        self._pyro_open[5] = 1 if ti.static(self.bc[5] in _PYRO_FACE_OPEN) else 0
        if ti.static(self._pyro_projection_demand == "source"):
            # Source-only demand: the volume this step's injection adds (+ thermal
            # expansion), no cross-step divergence feedback.
            for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
                if self.solid[i, j, k] >= 1:
                    continue
                d = self.drho[i, j, k]
                if ti.static(self._pyro_expansion):
                    T = self.TF.v_ref + self.TF.S[i, j, k] * self.TF.v_scale
                    dT = (self.TF.S[i, j, k] - self._pyro_T_prev[i, j, k]) \
                        * self.TF.v_scale
                    d += self.rho[i, j, k] * dT / ti.max(T, 1e-12)
                    self._pyro_T_prev[i, j, k] = self.TF.S[i, j, k]
                self._pyro_demand[i, j, k] = d
        else:
            # Residual demand: d = drho - div(rho*u) -- the projection removes the
            # divergence the developed field carries (ax 4-face /4 -> 3D 6-face /2).
            for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
                if self.solid[i, j, k] >= 1:
                    continue
                ip = ti.min(i + 1, self.nx - 1)
                im = ti.max(i - 1, 0)
                jp = ti.min(j + 1, self.ny - 1)
                jm = ti.max(j - 1, 0)
                kp = ti.min(k + 1, self.nz - 1)
                km = ti.max(k - 1, 0)
                ru_ip = self.rho[ip, j, k] * self.v[ip, j, k][0]
                ru_im = self.rho[im, j, k] * self.v[im, j, k][0]
                rv_jp = self.rho[i, jp, k] * self.v[i, jp, k][1]
                rv_jm = self.rho[i, jm, k] * self.v[i, jm, k][1]
                rw_kp = self.rho[i, j, kp] * self.v[i, j, kp][2]
                rw_km = self.rho[i, j, km] * self.v[i, j, km][2]
                div = 0.5 * ((ru_ip - ru_im) + (rv_jp - rv_jm) + (rw_kp - rw_km))
                self._pyro_demand[i, j, k] = self.drho[i, j, k] - div

    @ti.func
    def _pyro_projection_jacobi(self):
        """One Jacobi sweep of div(rho*grad phi) = +d (3D 6-face stencil).

        Dirichlet phi = 0 on the flow-open faces -- the injected volume leaves through
        them, which is what makes the discrete problem well posed for a non-zero net
        demand. Nested ti.select keeps it branch-free.
        """
        for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
            if self.solid[i, j, k] >= 1:
                continue
            ip = ti.min(i + 1, self.nx - 1)
            im = ti.max(i - 1, 0)
            jp = ti.min(j + 1, self.ny - 1)
            jm = ti.max(j - 1, 0)
            kp = ti.min(k + 1, self.nz - 1)
            km = ti.max(k - 1, 0)
            rr = ti.max(self.rho[i, j, k], _PYRO_RHO_FLOOR)
            p_im = self._pyro_phi[im, j, k]
            p_ip = self._pyro_phi[ip, j, k]
            p_jm = self._pyro_phi[i, jm, k]
            p_jp = self._pyro_phi[i, jp, k]
            p_km = self._pyro_phi[i, j, km]
            p_kp = self._pyro_phi[i, j, kp]
            p_im = ti.select(self._pyro_open[0] == 1,
                             ti.select(i == 0, 0.0, p_im), p_im)
            p_ip = ti.select(self._pyro_open[1] == 1,
                             ti.select(i == self.nx - 1, 0.0, p_ip), p_ip)
            p_jm = ti.select(self._pyro_open[2] == 1,
                             ti.select(j == 0, 0.0, p_jm), p_jm)
            p_jp = ti.select(self._pyro_open[3] == 1,
                             ti.select(j == self.ny - 1, 0.0, p_jp), p_jp)
            p_km = ti.select(self._pyro_open[4] == 1,
                             ti.select(k == 0, 0.0, p_km), p_km)
            p_kp = ti.select(self._pyro_open[5] == 1,
                             ti.select(k == self.nz - 1, 0.0, p_kp), p_kp)
            s = rr * (p_im + p_ip + p_jm + p_jp + p_km + p_kp)
            self._pyro_phi_new[i, j, k] = \
                (s - self._pyro_demand[i, j, k]) / (6.0 * rr)

    @ti.func
    def _pyro_projection_swap(self):
        for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
            if self.solid[i, j, k] >= 1:
                continue
            self._pyro_phi[i, j, k] = self._pyro_phi_new[i, j, k]

    @ti.func
    def _pyro_projection_apply(self):
        """Displace the streamed populations F_comp by du = alpha*grad(phi).

        Standard Guo pressure-correction displacement delta_g = w*rho*[3(e.du) +
        9(e.u)(e.du) - 3(u.du)]: mass book 0 exactly (D3Q19), momentum book rho*du, so
        the recovered velocity gains du exactly. rho_new is the post-stream sum of
        F_comp (the buffer being displaced). The BC stamps (Bouzidi/NEBB/NEE/ES/REG)
        run on F_comp after this pass and re-impose the boundary rows, so du's
        boundary contamination is erased.
        """
        for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
            if self.solid[i, j, k] >= 1:
                continue
            ip = ti.min(i + 1, self.nx - 1)
            im = ti.max(i - 1, 0)
            jp = ti.min(j + 1, self.ny - 1)
            jm = ti.max(j - 1, 0)
            kp = ti.min(k + 1, self.nz - 1)
            km = ti.max(k - 1, 0)
            phi_im = self._pyro_phi[im, j, k]
            phi_ip = self._pyro_phi[ip, j, k]
            phi_jm = self._pyro_phi[i, jm, k]
            phi_jp = self._pyro_phi[i, jp, k]
            phi_km = self._pyro_phi[i, j, km]
            phi_kp = self._pyro_phi[i, j, kp]
            du_x = self._pyro_projection_alpha * (phi_ip - phi_im) / 2.0
            du_y = self._pyro_projection_alpha * (phi_jp - phi_jm) / 2.0
            du_z = self._pyro_projection_alpha * (phi_kp - phi_km) / 2.0
            u = self.v[i, j, k]
            rho_new = 0.0
            for q in ti.static(range(19)):
                rho_new += self.F_comp[q][i, j, k]
            u_du = u[0] * du_x + u[1] * du_y + u[2] * du_z
            for q in ti.static(range(19)):
                e = self.e19[q]
                eu = e[0] * u[0] + e[1] * u[1] + e[2] * u[2]
                e_du = e[0] * du_x + e[1] * du_y + e[2] * du_z
                delta_g = self.w19[q] * rho_new * (
                    3.0 * e_du + 9.0 * eu * e_du - 3.0 * u_du)
                self.F_comp[q][i, j, k] += delta_g

    @ti.func
    def _pyro_projection_solve_apply(self):
        """One projection step: iterate the Jacobi solve, then displace.

        Called from ab_step_fluid after _ab_fluid_collide_stream and before the BC
        stamps (which re-impose the boundary rows).
        """
        for _ in range(self._pyro_projection_iters[None]):
            self._pyro_projection_jacobi()
            self._pyro_projection_swap()
        self._pyro_projection_apply()

    # Python setter (called by the config loader)
    def set_pyro_projection(self, enabled=True, iters=300, demand="residual",
                            expansion=False, mobility=False):
        """Arm/disarm the 3D volume-projection pass.

        Loud rejections (R16): expansion without a temperature field; the mobility arm
        (needs the 3D Darcy beta convention); porous media (no porosity arm in 3D);
        non-AB streaming; a fully closed domain or any periodic face (no open face to
        carry the injected volume out). Allocates the projection fields when enabled.
        """
        if expansion and not self.temperature:
            raise ValueError(
                "set_pyro_projection: expansion=True requires a temperature "
                "field (temperature=True in the LBM3D constructor)")
        if mobility:
            raise ValueError(
                "set_pyro_projection: the mobility arm (pyroVolumeProjection"
                "Mobility) is not ported for 3D — it needs the 3D Darcy beta "
                "convention, which requires separate verification.  See "
                "docs/devlog//.md.")
        if self.poro:
            raise ValueError(
                "set_pyro_projection: the projection has no porous-medium "
                "displacement arm in 3D (the Darcy drag capacity is not "
                "ported).  Run the projection outside porous media, or wait "
                "for the porous arm (docs/devlog//.md).")
        if self.streaming_model != STREAMING_MODEL.AB:
            raise ValueError(
                "set_pyro_projection: the projection is wired into the AB "
                "streaming path only (ab_step_fluid); the current streaming "
                "model is %r." % (self.streaming_model,))
        if enabled:
            open_faces = [f for f in range(6) if self.bc[f] in _PYRO_FACE_OPEN]
            if not open_faces:
                raise ValueError(
                    "set_pyro_projection: the domain has no open flow face "
                    "(bc = %r) — the projection needs an open face to carry "
                    "the injected volume out (the closed-furnace carrier "
                    "overload is exactly what this pass prevents; it cannot "
                    "be prevented without an open face)." % (self.bc,))
            if BC_FLOW.periodic in self.bc:
                raise ValueError(
                    "set_pyro_projection: periodic faces are not supported "
                    "(the projection boundary book is not wrapped — ax "
                    "limitation ported).")
            if iters < 1:
                raise ValueError(
                    "set_pyro_projection: iters must be >= 1, got %r" % (iters,))
            if demand not in ("residual", "source"):
                raise ValueError(
                    "set_pyro_projection: demand must be 'residual' or "
                    "'source', got %r" % (demand,))
            if not 0.0 < self._pyro_projection_alpha <= 1.0:
                raise ValueError(
                    "set_pyro_projection: alpha (pyroVolumeProjectionRelaxation) "
                    "must be in (0, 1], got %r" % (self._pyro_projection_alpha,))
        self._pyro_proj_armed = bool(enabled)
        self._pyro_projection_demand = str(demand)
        self._pyro_expansion = bool(expansion)
        self._pyro_projection_mobility = bool(mobility)
        if bool(enabled):
            self._pyro_projection_iters = ti.field(ti.i32, shape=())
            self._pyro_projection_iters[None] = int(iters)
            self._pyro_demand = ti.field(float, shape=(self.nx, self.ny, self.nz))
            self._pyro_phi = ti.field(float, shape=(self.nx, self.ny, self.nz))
            self._pyro_phi_new = ti.field(float, shape=(self.nx, self.ny, self.nz))
            self._pyro_open = ti.field(ti.i32, shape=(6,))
            if expansion:
                self._pyro_T_prev = ti.field(float, shape=(self.nx, self.ny, self.nz))
