"""LBM2D boundary condition orchestration.

Role:
    LBM2DBoundary mixin: translates the solver's per-face BC selections into
    handler calls for the flow and for every scalar field, for all streaming
    modes. Owns which closure runs, never its algebra.
Callers:
    __init__.py (base of LBM2DSolver); _evolution.py reaches it from step().

Dispatches per-face BC routines for all streaming modes (AB/AA/SLBM), turning
the solver-level BC selection into NEE/NEBB/ES/RegBC/Bouzidi handler calls for
flow and scalar fields; the algebra itself lives in _bchandler.py.

待办（保留：大型重构）：①AA/AB/ET 各编排器的面循环脚手架（周期跳过/门控/
角落 pass）仍按模式各写一份，候选方向是抽公共面迭代层 + 表驱动 per-face 分派；
②_bchandler 的按格点×方向铺开与 ti.static 分支维度（JIT 组合数）未动。
"""
import taichi as ti

from ..util.constant import INLET_RELAX_GAIN
from ..util.flag import BC, BC_FLOW, COLLISION_MODEL
from . import _bchandler as bchandler
from . import _bchandler_scalar as scalar_bc
from . import _collision as collision
from ._core import LBM2DBase


class LBM2DBoundary(LBM2DBase):
    """
    Boundary condition orchestrators.
    Faces are manually unrolled because bc booleans must be Python literals.
    """

    @ti.kernel
    def _snapshot_mass_fraction_boundary(self):
        for i in ti.grouped(self.rho):
            for sp in ti.static(list(self.species)):
                if ti.static(not sp.fix and not sp.isInert):
                    for q in ti.static(range(5)):
                        sp.g[i][q] = sp.G_comp[q][i[0], i[1]]

    @ti.kernel
    def _apply_mass_fraction_boundary(self):

        for i in ti.grouped(self.rho):
            if self.solid[i] < 1:
                for sp in ti.static(list(self.species)):
                    if ti.static(not sp.fix and not sp.isInert):
                        for face in ti.static(range(4)):
                            if ti.static(sp.BC[face] == BC.fixedValue
                                         and not self._face_is_inflow(face)):
                                on_face = False
                                if ti.static(face == 0):
                                    on_face = i[0] == 0
                                elif ti.static(face == 1):
                                    on_face = i[0] == self.nx - 1
                                elif ti.static(face == 2):
                                    on_face = i[1] == 0
                                else:
                                    on_face = i[1] == self.ny - 1
                                if on_face:
                                    if ti.static(self.species_diffusion_form
                                                 == "mass_fraction_porous"):

                                        scalar_bc.apply_mass_fraction_fixed_AB(
                                            face, i, sp.g, sp.G_comp, sp.s_BC,
                                            self.porous_R, self.porous_u, self.w5, self.e5,
                                        )
                                    else:
                                        scalar_bc.apply_mass_fraction_fixed_AB(
                                            face, i, sp.g, sp.G_comp, sp.s_BC,
                                            self.rho, self.v, self.w5, self.e5,
                                        )
                        # fixedValue on an INLET face: incoming slot only (mirror
                        # of the LBM3D fix; full note in LBM3D/_boundary.py). The
                        # all-N NEE stamp reads snapshot[neighbour], whose incoming
                        # slot one step later IS what this face wrote; with a
                        # clean-carrier inlet the reconstruction collapses to
                        # −w·phi_neighbour and the net fail-stops at step 1
                        # (measured flags=32, −1.58e-04 at cell (0,1)). The
                        # incoming population is PRESCRIBED, so only
                        # D2Q5_INFLOW[face] is written and the arrived slots keep
                        # the outflow information.
                        for face in ti.static(range(4)):
                            if ti.static(sp.BC[face] == BC.fixedValue
                                         and self._face_is_inflow(face)):
                                on_face = False
                                if ti.static(face == 0):
                                    on_face = i[0] == 0
                                elif ti.static(face == 1):
                                    on_face = i[0] == self.nx - 1
                                elif ti.static(face == 2):
                                    on_face = i[1] == 0
                                else:
                                    on_face = i[1] == self.ny - 1
                                if on_face:
                                    q_in = ti.static(scalar_bc.D2Q5_INFLOW[face][0])
                                    # No intermediate capacity/u_face locals: an
                                    # assignment inside a ti.static branch does not
                                    # propagate to the enclosing scope (pre-declaring
                                    # only hides the compile error), so each branch
                                    # writes its own expression.
                                    if ti.static(self.species_diffusion_form
                                                 == "mass_fraction_porous"):
                                        ti.static(sp.G_comp[q_in])[i[0], i[1]] = (
                                            collision.geq5(
                                                q_in,
                                                self.porous_R[i] * sp.s_BC[face],
                                                self.porous_u[i],
                                                self.w5, self.e5))
                                    else:
                                        ti.static(sp.G_comp[q_in])[i[0], i[1]] = (
                                            collision.geq5(
                                                q_in,
                                                self.rho[i] * sp.s_BC[face],
                                                self.v[i],
                                                self.w5, self.e5))



    @ti.func
    def _apply_scalar_AA_bc(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32):
        """Scalar BC for AA mode — compile-time face dispatch.
        NEE correction on g_comp for species and temperature, delegated per face to
        bchandler.apply_NEE_scalar_AA_face; face is ti.template(), no runtime
        branching."""
        if ti.static(self.chemistry):
            for sp in ti.static(list(self.species)):
                if ti.static(self.transports_species(sp)):
                    sp.boundary_condition_scalar_aa(face, i, j, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar_aa(face, i, j, k)
            self.TS.boundary_condition_scalar_aa(face, i, j, k)

    @ti.func
    def _apply_scalar_bc(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32):
        """Scalar BC for AB mode — compile-time face dispatch.
        NEE correction on g_comp/G_comp for species and temperature, delegated per
        face to bchandler.apply_NEE_scalar_face_AB. SKIP periodic faces — handled by
        the streaming wrap-around; corner cells (inlet+periodic) overheat without
        this guard."""
        if ti.static(self.bc[face] == BC_FLOW.periodic):
            return
        if ti.static(self.chemistry):
            for sp in ti.static(list(self.species)):
                if ti.static(self.transports_species(sp)):
                    sp.boundary_condition_scalar(face, i, j, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j, k)
            self.TS.boundary_condition_scalar(face, i, j, k)


    @ti.func
    def _nee_aa_face(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32, es: ti.i32):

        if ti.static(self.bc[face] == BC_FLOW.symmetric):
            bchandler.apply_symmetric_flow_face(
                face, i, j, k,
                self.rho, self.v, self.solid, self.f_comp, es,
                self.nx, self.ny, self.e9, self.LR, self.w9,
                ti.static(self.eos),
            )
        else:
            bchandler.apply_NEE_flow_face(
                face, i, j, k,
                self.rho, self.v, self.solid, self.f_comp,
                self.v_bc_profile, self.rho_bc_profile, self.rho_BC,
                ti.static(self.bc_v[face] == BC.fixedValue),
                ti.static(self.bc_v[face] == BC.zeroGradient),
                ti.static(self.bc_v[face] == BC.convective),
                ti.static(self.bc_rho[face] == BC.fixedValue),
                ti.static(self.bc_rho[face] == BC.zeroGradient),
                ti.static(self.bc_rho[face] == BC.convective),
                ti.static(self.bc[face] == BC_FLOW.wall),
                ti.static(self._nee_regularized_bc),
                self.conv_speed, self.conv_cfl, self.conv_alpha, es,
                self.e9, self.LR, self.w9, ti.static(self.eos),
            )
        self._apply_scalar_AA_bc(face, i, j, k)

    @ti.func
    def _nee_aa_face_gate(self, face: ti.template(), a: ti.i32, b: ti.i32, k: ti.i32, es: ti.i32):
        """Dispatch one AA NEE face point.
        Periodic faces must be SKIPPED (streaming wrap-around owns them); wall faces
        honor the read-side inline NEE gate (see boundary_condition_nee_aa)."""
        if ti.static(self.bc[face] != BC_FLOW.periodic and self.bc[face] != BC_FLOW.wall):
            self._nee_aa_face(face, a, b, k, es)
        elif ti.static(self.bc[face] == BC_FLOW.wall):
            if not (self._aa_inline_nee[None] and es == 1 and self._aa_inline_nee_post[None] == 0):
                self._nee_aa_face(face, a, b, k, es)

    @ti.func
    def boundary_condition_nee_aa(self):
        """Post-kernel AA NEE — 4 face loops + corners.
        Periodic faces must be SKIPPED here: the AA kernel already wraps them, so
        the post-kernel reconstruction would overwrite freshly streamed boundary
        populations, and the corner equilibrium pass resets corner f_comp to pure
        feq, erasing the collision+Guo-force result (uniform body force then gives
        corner-dip → y-parabola → checkerboard → NaN). Corners are NEE-processed
        only when one of the two adjacent faces is non-periodic.
        """
        es = self.even_step[None]
        # Read-side inlined NEE: the even-substep wall reconstruction runs inside
        # the AA kernel with a fresh non-equilibrium, so the post-kernel even pass
        # must NOT overwrite it (that would restore the 2-substep-stale version).
        # Odd-substep wall NEE and all non-wall faces keep running post-kernel.
        for j, k in ti.ndrange(self.ny, self.nz):
            self._nee_aa_face_gate(0, 0, j, k, es)
            self._nee_aa_face_gate(1, self.nx - 1, j, k, es)
        for i in range(1, self.nx - 1):
            for k in ti.ndrange(self.nz):
                self._nee_aa_face_gate(2, i, 0, k, es)
                self._nee_aa_face_gate(3, i, self.ny - 1, k, es)
        # Scalar corner coverage (AB parity): the y-face gates exclude i = 0 /
        # nx-1 so the FLOW corners stay in the equilibrium pass below, but the
        # scalar BC has no corner pass — apply the y-face scalar BC at the 4
        # corners too. The x-face scalar BC already ran there and bottom/top
        # stamps last, the same order as the AB face sweeps.
        for k in ti.ndrange(self.nz):
            if ti.static(self.bc[2] != BC_FLOW.periodic):
                self._apply_scalar_AA_bc(2, 0, 0, k)
                self._apply_scalar_AA_bc(2, self.nx - 1, 0, k)
            if ti.static(self.bc[3] != BC_FLOW.periodic):
                self._apply_scalar_AA_bc(3, 0, self.ny - 1, k)
                self._apply_scalar_AA_bc(3, self.nx - 1, self.ny - 1, k)
        # Corners: reconstruct only when BOTH adjacent faces are non-periodic
        # (corner equilibrium would otherwise erase streamed interior populations
        # in a fully periodic domain). AND, not OR: a cell with one periodic + one
        # wall face is an ORDINARY point of the wall face — the OR feq-reset the
        # two seam columns every step, discarding their shear and seeding the
        # NX-wavelength x-wave (NX-dependent Poiseuille amplitude deficit).
        for k in ti.ndrange(self.nz):
            if ti.static(self.bc[0] != BC_FLOW.periodic and self.bc[2] != BC_FLOW.periodic
                         and not self._nee_regularized_bc):
                bchandler.apply_corner_equilibrium(
                    0, 0, k, self.rho, self.v, self.f_comp, es,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )
            if ti.static(self.bc[1] != BC_FLOW.periodic and self.bc[2] != BC_FLOW.periodic
                         and not self._nee_regularized_bc):
                bchandler.apply_corner_equilibrium(
                    self.nx - 1, 0, k, self.rho, self.v, self.f_comp, es,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )
            if ti.static(self.bc[0] != BC_FLOW.periodic and self.bc[3] != BC_FLOW.periodic
                         and not self._nee_regularized_bc):
                bchandler.apply_corner_equilibrium(
                    0, self.ny - 1, k, self.rho, self.v, self.f_comp, es,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )
            if ti.static(self.bc[1] != BC_FLOW.periodic and self.bc[3] != BC_FLOW.periodic
                         and not self._nee_regularized_bc):
                bchandler.apply_corner_equilibrium(
                    self.nx - 1, self.ny - 1, k, self.rho, self.v, self.f_comp, es,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )

        # NOTE (NEE sync scope): unlike the AB path, AA/ET NEE had NO separate
        # sync_macro_from_f call before the fold -- their boundary-plane macros
        # were left as the flow kernel wrote them.  There is no _buf_f on AA/ET
        # (it is AB-only), so do NOT add a _sync_macro_faces here; that crashes
        # at trace time and would also change AA/ET numerics.  The AB fold lives
        # in boundary_condition_nee (f_cur), not in these two variants.
    @ti.func
    def _nee_et_face(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32, es: ti.i32):

        if ti.static(self.bc[face] == BC_FLOW.symmetric):
            bchandler.apply_symmetric_flow_face_et(
                face, i, j, k,
                self.rho, self.v, self.solid, self.f_comp, es,
                self.nx, self.ny, self.e9, self.LR, self.w9,
                ti.static(self.eos),
            )
        else:
            bchandler.apply_NEE_flow_face_ET(
                face, i, j, k,
                self.rho, self.v, self.solid, self.f_comp,
                self.v_bc_profile, self.rho_bc_profile,
                ti.static(self.bc_v[face] == BC.fixedValue),
                ti.static(self.bc_v[face] == BC.zeroGradient),
                ti.static(self.bc_v[face] == BC.convective),
                ti.static(self.bc_rho[face] == BC.fixedValue),
                ti.static(self.bc_rho[face] == BC.zeroGradient),
                ti.static(self.bc_rho[face] == BC.convective),
                ti.static(self.bc[face] == BC_FLOW.wall),
                self.conv_speed, self.conv_cfl, es,
                self.e9, self.LR, self.w9, ti.static(self.eos),
            )
        self._apply_scalar_AA_bc(face, i, j, k)

    @ti.func
    def boundary_condition_nee_et(self):
        """Post-kernel ET NEE — 4 face loops + corners (ET twisted slots).
        """
        es = not self.even_step[None]
        # Periodic faces are handled entirely in-kernel (wrap reads/writes);
        # post-kernel reconstruction must NOT touch them (breaks the twisted ET
        # slot coupling → NaN).
        if ti.static(self.bc[0] != BC_FLOW.periodic):
            for j, k in ti.ndrange(self.ny, self.nz):
                self._nee_et_face(0, 0, j, k, es)
        if ti.static(self.bc[1] != BC_FLOW.periodic):
            for j, k in ti.ndrange(self.ny, self.nz):
                self._nee_et_face(1, self.nx - 1, j, k, es)
        if ti.static(self.bc[2] != BC_FLOW.periodic):
            for i in range(1, self.nx - 1):
                for k in ti.ndrange(self.nz):
                    self._nee_et_face(2, i, 0, k, es)
        if ti.static(self.bc[3] != BC_FLOW.periodic):
            for i in range(1, self.nx - 1):
                for k in ti.ndrange(self.nz):
                    self._nee_et_face(3, i, self.ny - 1, k, es)
        # Scalar corner coverage (AB parity): the y-face sweeps exclude the corner
        # columns (flow corners belong to apply_corner_equilibrium_et) but the
        # scalar BC has no corner pass — apply the y-face scalar BC at the 4
        # corners (the x-face scalar BC already ran there).
        for k in ti.ndrange(self.nz):
            if ti.static(self.bc[2] != BC_FLOW.periodic):
                self._apply_scalar_AA_bc(2, 0, 0, k)
                self._apply_scalar_AA_bc(2, self.nx - 1, 0, k)
            if ti.static(self.bc[3] != BC_FLOW.periodic):
                self._apply_scalar_AA_bc(3, 0, self.ny - 1, k)
                self._apply_scalar_AA_bc(3, self.nx - 1, self.ny - 1, k)
        for k in ti.ndrange(self.nz):
            # Corners: skip if either adjacent face is periodic — the corner is
            # then an ordinary interior cell handled by the kernel wrap.
            if ti.static(self.bc[0] != BC_FLOW.periodic and self.bc[2] != BC_FLOW.periodic):
                bchandler.apply_corner_equilibrium_et(
                    0, 0, k, self.rho, self.v, self.f_comp, es,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )
            if ti.static(self.bc[1] != BC_FLOW.periodic and self.bc[2] != BC_FLOW.periodic):
                bchandler.apply_corner_equilibrium_et(
                    self.nx - 1, 0, k, self.rho, self.v, self.f_comp, es,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )
            if ti.static(self.bc[0] != BC_FLOW.periodic and self.bc[3] != BC_FLOW.periodic):
                bchandler.apply_corner_equilibrium_et(
                    0, self.ny - 1, k, self.rho, self.v, self.f_comp, es,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )
            if ti.static(self.bc[1] != BC_FLOW.periodic and self.bc[3] != BC_FLOW.periodic):
                bchandler.apply_corner_equilibrium_et(
                    self.nx - 1, self.ny - 1, k, self.rho, self.v, self.f_comp, es,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )

        # NOTE (NEE sync scope): see boundary_condition_nee_aa -- AA/ET had no
        # pre-fold macro refresh and have no _buf_f; do not add a sync here.
    @ti.func
    def _nee_face(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32,
               f_prev: ti.template(), f_cur: ti.template()):

        if ti.static(self.bc[face] == BC_FLOW.symmetric):
            bchandler.apply_symmetric_flow_face(
                face, i, j, k,
                self.rho, self.v, self.solid, f_cur, 0,
                self.nx, self.ny, self.e9, self.LR, self.w9,
                ti.static(self.eos),
            )
        else:
            bchandler.apply_NEE_flow_face_AB(
                face, i, j, k,
                self.rho, self.v, self.solid, f_cur,
                self.v_bc_profile, self.rho_bc_profile, self.rho_BC,
                ti.static(self.bc_v[face] == BC.fixedValue),
                ti.static(self.bc_v[face] == BC.zeroGradient),
                ti.static(self.bc_v[face] == BC.convective),
                ti.static(self.bc_rho[face] == BC.fixedValue),
                ti.static(self.bc_rho[face] == BC.zeroGradient),
                ti.static(self.bc_rho[face] == BC.convective),
                ti.static(self.bc[face] == BC_FLOW.wall),
                ti.static(self.bc[2] == BC_FLOW.periodic and self.bc[3] == BC_FLOW.periodic),
                # NEE 壁面正则化（stress-based）重建：复用 REGULARIZED BC 重建
                # 3 个指向域内的缺失方向，应力投影滤除 Nyquist/棋盘模态。
                # False = 旧 all-9 fneq 壁面（默认，见 _core 的实测代价）。
                ti.static(self._nee_regularized_bc),
                # AB+MRT thermal 伪电流修复：Guo 式全 fneq 线性外推假设 BGK 单
                # 松弛结构，MRT 多模态松弛下外推 stamping 在热壁算例指数生长伪
                # 电流（max|v| 7.7e-6@100 → 1.4e-1，ρ 摆幅 0.31）。BGK 保持二阶
                # （流幅验收 −1.14%→−0.28%），MRT 回退一阶。
                ti.static(
                    self.nee_wall_second_order
                    and self.collision_model == COLLISION_MODEL.BGK
                ),
                ti.static(self._nee_wall_rho_relax),
                self.conv_speed, self.conv_alpha,
                self.e9, self.LR, self.w9, ti.static(self.eos),
                f_prev,
            )
        self._apply_scalar_bc(face, i, j, k)

    @ti.func
    def boundary_condition_nee(self, f_prev: ti.template(), f_cur: ti.template()):
        """AB NEE: 4 face loops → bchandler + shared scalar BC.
        Also handles symmetric (mirror) BC via apply_symmetric_flow_face. Periodic
        faces SKIPPED — handled by the streaming wrap-around (unguarded periodic-x
        NEE used to overwrite the wrapped f)."""
        for j, k in ti.ndrange(self.ny, self.nz):
            if ti.static(self.bc[0] != BC_FLOW.periodic):
                self._nee_face(0, 0, j, k, f_prev, f_cur)
            if ti.static(self.bc[1] != BC_FLOW.periodic):
                self._nee_face(1, self.nx - 1, j, k, f_prev, f_cur)
        if ti.static(self.bc[2] != BC_FLOW.periodic):
            for i, k in ti.ndrange(self.nx, self.nz):
                self._nee_face(2, i, 0, k, f_prev, f_cur)
                self._nee_face(3, i, self.ny - 1, k, f_prev, f_cur)
        # Corner equilibrium pass: after the face-wise BC both axial neighbours of a
        # corner are boundary cells whose f may be contaminated by periodic wrapping
        # or dual BC, so corners get a feq-only reconstruction (AB always writes the
        # even pattern). Only when BOTH adjacent faces are non-periodic, AND not OR —
        # see boundary_condition_nee_aa for why the OR seeded an NX-wavelength wave.
        for k in ti.ndrange(self.nz):
            if ti.static(self.bc[0] != BC_FLOW.periodic and self.bc[2] != BC_FLOW.periodic
                         and not self._nee_regularized_bc):
                bchandler.apply_corner_equilibrium(
                    0, 0, k, self.rho, self.v, f_cur, 0,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )
            if ti.static(self.bc[1] != BC_FLOW.periodic and self.bc[2] != BC_FLOW.periodic
                         and not self._nee_regularized_bc):
                bchandler.apply_corner_equilibrium(
                    self.nx - 1, 0, k, self.rho, self.v, f_cur, 0,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )
            if ti.static(self.bc[0] != BC_FLOW.periodic and self.bc[3] != BC_FLOW.periodic
                         and not self._nee_regularized_bc):
                bchandler.apply_corner_equilibrium(
                    0, self.ny - 1, k, self.rho, self.v, f_cur, 0,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )
            if ti.static(self.bc[1] != BC_FLOW.periodic and self.bc[3] != BC_FLOW.periodic
                         and not self._nee_regularized_bc):
                bchandler.apply_corner_equilibrium(
                    self.nx - 1, self.ny - 1, k, self.rho, self.v, f_cur, 0,
                    self.nx, self.ny, self.e9, self.LR, self.w9,
                    ti.static(self.eos),
                )


        self.flow._sync_macro_faces(f_cur)
    @ti.func
    def _nebb_face(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32):

        # Solid cells must not receive a face BC: a solid corner of an inlet +
        # wall pair is exactly where the two Zou/He stencils overwrite each
        # other's missing populations and amplify rho without bound. The NEE
        # path already has this guard (apply_NEE_flow_face_AB); NEBB did not.
        if self.solid[i, j, k] < 1.0:
            bchandler.apply_NEBB_flow_face(
                face, i, j, k,
                self.rho, self.v, self.f_comp, self.v_BC, self.rho_BC,
                ti.static(self.bc[face] == BC_FLOW.wall),
                ti.static(self.bc[face] == BC_FLOW.inlet),
                ti.static(self.bc[face] == BC_FLOW.outlet),
                ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
            )
            self._apply_scalar_bc(face, i, j, k)

    @ti.func
    def boundary_condition_nebb(self):
        """NEBB: non-periodic y faces own the corners; x faces own the rest.

        At a channel inlet meeting top/bottom no-slip wall, stamping the inlet
        Zou/He reconstruction and then wall Zou/He reconstruction on the same
        cell overwrites shared populations twice. The inlet density formula then
        feeds that mass excess back into rho every step. Leave each x/y corner to
        the orthogonal wall stencil exactly once; this is the standard solid-wall
        corner priority and avoids a second ad-hoc rho clamp.

        Ownership is only handed over when the y face is NON-periodic. A
        periodic y face is a no-op in the flow stencil, so skipping the x stamp
        there would leave the corner with no NEBB reconstruction at all
        (regression guarded by tests/flow/test_nebb_corner_ownership.py).
        """
        for j, k in ti.ndrange(self.ny, self.nz):
            skip_x = 0
            if ti.static(self.bc[2] != BC_FLOW.periodic):
                if j == 0:
                    skip_x = 1
            if ti.static(self.bc[3] != BC_FLOW.periodic):
                if j == self.ny - 1:
                    skip_x = 1
            if skip_x == 0:
                self._nebb_face(0, 0, j, k)
                self._nebb_face(1, self.nx - 1, j, k)
        for i, k in ti.ndrange(self.nx, self.nz):
            self._nebb_face(2, i, 0, k)
            self._nebb_face(3, i, self.ny - 1, k)


    @ti.func
    def _nebb_aa_face(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32, es: ti.i32):

        # Periodic faces are handled by the streaming wrap-around — never apply a
        # flow BC there; the scalar BCs below keep their per-field logic.
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            bchandler.apply_NEBB_flow_face_AA(
                face, i, j, k,
                self.rho, self.v, self.f_comp, self.v_BC, self.rho_BC,
                ti.static(self.bc[face] == BC_FLOW.wall),
                ti.static(self.bc[face] == BC_FLOW.inlet),
                ti.static(self.bc[face] == BC_FLOW.outlet),
                ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
                es, self.LR,
            )
        self._apply_scalar_AA_bc(face, i, j, k)

    @ti.func
    def boundary_condition_nebb_aa(self):
        """AA NEBB: same corner ownership as AB NEBB.

        A non-periodic y face owns the corner; a periodic y face is a flow
        no-op, so the x face keeps stamping there. Periodic faces are skipped
        by the flow stencil in ``_nebb_aa_face`` (the scalar BC keeps its own
        per-field logic)."""
        es = self.even_step[None]
        for j, k in ti.ndrange(self.ny, self.nz):
            skip_x = 0
            if ti.static(self.bc[2] != BC_FLOW.periodic):
                if j == 0:
                    skip_x = 1
            if ti.static(self.bc[3] != BC_FLOW.periodic):
                if j == self.ny - 1:
                    skip_x = 1
            if skip_x == 0:
                self._nebb_aa_face(0, 0, j, k, es)
                self._nebb_aa_face(1, self.nx - 1, j, k, es)
        for i, k in ti.ndrange(self.nx, self.nz):
            self._nebb_aa_face(2, i, 0, k, es)
            self._nebb_aa_face(3, i, self.ny - 1, k, es)


    @ti.func
    def _bouzidi_face(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32):

        # Periodic faces are handled by the streaming wrap-around — never apply a
        # wall BC there (the unconditional wall used to destroy periodic faces).
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            # Arg order matters: bc_is_pressure_inlet sits between outlet and
            # bouzidi. Skipping it lands the bouzidi flag on pressure_inlet and
            # solid becomes None (TaichiCompilationError on every AB Bouzidi wall).
            bchandler.apply_NEBB_flow_face(
                face, i, j, k,
                self.rho, self.v, self.f_comp, self.v_BC, self.rho_BC,
                ti.static(True),
                ti.static(False),
                ti.static(False),
                ti.static(False),
                ti.static(True),
                self.solid,
            )
        self._apply_scalar_bc(face, i, j, k)

    @ti.func
    def boundary_condition_bouzidi(self):

        for j, k in ti.ndrange(self.ny - 2, self.nz):
            jj = j + 1
            self._bouzidi_face(0, 0, jj, k)
            self._bouzidi_face(1, self.nx - 1, jj, k)
        for i, k in ti.ndrange(self.nx, self.nz):
            self._bouzidi_face(2, i, 0, k)
            self._bouzidi_face(3, i, self.ny - 1, k)


    @ti.func
    def _bouzidi_aa_face(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32, es: ti.i32):

        if ti.static(self.bc[face] != BC_FLOW.periodic):
            bchandler.apply_BOUZIDI_flow_face_AA(
                face, i, j, k,
                self.rho, self.v, self.solid, self.f_comp,
                es, self.LR,
            )
        self._apply_scalar_AA_bc(face, i, j, k)

    @ti.func
    def boundary_condition_bouzidi_aa(self):
        """AA BOUZIDI: 4 face loops → bchandler Bouzidi AA + shared scalar BC (D2Q9).
        As in AB: the x-face sweeps skip the corner rows (j = 1..ny-2) and the
        y-face sweeps cover all i, so corners are reconstructed there with the
        bchandler's corner-safe neighbour reads. Periodic faces skipped."""
        es = self.even_step[None]
        for j, k in ti.ndrange(self.ny - 2, self.nz):
            jj = j + 1
            self._bouzidi_aa_face(0, 0, jj, k, es)
            self._bouzidi_aa_face(1, self.nx - 1, jj, k, es)
        for i, k in ti.ndrange(self.nx, self.nz):
            self._bouzidi_aa_face(2, i, 0, k, es)
            self._bouzidi_aa_face(3, i, self.ny - 1, k, es)


    @ti.func
    def _es_face(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32):

        bchandler.apply_ES_flow_face(
            face, i, j, k,
            self.rho, self.v, self.f_comp,
            self.v_bc_profile, self.rho_BC,
            ti.static(self.bc_v[face] == BC.fixedValue),
            ti.static(self.bc_v[face] == BC.zeroGradient),
            ti.static(self.bc_rho[face] == BC.fixedValue),
            ti.static(self.bc_rho[face] == BC.zeroGradient),
            self.e9, self.w9, ti.static(self.eos),
        )
        self._apply_scalar_bc(face, i, j, k)

    @ti.func
    def boundary_condition_es(self):
        for j, k in ti.ndrange(self.ny, self.nz):
            if ti.static(self.bc[0] != BC_FLOW.periodic):
                self._es_face(0, 0, j, k)
            if ti.static(self.bc[1] != BC_FLOW.periodic):
                self._es_face(1, self.nx - 1, j, k)
        for i, k in ti.ndrange(self.nx, self.nz):
            if ti.static(self.bc[2] != BC_FLOW.periodic):
                self._es_face(2, i, 0, k)
            if ti.static(self.bc[3] != BC_FLOW.periodic):
                self._es_face(3, i, self.ny - 1, k)


    @ti.func
    def _reg_face(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32):

        # Periodic faces are handled by the streaming wrap-around — never apply a
        # flow BC there. Unguarded, the stress reconstruction corrupts the periodic
        # connection (x-oscillation up to 65% in wall-y + periodic-x MRT channels).
        if ti.static(self.bc[face] == BC_FLOW.periodic):
            return
        if ti.static(self.bc[face] == BC_FLOW.symmetric):
            bchandler.apply_symmetric_flow_face(
                face, i, j, k,
                self.rho, self.v, self.solid, self.f_comp, 0,
                self.nx, self.ny, self.e9, self.LR, self.w9,
                ti.static(self.eos),
            )
        else:
            bchandler.apply_regularized_flow_face(
                face, i, j, k,
                self.rho, self.v, self.solid, self.f_comp,
                self.v_bc_profile, self.rho_bc_profile, self.rho_BC,
                ti.static(self.bc_v[face] == BC.fixedValue),
                ti.static(self.bc_v[face] == BC.zeroGradient),
                ti.static(self.bc_v[face] == BC.convective),
                ti.static(self.bc_rho[face] == BC.fixedValue),
                ti.static(self.bc_rho[face] == BC.zeroGradient),
                ti.static(self.bc_rho[face] == BC.convective),
                ti.static(self.bc[face] == BC_FLOW.wall),
                self.conv_speed, self.conv_alpha,
                self.e9, self.LR, self.w9, ti.static(self.eos),
            )
        self._apply_scalar_bc(face, i, j, k)

    @ti.func
    def boundary_condition_regularized(self):

        for j, k in ti.ndrange(self.ny, self.nz):
            self._reg_face(0, 0, j, k)
            self._reg_face(1, self.nx - 1, j, k)
        for i, k in ti.ndrange(self.nx, self.nz):
            self._reg_face(2, i, 0, k)
            self._reg_face(3, i, self.ny - 1, k)

    @ti.func
    def _reg_aa_face(self, face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32, es: ti.i32):

        # Periodic faces are handled by the streaming wrap-around — never apply a
        # flow BC there: the AA even-step write lands in the interior neighbour's
        # LR[q] slot and corrupts the periodic connection (x-checkerboard in wall-y
        # + periodic-x channels). Mirrors NEBB/BOUZIDI AA.
        if ti.static(self.bc[face] == BC_FLOW.periodic):
            return
        if ti.static(self.bc[face] == BC_FLOW.symmetric):
            bchandler.apply_symmetric_flow_face(
                face, i, j, k,
                self.rho, self.v, self.solid, self.f_comp, es,
                self.nx, self.ny, self.e9, self.LR, self.w9,
                ti.static(self.eos),
            )
        else:
            bchandler.apply_regularized_flow_face_AA(
                face, i, j, k,
                self.rho, self.v, self.solid, self.f_comp,
                self.v_bc_profile, self.rho_bc_profile, self.rho_BC,
                ti.static(self.bc_v[face] == BC.fixedValue),
                ti.static(self.bc_v[face] == BC.zeroGradient),
                ti.static(self.bc_v[face] == BC.convective),
                ti.static(self.bc_rho[face] == BC.fixedValue),
                ti.static(self.bc_rho[face] == BC.zeroGradient),
                ti.static(self.bc_rho[face] == BC.convective),
                ti.static(self.bc[face] == BC_FLOW.wall),
                self.conv_speed, self.conv_alpha, es,
                self.e9, self.LR, self.w9, ti.static(self.eos),
            )
        self._apply_scalar_AA_bc(face, i, j, k)

    @ti.func
    def boundary_condition_regularized_aa(self):

        es = self.even_step[None]
        for j, k in ti.ndrange(self.ny, self.nz):
            self._reg_aa_face(0, 0, j, k, es)
            self._reg_aa_face(1, self.nx - 1, j, k, es)
        for i in range(1, self.nx - 1):
            for k in ti.ndrange(self.nz):
                self._reg_aa_face(2, i, 0, k, es)
                self._reg_aa_face(3, i, self.ny - 1, k, es)
        # Scalar corner coverage (AB parity): the y-face sweep excludes the corner
        # columns but the scalar BC has no corner pass — apply the y-face scalar BC
        # at the 4 corners (the x-face one already ran there).
        for k in ti.ndrange(self.nz):
            if ti.static(self.bc[2] != BC_FLOW.periodic):
                self._apply_scalar_AA_bc(2, 0, 0, k)
                self._apply_scalar_AA_bc(2, self.nx - 1, 0, k)
            if ti.static(self.bc[3] != BC_FLOW.periodic):
                self._apply_scalar_AA_bc(3, 0, self.ny - 1, k)
                self._apply_scalar_AA_bc(3, self.nx - 1, self.ny - 1, k)


    def update_bc(self, t):
        # update_bc_kernel's body is inside ti.static face branches that are False
        # unless face 0 carries an inlet-type BC — gate the launch on the same
        # condition so other configs skip an empty kernel every step.
        if self.bc[0] in (BC_FLOW.inlet_flow, BC_FLOW.inlet):
            self.update_bc_kernel()
        for func in self.UpdateBCfunc:
            func(self, t)

    @ti.kernel
    def update_bc_kernel(self):
        if ti.static(self.bc[0] == BC_FLOW.inlet_flow):
            flow0 = 0.0
            for j, k in ti.ndrange(self.ny, self.nz):
                flow0 += self.rho[0, j, k] * self.v[0, j, k][0]
            coef = self.flow_BC[0] / flow0
            # The live 2D inflow control: a first-order proportional relaxation of
            # the boundary velocity toward the target flow rate. NOT the
            # flow_kp/flow_ki PI family, which no 2D kernel reads.
            a = INLET_RELAX_GAIN
            for j, k in ti.ndrange(self.ny, self.nz):
                self.v_bc_profile[0][0, j, k] = (a * coef + 1 - a) * self.v[1, j, k]
                self.rho_bc_profile[0][0, j, k] = self.rho[1, j, k]
        elif ti.static(self.bc[0] == BC_FLOW.inlet):
            for j, k in ti.ndrange(self.ny, self.nz):
                # velocityProfile: a loader-installed per-cell profile already
                # lives in v_bc_profile; re-stamping it from the scalar v_BC every
                # step would silently flatten a non-uniform inlet. rho is still
                # refreshed from rho_BC.
                if self.v_bc_profile_active[0] == 0:
                    self.v_bc_profile[0][0, j, k] = self.v_BC[0]
                self.rho_bc_profile[0][0, j, k] = self.rho_BC[0]
