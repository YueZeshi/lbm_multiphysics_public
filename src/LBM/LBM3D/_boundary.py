"""LBM3D boundary condition orchestration.

Role:
    LBM3DBoundary mixin: per-face BC orchestration for the D3Q19 flow and
    the D3Q7 scalar fields, with AB axis-pair orchestrators and AA helpers.
    Owns which closure runs, never its algebra.
Callers:
    __init__.py (base of LBM3DSolver); _evolution.py reaches it from step().
"""
import taichi as ti

from ..common._eq import equilibrium_cs4
from ..util.flag import BC, BC_FLOW
from . import _bchandler as bchandler
from . import _bchandler_scalar as bchandler_scalar
from ._bchandler import D3Q7_SCALAR_INFLOW, D3Q7_SCALAR_OUTFLOW
from ._core import LBM3DBase


def _nebb_priority_face(bc_list, fa, fb, fc):
    """Pick the flow face (inlet/outlet) among fa/fb/fc, else the first face; plain Python for ti.static()."""
    for f in (fa, fb, fc):
        if bc_list[f] == BC_FLOW.inlet or bc_list[f] == BC_FLOW.outlet:
            return f
    return fa


# NOTE: intentionally NOT @ti.data_oriented -- only LBM3DSolver + LBM3DBase carry the
# binding hook (each data-oriented MRO class adds a __getattribute__ hop); see __init__.py.
class LBM3DBoundary(LBM3DBase):
    """Boundary conditions must account for external forces."""

    def update_bc(self, t):
        # internal update (PI controller for inlet_flow)
        self.update_bc_kernel()
        # external update
        for func in self.UpdateBCfunc:
            func(self, t)

    @ti.kernel
    def update_bc_kernel(self):
        # face 0 (left, x=0)
        if ti.static(self.bc[0] == BC_FLOW.inlet_flow):
            mp = int(self.flow_measure_plane[0])
            flow_actual = 0.0
            for j, k in ti.ndrange(self.ny, self.nz):
                flow_actual += self.rho[mp, j, k] * self.v[mp, j, k][0]
            error = self.flow_BC[0] - flow_actual
            self.flow_error_int[0] += error * self.dt
            self.flow_error_int[0] = ti.max(-0.1, ti.min(0.1, self.flow_error_int[0]))
            delta_u = self.flow_kp[0] * error + self.flow_ki[0] * self.flow_error_int[0]
            delta_u = ti.max(-0.01, ti.min(0.01, delta_u))
            for j, k in ti.ndrange(self.ny, self.nz):
                self.v_bc_profile[0][0, j, k][0] = ti.max(
                    0.0, self.v_bc_profile[0][0, j, k][0] + delta_u
                )
                self.rho_bc_profile[0][0, j, k] = self.rho[mp, j, k]
        # face 1 (right, x=nx-1)
        if ti.static(self.bc[1] == BC_FLOW.inlet_flow):
            mp = int(self.nx - 1 - self.flow_measure_plane[1])
            flow_actual = 0.0
            for j, k in ti.ndrange(self.ny, self.nz):
                flow_actual += self.rho[mp, j, k] * self.v[mp, j, k][0]
            # right face normal velocity is negative (outward), Q_target is positive inflow
            error = self.flow_BC[1] + flow_actual
            self.flow_error_int[1] += error * self.dt
            self.flow_error_int[1] = ti.max(-0.1, ti.min(0.1, self.flow_error_int[1]))
            delta_u = self.flow_kp[1] * error + self.flow_ki[1] * self.flow_error_int[1]
            delta_u = ti.max(-0.01, ti.min(0.01, delta_u))
            for j, k in ti.ndrange(self.ny, self.nz):
                self.v_bc_profile[1][0, j, k][0] = ti.min(
                    0.0, self.v_bc_profile[1][0, j, k][0] - delta_u
                )
                self.rho_bc_profile[1][0, j, k] = self.rho[mp, j, k]
        # face 2 (front, y=0)
        if ti.static(self.bc[2] == BC_FLOW.inlet_flow):
            mp = int(self.flow_measure_plane[2])
            flow_actual = 0.0
            for i, k in ti.ndrange(self.nx, self.nz):
                flow_actual += self.rho[i, mp, k] * self.v[i, mp, k][1]
            error = self.flow_BC[2] - flow_actual
            self.flow_error_int[2] += error * self.dt
            self.flow_error_int[2] = ti.max(-0.1, ti.min(0.1, self.flow_error_int[2]))
            delta_u = self.flow_kp[2] * error + self.flow_ki[2] * self.flow_error_int[2]
            delta_u = ti.max(-0.01, ti.min(0.01, delta_u))
            for i, k in ti.ndrange(self.nx, self.nz):
                self.v_bc_profile[2][i, 0, k][1] = ti.max(
                    0.0, self.v_bc_profile[2][i, 0, k][1] + delta_u
                )
                self.rho_bc_profile[2][i, 0, k] = self.rho[i, mp, k]
        # face 3 (back, y=ny-1)
        if ti.static(self.bc[3] == BC_FLOW.inlet_flow):
            mp = int(self.ny - 1 - self.flow_measure_plane[3])
            flow_actual = 0.0
            for i, k in ti.ndrange(self.nx, self.nz):
                flow_actual += self.rho[i, mp, k] * self.v[i, mp, k][1]
            error = self.flow_BC[3] + flow_actual
            self.flow_error_int[3] += error * self.dt
            self.flow_error_int[3] = ti.max(-0.1, ti.min(0.1, self.flow_error_int[3]))
            delta_u = self.flow_kp[3] * error + self.flow_ki[3] * self.flow_error_int[3]
            delta_u = ti.max(-0.01, ti.min(0.01, delta_u))
            for i, k in ti.ndrange(self.nx, self.nz):
                self.v_bc_profile[3][i, 0, k][1] = ti.min(
                    0.0, self.v_bc_profile[3][i, 0, k][1] - delta_u
                )
                self.rho_bc_profile[3][i, 0, k] = self.rho[i, mp, k]
        # face 4 (bottom, z=0)
        if ti.static(self.bc[4] == BC_FLOW.inlet_flow):
            mp = int(self.flow_measure_plane[4])
            flow_actual = 0.0
            for i, j in ti.ndrange(self.nx, self.ny):
                flow_actual += self.rho[i, j, mp] * self.v[i, j, mp][2]
            error = self.flow_BC[4] - flow_actual
            self.flow_error_int[4] += error * self.dt
            self.flow_error_int[4] = ti.max(-0.1, ti.min(0.1, self.flow_error_int[4]))
            delta_u = self.flow_kp[4] * error + self.flow_ki[4] * self.flow_error_int[4]
            delta_u = ti.max(-0.01, ti.min(0.01, delta_u))
            for i, j in ti.ndrange(self.nx, self.ny):
                self.v_bc_profile[4][i, j, 0][2] = ti.max(
                    0.0, self.v_bc_profile[4][i, j, 0][2] + delta_u
                )
                self.rho_bc_profile[4][i, j, 0] = self.rho[i, j, mp]
        # face 5 (top, z=nz-1)
        if ti.static(self.bc[5] == BC_FLOW.inlet_flow):
            mp = int(self.nz - 1 - self.flow_measure_plane[5])
            flow_actual = 0.0
            for i, j in ti.ndrange(self.nx, self.ny):
                flow_actual += self.rho[i, j, mp] * self.v[i, j, mp][2]
            error = self.flow_BC[5] + flow_actual
            self.flow_error_int[5] += error * self.dt
            self.flow_error_int[5] = ti.max(-0.1, ti.min(0.1, self.flow_error_int[5]))
            delta_u = self.flow_kp[5] * error + self.flow_ki[5] * self.flow_error_int[5]
            delta_u = ti.max(-0.01, ti.min(0.01, delta_u))
            for i, j in ti.ndrange(self.nx, self.ny):
                self.v_bc_profile[5][i, j, 0][2] = ti.min(
                    0.0, self.v_bc_profile[5][i, j, 0][2] - delta_u
                )
                self.rho_bc_profile[5][i, j, 0] = self.rho[i, j, mp]

    # NEE AB orchestrator: x=faces 0/1, y=2/3, z=4/5; flow via 3 axis helpers.
    @ti.func
    def _nee_3d_face_x(self, face: ti.template(), i_bdy: ti.i32, j: ti.i32, k: ti.i32,
                       f_buf: ti.template()):
        # Periodic faces are handled by streaming wrap-around — no flow BC.
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            bchandler.apply_NEE_flow_face_AB(
                face, i_bdy, j, k,
                self.rho, self.v, self.solid, f_buf,
                self.v_bc_profile, self.rho_bc_profile,
                ti.static(self.bc_v[face] == BC.fixedValue),
                ti.static(self.bc_v[face] == BC.zeroGradient),
                ti.static(self.bc_v[face] == BC.convective),
                ti.static(self.bc_rho[face] == BC.fixedValue),
                ti.static(self.bc_rho[face] == BC.zeroGradient),
                ti.static(self.bc_rho[face] == BC.convective),
                self.conv_speed, self.conv_alpha,
                self.e19, self.LR, self.w19,
            )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i_bdy, j, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i_bdy, j, k)
            self.TS.boundary_condition_scalar(face, i_bdy, j, k)

    @ti.func
    def _nee_3d_face_y(self, face: ti.template(), i: ti.i32, j_bdy: ti.i32, k: ti.i32,
                       f_buf: ti.template()):
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            bchandler.apply_NEE_flow_face_AB(
                face, i, j_bdy, k,
                self.rho, self.v, self.solid, f_buf,
                self.v_bc_profile, self.rho_bc_profile,
                ti.static(self.bc_v[face] == BC.fixedValue),
                ti.static(self.bc_v[face] == BC.zeroGradient),
                ti.static(self.bc_v[face] == BC.convective),
                ti.static(self.bc_rho[face] == BC.fixedValue),
                ti.static(self.bc_rho[face] == BC.zeroGradient),
                ti.static(self.bc_rho[face] == BC.convective),
                self.conv_speed, self.conv_alpha,
                self.e19, self.LR, self.w19,
            )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i, j_bdy, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j_bdy, k)
            self.TS.boundary_condition_scalar(face, i, j_bdy, k)

    @ti.func
    def _nee_3d_face_z(self, face: ti.template(), i: ti.i32, j: ti.i32, k_bdy: ti.i32,
                       f_buf: ti.template()):
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            bchandler.apply_NEE_flow_face_AB(
                face, i, j, k_bdy,
                self.rho, self.v, self.solid, f_buf,
                self.v_bc_profile, self.rho_bc_profile,
                ti.static(self.bc_v[face] == BC.fixedValue),
                ti.static(self.bc_v[face] == BC.zeroGradient),
                ti.static(self.bc_v[face] == BC.convective),
                ti.static(self.bc_rho[face] == BC.fixedValue),
                ti.static(self.bc_rho[face] == BC.zeroGradient),
                ti.static(self.bc_rho[face] == BC.convective),
                self.conv_speed, self.conv_alpha,
                self.e19, self.LR, self.w19,
            )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i, j, k_bdy)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j, k_bdy)
            self.TS.boundary_condition_scalar(face, i, j, k_bdy)

    @ti.func
    def _nee_ab_corner_3d(
        self,
        fx: ti.template(),
        fy: ti.template(),
        fz: ti.template(),
        i: ti.i32,
        j: ti.i32,
        k: ti.i32,
        f_buf: ti.template(),
    ):
        """AB NEE corner equilibrium, guarded exactly like the AA twin.

        Stamp the corner unless ALL THREE of its faces are periodic (``active = any non-periodic``).
        Deliberately the opposite of the 2D rule (``LBM2D/_boundary.py:474-478``, apply only when BOTH
        are non-periodic) — registered, not reconciled here. Bitwise impact is zero for every shipped
        3D config: none has all six faces periodic.
        """
        if ti.static(
            self.bc[fx] == BC_FLOW.periodic
            and self.bc[fy] == BC_FLOW.periodic
            and self.bc[fz] == BC_FLOW.periodic
        ):
            return
        bchandler.apply_corner_equilibrium_3d(
            i, j, k, self.rho, self.v, f_buf, 0,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
        )

    @ti.func
    def boundary_condition_nee(self, f_buf: ti.template()):
        """3D NEE: 6 face loops → bchandler (data-table driven).

        ``f_buf`` is the population buffer holding the streamed state this step
        (``f_comp`` in copy mode, the alternating buffer in ping-pong mode).
        """
        for j, k in ti.ndrange(self.ny, self.nz):
            self._nee_3d_face_x(0, 0, j, k, f_buf)
            self._nee_3d_face_x(1, self.nx - 1, j, k, f_buf)
        for i, k in ti.ndrange(self.nx, self.nz):
            self._nee_3d_face_y(2, i, 0, k, f_buf)
            self._nee_3d_face_y(3, i, self.ny - 1, k, f_buf)
        for i, j in ti.ndrange(self.nx, self.ny):
            self._nee_3d_face_z(4, i, j, 0, f_buf)
            self._nee_3d_face_z(5, i, j, self.nz - 1, f_buf)
        # 8 corners: all 19 dirs = feq(rho_c, v_c); periodic guard in _nee_ab_corner_3d.
        self._nee_ab_corner_3d(0, 2, 4, 0, 0, 0, f_buf)
        self._nee_ab_corner_3d(1, 2, 4, self.nx - 1, 0, 0, f_buf)
        self._nee_ab_corner_3d(0, 3, 4, 0, self.ny - 1, 0, f_buf)
        self._nee_ab_corner_3d(1, 3, 4, self.nx - 1, self.ny - 1, 0, f_buf)
        self._nee_ab_corner_3d(0, 2, 5, 0, 0, self.nz - 1, f_buf)
        self._nee_ab_corner_3d(1, 2, 5, self.nx - 1, 0, self.nz - 1, f_buf)
        self._nee_ab_corner_3d(0, 3, 5, 0, self.ny - 1, self.nz - 1, f_buf)
        self._nee_ab_corner_3d(1, 3, 5, self.nx - 1, self.ny - 1, self.nz - 1, f_buf)

    # NEE AA orchestrator
    @ti.func
    def _nee_aa_3d_face_x(self, face: ti.template(), i_bdy: ti.i32, j: ti.i32, k: ti.i32, es: ti.i32):
        # Periodic faces: streaming wraps them — never apply a flow BC (NEE would overwrite the wrapped
        # values and break the periodic coupling).
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            if ti.static(
                self.bc[face] == BC_FLOW.wall and self.aa_wall_closure == "nebb"
            ):
                bchandler._nebb_wall_3d_AA(
                    face, i_bdy, j, k, self.rho, self.v, self.f_comp, es,
                    self.e19, self.LR,
                )
            else:
                bchandler.apply_NEE_flow_face(
                    face, i_bdy, j, k,
                    self.rho, self.v, self.solid, self.f_comp,
                    self.v_bc_profile, self.rho_bc_profile,
                    ti.static(self.bc_v[face] == BC.fixedValue),
                    ti.static(self.bc_v[face] == BC.zeroGradient),
                    ti.static(self.bc_v[face] == BC.convective),
                    ti.static(self.bc_rho[face] == BC.fixedValue),
                    ti.static(self.bc_rho[face] == BC.zeroGradient),
                    ti.static(self.bc_rho[face] == BC.convective),
                    ti.static(self.bc[face] == BC_FLOW.wall),
                    self.conv_speed, self.conv_alpha, es,
                    self.e19, self.LR, self.w19,
                )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar_aa(face, i_bdy, j, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar_aa(face, i_bdy, j, k)
            self.TS.boundary_condition_scalar_aa(face, i_bdy, j, k)

    @ti.func
    def _nee_aa_3d_face_y(self, face: ti.template(), i: ti.i32, j_bdy: ti.i32, k: ti.i32, es: ti.i32):
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            if ti.static(
                self.bc[face] == BC_FLOW.wall and self.aa_wall_closure == "nebb"
            ):
                bchandler._nebb_wall_3d_AA(
                    face, i, j_bdy, k, self.rho, self.v, self.f_comp, es,
                    self.e19, self.LR,
                )
            else:
                bchandler.apply_NEE_flow_face(
                    face, i, j_bdy, k,
                    self.rho, self.v, self.solid, self.f_comp,
                    self.v_bc_profile, self.rho_bc_profile,
                    ti.static(self.bc_v[face] == BC.fixedValue),
                    ti.static(self.bc_v[face] == BC.zeroGradient),
                    ti.static(self.bc_v[face] == BC.convective),
                    ti.static(self.bc_rho[face] == BC.fixedValue),
                    ti.static(self.bc_rho[face] == BC.zeroGradient),
                    ti.static(self.bc_rho[face] == BC.convective),
                    ti.static(self.bc[face] == BC_FLOW.wall),
                    self.conv_speed, self.conv_alpha, es,
                    self.e19, self.LR, self.w19,
                )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar_aa(face, i, j_bdy, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar_aa(face, i, j_bdy, k)
            self.TS.boundary_condition_scalar_aa(face, i, j_bdy, k)

    @ti.func
    def _nee_aa_3d_face_z(self, face: ti.template(), i: ti.i32, j: ti.i32, k_bdy: ti.i32, es: ti.i32):
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            if ti.static(
                self.bc[face] == BC_FLOW.wall and self.aa_wall_closure == "nebb"
            ):
                bchandler._nebb_wall_3d_AA(
                    face, i, j, k_bdy, self.rho, self.v, self.f_comp, es,
                    self.e19, self.LR,
                )
            else:
                bchandler.apply_NEE_flow_face(
                    face, i, j, k_bdy,
                    self.rho, self.v, self.solid, self.f_comp,
                    self.v_bc_profile, self.rho_bc_profile,
                    ti.static(self.bc_v[face] == BC.fixedValue),
                    ti.static(self.bc_v[face] == BC.zeroGradient),
                    ti.static(self.bc_v[face] == BC.convective),
                    ti.static(self.bc_rho[face] == BC.fixedValue),
                    ti.static(self.bc_rho[face] == BC.zeroGradient),
                    ti.static(self.bc_rho[face] == BC.convective),
                    ti.static(self.bc[face] == BC_FLOW.wall),
                    self.conv_speed, self.conv_alpha, es,
                    self.e19, self.LR, self.w19,
                )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar_aa(face, i, j, k_bdy)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar_aa(face, i, j, k_bdy)
            self.TS.boundary_condition_scalar_aa(face, i, j, k_bdy)

    @ti.func
    def boundary_condition_nee_aa(self):
        """3D NEE AA: 6 face loops via axis helpers."""
        es = self.even_step[None]
        for j, k in ti.ndrange(self.ny, self.nz):
            self._nee_aa_3d_face_x(0, 0, j, k, es)
            self._nee_aa_3d_face_x(1, self.nx - 1, j, k, es)
        for i, k in ti.ndrange(self.nx, self.nz):
            self._nee_aa_3d_face_y(2, i, 0, k, es)
            self._nee_aa_3d_face_y(3, i, self.ny - 1, k, es)
        for i, j in ti.ndrange(self.nx, self.ny):
            self._nee_aa_3d_face_z(4, i, j, 0, es)
            self._nee_aa_3d_face_z(5, i, j, self.nz - 1, es)
        # 8 corners: equilibrium rebuild, es = current (just-finished) phase. THE THREE PERIODICITY FLAGS
        # ARE THAT CORNER'S OWN FACES: all eight calls used to pass bc[0], bc[2], bc[4] (the LOW face of
        # each axis), so seven of eight corners tested the wrong face's periodicity. Gate:
        # tests/flow/test_lbm3d_aa_nee_corner_flags.py (AST, default lane).
        bchandler.apply_corner_equilibrium_aa(
            0, 0, 0, self.rho, self.v, self.f_comp, es,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
            ti.static(self.bc[0] == BC_FLOW.periodic),
            ti.static(self.bc[2] == BC_FLOW.periodic),
            ti.static(self.bc[4] == BC_FLOW.periodic),
            ti.static(
                self.aa_wall_closure != "nebb"
                and (
                    self.bc[0] != BC_FLOW.periodic
                    or self.bc[2] != BC_FLOW.periodic
                    or self.bc[4] != BC_FLOW.periodic
                )
            ),
        )
        bchandler.apply_corner_equilibrium_aa(
            self.nx - 1, 0, 0, self.rho, self.v, self.f_comp, es,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
            ti.static(self.bc[1] == BC_FLOW.periodic),
            ti.static(self.bc[2] == BC_FLOW.periodic),
            ti.static(self.bc[4] == BC_FLOW.periodic),
            ti.static(
                self.aa_wall_closure != "nebb"
                and (
                    self.bc[1] != BC_FLOW.periodic
                    or self.bc[2] != BC_FLOW.periodic
                    or self.bc[4] != BC_FLOW.periodic
                )
            ),
        )
        bchandler.apply_corner_equilibrium_aa(
            0, self.ny - 1, 0, self.rho, self.v, self.f_comp, es,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
            ti.static(self.bc[0] == BC_FLOW.periodic),
            ti.static(self.bc[3] == BC_FLOW.periodic),
            ti.static(self.bc[4] == BC_FLOW.periodic),
            ti.static(
                self.aa_wall_closure != "nebb"
                and (
                    self.bc[0] != BC_FLOW.periodic
                    or self.bc[3] != BC_FLOW.periodic
                    or self.bc[4] != BC_FLOW.periodic
                )
            ),
        )
        bchandler.apply_corner_equilibrium_aa(
            self.nx - 1, self.ny - 1, 0, self.rho, self.v, self.f_comp, es,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
            ti.static(self.bc[1] == BC_FLOW.periodic),
            ti.static(self.bc[3] == BC_FLOW.periodic),
            ti.static(self.bc[4] == BC_FLOW.periodic),
            ti.static(
                self.aa_wall_closure != "nebb"
                and (
                    self.bc[1] != BC_FLOW.periodic
                    or self.bc[3] != BC_FLOW.periodic
                    or self.bc[4] != BC_FLOW.periodic
                )
            ),
        )
        bchandler.apply_corner_equilibrium_aa(
            0, 0, self.nz - 1, self.rho, self.v, self.f_comp, es,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
            ti.static(self.bc[0] == BC_FLOW.periodic),
            ti.static(self.bc[2] == BC_FLOW.periodic),
            ti.static(self.bc[5] == BC_FLOW.periodic),
            ti.static(
                self.aa_wall_closure != "nebb"
                and (
                    self.bc[0] != BC_FLOW.periodic
                    or self.bc[2] != BC_FLOW.periodic
                    or self.bc[5] != BC_FLOW.periodic
                )
            ),
        )
        bchandler.apply_corner_equilibrium_aa(
            self.nx - 1, 0, self.nz - 1, self.rho, self.v, self.f_comp, es,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
            ti.static(self.bc[1] == BC_FLOW.periodic),
            ti.static(self.bc[2] == BC_FLOW.periodic),
            ti.static(self.bc[5] == BC_FLOW.periodic),
            ti.static(
                self.aa_wall_closure != "nebb"
                and (
                    self.bc[1] != BC_FLOW.periodic
                    or self.bc[2] != BC_FLOW.periodic
                    or self.bc[5] != BC_FLOW.periodic
                )
            ),
        )
        bchandler.apply_corner_equilibrium_aa(
            0, self.ny - 1, self.nz - 1, self.rho, self.v, self.f_comp, es,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
            ti.static(self.bc[0] == BC_FLOW.periodic),
            ti.static(self.bc[3] == BC_FLOW.periodic),
            ti.static(self.bc[5] == BC_FLOW.periodic),
            ti.static(
                self.aa_wall_closure != "nebb"
                and (
                    self.bc[0] != BC_FLOW.periodic
                    or self.bc[3] != BC_FLOW.periodic
                    or self.bc[5] != BC_FLOW.periodic
                )
            ),
        )
        bchandler.apply_corner_equilibrium_aa(
            self.nx - 1, self.ny - 1, self.nz - 1,
            self.rho, self.v, self.f_comp, es,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
            ti.static(self.bc[1] == BC_FLOW.periodic),
            ti.static(self.bc[3] == BC_FLOW.periodic),
            ti.static(self.bc[5] == BC_FLOW.periodic),
            ti.static(
                self.aa_wall_closure != "nebb"
                and (
                    self.bc[1] != BC_FLOW.periodic
                    or self.bc[3] != BC_FLOW.periodic
                    or self.bc[5] != BC_FLOW.periodic
                )
            ),
        )


    # ES orchestrator: flow BC inlined directly — 6 per-face wrappers eliminated.

    # NEBB AA orchestrator
    @ti.func
    def _nebb_aa_3d_face_x(self, face: ti.template(), i_bdy: ti.i32, j: ti.i32, k: ti.i32, es: ti.i32):
        # Periodic faces: streaming wraps them — never apply a flow BC (mirrors NEE AA).
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            bchandler.apply_NEBB_flow_face_AA(
                face, i_bdy, j, k,
                self.rho, self.v, self.f_comp,
                self.v_BC, self.rho_BC,
                ti.static(self.bc[face] == BC_FLOW.wall),
                ti.static(self.bc[face] == BC_FLOW.inlet),
                ti.static(self.bc[face] == BC_FLOW.outlet),
            ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
                es, self.e19, self.LR, self.w19,
            )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar_aa(face, i_bdy, j, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar_aa(face, i_bdy, j, k)
            self.TS.boundary_condition_scalar_aa(face, i_bdy, j, k)

    @ti.func
    def _nebb_aa_3d_face_y(self, face: ti.template(), i: ti.i32, j_bdy: ti.i32, k: ti.i32, es: ti.i32):
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            bchandler.apply_NEBB_flow_face_AA(
                face, i, j_bdy, k,
                self.rho, self.v, self.f_comp,
                self.v_BC, self.rho_BC,
                ti.static(self.bc[face] == BC_FLOW.wall),
                ti.static(self.bc[face] == BC_FLOW.inlet),
                ti.static(self.bc[face] == BC_FLOW.outlet),
            ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
                es, self.e19, self.LR, self.w19,
            )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar_aa(face, i, j_bdy, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar_aa(face, i, j_bdy, k)
            self.TS.boundary_condition_scalar_aa(face, i, j_bdy, k)

    @ti.func
    def _nebb_aa_3d_face_z(self, face: ti.template(), i: ti.i32, j: ti.i32, k_bdy: ti.i32, es: ti.i32):
        if ti.static(self.bc[face] != BC_FLOW.periodic):
            bchandler.apply_NEBB_flow_face_AA(
                face, i, j, k_bdy,
                self.rho, self.v, self.f_comp,
                self.v_BC, self.rho_BC,
                ti.static(self.bc[face] == BC_FLOW.wall),
                ti.static(self.bc[face] == BC_FLOW.inlet),
                ti.static(self.bc[face] == BC_FLOW.outlet),
            ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
                es, self.e19, self.LR, self.w19,
            )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar_aa(face, i, j, k_bdy)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar_aa(face, i, j, k_bdy)
            self.TS.boundary_condition_scalar_aa(face, i, j, k_bdy)

    @ti.func
    def boundary_condition_nebb_aa(self):
        """AA mode NEBB: 6 face loops → bchandler NEBB AA + shared scalar BC for D3Q19."""
        es = self.even_step[None]
        for j, k in ti.ndrange(self.ny, self.nz):
            self._nebb_aa_3d_face_x(0, 0, j, k, es)
            self._nebb_aa_3d_face_x(1, self.nx - 1, j, k, es)
        for i, k in ti.ndrange(self.nx, self.nz):
            self._nebb_aa_3d_face_y(2, i, 0, k, es)
            self._nebb_aa_3d_face_y(3, i, self.ny - 1, k, es)
        for i, j in ti.ndrange(self.nx, self.ny):
            self._nebb_aa_3d_face_z(4, i, j, 0, es)
            self._nebb_aa_3d_face_z(5, i, j, self.nz - 1, es)

    @ti.func
    def _es_3d_face_x(self, face: ti.template(), i_bdy: ti.i32, j: ti.i32, k: ti.i32):
        bchandler.apply_ES_flow_face_3d(
            face, i_bdy, j, k,
            self.rho, self.v, self.f_comp,
            self.v_BC, self.rho_BC,
            ti.static(self.bc_v[face] == BC.fixedValue),
            ti.static(self.bc_v[face] == BC.zeroGradient),
            ti.static(self.bc_rho[face] == BC.fixedValue),
            ti.static(self.bc_rho[face] == BC.zeroGradient),
            self.e19, self.w19,
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i_bdy, j, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i_bdy, j, k)
            self.TS.boundary_condition_scalar(face, i_bdy, j, k)

    @ti.func
    def _es_3d_face_y(self, face: ti.template(), i: ti.i32, j_bdy: ti.i32, k: ti.i32):
        bchandler.apply_ES_flow_face_3d(
            face, i, j_bdy, k,
            self.rho, self.v, self.f_comp,
            self.v_BC, self.rho_BC,
            ti.static(self.bc_v[face] == BC.fixedValue),
            ti.static(self.bc_v[face] == BC.zeroGradient),
            ti.static(self.bc_rho[face] == BC.fixedValue),
            ti.static(self.bc_rho[face] == BC.zeroGradient),
            self.e19, self.w19,
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i, j_bdy, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j_bdy, k)
            self.TS.boundary_condition_scalar(face, i, j_bdy, k)

    @ti.func
    def _es_3d_face_z(self, face: ti.template(), i: ti.i32, j: ti.i32, k_bdy: ti.i32):
        bchandler.apply_ES_flow_face_3d(
            face, i, j, k_bdy,
            self.rho, self.v, self.f_comp,
            self.v_BC, self.rho_BC,
            ti.static(self.bc_v[face] == BC.fixedValue),
            ti.static(self.bc_v[face] == BC.zeroGradient),
            ti.static(self.bc_rho[face] == BC.fixedValue),
            ti.static(self.bc_rho[face] == BC.zeroGradient),
            self.e19, self.w19,
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i, j, k_bdy)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j, k_bdy)
            self.TS.boundary_condition_scalar(face, i, j, k_bdy)

    @ti.func
    def boundary_condition_es(self):
        """3D ES: 6 face loops → bchandler (data-table driven)."""
        for j, k in ti.ndrange(self.ny, self.nz):
            self._es_3d_face_x(0, 0, j, k)
            self._es_3d_face_x(1, self.nx - 1, j, k)
        for i, k in ti.ndrange(self.nx, self.nz):
            self._es_3d_face_y(2, i, 0, k)
            self._es_3d_face_y(3, i, self.ny - 1, k)
        for i, j in ti.ndrange(self.nx, self.ny):
            self._es_3d_face_z(4, i, j, 0)
            self._es_3d_face_z(5, i, j, self.nz - 1)

    # BOUZIDI (AB) orchestrator
    @ti.func
    def _bouzidi_3d_face_x(self, face: ti.template(), i_bdy: ti.i32, j: ti.i32, k: ti.i32):
        bchandler.apply_bouzidi_flow_face_3d(
            face, i_bdy, j, k,
            self.rho, self.v, self.solid, self.f_comp,
            self.v_BC, self.rho_BC,
            self.e19, self.w19,
            ti.static(self.bc[face] == BC_FLOW.wall),
            ti.static(self.bc[face] == BC_FLOW.inlet),
            ti.static(self.bc[face] == BC_FLOW.outlet),
            ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i_bdy, j, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i_bdy, j, k)
            self.TS.boundary_condition_scalar(face, i_bdy, j, k)

    @ti.func
    def _bouzidi_3d_face_y(self, face: ti.template(), i: ti.i32, j_bdy: ti.i32, k: ti.i32):
        bchandler.apply_bouzidi_flow_face_3d(
            face, i, j_bdy, k,
            self.rho, self.v, self.solid, self.f_comp,
            self.v_BC, self.rho_BC,
            self.e19, self.w19,
            ti.static(self.bc[face] == BC_FLOW.wall),
            ti.static(self.bc[face] == BC_FLOW.inlet),
            ti.static(self.bc[face] == BC_FLOW.outlet),
            ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i, j_bdy, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j_bdy, k)
            self.TS.boundary_condition_scalar(face, i, j_bdy, k)

    @ti.func
    def _bouzidi_3d_face_z(self, face: ti.template(), i: ti.i32, j: ti.i32, k_bdy: ti.i32):
        bchandler.apply_bouzidi_flow_face_3d(
            face, i, j, k_bdy,
            self.rho, self.v, self.solid, self.f_comp,
            self.v_BC, self.rho_BC,
            self.e19, self.w19,
            ti.static(self.bc[face] == BC_FLOW.wall),
            ti.static(self.bc[face] == BC_FLOW.inlet),
            ti.static(self.bc[face] == BC_FLOW.outlet),
            ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i, j, k_bdy)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j, k_bdy)
            self.TS.boundary_condition_scalar(face, i, j, k_bdy)

    @ti.func
    def boundary_condition_bouzidi(self):
        """Bouzidi: 6 face AB loops → bchandler Bouzidi D3Q19 + scalar BC.
        Wall: q-weighted interpolation bounce-back for curved walls; inlet/outlet: NEBB Zou/He fallback."""
        for j, k in ti.ndrange(self.ny, self.nz):
            self._bouzidi_3d_face_x(0, 0, j, k)
            self._bouzidi_3d_face_x(1, self.nx - 1, j, k)
        for i in range(1, self.nx - 1):
            for k in ti.ndrange(self.nz):
                self._bouzidi_3d_face_y(2, i, 0, k)
                self._bouzidi_3d_face_y(3, i, self.ny - 1, k)
        for i in range(1, self.nx - 1):
            for j in range(1, self.ny - 1):
                self._bouzidi_3d_face_z(4, i, j, 0)
                self._bouzidi_3d_face_z(5, i, j, self.nz - 1)

    # NEBB orchestrator: x=faces 0/1, y=2/3, z=4/5; flow via 3 axis helpers.
    @ti.func
    def _nebb_3d_face_x(self, face: ti.template(), i_bdy: ti.i32, j: ti.i32, k: ti.i32):
        bchandler.apply_NEBB_flow_face_3d(
            face, i_bdy, j, k,
            self.rho, self.v, self.F_comp,
            self.v_BC, self.rho_BC,
            self.e19, self.w19,
            ti.static(self.bc[face] == BC_FLOW.wall),
            ti.static(self.bc[face] == BC_FLOW.inlet),
            ti.static(self.bc[face] == BC_FLOW.outlet),
            ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i_bdy, j, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i_bdy, j, k)
            self.TS.boundary_condition_scalar(face, i_bdy, j, k)

    @ti.func
    def _nebb_3d_face_y(self, face: ti.template(), i: ti.i32, j_bdy: ti.i32, k: ti.i32):
        bchandler.apply_NEBB_flow_face_3d(
            face, i, j_bdy, k,
            self.rho, self.v, self.F_comp,
            self.v_BC, self.rho_BC,
            self.e19, self.w19,
            ti.static(self.bc[face] == BC_FLOW.wall),
            ti.static(self.bc[face] == BC_FLOW.inlet),
            ti.static(self.bc[face] == BC_FLOW.outlet),
            ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i, j_bdy, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j_bdy, k)
            self.TS.boundary_condition_scalar(face, i, j_bdy, k)

    @ti.func
    def _nebb_3d_face_z(self, face: ti.template(), i: ti.i32, j: ti.i32, k_bdy: ti.i32):
        bchandler.apply_NEBB_flow_face_3d(
            face, i, j, k_bdy,
            self.rho, self.v, self.F_comp,
            self.v_BC, self.rho_BC,
            self.e19, self.w19,
            ti.static(self.bc[face] == BC_FLOW.wall),
            ti.static(self.bc[face] == BC_FLOW.inlet),
            ti.static(self.bc[face] == BC_FLOW.outlet),
            ti.static(self.bc[face] == BC_FLOW.pressure_inlet),
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i, j, k_bdy)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j, k_bdy)
            self.TS.boundary_condition_scalar(face, i, j, k_bdy)

    @ti.func
    def boundary_condition_nebb(self):
        """NEBB: 6 face loops (interior only) → bchandler NEBB + shared scalar BC, then edge/corner
        reconstruction for D3Q19.

        Edge/corner cells (边点) are shared by 2-3 faces; applying each face's NEBB separately writes
        different missing subsets with inconsistent ρ/v → divergence. So they are reconstructed ONCE:
        the priority face (flow over wall) supplies ρ/v and all 19 dirs are set to feq.
        """
        # Face loops: exclude the edge lines (j/k/i in 1..N-2)
        for j, k in ti.ndrange((1, self.ny - 1), (1, self.nz - 1)):
            self._nebb_3d_face_x(0, 0, j, k)
            self._nebb_3d_face_x(1, self.nx - 1, j, k)
        for i, k in ti.ndrange((1, self.nx - 1), (1, self.nz - 1)):
            self._nebb_3d_face_y(2, i, 0, k)
            self._nebb_3d_face_y(3, i, self.ny - 1, k)
        for i, j in ti.ndrange((1, self.nx - 1), (1, self.ny - 1)):
            self._nebb_3d_face_z(4, i, j, 0)
            self._nebb_3d_face_z(5, i, j, self.nz - 1)

        # 12 edges: x-y, x-z, y-z intersections
        for k in ti.ndrange((1, self.nz - 1),):
            self._nebb_edge_3d(0, 2, 0, 0, k)
            self._nebb_edge_3d(1, 2, self.nx - 1, 0, k)
            self._nebb_edge_3d(0, 3, 0, self.ny - 1, k)
            self._nebb_edge_3d(1, 3, self.nx - 1, self.ny - 1, k)
        for j in ti.ndrange((1, self.ny - 1),):
            self._nebb_edge_3d(0, 4, 0, j, 0)
            self._nebb_edge_3d(1, 4, self.nx - 1, j, 0)
            self._nebb_edge_3d(0, 5, 0, j, self.nz - 1)
            self._nebb_edge_3d(1, 5, self.nx - 1, j, self.nz - 1)
        for i in ti.ndrange((1, self.nx - 1),):
            self._nebb_edge_3d(2, 4, i, 0, 0)
            self._nebb_edge_3d(3, 4, i, self.ny - 1, 0)
            self._nebb_edge_3d(2, 5, i, 0, self.nz - 1)
            self._nebb_edge_3d(3, 5, i, self.ny - 1, self.nz - 1)

        # 8 corners
        self._nebb_corner_3d(0, 2, 4, 0, 0, 0)
        self._nebb_corner_3d(1, 2, 4, self.nx - 1, 0, 0)
        self._nebb_corner_3d(0, 3, 4, 0, self.ny - 1, 0)
        self._nebb_corner_3d(1, 3, 4, self.nx - 1, self.ny - 1, 0)
        self._nebb_corner_3d(0, 2, 5, 0, 0, self.nz - 1)
        self._nebb_corner_3d(1, 2, 5, self.nx - 1, 0, self.nz - 1)
        self._nebb_corner_3d(0, 3, 5, 0, self.ny - 1, self.nz - 1)
        self._nebb_corner_3d(1, 3, 5, self.nx - 1, self.ny - 1, self.nz - 1)

    @ti.func
    def _nebb_edge_3d(
        self,
        fa: ti.template(),
        fb: ti.template(),
        i: ti.i32,
        j: ti.i32,
        k: ti.i32,
    ):
        """Reconstruct an edge cell shared by faces fa/fb (AB mode)."""
        # Priority face resolved at compile time (flow over wall); self.bc is a Python list.
        f_prio = ti.static(_nebb_priority_face(self.bc, fa, fb, fa))
        bchandler.apply_NEBB_flow_face_3d(
            f_prio, i, j, k,
            self.rho, self.v, self.F_comp,
            self.v_BC, self.rho_BC,
            self.e19, self.w19,
            ti.static(self.bc[f_prio] == BC_FLOW.wall),
            ti.static(self.bc[f_prio] == BC_FLOW.inlet),
            ti.static(self.bc[f_prio] == BC_FLOW.outlet),
            ti.static(self.bc[f_prio] == BC_FLOW.pressure_inlet),
        )
        bchandler.apply_corner_equilibrium_3d(
            i, j, k, self.rho, self.v, self.F_comp, 0,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
        )

    @ti.func
    def _nebb_corner_3d(
        self,
        fa: ti.template(),
        fb: ti.template(),
        fc: ti.template(),
        i: ti.i32,
        j: ti.i32,
        k: ti.i32,
    ):
        """Reconstruct a corner cell shared by faces fa/fb/fc (AB mode)."""
        f_prio = ti.static(_nebb_priority_face(self.bc, fa, fb, fc))
        bchandler.apply_NEBB_flow_face_3d(
            f_prio, i, j, k,
            self.rho, self.v, self.F_comp,
            self.v_BC, self.rho_BC,
            self.e19, self.w19,
            ti.static(self.bc[f_prio] == BC_FLOW.wall),
            ti.static(self.bc[f_prio] == BC_FLOW.inlet),
            ti.static(self.bc[f_prio] == BC_FLOW.outlet),
            ti.static(self.bc[f_prio] == BC_FLOW.pressure_inlet),
        )
        bchandler.apply_corner_equilibrium_3d(
            i, j, k, self.rho, self.v, self.F_comp, 0,
            self.nx, self.ny, self.nz, self.e19, self.LR, self.w19,
        )

    # Regularized orchestrator: x=faces 0/1, y=2/3, z=4/5; flow via 3 axis helpers.
    @ti.func
    def _reg_3d_face_x(self, face: ti.template(), i_bdy: ti.i32, j: ti.i32, k: ti.i32):
        bchandler.apply_regularized_flow_face_3d(
            face, i_bdy, j, k,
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
            self.e19, self.LR, self.w19,
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i_bdy, j, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i_bdy, j, k)
            self.TS.boundary_condition_scalar(face, i_bdy, j, k)

    @ti.func
    def _reg_3d_face_y(self, face: ti.template(), i: ti.i32, j_bdy: ti.i32, k: ti.i32):
        bchandler.apply_regularized_flow_face_3d(
            face, i, j_bdy, k,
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
            self.e19, self.LR, self.w19,
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i, j_bdy, k)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j_bdy, k)
            self.TS.boundary_condition_scalar(face, i, j_bdy, k)

    @ti.func
    def _reg_3d_face_z(self, face: ti.template(), i: ti.i32, j: ti.i32, k_bdy: ti.i32):
        bchandler.apply_regularized_flow_face_3d(
            face, i, j, k_bdy,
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
            self.e19, self.LR, self.w19,
        )
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    specie.boundary_condition_scalar(face, i, j, k_bdy)
        if ti.static(self.temperature):
            self.TF.boundary_condition_scalar(face, i, j, k_bdy)
            self.TS.boundary_condition_scalar(face, i, j, k_bdy)

    @ti.func
    def boundary_condition_regularized(self):
        """3D Regularized: 6 face loops → bchandler (data-table driven)."""
        for j, k in ti.ndrange(self.ny, self.nz):
            self._reg_3d_face_x(0, 0, j, k)
            self._reg_3d_face_x(1, self.nx - 1, j, k)
        for i, k in ti.ndrange(self.nx, self.nz):
            self._reg_3d_face_y(2, i, 0, k)
            self._reg_3d_face_y(3, i, self.ny - 1, k)
        for i, j in ti.ndrange(self.nx, self.ny):
            self._reg_3d_face_z(4, i, j, 0)
            self._reg_3d_face_z(5, i, j, self.nz - 1)

    # Plain mass_fraction boundary (post-flow, pre-macro). The in-step NEE species stamp is compiled
    # out for this form; fixedValue faces are reconstructed here against the CURRENT flow inventory;
    # zeroGradient/noSlip keep streaming's link bounce-back (2D contract: _snapshot/_apply_mass_fraction_boundary).

    @ti.kernel
    def _snapshot_mass_fraction_boundary(self):
        """Freeze the streamed species distributions into the per-field g buffer (read-only across all
        faces of the reconstruction kernel).

        Only the INTERIOR NEIGHBOURS of fixedValue faces are read back, so the copy is restricted to
        that one-cell shell; face membership is a ``ti.static`` species BC, so a species with no
        fixedValue face compiles to an empty body and the whole launch is skipped in Python.
        """
        for i in ti.grouped(self.rho):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            for sp in ti.static(list(self.species)):
                if ti.static(not sp.fix and not sp.isInert):
                    in_shell = False
                    if ti.static(sp.BC[0] == BC.fixedValue):
                        in_shell = in_shell or i[0] <= 1
                    if ti.static(sp.BC[1] == BC.fixedValue):
                        in_shell = in_shell or i[0] >= self.nx - 2
                    if ti.static(sp.BC[2] == BC.fixedValue):
                        in_shell = in_shell or i[1] <= 1
                    if ti.static(sp.BC[3] == BC.fixedValue):
                        in_shell = in_shell or i[1] >= self.ny - 2
                    if ti.static(sp.BC[4] == BC.fixedValue):
                        in_shell = in_shell or i[2] <= 1
                    if ti.static(sp.BC[5] == BC.fixedValue):
                        in_shell = in_shell or i[2] >= self.nz - 2
                    if in_shell:
                        for q in ti.static(range(7)):
                            sp.g[i][q] = sp.G_comp[q][i[0], i[1], i[2]]

    @ti.kernel
    def _apply_mass_fraction_boundary(self):
        # One writer per cell, including corners; neighbors are immutable snapshots.
        for i in ti.grouped(self.rho):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if self.solid[i] < 1:
                for sp in ti.static(list(self.species)):
                    if ti.static(not sp.fix and not sp.isInert):
                        # Open convective outlet: rebuild the missing slot (ax `_open_z_scalar_missing`
                        # parity) from the face equilibrium at a capacity estimated from the ARRIVED slots
                        # alone (arrived = C·(1−Σw_miss) → capacity C → rebuild = w_miss·C). Arrived
                        # populations stay untouched, so the advective drift survives.
                        miss_w = 0.0
                        for face in ti.static(range(6)):
                            if ti.static(sp.BC[face] == BC.zeroGradient
                                         and self.bc[face] == BC_FLOW.outlet):
                                on = False
                                if ti.static(face == 0):
                                    on = i[0] == 0
                                elif ti.static(face == 1):
                                    on = i[0] == self.nx - 1
                                elif ti.static(face == 2):
                                    on = i[1] == 0
                                elif ti.static(face == 3):
                                    on = i[1] == self.ny - 1
                                elif ti.static(face == 4):
                                    on = i[2] == 0
                                else:
                                    on = i[2] == self.nz - 1
                                if on:
                                    # D3Q7 non-rest weights are uniform 1/8 → the missing-slot share is a constant.
                                    miss_w += 0.125
                        if miss_w > 0.0:
                            arrived = 0.0
                            for q in ti.static(range(7)):
                                stale = False
                                for face in ti.static(range(6)):
                                    if ti.static(
                                            sp.BC[face] == BC.zeroGradient
                                            and self.bc[face] == BC_FLOW.outlet):
                                        on = False
                                        if ti.static(face == 0):
                                            on = i[0] == 0
                                        elif ti.static(face == 1):
                                            on = i[0] == self.nx - 1
                                        elif ti.static(face == 2):
                                            on = i[1] == 0
                                        elif ti.static(face == 3):
                                            on = i[1] == self.ny - 1
                                        elif ti.static(face == 4):
                                            on = i[2] == 0
                                        else:
                                            on = i[2] == self.nz - 1
                                        if on:
                                            if ti.static(
                                                    q == D3Q7_SCALAR_INFLOW[face]):
                                                stale = True
                                if not stale:
                                    arrived += ti.static(sp.G_comp[q])[i[0], i[1], i[2]]
                            capacity = arrived / (1.0 - miss_w)
                            for face in ti.static(range(6)):
                                if ti.static(sp.BC[face] == BC.zeroGradient
                                             and self.bc[face] == BC_FLOW.outlet):
                                    on = False
                                    if ti.static(face == 0):
                                        on = i[0] == 0
                                    elif ti.static(face == 1):
                                        on = i[0] == self.nx - 1
                                    elif ti.static(face == 2):
                                        on = i[1] == 0
                                    elif ti.static(face == 3):
                                        on = i[1] == self.ny - 1
                                    elif ti.static(face == 4):
                                        on = i[2] == 0
                                    else:
                                        on = i[2] == self.nz - 1
                                    if on:
                                        q_miss = ti.static(
                                            D3Q7_SCALAR_INFLOW[face])
                                        # ANTI-SYMMETRIC NEE rebuild (outflow-correct):
                                        #   G[q_miss] = geq(q_m,C,v) + geq(q_o,C,v) - G[q_out]
                                        # — NOT the neighbour's miss-slot fneq (that imports the upstream
                                        # composition: tracer CONCENTRATING at the outlet, I/I0 0.735 at
                                        # 0.83 residence times). Bookkeeping: rest fixed point, advective
                                        # export u*C to first order, DIFFUSIVE export net = 2*fneq[q_o].
                                        q_out = ti.static(
                                            D3Q7_SCALAR_OUTFLOW[face])
                                        g_out = ti.static(sp.G_comp[q_out])[
                                            i[0], i[1], i[2]]
                                        ti.static(sp.G_comp[q_miss])[
                                            i[0], i[1], i[2]] = (
                                                equilibrium_cs4(
                                                    q_miss, capacity,
                                                    self.v[i], self.w7, self.e7)
                                                + equilibrium_cs4(
                                                    q_out, capacity,
                                                    self.v[i], self.w7, self.e7)
                                                - g_out)
                        # fixedValue faces: current-inventory reconstruction. A cell whose fixedValue face
                        # is CLOSED is owned entirely by the all-7-slot stamp below; INFLOW faces are
                        # EXCLUDED here and handled after it (incoming population is prescribed).
                        has_fixed = False
                        for face in ti.static(range(6)):
                            if ti.static(sp.BC[face] == BC.fixedValue
                                         and not self._face_is_inflow(face)):
                                on = False
                                if ti.static(face == 0):
                                    has_fixed = has_fixed or i[0] == 0
                                elif ti.static(face == 1):
                                    has_fixed = has_fixed or i[0] == self.nx - 1
                                elif ti.static(face == 2):
                                    has_fixed = has_fixed or i[1] == 0
                                elif ti.static(face == 3):
                                    has_fixed = has_fixed or i[1] == self.ny - 1
                                elif ti.static(face == 4):
                                    has_fixed = has_fixed or i[2] == 0
                                else:
                                    has_fixed = has_fixed or i[2] == self.nz - 1
                        if has_fixed:
                            for face in ti.static(range(6)):
                                if ti.static(sp.BC[face] == BC.fixedValue
                                             and not self._face_is_inflow(face)):
                                    on = False
                                    if ti.static(face == 0):
                                        on = i[0] == 0
                                    elif ti.static(face == 1):
                                        on = i[0] == self.nx - 1
                                    elif ti.static(face == 2):
                                        on = i[1] == 0
                                    elif ti.static(face == 3):
                                        on = i[1] == self.ny - 1
                                    elif ti.static(face == 4):
                                        on = i[2] == 0
                                    else:
                                        on = i[2] == self.nz - 1
                                    if on:
                                        if ti.static(
                                                self.species_diffusion_form
                                                == "mass_fraction_porous"):
                                            # Fixed-Y faces reconstruct against the porous capacity
                                            # R=eps*rho_g and the pore velocity (flow rho stamped a silent
                                            # rho/R-1 error, 3.889e-1).
                                            bchandler_scalar.\
                                                apply_mass_fraction_fixed_AB(
                                                    face, i, sp.g, sp.G_comp,
                                                    sp.s_BC,
                                                    self.porous_R,
                                                    self.porous_u,
                                                    self.w7, self.e7,
                                                )
                                        else:
                                            bchandler_scalar.\
                                                apply_mass_fraction_fixed_AB(
                                                    face, i, sp.g, sp.G_comp,
                                                    sp.s_BC,
                                                    self.rho, self.v,
                                                    self.w7, self.e7,
                                                )
                        # fixedValue on an INLET face: incoming slot only. The all-7 NEE stamp reads
                        # `snapshot[neighbor]`, and one step after the first stamp that neighbour's
                        # incoming slot IS what this face wrote last step — with a clean-carrier inlet
                        # (Y_A_face = 0 vs 0.4 inside) it reconstructs ~ -w*phi_nb every step (measured
                        # -4.68e-02 at q=1) and the net fail-stops flags=32. Physically the inflow
                        # population is PRESCRIBED: write ONLY `D3Q7_SCALAR_INFLOW[face]` at the declared
                        # composition; the six arrived slots stay streamed. Positivity by construction:
                        # geq(q, rho*Y, u) = w*rho*Y*(6u^2-4u+1) >= 0 for every |u| (cs^2=1/4).
                        # LAST, so a corner also on a closed fixedValue face keeps its slot.
                        for face in ti.static(range(6)):
                            if ti.static(sp.BC[face] == BC.fixedValue
                                         and self._face_is_inflow(face)):
                                on = False
                                if ti.static(face == 0):
                                    on = i[0] == 0
                                elif ti.static(face == 1):
                                    on = i[0] == self.nx - 1
                                elif ti.static(face == 2):
                                    on = i[1] == 0
                                elif ti.static(face == 3):
                                    on = i[1] == self.ny - 1
                                elif ti.static(face == 4):
                                    on = i[2] == 0
                                else:
                                    on = i[2] == self.nz - 1
                                if on:
                                    q_in = ti.static(D3Q7_SCALAR_INFLOW[face])
                                    # No intermediate `capacity` local: an assignment inside a ti.static branch does not propagate to the enclosing scope.
                                    if ti.static(
                                            self.species_diffusion_form
                                            == "mass_fraction_porous"):
                                        ti.static(sp.G_comp[q_in])[
                                            i[0], i[1], i[2]] = (
                                            equilibrium_cs4(
                                                q_in,
                                                self.porous_R[i] * sp.s_BC[face],
                                                self.porous_u[i],
                                                self.w7, self.e7))
                                    else:
                                        ti.static(sp.G_comp[q_in])[
                                            i[0], i[1], i[2]] = (
                                            equilibrium_cs4(
                                                q_in,
                                                self.rho[i] * sp.s_BC[face],
                                                self.v[i],
                                                self.w7, self.e7))
        # zeroGradient/noSlip walls retain the conservative link bounce-back.
