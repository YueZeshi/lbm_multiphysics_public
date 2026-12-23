"""LBM2D initialization module.

Role:
    LBM2DInitialization mixin: seeds the fields from the configuration --
    lattice constants, MRT tables, default density / velocity / solid
    states, and the distribution initialisation. Owns the state at t=0,
    not the physics of a step.
Callers:
    __init__.py (base of LBM2DSolver); init_simulation() is called by the
    config loader, the runner and the test fixtures.

Covers default fields (rho/v/solid), D2Q9/D2Q5 lattice constants, the D2Q5 MRT
matrices, the initial equilibrium distributions and the boundary profiles.
"""

import numpy as _np
import taichi as ti

from ..util.constant import TAU_MIN
from ..util.flag import (
    BC,
    BC_FLOW,
    COLLISION_MODEL,
    CONDUCTIVITY_MODEL,
    STREAMING_MODEL,
    VISCOSITY_MODEL,
)
from ._core import LBM2DBase


class LBM2DInitialization(LBM2DBase):
    """Initialization routines for the 2D LBM solver."""


    @ti.kernel
    def default_init(self):
        """Initialize density, velocity, and solid fields to default values.
        """
        for i in ti.ndrange(4):
            self.rho_BC[i] = 1.0
            self.v_BC[i] = ti.Vector([0, 0, 0])
        for i in ti.grouped(self.solid):
            self.solid[i] = 0.0
            if ti.static(not self.sparse_grid):
                self.v[i] = ti.Vector([0, 0, 0])
                self.rho[i] = 1.0

    def init_simulation(self):
        """Initialize the full simulation state.
        """
        if getattr(self, "_p_visc_basis_dynamic", False) and not (
            float(getattr(self, "_gas_p0", 0.0)) > 0.0
            and float(getattr(self, "_gas_R", 0.0)) > 0.0
        ):
            # R16: `basis: dynamic` needs rho_g = P0/(R T) to turn mu [Pa s] into
            # nu [m^2/s]; without it the polynomial would be read as a kinematic nu
            # and the flow would be rho_g times too viscous. 3D and ax carry the same
            # backstop.
            raise ValueError(
                "flowProperties.viscosity.basis: 'dynamic' needs "
                "flowProperties.gasState (referencePressure + carrier-gas R) to "
                "convert mu(T) [Pa s] into nu(T) = mu/rho_g. Add the gas state or "
                "use basis: kinematic."
            )
        # `self.TF` only exists when isThermal is on: a flow-only solver must not touch it.
        # Guarding here is what keeps 2D non-thermal init alive (regression 48bb30d4,
        # 2026-11-15, surfaced by tests/core/test_checkpoint_restart.py:386).
        if (
            self.temperature
            and self.TF.conductivity_model == CONDUCTIVITY_MODEL.EUCKEN
            and not float(getattr(self, "_gas_R", 0.0)) > 0.0
        ):
            # Eucken's Cv = cp - R: without a gas state R stays 0 and the kernel would
            # silently return k = cp*mu*1.32. Same contract as 3D and ax.
            raise ValueError(
                "thermalPropertiesFluid.conductivity.type: 'eucken' needs "
                "flowProperties.gasState (referencePressure + carrier-gas R): "
                "Cv = cp - R is undefined without it. Add the gas state or use "
                "constant | polynomial."
            )
        if (
            self.temperature
            and self.TF.conductivity_model == CONDUCTIVITY_MODEL.EUCKEN
            and self.viscosity_model == VISCOSITY_MODEL.SUTHERLAND
            and not getattr(self, "_p_visc_basis_dynamic", False)
        ):
            # Eucken multiplies mu [Pa s] by cv. With `basis: kinematic` the same
            # polynomial is a kinematic coefficient, so mu would be rho_g times too
            # large and the gas conductivity with it. Loud instead of a 2.5x k error.
            raise ValueError(
                "thermalPropertiesFluid.conductivity.type: 'eucken' needs a dynamic "
                "viscosity: set flowProperties.viscosity.basis: dynamic (Eucken's mu "
                "is in Pa s), or use a constant viscosity."
            )
        if (self.species_diffusion_form == "mass_fraction_porous"
                and not getattr(self, "_porous_field_ready", False)):
            # Solid ICs are loaded by now, so eps=1-solid sees the configured
            # porosity. rho_g/q/basis come from the staged chemicalProperties.porous.
            self._auto_build_porous_fields()
        self.init_python()
        if self.sparse_grid:
            self._activate_fluid_blocks()
        if getattr(self, "keep_initial_fields", False):
            # 用户通过 initialCondition.flow.velocity / velocityField 显式设置
            # 了非零初值（load_initial_conditions 在本调用之前已写入 rho/v）：
            # 跳过清零重置，保留预充流场（消边界反射的关键）
            pass
        else:
            self.reset_macro_for_init()
        if self.species_diffusion_form in ("mass_fraction", "mass_fraction_porous"):
            self._species_transport_error[None] = 0
            self.drho.fill(0)
            for sp in self.species:
                sp.dS.fill(0)
        self.init_kernel()
        if self.species_diffusion_form in ("mass_fraction", "mass_fraction_porous"):
            self._validate_species_transport_state()
            self._check_species_transport_error()
        # geometry.<zone>.fixedWall: write the normalised wall temperature only
        # after init_kernel has seeded TS,S (same order as LBM3D init_simulation).
        self._refresh_fixed_wall_temperature()

    @ti.kernel
    def reset_macro_for_init(self):
        """Reset macroscopic fields to initial values (rho=1.0, v=0).
        """
        for i in ti.grouped(self.solid):
            if ti.static(not self.sparse_grid):
                self.rho[i] = 1.0
                self.v[i] = ti.Vector([0.0, 0.0, 0.0])

    def init_python(self):
        """Python-side initialization of MRT matrices, reactions, and scalar fields.
        """
        self.set_species_diffusion_form(self.species_diffusion_form)
        if (self.species_diffusion_form == "mass_fraction_porous"
                and not getattr(self, "_porous_field_ready", False)):
            # Compile-time readiness gate: prescribed porous fields must exist
            # before the transport kernels JIT; auto-build from the loaded solid
            # mask (eps=1-solid) with the staged config parameters.
            self._auto_build_porous_fields()
        self._validate_species_boundary_contract()
        self._compiled_species_diffusion_form = self.species_diffusion_form
        if self.chemistry and getattr(self, "_reaction_field_size", None) != len(self.species):

            if hasattr(self.reactions, "dS"):
                del self.reactions.dS
            self.reactions.dS = ti.Vector.field(len(self.species) + 1, dtype=float)
            self._cell_root.place(self.reactions.dS)
            self.reactions.specieNum = len(self.species)
            self._reaction_field_size = len(self.species)

        # (_scalar_mrt5: scalar TRT/MRT5 with BGK flow — M5 pair needed there too)
        if self.collision_model == COLLISION_MODEL.MRT or self._scalar_mrt5:


            self.M5.from_numpy(
                _np.array(
                    [
                        [
                            1.0,
                            1.0,
                            1.0,
                            1.0,
                            1.0,
                        ],  # m0 = sum(g) — conserved moment (Gram-Schmidt v0)
                        [0.0, 1.0, 0.0, -1.0, 0.0],  # m1 = x-flux
                        [0.0, 0.0, 1.0, 0.0, -1.0],  # m2 = y-flux
                        [
                            -4.0 / 0.9,
                            0.5 / 0.9,
                            0.5 / 0.9,
                            0.5 / 0.9,
                            0.5 / 0.9,
                        ],  # m3 = energy-like (GS w5-orthogonal)
                        [0.0, 1.0, -1.0, 1.0, -1.0],  # m4 = diagonal
                    ],
                    dtype=_np.float32,
                )
            )
            self.invM5.from_numpy(
                _np.array(
                    [
                        [1.0 / 9.0, 0.0, 0.0, -1.0 / 5.0, 0.0],  # g0
                        [2.0 / 9.0, 0.5, 0.0, 1.0 / 20.0, 0.25],  # g1 (east)
                        [2.0 / 9.0, 0.0, 0.5, 1.0 / 20.0, -0.25],  # g2 (north)
                        [2.0 / 9.0, -0.5, 0.0, 1.0 / 20.0, 0.25],  # g3 (west)
                        [2.0 / 9.0, 0.0, -0.5, 1.0 / 20.0, -0.25],  # g4 (south)
                    ],
                    dtype=_np.float32,
                )
            )
            # MRT default relaxation rates — only if not already configured: a
            # setup_mrt_rates() call before init_simulation() sets custom s_magic
            # and overwriting here would destroy it. D2Q9 rates are MRT FLOW only
            # (_scalar_mrt5 with BGK flow has no D2Q9 MRT to configure).
            if (self.collision_model == COLLISION_MODEL.MRT
                    and self.streaming_model != STREAMING_MODEL.SLBM
                    and self.s_mrt[7] == 0.0):
                if self.viscosity_model == VISCOSITY_MODEL.CONSTANT:
                    visco_lu = self.visco[None]  # pre-converted at set_viscosity()
                else:
                    visco_lu = self.visco[None] * self.dt / self.dx**2  # phys → LU
                tau = max(3.0 * visco_lu + 0.5, TAU_MIN)
                self.setup_mrt_rates(tau=tau, s_magic=1.0)

        # Initialize per-field scalar MRT rates after users have had a chance
        # to configure thermal/species diffusivities (aligns with LBM3D).
        self._init_scalar_mrt_rates()

    @ti.kernel
    def static_init_kernel(self):
        """Initialize D2Q9 / D2Q5 lattice constants and simulation control parameters.
        """
        self.e9[0] = ti.Vector([0, 0, 0])
        self.e9[1] = ti.Vector([1, 0, 0])
        self.e9[2] = ti.Vector([0, 1, 0])
        self.e9[3] = ti.Vector([-1, 0, 0])
        self.e9[4] = ti.Vector([0, -1, 0])
        self.e9[5] = ti.Vector([1, 1, 0])
        self.e9[6] = ti.Vector([-1, 1, 0])
        self.e9[7] = ti.Vector([-1, -1, 0])
        self.e9[8] = ti.Vector([1, -1, 0])
        self.w9[0] = 4.0 / 9.0
        self.w9[1] = 1.0 / 9.0
        self.w9[2] = 1.0 / 9.0
        self.w9[3] = 1.0 / 9.0
        self.w9[4] = 1.0 / 9.0
        self.w9[5] = 1.0 / 36.0
        self.w9[6] = 1.0 / 36.0
        self.w9[7] = 1.0 / 36.0
        self.w9[8] = 1.0 / 36.0
        self.e5[0] = ti.Vector([0, 0, 0])
        self.e5[1] = ti.Vector([1, 0, 0])
        self.e5[2] = ti.Vector([0, 1, 0])
        self.e5[3] = ti.Vector([-1, 0, 0])
        self.e5[4] = ti.Vector([0, -1, 0])
        self.w5[0] = 1.0 / 3.0
        self.w5[1] = 1.0 / 6.0
        self.w5[2] = 1.0 / 6.0
        self.w5[3] = 1.0 / 6.0
        self.w5[4] = 1.0 / 6.0
        for i in ti.ndrange(4):
            self.conv_alpha[i] = 0.5
            self.conv_cfl[i] = 1.0
            self.flow_kp[i] = 0.5
            self.flow_ki[i] = 0.05
            self.flow_measure_plane[i] = 3.0
        self.t[None] = 0.0
        self.even_step[None] = False
        self.mrt_reset_counter[None] = (
            0  # feq reset every mrt_reset_interval steps (float32 drift break)
        )

    @ti.func
    def _et_wrap_axis(self, x: ti.i32, lo_periodic: ti.template(), hi_periodic: ti.template(), n: ti.i32) -> ti.i32:
        """Wrap one axis coordinate at periodic faces; −1 marks out-of-domain
        (non-periodic supplier), matching the inline wrap this replaces."""
        xr = x
        if xr < 0:
            if ti.static(lo_periodic):
                xr += n
            else:
                xr = -1
        elif xr >= n:
            if ti.static(hi_periodic):
                xr -= n
            else:
                xr = -1
        return xr

    @ti.func
    def _et_init_point(self, i, rho_local):
        """Esoteric Pull store_f(t=1) init at cell i (Lehmann 2022 Listing A5):
          fi[n][0] = feq_0(n);  fi[n][p] = feq_q(n);  fi[n+e_p][q] = feq_p(n)

        Produces the even-phase state (DDF d in slot LR[d]), so the first
        stream_collide must be the EVEN step. Neighbour writes wrap at PERIODIC
        faces (mirrors np.roll; without wrapping, boundary cells lose DDFs 1,2,5,6
        → mass deficit + spurious initial flow) and are skipped out-of-domain at
        non-periodic faces (the post-kernel BC fills them). In sparse mode the
        target must be fluid (solid<1) so solid blocks stay unactivated."""
        ti.static(self.f_comp[0])[i[0], i[1]] = self.flow.feq9_no_poro(
            0, rho_local, i[0], i[1], i[2]
        )
        # 稀疏模式 ghost 固体补写槽 3,4,7,8：稠密模式由 W/S/SW/SE 邻居（i+e_q）
        # 写入 feq_p(邻居)；稀疏模式下该邻居可能是深层固体（不运行 _et_init_point）
        # 或固体→固体写入被门控跳过 → ghost 槽缺失 → ET 奇数相位读到 0 → 墙碰撞
        # 错误 → 流场污染。此处由本格补写 feq_q(本格)，初值 rho=1、v=0 时与稠密
        # 邻居写入值相等（w_q == w_p）；供应商出域时按周期面回绕门控。
        if ti.static(self.sparse_grid):
            if self.wall_mask[i[0], i[1], i[2]] >= 1 or self.solid[i[0], i[1], i[2]] >= 1:
                for q in ti.static([3, 4, 7, 8]):
                    sx = self._et_wrap_axis(
                        i[0] + self.e9[q][0],
                        ti.static(self.bc[0] == BC_FLOW.periodic),
                        ti.static(self.bc[1] == BC_FLOW.periodic),
                        self.nx,
                    )
                    sy = self._et_wrap_axis(
                        i[1] + self.e9[q][1],
                        ti.static(self.bc[2] == BC_FLOW.periodic),
                        ti.static(self.bc[3] == BC_FLOW.periodic),
                        self.ny,
                    )
                    if 0 <= sx < self.nx and 0 <= sy < self.ny:
                        ti.static(self.f_comp[q])[i[0], i[1]] = self.flow.feq9_no_poro(
                            q, rho_local, i[0], i[1], i[2]
                        )
        for p, q in ti.static([(1, 3), (2, 4), (5, 7), (6, 8)]):
            ti.static(self.f_comp[p])[i[0], i[1]] = self.flow.feq9_no_poro(
                q, rho_local, i[0], i[1], i[2]
            )
            nb_x = i[0] + self.e9[p][0]
            nb_y = i[1] + self.e9[p][1]

            nb_x = self._et_wrap_axis(
                nb_x,
                ti.static(self.bc[0] == BC_FLOW.periodic),
                ti.static(self.bc[1] == BC_FLOW.periodic),
                self.nx,
            )
            nb_y = self._et_wrap_axis(
                nb_y,
                ti.static(self.bc[2] == BC_FLOW.periodic),
                ti.static(self.bc[3] == BC_FLOW.periodic),
                self.ny,
            )
            if 0 <= nb_x < self.nx and 0 <= nb_y < self.ny:
                # 稀疏模式：源是流体 OR 目标是流体才写邻居槽。ET 扭曲布局中槽
                # 3,4,7,8 只能由邻居写入，而仅当目标为流体时 ghost 固体会缺这些
                # 槽 → ET 奇数相位读到 0 → 墙碰撞错误 → 全局流场污染。
                if (
                    ti.static(not self.sparse_grid)
                    or (self.wall_mask[i[0], i[1], i[2]] < 1 and self.solid[i[0], i[1], i[2]] < 1)
                    or (self.wall_mask[nb_x, nb_y, i[2]] < 1 and self.solid[nb_x, nb_y, i[2]] < 1)
                ):
                    ti.static(self.f_comp[q])[nb_x, nb_y] = self.flow.feq9_no_poro(
                        p, rho_local, i[0], i[1], i[2]
                    )

    @ti.func
    def _init_fluid_scalar_g(self, i, sync_ab: ti.template()):
        """Initialize fluid scalar D2Q5 g_comp (species + TF) at cell i.

        sync_ab → also mirror into G_comp (AB double-buffer); SLBM/AA skip."""
        for s in ti.static(range(5)):
            if ti.static(self.chemistry):
                for specie in ti.static(list(self.species)):
                    if ti.static(not specie.fix):
                        ti.static(specie.g_comp[s])[i[0], i[1]] = specie.geq5(
                            s, specie.S[i], i[0], i[1], i[2]
                        )
                        if ti.static(sync_ab):
                            ti.static(specie.G_comp[s])[i[0], i[1]] = ti.static(
                                specie.g_comp[s]
                            )[i[0], i[1]]
            if ti.static(self.temperature):
                ti.static(self.TF.g_comp[s])[i[0], i[1]] = self.TF.geq5(
                    s, self.TF.S[i], i[0], i[1], i[2]
                )
                if ti.static(sync_ab):
                    ti.static(self.TF.G_comp[s])[i[0], i[1]] = ti.static(
                        self.TF.g_comp[s]
                    )[i[0], i[1]]

    @ti.func
    def _init_ts_g(self, i, sync_ab: ti.template()):
        """Initialize solid-temperature D2Q5 g_comp at cell i (always — solid
        cells also need a temperature field). sync_ab mirrors into G_comp."""
        if ti.static(self.temperature):
            for s in ti.static(range(5)):
                ti.static(self.TS.g_comp[s])[i[0], i[1]] = self.TS.geq5(
                    s, self.TS.S[i], i[0], i[1], i[2]
                )
                if ti.static(sync_ab):
                    ti.static(self.TS.G_comp[s])[i[0], i[1]] = ti.static(self.TS.g_comp[s])[
                        i[0], i[1]
                    ]

    @ti.func
    def _init_all_distributions(self, iter_field: ti.template()):
        """Initialize all D2Q9/D2Q5 distributions over ``iter_field``.
        """
        if ti.static(self.streaming_model == STREAMING_MODEL.SLBM):

            for i in ti.grouped(iter_field):
                self.v[i] = ti.Vector([0.0, 0.0, 0.0])
                self.u_slbm[i] = ti.Vector([0.0, 0.0, 0.0])
                # Initialize scalar g_comp for all scalar fields (species + TF), as
                # the full LBM init below does: otherwise _aa_scalar_point reads zero
                # g_comp on step 1 and produces garbage S (negative temperatures).
                self._init_fluid_scalar_g(i, False)
                self._init_ts_g(i, False)
        else:
            for i in ti.grouped(iter_field):
                if ti.static(self.poro):
                    if ti.static(self.chemistry):  # Compute solid material density
                        self.rhos[i] = 0.0
                        for specie in ti.static(list(self.species)):
                            if ti.static(specie.fix):
                                self.rhos[i] += specie.S[i]
                # 稀疏模式：只初始化流体格点的 D2Q9 分布函数
                # （ghost 固体 f_comp 由 _activate_fluid_blocks 写入）
                if ti.static(not self.sparse_grid) or (self.wall_mask[i] < 1 and self.solid[i] < 1):
                    if ti.static(self.streaming_model == STREAMING_MODEL.ET):

                        self._et_init_point(i, self.rho[i])
                    else:
                        for s in ti.static(range(9)):
                            ti.static(self.f_comp[s])[i[0], i[1]] = self.flow.feq9_no_poro(
                                s, self.rho[i], i[0], i[1], i[2]
                            )
                            if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                                ti.static(self.F_comp[s])[i[0], i[1]] = ti.static(
                                    self.f_comp[s]
                                )[i[0], i[1]]
                    self._init_fluid_scalar_g(
                        i, ti.static(self.streaming_model == STREAMING_MODEL.AB)
                    )

                self._init_ts_g(i, ti.static(self.streaming_model == STREAMING_MODEL.AB))
                # Initial solid intrinsic density rho1 = rhos / solid (pure fluid cells remain 0)
                if ti.static(self.poro and self.chemistry):
                    if self.solid[i] > 0:
                        self.rho1[i] = self.rhos[i] / self.solid[i]

    def init_kernel(self):
        """Lock the static transport form even for direct distribution initialization."""
        self.set_species_diffusion_form(self.species_diffusion_form)
        if (self.species_diffusion_form == "mass_fraction_porous"
                and not getattr(self, "_porous_field_ready", False)):
            # Direct init_kernel callers bypass init_simulation; the readiness
            # gate must hold here too (auto-build from the solid mask).
            self._auto_build_porous_fields()
        self._validate_species_boundary_contract()
        self._compiled_species_diffusion_form = self.species_diffusion_form
        # Compile-time switch for the species correction velocity: equal constant
        # diffusivities make sum(D grad Y) vanish, so the stencil is not traced.
        self._correction_needed = self.species_correction_needed()
        self._init_distribution_kernel()

    @ti.kernel
    def _init_distribution_kernel(self):
        """Initialize all D2Q9 and D2Q5 distribution functions at every cell.
        """
        if ti.static(self.sparse_grid):
            self._init_all_distributions(self._sparse_iter)
        else:
            self._init_all_distributions(self.solid)
        self.init_boundary()

    @ti.func
    def _needs_activate(self, i):
        """Sparse-block activation predicate: domain boundary, solid-adjacent
        ghost layer, or fluid cell."""
        need_activate = False

        if i[0] == 0 or i[0] == self.nx - 1 or i[1] == 0 or i[1] == self.ny - 1:
            need_activate = True

        if not need_activate and (self.wall_mask[i] >= 1 or self.solid[i] >= 1):
            for d in ti.static(
                [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
            ):
                nb = ti.Vector([i[0] + d[0], i[1] + d[1], i[2]])
                if 0 <= nb[0] < self.nx and 0 <= nb[1] < self.ny:
                    if self.wall_mask[nb] < 1 and self.solid[nb] < 1:
                        need_activate = True

        if not need_activate and self.wall_mask[i] < 1 and self.solid[i] < 1:
            need_activate = True
        return need_activate

    @ti.func
    def _activate_point(self, i):
        """Write default macro + equilibrium distributions for an activated cell.

        两阶段：``_sparse_defaults_done == 0`` 时才写默认宏量（rho=1/v=0）；app
        在 init_simulation 前预激活并覆盖用户 IC 后，二次激活跳过默认宏量、按
        **当前**（IC）宏量播种平衡分布，与稠密模式「IC 先写、init_kernel 据此
        算平衡态」一致。"""
        self._sparse_iter[i] = 0.0
        if ti.static(self.sparse_grid):
            if self._sparse_defaults_done[None] == 0:

                self.rho[i] = 1.0
                self.v[i] = ti.Vector([0.0, 0.0, 0.0])
        rho_i = self.rho[i]
        # D2Q9 distribution functions only exist for AB / AA
        # (SLBM has no f_comp — it operates on macroscopic ρ,u only)
        if ti.static(self.streaming_model != STREAMING_MODEL.SLBM):

            if ti.static(self.streaming_model == STREAMING_MODEL.ET):
                # Esoteric Pull store_f(t=1) init — twisted slot layout
                # (DDF d lives in slot LR[d] during the even phase)
                self._et_init_point(i, rho_i)
            else:
                for s in ti.static(range(9)):
                    val = self.flow.feq9_no_poro(s, rho_i, i[0], i[1], i[2])
                    ti.static(self.f_comp[s])[i[0], i[1]] = val
                    if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                        ti.static(self.F_comp[s])[i[0], i[1]] = val

            if ti.static(self.temperature):
                for s in ti.static(range(5)):
                    tf_val = self.TF.geq5(s, self.TF.S[i], i[0], i[1], i[2])
                    ti.static(self.TF.g_comp[s])[i[0], i[1]] = tf_val
                    if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                        ti.static(self.TF.G_comp[s])[i[0], i[1]] = tf_val
                for s in ti.static(range(5)):
                    ts_val = self.TS.geq5(s, self.TS.S[i], i[0], i[1], i[2])
                    ti.static(self.TS.g_comp[s])[i[0], i[1]] = ts_val
                    if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                        ti.static(self.TS.G_comp[s])[i[0], i[1]] = ts_val
            if ti.static(self.chemistry):
                for specie in ti.static(list(self.species)):
                    if ti.static(not specie.fix):
                        for s in ti.static(range(5)):
                            sp_val = specie.geq5(s, specie.S[i], i[0], i[1], i[2])
                            ti.static(specie.g_comp[s])[i[0], i[1]] = sp_val
                            if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                                ti.static(specie.G_comp[s])[i[0], i[1]] = sp_val

    def _activate_fluid_blocks(self):
        """激活入口（Python 包装）：kernel + 首次激活后的完整性自检。

        Taichi 1.7.4 pointer 漏访无法按坏集合枚举，故以首次激活后的读回校验
        为权威门卫（默认宏量没写到的应激活格点 > 0 即 ValueError）。"""
        first = int(self._sparse_defaults_done[None]) == 0
        self._activate_fluid_blocks_kernel()
        if first:
            self._verify_activation_completeness()

    def _verify_activation_completeness(self):
        """校验首次激活确实覆盖了全部应激活格点（numpy 复刻 _needs_activate）。"""
        solid = self.solid.to_numpy()[:, :, 0]
        np = _np
        rho = self.rho.to_numpy()[: self.nx, : self.ny, 0]
        wall = self.wall_mask.to_numpy()[: self.nx, : self.ny, 0]
        fluid = (solid < 1) & (wall < 1)
        blocked = ~fluid
        need = np.zeros_like(fluid)
        need[0, :] = need[-1, :] = True
        need[:, 0] = need[:, -1] = True
        fluid_p = np.pad(fluid, 1)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                nb = fluid_p[1 + dx: 1 + dx + solid.shape[0],
                             1 + dy: 1 + dy + solid.shape[1]]
                need |= blocked & nb
        need |= fluid
        missed = need & (rho != 1.0)
        n_miss = int(missed.sum())
        if n_miss:
            idx = np.argwhere(missed)[:5].tolist()
            raise ValueError(
                f"稀疏激活完整性校验失败：{n_miss} 个应激活格点未被写入 "
                f"(Taichi 1.7.4 pointer 树漏访, 如 {idx})。"
                "请调整网格尺寸（改变某维块数）或改用 dense 模式。"
            )

    @ti.kernel
    def apply_ic_sparse(self, rho_src: ti.template(), v_src: ti.template()):
        for i in ti.grouped(self._sparse_iter):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if self.solid[i] < 1:
                self.rho[i] = rho_src[i[0], i[1], i[2]]
                self.v[i] = v_src[i[0], i[1], i[2]]

    @ti.kernel
    def restore_sparse_flow(
        self,
        rho_src: ti.template(),
        drho_src: ti.template(),
        v_src: ti.template(),
        f_src: ti.template(),
        F_src: ti.template(),
    ):
        """checkpoint 稀疏恢复：from_numpy 会物化块，故走 staging 稠密数组 →
        已物化块内逐格拷贝。"""
        for i in ti.grouped(self._sparse_iter):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            self.rho[i] = rho_src[i[0], i[1], i[2]]
            self.drho[i] = drho_src[i[0], i[1], i[2]]
            self.v[i] = v_src[i[0], i[1], i[2]]
            for k in ti.static(range(9)):
                # f_comp/F_comp 挂 2D 树（ti.ij）→ 2D 索引；宏量挂 3D 根 → 3D 索引
                self.f_comp[k][i[0], i[1]] = f_src[i[0], i[1], i[2]][k]
                if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                    self.F_comp[k][i[0], i[1]] = F_src[i[0], i[1], i[2]][k]

    @ti.kernel
    def _activate_fluid_blocks_kernel(self):
        """预激活稀疏场所在块并写入正确初值。
        """
        for i in ti.grouped(self.solid):
            if self._needs_activate(i):
                self._activate_point(i)
        self._sparse_defaults_done[None] = 1

    @ti.func
    def _init_boundary_face(self, face: ti.template()):
        """Initialize velocity/density BC profiles for one face.
        """
        if ti.static(face < 2):

            if ti.static(self.bc[face] == BC_FLOW.inlet_flow):
                v_face = self.flow_BC[face] / self.ny / self.nz
                for j, k in ti.ndrange(self.ny, self.nz):
                    self.v_bc_profile[face][0, j, k] = ti.Vector([v_face, 0, 0])
                    if ti.static(face == 0):
                        self.v[0, j, k] = ti.Vector([v_face, 0, 0])
                        self.v[1, j, k] = ti.Vector([v_face, 0, 0])
            if ti.static(self.bc[face] == BC_FLOW.inlet
                         or self.bc[face] == BC_FLOW.wall
                         or self.bc[face] == BC_FLOW.outlet_convective):
                for j, k in ti.ndrange(self.ny, self.nz):
                    # velocityProfile: when the loader installed a per-cell profile
                    # (set_v_bc_profile -> active flag) the field already holds it
                    # and only the boundary-cell macro stamp reads it; otherwise
                    # flatten from the scalar v_BC. No if/else-assigned temp: the
                    # Taichi frontend rejects cross-branch locals.
                    if self.v_bc_profile_active[face] != 0:
                        if ti.static(face == 0):
                            self.v[0, j, k] = self.v_bc_profile[face][0, j, k]
                        if ti.static(face == 1):
                            self.v[self.nx - 1, j, k] = self.v_bc_profile[face][0, j, k]
                    else:
                        self.v_bc_profile[face][0, j, k] = self.v_BC[face]
                        if ti.static(face == 0):
                            self.v[0, j, k] = self.v_BC[face]
                        if ti.static(face == 1):
                            self.v[self.nx - 1, j, k] = self.v_BC[face]
            if ti.static(self.bc_v[face] == BC.convective):
                for j, k in ti.ndrange(self.ny, self.nz):
                    self.v_bc_profile[face][0, j, k] = ti.Vector([0.0, 0.0, 0.0])
                    self.rho_bc_profile[face][0, j, k] = 1.0
            for j, k in ti.ndrange(self.ny, self.nz):
                self.rho_bc_profile[face][0, j, k] = self.rho_BC[face]
        else:

            if ti.static(self.bc[face] == BC_FLOW.inlet_flow):
                v_face = self.flow_BC[face] / self.nx / self.nz
                for i, k in ti.ndrange(self.nx, self.nz):
                    self.v_bc_profile[face][i, 0, k] = ti.Vector([0, v_face, 0])
            if ti.static(self.bc[face] == BC_FLOW.inlet
                         or self.bc[face] == BC_FLOW.wall
                         or self.bc[face] == BC_FLOW.outlet_convective):
                for i, k in ti.ndrange(self.nx, self.nz):

                    if self.v_bc_profile_active[face] != 0:
                        if ti.static(face == 2):
                            self.v[i, 0, k] = self.v_bc_profile[face][i, 0, k]
                        if ti.static(face == 3):
                            self.v[i, self.ny - 1, k] = self.v_bc_profile[face][i, 0, k]
                    else:
                        self.v_bc_profile[face][i, 0, k] = self.v_BC[face]
                        if ti.static(face == 2):
                            self.v[i, 0, k] = self.v_BC[face]
                        if ti.static(face == 3):
                            self.v[i, self.ny - 1, k] = self.v_BC[face]
            if ti.static(self.bc_v[face] == BC.convective):
                for i, k in ti.ndrange(self.nx, self.nz):
                    self.v_bc_profile[face][i, 0, k] = ti.Vector([0.0, 0.0, 0.0])
                    self.rho_bc_profile[face][i, 0, k] = 1.0
            for i, k in ti.ndrange(self.nx, self.nz):
                self.rho_bc_profile[face][i, 0, k] = self.rho_BC[face]

    @ti.func
    def init_boundary(self):
        """Initialize boundary profiles for velocity, density, and flow rate BCs.
        """
        for face in ti.static(range(4)):
            self._init_boundary_face(face)
