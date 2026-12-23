"""LBM3D step sources -- AA scalar point kernels for temperature and chemistry.

Role:
    LBM3DStepSources mixin: the AA scalar point kernels (_aa_tf_point,
    _aa_ts_point, _aa_chemistry_point) for the single-buffer AA layout. Kernels
    only; dispatch stays in _evolution.py.
Callers:
    __init__.py (first base of LBM3DSolver, so its methods resolve ahead of the
    evolution mixin).
"""
import taichi as ti

from ..util.constant import OMEGA_BGK_MAX, RHO_INVENTORY_FLOOR
from ..util.flag import BC, COLLISION_MODEL
from . import _collision as collision
from ._core import LBM3DBase


# NOTE: intentionally NOT @ti.data_oriented -- only LBM3DSolver + LBM3DBase carry the
# binding hook (each data-oriented MRO class adds a __getattribute__ hop); see __init__.py.
class LBM3DStepSources(LBM3DBase):
    """AA scalar source terms — temperature + chemistry D3Q7 point kernels."""

    @ti.func
    def _scalar_aa_read_nb(self, field: ti.template(), idx, e, solid_mode: ti.template()):
        """面感知 AA 标量偶数步读。

        periodic 面回绕，非周期面钳到内部邻格（零梯度读），无条件回绕会让非周期面的读跨越到
        对面。``solid_mode``：1 = TS（纯流体邻格自读），2 = TF/物种（纯固体邻格自读）。
        """
        nb = idx - e
        if nb[0] < 0:
            if ti.static(field.BC[0] == BC.periodic):
                nb[0] = self.nx - 1
            else:
                nb[0] = 1
        elif nb[0] >= self.nx:
            if ti.static(field.BC[1] == BC.periodic):
                nb[0] = 0
            else:
                nb[0] = self.nx - 2
        if nb[1] < 0:
            if ti.static(field.BC[2] == BC.periodic):
                nb[1] = self.ny - 1
            else:
                nb[1] = 1
        elif nb[1] >= self.ny:
            if ti.static(field.BC[3] == BC.periodic):
                nb[1] = 0
            else:
                nb[1] = self.ny - 2
        if nb[2] < 0:
            if ti.static(field.BC[4] == BC.periodic):
                nb[2] = self.nz - 1
            else:
                nb[2] = 1
        elif nb[2] >= self.nz:
            if ti.static(field.BC[5] == BC.periodic):
                nb[2] = 0
            else:
                nb[2] = self.nz - 2
        if ti.static(solid_mode == 1):
            if self.solid[nb] <= 0:
                nb = idx
        elif ti.static(solid_mode == 2):
            if self.solid[nb] >= 1:
                nb = idx
        return nb

    @ti.func
    def _scalar_aa_write_ip(self, field: ti.template(), idx, e, solid_mode: ti.template()):
        """面感知 AA 标量偶数步写目标。

        periodic 面回绕，非周期面丢弃（ok=0 -> 调用方写回本格 LR 槽）。
        """
        ip = idx + e
        ok = 1
        if ip[0] < 0:
            if ti.static(field.BC[0] == BC.periodic):
                ip[0] = self.nx - 1
            else:
                ok = 0
        elif ip[0] >= self.nx:
            if ti.static(field.BC[1] == BC.periodic):
                ip[0] = 0
            else:
                ok = 0
        if ip[1] < 0:
            if ti.static(field.BC[2] == BC.periodic):
                ip[1] = self.ny - 1
            else:
                ok = 0
        elif ip[1] >= self.ny:
            if ti.static(field.BC[3] == BC.periodic):
                ip[1] = 0
            else:
                ok = 0
        if ip[2] < 0:
            if ti.static(field.BC[4] == BC.periodic):
                ip[2] = self.nz - 1
            else:
                ok = 0
        elif ip[2] >= self.nz:
            if ti.static(field.BC[5] == BC.periodic):
                ip[2] = 0
            else:
                ok = 0
        if ti.static(solid_mode == 1):
            if ok == 1 and self.solid[ip] <= 0:
                ok = 0
        elif ti.static(solid_mode == 2):
            if ok == 1 and self.solid[ip] >= 1:
                ok = 0
        return ip, ok

    @ti.func
    def _aa_tf_point(
        self, idx, even_step: ti.template(), u_local_vec, t_local, tf_delay, solid_local
    ):
        if ti.static(self.temperature):
            if t_local >= tf_delay and solid_local < 1:
                g_local = ti.Vector([0.0] * 7)
                for q in ti.static(range(7)):
                    e = self.e7[q]
                    if even_step:
                        ip = self._scalar_aa_read_nb(self.TF, idx, e, 2)
                        g_local[q] = ti.static(self.TF.g_comp[q])[ip[0], ip[1], ip[2]]
                    else:
                        g_local[q] = ti.static(self.TF.g_comp[self.LR[q]])[idx[0], idx[1], idx[2]]
                    if g_local[q] != g_local[q]:
                        g_local[q] = 0.0
                S_local = 0.0
                for q in ti.static(range(7)):
                    S_local += g_local[q]
                if S_local != S_local:
                    S_local = 0.0
                # Trange 是仿射映射：存零阶矩本身，只挡 NaN 垃圾，绝对单位的非负整流会把过松弛的
                # 负零阶矩抬回，等价于每步注入。
                self.TF.S[idx] = S_local
                g_collided = ti.Vector([0.0] * 7)
                if ti.static(self.collision_model == COLLISION_MODEL.MRT):
                    g_collided = collision.mrt_collide_D3Q7(
                        g_local, S_local, u_local_vec,
                        self.TF.tau(idx), self.TF.dS[idx],
                        self.e7, self.w7, self.M7, self.invM7, self.TF.s_mrt_q7,
                    )
                else:
                    g_collided = collision.bgk_collide_D3Q7(
                        g_local, S_local, u_local_vec,
                        self.TF.tau(idx), self.TF.dS[idx],
                        self.e7, self.w7,
                    )
                for q in ti.static(range(7)):
                    e = self.e7[q]
                    if even_step:
                        ip, ok = self._scalar_aa_write_ip(self.TF, idx, e, 2)
                        if ok == 1:
                            ti.static(self.TF.g_comp[self.LR[q]])[ip[0], ip[1], ip[2]] = g_collided[q]
                        else:
                            # 非周期面外流丢弃：写回本格 LR 槽（镜像流场 AA）
                            ti.static(self.TF.g_comp[self.LR[q]])[idx[0], idx[1], idx[2]] = g_collided[q]
                    else:
                        ti.static(self.TF.g_comp[q])[idx[0], idx[1], idx[2]] = g_collided[q]

    @ti.func
    def _aa_ts_point(
        self, idx, even_step: ti.template(), u_local_vec, t_local, ts_delay, solid_local
    ):
        if ti.static(self.temperature):
            if t_local >= ts_delay and solid_local > 0:
                g_local = ti.Vector([0.0] * 7)
                for q in ti.static(range(7)):
                    e = self.e7[q]
                    if even_step:
                        ip = self._scalar_aa_read_nb(self.TS, idx, e, True)
                        g_local[q] = ti.static(self.TS.g_comp[q])[ip[0], ip[1], ip[2]]
                    else:
                        g_local[q] = ti.static(self.TS.g_comp[self.LR[q]])[idx[0], idx[1], idx[2]]
                    if g_local[q] != g_local[q]:
                        g_local[q] = 0.0
                S_local = 0.0
                for q in ti.static(range(7)):
                    S_local += g_local[q]
                if S_local != S_local:
                    S_local = 0.0
                # Trange 是仿射映射（同 _aa_tf_point）：存零阶矩本身，只挡 NaN。
                self.TS.S[idx] = S_local
                g_collided = ti.Vector([0.0] * 7)
                if ti.static(self.collision_model == COLLISION_MODEL.MRT):
                    # TS 静止 (u=0)，但 tau 必须显式传入：漏传会使参数整体错位且少一个实参，
                    # AA+MRT+thermal 首次 JIT 直接失败。
                    g_collided = collision.mrt_collide_D3Q7(
                        g_local, S_local, ti.Vector([0.0, 0.0, 0.0]),
                        self.TS.tau(idx), self.TS.dS[idx],
                        self.e7, self.w7, self.M7, self.invM7, self.TS.s_mrt_q7,
                    )
                else:
                    g_collided = collision.bgk_collide_D3Q7(
                        g_local, S_local, ti.Vector([0.0, 0.0, 0.0]),
                        self.TS.tau(idx), self.TS.dS[idx],
                        self.e7, self.w7,
                    )
                for q in ti.static(range(7)):
                    e = self.e7[q]
                    if even_step:
                        ip, ok = self._scalar_aa_write_ip(self.TS, idx, e, True)
                        if ok == 1:
                            ti.static(self.TS.g_comp[self.LR[q]])[ip[0], ip[1], ip[2]] = g_collided[q]
                        else:
                            # 非周期面丢弃 / 纯流体目标反弹（H5）：写回本格 LR 槽
                            ti.static(self.TS.g_comp[self.LR[q]])[idx[0], idx[1], idx[2]] = g_collided[q]
                    else:
                        ti.static(self.TS.g_comp[q])[idx[0], idx[1], idx[2]] = g_collided[q]

    @ti.func
    def _aa_specie_read(self, specie: ti.template(), idx, even_step):
        """AA D3Q7 read of one species distribution with NaN sanitize.

        Returns (g_local, S_local). even_step reads face-aware upwind neighbours; odd_step reads the
        own-cell LR slots (single-buffer even-odd pattern).
        """
        g_local = ti.Vector([0.0] * 7)
        for q in ti.static(range(7)):
            e = self.e7[q]
            if even_step:
                ip = self._scalar_aa_read_nb(specie, idx, e, 2)
                g_local[q] = ti.static(specie.g_comp[q])[ip[0], ip[1], ip[2]]
            else:
                g_local[q] = ti.static(specie.g_comp[self.LR[q]])[idx[0], idx[1], idx[2]]
            # NaN-only 垃圾守卫：`g < -tol -> 0` 腿会把过松弛欠冲的负分量清零，Σg_local 被抬高后
            # 在写回时按差注入。
            if g_local[q] != g_local[q]:
                g_local[q] = 0.0
        S_local = 0.0
        for q in ti.static(range(7)):
            S_local += g_local[q]
        if S_local != S_local:
            S_local = 0.0
        return g_local, S_local

    @ti.func
    def _aa_specie_collide(self, specie: ti.template(), idx, g_local, S_local, u_local_vec, dS_raw):
        """AA D3Q7 species collision (BGK/MRT) for the normalized S."""
        g_collided = ti.Vector([0.0] * 7)
        if ti.static(self.collision_model == COLLISION_MODEL.MRT):
            g_collided = collision.mrt_collide_D3Q7(
                g_local, S_local, u_local_vec,
                specie.tau(idx), dS_raw,
                self.e7, self.w7, self.M7, self.invM7, specie.s_mrt_q7,
            )
        else:
            # 物种 BGK omega 上限与 AB 对齐（ti.min(1/tau, OMEGA_BGK_MAX)）：tau in (0.5001, 0.5556]
            # 在 AB 被钳到 1.8，AA 无钳时 omega->2 有偶发 NaN 风险。TF/TS 两侧都无钳。
            tau_eff = ti.max(specie.tau(idx), 1.0 / OMEGA_BGK_MAX)
            g_collided = collision.bgk_collide_D3Q7(
                g_local, S_local, u_local_vec,
                tau_eff, dS_raw,
                self.e7, self.w7,
            )
        return g_collided

    @ti.func
    def _aa_specie_write(self, specie: ti.template(), idx, even_step, g_collided):
        """AA D3Q7 species write with LR direction mapping; non-periodic faces bounce back."""
        for q in ti.static(range(7)):
            e = self.e7[q]
            if even_step:
                ip, ok = self._scalar_aa_write_ip(specie, idx, e, 2)
                if ok == 1:
                    ti.static(specie.g_comp[self.LR[q]])[ip[0], ip[1], ip[2]] = g_collided[q]
                else:
                    ti.static(specie.g_comp[self.LR[q]])[idx[0], idx[1], idx[2]] = g_collided[q]
            else:
                ti.static(specie.g_comp[q])[idx[0], idx[1], idx[2]] = g_collided[q]

    @ti.func
    def _aa_chemistry_point(
        self,
        idx,
        even_step: ti.template(),
        u_local_vec,
        rho_local,
        t_local,
        chem_delay,
        solid_local,
    ):
        """AA: chemical species D3Q7 read+collide+write (single point).

        Matches the AB pattern: normalize non-FIX species' S by Yall before update_dS, so reaction
        rates compute from mass fractions (not raw concentrations).
        """
        if ti.static(self.chemistry):
            if t_local >= chem_delay:
                self.rhos[idx] = 0.0
                # rhos = 固相密度 Σ FIX S（镜像 AB _ab_macro_scalar_dense）：只加惰性分数会让换热 dT
                # 分母小 400 倍，表面瞬时加热到炉温。
                for specie in ti.static(list(self.species)):
                    if ti.static(specie.fix):
                        self.rhos[idx] += specie.S[idx]
                Yall = 0.0
                for specie in ti.static(list(self.species)):
                    if ti.static(not specie.fix and not specie.isInert):
                        if solid_local < 1:
                            _, S_local = self._aa_specie_read(specie, idx, even_step)
                            Yall += ti.max(S_local, 0.0)

                if ti.static(self._has_inert_specie):
                    self.inertSpecie.S[idx] = 1.0

                for specie in ti.static(list(self.species)):
                    if ti.static(not specie.fix):
                        if ti.static(not specie.isInert):
                            if solid_local < 1:
                                g_local, S_local = self._aa_specie_read(specie, idx, even_step)
                                # raw_S 必须是 Σg 真值（物种 blob 门钉这条自洽断言）。
                                specie.raw_S[idx] = S_local
                                if Yall > 1e-20:
                                    specie.S[idx] = ti.max(S_local, 0.0) / Yall
                                else:
                                    specie.S[idx] = 0.0
                                dS_local = specie.dS[idx]
                                # 旧的「S_local < EPS 且 dS<=0 -> 整格清零」注入腿已删：负/尘埃零阶矩
                                # 被就地抹平 = 每步注入 |S_local|。
                                dS_raw = dS_local
                                # 消耗上限按原始浓度 (kg/m^3) 比较，不是归一化分数 specie.S（单位差
                                # ~Yall 因子）。库存按 max(S_local, 0) 计：负库存无可消耗，sink 本步
                                # 记 0（旧式 -S_local 会把 sink 翻成正源）。
                                if dS_raw < 0.0 and -dS_raw > ti.max(S_local, 0.0):
                                    dS_raw = -ti.max(S_local, 0.0)
                                g_collided = self._aa_specie_collide(
                                    specie, idx, g_local, S_local, u_local_vec, dS_raw
                                )
                                self._aa_specie_write(specie, idx, even_step, g_collided)
                                if ti.static(self._has_inert_specie):
                                    self.inertSpecie.S[idx] -= specie.S[idx]
                                    self.inertSpecie.S[idx] = ti.max(0.0, self.inertSpecie.S[idx])
                        else:
                            dS_local = specie.dS[idx]
                            specie.S[idx] += dS_local
                            specie.S[idx] = ti.min(specie.S[idx], ti.max(rho_local, RHO_INVENTORY_FLOOR))
                            # inert（气相 N2）不计入固相密度：rhos 在本函数头已按 ΣFIX 重订，此处
                            # += 会把 rhos 抬高 ~inert.S（N2≈1），dT 分母偏差 ~0.2%。
