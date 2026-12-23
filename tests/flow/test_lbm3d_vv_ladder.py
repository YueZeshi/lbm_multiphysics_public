"""test_lbm3d_vv_ladder.py — LBM3D 理论解对标阶梯（流场/多孔/扩散/化学/耦合）。

五个维度全部用**幅值级**判据对标解析理论解（现有 3D 覆盖多为形状级 R²，
本文件补幅值；报告：）：

1. 纯流场   3D 平面 Poiseuille（体积力驱动）：u_max = F·H²/(8ν)、剖面形状、
            曲率反推 ν_eff、壁面无滑移。H = NY−1（on-grid 壁约定，AGENTS）。
2. 多孔介质 Darcy：u = F/(ε·ν·K)（Guo 阻力 β=ε·ν·K 的稳态闭合）；
            Darcy–Forchheimer：F = ε·ν·K·u + ε·Fc·u² 的解析二次根。
3. 扩散场   3D 高斯热斑闭盒松弛：σ²(t) = σ0² + 2Dt、峰值衰减 (σ0/σ)³。
4. 化学反应 等温一阶衰减 Wood→Char：S(t) = S0·exp(−kt)，k = A·T^b·exp(−Ea/RT)；
            产物质量平衡 char(t) = φ0 − wood(t)。
5. 多场耦合 多孔 + 化学 + 反应热反馈（放热 ΔH<0）：与逐步显式 Euler 0-D
            约化 ODE 镜像对比 + 积分能量闭合 ΔT = −ΔH·Δφ/(cp·ρ)。

f32/LU（dx=dt=1）小网格，串行 JIT，全 slow 标记。

6. 边界门    H7（纯固体格不与冻结 TF 假换热）与 H6（纯固体格体积源）。H7 的
            「多孔腿仍要换热」自 起改为**幅值级**判据：TS 升温必须
            等于该夹具的两容量平衡解析终点（0.00199501 归一 = 1.995 K），并
            加气固能量闭合门——旧门 `> 0.02`（20 K）比解析上限大 10 倍、
            构造上不可达（判据缺陷，非求解器缺陷），推导与实测见
             §28.9。
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM3D import LBM3DSolver
from LBM.util import constant
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


# ═══════════════════════ 1. 纯流场：3D Poiseuille ═══════════════════════

NY_WALL = 16          # wall-to-wall cells（y 法向）
NU_LU = 0.1
FX_LU = 1e-4
H_CELLS = NY_WALL - 1  # on-grid 壁：无滑移点在首末节点（AGENTS 约定）
U_MAX_THEORY = FX_LU * H_CELLS**2 / (8.0 * NU_LU)
STEPS_POISEUILLE = 4000


def _run_poiseuille(col):
    s = LBM3DSolver(20.0, float(NY_WALL), 8.0, 1.0, 1.0, "vv_poiseuille3d",
                    isThermal=False, isChemical=False,
                    collision_model=col)
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_BC(4, BC_FLOW.periodic)
    s.set_BC(5, BC_FLOW.periodic)
    s.set_viscosity(NU_LU)
    s.ext_f[None] = ti_vec_x(FX_LU)
    s.init_simulation()
    for _ in range(STEPS_POISEUILLE):
        s.step()
    v = s.v.to_numpy()
    assert np.all(np.isfinite(v)), "NaN in velocity field"
    ux = v[..., 0]
    return ux.mean(axis=(0, 2))  # (ny,) 平面平均剖面


def ti_vec_x(fx):
    import taichi as ti
    return ti.Vector([fx, 0.0, 0.0])


class TestFlowPoiseuilleAmplitude3D:
    """幅值级 Poiseuille 对标——现有覆盖只有归一化形状 R²，此处补幅值。"""

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT])
    def test_u_max_amplitude_and_shape(self, col):
        profile = _run_poiseuille(col)
        u_max_sim = float(np.max(np.abs(profile)))
        amp_err = abs(u_max_sim - U_MAX_THEORY) / U_MAX_THEORY
        assert amp_err < 0.03, (
            f"{col.name}: u_max={u_max_sim:.5f} vs theory={U_MAX_THEORY:.5f} "
            f"({amp_err:.2%}) — (1−ω/2) 力注入缺陷的幅值级哨兵"
        )

        # 形状（抛物线 R²）
        p_norm = profile / u_max_sim
        y = np.linspace(-1.0, 1.0, len(profile))
        ana = 1.0 - y**2
        r2 = 1.0 - np.sum((p_norm - ana) ** 2) / np.sum((ana - ana.mean()) ** 2)
        assert r2 > 0.999, f"{col.name}: profile R²={r2:.5f}"

        # 曲率反推有效粘度：拟合 u = a·(y−y0)²+c，a = −F/(2ν_eff)
        y_cells = np.arange(len(profile), dtype=np.float64)
        coef = np.polyfit(y_cells, profile, 2)
        nu_eff = -FX_LU / (2.0 * coef[0])
        assert abs(nu_eff / NU_LU - 1.0) < 0.03, (
            f"{col.name}: ν_eff={nu_eff:.5f} vs ν={NU_LU} ({nu_eff / NU_LU - 1.0:+.2%})"
        )

    def test_wall_no_slip(self):
        profile = _run_poiseuille(COLLISION_MODEL.BGK)
        u_max = float(np.max(np.abs(profile)))
        assert abs(profile[0]) < 0.005 * u_max, f"y=0 wall slip: {profile[0]:.3e}"
        assert abs(profile[-1]) < 0.005 * u_max, f"y=H wall slip: {profile[-1]:.3e}"


# ═══════════════════════ 2. 多孔介质：Darcy / Forchheimer ═══════════════════════

def _run_porous(streaming, forchheimer=False, steps=3000, fx=1e-4,
                bc_model=None, k=None, spherical=False):
    NX, NY, NZ = 12, 8, 8
    EPS, FC = 0.5, 5.0
    K = 2.0 if k is None else float(k)
    s = LBM3DSolver(float(NX), float(NY), float(NZ), 1.0, 1.0, "vv_porous3d",
                    isThermal=False, isChemical=False, isPoro=True,
                    streaming_model=streaming,
                    collision_model=COLLISION_MODEL.BGK)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    if bc_model is not None:
        s.boundary_condition_model = bc_model
    s.set_viscosity(NU_LU)
    # 第一参数 = 激活 mask（孔隙率运行时取自 solid 场）
    mask = np.ones((NX, NY, NZ), dtype=np.float32)
    if spherical:
        # SPHERICAL 是构造默认值，没有 setter：不调任何 setter 即走 Ergun 式支路
        # （`poro_model` 停在 SPHERICAL，阻力自带 perm(eps)，不读 coefDarcy）。
        pass
    elif forchheimer:
        s.set_poro_Darcy_Forchheimer(mask, K, FC)
    else:
        s.set_poro_Darcy(mask, K)
    s.ext_f[None] = ti_vec_x(fx)
    s.init_simulation()
    s.solid.fill(EPS)
    for _ in range(steps):
        s.step()
    v = s.v.to_numpy()
    assert np.all(np.isfinite(v)), "NaN in porous flow"
    return float(v[..., 0].mean()), EPS, K, FC, fx


class TestPorousDarcyAmplitude3D:
    """稳态 Guo 阻力闭合 u = F/(ε·ν·K)——幅值级（bench 只有 rel<0.10 门）。"""

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.SLBM])
    def test_darcy_amplitude(self, streaming):
        if streaming == STREAMING_MODEL.SLBM:
            # SLBM 未接多孔阻力（_slbm.py 无 darcy 分支）——修复前实测阻力
            # 完全失效（u 超理论 200×）。按"不静默降级"约定显式拒绝。
            with pytest.raises(NotImplementedError, match="porous drag"):
                _run_porous(streaming)
            return
        u, eps, k, _fc, fx = _run_porous(streaming)
        u_ana = fx / (eps * NU_LU * k)
        rel = abs(u - u_ana) / u_ana
        assert rel < 0.05, f"{streaming.name}: u={u:.4e} vs Darcy {u_ana:.4e} ({rel:.2%})"

    @pytest.mark.parametrize(
        "bc_model",
        [BC_MODEL.NEE, BC_MODEL.NEBB, BC_MODEL.ES, BC_MODEL.REGULARIZED],
    )
    def test_darcy_amplitude_is_single_channel_at_beta_one(self, bc_model):
        """A23 : the porous drag is ONE channel, at every boundary model.

        The shipped leg above runs at beta = eps*nu*K = 0.1, where the extra
        macro-recovery division `v /= 1 + eps*nu*Dc/2` costs only
        1/(1+beta/2) = 4.76 % -- just inside that leg's own 5 % band, so it stayed
        green while NEBB/ES actually carried the drag twice ( same
        12x8x8 periodic box: `ratio ES/NEE = 0.645` against the pre-registered
        2/3).  This leg sets K = 20.0, i.e. beta = 1.0, which makes the double
        count a 33 % signal, and demands single-channel agreement from all four
        AB boundary models.
        """
        k_beta1 = 20.0            # beta = EPS * NU_LU * K = 0.5 * 0.1 * 20 = 1.0
        u, eps, k, _fc, fx = _run_porous(
            STREAMING_MODEL.AB, bc_model=bc_model, k=k_beta1, steps=4000
        )
        u_ana = fx / (eps * NU_LU * k)
        rel = abs(u - u_ana) / u_ana
        assert rel < 0.02, (
            f"{bc_model.name}: u={u:.4e} vs single-channel Darcy {u_ana:.4e} "
            f"({rel:+.2%}) -- a ratio near 1/1.5 = -33 % means the drag is "
            f"counted twice (collision Guo force + macro-recovery division)"
        )

    @pytest.mark.parametrize("bc_model", [BC_MODEL.NEE, BC_MODEL.NONE])
    @pytest.mark.parametrize("lane", ["spherical", "forchheimer"])
    def test_nonlinear_lanes_carry_the_drag_exactly_once(self, bc_model, lane):
        """SPHERICAL / DARCYFORCHHEIMER must not get a second drag in the recovery.

        A23 above pins this for DARCY only. The nonlinear lanes kept the 3D
        `_ab_macro_flow_sparse` division `v /= c0 + sqrt(c0^2 + c1*|v|)` after
        `darcy_force` had already applied the same law through the Guo channel —
        and NEE's `sync_macro_from_f` recomputes v from f_comp, so the shipped
        (NEE) legs stayed green at -0.03 % while the same leg with the tail kernel
        off sat at -44.3 % (12x8x8 periodic, eps=0.5, nu=0.0375, F=1e-4, 6000
        steps: 1.4572e-3 vs the law's 2.6146e-3). `BC_MODEL.NONE` is the teeth:
        no tail kernel, so nothing can hide the doubling. Both lanes now land on
        their own closed form under both tails.
        """
        fx = 1e-4
        u, eps, k, fc, _ = _run_porous(
            STREAMING_MODEL.AB, forchheimer=(lane == "forchheimer"),
            spherical=(lane == "spherical"), bc_model=bc_model,
            steps=6000, fx=fx,
        )
        if lane == "spherical":
            # F = (eps*nu/perm)*u + beta*u^2, perm = eps^3/(1-eps)^2, beta = 1.75/sqrt(150 eps perm)
            perm = eps**3 / (1.000001 - eps) ** 2
            b_coef = eps * NU_LU / perm
            a_coef = 1.75 / np.sqrt(150.0 * eps * perm)
        else:
            # F = eps*nu*K*u + eps*Fc*u^2
            b_coef, a_coef = eps * NU_LU * k, eps * fc
        u_ana = (-b_coef + np.sqrt(b_coef**2 + 4.0 * a_coef * fx)) / (2.0 * a_coef)
        rel = abs(u - u_ana) / u_ana
        assert rel < 0.03, (
            f"{lane}/{bc_model.name}: u={u:.4e} vs force-law root {u_ana:.4e} "
            f"({rel:+.2%}) — a ratio near 0.56 means the drag ran twice "
            f"(collision Guo force + macro-recovery division)"
        )

    def test_forchheimer_quadratic_root(self):
        """F = ε·ν·K·u + ε·Fc·u² → u = [−B+√(B²+4AF)]/(2A)，A=ε·Fc，B=ε·ν·K。"""
        fx = 1e-3
        u, eps, k, fc, _ = _run_porous(STREAMING_MODEL.AB, forchheimer=True,
                                       steps=5000, fx=fx)
        a_coef, b_coef = eps * fc, eps * NU_LU * k
        u_ana = (-b_coef + np.sqrt(b_coef**2 + 4.0 * a_coef * fx)) / (2.0 * a_coef)
        rel = abs(u - u_ana) / u_ana
        assert rel < 0.05, (
            f"u={u:.4e} vs Forchheimer root {u_ana:.4e} ({rel:.2%}); "
            f"Forchheimer 必须可见地压低 Darcy 值（u/u_lin={u_ana / (fx / (eps * NU_LU * k)):.3f}）"
        )


# ═══════════════════════ 3. 扩散场：3D 高斯热斑 ═══════════════════════

def _run_diffusion(streaming, col=COLLISION_MODEL.BGK):
    """返回 (峰值比, 三个轴向 σ 比值向量)：模拟/解析。"""
    n, d_lu, sigma0_c, amp, steps = 33, 0.02, 2.0, 0.5, 300
    s = LBM3DSolver(float(n), float(n), float(n), 1.0, 1.0, "vv_diff3d",
                    isThermal=True, isChemical=False,
                    streaming_model=streaming,
                    collision_model=col)
    s.set_fluid_Trange([0.0, 1.0])   # 归一化温度直接进 [0,1]
    s.set_fluid_thermal_diff(d_lu)   # dx=dt=1 → D_lu = D
    s.init_simulation()
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    x = np.arange(n, dtype=np.float64)
    sig0 = float(sigma0_c)
    coords = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1)
    center = (n - 1) / 2.0
    r2 = np.sum((coords - center) ** 2, axis=-1)
    blob = (amp * np.exp(-r2 / (2.0 * sig0**2))).astype(np.float32)
    s.TF.S.from_numpy(blob)
    s.init_kernel()
    for _ in range(steps):
        s.step()

    field = s.TF.S.to_numpy().astype(np.float64)
    t = float(steps)
    sig_t = np.sqrt(sig0**2 + 2.0 * d_lu * t)
    ana = amp * (sig0 / sig_t) ** 3 * np.exp(-r2 / (2.0 * sig_t**2))
    peak_ratio = float(field.max() / ana.max())
    # 二阶矩 σ（全 3D，围绕质心）
    total = field.sum()
    idx = np.arange(n, dtype=np.float64)
    sig_ratios = []
    for axis in range(3):
        axes = tuple(a for a in range(3) if a != axis)
        proj = field.sum(axis=axes)
        mean = float((proj * idx).sum() / total)
        var = float((proj * (idx - mean) ** 2).sum() / total)
        sig_ratios.append(np.sqrt(var) / sig_t)
    return peak_ratio, np.array(sig_ratios), field, ana


class TestDiffusionGaussian3D:
    """闭盒高斯热斑：σ²(t)=σ0²+2Dt（每轴）、峰值 (σ0/σ)³ 衰减。

    历史：SLBM 标量曾在单 kernel 内把流送与宏量读取跨格竞态
    （−x/−y/−z 方向源格后调度 → 宏量读旧值 → D_eff/D≈0.74 欠扩散， 定位），修复 = 拆分 `slbm_scalar_collide_stream`
    （写 G）与 `slbm_scalar_macro`（读 G）两遍。修复后双腿均过
    理论门；本类兼作该竞态的回归哨兵。
    """

    def test_diffusion_theory_ab(self):
        peak_ratio, sig_ratios, field, ana = _run_diffusion(STREAMING_MODEL.AB)
        assert abs(peak_ratio - 1.0) < 0.03, (
            f"AB: peak={field.max():.4f} vs analytic {ana.max():.4f}"
        )
        assert np.all(np.abs(sig_ratios - 1.0) < 0.03), (
            f"AB: σ_sim/σ_ana per axis = {sig_ratios}"
        )

    def test_diffusion_theory_slbm(self):
        peak_ratio, sig_ratios, field, ana = _run_diffusion(STREAMING_MODEL.SLBM)
        assert abs(peak_ratio - 1.0) < 0.03, (
            f"SLBM: peak={field.max():.4f} vs analytic {ana.max():.4f}"
        )
        assert np.all(np.abs(sig_ratios - 1.0) < 0.03), (
            f"SLBM: σ_sim/σ_ana per axis = {sig_ratios}"
        )

    def test_diffusion_theory_mrt(self):
        """H3 验收：MRT D3Q7 通量矩用局部 1/tau 后，MRT 标量扩散与 BGK 一致。"""
        peak_ratio, sig_ratios, field, ana = _run_diffusion(
            STREAMING_MODEL.AB, COLLISION_MODEL.MRT
        )
        assert abs(peak_ratio - 1.0) < 0.03, (
            f"MRT: peak={field.max():.4f} vs analytic {ana.max():.4f}"
        )
        assert np.all(np.abs(sig_ratios - 1.0) < 0.03), (
            f"MRT: σ_sim/σ_ana per axis = {sig_ratios}"
        )


# ═══════════════════════ 4. 化学反应：等温一阶衰减 ═══════════════════════

A_CHEM, EA_CHEM, B_CHEM, T_CHEM = 5e5, 15000.0, 1.0, 500.0
K_CHEM = A_CHEM * T_CHEM**B_CHEM * np.exp(-EA_CHEM / (constant.R * T_CHEM))
DT_CHEM, STEPS_CHEM = 1e-8, 60   # k·dt ≈ 0.0675


def _run_chem_decay(streaming):
    s = LBM3DSolver(0.004, 0.004, 0.004, 0.001, DT_CHEM, "vv_chem3d",
                    isThermal=True, isChemical=True,
                    streaming_model=streaming,
                    collision_model=COLLISION_MODEL.BGK)
    s.visco[None] = 0.01
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("Char", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=0.028)
    s.set_inert_specie("N2")
    s.init_simulation()
    s.add_reaction("Wood => 1.0 Char", A=A_CHEM, Ea=EA_CHEM, b=B_CHEM, Tmin=300.0)
    # 温度 S 必须在 init_kernel 之前设（AGENTS Temperature Init Order）
    s.set_solid_Trange([300, 1300])
    s.set_fluid_Trange([300, 1300])
    t_norm = (T_CHEM - 300) / 1000.0
    s.TS.S.fill(t_norm)
    s.TF.S.fill(t_norm)
    s.set_fluid_thermal_diff(1e-4)
    s.set_solid_thermal_diff(1e-4)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.solid.fill(0.9)
    wood = s.species[s.specieName.index("Wood")]
    char = s.species[s.specieName.index("Char")]
    wood.S.fill(1.0)
    char.S.fill(0.0)
    s.init_kernel()
    samples = []
    for n in range(STEPS_CHEM + 1):
        if n % 10 == 0:
            samples.append((
                n * DT_CHEM,
                float(wood.S.to_numpy().mean()),
                float(char.S.to_numpy().mean()),
            ))
        s.step()
    return samples


class TestChemistryDecay3D:
    """3D 首次 exp(−kt) 时间定量对标 + 1:1 产物质量平衡。"""

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.SLBM])
    def test_first_order_decay_vs_analytic(self, streaming):
        samples = _run_chem_decay(streaming)
        rel_errs = []
        balance_errs = []
        for t, wood, char in samples:
            wood_ana = np.exp(-K_CHEM * t)
            if wood_ana > 1e-12:
                rel_errs.append(abs(wood - wood_ana) / wood_ana)
            if t > 0:
                balance_errs.append(abs(char - (1.0 - wood)))
        assert max(rel_errs) < 0.02, (
            f"{streaming.name}: max rel err vs exp(−kt) = {max(rel_errs):.3%} "
            f"(k={K_CHEM:.1f}/s, k·dt={K_CHEM * DT_CHEM:.4f})"
        )
        assert max(balance_errs) < 0.005, (
            f"{streaming.name}: wood+char mass balance broken: {max(balance_errs):.4f}"
        )


# ═══════════════════════ 5. 多场耦合：反应热反馈 0-D 约化 ═══════════════════════

# LU（dx=dt=1）：k(500K) = A·exp(−Ea/(R·500)) ≈ 0.027 /步
A_CP, EA_CP, B_CP, T0_CP = 1.0, 15000.0, 0.0, 500.0
K0_CP = A_CP * T0_CP**B_CP * np.exp(-EA_CP / (constant.R * T0_CP))
PHI0_CP, RHOS_CP, CP_CP = 400.0, 400.0, 1500.0
DH_CP = -2.25e5        # dH<0 放热；全耗尽 ΔT = |ΔH|·φ0/(cp·ρ) = 150 K
TR_LO_CP, TR_HI_CP = 300.0, 2000.0
DT_CP, STEPS_CP = 1.0, 80


def _mirror_euler_coupled():
    """逐步显式 Euler 镜像（与 update_dS 的解析消费 + 热路由同阶同式）。"""
    phi, t_phys = PHI0_CP, T0_CP
    traj = [(0.0, phi, t_phys)]
    for n in range(1, STEPS_CP + 1):
        k = A_CP * t_phys**B_CP * np.exp(-EA_CP / (constant.R * t_phys))
        consumed = phi * (1.0 - np.exp(-k * DT_CP))
        phi -= consumed
        t_phys += -DH_CP * consumed / (CP_CP * RHOS_CP)
        traj.append((float(n * DT_CP), phi, t_phys))
    return traj


def _run_coupled():
    n = 8
    s = LBM3DSolver(float(n), float(n), float(n), 1.0, float(DT_CP), "vv_coupled3d",
                    isThermal=True, isChemical=True, isPoro=True,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    s.visco[None] = 0.02
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("Char", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=0.028)
    s.set_inert_specie("N2")
    s.init_simulation()
    s.add_reaction("Wood => 1.0 Char", A=A_CP, Ea=EA_CP, b=B_CP, Tmin=300.0,
                   deltaH=DH_CP)
    s.set_solid_Trange([TR_LO_CP, TR_HI_CP])
    s.set_fluid_Trange([TR_LO_CP, TR_HI_CP])
    s.set_solid_thermal_diff(0.01)
    s.set_fluid_thermal_diff(0.01)
    s.set_solid_capacity(CP_CP)
    t_norm = (T0_CP - TR_LO_CP) / (TR_HI_CP - TR_LO_CP)
    s.TS.S.fill(t_norm)
    s.TF.S.fill(t_norm)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    mask = np.ones((n, n, n), dtype=np.float32)
    s.set_porous_solid(mask, 0.4, RHOS_CP, 0.0, 0.0)  # h=0：热量全部留在固相
    wood = s.species[s.specieName.index("Wood")]
    char = s.species[s.specieName.index("Char")]
    wood.S.fill(PHI0_CP)
    char.S.fill(0.0)
    s.init_kernel()
    v_scale = TR_HI_CP - TR_LO_CP
    samples = []
    for n_step in range(STEPS_CP + 1):
        if n_step % 10 == 0:
            ts_phys = TR_LO_CP + float(s.TS.S.to_numpy().mean()) * v_scale
            samples.append((float(n_step * DT_CP),
                            float(wood.S.to_numpy().mean()),
                            ts_phys))
        s.step()
    return samples


class TestCoupledPyrolysisZeroD3D:
    """多孔+化学+反应热反馈：均匀场无输运损耗 → 0-D ODE 逐镜比对 +
    积分能量闭合（离散格式无关的守恒判据）。"""

    def test_trajectory_vs_euler_mirror(self):
        mirror = dict((round(t, 9), (phi, t_phys)) for t, phi, t_phys
                      in _mirror_euler_coupled())
        samples = _run_coupled()
        phi_errs, t_errs = [], []
        for t, wood_sim, ts_sim in samples:
            phi_ref, t_ref = mirror[round(t, 9)]
            if phi_ref > 1e-9:
                phi_errs.append(abs(wood_sim - phi_ref) / phi_ref)
            t_errs.append(abs(ts_sim - t_ref) / t_ref)
        assert max(phi_errs) < 0.05, (
            f"wood trajectory vs Euler mirror: max rel err {max(phi_errs):.3%}"
        )
        # T 门 7%：k(T) 随温升近似翻倍 → 轨迹对早期微小 T 差指数敏感；物理
        # 正确性由下面的积分能量闭合门（<1.5%，离散无关）承载。温度恢复
        # 时序修复（见 §5 报告）后双腿均以余量通过。
        assert max(t_errs) < 0.07, (
            f"T trajectory vs Euler mirror: max rel err {max(t_errs):.3%} "
            f"(T0={T0_CP} K → ~{T0_CP + 130:.0f} K runaway-free)"
        )

    def test_integral_energy_closure(self):
        """离散无关判据：ΔT_total = −ΔH·(φ0−φ_f)/(cp·ρ)（热量全留固相）。"""
        samples = _run_coupled()
        _t_final, phi_final, ts_final = samples[-1]
        d_t_sim = ts_final - T0_CP
        d_t_theory = -DH_CP * (PHI0_CP - phi_final) / (CP_CP * RHOS_CP)
        assert d_t_theory > 50.0, "fixture degenerate: not enough heat released"
        rel = abs(d_t_sim - d_t_theory) / d_t_theory
        assert rel < 0.015, (
            f"energy closure: ΔT_sim={d_t_sim:.2f} K vs ΔT_theory={d_t_theory:.2f} K "
            f"({rel:.2%})"
        )


# ═══════════════ 6. H7：纯固体格不与冻结 TF 假换热 ═══════════════

# 本夹具的两容量平衡（气固换热解析终点，报告 §28.9 第二条）：
#   c_f = cp_f·rho = 1500·1 = 1500 J/m³K（内核口径 `volumetric_heat_capacity`
#       = cp·ρ，**不含孔隙率 (1−solid) 加权** —— `_thermal_base.py:151-164`），
#   c_s = cp_s·rhos = 1500·400 = 6e5 J/m³K，
#   T_inf = (c_f·1100 + c_s·300)/(c_f+c_s) = 301.995012 K
#   ⇒ ΔT_S = 1.995012 K = 归一 **0.00199501**（Trange 跨度 1000 K）。
# 旧门 `> 0.02`（= 20 K）比该解析上限大 **10 倍** ⇒ 构造上不可达，是判据缺陷
# 而非求解器缺陷。h·Σ = 100·100 = 1e4，a = hΣ·dt/c_f = 6.67/步 ⇒ 3 步内饱和。
_H7_EXCHANGE_CEILING = 1.995012e-3


def _run_exchange_gate(solid_value, steps=30):
    """solid 均一填充，TF 初始 1100 K、TS 初始 300 K，h·Σ=1e4，全周期盒。

    返回 dict：TS 最大归一温、气/固两侧单位体积能量变化 [J/m³] 与 ρ 均值
    （均匀场 ⇒ 能量按格平均即总账）。solid==1 时 TF 冻结（H7 门）。
    """
    s = LBM3DSolver(6.0, 4.0, 4.0, 1.0, 1.0, f"vv_h7_{solid_value}",
                    isThermal=True, isChemical=False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_fluid_Trange([300.0, 1300.0])
    s.set_solid_Trange([300.0, 1300.0])
    s.set_fluid_thermal_diff(0.01)
    s.set_solid_thermal_diff(0.01)
    # 容量模型未设置时 capacity_m 返回 0 → 换热订源除零 → NaN 毒化全场
    s.set_fluid_capacity(1500.0)
    s.set_solid_capacity(1500.0)
    s.init_simulation()
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.solid.fill(solid_value)
    s.rhos.fill(400.0)
    s.TF.S.fill(0.8)
    s.TS.S.fill(0.0)
    s.TS.exchangeCoef.fill(100.0)
    s.TS.exchangeSurface.fill(100.0)
    s.init_kernel()
    for _ in range(steps):
        s.step()
    ts = s.TS.S.to_numpy()
    tf = s.TF.S.to_numpy()
    rho = s.rho.to_numpy()
    dE_s = float(np.mean(1500.0 * 400.0 * (ts * 1000.0)))
    dE_f = float(np.mean(1500.0 * rho * ((tf - 0.8) * 1000.0)))
    return {
        "ts_max": float(ts.max()),
        "tf_mean": float(tf.mean()),
        "dE_solid": dE_s,
        "dE_fluid": dE_f,
    }


class TestPureSolidExchangeGateH7:
    """H7：体积换热仅限 0<solid<1。纯固体格 TF 冻结，换热会让 TS 与
    冻结 TF 交换热量且反向源永不被消费（隐式恒温热库）。"""

    def test_pure_solid_no_phantom_exchange(self):
        out = _run_exchange_gate(1.0)
        assert out["ts_max"] == 0.0, (
            f"solid==1: TS rose to {out['ts_max']:.4f} — phantom exchange with frozen TF"
        )
        assert out["dE_solid"] == 0.0, (
            f"solid==1: solid energy changed by {out['dE_solid']:.3e} J/m³"
        )

    def test_porous_exchanges_to_analytic_equilibrium(self):
        """(a) 两容量平衡 + (b) 气固能量闭合：TS 升温必须**等于**解析终点
        （不是「大于某个魔数」），且固相所得 = 气相所失。"""
        out = _run_exchange_gate(0.9)
        rel = abs(out["ts_max"] - _H7_EXCHANGE_CEILING) / _H7_EXCHANGE_CEILING
        assert rel < 5e-3, (
            f"TS rise {out['ts_max']:.6f} vs analytic equilibrium "
            f"{_H7_EXCHANGE_CEILING:.6f} (rel {rel:.2%})"
        )
        closure = abs(out["dE_solid"] + out["dE_fluid"]) / abs(out["dE_solid"])
        assert closure < 1e-4, (
            f"exchange energy closure: solid {out['dE_solid']:+.6e} "
            f"vs fluid {out['dE_fluid']:+.6e} J/m³ (rel {closure:.2e})"
        )

    def test_exchange_amount_is_solid_independent(self):
        """夹具口径的可判定性：内核 `c_f = cp·ρ` 不含 (1−solid) 加权 ⇒ 平衡
        温升与 solid 无关（实测 0.5/0.9 逐位相同）。这条把「上限由容量比给出」
        与「门被调宽到某个恰好通过的数」区分开——旧 `>0.02` 之所以不可达，
        正是因为写判据时按 (1−solid) 加权猜了上限。"""
        a = _run_exchange_gate(0.9)["ts_max"]
        b = _run_exchange_gate(0.5)["ts_max"]
        assert abs(a - b) < 1e-9, f"solid 0.9 → {a:.8f} vs solid 0.5 → {b:.8f}"


# ═══════════════ 7. H6：纯固体格辐射/化学体积源 ═══════════════

def _run_pure_solid_sources(streaming):
    """solid==1 纯固体盒 + 放热一级反应（同耦合腿配方，h=0 无换热）。
    返回 (最终 wood 均值, 最终 TS 物理 K)。修复前 AA/SLBM 纯固体格
    化学源被宏量清零且不重订 → wood 永不消耗。"""
    n = 6
    s = LBM3DSolver(float(n), float(n), float(n), 1.0, 1.0, f"vv_h6_{streaming.name}",
                    isThermal=True, isChemical=True, isPoro=True,
                    streaming_model=streaming,
                    collision_model=COLLISION_MODEL.BGK)
    s.visco[None] = 0.02
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("Char", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=0.028)
    s.set_inert_specie("N2")
    s.init_simulation()
    s.add_reaction("Wood => 1.0 Char", A=A_CP, Ea=EA_CP, b=B_CP, Tmin=300.0,
                   deltaH=DH_CP)
    s.set_solid_Trange([TR_LO_CP, TR_HI_CP])
    s.set_fluid_Trange([TR_LO_CP, TR_HI_CP])
    s.set_solid_thermal_diff(0.01)
    s.set_fluid_thermal_diff(0.01)
    s.set_solid_capacity(CP_CP)
    s.TS.S.fill((T0_CP - TR_LO_CP) / (TR_HI_CP - TR_LO_CP))
    s.TF.S.fill((T0_CP - TR_LO_CP) / (TR_HI_CP - TR_LO_CP))
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.solid.fill(1.0)
    s.rhos.fill(RHOS_CP)
    wood = s.species[s.specieName.index("Wood")]
    char = s.species[s.specieName.index("Char")]
    wood.S.fill(PHI0_CP)
    char.S.fill(0.0)
    s.init_kernel()
    for _ in range(STEPS_CP):
        s.step()
    wood_final = float(wood.S.to_numpy().mean())
    ts_final = TR_LO_CP + float(s.TS.S.to_numpy().mean()) * (TR_HI_CP - TR_LO_CP)
    return wood_final, ts_final


class TestPureSolidSourcesH6:
    """H6：AA/SLBM 纯固体格的辐射/固相反应源必须与 AB 同等生效。

    修复前 AA/SLBM 纯固体宏量「清零 dS 后不重订」→ wood 永不消耗、
    反应热丢失；AB（稠密宏量）一直正确。修复后三流式消耗一致。"""

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA,
                                           STREAMING_MODEL.SLBM])
    def test_pure_solid_chemistry_active(self, streaming):
        wood_final, ts_final = _run_pure_solid_sources(streaming)
        assert wood_final < 0.85 * PHI0_CP, (
            f"{streaming.name}: pure-solid wood barely consumed "
            f"({wood_final:.1f}/{PHI0_CP}) — volumetric sources dead (H6)"
        )
        assert ts_final > T0_CP + 30.0, (
            f"{streaming.name}: reaction heat not deposited (T={ts_final:.1f} K)"
        )

    def test_streamings_agree(self):
        results = [_run_pure_solid_sources(st) for st in
                   (STREAMING_MODEL.AB, STREAMING_MODEL.AA, STREAMING_MODEL.SLBM)]
        woods = np.array([w for w, _ in results])
        assert np.ptp(woods) < 0.05 * PHI0_CP, (
            f"cross-streaming wood spread too large: {woods}"
        )


# ═══════════════ 8. H5：AA TS 固液界面反弹 ═══════════════

def _run_aa_ts_interface():
    """z<4 半域纯固体（TS=0.5）、z>=4 半域纯流体（TS=0），h=0 无换热。
    修复前 AA TS 流送进纯流体格并被 _aa_macro_point 恢复 → 热量漏入流体半域；
    修复后界面反弹 → TS 封闭在固体半域内。返回 (流体半域 TS max, 固体域 TS 质量)。"""
    n = 8
    s = LBM3DSolver(float(n), 4.0, float(n), 1.0, 1.0, "vv_h5_aa_ts",
                    isThermal=True, isChemical=False,
                    streaming_model=STREAMING_MODEL.AA,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_fluid_Trange([0.0, 1.0])
    s.set_solid_Trange([0.0, 1.0])
    s.set_fluid_thermal_diff(0.01)
    s.set_solid_thermal_diff(0.01)
    s.init_simulation()
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    solid = np.zeros((n, 4, n), dtype=np.float32)
    solid[:, :, :4] = 1.0
    s.solid.from_numpy(solid)
    s.rhos.fill(400.0)
    s.set_fluid_capacity(1500.0)
    s.set_solid_capacity(1500.0)
    s.TF.S.fill(0.0)
    ts_init = np.zeros((n, 4, n), dtype=np.float32)
    ts_init[:, :, :4] = 0.5
    s.TS.S.from_numpy(ts_init)
    s.init_kernel()
    for _ in range(40):
        s.step()
    ts = s.TS.S.to_numpy().astype(np.float64)
    fluid_half = ts[:, :, 4:]     # z >= 4 为纯流体
    solid_mass = float(ts[:, :, :4].sum())
    return float(fluid_half.max()), solid_mass


class TestAATsInterfaceBounceH5:
    """H5：AA TS 流送在纯流体目标格反弹（镜像 AB `_ab_stream_ts`）——
    TS 热量封闭在固相内，不漏入不恢复 TS 的流体区。"""

    def test_ts_confined_to_solid(self):
        fluid_ts_max, solid_mass = _run_aa_ts_interface()
        assert fluid_ts_max < 1e-3, (
            f"AA: TS leaked into pure-fluid region (max {fluid_ts_max:.4f}) — "
            "interface bounce missing (H5)"
        )
        assert 62.0 < solid_mass < 66.0, (
            f"AA: solid-half TS mass not conserved: {solid_mass:.3f} (init 64.0)"
        )


# ═══════════════ 9. H4：非周期面的标量回绕污染 ═══════════════

def _run_face_wrap(streaming):
    """TF 热斑置于 z=2 行，z 面标量 BC = zeroGradient（非周期）。
    修复前 AA/SLBM 标量 periodic_index 无条件回绕：穿出 z=0 面的分布
    落到 z=nz-1（对面污染）。返回 (远面 z=nz-1 的 TF max, 热斑行 TF max)。"""
    n = 12
    s = LBM3DSolver(4.0, 4.0, float(n), 1.0, 1.0, f"vv_h4_{streaming.name}",
                    isThermal=True, isChemical=False,
                    streaming_model=streaming,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_fluid_Trange([0.0, 1.0])
    s.set_fluid_thermal_diff(0.02)
    s.set_fluid_capacity(1500.0)
    s.init_simulation()
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    # 非周期标量 BC（z 面）：零梯度
    s.TF.BC[4] = 1  # BC.zeroGradient
    s.TF.BC[5] = 1
    tf_init = np.zeros((4, 4, n), dtype=np.float32)
    tf_init[:, :, 1:3] = 0.5 * np.linspace(1.0, 0.5, 2)[None, None, :]
    s.TF.S.from_numpy(tf_init)
    s.init_kernel()
    for _ in range(60):
        s.step()
    tf = s.TF.S.to_numpy().astype(np.float64)
    return float(tf[:, :, n - 1].max()), float(tf[:, :, 1:3].max())


class TestScalarFaceAwarenessH4:
    """H4：AA/SLBM 标量流送必须尊重标量场自身的面 BC——非周期面的
    分布不得回绕到对面（原 periodic_index 无条件回绕）。"""

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AA, STREAMING_MODEL.SLBM])
    def test_no_far_face_contamination(self, streaming):
        far_max, hot_max = _run_face_wrap(streaming)
        assert hot_max > 0.05, (
            f"{streaming.name}: fixture degenerate — hot row cooled completely"
        )
        assert far_max < 0.01, (
            f"{streaming.name}: far face (z=nz-1) contaminated by wrap "
            f"(TF={far_max:.4f}) — scalar streaming ignored face BC (H4)"
        )


# ═══════════════ 10. 热传导 erfc 精确解（OpenFOAM laplacianFoam 同源验证） ═══════════════

def _run_erfc_conduction_3d():
    """半无限 1D 传导的 3D 实现：x=0 面 fixedValue T=1，其余 periodic。
    解析解 T(x,t) = T0·erfc(x/2√(αt))（Carslaw & Jaeger §2.4；OpenFOAM
    laplacianFoam 官方验证同源）。返回 (rel L2, max abs, 面温)。"""
    n = 60
    s = LBM3DSolver(n * 1e-4, 6 * 1e-4, 6 * 1e-4, 1e-4, 1e-5, "vv_erfc3d",
                    isThermal=True, isChemical=False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_fluid_Trange([0.0, 1.0])
    s.set_fluid_thermal_diff(1e-4)  # dx=dt=1e-4 → D_lu = 1e-4·1e-5/1e-8 = 0.1
    s.init_simulation()
    # 生产同款：流动面 wall + 标量 fixedValue（边界盖章走 boundary_condition_nee）
    s.set_BC(0, BC_FLOW.wall)
    s.TF.BC[0] = 2  # BC.fixedValue
    s.set_TF_BC_value(0, 1.0)
    s.TF.S.fill(0.0)
    s.init_kernel()
    steps = 300
    for _ in range(steps):
        s.step()
    t = steps * 1e-5
    x = np.arange(n, dtype=np.float64) * 1e-4  # on-grid 壁面: 格心=节点坐标 i·dx
    from scipy.special import erfc
    ana = erfc(x / (2.0 * np.sqrt(1e-4 * t)))
    tf = s.TF.S.to_numpy().astype(np.float64)[:, 0, 0]
    # 内部区（x >= 2dx，避开 Dirichlet 节点处理区）——与 OpenFOAM 类求解器
    # 的可比口径（其固定值边界同为面/节点处理差异区）
    interior = slice(2, None)
    rel_l2 = float(
        np.sqrt(np.sum((tf[interior] - ana[interior]) ** 2))
        / np.sqrt(np.sum(ana[interior] ** 2))
    )
    max_abs = float(np.abs(tf[interior] - ana[interior]).max())
    return rel_l2, max_abs, float(tf[0])


class TestThermalConductionErfc3D:
    """OpenFOAM laplacianFoam 标准验证同源的传导精确解对比（跨代码差异上界）。

    OpenFOAM laplacianFoam 对该算例的典型误差 ~1%；本测试量化 LBM3D 与
    同一解析解的偏差——两者之差即为跨代码热传导求解差异的上界。"""

    def test_conduction_vs_analytical(self):
        rel_l2, max_abs, face_t = _run_erfc_conduction_3d()
        assert face_t > 0.9, f"hot face did not reach boundary value: {face_t}"
        assert rel_l2 < 0.02, (
            f"3D conduction rel-L2 vs erfc analytical = {rel_l2:.3%} — "
            "thermal solve difference bound vs OpenFOAM-class solvers exceeded"
        )
        assert max_abs < 0.05, f"max abs deviation {max_abs:.4f}"
