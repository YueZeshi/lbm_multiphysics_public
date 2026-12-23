"""ax AB+BGK 多孔动量账 —— 三道可复现腿（G1 / G2 / G3）。

Role:   把 ```` 的三条核心主张变成门，
        而不是散文：

        * **G1** ``_geq`` 两臂（默认 ``scale = 1/eps`` / ``porousEquilibriumSuperficial``
          的 ``scale = 1``）的矩表 ``Σf / Σe f / Σee f``；外加 ``_source`` 的一阶矩
          恒等式 ``ΣS = 0``、``Σe S = r·ρ·a_t``（``a_t`` 是 Rong 几何修正后的加速度）。
          后者同时证明：源项里的 ``_geq`` 必须钉 ``eps = 1``，换成 ``1/eps`` 会得到
          ``Σe S = rρ[a_t + 3(s-1)(u·a_t)u]`` —— 一个非零的伪源。
        * **G2** ``_acceleration`` 两条拖曳车道（精确指数积分器 / 代数 Padé）的定常
          速度对两个解析候选值 ``u_A = F/(ν D_c)``（ε 相消）与 ``u_B = F/(ε ν D_c)``
          的比值。β 取 0.06 / 1 / 10 / 1800，另加本仓 Park 736 K 腿的 β≈4418.4。
        * **G3** 跟踪语料里 ``porousEquilibriumSuperficial`` 的可达面（只允许审计
          A/B 腿命中，``configs/`` 0 命中），并冻结该 A/B 腿对父本的**单旋钮性**
          （6 个键：1 个物理键 + 5 个路径/名字簿记键）。

Callers: pytest 默认道（``-m "not slow"``）。纯 CPU、无算例、无 GPU：G1 只编译
        两个小 kernel，G2 是 numpy，G3 只读 YAML（``git ls-files`` 口径）。

行号绑 commit ``032820ea``（）；引用处一律 1-based。
"""

from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from config_corpus import load, shipped_configs

from LBM.LBM_ax import LBM2DAxialSolver

_ROOT = Path(__file__).resolve().parents[2]

EPS = 0.4          # 球内孔隙率（Park 736 K A/B 腿 initialCondition.solid.particle.porosity）
RHO = 1.1
RADIUS = 2.5
U0 = np.array([0.07, -0.04])
TAU_PAPER = 0.5    # ν = 0：源项只做代数，不受粘性影响
ACC = np.array([0.012, -0.007])

_AB_LEG = "benchmarks/park3_ax/eqsup_736_2026-10-23/ax_T736_eqsup.yaml"
_AB_PARENT = "benchmarks/park3_ax/epsfit_2026-10-23/ax_T736_epsfit_e0.54.yaml"
# 第二支携带该键的腿：多孔动量账的口径臂（porousMomentumBook: seepage 必须与
# porousEquilibriumSuperficial 一起才构成候选 D 的完整口径，见 porous_book.md §7.1）。
# 登记在这里而不是放行任意命中：第三条腿再出现该键时 G3 必须红。
_AB_BOOKAB_LEG = "benchmarks/park3_ax/bookab_736_2026-10-24/ax_T736_bookab_pd_seepage.yaml"
_ALLOWED_EQSUP_LEGS = {_AB_LEG, _AB_BOOKAB_LEG}
# 单旋钮性：父本 → A/B 腿只允许这 6 个键变化；其中唯一的物理键是第二行。
_AB_ALLOWED_DIFF = {
    "basic.name",
    "flowProperties.porousEquilibriumSuperficial",
    "outputControl.checkpoint.path",
    "outputControl.snapshot.path",
    "outputControl.vtk.path",
    "sampling.output_dir",
}


def _solver(*, superficial: bool) -> LBM2DAxialSolver:
    """最小 ax 求解器：只为调 ``flow._geq`` / ``flow._source``。"""
    s = LBM2DAxialSolver(Lx=3.0, Ly=4.0, nz=4, dx=1.0, dt=1.0, isPoro=True)
    s.set_porous_eq_superficial(superficial)
    s.solid.fill(1.0 - EPS)
    return s


def _equilibrium(*, superficial: bool) -> np.ndarray:
    """``_flow.py:119-139`` 的 9 个 f_eq（dtype 跟随求解器：f32）。"""
    s = _solver(superficial=superficial)
    out = ti.field(dtype=ti.f32, shape=9)
    rho = RHO
    radius = RADIUS
    eps = EPS
    u = ti.Vector([float(U0[0]), float(U0[1]), 0.0])

    @ti.kernel
    def evaluate():
        for q in ti.static(range(9)):
            out[q] = s.flow._geq(q, rho, u, radius, eps)

    evaluate()
    return out.to_numpy().astype(np.float64)


def _source() -> np.ndarray:
    """``_flow.py:670-679`` 的 9 个分量（eps 实参在函数体内钉 1.0）。"""
    s = _solver(superficial=False)
    out = ti.field(dtype=ti.f32, shape=9)
    rho = RHO
    radius = RADIUS
    tau_paper = TAU_PAPER
    u = ti.Vector([float(U0[0]), float(U0[1]), 0.0])
    acc = ti.Vector([float(ACC[0]), float(ACC[1]), 0.0])

    @ti.kernel
    def evaluate():
        for q in ti.static(range(9)):
            out[q] = s.flow._source(q, rho, u, radius, tau_paper, acc)

    evaluate()
    return out.to_numpy().astype(np.float64)


@pytest.fixture(scope="module")
def lattice():
    s = LBM2DAxialSolver(Lx=3.0, Ly=4.0, nz=4, dx=1.0, dt=1.0, isPoro=True)
    return (s.e9.to_numpy()[:, :2].astype(np.float64),
            s.w9.to_numpy().astype(np.float64))


def _pi(e, f):
    return (e[:, :, None] * e[:, None, :] * f[:, None, None]).sum(axis=0)


# ──────────────────────────────── G1 ────────────────────────────────
def test_g1_equilibrium_moments_carry_one_over_eps_only_in_the_quadratic_term(lattice):
    """Σf = rρ、Σe f = rρu 与臂无关；Σee f = rρ[(1/3)δ + s uu]，默认臂 s = 1/ε。"""
    e, _w = lattice
    rho, u, radius, eps = RHO, U0, RADIUS, EPS

    dens = _equilibrium(superficial=False)
    sup = _equilibrium(superficial=True)

    # 0 阶：两臂都精确等于 rρ —— 1/ε 不进质量。
    np.testing.assert_allclose(dens.sum(), radius * rho, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(sup.sum(), radius * rho, rtol=2e-6, atol=2e-7)

    # 1 阶：两臂都精确等于 rρu —— 1/ε 不进动量书。
    np.testing.assert_allclose(e.T @ dens, radius * rho * u, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(e.T @ sup, radius * rho * u, rtol=2e-6, atol=2e-7)

    base = np.eye(2) / 3.0
    np.testing.assert_allclose(
        _pi(e, dens), radius * rho * (base + (1.0 / eps) * np.outer(u, u)),
        rtol=3e-6, atol=3e-7)
    np.testing.assert_allclose(
        _pi(e, sup), radius * rho * (base + 1.0 * np.outer(u, u)),
        rtol=3e-6, atol=3e-7)

    # 关键读数：默认臂的二阶（对流）项系数就是 1/ε —— ε=0.4 时 2.5×。
    coeff = (_pi(e, dens) - radius * rho * base) / (radius * rho * np.outer(u, u))
    np.testing.assert_allclose(coeff, np.full((2, 2), 1.0 / eps), rtol=1e-3)
    assert 1.0 / eps == pytest.approx(2.5)
    # 而一阶矩逐位一致 ⇒ 「1/ε 只放大对流项、不改 Darcy 稳态」在均衡层已成立。
    np.testing.assert_allclose(e.T @ dens, e.T @ sup, rtol=1e-6, atol=1e-9)


def test_g1_source_is_mass_neutral_and_its_first_moment_is_the_geometric_acceleration(lattice):
    """``ΣS = 0``、``Σe S = r·ρ·a_t``；源项 geq 若乘 1/ε 会多出 ``3(s-1)(u·a_t)u``。"""
    e, w = lattice
    rho, u, radius, eps = RHO, U0, RADIUS, EPS
    sf = TAU_PAPER + 0.5
    r_lu = radius                      # dx = 1
    at = np.array([ACC[0] + (1.0 / 3.0) / r_lu * (1.0 - 2.0 * sf * u[0] / r_lu),
                   ACC[1]])

    real = _source()
    np.testing.assert_allclose(real.sum(), 0.0, atol=2e-6)          # 质量中性
    np.testing.assert_allclose(e.T @ real, radius * rho * at,
                               rtol=2e-6, atol=2e-7)                # 一阶矩 = rρa_t

    # counterfactual：把源项里的 geq 也乘 1/ε（numpy 复算同一公式）。
    def source_np(s_eq):
        eu = e @ u
        geq = radius * w * rho * (1.0 + 3.0 * eu
                                  + (4.5 * eu ** 2 - 1.5 * (u @ u)) * s_eq)
        k = 3.0 * ((e[:, 0] - u[0]) * at[0] + (e[:, 1] - u[1]) * at[1])
        return k * geq

    right = source_np(1.0)
    # w 来自求解器的 f32 场，所以这里按 f32 精度比（1e-6），不追求 1e-12。
    np.testing.assert_allclose(e.T @ right, radius * rho * at, rtol=1e-6, atol=1e-8)
    wrong = source_np(1.0 / eps)
    np.testing.assert_allclose(wrong.sum(), 0.0, atol=1e-12)        # 仍质量中性
    spurious = e.T @ wrong - radius * rho * at
    pred = radius * rho * 3.0 * (1.0 / eps - 1.0) * (u @ at) * u   # 3(s-1)(u·a_t)u
    np.testing.assert_allclose(spurious, pred, rtol=1e-6, atol=1e-9)
    assert np.abs(spurious).max() > 1e-3, (
        "源项里用 1/eps 应产生 >1e-3 的伪动量源；"
        f"实测 {np.abs(spurious).max():.3e}")


# ──────────────────────────────── G2 ────────────────────────────────
def _lane_expint(a_drive, beta, nsteps, u0=0.0):
    """``_flow.py:373-399``（γ=0）的 numpy 复刻：u ← u + w(a − βu)。"""
    if beta > 1e-4:
        w = (1.0 - np.exp(-beta)) / beta
    else:
        w = 1.0 - beta / 2.0 + beta * beta / 6.0
    u = u0
    hist = []
    for _ in range(nsteps):
        u = u + w * (a_drive - beta * u)
        hist.append(u)
    return np.array(hist)


def _lane_pade(a_drive, beta, nsteps, u0=0.0):
    """``_flow.py:520-526``（γ=0）的 numpy 复刻。"""
    u = u0
    hist = []
    for _ in range(nsteps):
        v = u + 0.5 * a_drive
        u = u + a_drive - beta * (v / (1.0 + 0.5 * beta))
        hist.append(u)
    return np.array(hist)


def test_g2_both_drag_lanes_land_on_the_eps_cancelled_darcy_velocity():
    """定常解 = F/(ν D_c)（ε 相消），不是 F/(ε ν D_c) —— 两条车道、四个 β 都如此。"""
    eps, f_ext = EPS, 1.0
    a_drive = eps * f_ext                 # _flow.py:354 的 a *= eps
    for beta in (0.0625, 1.0, 10.0, 1800.0):
        # Padé 的误差因子是 |1−β/2|/(1+β/2)：β=1800 时只有 0.99778，需要 9k 步以上。
        f_map = abs(1.0 - beta / 2.0) / (1.0 + beta / 2.0)
        nsteps = 4000 if f_map > 0.9 else 400
        if beta > 100.0:
            nsteps = int(np.ceil(np.log(1e-12) / np.log(f_map))) + 10
        u_a = a_drive / beta              # = f_ext/(nu D_c)
        u_b = u_a / eps                   # 天真「1/ε」读法
        he = _lane_expint(a_drive, beta, nsteps)
        hp = _lane_pade(a_drive, beta, nsteps)
        np.testing.assert_allclose(he[-1], u_a, rtol=1e-10)
        np.testing.assert_allclose(hp[-1], u_a, rtol=1e-10)
        # 与「1/ε」候选值的比值 = ε（与 β 无关）⇒ 读法差别恰好 2.5×。
        np.testing.assert_allclose(he[-1] / u_b, eps, rtol=1e-10)
        np.testing.assert_allclose(hp[-1] / u_b, eps, rtol=1e-10)


@pytest.mark.parametrize("beta", [0.0625, 1.0, 10.0, 1800.0])
def test_g2_expint_is_one_step_exact_and_pade_map_is_negative_above_beta_two(beta):
    """指数积分器残差 = e^−β；Padé 一步映射 (1−β/2)/(1+β/2)，β>2 为负 ⇒ 振荡。"""
    eps, f_ext = EPS, 1.0
    a_drive = eps * f_ext
    u_a = a_drive / beta

    he = _lane_expint(a_drive, beta, 4)
    hp = _lane_pade(a_drive, beta, 4)
    # 精确指数积分器：首步残差 = e^−β（β=1800 时下溢为 0）。
    np.testing.assert_allclose((u_a - he[0]) / u_a, np.exp(-beta),
                               rtol=1e-9, atol=1e-15)
    # Padé：首步 = 2a/(2+β)（β≫2 时 = 2× 定常）。
    np.testing.assert_allclose(hp[0], 2.0 * a_drive / (2.0 + beta), rtol=1e-12)
    # 一步误差因子精确等于 (1−β/2)/(1+β/2)。
    f = (hp[1] - u_a) / (hp[0] - u_a)
    np.testing.assert_allclose(f, (1.0 - beta / 2.0) / (1.0 + beta / 2.0), rtol=1e-10)
    if beta > 2.0:
        assert f < 0.0
    if beta == 1800.0:
        # 直接量「振荡要多久才衰到 1e-6」：3000 步后仍偏 1e-3 量级，7000 步后才 <1e-6。
        def resid(n):
            return abs(_lane_pade(a_drive, beta, n)[-1] - u_a) / u_a
        assert resid(3000) > 1e-4, resid(3000)
        assert resid(7000) < 1e-6, resid(7000)


def test_g2_park_736k_leg_drag_coefficient_is_stiff_for_the_pade_lane():
    """本仓 Park 736 K 腿：β = ε ν_lu D_c ≈ 4418.4 ⇒ Padé 因子 −0.999095。"""
    eps, nu, coef_darcy_lu = EPS, 0.1841, 6.0e4
    beta = eps * nu * coef_darcy_lu
    assert beta == pytest.approx(4418.4, rel=1e-3)
    # 指数积分器：一步后残差 e^−4418.4 下溢为 0（严格意义上的「一步到位」）。
    assert np.exp(-beta) == 0.0
    f = (1.0 - beta / 2.0) / (1.0 + beta / 2.0)
    assert f == pytest.approx(-0.999095, abs=1e-6)
    # 同一 β 下 Padé 要 1.5 万步才把扰动衰到 1e-6：该腿必须走 darcy-high 车道。
    assert int(np.ceil(np.log(1e-6) / np.log(abs(f)))) >= 15000


# ──────────────────────────────── G3 ────────────────────────────────
def _leaves(node, prefix="", out=None):
    out = {} if out is None else out
    if isinstance(node, dict):
        for k, v in node.items():
            _leaves(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _leaves(v, f"{prefix}[{i}]", out)
    else:
        out[prefix] = node
    return out


def test_g3_the_flag_is_unreachable_from_the_shipped_corpus():
    """语料口径：git 跟踪 + 递归 + YAML 解析值（R51）——不是文本 grep。"""
    configs = shipped_configs(root=_ROOT, subdir="configs")
    benchmarks = shipped_configs(root=_ROOT, subdir="benchmarks")
    # 分母必须有牙：两份语料都读到东西，解析成功率 ≥95%。
    assert len(configs) >= 200, f"configs 跟踪集只读到 {len(configs)} 份"
    assert len(benchmarks) >= 100, f"benchmarks 跟踪集只读到 {len(benchmarks)} 份"

    parsed = 0
    hits = []
    porosity_files = 0
    for path in list(configs) + list(benchmarks):
        cfg = load(path)
        if cfg is None:
            continue
        parsed += 1
        leaves = _leaves(cfg)
        if any(k.endswith("porosity") for k in leaves):
            porosity_files += 1
        for dotted, value in leaves.items():
            if dotted.endswith("porousEquilibriumSuperficial"):
                hits.append((path.relative_to(_ROOT).as_posix(), dotted, value))
    assert parsed >= 0.95 * (len(configs) + len(benchmarks)), (
        f"只解析成功 {parsed}/{len(configs) + len(benchmarks)} 份 —— 计数不足以下结论")
    # 活性腿：确实下钻到了 initialCondition.solid.<zone>.*（porosity 是那里的叶键）。
    assert porosity_files >= 300, f"下钻活性腿只数到 {porosity_files} 份含 porosity 的配置"

    # 唯一允许的命中 = 已登记的两条审计 A/B 腿（各自 1 个文件、1 个键、值 True）。
    seen = {(rel, dotted) for rel, dotted, _ in hits}
    assert len(hits) == 2, f"porousEquilibriumSuperficial 命中 {len(hits)} 次：{hits[:5]}"
    assert {rel for rel, _dotted, _v in hits} == _ALLOWED_EQSUP_LEGS, (
        f"未登记的腿开了 porousEquilibriumSuperficial：{sorted({r for r, _d, _v in hits})}")
    for _rel, dotted, value in hits:
        assert dotted.endswith("flowProperties.porousEquilibriumSuperficial")
        assert value is True
    assert len(seen) == len(hits)
    # configs/ 里 0 命中 —— 生产用例全部走默认 1/ε 臂。
    assert not any(rel.startswith("configs/") for rel, _dotted, _v in hits)


def test_g3_ab_leg_is_single_knob_against_its_parent():
    """A/B 腿相对父本只差 6 个键，且只有一个是物理键（porousEquilibriumSuperficial）。"""
    paths = {p.relative_to(_ROOT).as_posix(): p
             for p in shipped_configs(root=_ROOT, subdir="benchmarks")}
    assert _AB_LEG in paths and _AB_PARENT in paths
    a = _leaves(load(paths[_AB_PARENT]))
    b = _leaves(load(paths[_AB_LEG]))
    diff = {k for k in set(a) | set(b) if a.get(k, "<missing>") != b.get(k, "<missing>")}
    assert diff == _AB_ALLOWED_DIFF, (
        "A/B 不再是单旋钮：多出来 = "
        f"{sorted(diff - _AB_ALLOWED_DIFF)}；丢了 = {sorted(_AB_ALLOWED_DIFF - diff)}")
    assert b["flowProperties.porousEquilibriumSuperficial"] is True
    assert "flowProperties.porousEquilibriumSuperficial" not in a
    # 物理参数（darcy 值 / porousModel / porosity / 流送 / 碰撞 / 时间步长 / 入口）逐键一致。
    for key in ("initialCondition.solid.particle.darcy",
                "initialCondition.solid.particle.porousModel",
                "initialCondition.solid.particle.porosity",
                "basic.collision", "basic.streaming", "timeControl.dt",
                "spaceControl.dx", "boundaryCondition.down.flow.velocity[1]"):
        assert a.get(key) == b.get(key), f"{key} 在两腿间不一致：{a.get(key)} vs {b.get(key)}"
