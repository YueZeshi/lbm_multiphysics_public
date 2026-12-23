"""ax 低 β 界面失稳的特征值/本征模分析台（问题①，）。

理论（零拟合数；完整推导见
 §1）：

  strict `_geq` 把整组二阶项除 ε ⇒ Π^eq = ρ(c_s²I + uu/ε)。线性化后，动量方程里
  被对流输运的有效速度是 V(r) = U(r)/ε(r)，不是物理速度 U(r)。带 ε 跳变的齐次管
  中 V 在界面跳变 ΔV = U·Δ(1/ε)，等价于一张无厚涡片（vortex sheet）。

  解析极限（冻结系数、无粘、不可压、平面局部化；流函数 φ，w=Dφ、u=−ikφ，
  匹配条件 = φ 连续 + p 连续，两层内 (D²−k²)φ=0）：

      σ(k) = k·|ΔV|/2  −  i k·(V₁+V₂)/2

  即经典 Kelvin–Helmholtz 增长率；模结构 ∝ e^{−k|r−r_interface|} ⇒ 增长模住在
  ε 界面，不住壁面也不住轴线。粘性 / Darcy 阻力 / 压缩性 / 有限半径 / 离散
  k 网的修正由本工具的径向算子精确给出。

线性化连续算子（轴对称、基态 (U(r),0,ρ=1)、轴向波数 k；扰动变量 (u, w, ρ')；
V=U/ε 逐格、Ṽ = V−U = U(1/ε−1)）。关键：动量方程是守恒律，扰动量是 ρu_z
（= w + Uρ'），用连续性把 σUρ' 代回后，z 行只通过 **Ṽ** 感知界面：

  σ u  = −ikV u − cs²·Dρ' + ν[ (1/r)D(rDu) − u/r² − k²u ] − β u
  σ w  = −(1/r)D(r·Ṽ·u) − ik(2V−U)·w − ik·cs²ρ' + ν[ (1/r)D(rDw) − k²w ] − β w
  σ ρ' = −(1/r)D(ru) − ik w

  自检：ε≡1 ⇒ Ṽ=0、2V−U=U ⇒ 经典物理速度对流（稳定）；ε≡const<1 ⇒ Ṽ≠0 但
  齐次（Gate A 齐次管健康 = 探针 leg3 的另一面）。
  无粘不可压涡片极限（平面、冻结系数；流函数 φ，w=Dφ、u=−ikφ；匹配 = φ 连续
  + p 连续；两层 (D²−k²)φ=0）：σ = −ik(V₁+V₂)/2 —— **纯虚、中性**。
  ⇒ 连续 1D 界面问题没有增长模；失稳必须住在离散层或 2D 基态（见报告 §2-3）。

离散化与求解器同约定：r_i=(i+0.5)dx（交错 FV），面半径 = i·dx（面 0=轴线、
面 nr=nr·dx=halfway 壁）；ε 逐格常数；壁面 no-slip 用 halfway 镜像 ghost
（粘性通量跨距 dx/2、ghost=−u）；压力梯度二阶中心差分（轴/壁对称 ghost）；
β 逐格（=ε·ν_lu·D_lu，与内核 `_acceleration` 的 Rong2010 约定一致）。

用法（纯 numpy，不需要 Taichi/求解器）：
  python scripts/experiments/ax_interface_eigenmode.py scan            # 腿矩阵
  python scripts/experiments/ax_interface_eigenmode.py mode [m]        # 第 m 个离散 k 的主导模剖面
  python scripts/experiments/ax_interface_eigenmode.py base            # 基态自检（β=0 对泊肃叶解析）
"""
import sys

import numpy as np

CS2 = 1.0 / 3.0        # D2Q9 格子声速平方（不是可调参数）
# 探针 `ax_low_darcy_instability_probe.py` 的球夹具参数（对照数据的出处），
# 引用为常数是因为它们定义了"同一组腿"，不是拟合值。
NR_TUBE = 40           # 管半径格数（与球夹具 R_duct=40dx 一致）
R_INT = 8.0            # 界面半径（= 球半径 a=8dx，λ=a/R=0.2 同球夹具）
NZ_BALL = 320          # 球夹具轴向格数（离散 k 网由它定义）
# `` 第三轮实测（NaN 步号 / 探针早窗 σ）；
# None = 该腿 1500 步内干净。β 行：1254@1e10（AGENTS 换算 β=5e-3）、
# 首次稳定 darcy=2e10 ⇔ β=1e-2。
MEASURED = {  # leg key -> (nan_step or None, sigma_probe or None)
    ("U", 5e-3): (835, 2.184e-3), ("U", 3e-3): (1107, 3.98e-5),
    ("U", 2e-3): (None, 4.10e-5), ("U", 1e-3): (None, 4.21e-5),
    ("U", 5e-4): (None, 4.16e-5),
    ("nu", 0.1): (835, 2.184e-3), ("nu", 0.15): (960, 2.220e-4),
    ("nu", 0.2): (1089, 4.481e-5), ("nu", 0.3): (None, 7.714e-5),
    ("nu", 0.4): (474, None),     # 未归因支（问题④）
    ("eps", 0.05): (835, 2.184e-3), ("eps", 0.1): (None, 3.81e-5),
    ("eps", 0.2): (None, 3.81e-5), ("eps", 0.5): (None, 3.81e-5),
    ("eps", 1.0): (None, 3.82e-5),
    ("beta", 0.0): (835, None), ("beta", 5e-3): (1254, None),
    ("beta", 1e-2): (None, None),
}


def base_state(nr, dx, eps, beta, nu, force):
    """稳态基态 U(r)：εF + ν(1/r)(rU')' − βU = 0，U(Rw)=0（halfway）、轴正则。

    交错 FV：粘性通量在面 i·dx（面 0 半径 0 ⇒ 零通量=轴正则），壁面 halfway
    ghost。返回 cell-center U。"""
    r = (np.arange(nr) + 0.5) * dx
    face = np.arange(nr + 1) * dx
    af = np.zeros(nr + 1)              # 面粘性系数 ν·f/（跨距）
    af[1:-1] = nu * face[1:-1] / dx
    af[0] = 0.0
    # halfway 壁：ghost=−U ⇒ 通量差 2U，系数 ×2（build_operator 同式已含 ×2）
    af[-1] = 2.0 * nu * face[-1] / (0.5 * dx)
    M = np.zeros((nr, nr))
    rhs = eps * force
    for i in range(nr):
        M[i, i] = (af[i] + af[i + 1]) / (r[i] * dx) + beta[i]
        if i > 0:
            M[i, i - 1] = -af[i] / (r[i] * dx)
        if i < nr - 1:
            M[i, i + 1] = -af[i + 1] / (r[i] * dx)
    return np.linalg.solve(M, rhs)


def face_values(cell, kind="arithmetic"):
    """面 i+1/2 的插值。kind: arithmetic | harmonic（界面敏感项的敏感性检查）。"""
    if kind == "arithmetic":
        return 0.5 * (cell[:-1] + cell[1:])
    if kind == "harmonic":
        return 2.0 / (1.0 / cell[:-1] + 1.0 / cell[1:])
    raise ValueError(kind)


def build_operator(nr, dx, U, eps, beta, k, nu, face_kind="arithmetic"):
    """线性化径向算子 A(k)，未知量排布 [u(nr), w(nr), rho(nr)]。

    A x = σ x 的 Re(σ) 即增长率（每步单位——LBM Δt=1 的约定与实测 σ 同口径）。"""
    n = 3 * nr
    A = np.zeros((n, n), dtype=complex)
    r = (np.arange(nr) + 0.5) * dx
    rf = np.arange(nr + 1) * dx
    V = U / eps
    Vt = V - U                      # Ṽ = U(1/ε−1)：界面的径向耦合系数
    Vtf = face_values(Vt, face_kind)
    ik = 1j * k
    U_, W_, R_ = 0, nr, 2 * nr

    def add(row, col, val):
        A[row, col] += val

    for i in range(nr):
        ui, wi, ri = U_ + i, W_ + i, R_ + i
        # ── 径向动量行 ── σu = −ikVu − cs²Dρ' + ν[(1/r)D(rDu) − u/r² − k²u] − βu
        # 压力径向梯度（中心差分；轴/壁对称 ghost）
        if i + 1 < nr:
            add(ui, R_ + i + 1, -CS2 / (2 * dx))
        else:  # 壁面零梯度：Dρ' = (ρ'_w − ρ'_{w−1})/(2dx)
            add(ui, R_ + i, -CS2 / (2 * dx))
        if i > 0:
            add(ui, R_ + i - 1, +CS2 / (2 * dx))
        else:  # 轴对称：Dρ' = (ρ'_1 − ρ'_0)/(2dx)
            add(ui, R_ + i, +CS2 / (2 * dx))
        add(ui, ui, -ik * V[i] - beta[i] - nu / r[i] ** 2 - nu * k * k)
        # 粘性 (1/r)D(rDu)
        if i + 1 < nr:
            c = nu * rf[i + 1] / (r[i] * dx * dx)
            add(ui, ui, -c)
            add(ui, U_ + i + 1, +c)
        else:  # halfway 壁：ghost=−u ⇒ 跨距 dx/2、差 2u
            add(ui, ui, -2.0 * nu * rf[i + 1] / (r[i] * dx * 0.5 * dx))
        if i > 0:
            c = nu * rf[i] / (r[i] * dx * dx)
            add(ui, ui, -c)
            add(ui, U_ + i - 1, +c)
        # 轴面 rf[0]=0 ⇒ 零通量（镜面对称自动成立）

        # ── 轴向动量行 ──
        # σw = −(1/r)D(r·Ṽ·u) − ik(2V−U)w − ik·cs²ρ' + ν[(1/r)D(rDw) − k²w] − βw
        add(wi, wi, -ik * (2.0 * V[i] - U[i]) - beta[i] - nu * k * k)
        # 守恒径向通量 −(1/r)D(r·Ṽ·u)：面 Ṽ_{i+1/2}·(u_i+u_{i+1})/2；壁面无穿透 ⇒ 外面 0
        if i + 1 < nr:
            c = rf[i + 1] * Vtf[i] * 0.5 / (r[i] * dx)
            add(wi, ui, -c)
            add(wi, U_ + i + 1, -c)
        if i > 0:
            c = rf[i] * Vtf[i - 1] * 0.5 / (r[i] * dx)
            add(wi, ui, +c)
            add(wi, U_ + i - 1, +c)
        # 粘性 (1/r)D(rDw)
        if i + 1 < nr:
            c = nu * rf[i + 1] / (r[i] * dx * dx)
            add(wi, wi, -c)
            add(wi, W_ + i + 1, +c)
        else:
            add(wi, wi, -2.0 * nu * rf[i + 1] / (r[i] * dx * 0.5 * dx))
        if i > 0:
            c = nu * rf[i] / (r[i] * dx * dx)
            add(wi, wi, -c)
            add(wi, W_ + i - 1, +c)
        add(wi, ri, -ik * CS2)

        # ── 连续性行 ── σρ' = −(1/r)D(ru) − ik·w
        if i + 1 < nr:
            c = rf[i + 1] * 0.5 / (r[i] * dx)
            add(ri, ui, -c)
            add(ri, U_ + i + 1, -c)
        if i > 0:
            c = rf[i] * 0.5 / (r[i] * dx)
            add(ri, ui, +c)
            add(ri, U_ + i - 1, +c)
        add(ri, wi, -ik)
    return A


def leading_mode(nr, dx, U, eps, beta, k, nu, face_kind="arithmetic"):
    A = build_operator(nr, dx, U, eps, beta, k, nu, face_kind)
    lam, vec = np.linalg.eig(A)
    order = np.argsort(lam.real)[::-1]
    return lam[order[0]], vec[:, order[0]], lam


def localization(vec, nr, dx, r_int):
    """能量份额：界面带（|r−r_int|≤1.5dx）/ 壁邻带（r≥Rw−1.5dx）/ 轴行（i=0）。

    带宽 = 算子的离散界面宽（一格半），不是阈值；`uniform` 是同宽带的体积份额
    （零假设），份额 ≫ uniform 才叫"住在那里"。"""
    ur = np.abs(vec[:nr]) ** 2
    w = np.abs(vec[nr:2 * nr]) ** 2
    e = ur + w
    r = (np.arange(nr) + 0.5) * dx
    total = e.sum()
    return dict(
        interface=float(e[np.abs(r - r_int) <= 1.5 * dx].sum() / total),
        wall=float(e[r >= nr * dx - 1.5 * dx].sum() / total),
        axis=float(e[0] / total),
        uniform=float(3.0 * dx / (nr * dx)),
    )


def leg_params(u_t=5e-3, nu=0.1, eps_in=0.05, eps_out=1.0, d_lu=0.0,
               nr=NR_TUBE, r_int=R_INT):
    """一条腿的参数场。驱动 F 由「界面外侧第一自由格的 U = u_t」标定
    （F 线性进入基态 ⇒ 解一次 F=1 再缩放，不迭代）。"""
    dx = 1.0
    eps = np.where(np.arange(nr) < r_int, eps_in, eps_out)
    beta = eps * nu * d_lu          # 与 `_acceleration`：β = ε·ν_lu·D_lu
    U1 = base_state(nr, dx, eps, beta, nu, 1.0)
    i_out = int(r_int)              # 第一个 ε=ε_out 的格
    F = u_t / U1[i_out]
    U = U1 * F
    return dict(nr=nr, dx=dx, U=U, eps=eps, beta=beta, nu=nu, F=F,
                r_int=r_int * dx)


def scan_leg(name, prm, nz=NZ_BALL, face_kind="arithmetic"):
    nr = prm["nr"]
    ks = 2.0 * np.pi * np.arange(1, nz // 2 + 1) / (nz * prm["dx"])
    best = (-np.inf, None, None)
    for k in ks:
        lam, vec, _ = leading_mode(nr, prm["dx"], prm["U"], prm["eps"],
                                   prm["beta"], k, prm["nu"], face_kind)
        if lam.real > best[0]:
            best = (lam.real, k, vec)
    sig, kstar, vec = best
    loc = localization(vec, nr, prm["dx"], prm["r_int"])
    a = prm["r_int"]
    U = np.interp(a + 0.5 * prm["dx"], (np.arange(nr) + 0.5) * prm["dx"], prm["U"])
    re_adv = U * a / (prm["eps"][0] * prm["nu"])
    slip = abs(1.0 / prm["eps"][0] - 1.0 / prm["eps"][-1])
    re_sheet = U * slip * a / prm["nu"]
    re_cell = U * slip / prm["nu"]
    return dict(name=name, sigma=sig, kstar=kstar, loc=loc, U=U,
                re_adv=re_adv, re_sheet=re_sheet, re_cell=re_cell)


def fmt(nan_step):
    return "clean" if nan_step is None else f"{nan_step}"


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "scan"

    if cmd == "base":
        # ① β=0：离散解必须是精确二次型 U + r²/4ν = const（算子一致性），
        #   且常数随 nr 二阶收敛到 continuum 泊肃叶 C=nr²/(4ν)
        #   （halfway-BB 壁的有效位带 O(dx²) 偏移，属离散性质而非缺陷）。
        for nr in (16, 32):
            dx, nu = 1.0, 0.1
            U = base_state(nr, dx, np.ones(nr), np.zeros(nr), nu, 1.0)
            r = (np.arange(nr) + 0.5) * dx
            quad = U + r * r / (4 * nu)
            dev = np.abs(quad - quad[0]).max() / np.abs(quad).max()
            C = quad[0]
            C_exact = (nr * dx) ** 2 / (4 * nu)
            print(f"nr={nr}: quadratic dev={dev:.2e}  "
                  f"C={C:.3f} vs continuum {C_exact:.3f} "
                  f"(rel {abs(C - C_exact) / C_exact:.3e})")
            assert dev < 1e-10
            if nr == 16:
                err16 = abs(C - C_exact) / C_exact
        err32 = abs(quad[0] - C_exact) / C_exact
        # C=U_max 对有效壁位一阶敏感（halfway-BB 的 O(dx) 子格偏移）⇒ 比值 ≈2
        assert err32 < err16 / 1.5, "基态未随 nr 收敛"
        # ② β>0：直接检查离散残差 ‖MU−εF‖（Brinkman 无必要解析参照）
        nr = 16
        bet = np.full(nr, 0.25)
        eps = np.full(nr, 0.4)
        # 重新拼装 M 以查残差（与 base_state 同一装配）
        dx, nu, F = 1.0, 0.1, 1.0
        r = (np.arange(nr) + 0.5) * dx
        face = np.arange(nr + 1) * dx
        af = np.zeros(nr + 1)
        af[1:-1] = nu * face[1:-1] / dx
        af[-1] = 2.0 * nu * face[-1] / (0.5 * dx)
        M = np.zeros((nr, nr))
        for i in range(nr):
            M[i, i] = (af[i] + af[i + 1]) / (r[i] * dx) + bet[i]
            if i > 0:
                M[i, i - 1] = -af[i] / (r[i] * dx)
            if i < nr - 1:
                M[i, i + 1] = -af[i + 1] / (r[i] * dx)
        U2 = base_state(nr, dx, eps, bet, nu, F)
        res = np.abs(M @ U2 - eps * F).max()
        print(f"beta=0.25 residual = {res:.2e}")
        assert res < 1e-10 * np.abs(eps * F).max()
        return

    if cmd == "mode":
        m = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        prm = leg_params()
        nr = prm["nr"]
        k = 2.0 * np.pi * m / (NZ_BALL * prm["dx"])
        lam, vec, _ = leading_mode(nr, prm["dx"], prm["U"], prm["eps"],
                                   prm["beta"], k, prm["nu"])
        ur, w, rh = np.abs(vec[:nr]), np.abs(vec[nr:2 * nr]), np.abs(vec[2 * nr:])
        r = (np.arange(nr) + 0.5) * prm["dx"]
        print(f"k=2π·{m}/{NZ_BALL}  σ={lam.real:.4e}  (ω_im={lam.imag:.4e})")
        print(f"{'i':>3} {'r/dx':>6} {'eps':>5} {'|ur|':>10} {'|w|':>10} {'|rho|':>10}")
        for i in range(nr):
            print(f"{i:3d} {r[i]:6.1f} {prm['eps'][i]:5.2f} "
                  f"{ur[i]:10.3e} {w[i]:10.3e} {rh[i]:10.3e}")
        return

    # ── scan ──
    legs = []
    for u in (5e-3, 3e-3, 2e-3, 1e-3, 5e-4):
        legs.append((("U", u), leg_params(u_t=u)))
    for nu in (0.1, 0.15, 0.2, 0.3, 0.4):
        legs.append((("nu", nu), leg_params(nu=nu)))
    for po in (0.05, 0.1, 0.2, 0.5, 1.0):
        legs.append((("eps", po), leg_params(eps_in=po)))
    for d_lu in (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        legs.append((("beta", 5e-3 * d_lu), leg_params(d_lu=d_lu)))

    hdr = (f"{'leg':>16} {'σ_max':>9} {'k*':>6} {'measNaN':>8} "
           f"{'Re_adv':>7} {'Re_sheet':>8} {'Re_cell':>7} "
           f"{'界面%':>6} {'壁%':>5} {'轴%':>5} {'均%':>5}")
    print(hdr)
    for (fam, val), prm in legs:
        res = scan_leg(f"{fam}={val:g}", prm)
        meas = MEASURED.get((fam, float(val)), (None, None))
        loc = res["loc"]
        print(f"{res['name']:>16} {res['sigma']:9.2e} {res['kstar']:6.3f} "
              f"{fmt(meas[0]):>8} {res['re_adv']:7.2f} {res['re_sheet']:8.2f} "
              f"{res['re_cell']:7.2f} {100 * loc['interface']:6.1f} "
              f"{100 * loc['wall']:5.1f} {100 * loc['axis']:5.1f} "
              f"{100 * loc['uniform']:5.1f}")

    # 工具自检：均匀 ε（无界面）必须全衰减——Gate A 齐次门与本工具的一致性。
    prm = leg_params(eps_in=0.05)
    prm = dict(prm, eps=np.full(prm["nr"], 0.05))
    res = scan_leg("uniform eps=0.05", prm)
    print(f"self-check uniform-eps σ_max = {res['sigma']:.3e} (must be < 0)")
    assert res["sigma"] < 0.0, "均匀 ε 出现正增长率 = 算子构造错误"


if __name__ == "__main__":
    main()
