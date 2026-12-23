# -*- coding: utf-8 -*-
"""
verify_theory.py — 校验 THEORY_ANALYSIS_REPORT.md 与标准 LBM 理论的差异结论

用法:
    python verify_theory.py

覆盖的校验项:
  1. 晶格权重矩 (D2Q9 / D3Q19 / D2Q5 / D3Q7): Σw=1, Σw e=0, Σw ee=cs²I, Σw eeee 各向同性
  2. 平衡态矩恢复: 理想气体 (Σef=ρu)  vs  不可压 (Σef=u)
  3. Guo 力项: 报告公式 vs 正确一般式 vs 源码形式 (数值对比)
  4. MRT 矩阵: M@invM=I (m6 行已修复), d'Humières 非 w-正交
  5. τ 与黏度关系: τ = 3ν + 0.5, ν = (1/s_shear - 0.5)/3
  6. IBM 反作用力: 符号与 (1-ω/2) 因子方向
  7. D2Q5 高阶矩各向同性受限
"""
import numpy as np

PASS = []
FAIL = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    (PASS if cond else FAIL).append(name)
    print(f"[{tag}] {name}  {detail}")
    return cond


print("=" * 78)
print("1. 晶格权重矩验证")
print("=" * 78)

# ---- 晶格定义 ----
# D2Q9 (方向序与 _initialize.py 一致)
e9 = np.array([
    [0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
    [1, 1], [-1, 1], [-1, -1], [1, -1],
], dtype=float)
w9 = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])

# D2Q5 (中心 + 4 轴向)
e5 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
w5 = np.array([1/3, 1/6, 1/6, 1/6, 1/6])

# D3Q19 (标准 19 速)
e19 = np.array([
    [0, 0, 0],
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0],
    [1, 0, 1], [1, 0, -1], [-1, 0, 1], [-1, 0, -1],
    [0, 1, 1], [0, 1, -1], [0, -1, 1], [0, -1, -1],
], dtype=float)
w19 = np.array([1/3] + [1/18]*6 + [1/36]*12)

# D3Q7 (中心 + 6 轴向)
e7 = np.array([
    [0, 0, 0],
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
], dtype=float)
w7 = np.array([1/4] + [1/8]*6)


def moments(e, w, order):
    """返回各阶矩. order=0:标量, 1:向量, 2:张量, 4:四阶(对角线)"""
    if order == 0:
        return float(np.sum(w))
    if order == 1:
        return np.sum(w[:, None] * e, axis=0)
    if order == 2:
        d = e.shape[1]
        M = np.zeros((d, d))
        for a in range(d):
            for b in range(d):
                M[a, b] = np.sum(w * e[:, a] * e[:, b])
        return M
    if order == 4:
        d = e.shape[1]
        return {(a, b, c, dd): np.sum(w * e[:, a] * e[:, b] * e[:, c] * e[:, dd])
                for a in range(d) for b in range(d)
                for c in range(d) for dd in range(d)}


for name, e, w, cs2 in [("D2Q9", e9, w9, 1/3), ("D2Q5", e5, w5, 1/3),
                         ("D3Q19", e19, w19, 1/3), ("D3Q7", e7, w7, 1/4)]:
    d = e.shape[1]
    check(f"{name} Σw=1", abs(moments(e, w, 0) - 1.0) < 1e-12)
    m1 = moments(e, w, 1)
    check(f"{name} Σw·e=0", np.all(np.abs(m1) < 1e-12), f"m1={m1}")
    m2 = moments(e, w, 2)
    check(f"{name} Σw·ee=cs²I (cs²={cs2:.6g})",
          np.allclose(m2, cs2 * np.eye(d), atol=1e-12), f"diag={np.diag(m2)}")
    # 三阶矩应为 0 (对称性)
    m3_ok = True
    for a in range(d):
        for b in range(d):
            for c in range(d):
                if abs(np.sum(w * e[:, a] * e[:, b] * e[:, c])) > 1e-12:
                    m3_ok = False
    check(f"{name} Σw·eee=0", m3_ok)
    # 四阶矩: Σw e_α⁴ = 3cs⁴ (各向同性必要条件; 仅 D2Q9/D3Q19 满足)
    m4 = moments(e, w, 4)
    vals4 = [m4[(a, a, a, a)] for a in range(d)]
    if name in ("D2Q9", "D3Q19"):
        ok4 = all(abs(m4[(a, a, a, a)] - 3*cs2**2) < 1e-12 for a in range(d))
        check(f"{name} Σw·e_α⁴=3cs⁴={3*cs2**2:.6g} (各向同性)", ok4,
              f"values={vals4}")
    else:
        # D2Q5/D3Q7 为低阶/标量晶格, 四阶矩天然不满足各向同性, 属预期受限
        print(f"[INFO] {name} Σw·e_α⁴ = {vals4} (期望 3cs⁴={3*cs2**2:.6g})"
              f" — 低阶/标量晶格四阶矩各向同性受限, 非错误")

# 四阶混合矩 Σw e_x² e_y² (各向同性完整条件; D2Q9 满足, D2Q5 受限)
print("\n--- 四阶混合矩 Σw·e_x²e_y² (各向同性完整条件, 应=cs⁴) ---")
for name, e, w, cs2 in [("D2Q9", e9, w9, 1/3), ("D2Q5", e5, w5, 1/3)]:
    v = np.sum(w * e[:, 0]**2 * e[:, 1]**2)
    if name == "D2Q9":
        check(f"{name} Σw·e_x²e_y²=cs⁴={cs2**2:.6g} (各向同性)",
              abs(v - cs2**2) < 1e-12, f"实际={v:.6g}")
    else:
        print(f"[INFO] {name} Σw·e_x²e_y² = {v:.6g} (期望 cs⁴={cs2**2:.6g})"
              f" — D2Q5 无对角方向, 混合矩恒 0, 各向同性受限, 非错误")

print()
print("=" * 78)
print("2. 平衡态矩恢复 (理想气体 vs 不可压)")
print("=" * 78)


def feq_ideal(e, w, rho, u, cs2):
    """理想气体平衡态 equilibrium_cs3"""
    eu = e @ u
    uv = u @ u
    return w * rho * (1 + eu/cs2 + (eu**2)/(2*cs2**2) - uv/(2*cs2))


def feq_ic(e, w, rho, u, cs2):
    """不可压平衡态 equilibrium_cs3_ic"""
    eu = e @ u
    uv = u @ u
    return w * (rho + eu/cs2 + (eu**2)/(2*cs2**2) - uv/(2*cs2))


u_test = np.array([0.1, 0.05])
rho_test = 1.05
for name, feq in [("理想气体", feq_ideal), ("不可压", feq_ic)]:
    f = feq(e9, w9, rho_test, u_test, 1/3)
    rho_rec = np.sum(f)
    mom_rec = e9.T @ f
    check(f"{name} 零阶矩 Σf=ρ", abs(rho_rec - rho_test) < 1e-10,
          f"Σf={rho_rec:.10f} vs ρ={rho_test}")
    # 一阶矩
    if name == "理想气体":
        expect = rho_test * u_test
        check(f"{name} 一阶矩 Σef=ρu", np.allclose(mom_rec, expect, atol=1e-10),
              f"Σef={mom_rec} vs ρu={expect}")
    else:
        expect = u_test  # ρ₀=1 归一化, Σef = u
        check(f"{name} 一阶矩 Σef=u (非ρu)", np.allclose(mom_rec, expect, atol=1e-10),
              f"Σef={mom_rec} vs u={expect}")

print()
print("=" * 78)
print("3. Guo 力项公式对比")
print("=" * 78)

cs2 = 1/3
omega = 1.8
rho = 1.0
u = np.array([0.1, 0.05])
F = np.array([0.01, 0.02])
gm = 1 - omega/2  # guo_margin = 1 - ω/2

# 对每个方向算各量
for i in range(9):
    ei = e9[i]
    eF = ei @ F
    eu = ei @ u
    uF = u @ F
    # 报告公式 (§5.1): 3·eF/cs² + 9·eu·eF/cs⁴ - 3·uF/cs²
    guo_report = gm * w9[i] * (3*eF/cs2 + 9*eu*eF/cs2**2 - 3*uF/cs2)
    # 正确一般式: eF/cs² + eu·eF/cs⁴ - uF/cs²  (理想气体 ×ρ)
    guo_correct_general = gm * w9[i] * rho * (eF/cs2 + eu*eF/cs2**2 - uF/cs2)
    # 正确代入 cs²=1/3 (源码 scale=1 时的形式): 3eF + 9eu·eF - 3uF
    guo_code = gm * w9[i] * rho * (3*eF + 9*eu*eF - 3*uF)

    if i == 0:
        # 只对第一个方向打印细节, 其余方向同构
        print(f"  方向 e={ei}: 报告={guo_report:.8f}  正确={guo_correct_general:.8f}  源码={guo_code:.8f}")
        # 报告系数 = 正确系数 × [3,9,3] 的比值验证
        ratio = guo_report / guo_code if abs(guo_code) > 1e-12 else float('nan')
        print(f"  报告/正确 比值 = {ratio:.6f} (报告每项多乘 cs 负幂)")

# 正确一般式 与 源码形式(scale=1) 应完全一致
mismatch = 0
for i in range(9):
    ei = e9[i]
    eF = ei @ F; eu = ei @ u; uF = u @ F
    a = gm * w9[i] * rho * (eF/cs2 + eu*eF/cs2**2 - uF/cs2)
    b = gm * w9[i] * rho * (3*eF + 9*eu*eF - 3*uF)
    if abs(a - b) > 1e-12:
        mismatch += 1
check("正确一般式 == 源码形式(scale=1, 代入cs²=1/3)", mismatch == 0)

# 报告公式 ≠ 正确公式
diff = 0
for i in range(9):
    ei = e9[i]
    eF = ei @ F; eu = ei @ u; uF = u @ F
    a = gm * w9[i] * (3*eF/cs2 + 9*eu*eF/cs2**2 - 3*uF/cs2)
    b = gm * w9[i] * rho * (3*eF + 9*eu*eF - 3*uF)
    if abs(a - b) > 1e-12:
        diff += 1
check("报告公式 ≠ 正确公式 (证实报告错误)", diff > 0, f"差异方向数={diff}/9")

# 系数向量对比 (最本质的差异)
coef_report = np.array([3/cs2, 9/cs2**2, -3/cs2])   # [9, 81, -9]
coef_correct = np.array([3.0, 9.0, -3.0])
print(f"  报告系数 [3/cs², 9/cs⁴, -3/cs²] = {coef_report}")
print(f"  正确系数 [3, 9, -3]                 = {coef_correct}")
print(f"  逐项比值 = {coef_report / coef_correct}  (即 [3, 9, 3], 多乘了 cs 负幂)")

print()
print("=" * 78)
print("4. MRT 矩阵验证 (D2Q9)")
print("=" * 78)

# 前向变换矩阵 M（当前源码 mrt_transform_D2Q9 的字面公式, 每行一个矩）
# 注意第 6 行 (m6=qy) 已由 dev 智能体修复: 源码原写为 f5 - f6 - f7 + f8
# (f7/f8 符号与标准 d'Humières 参考 _REF_M9 相反, 导致 M 与 invM 不互逆),
# 现改为标准形式 f5 - f6 + f7 - f8, 互逆已恢复。
M_src = np.array([
    [1,  1,  1,  1,  1,  1,  1,  1,  1],
    [-4, -1, -1, -1, -1,  2,  2,  2,  2],
    [4, -2, -2, -2, -2,  1,  1,  1,  1],
    [0,  1,  0, -1,  0,  1, -1, -1,  1],
    [0, -2,  0,  2,  0,  1, -1, -1,  1],
    [0,  0,  1,  0, -1,  1,  1, -1, -1],
    [0,  0, -2,  0,  2,  1, -1,  1, -1],   # ← 修复后 m6: f5-f6+f7-f8
    [0,  1, -1,  1, -1,  0,  0,  0,  0],
    [0,  0,  0,  0,  0,  1, -1,  1, -1],
], dtype=float)

# 逆变换矩阵 invM（源码 mrt_invtransform_D2Q9, 每行一个分布函数; 与标准一致）
invM = np.array([
    [1/9, -1/9, 1/9, 0, 0, 0, 0, 0, 0],
    [1/9, -1/36, -1/18, 1/6, -1/6, 0, 0, 1/4, 0],
    [1/9, -1/36, -1/18, 0, 0, 0, -1/4, -1/4, 1/4],
    [1/9, -1/36, -1/18, -1/6, 1/6, 0, 0, 1/4, 0],
    [1/9, -1/36, -1/18, 0, 0, 0, 1/4, -1/4, -1/4],
    [1/9, 1/18, 1/36, 1/6, 1/12, 1/4, 1/8, 0, 1/8],
    [1/9, 1/18, 1/36, -1/6, -1/12, 1/4, 1/8, 0, -3/8],
    [1/9, 1/18, 1/36, -1/6, -1/12, -1/4, -1/8, 0, 3/8],
    [1/9, 1/18, 1/36, 1/6, 1/12, -1/4, -1/8, 0, -1/8],
], dtype=float)

# ── 校验: 当前源码 M 与 invM 互逆（m6 行已修复）──
I_src = M_src @ invM
check("当前源码 M @ invM = I (m6 行已修复)",
      np.allclose(I_src, np.eye(9), atol=1e-12),
      f"max|off-diag|={np.max(np.abs(I_src - np.eye(9))):.2e}")

# ── 历史根因对照: 修复前 m6 行 (f5 - f6 - f7 + f8) 导致不互逆 ──
M_old = M_src.copy()
M_old[6] = [0, 0, -2, 0, 2, 1, -1, -1, 1]   # 修复前源码 m6（bug）
I_old = M_old @ invM
print(f"[INFO] 修复前 m6 行 (f5-f6-f7+f8) → M@invM 误差 "
      f"{np.max(np.abs(I_old - np.eye(9))):.2e} (已由 dev 智能体修复)")

# ── 理论事实（非 bug）: d'Humières 矩阵本非 w-正交 ──
# 标准 d'Humières D2Q9 矩阵并不满足 M·diag(w)·Mᵀ = diag（亦不满足 M·Mᵀ = diag）,
# 这是文献固有性质, 与 m6 行无关; 源码旧注释 'Gram-Schmidt w-orthogonalized'
# 已由 dev 智能体更正为 'not w-orthogonal'。
W = np.diag(w9)
orth = M_src @ W @ M_src.T
off = orth - np.diag(np.diag(orth))
print(f"[INFO] M·diag(w)·Mᵀ 非对角 max|off|={np.max(np.abs(off)):.2e}"
      f" — d'Humières 矩阵非 w-正交 (源码注释已更正)")

# 剪应力矩 (pxx=行7, pxy=行8) 对应黏度
print(f"  pxx 矩 (m₇) 对应剪切松弛率 s₇, ν=(1/s₇-0.5)/3")

print()
print("=" * 78)
print("5. τ 与黏度关系")
print("=" * 78)
for nu in [0.01, 0.1, 0.1667]:
    tau = 3*nu + 0.5
    nu_back = (tau - 0.5) / 3
    check(f"ν={nu:.4f} → τ=3ν+0.5={tau:.4f} → ν回推={nu_back:.4f}",
          abs(nu - nu_back) < 1e-12)

print()
print("=" * 78)
print("6. IBM 反作用力: (1-ω/2) 因子方向")
print("=" * 78)
omega_ibm = 1.8
gf = 1 - omega_ibm/2  # guo_factor
ud = 0.2
u_lag = 0.05
dt = 1.0
rho_ibm = 1.0

# 惩罚力: 除以 (1-ω/2)
F_marker = rho_ibm * (ud - u_lag) / (dt * gf)
# Guo 力项注入: 乘以 (1-ω/2) → 宏观力
macro_force = gf * F_marker
# 反作用力 (流体对粒子) = -宏观力 = -(1-ω/2)·Σf_ibm
F_hydro = -macro_force

check("惩罚力除以 (1-ω/2) 后, Guo 力项(×1-ω/2) 净效果=ρ(u_des-u_lag)/dt",
      abs(macro_force - rho_ibm*(ud-u_lag)/dt) < 1e-12,
      f"macro_force={macro_force:.6f}")
check("反作用力 = -(1-ω/2)·Σf_ibm (乘以, 非除以)",
      abs(F_hydro - (-gf * F_marker)) < 1e-12,
      f"F_hydro={F_hydro:.6f}, -gf·F_marker={-gf*F_marker:.6f}")
# 对比报告的错误说法: 若"除以"则 -F_marker/gf
print(f"  若按报告错误说法 '除以': -F_marker/gf={-F_marker/gf:.6f} (≠ 正确的 {-gf*F_marker:.6f})")

print()
print("=" * 78)
print("汇总")
print("=" * 78)
print(f"PASS: {len(PASS)} 项")
print(f"FAIL: {len(FAIL)} 项")
if FAIL:
    print("失败项:")
    for n in FAIL:
        print(f"  - {n}")
print()
print("结论:")
print("  [报告差异] 报告存在 Guo 力项公式(系数多乘 cs 负幂) 与 IBM 反作用力方向"
      "(应乘以而非除以 1-ω/2) 两处实质错误; 不可压平衡态一阶矩为 u 而非 ρu。")
print("  [晶格受限] D2Q5/D3Q7 四阶矩各向同性受限(低阶/标量晶格固有性质, 非错误)。")
print("  [源码 bug 已修复] _collision.py 的 D2Q9 MRT 前向矩阵 m6 行 (qy) 原符号"
      "错误 (f7/f8 反), 导致 M 与 invM 不互逆 (M@invM 误差 1.0); dev 智能体已"
      "修正为 f5-f6+f7-f8, 当前 M@invM=I 恢复 (float64 下 2.2e-16)。"
      "旧注释 'Gram-Schmidt w-orthogonalized' 已更正为 'not w-orthogonal'。")
