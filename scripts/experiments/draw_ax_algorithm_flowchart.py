"""Draw the ax (axisymmetric) solver algorithm flowchart.

Output: ``docs/figures/ax_algorithm_flowchart_.png``

The flow column is the real statement order of ``LBM_ax._evolution._step_ab``
(commit 1b413d9e + f1400adb); the formula panel is transcribed from
``_flow.py`` / ``_step_sources.py`` / ``_chemical.py`` / ``_pressure.py``.
Rendered with matplotlib + the Windows Chinese font (no graphviz on this box).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

_CN = r"C:\Windows\Fonts\msyh.ttc"
if os.path.exists(_CN):
    fm.fontManager.addfont(_CN)
    plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

# Microsoft YaHei has no sub/superscript block, no nabla and no dotted m; map
# them to plain ASCII so nothing renders as a missing-glyph box.
_SAN = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5",
    "²": "^2", "³": "^3", "⁶": "^6", "⁻": "-", "∇": "grad ",
    "ṁ": "m_dot", "≡": "=", "←": "<-", "½": "1/2",
    "⑪": "11", "⑫": "12", "▍": "|",
})


def _t(s):
    return s.translate(_SAN)


C_FLOW = "#dbeafe"      # flow (blue)
C_SCALAR = "#dcfce7"    # scalar / chemistry (green)
C_OPT = "#fef3c7"       # optional modules (amber)
C_IO = "#f3e8ff"        # injection / ledger (purple)
C_FRAME = "#334155"
C_EDGE = "#1e293b"

FLOW = [
    ("① 初始化  init_simulation()",
     ["几何 r_i = (i+½)·dx（含 0 号轴行）、固体/孔隙掩膜",
      "G = 0、边界类型、初值 T（TF_S,TS_S）、物种 S",
      "gasState(P₀,R_mix,T_ref) → 压力台账种子 p_abs, ρ_g"], C_FLOW),
    ("② 时间步  step(t)   tLattice += 1",
     ["a = f(外场, IBM 力, 热压, Darcy/Forchheimer 阻力)"], C_FLOW),
    ("③ 流动：碰撞 + 流送（一个融合 kernel）",
     ["由 G 恢复 ρ,u → 平衡态 f^eq → 源项 S → BGK/MRT 碰撞",
      "流送：轴向周期、i=0 轴镜面反射、外壁 NEES、固壁半程反弹"], C_FLOW),
    ("④ 轴向定向面 BC  apply_flow_BC()",
     ["进口：u 给定（可带速度剖面）、ρ 由约束外推",
      "出口：ρ 给定、u_z 由约束解；Zou–He 缺槽重建"], C_FLOW),
    ("⑤ 产气注入  ab_inject_pyro_mass()",
     ["ΔG_k = r·drho_L·w_k（瞬时、各向同性、无净动量）",
      "drho_L = drho_phys/ρ_phys；读后清零 drho",
      "压力台账开：w_k → w_k(1+3e_k·u)，补源项动量半边"], C_IO),
    ("⑥ [可选] 产气体积投影  300×Jacobi",
     ["解 ∇·(ρ∇φ) = d，du = ∇φ 写入 G（Guo 二阶位移）",
      "与 pressureEvolution 互斥（loader 拒绝同开）"], C_OPT),
    ("⑦ 标量碰撞 + 流送（D2Q5, H = r·g）",
     ["清零 G_comp → 碰撞（BGK/MRT）→ 纯移位流送",
      "径向 CFL 子步：FV 面通量闭合（温度/物种/固相）"], C_SCALAR),
    ("⑧ 流动宏观恢复  ab_macro_from_G()",
     ["ρ = ΣG/r，u0 = ΣeG/(rρ)，u_r 含几何种子 1/(6r_lu)",
      "v ← limit_velocity_axial(u, 0.3)；swap 流场缓冲"], C_FLOW),
    ("⑨ 标量宏观 + 化学  step_ab_macro_scalar()",
     ["φ = ΣH/r → T = v_ref + S·v_scale、Y = φ/ρ_L",
      "Arrhenius 速率 → ΔS/ΔH → drho、换热/辐射源",
      "标量 BC（进口/出口/壁面）、出口缺失槽补偿"], C_SCALAR),
    ("⑩ [可选] 压力台账  ab_pressure_evolution_step()",
     ["p = P₀ + k(ρ_L−1)、ρ_g = p/(R_mix·T)、div u 诊断",
      "一次 kernel、无迭代、无 elliptic 解"], C_IO),
    ("⑪ 缓冲交换 + 标量边界同步",
     ["swap_flow_and_scalar_G()、sync_scalar_g_at_boundary()",
      "IBM 粒子积分（若启用）"], C_FLOW),
    ("⑫ t += dt", ["回到 ②；化学源 drho 在 ⑤ 消费（一步 vintage）"], C_FLOW),
]

FORMULAS = [
    ("几何 / 单位", [
        "r_i = (i + ½)·dx（面半径 r_(i+½) = (i+1)·dx）",
        "u_ref = dx/dt,  ν_lu = ν·dt/dx²,  τ = 3ν_lu",
    ]),
    ("流动平衡态（无 TDW）", [
        "f_k^eq = r·w_k·ρ·[1 + 3(e_k·u) + (4.5(e_k·u)² − 1.5|u|²)·s]",
        "s = min(1/max(ε, ε_floor), 10⁶)；porous_eq_superficial 时 s = 1",
        "Σf^eq = r·ρ,  Σe·f^eq = r·ρ·u,  p_L = c_s²ρ = ρ/3",
    ]),
    ("力源项（Rong 2010 Eq.9）", [
        "a_r^eff = a_r + (1/3)/r_lu·(1 − 2τ_f·u_r/r_lu),  a_z^eff = a_z",
        "K_k = 3[(e_kr − u_r)·a_r^eff + (e_kz − u_z)·a_z^eff]",
        "S_k = K_k·f_k^eq（质量投影：S_k −= (ΣS)·w_k，使 ΣS = 0）",
    ]),
    ("碰撞", [
        "BGK: f_k* = (1−ω)f_k + ω·f_k^eq + (1−ω/2)·S_k",
        "ω = min(1/(τ+½), ω_max)；MRT 逐矩按 s_q 松弛",
    ]),
    ("宏观恢复", [
        "ρ = Σ_k G_k / r,  u0 = Σ_k e_k·G_k / (r·ρ)",
        "u_r = [u0r + ½a_r + 1/(6·r_lu)]·r_lu/(r_lu + τ/3)",
        "u_z = u0z + ½a_z（Darwin/热压/IBM/Darcy 已折进 a）",
    ]),
    ("标量 H = r·g（D2Q5）", [
        "H_k^eq = r·S_φ·w_k·[1 + 3(e_k·u) + 4.5(e_k·u)² − 1.5|u|²]",
        "物种：H_k^eq ×= ρ；φ = ΣH/r（温度 S：T = v_ref + S·v_scale）",
        "H_k* = H_k − ω(H_k − H_k^eq) + r·invar_k·ΔS",
        "子步：按径向 CFL 拆 m 步，FV 面通量闭合 ΣH 严格守恒",
    ]),
    ("化学（Arrhenius，真实浓度）", [
        "k(T) = A·T^b·exp(−Ea/(R·T))",
        "consumed = S₁·(1 − exp(−k_eff·dt_eff)),  k_eff = k·Π[conc]^ν",
        "ΔS_j = (−ν_Rj + ν_Pj)·(M_j/M₁)·consumed/coef₁",
        "ṁ = Σ_j ΔS_j(non-FIX, 含惰性)，σ = 稀缺缩放 ≤ 1",
        "drho = ṁ·σ（kg/m³/步）；ΔH = Σ deltaH·consumed → 固/气分路",
    ]),
    ("产气注入（格点单位）", [
        "drho_L = drho_phys / ρ_phys（gasState 开）；否则 drho_L = drho",
        "ΔG_k = r·drho_L·w_k；压力台账开：w_k(1 + 3e_k·u)",
        "ρ_phys = p/(R_mix·T)（armed），否则 ρ·P₀/(R_mix·T)",
    ]),
    ("压力台账（设计选择：不新增 p 方程）", [
        "p_abs = P₀ + k·(ρ_L − 1),   k = ρ_ref·u_ref²/3",
        "ρ_ref = P₀/(R_mix·T_ref),   u_ref = dx/dt",
        "ρ_g = p_abs/(R_mix·T)；λ = ρ_g/ρ_L（化学浓度换算因子）",
        "div u = [r_f·u_r,f − r_b·u_r,b]/(r_c·dx) + (u_z,f − u_z,b)/dz",
    ]),
    ("边界", [
        "轴 r=0：镜面反射 G₀[1]=G[3], G₀[5]=G[6], G₀[8]=G[7]（u_r≡0）",
        "外壁 r=R：半程反弹 + NEES Eq.(48)–(50) 缺槽外推",
        "开放 z 面：Zou–He 缺槽（进口 u 给定 / 出口 ρ 给定）",
        "固壁：半程反弹 f_opp = f_in（无重标）",
    ]),
]


def _wrap(lines, width=44):
    out = []
    for ln in lines:
        while len(ln) > width:
            cut = ln.rfind(" ", 0, width)
            if cut <= 0:
                cut = width
            out.append(ln[:cut])
            ln = "  " + ln[cut:].lstrip()
        out.append(ln)
    return out


def draw():
    fig, ax = plt.subplots(figsize=(16, 26))
    ax.set_xlim(0, 100)
    ax.axis("off")

    y = 2.0
    gap = 2.6
    spans = []
    for title, body, colour in FLOW:
        lines = _wrap(body, 46)
        h = 3.2 + 2.3 * len(lines)
        ax.add_patch(FancyBboxPatch(
            (2.0, y), 56.0, h, boxstyle="round,pad=0.35,rounding_size=1.2",
            linewidth=1.4, edgecolor=C_EDGE, facecolor=colour,
            linestyle="--" if colour == C_OPT else "-", zorder=2))
        ax.text(4.0, y + 1.55, _t(title), fontsize=12.5, fontweight="bold",
                va="center", color="#0f172a", zorder=3)
        for n, ln in enumerate(lines):
            ax.text(4.6, y + 3.6 + 2.3 * n, _t(ln), fontsize=9.6, va="center",
                    color="#1e293b", zorder=3)
        y_mid = y + h
        spans.append((y, y_mid))
        y += h + gap
        ax.add_patch(FancyArrowPatch(
            (30.0, y_mid), (30.0, y - gap + 0.25), arrowstyle="-|>",
            mutation_scale=18, linewidth=1.5, color=C_EDGE, zorder=1))
    flow_bottom = y

    # Loop edge: last box -> back into the step box (12 -> 2).
    y_last = 0.5 * (spans[-1][0] + spans[-1][1])
    y_step = 0.5 * (spans[1][0] + spans[1][1])
    ax.plot([2.0, 0.75, 0.75], [y_last, y_last, y_step], color=C_EDGE,
            linewidth=1.4, solid_capstyle="round", zorder=1)
    ax.annotate("", xy=(2.0, y_step), xytext=(0.75, y_step),
                arrowprops=dict(arrowstyle="-|>", color=C_EDGE, lw=1.4))
    ax.text(0.75, 0.5 * (y_last + y_step), "每步循环", rotation=90,
            fontsize=9.5, ha="right", va="center", color=C_EDGE)

    # ── formula panel ──
    fy = 2.0
    ax.add_patch(FancyBboxPatch(
        (60.5, fy), 38.0, flow_bottom - fy - 1.0,
        boxstyle="round,pad=0.4,rounding_size=1.2",
        linewidth=1.6, edgecolor="#94a3b8", facecolor="#f8fafc", zorder=2))
    ax.text(79.5, fy + 2.0, "公式表（代码口径，1b413d9e + f1400adb）",
            fontsize=13.5, fontweight="bold", ha="center", va="center",
            color="#0f172a", zorder=3)
    ty = fy + 5.6
    for head, items in FORMULAS:
        ax.text(62.5, ty, head, fontsize=10.6, fontweight="bold",
                va="center", color="#0b3d91", zorder=3)
        ty += 2.9
        for ln in _wrap(items, 52):
            ax.text(63.5, ty, _t(ln), fontsize=9.0, va="center",
                    color="#111827", zorder=3)
            ty += 2.25
        ty += 1.5
    panel_bottom = ty

    bottom = max(flow_bottom, panel_bottom) + 1.0
    ax.set_ylim(bottom, 0.0)

    ax.text(30.0, 0.55, "ax（轴对称、体积分数 $G = r\\cdot f$）算法流程 — 现行开发树",
            fontsize=13, ha="center", va="center", color="#0f172a",
            fontweight="bold")

    out = os.path.join("docs", "figures", "ax_algorithm_flowchart_2026-10-21.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=125, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    draw()
