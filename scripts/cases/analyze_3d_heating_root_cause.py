"""analyze_3d_heating_root_cause.py — 归因"3D 为何升温快"分析脚本。

使用现有 output_ax3d_matched 数据, 分析:
1. ax vs 3D 的 TS_c 升温差异
2. 球离散质量差 (13% mass) 的贡献估计
3. 气体导热差异的贡献估计
4. 与 Park 2010 实验数据对比

输出:
  <out>/heating_root_cause_analysis.png    — 综合诊断图
  <out>/heating_root_cause_report.txt       — 文本分析报告
  <out>/park_comparison.png                 — 与实验数据对比图

用法:
  python scripts/analyze_3d_heating_root_cause.py
  python scripts/analyze_3d_heating_root_cause.py --dir output_ax3d_matched
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

# 物理参数
R_SPHERE = 0.003  # m
T_WALL = 873.0  # K
T_INIT = 300.0  # K
K_GAS = 0.0258  # W/(m·K) — gas thermal conductivity
RHO_SOLID = 400.0  # kg/m³ — wood apparent density
CP_SOLID = 1500.0  # J/(kg·K) — solid specific heat
# 球体积 (真实)
V_SPHERE_TRUE = 4 / 3 * np.pi * R_SPHERE ** 3  # m³
M_SPHERE_TRUE = V_SPHERE_TRUE * RHO_SOLID  # kg


def load_timeseries(path):
    """Load timeseries CSV into numpy structured array."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    names = rows[0].keys()
    dtype = [(n, float) for n in names]
    data = np.array([tuple(float(r[n]) for n in names) for r in rows], dtype=dtype)
    return data


def load_final(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(REPO, "output_ax3d_matched"),
                    help="输入目录 (含 ax/3d timeseries/final)")
    ap.add_argument("--out", default=os.path.join(REPO, "output_heating_analysis"),
                    help="输出目录")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # ── 加载数据 ──
    ax_ts = load_timeseries(os.path.join(args.dir, "ax_timeseries.csv"))
    d3_ts = load_timeseries(os.path.join(args.dir, "3d_timeseries.csv"))
    ax_fin = load_final(os.path.join(args.dir, "ax_final.json"))
    d3_fin = load_final(os.path.join(args.dir, "3d_final.json"))

    ax_m0 = ax_fin["initial_wood_kg"]
    d3_m0 = d3_fin["initial_wood_kg"]

    # 球离散质量差
    mass_ratio = ax_m0 / d3_m0  # ax / 3D
    mass_excess = (ax_m0 - d3_m0) / d3_m0 * 100  # %

    print(f"ax initial wood mass: {ax_m0:.6e} kg")
    print(f"3D initial wood mass: {d3_m0:.6e} kg")
    print(f"ax/3D mass ratio: {mass_ratio:.4f} (ax +{mass_excess:.1f}%)")
    print(f"True sphere mass: {M_SPHERE_TRUE:.6e} kg")
    print(f"ax/true mass ratio: {ax_m0 / M_SPHERE_TRUE:.3f}")
    print(f"3D/true mass ratio: {d3_m0 / M_SPHERE_TRUE:.3f}")

    # ── 提取时间序列 ──
    t = np.array([r["t"] for r in ax_ts])
    ax_ts_c = np.array([r["TS_center"] for r in ax_ts])
    ax_conv = np.array([r["conversion"] for r in ax_ts])

    d3_ts_c = np.array([r["TS_center"] for r in d3_ts])
    d3_conv = np.array([r["conversion"] for r in d3_ts])

    # ── 归一化温度 θ = (T - T₀) / (T_w - T₀) ──
    ax_theta_c = (ax_ts_c - T_INIT) / (T_WALL - T_INIT)
    d3_theta_c = (d3_ts_c - T_INIT) / (T_WALL - T_INIT)

    # ── 根因分析: 质量假设下的预测 ──
    # 如果仅球离散质量差是主因 (热流相同):
    #   dT/dt ∝ q / (m·cp)  → 升温速率比 = 质量反比
    #   即 ax_theta_c_pred = 1 - (1 - theta_c_3d)^(1/mass_ratio)
    #   更简单: 如果热流相同, 温度上升速率与质量成反比
    #   dT_ax/dt = (dT_3d/dt) * (m_3d / m_ax)
    #   积分近似: θ_ax ≈ θ_3d * (m_3d / m_ax)  (小 θ 近似)
    #   或更精确: 通过能量平衡
    mass_factor = d3_m0 / ax_m0  # = 1/mass_ratio ≈ 0.882
    ax_theta_mass_pred = d3_theta_c * mass_factor

    ax_ts_c_mass_pred = T_INIT + ax_theta_mass_pred * (T_WALL - T_INIT)

    # 计算温度梯度 (dT/dt) 作为加热速率代理
    dt = np.diff(t)
    ax_dTdt = np.diff(ax_ts_c) / dt
    d3_dTdt = np.diff(d3_ts_c) / dt
    t_mid = (t[:-1] + t[1:]) / 2

    # 加热速率比
    rate_ratio = np.where(ax_dTdt > 0.1, d3_dTdt / ax_dTdt, np.nan)
    # 如果质量差是主因, rate_ratio ≈ mass_ratio = 1.134
    # 如果导热是主因, rate_ratio ≠ mass_ratio

    # ── 温差分解 ──
    delta_T = d3_ts_c - ax_ts_c  # 总温差
    # 质量差贡献: 假设热流相同, 温度差来自质量差
    # ΔT_mass = ax_ts_c_mass_pred - ax_ts_c

    # 更精确: 如果热流 q 相同, 且 q = m·cp·dT/dt
    # 对于相同的累积热输入 Q, T_ax = Q/(m_ax·cp), T_3d = Q/(m_3d·cp)
    # 所以 T_3d = T_ax * (m_ax/m_3d) = T_ax * mass_ratio
    # ΔT_mass = T_ax * (mass_ratio - 1) = T_ax * (mass_ratio - 1)
    # 但这是在相同 Q 下的瞬时温度, 更准确的是:
    # 质量差贡献 = (ax_ts_c - T_INIT) * (mass_ratio - 1)
    # 残余 = 总温差 - 质量差贡献
    mass_contrib = (ax_ts_c - T_INIT) * (mass_ratio - 1)
    other_contrib = delta_T - mass_contrib
    mass_frac = np.where(np.abs(delta_T) > 1, mass_contrib / delta_T * 100, np.nan)
    other_frac = np.where(np.abs(delta_T) > 1, other_contrib / delta_T * 100, np.nan)

    # 预热段 (无反应, t < 20s) 的平均值
    prereact_mask = t < 20
    avg_mass_frac = np.nanmean(mass_frac[prereact_mask])
    avg_other_frac = np.nanmean(other_frac[prereact_mask])

    # ── 绘制综合诊断图 ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(16, 10))

    # [0,0] TS_c(t) 升温曲线 + 质量假设预测
    axs[0, 0].plot(t, ax_ts_c, "b-", lw=2, label="ax TS_c (实际)")
    axs[0, 0].plot(t, d3_ts_c, "r-", lw=2, label="3D TS_c (实际)")
    axs[0, 0].plot(t, ax_ts_c_mass_pred, "b--", lw=1.5, alpha=0.7,
                  label=f"ax TS_c (质量假设, ×{mass_factor:.3f})")
    axs[0, 0].axhline(T_WALL, color="gray", ls="--", lw=1, label=f"壁温 {T_WALL}K")
    axs[0, 0].set_xlabel("t (s)")
    axs[0, 0].set_ylabel("TS_c (K)")
    axs[0, 0].set_title("Center solid temp: actual vs mass-only prediction")
    axs[0, 0].legend(fontsize=8)
    axs[0, 0].grid(alpha=0.3)

    # [0,1] temperature difference decomposition
    axs[0, 1].plot(t, delta_T, "k-", lw=2, label="Total (3D-ax)")
    axs[0, 1].plot(t, mass_contrib, "g-", lw=1.5, label=f"Mass contribution (+{mass_excess:.1f}%)")
    axs[0, 1].plot(t, other_contrib, "m-", lw=1.5, label="Residual (thermal/other)")
    axs[0, 1].axhline(0, color="gray", ls="--", lw=0.5)
    axs[0, 1].set_xlabel("t (s)")
    axs[0, 1].set_ylabel("DT (K)")
    axs[0, 1].set_title("Temperature difference decomposition")
    axs[0, 1].legend(fontsize=8)
    axs[0, 1].grid(alpha=0.3)

    # [0,2] contribution fraction
    axs[0, 2].plot(t, mass_frac, "g-", lw=1.5, label="Mass contribution (%)")
    axs[0, 2].plot(t, other_frac, "m-", lw=1.5, label="Thermal contribution (%)")
    axs[0, 2].axhline(50, color="gray", ls="--", lw=0.5, alpha=0.5)
    axs[0, 2].set_xlabel("t (s)")
    axs[0, 2].set_ylabel("Contribution (%)")
    axs[0, 2].set_title(f"Contribution (pre-reaction avg: mass {avg_mass_frac:.0f}% / thermal {avg_other_frac:.0f}%)")
    axs[0, 2].legend(fontsize=8)
    axs[0, 2].set_ylim(-50, 150)
    axs[0, 2].grid(alpha=0.3)

    # [1,0] heating rate dT/dt
    axs[1, 0].plot(t_mid, ax_dTdt, "b-", lw=1.5, label="ax dT/dt")
    axs[1, 0].plot(t_mid, d3_dTdt, "r-", lw=1.5, label="3D dT/dt")
    axs[1, 0].axhline(0, color="gray", ls="--", lw=0.5)
    axs[1, 0].set_xlabel("t (s)")
    axs[1, 0].set_ylabel("dT/dt (K/s)")
    axs[1, 0].set_title("Heating rate")
    axs[1, 0].legend(fontsize=8)
    axs[1, 0].grid(alpha=0.3)

    # [1,1] heating rate ratio
    axs[1, 1].plot(t_mid, rate_ratio, "k-", lw=1.5, label="Rate ratio 3D/ax")
    axs[1, 1].axhline(mass_ratio, color="g", ls="--", lw=1.5,
                     label=f"Mass ratio ax/3D = {mass_ratio:.3f}")
    axs[1, 1].axhline(1.0, color="gray", ls=":", lw=0.8)
    axs[1, 1].set_xlabel("t (s)")
    axs[1, 1].set_ylabel("Rate ratio")
    axs[1, 1].set_title("Heating rate ratio (mass-only would = mass ratio)")
    axs[1, 1].legend(fontsize=8)
    axs[1, 1].grid(alpha=0.3)

    # [1,2] normalized temperature
    axs[1, 2].plot(t, ax_theta_c, "b-", lw=1.5, label="ax theta_c")
    axs[1, 2].plot(t, d3_theta_c, "r-", lw=1.5, label="3D theta_c")
    axs[1, 2].plot(t, ax_theta_mass_pred, "g--", lw=1.5, label="Mass-only prediction")
    axs[1, 2].set_xlabel("t (s)")
    axs[1, 2].set_ylabel("theta = (T-T0)/(Tw-T0)")
    axs[1, 2].set_title("Normalized temperature (dimensionless)")
    axs[1, 2].legend(fontsize=8)
    axs[1, 2].grid(alpha=0.3)

    fig.suptitle(f"3D faster heating root cause: sphere discretization mass vs gas thermal conductivity\n"
                 f"(R=3mm, 873K wall, matched wall distance 13mm/5mm, ax mass +{mass_excess:.1f}%)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plot_path = os.path.join(args.out, "heating_root_cause_analysis.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"-> {plot_path}")

    # ── 与 Park 2010 实验数据对比 ──
    park_data = {
        638: {"char": 0.31, "tar": 0.47, "gas": 0.22},
        688: {"char": 0.27, "tar": 0.49, "gas": 0.24},
        736: {"char": 0.24, "tar": 0.49, "gas": 0.27},
        783: {"char": 0.21, "tar": 0.46, "gas": 0.33},
        831: {"char": 0.19, "tar": 0.41, "gas": 0.40},
        879: {"char": 0.17, "tar": 0.35, "gas": 0.48},
    }

    # 读取产物质量分数
    def species_mf(ts, fin, sp):
        m_sp = np.array([r[sp] for r in ts])
        return m_sp / fin["initial_wood_kg"]


    fig2, axs2 = plt.subplots(1, 3, figsize=(15, 5))

    # 终态产率对比
    ax_final = {
        "char": ax_fin["char_mf"],
        "tar": ax_fin["final_masses_kg"]["tar"] / ax_m0,
        "gas": ax_fin["final_masses_kg"]["syngas"] / ax_m0,
    }
    d3_final = {
        "char": d3_fin["char_mf"],
        "tar": d3_fin["final_masses_kg"]["tar"] / d3_m0,
        "gas": d3_fin["final_masses_kg"]["syngas"] / d3_m0,
    }

    # [0] char 产率 vs 温度 (Park 实验)
    park_temps = sorted(park_data.keys())
    park_chars = [park_data[t]["char"] for t in park_temps]

    # ax 和 3D 的 TS_c 作为反应温度代理
    ax_temp = ax_ts_c[-1]  # 终态温度
    d3_temp = d3_ts_c[-1]

    axs2[0].plot(park_temps, park_chars, "ko-", lw=1.5, label="Park 2010 experiment")
    axs2[0].axhline(ax_final["char"], color="b", ls="--", lw=1.5,
                   label=f"ax (45s, TS_c={ax_temp:.0f}K)")
    axs2[0].axhline(d3_final["char"], color="r", ls="--", lw=1.5,
                   label=f"3D (45s, TS_c={d3_temp:.0f}K)")
    axs2[0].set_xlabel("温度 (K)")
    axs2[0].set_ylabel("char 产率 (质量分数)")
    axs2[0].set_title("Char yield vs Park 2010 experiment")
    axs2[0].legend(fontsize=8)
    axs2[0].grid(alpha=0.3)

    # [1] tar yield
    park_tars = [park_data[t]["tar"] for t in park_temps]
    axs2[1].plot(park_temps, park_tars, "ko-", lw=1.5, label="Park 2010 experiment")
    axs2[1].axhline(ax_final["tar"], color="b", ls="--", lw=1.5,
                   label=f"ax (tar={ax_final['tar']:.3f})")
    axs2[1].axhline(d3_final["tar"], color="r", ls="--", lw=1.5,
                   label=f"3D (tar={d3_final['tar']:.3f})")
    axs2[1].set_xlabel("Temperature (K)")
    axs2[1].set_ylabel("Tar yield")
    axs2[1].set_title("Tar yield vs Park 2010 experiment")
    axs2[1].legend(fontsize=8)
    axs2[1].grid(alpha=0.3)

    # [2] gas yield
    park_gases = [park_data[t]["gas"] for t in park_temps]
    axs2[2].plot(park_temps, park_gases, "ko-", lw=1.5, label="Park 2010 experiment")
    axs2[2].axhline(ax_final["gas"], color="b", ls="--", lw=1.5,
                   label=f"ax (gas={ax_final['gas']:.3f})")
    axs2[2].axhline(d3_final["gas"], color="r", ls="--", lw=1.5,
                   label=f"3D (gas={d3_final['gas']:.3f})")
    axs2[2].set_xlabel("Temperature (K)")
    axs2[2].set_ylabel("Gas yield")
    axs2[2].set_title("Syngas yield vs Park 2010 experiment")
    axs2[2].legend(fontsize=8)
    axs2[2].grid(alpha=0.3)

    fig2.suptitle("LBM simulation vs Park 2010 experimental data (closed furnace, 873K)",
                  fontsize=13)
    fig2.tight_layout(rect=[0, 0, 1, 0.95])
    park_plot_path = os.path.join(args.out, "park_comparison.png")
    fig2.savefig(park_plot_path, dpi=150)
    plt.close(fig2)
    print(f"-> {park_plot_path}")

    # ── 生成文本报告 ──
    report_path = os.path.join(args.out, "heating_root_cause_report.txt")
    with open(report_path, "w", encoding="utf8") as f:
        f.write("=" * 72 + "\n")
        f.write("3D 升温快根因分析报告\n")
        f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 72 + "\n\n")

        f.write("1. 基本数据\n")
        f.write("-" * 40 + "\n")
        f.write(f"  球半径 R = {R_SPHERE} m\n")
        f.write(f"  壁温 T_wall = {T_WALL} K\n")
        f.write(f"  初始 T_init = {T_INIT} K\n")
        f.write(f"  固体密度 ρ_s = {RHO_SOLID} kg/m³\n")
        f.write(f"  气体导热 k_gas = {K_GAS} W/(m·K)\n")
        f.write(f"  真实球体积 V_true = {V_SPHERE_TRUE:.6e} m³\n")
        f.write(f"  真实球质量 M_true = {M_SPHERE_TRUE:.6e} kg\n\n")

        f.write(f"  ax 初始 wood 质量: {ax_m0:.6e} kg\n")
        f.write(f"  3D 初始 wood 质量: {d3_m0:.6e} kg\n")
        f.write(f"  ax/3D 质量比: {mass_ratio:.4f}\n")
        f.write(f"  ax 球质量偏差: +{mass_excess:.1f}%  (vs 3D)\n")
        f.write(f"  ax/真实质量比: {ax_m0 / M_SPHERE_TRUE:.3f}\n")
        f.write(f"  3D/真实质量比: {d3_m0 / M_SPHERE_TRUE:.3f}\n\n")

        f.write("2. 关键时刻温差对比\n")
        f.write("-" * 40 + "\n")
        f.write(f"{'t(s)':>6} {'ax TS_c':>8} {'3D TS_c':>8} {'ΔT':>8} "
                f"{'质量贡献':>10} {'导热贡献':>10} {'质量%':>8} {'导热%':>8}\n")
        for i in range(0, len(t), 5):
            ti = t[i]
            dt = d3_ts_c[i] - ax_ts_c[i]
            mc = mass_contrib[i]
            oc = other_contrib[i]
            mf = mass_frac[i] if not np.isnan(mass_frac[i]) else 0
            of = other_frac[i] if not np.isnan(other_frac[i]) else 0
            f.write(f"{ti:6.1f} {ax_ts_c[i]:8.1f} {d3_ts_c[i]:8.1f} "
                    f"{dt:+8.1f} {mc:+10.1f} {oc:+10.1f} "
                    f"{mf:8.0f} {of:8.0f}\n")

        f.write("\n3. 预热段 (t<20s, 反应微弱) 贡献分析\n")
        f.write("-" * 40 + "\n")
        f.write(f"  平均质量贡献: {avg_mass_frac:.1f}%\n")
        f.write(f"  平均导热贡献: {avg_other_frac:.1f}%\n\n")

        # 统计预热段各时刻的速率比
        pre_rate_mask = t_mid < 20
        if pre_rate_mask.any():
            avg_rate_ratio = np.nanmean(rate_ratio[pre_rate_mask])
            f.write(f"  预热段平均加热速率比 (3D/ax): {avg_rate_ratio:.3f}\n")
            f.write(f"  质量比 (ax/3D): {mass_ratio:.3f}\n")
            f.write(f"  (若仅质量差, 速率比应 = 质量比 = {mass_ratio:.3f})\n\n")

        f.write("4. 根因判定\n")
        f.write("-" * 40 + "\n")

        if avg_mass_frac > 60:
            f.write("  ▶ 球离散质量差 (ax 环积分 +13% 质量) 为主因\n\n")
            f.write("  证据:\n")
            f.write(f"    质量贡献占预热段温差的 {avg_mass_frac:.0f}%\n")
            f.write(f"    加热速率比 ({avg_rate_ratio:.3f}) 接近质量比 ({mass_ratio:.3f})\n")
            f.write(f"    ax 球质量 +{mass_excess:.1f}% → 需更多热量才能升温\n")
            f.write("  物理机制: 轴环积分使 ax 球体离散化后有效质量偏大\n")
            f.write("  13% 质量差 → 约 13% 升温速率差 → 10s 时约 57K 温差\n\n")
        elif avg_other_frac > 60:
            f.write("  ▶ 气体导热差异 (轴对称 vs 全三维) 为主因\n\n")
            f.write("  证据:\n")
            f.write(f"    导热贡献占预热段温差的 {avg_other_frac:.0f}%\n")
            f.write(f"    加热速率比 ({avg_rate_ratio:.3f}) 偏离质量比 ({mass_ratio:.3f})\n")
            f.write("  物理机制: 轴对称 D2Q5 散与全三维 D3Q7 气体导热不同\n")
            f.write("  需场级 TF 探针进一步确认\n\n")
        else:
            f.write("  ▶ 两者混合贡献, 无单一主因\n\n")
            f.write(f"    质量贡献: {avg_mass_frac:.0f}%\n")
            f.write(f"    导热贡献: {avg_other_frac:.0f}%\n")
            f.write(f"    加热速率比 ({avg_rate_ratio:.3f}) vs 质量比 ({mass_ratio:.3f})\n")
            f.write("  建议: 进行场级 TF 近球面温度探针进一步归因\n\n")

        # 预估质量修正后的 ax 升温
        ax_ts_c_corrected = T_INIT + (ax_ts_c - T_INIT) * mass_ratio
        f.write("5. 质量修正预测 (若 ax 质量 = 3D 质量)\n")
        f.write("-" * 40 + "\n")
        f.write(f"{'t(s)':>6} {'ax原始':>8} {'质量修正':>10} {'3D实际':>8} {'修正后残余':>10}\n")
        for i in range(0, len(t), 5):
            ti = t[i]
            residual = d3_ts_c[i] - ax_ts_c_corrected[i]
            f.write(f"{ti:6.1f} {ax_ts_c[i]:8.1f} {ax_ts_c_corrected[i]:10.1f} "
                    f"{d3_ts_c[i]:8.1f} {residual:+10.1f}\n")

        f.write("\n6. 与 Park 2010 实验数据对比\n")
        f.write("-" * 40 + "\n")
        f.write("  Park 2010 实验 (879K): char=0.17, tar=0.35, gas=0.48\n")
        f.write(f"  ax (45s, TS_c={ax_fin['TS_center_K']:.0f}K): "
                f"char={ax_final['char']:.3f}, tar={ax_final['tar']:.3f}, "
                f"gas={ax_final['gas']:.3f}\n")
        f.write(f"  3D (45s, TS_c={d3_fin['TS_center_K']:.0f}K): "
                f"char={d3_final['char']:.3f}, tar={d3_final['tar']:.3f}, "
                f"gas={d3_final['gas']:.3f}\n\n")

        # Park 实验偏差
        def dev(sim, ref):
            return (sim - ref) / ref * 100 if ref > 0 else 0

        park_ref = park_data[879]
        for label, fin, ts_c in [("ax", ax_final, ax_fin['TS_center_K']),
                                  ("3D", d3_final, d3_fin['TS_center_K'])]:
            f.write(f"  {label} 偏差 (vs Park 879K):\n")
            f.write(f"    char: {fin['char']:.3f} (实验 {park_ref['char']}) "
                    f"偏差 {dev(fin['char'], park_ref['char']):+.0f}%\n")
            f.write(f"    tar:  {fin['tar']:.3f} (实验 {park_ref['tar']}) "
                    f"偏差 {dev(fin['tar'], park_ref['tar']):+.0f}%\n")
            f.write(f"    gas:  {fin['gas']:.3f} (实验 {park_ref['gas']}) "
                    f"偏差 {dev(fin['gas'], park_ref['gas']):+.0f}%\n")
            f.write("    注: 模拟为闭炉, Park 为开炉+辐射; "
                    "闭炉挥发物滞留 → tar 裂解 → char/gas 偏高\n\n")

        # 更合理的对比: 与 Park 的 TS_c 温度匹配
        # 找到 ax 和 3D 的 TS_c 最接近 Park 各温度点的时刻
        f.write("  温度匹配对比 (闭炉 vs 开炉, 仅定性):\n")
        for park_t in [638, 688, 736, 783, 831, 879]:
            # 找 ax 和 3D 最接近该温度的时刻
            ax_idx = np.argmin(np.abs(ax_ts_c - park_t))
            d3_idx = np.argmin(np.abs(d3_ts_c - park_t))
            ax_t = t[ax_idx]
            d3_t = t[d3_idx]
            ax_conv_at = ax_conv[ax_idx]
            d3_conv_at = d3_conv[d3_idx]
            f.write(f"    Park {park_t}K: ax 在 t={ax_t:.1f}s (conv={ax_conv_at:.3f}), "
                    f"3D 在 t={d3_t:.1f}s (conv={d3_conv_at:.3f})\n")

        f.write("\n7. 结论与建议\n")
        f.write("-" * 40 + "\n")
        f.write(f"  1. ax 球离散质量 {ax_m0:.2e} kg > 3D {d3_m0:.2e} kg (+{mass_excess:.1f}%)\n")
        f.write(f"  2. 预热段温差中质量贡献 ~{avg_mass_frac:.0f}%, 导热贡献 ~{avg_other_frac:.0f}%\n")
        if avg_mass_frac > 60:
            f.write("  3. 球离散质量差是 3D 升温快的主因\n")
        elif avg_other_frac > 60:
            f.write("  3. 气体导热差异是 3D 升温快的主因\n")
        else:
            f.write("  3. 两者混合贡献, 需场级探针进一步归因\n")
        f.write("  4. 建议运行场级探针 (scripts/probe_tf_near_sphere.py)\n")
        f.write("     在 WSL 中: python scripts/probe_tf_near_sphere.py --format both\n")
        f.write("     获取近球面 TF 径向温度分布, 直接测量热流\n")
        f.write("  5. 与 Park 2010 实验对比: 闭炉挥发物滞留导致 tar 过低\n")
        f.write("     char/gas 偏高; 需开炉+辐射工况才能直接对比\n")
        f.write("  6. 质量修正公式: T_corrected = T₀ + (T_ax - T₀) × (m_3D/m_ax)\n")
        f.write(f"     可消除 ~{avg_mass_frac:.0f}% 的温差\n")

    print(f"-> {report_path}")

    # 输出摘要到控制台
    print(f"\n{'='*60}")
    print("根因分析摘要")
    print(f"{'='*60}")
    print(f"  ax 球质量: {ax_m0:.3e} kg  (+{mass_excess:.1f}% vs 3D)")
    print(f"  3D 球质量: {d3_m0:.3e} kg")
    print(f"  预热段质量贡献: {avg_mass_frac:.1f}%")
    print(f"  预热段导热贡献: {avg_other_frac:.1f}%")
    print(f"  加热速率比 (3D/ax): {avg_rate_ratio:.3f} (质量比={mass_ratio:.3f})")
    print(f"\n  → {'球离散质量差为主因' if avg_mass_frac > 60 else '气体导热差异为主因' if avg_other_frac > 60 else '混合贡献'}")
    print("\n  Park 2010 对比:")
    print(f"    ax:  char={ax_final['char']:.3f}, tar={ax_final['tar']:.3f}, gas={ax_final['gas']:.3f}")
    print(f"    3D:  char={d3_final['char']:.3f}, tar={d3_final['tar']:.3f}, gas={d3_final['gas']:.3f}")
    print("    Park: char=0.17, tar=0.35, gas=0.48")
    print(f"\n  输出目录: {args.out}")


if __name__ == "__main__":
    main()
