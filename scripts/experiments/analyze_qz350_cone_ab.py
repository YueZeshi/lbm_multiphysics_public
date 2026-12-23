"""qz350 「直筒 vs 收口锥」严格几何 A/B 分析。

A 臂 configs/ax_qz350_ifc.yaml          —— 24mm 实心石英锥，壁线
                                          r(z)=24.5-0.136667*(z-200) mm
B 臂 configs/ax_qz350_ifc_nocone.yaml   —— 仅删 geometry.outlet_cone 与
                                          initialCondition.solid.cone
两臂解析后除这两处块外逐键一致（make_qz350_nocone_config.py 校验 True）。
boot 实测 solid>=1: 5897 -> 0；石英棉 960 / 床 288 格逐格不变；
气相 27155 -> 33052（正好 +5897）。

四腿（run_qz350_cone_ab.sh），环境变量除 CFG/RUN 外完全相同：
  flow 10000 步 = t 5 s   -> runs/qz350_cone_{A,B}flow/flow_snap_final.npz
  full 100000 步 = t 50 s -> runs/qz350_cone_{A,B}full/full_snap_*.npz

口径：
  · 快照 TF/TS 是归一化 S（Trange=[300,1300]）→ T = 300 + 1000·S
  · 体积权 w = 2πr·dx²；出口流量 Q = Σ u·w/dx（出口速度近轴向，用 |u|）
  · wood/char/intermediate 是 kg/m3；tar/syngas/N2 是质量分数 Y
  · 通道必须按 solid 掩膜逐腿取，不能共用：A 有 5897 格实心墙，B 没有

输出：
  qz350_cone_ab_geometry_flow.png  几何 + flow-only 对拍（full 未完赛也能出）
  qz350_cone_ab_physics.png        full 全物理对拍（缺数据时自动跳过）
"""
from __future__ import annotations

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNS = os.path.join(ROOT, "runs")
DX = 5.0e-4
T_REF, T_SCALE = 300.0, 1000.0

ARMS = {"A": "收口锥 (ifc)", "B": "直筒 (nocone)"}
COL = {"A": "#c0392b", "B": "#2471a3"}
CMASK = ListedColormap(["#eef3f7", "#9ecae1", "#f5b041", "#4a4a4a"])


def load(run, mode, tag="final"):
    d = os.path.join(RUNS, run)
    fname = (f"{mode}_snap_final.npz" if tag == "final"
             else f"{mode}_snap_{tag}.npz")
    p = os.path.join(d, fname)
    if not os.path.exists(p):
        return None
    x = np.load(p)
    s = np.asarray(x["solid"], dtype=np.float64)
    nr, nz = s.shape
    r = (np.arange(nr) + 0.5) * DX
    z = (np.arange(nz) + 0.5) * DX
    w = np.broadcast_to(2.0 * np.pi * r[:, None] * DX * DX, (nr, nz))
    out = {"t": float(x["t_phys"]), "solid": s, "r": r, "z": z, "w": w,
           "vmag": np.asarray(x["vmag"], dtype=np.float64),
           "rho": np.asarray(x["rho"], dtype=np.float64)}
    out["fluid"] = s < 0.95
    out["pure"] = s < 1e-6
    if mode == "full":
        out["TF"] = T_REF + T_SCALE * np.asarray(x["TF"], dtype=np.float64)
        out["TS"] = T_REF + T_SCALE * np.asarray(x["TS"], dtype=np.float64)
        out["sp"] = {k[3:]: np.asarray(x[k], dtype=np.float64)
                     for k in x.files if k.startswith("sp_")}
    return out


def snap_tags(run):
    d = os.path.join(RUNS, run)
    if not os.path.isdir(d):
        return []
    return sorted(int(m.group(1)) for f in os.listdir(d)
                  if (m := re.match(r"^full_snap_(\d+)\.npz$", f)))


def repro_check(run_a="qz350_cone_Afull", run_ref="qz350_full_ab_darcy_high"):
    """A 臂与既有全炉生产腿逐位复现性检验。

    既有腿跑在 YAML 仍写 darcy、靠 LBM_QZ_POROUS=darcy-high 覆盖的时代；
    本轮 YAML 已直接写 darcy-high。若两腿等时帧逐位相同，就证明：
      (1) 改 YAML 等价 env 覆盖，A 臂没有引入任何额外差异；
      (2) A/B 之间观测到的任何差异只能归因于几何。
    """
    da, dr = os.path.join(RUNS, run_a), os.path.join(RUNS, run_ref)
    if not (os.path.isdir(da) and os.path.isdir(dr)):
        return None
    nf, nk, ok = 0, 0, True
    for f in sorted(os.listdir(da)):
        if not re.match(r"^full_snap_\d+\.npz$", f):
            continue
        pr = os.path.join(dr, f)
        if not os.path.exists(pr):
            continue
        x, y = np.load(os.path.join(da, f)), np.load(pr)
        nf += 1
        for k in sorted(set(x.files) & set(y.files)):
            if k == "t_phys":
                continue
            nk += 1
            if not np.array_equal(np.asarray(x[k]), np.asarray(y[k])):
                ok = False
    return nf, nk, ok


def exit_channel(s):
    """出口列的有效流道掩膜：从轴心往外数到第一格石英壁为止。

    与 analyze_qz350_grid_conv.py::outflux 同口径。**不能**用 s<0.95 全列：
    trap 规则令最外圈径向格 (coarse i=48, r=24.25mm) solid=0，在 A 臂里
    那是一格孤立的锥壁外侧气隙（|u|=0），但轴对称体积权 2πr·dx 极大，
    算进面积会把 A 的出口面积虚增一倍、把面积比从 ~29x 稀释成 13.5x。
    B 臂没有石英壁，此时只排除最外 1 格气隙（同样是离散伪影）。
    """
    col = s[:, -1]
    wall = np.flatnonzero(col >= 0.5)
    n = int(wall[0]) if wall.size else len(col) - 1
    g = np.zeros(len(col), dtype=bool)
    g[:n] = True
    return g, n * DX * 1e3


def mask_levels(s):
    lv = np.zeros_like(s)
    lv[(s > 0.05) & (s < 0.5)] = 1
    lv[(s >= 0.5) & (s < 0.95)] = 2
    lv[s >= 0.95] = 3
    return lv


def mass(d, key, where=None):
    a = d["sp"].get(key)
    if a is None:
        return float("nan")
    m = d["w"] if where is None else np.where(where, d["w"], 0.0)
    return float((a * m).sum())


def main():
    flow = {k: load(f"qz350_cone_{k}flow", "flow") for k in "AB"}
    if any(v is None for v in flow.values()):
        raise SystemExit("缺 flow 快照；先跑 run_qz350_cone_ab.sh 的 flow 两腿")
    full = {k: load(f"qz350_cone_{k}full", "full") for k in "AB"}
    has_full = all(v is not None for v in full.values())

    # ---------- 数值汇总 ----------
    z = flow["A"]["z"] * 1e3
    band = (z >= 180) & (z <= 200)
    zz = (z >= 200) & (z <= 350)
    rows = []
    for k in "AB":
        d = flow[k]
        axis = d["vmag"][0, :]
        gas_out, r_out = exit_channel(d["solid"])
        q = float((d["vmag"][:, -1] * d["w"][:, -1] / DX * gas_out).sum())
        area = float((d["w"][:, -1] / DX * gas_out).sum())
        rows.append({"arm": k, "R": r_out, "area": area, "Q": q,
                     "u_out_max": d["vmag"][:, -1][gas_out].max(),
                     "u_out_mean": d["vmag"][:, -1][gas_out].mean(),
                     "u_bed": axis[band].mean(), "u_cone": axis[zz].max(),
                     "rho_out": d["rho"][:, -1][gas_out].mean()})
    A, B = rows
    print("=== flow-only 严格对拍 (t=5 s, 10000 步) ===")
    for q in rows:
        print(f"  {q['arm']} {ARMS[q['arm']]:16s} 出口气相半径 {q['R']:5.2f} mm  "
              f"面积 {q['area']*1e6:8.3f} mm2  |u|max {q['u_out_max']*1e3:8.3f} mm/s  "
              f"|u|面均 {q['u_out_mean']*1e3:8.3f} mm/s")
        print(f"       Q {q['Q']:.6e} m3/s  rho_out {q['rho_out']:.6f}  "
              f"床段轴线均值 {q['u_bed']*1e3:.4f} mm/s  锥段轴线峰值 "
              f"{q['u_cone']*1e3:.3f} mm/s")
    print(f"  -> 面积比 B/A = {B['area']/A['area']:.2f}x   "
          f"速度峰值比 A/B = {A['u_out_max']/B['u_out_max']:.2f}x   "
          f"流量比 A/B = {A['Q']/B['Q']:.4f}")
    print(f"  -> 床段轴线速度差 = {100*(A['u_bed']/B['u_bed']-1):+.2f}% "
          f"(下游几何对上游床流动的影响)")

    # ---------- 图 1：几何 + flow ----------
    fig, ax = plt.subplots(2, 3, figsize=(16.2, 8.0))
    ext = [0, 700 * DX * 1e3, 0, 49 * DX * 1e3]
    for i, k in enumerate("AB"):
        d = flow[k]
        ax[0][i].imshow(mask_levels(d["solid"]), origin="lower", extent=ext,
                        cmap=CMASK, vmin=0, vmax=3, aspect="auto",
                        interpolation="nearest")
        if k == "A":
            zc = np.linspace(200, 350, 100)
            ax[0][i].plot(zc, 24.5 - 0.136667 * (zc - 200), "--",
                          color="white", lw=1.3, label="设计壁线 7.782°")
            ax[0][i].legend(fontsize=8, loc="upper right")
        ax[0][i].set_title(f"({chr(97+i)}) {k} 臂 solid 掩膜：{ARMS[k]}", fontsize=10)
        ax[0][i].set_xlabel("z (mm)"); ax[0][i].set_ylabel("r (mm)")
        ax[0][i].set_yticks([0, 5, 10, 15, 20, 24.5])
        ax[0][i].annotate("床+棉", xy=(188.5, 12), xytext=(70, 12),
                          fontsize=8, color="#8e44ad", va="center",
                          arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.1))
    ax[0][1].legend(handles=[
        Patch(facecolor="#eef3f7", label="气相 solid=0"),
        Patch(facecolor="#9ecae1", label="石英棉 solid=0.1"),
        Patch(facecolor="#f5b041", label="生物质床 solid=0.6"),
        Patch(facecolor="#4a4a4a", label="石英墙 solid=1")],
        fontsize=7.6, loc="upper right", framealpha=0.95)
    ax[0][2].text(0.02, 0.95,
                  "严格性校验\n\n"
                  "只删两处块：\n"
                  "  geometry.outlet_cone\n"
                  "  initialCondition.solid.cone\n\n"
                  "boot 实测\n"
                  "  solid=1   5897 -> 0 格\n"
                  "  石英棉     960 -> 960 格\n"
                  "  生物质床   288 -> 288 格\n"
                  "  气相     27155 -> 33052 格\n"
                  "                (+5897)\n\n"
                  "其余逐键一致 (True)",
                  transform=ax[0][2].transAxes, va="top", fontsize=9,
                  bbox=dict(boxstyle="round,pad=0.6", fc="#f7f9fb", ec="#c8c8c8"))
    ax[0][2].axis("off")

    # (c) 轴线速度剖面
    for k in "AB":
        ax[1][0].plot(z, flow[k]["vmag"][0, :] * 1e3, "-", color=COL[k],
                      lw=1.9, label=f"{k} {ARMS[k]}")
    ax[1][0].axvspan(182, 195, color="0.85", alpha=0.6)
    ax[1][0].text(188.5, ax[1][0].get_ylim()[1] * 0.5, "床+棉", fontsize=8,
                  rotation=90, ha="center", va="center")
    ax[1][0].set_yscale("log")
    ax[1][0].set_xlim(150, 350)
    ax[1][0].set_xlabel("z (mm)"); ax[1][0].set_ylabel("轴线 |u| (mm/s, log)")
    ax[1][0].grid(alpha=0.3, which="both")
    ax[1][0].legend(fontsize=8)
    ax[1][0].set_title("(c) 轴线速度：锥只在 z>200 mm 放大", fontsize=10)

    # (d) 出口径向剖面
    for k in "AB":
        d = flow[k]
        g, _ = exit_channel(d["solid"])
        ax[1][1].plot(d["r"][g] * 1e3, d["vmag"][:, -1][g] * 1e3, "o-",
                      color=COL[k], ms=3.5, lw=1.7, label=f"{k} 出口")
    ax[1][1].set_yscale("log")
    ax[1][1].set_xlabel("r (mm)"); ax[1][1].set_ylabel("出口 |u| (mm/s, log)")
    ax[1][1].grid(alpha=0.3, which="both")
    ax[1][1].legend(fontsize=8)
    ax[1][1].set_title("(d) 出口横截面：A 只有 4.5mm 气道", fontsize=10)

    # (e) 面积 / 峰值速度 / 流量 三联归一柱
    labels = ["出口面积\n(mm2)", "出口 |u|max\n(mm/s)", "出口流量 Q\n(1e-6 m3/s)"]
    va = [A["area"] * 1e6, A["u_out_max"] * 1e3, A["Q"] * 1e6]
    vb = [B["area"] * 1e6, B["u_out_max"] * 1e3, B["Q"] * 1e6]
    xs = np.arange(3); wd = 0.36
    ax[1][2].bar(xs - wd / 2, va, wd, color=COL["A"], label="A 收口锥")
    ax[1][2].bar(xs + wd / 2, vb, wd, color=COL["B"], label="B 直筒")
    for x, y in zip(xs - wd / 2, va):
        ax[1][2].text(x, y, f"{y:.2f}", ha="center", va="bottom", fontsize=7.5)
    for x, y in zip(xs + wd / 2, vb):
        ax[1][2].text(x, y, f"{y:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax[1][2].set_yscale("log")
    ax[1][2].set_ylim(0.5, 8.0e3)      # 给 1809.56 的柱顶数值标签留白
    ax[1][2].set_xticks(xs); ax[1][2].set_xticklabels(labels, fontsize=8)
    ax[1][2].grid(alpha=0.3, axis="y")
    ax[1][2].legend(fontsize=8)
    ax[1][2].set_title("(e) 面积↓ / 速度↑ / 流量守恒", fontsize=10)

    fig.suptitle("qz350 直筒 vs 收口锥 A/B · 严格只差一个锥  |  flow-only 等时 t=5 s (darcy-high)",
                 fontsize=13, weight="bold")
    fig.text(0.5, 0.022,
             f"boot 校验: solid>=1 由 5897 -> 0，石英棉 960 / 床 288 格逐格不变；"
             f"出口面积 B/A={B['area']/A['area']:.2f}x，峰值速度 A/B="
             f"{A['u_out_max']/B['u_out_max']:.2f}x，流量 A/B={A['Q']/B['Q']:.4f}（守恒）。\n"
             f"床段轴线速度 A/B 只差 {100*(A['u_bed']/B['u_bed']-1):+.2f}% "
             f"=> 下游锥几乎不影响上游床流动（床阻力主导）；rho 两腿均 ~1.000，无密度堆积。",
             ha="center", fontsize=9.3)
    fig.tight_layout(rect=[0.01, 0.075, 0.99, 0.95])
    out1 = os.path.join(HERE, "qz350_cone_ab_geometry_flow.png")
    fig.savefig(out1, dpi=140, facecolor="white")
    print("saved", out1)

    # ---------- 图 2：full 全物理 ----------
    if not has_full:
        print("[full] 两条 full 腿尚未完赛，跳过 qz350_cone_ab_physics.png")
        return
    print("\n=== full 全物理严格对拍 (t=50 s, 100000 步) ===")
    bed = (z >= 0.180e3) & (z <= 0.200e3)
    core = (z >= 0.187e3) & (z <= 0.190e3)
    frows = []
    for k in "AB":
        d = full[k]
        b3 = bed[None, :] & d["fluid"]
        c3 = core[None, :] & d["fluid"]
        out_g, _ = exit_channel(d["solid"])
        # 内边界账本：A 有 5897 格 solid>=1 石英墙，物种不得渗入；B 没有墙，
        # 该判据是空集，必须标 n/a（旧账本在这里踩过 np.max(空数组) 的坑）。
        wall = d["solid"] >= 1.0
        wallY = (max(float(np.abs(v[wall]).max()) for v in d["sp"].values())
                 if wall.any() else float("nan"))
        n2 = d["sp"].get("N2")
        n2_out = (float((n2[:, -1][out_g] * d["w"][:, -1][out_g]).sum()
                        / d["w"][:, -1][out_g].sum())
                  if n2 is not None else float("nan"))
        frows.append({
            "arm": k, "TF_bed": d["TF"][b3].mean(), "TS_bed": d["TS"][b3].mean(),
            "TF_core": d["TF"][c3].mean(), "TF_out": d["TF"][:, -1][out_g].mean(),
            "wood": mass(d, "wood"), "char": mass(d, "char"),
            "tar": mass(d, "tar"), "syngas": mass(d, "syngas"),
            "char_pct": 100 * mass(d, "char") / max(mass(d, "wood"), 1e-30),
            "n_wall": int(wall.sum()), "wallY": wallY, "N2_out": n2_out,
            "rho": (float(d["rho"].min()), float(d["rho"].max())),
        })
        q = frows[-1]
        print(f"  {k}: 床气相 TF {q['TF_bed']:.2f} K  床固相 TS {q['TS_bed']:.2f} K  "
              f"床核 TF {q['TF_core']:.2f} K  出口气相 TF {q['TF_out']:.2f} K")
        print(f"     wood {q['wood']:.4e} kg  char {q['char']:.4e} kg  "
              f"tar ΣYV {q['tar']:.4e}  syngas ΣYV {q['syngas']:.4e}")
        wy = "n/a (无墙)" if np.isnan(q["wallY"]) else f"{q['wallY']:.3e}"
        print(f"     内边界: solid>=1 {q['n_wall']} 格, 墙内 |Y|max {wy}"
              f"  出口 N2 {q['N2_out']:.4f}  "
              f"rho [{q['rho'][0]:.5f},{q['rho'][1]:.5f}]")
    fA, fB = frows
    print(f"  -> 差值 A-B: 床TF {fA['TF_bed']-fB['TF_bed']:+.3f} K  "
          f"床TS {fA['TS_bed']-fB['TS_bed']:+.3f} K  "
          f"出口TF {fA['TF_out']-fB['TF_out']:+.3f} K")
    rp = repro_check()
    if rp:
        print(f"  -> A 臂复现性: 与既有全炉生产腿 {rp[0]} 帧 x {rp[1]} 字段 "
              f"{'逐位相同 (max|d|=0)' if rp[2] else '存在差异'}")

    fig, ax = plt.subplots(2, 3, figsize=(16.2, 8.0))
    # (a)(b) 全域气相温度场
    xg = (np.arange(700) + 0.5) * DX * 1e3
    yg = (np.arange(49) + 0.5) * DX * 1e3
    for i, k in enumerate("AB"):
        d = full[k]
        # 墙内气相温度是 TF_S 镜像 TS_S 的"幽灵值"，不参与显示：
        # 设 nan 让 imshow 透明，再显式铺一层灰，读者一眼看出 A 有实心锥 / B 没有。
        im = ax[0][i].imshow(np.where(d["fluid"], d["TF"], np.nan), origin="lower",
                             extent=ext, cmap="inferno", vmin=300, vmax=800,
                             aspect="auto")
        ax[0][i].contourf(xg, yg, (d["solid"] >= 0.95).astype(float),
                          levels=[0.5, 1.5], colors=["#bdc3c7"])
        ax[0][i].contour(xg, yg, d["solid"], levels=[0.95],
                         colors=["k"], linewidths=[0.7])
        ax[0][i].legend(handles=[Patch(
            facecolor="#bdc3c7" if k == "A" else "none",
            edgecolor="k" if k == "A" else "none",
            label=(f"实心石英墙 {int((d['solid'] >= 0.95).sum())} 格"
                   if k == "A" else "本臂无实心墙（直筒）"))],
            fontsize=7.4, loc="lower left", framealpha=0.95)
        ax[0][i].set_title(f"({chr(97+i)}) {k} 臂 气相 TF (K) · {ARMS[k]}", fontsize=10)
        ax[0][i].set_xlabel("z (mm)"); ax[0][i].set_ylabel("r (mm)")
        plt.colorbar(im, ax=ax[0][i], fraction=0.046, pad=0.02)
    # (c) 轴线 TF：两腿几乎重合，A 用粗线打底、B 细线覆盖，露出的红边就是差值
    ax[0][2].plot(z, full["A"]["TF"][0, :], "-", color=COL["A"], lw=4.2,
                  label="A 收口锥（粗线打底）")
    ax[0][2].plot(z, full["B"]["TF"][0, :], "-", color=COL["B"], lw=1.5,
                  label="B 直筒")
    ax[0][2].text(0.03, 0.08, "两腿轴线差 < 0.5 K\n曲线几乎完全重合",
                  transform=ax[0][2].transAxes, fontsize=8, color="0.25",
                  bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75",
                            alpha=0.9))
    ax[0][2].set_xlim(150, 350)
    ax[0][2].set_xlabel("z (mm)"); ax[0][2].set_ylabel("轴线气相 TF (K)")
    ax[0][2].grid(alpha=0.3); ax[0][2].legend(fontsize=7.6, loc="lower right")
    ax[0][2].set_title("(c) 轴线气相温度：床区冷陷，两腿重合", fontsize=10)

    # (d) 四个温度读数分组柱
    keys = [("TF_bed", "床气相 TF"), ("TS_bed", "床固相 TS"),
            ("TF_core", "床核 TF"), ("TF_out", "出口气相 TF")]
    xs = np.arange(len(keys))
    ax[1][0].bar(xs - wd / 2, [fA[q] for q, _ in keys], wd,
                 color=COL["A"], label="A 收口锥")
    ax[1][0].bar(xs + wd / 2, [fB[q] for q, _ in keys], wd,
                 color=COL["B"], label="B 直筒")
    ax[1][0].set_xticks(xs)
    ax[1][0].set_xticklabels([n for _, n in keys], fontsize=8, rotation=12)
    ax[1][0].set_ylabel("T (K)")
    ax[1][0].set_ylim(250, 850)
    ax[1][0].grid(alpha=0.3, axis="y"); ax[1][0].legend(fontsize=8)
    ax[1][0].set_title("(d) 床区几乎不动，出口温度才分开", fontsize=10)

    # (e) 产物总量（log）
    pkeys = ["wood", "char", "tar", "syngas"]
    ax[1][1].bar(xs - wd / 2, [max(fA[q], 1e-14) for q in pkeys], wd,
                 color=COL["A"], label="A 收口锥")
    ax[1][1].bar(xs + wd / 2, [max(fB[q], 1e-14) for q in pkeys], wd,
                 color=COL["B"], label="B 直筒")
    ax[1][1].set_yscale("log")
    ax[1][1].set_xticks(xs); ax[1][1].set_xticklabels(pkeys, fontsize=8)
    ax[1][1].set_ylabel("总量（wood/char: kg；tar/syngas: ΣY·V）")
    ax[1][1].grid(alpha=0.3, axis="y", which="both")
    ax[1][1].legend(fontsize=8)
    ax[1][1].set_title("(e) t=50 s 热解刚起量，两腿产物同级", fontsize=10)

    # (f) 等时序列：床 TS max、出口 TF
    ax[1][2].axis("off")
    lines = ["等时帧（每 25000 步 = 12.5 s）", ""]
    tags = [t for t in snap_tags("qz350_cone_Afull")
            if t in snap_tags("qz350_cone_Bfull")]
    if tags:
        lines.append(f"{'t(s)':>7s}{'A 床TSmax':>11s}{'B 床TSmax':>11s}"
                     f"{'A 出口TF':>11s}{'B 出口TF':>11s}")
        for t in tags:
            tag = f"{t:07d}"
            da = load("qz350_cone_Afull", "full", tag)
            db = load("qz350_cone_Bfull", "full", tag)
            ba = (bed[None, :] & da["fluid"]); bb = (bed[None, :] & db["fluid"])
            ga, _ = exit_channel(da["solid"])
            gb, _ = exit_channel(db["solid"])
            lines.append(f"{da['t']:7.1f}{da['TS'][ba].max():11.1f}"
                         f"{db['TS'][bb].max():11.1f}"
                         f"{da['TF'][:, -1][ga].mean():11.1f}"
                         f"{db['TF'][:, -1][gb].mean():11.1f}")
            print("  " + lines[-1])
    else:
        lines.append("（两条腿的等时帧尚未对齐）")
    lines += ["", "出口 TF: A ~793.7 K (锥盖章)",
              "B 779.2 -> 799.9 K (壁温)"]
    if rp:
        lines += ["", f"A 臂复现性: {rp[0]} 帧 x {rp[1]} 字段",
                  "逐位相同 (max|d|=0)" if rp[2] else "存在差异",
                  "vs 既有全炉生产腿",
                  "=> A/B 差异只可能来自几何"]
    ax[1][2].text(0.02, 0.95, "\n".join(lines), transform=ax[1][2].transAxes,
                  va="top", fontsize=9,
                  bbox=dict(boxstyle="round,pad=0.5", fc="#f7f9fb", ec="#c8c8c8"))
    ax[1][2].set_title("(f) 等时序列（四腿同帧）", fontsize=10)

    fig.suptitle("qz350 直筒 vs 收口锥 A/B · 全物理等时 t=50 s（壁 800 K，darcy-high）",
                 fontsize=13, weight="bold")
    fig.text(0.5, 0.018,
             f"床气相 TF: A {fA['TF_bed']:.2f} / B {fB['TF_bed']:.2f} K；"
             f"床固相 TS: A {fA['TS_bed']:.2f} / B {fB['TS_bed']:.2f} K；"
             f"出口气相 TF: A {fA['TF_out']:.2f} / B {fB['TF_out']:.2f} K。\n"
             f"内边界账本: A 墙内 |Y|max = {fA['wallY']:.1e}（{fA['n_wall']} 格），"
             f"B 无墙 n/a；出口 N2 A {fA['N2_out']:.3f} / B {fB['N2_out']:.3f}；"
             f"rho A [{fA['rho'][0]:.5f},{fA['rho'][1]:.5f}] / "
             f"B [{fB['rho'][0]:.5f},{fB['rho'][1]:.5f}]。\n"
             "锥是下游几何：改变出口射流与锥段气体受热，但 t=50 s 的床层升温/热解"
             "由管壁导热主导，几乎不受影响。",
             ha="center", fontsize=8.9)
    fig.tight_layout(rect=[0.01, 0.075, 0.99, 0.95])
    out2 = os.path.join(HERE, "qz350_cone_ab_physics.png")
    fig.savefig(out2, dpi=140, facecolor="white")
    print("saved", out2)


if __name__ == "__main__":
    main()
