"""ax darcy / darcy-high 管道多孔流场验证——剖面 vs Brinkman 闭式 + 网格收敛 + 可视化。

回答的问题（，当前 develop = 314603f7）：
  1. 齐次多孔圆管（axis+wall 径向、轴向周期、体力驱动）内，**当前** ax 的两条
     drag lane 的速度分布是否收敛到 Brinkman 解析解？
       lane `default`    = 代数隐式映射 A_pade(β)=(1−β/2)/(1+β/2)，无 seed 补偿
                          （ 归档口径；dragSeedCompensation 显式 False）
       lane `darcy-high` = dragSeedCompensation ⊕ darcyExactIntegrator（A22 组合道，
                          test_ax_darcy_high.py 同款装配；生产 config 的
                          dragSeedCompensation/wallMassProjection 钉位即此）
  2. 全域 λR∈[0.05,30]（泊絮叶→塞流 + A22 失真带 + default NaN 带）逐点有限性与
     幅值闭合（u = ε·g/β = g/(ν·Dc)）；
  3. 网格收敛序（nr=8/12/16/24，L2 单调下降？）；
  4. 稳态确认（步数加倍剖面不动）。

理论（与 `ax_darcy_range_oracle.brinkman` 同一把尺子）：
    ν(u_rr + u_r/r) − β·u + ε·g = 0,  β = ε·ν·Dc_lu,  u(R)=0
    u(r) = ε·g/β · [1 − I₀(λr)/I₀(λR)],  λ = sqrt(β/ν),  R = nr（halfway 壁距）
  两端渐近：λR→0 泊絮叶 u=εg(R²−r²)/(4ν)；λR→∞ 塞流 u=εg/β。

判据（跑前写死，对齐 oracle P1–P4 与 test_ax_darcy_high.py 已钉读数）：
  V1 有限性：除已知 default@λR=30 NaN（台账 A22）外全部有限；
  V2 幅值：塞流平台 bulk/(εg/β) ∈ [0.98,1.02]（λR≥1）；
  V3 剖面：内部行 L2 < 6%（λR∈{1,3}）；随 nr 单调下降；
  V4 lane 差：λR≤3 时两 lane 剖面 max|Δ|/u_max < 2%（生产窗口内只差微扰）；
  V5 稳态：步数加倍 max|Δprofile|/max|u| < 1e-3。

用法：
    OMP_NUM_THREADS=1 .venv/Scripts/python.exe \\
        scripts/experiments/ax_darcy_pipe_profile_verify.py [--quick] [--fields] \\
        [--fields-nr 32]
输出：
    tests/docs/experiments/data/darcy_pipe_verify_/*.csv + summary.json
    tests/docs/experiments/figs/darcy_pipe_verify_/fig1..5 *.png
    --fields 另出：fields_nr{fields-nr}_{vz,rho}.csv + fig6-11 配对图 + fig12 密度场对比
    --fields 与 --lam-rs 组合：极端档另出 fig16+ 场配套图（default 发散标注）
    --fields-accel g1,g2：同档叠多档边界压差（锯齿归因扫描）
    --dc-ladder Dc1,Dc2,...：阻力梯级（每档 g 按 plug 目标自动抬升）→
        drag_ladder.csv + fig15 四联图（识别 darcy-high 的阻力饱和值与
        δ=1 格红线 Dc*=1/(ε·DX²) 的关系）
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    import os

    os.environ.setdefault(var, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import taichi as ti  # noqa: E402

import ax_darcy_range_oracle as oracle  # noqa: E402

# lane → (drag_seed_compensation, darcy_exact_integrator)；
# wall_mass_projection=None 吃构造缺省（ 标准流程 = ON，两 lane 相同）。
LANES = {
    "default": (False, False),
    "darcy-high": (True, True),
}
LAM_R = (0.05, 0.2, 1.0, 3.0, 10.0, 30.0)
NR = (8, 12, 16, 24)
FIG_DIR = ROOT / "tests" / "docs" / "experiments" / "figs" / "darcy_pipe_verify_2026-10-23"
DATA_DIR = ROOT / "tests" / "docs" / "experiments" / "data" / "darcy_pipe_verify_2026-10-23"


def run_leg(lam_r: float, nr: int, lane: str, steps: int | None = None) -> dict:
    """一条腿：oracle.run_lattice + 全部派生读数。"""
    seed, expint = LANES[lane]
    beta = oracle.beta_for(lam_r, nr)
    darcy = beta / (oracle.EPS * oracle.NU_LU)
    t0 = time.time()
    out = oracle.run_lattice(nr, darcy, steps=steps,
                             drag_seed_compensation=seed,
                             darcy_exact_integrator=expint)
    r, exact = oracle.brinkman(nr, oracle.EPS, oracle.NU_LU, beta, oracle.ACCEL)
    prof = np.asarray(out["profile"], dtype=np.float64)
    interior = slice(1, nr - 2)
    plug = oracle.EPS * oracle.ACCEL / beta  # = g/(nu*Dc)（eps 在 ax 上约掉）
    bulk = float(prof[interior].mean()) if nr > 3 else float(prof.mean())
    rec = {
        "lam_r": lam_r, "nr": nr, "lane": lane,
        "darcy_lu": darcy, "beta": beta, "steps": out["steps"],
        "finite": out["finite"],
        "rho_min": out["rho_min"], "rho_max": out["rho_max"],
        "mass_M": out["rho_mean"],
        "u_axis": float(prof[0]), "u_bulk": bulk,
        "plug": plug,
        "bulk_over_plug": (bulk / plug) if out["finite"] else float("nan"),
        "l2_full": (float(np.linalg.norm(prof - exact) / np.linalg.norm(exact))
                    if out["finite"] else float("nan")),
        "l2_interior": (float(np.linalg.norm(prof[interior] - exact[interior])
                              / np.linalg.norm(exact[interior]))
                        if out["finite"] and nr > 3 else float("nan")),
        "exact_axis": float(exact[0]),
        "axis_over_exact": (float(prof[0] / exact[0]) if out["finite"] else float("nan")),
        "wall_s": time.time() - t0,
    }
    rec["profile"] = prof.tolist()
    rec["exact"] = exact.tolist()
    rec["r"] = r.tolist()
    return rec


def run_leg_fields(lam_r: float, nr: int, lane: str,
                   accel: float | None = None) -> dict:
    """一条腿的 2D 场快照（vz / rho，nr×nz）——流场配对图专用。

    与 run_leg 同夹具、同步数（steps_for）、同装配；区别是不走
    oracle.run_lattice 的聚合返回值（那里只给径向平均剖面），而是直接留
    solver 的宏观场：vz = v_raw[:, :, 1]（轴向速度，LU）、rho（格子密度）。
    z 向为周期边界 + 体力定态 ⇒ 物理上 z 不变，图中的 z 向起伏即数值残差。

    accel：边界压差（体力，LU）。Brinkman 解线性于 g ⇒ 加大 g 只抬升速度
    信噪比（判别「锯齿 = 浮点噪声」vs「drag 离散化伪影」的旋钮），不改变
    物理定态形状。None = oracle.ACCEL（2e-5）。
    """
    seed, expint = LANES[lane]
    g = oracle.ACCEL if accel is None else float(accel)
    beta = oracle.beta_for(lam_r, nr)
    darcy = beta / (oracle.EPS * oracle.NU_LU)
    steps = oracle.steps_for(nr, beta)
    s = oracle._build(nr, darcy, nu=oracle.NU_LU, eps=oracle.EPS,
                      accel=g, nz=oracle.NZ,
                      drag_seed_compensation=seed,
                      darcy_exact_integrator=expint,
                      wall_mass_projection=None)
    for _ in range(steps):
        s.step()
    vz = s.v_raw.to_numpy()[:, :, 1]   # (nr, nz) 轴向宏观速度
    rho = s.rho.to_numpy()             # (nr, nz) 格子密度
    return {"lam_r": lam_r, "nr": nr, "lane": lane, "beta": beta,
            "accel": g, "steps": steps, "vz": vz, "rho": rho,
            "r": np.arange(nr, dtype=np.float64) + 0.5,
            "z": np.arange(oracle.NZ, dtype=np.float64) + 0.5,
            "finite": bool(np.isfinite(vz).all() and np.isfinite(rho).all())}


def steady_state_check(nr: int = 16) -> list[dict]:
    """V5：步数加倍剖面不动（λR=1.0，两 lane）。"""
    rows = []
    for lane in LANES:
        seed, expint = LANES[lane]
        beta = oracle.beta_for(1.0, nr)
        darcy = beta / (oracle.EPS * oracle.NU_LU)
        n1 = oracle.steps_for(nr, beta)
        a = oracle.run_lattice(nr, darcy, steps=n1,
                               drag_seed_compensation=seed,
                               darcy_exact_integrator=expint)["profile"]
        b = oracle.run_lattice(nr, darcy, steps=2 * n1,
                               drag_seed_compensation=seed,
                               darcy_exact_integrator=expint)["profile"]
        d = float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))
        rows.append({"lam_r": 1.0, "nr": nr, "lane": lane,
                     "steps": n1, "double_steps": 2 * n1,
                     "max_rel_drift": d})
        print(f"  [稳态] lane={lane:>10} nr={nr} steps {n1}→{2 * n1}: "
              f"max|Δu|/u_max = {d:.2e}", flush=True)
    return rows


def fit_wall_radius(rec: dict) -> float:
    """泊絮叶极限（λR=0.05）由轴线值反解有效壁半径（格）。"""
    prof = np.asarray(rec["profile"])
    return oracle._fit_wall_radius(np.asarray(rec["r"]), prof,
                                   oracle.EPS, oracle.NU_LU, oracle.ACCEL)


def plot_all(records: list[dict], steady: list[dict], summary: dict) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fp in (ROOT / "font" / "simhei.ttf",):
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
            plt.rcParams["font.family"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    lane_style = {"default": dict(marker="o", ms=3.5, color="#c0392b"),
                  "darcy-high": dict(marker="s", ms=3.5, color="#1f6fb2")}
    lane_label = {"default": "default (algebraic)", "darcy-high": "darcy-high (A22 lane)"}

    def get(lam_r, nr, lane):
        for rec in records:
            if rec["lam_r"] == lam_r and rec["nr"] == nr and rec["lane"] == lane:
                return rec
        return None

    # ---- fig1: nr=16 剖面族（6 λR × 两 lane vs 闭式） -----------------------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=False)
    for ax, lam_r in zip(axes.flat, LAM_R):
        rec_h = get(lam_r, 16, "darcy-high")
        rec_d = get(lam_r, 16, "default")
        r = np.asarray(rec_h["r"])
        ax.plot(r, np.asarray(rec_h["exact"]), "k-", lw=1.4,
                label="Brinkman exact")
        for lane, rec in (("default", rec_d), ("darcy-high", rec_h)):
            if rec is None or not rec["finite"]:
                continue
            st = lane_style[lane]
            ax.plot(r, np.asarray(rec["profile"]), linestyle="none",
                    marker=st["marker"], ms=st["ms"], color=st["color"],
                    label=lane_label[lane])
        ax.axhline(rec_h["plug"], color="gray", ls=":", lw=1.0,
                   label=f"plug = eps*g/beta = {rec_h['plug']:.2e}")
        nan_note = ""
        if rec_d is not None and not rec_d["finite"]:
            nan_note = " [default: NaN]"
        ax.set_title(f"λR = {lam_r:g}  (β = {rec_h['beta']:.2e}){nan_note}",
                     fontsize=10)
        ax.set_xlabel("r (cell centres, dx = 1)")
        ax.set_ylabel("u_z (LU)")
        ax.grid(alpha=0.3)
        if lam_r == LAM_R[0]:
            ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("ax porous pipe: u_z(r) vs cylindrical Brinkman solution  "
                 "(nr = 16, eps = 0.8, nu = 0.2, g = 2e-5, axial-periodic + body force)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = FIG_DIR / "fig1_profiles_nr16.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # ---- fig2: L2(内部行) vs nr 收敛 ---------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for lam_r in LAM_R:
        for lane in LANES:
            xs, ys = [], []
            for nr in NR:
                rec = get(lam_r, nr, lane)
                if rec and rec["finite"] and np.isfinite(rec["l2_interior"]):
                    xs.append(nr)
                    ys.append(100 * rec["l2_interior"])
            if xs:
                st = lane_style[lane]
                ls = "-" if lane == "default" else "--"
                ax.plot(xs, ys, ls, marker=st["marker"], ms=4, color=st["color"],
                        alpha=0.85, label=f"λR={lam_r:g} {lane}")
    ax.set_xlabel("nr (radial cells)")
    ax.set_ylabel("L2 error vs Brinkman, interior rows [%]")
    ax.set_xticks(list(NR))
    ax.set_yscale("log")
    # log 轴默认 mathtext 刻度（10^{-2}）会触发 SimHei 缺 U+2212 字形告警；
    # 用 FuncFormatter 出纯文本刻度（视觉等价，无 dummy glyph）。
    from matplotlib.ticker import FuncFormatter, NullFormatter

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Grid convergence of the profile error (interior rows)")
    fig.tight_layout()
    p = FIG_DIR / "fig2_l2_convergence.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # ---- fig3: A22 失真带特写（λR=10, nr=16） ------------------------------
    rec_d, rec_h = get(10.0, 16, "default"), get(10.0, 16, "darcy-high")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    r = np.asarray(rec_h["r"])
    ax1.plot(r, np.asarray(rec_h["exact"]), "k-", lw=1.4, label="Brinkman exact")
    for lane, rec in (("default", rec_d), ("darcy-high", rec_h)):
        st = lane_style[lane]
        ax1.plot(r, np.asarray(rec["profile"]), linestyle="none",
                 marker=st["marker"], ms=4, color=st["color"],
                 label=lane_label[lane])
    ax1.set_title("λR = 10 (nr = 16): profile")
    ax1.set_xlabel("r (cell centres)")
    ax1.set_ylabel("u_z (LU)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    # rho 剖面需要单独取场：用汇总里已存的极值 + 均值线近似不可取 ⇒ 重跑一腿取 rho
    # （该腿廉价：3000 步 nr=16）——不，改为从 record 的 rho 区间画柱状，
    # 剖面形状由 report 的文字 + fig3 右图的 min/max 标注承担。
    labels = [lane_label[l] for l in LANES]
    mins = [rec_d["rho_min"], rec_h["rho_min"]]
    maxs = [rec_d["rho_max"], rec_h["rho_max"]]
    xpos = np.arange(2)
    ax2.bar(xpos - 0.18, mins, width=0.36, color="#c0392b", alpha=0.85, label="rho_min")
    ax2.bar(xpos + 0.18, maxs, width=0.36, color="#1f6fb2", alpha=0.85, label="rho_max")
    ax2.axhline(1.0, color="k", lw=0.8, ls=":")
    for x, (lo, hi) in enumerate(zip(mins, maxs)):
        ax2.text(x - 0.18, lo, f"{lo:.3f}", ha="center", va="bottom", fontsize=8)
        ax2.text(x + 0.18, hi, f"{hi:.3f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("density range")
    ax2.set_title("λR = 10: density collapse (A22) vs cured")
    ax2.grid(alpha=0.3, axis="y")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p = FIG_DIR / "fig3_a22_band.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # ---- fig4: plug 极限（λR=30） ------------------------------------------
    rec_h = get(30.0, 16, "darcy-high")
    rec_d = get(30.0, 16, "default")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    r = np.asarray(rec_h["r"])
    ax.plot(r, np.asarray(rec_h["exact"]), "k-", lw=1.4, label="Brinkman exact")
    st = lane_style["darcy-high"]
    ax.plot(r, np.asarray(rec_h["profile"]), linestyle="none", marker="s", ms=5,
            color=st["color"], label="darcy-high (A22 lane)")
    ax.axhline(rec_h["plug"], color="gray", ls=":", lw=1.2,
               label=f"plug = {rec_h['plug']:.3e}")
    note = "default lane: NaN (ledger A22)" if (rec_d and not rec_d["finite"]) \
        else "default lane finite"
    ax.text(0.98, 0.04, note, transform=ax.transAxes, ha="right", fontsize=9,
            bbox=dict(fc="#fff3cd", ec="#c8a200", alpha=0.9))
    ax.set_xlabel("r (cell centres)")
    ax.set_ylabel("u_z (LU)")
    ax.set_title("λR = 30 (nr = 16): plug limit — amplitude closure "
                 f"{100 * abs(rec_h['bulk_over_plug'] - 1):.2f} %")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    p = FIG_DIR / "fig4_plug_limit.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # ---- fig5: 汇总热图（lane × λR：L2 / rho_span / bulk/plug） ------------
    n_r, n_c = len(LANES), len(LAM_R)
    metrics = [("l2_interior", "L2 interior [%]", 100.0),
               ("rho_span", "rho span (max-min)", 1.0),
               ("bulk_over_plug", "bulk / plug", 1.0)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (key, title, scale) in zip(axes, metrics):
        grid = np.full((n_r, n_c), np.nan)
        for i, lane in enumerate(LANES):
            for j, lam_r in enumerate(LAM_R):
                rec = get(lam_r, 16, lane)
                if rec and rec["finite"]:
                    val = (rec["rho_max"] - rec["rho_min"]) if key == "rho_span" \
                        else rec[key]
                    if np.isfinite(val):
                        grid[i, j] = scale * val
        im = ax.imshow(grid, cmap="viridis", aspect="auto")
        ax.set_xticks(range(n_c))
        ax.set_xticklabels([f"{x:g}" for x in LAM_R])
        ax.set_yticks(range(n_r))
        ax.set_yticklabels(list(LANES), fontsize=9)
        ax.set_xlabel("lambda*R")
        ax.set_title(title, fontsize=10)
        for i in range(n_r):
            for j in range(n_c):
                v = grid[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.3g}", ha="center", va="center",
                            fontsize=8, color="w")
                else:
                    ax.text(j, i, "NaN", ha="center", va="center", fontsize=8,
                            color="w")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Summary at nr = 16 (current develop): finite legs only", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = FIG_DIR / "fig5_summary_heatmap.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)
    return paths


FIELDS_NR = 32  # 场采集默认径向加密网格（nr=16 一倍；z 向 nz=8 不变——周期定态
# 物理上 z 均匀，8 格表达充分，且 steps_for 不随 nz 变，加密 z 只增成本不增信息）


def flush_fields(field_recs: list[dict], nr: int) -> None:
    """场数据合并写（同 flush 的理由：续跑不得冲掉上一块）。

    文件：fields_nr{nr}_vz.csv / fields_nr{nr}_rho.csv，
    列 lam_r,lane,accel,i,j,r,z,value（i 径向行、j 轴向列；accel 进键——
    同档不同压差是不同腿，「锯齿归因」实验起）。
    旧文件无 accel 列时按 oracle.ACCEL 兼容读入。
    """
    for name, key in ((f"fields_nr{nr}_vz.csv", "vz"),
                      (f"fields_nr{nr}_rho.csv", "rho")):
        path = DATA_DIR / name
        store: dict[tuple, dict] = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if "accel" not in row:
                        row["accel"] = str(oracle.ACCEL)
                    k = (float(row["lam_r"]), row["lane"],
                         float(row["accel"]))
                    store.setdefault(k, {})[(int(row["i"]), int(row["j"]))] = row
        for rec in field_recs:
            k = (rec["lam_r"], rec["lane"], rec["accel"])
            cell = store.setdefault(k, {})
            nr_, nz = rec[key].shape
            for i in range(nr_):
                for j in range(nz):
                    cell[(i, j)] = {"lam_r": rec["lam_r"], "lane": rec["lane"],
                                    "accel": rec["accel"],
                                    "i": i, "j": j,
                                    "r": rec["r"][i], "z": rec["z"][j],
                                    "value": float(rec[key][i, j])}
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["lam_r", "lane", "accel", "i", "j", "r", "z", "value"])
            for k in sorted(store):
                for ij in sorted(store[k]):
                    row = store[k][ij]
                    w.writerow([row["lam_r"], row["lane"], row["accel"],
                                row["i"], row["j"], row["r"], row["z"],
                                row["value"]])


def plot_field_pairs(field_recs: list[dict], nr: int) -> list[Path]:
    """fig6-11：每档 λR 一张「流场 + 界面曲线」配套图（径向加密网格 nr）。

    上排 = 两 lane 的 u_z(r,z) 场（同色标，pcolormesh，r 横轴 / z 纵轴）；
    下排左 = 径向剖面曲线 u_z(r)（数值 vs Brinkman 闭式，闭式当场由
    oracle.brinkman 现算——本模式不依赖主矩阵落盘数据，完全自包含）；
    下排右 = 密度径向曲线 rho(r)（对 z 平均）+ rho=1 参考线（A22 带塌陷肉眼可见）。
    fig12：A22 带（λR=10/30）rho 场四格对比。
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    matplotlib.use("Agg")
    for fp in (ROOT / "font" / "simhei.ttf",):
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
            plt.rcParams["font.family"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    lane_label = {"default": "default (algebraic)",
                  "darcy-high": "darcy-high (A22 lane)"}
    dot = {"default": "#c0392b", "darcy-high": "#1f6fb2"}

    def fget(lam_r, lane):
        for rec in field_recs:
            if rec["lam_r"] == lam_r and rec["lane"] == lane:
                return rec
        return None

    for k, lam_r in enumerate(LAM_R):
        fr_d, fr_h = fget(lam_r, "default"), fget(lam_r, "darcy-high")
        if fr_d is None or fr_h is None:
            continue  # --lam-rs 只跑极端档时跳过常规档（fig 编号仍按 LAM_R 序）
        rc_h = fr_h
        r_th, exact = oracle.brinkman(nr, oracle.EPS, oracle.NU_LU,
                                      rc_h["beta"], oracle.ACCEL)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        (ax_ud, ax_uh), (ax_p, ax_rho) = axes
        # 上排：u_z 场（两 lane 同色标；vz 为单向正值场 ⇒ 0..vmax 顺序色更亮丽）
        vmax = max(np.abs(fr_d["vz"]).max(), np.abs(fr_h["vz"]).max())
        for ax, fr, lane in ((ax_ud, fr_d, "default"), (ax_uh, fr_h, "darcy-high")):
            if fr is None or not fr["finite"]:
                ax.text(0.5, 0.5, "NaN", ha="center", va="center", fontsize=14)
                ax.set_title(f"{lane_label[lane]}: NaN")
                continue
            pc = ax.pcolormesh(fr["z"], fr["r"], fr["vz"], cmap="viridis",
                               shading="auto", vmin=0.0, vmax=vmax)
            fig.colorbar(pc, ax=ax, fraction=0.046, label="u_z (LU)")
            ax.set_xlabel("z (axial, periodic)")
            ax.set_ylabel("r (radial cell centres)")
            ax.set_title(f"u_z(r,z) — {lane_label[lane]}", fontsize=10)
        # 下排左：径向剖面 vs 闭式
        r = np.asarray(rc_h["r"])
        ax_p.plot(r_th, exact, "k-", lw=1.4,
                  label="Brinkman exact")
        for lane, fr in (("default", fr_d), ("darcy-high", fr_h)):
            if fr is None or not fr["finite"]:
                continue
            prof = fr["vz"].mean(axis=1)  # 对 z 平均 = run_lattice 同款剖面
            ax_p.plot(fr["r"], prof, "o", ms=3.5, color=dot[lane],
                      label=lane_label[lane])
        ax_p.set_xlabel("r (cell centres, dx = 1)")
        ax_p.set_ylabel("u_z (LU)")
        ax_p.set_title("radial profile (interface curve) vs exact", fontsize=10)
        ax_p.grid(alpha=0.3)
        ax_p.legend(fontsize=8)
        # 下排右：rho 径向曲线（z 平均）
        for lane, fr in (("default", fr_d), ("darcy-high", fr_h)):
            if fr is None or not fr["finite"]:
                continue
            ax_rho.plot(fr["r"], fr["rho"].mean(axis=1), "-", color=dot[lane],
                        lw=1.4, label=lane_label[lane])
        ax_rho.axhline(1.0, color="k", ls=":", lw=1.0, label="rho = 1 (initial)")
        ax_rho.set_xlabel("r (cell centres, dx = 1)")
        ax_rho.set_ylabel("rho (z-averaged)")
        ax_rho.set_title("density profile — A22 collapse check", fontsize=10)
        ax_rho.grid(alpha=0.3)
        ax_rho.legend(fontsize=8)
        fig.suptitle(f"ax porous pipe nr = {nr}, λR = {lam_r:g}  "
                     f"(β = {rc_h['beta']:.2e}, steps = {rc_h['steps']}, "
                     f"eps = 0.8, nu = 0.2, g = 2e-5)", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        p = FIG_DIR / f"fig{6 + k}_field_profile_lamR{lam_r:g}.png"
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)

    # ---- fig12: A22 带 rho 场四格对比（λR=10,30 × 两 lane；缺档则跳过） -----
    sel = [(l, lane) for l in (10.0, 30.0) for lane in LANES
           if fget(l, lane) is not None]
    if len(sel) == 4:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, (lam_r, lane) in zip(axes.flat, sel):
            fr = fget(lam_r, lane)
            pc = ax.pcolormesh(fr["z"], fr["r"], fr["rho"], cmap="coolwarm",
                               shading="auto", vmin=0.0, vmax=1.3)
            fig.colorbar(pc, ax=ax, fraction=0.046, label="rho")
            ax.set_xlabel("z (axial, periodic)")
            ax.set_ylabel("r (radial cell centres)")
            ax.set_title(f"λR = {lam_r:g} — {lane_label[lane]}", fontsize=10)
        fig.suptitle("Density field in the A22 distortion band (λR = 10, 30): "
                     "default axial-row collapse vs darcy-high flat (shared "
                     "colour scale 0–1.3)", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        p = FIG_DIR / "fig12_density_fields_a22.png"
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    return paths


def plot_extreme(records: list[dict], extra_lam_rs: list[float]) -> list[Path]:
    """fig13：--lam-rs 极端阻力延伸档（默认矩阵之外）的 nr=16 剖面 vs 闭式。

    default 的代数映射 A_pade=(1−β/2)/(1+β/2) 在 β>2 翻号到负；极端档 β 达
    数百，两 lane 的有限性/幅值/守恒分歧是本图主题。半对数 y 轴（plug 可低至
    1e-8 量级）；log 刻度用 FuncFormatter 出纯文本（避 SimHei 缺 U+2212 字形）。
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter, NullFormatter

    matplotlib.use("Agg")
    for fp in (ROOT / "font" / "simhei.ttf",):
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
            plt.rcParams["font.family"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    lane_style = {"default": dict(marker="o", ms=3.5, color="#c0392b"),
                  "darcy-high": dict(marker="s", ms=3.5, color="#1f6fb2")}
    lane_label = {"default": "default (algebraic)",
                  "darcy-high": "darcy-high (A22 lane)"}

    def get(lam_r, lane, nr=16):
        for rec in records:
            if rec["lam_r"] == lam_r and rec["nr"] == nr and rec["lane"] == lane:
                return rec
        return None

    n = len(extra_lam_rs)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.6), squeeze=False)
    for ax, lam_r in zip(axes.flat, extra_lam_rs):
        rec_h = get(lam_r, "darcy-high")
        rec_d = get(lam_r, "default")
        if rec_h is None:
            continue
        r, exact = oracle.brinkman(16, oracle.EPS, oracle.NU_LU, rec_h["beta"],
                                   oracle.ACCEL)
        beta = rec_h["beta"]
        a_pade = (1.0 - beta / 2) / (1.0 + beta / 2)
        ax.plot(r, exact, "k-", lw=1.4, label="Brinkman exact")
        for lane, rec in (("default", rec_d), ("darcy-high", rec_h)):
            if rec is None or not rec["finite"]:
                ax.text(0.5, 0.5, f"{lane}: NaN", transform=ax.transAxes,
                        ha="center", fontsize=9,
                        color="#c0392b" if lane == "default" else "#1f6fb2")
                continue
            st = lane_style[lane]
            ax.plot(r, np.asarray(rec["profile"]), linestyle="none",
                    marker=st["marker"], ms=st["ms"], color=st["color"],
                    label=lane_label[lane])
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("r (cell centres)")
        ax.set_ylabel("u_z (LU)")
        ax.set_title(f"λR = {lam_r:g}  (β = {beta:.3g}, A_pade = {a_pade:+.3f})",
                     fontsize=10)
        ax.grid(alpha=0.3, which="both")
        note = (f"rho default [{rec_d['rho_min']:.3f},{rec_d['rho_max']:.3f}]"
                if rec_d and rec_d["finite"] else "rho default: NaN")
        note += (f"\n     high [{rec_h['rho_min']:.4f},{rec_h['rho_max']:.4f}]")
        ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=7.5,
                va="bottom", bbox=dict(fc="w", ec="gray", alpha=0.85))
        if lam_r == extra_lam_rs[0]:
            ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Extreme-drag extension (--lam-rs): default algebraic mapping "
                 "A_pade flips sign at β>2 — nr = 16, log y", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = FIG_DIR / "fig13_extreme_darcy.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)
    return paths


DX_SQ_LU = 2.5e-7  # DX=DT=5e-4 m/s（与 oracle.units 同款）⇒ Dc_SI = Dc_lu/DX²

# ---- 阻力梯级（--dc-ladder）：darcy-high 的"阻力饱和值"识别 ------------------
# δ=1 格 ⇔ β=ν ⇔ Dc_SI* = 1/(ε·DX²)：Brinkman 筛查长度跌到一格以下的红线
# （与 nr 无关——δ_格 = sqrt(ν/β) = nr/λR，纯格子几何量）。生产点 Dc_SI≈4e6
# （λR≈12.7）就在红线内侧 ~20%。
DC_STAR_SI = 1.0 / (oracle.EPS * DX_SQ_LU)   # = 5e6 m^-2 @ ε=0.8, DX=5e-4
DC_PROD_SI = 4.0e6                           # park 木球床生产点（报告 §5 桥）
PLUG_TARGET = 1.0e-4                         # 梯级各档的目标 plug（LU）：速度信号
# ~1e-4 对 float32 噪声底（~1e-8）有 1e4 信噪比——压差扫描（）证明
# 锯齿主因是噪声底后，梯级用"按 plug 定 g"把各档抬到同一信噪比再比误差。


def dc_to_lam_r(dc_si: float, nr: int) -> tuple[float, float]:
    """Dc_SI → (λR(nr), β)。β=ε·ν·Dc_lu 与 nr 无关；λR = nr·sqrt(β/ν)。"""
    beta = oracle.EPS * oracle.NU_LU * dc_si * DX_SQ_LU
    return nr * np.sqrt(beta / oracle.NU_LU), beta


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    f = getattr(np, "trapezoid", None) or np.trapz
    return float(f(y, x))


def ladder_row(rec: dict, nr: int) -> dict:
    """一条梯级腿的误差行（同口径：剖面 vs oracle.brinkman 同 g 闭式）。"""
    beta, g = rec["beta"], rec["accel"]
    plug = oracle.EPS * g / beta
    r_th, exact = oracle.brinkman(nr, oracle.EPS, oracle.NU_LU, beta, g)
    prof = rec["vz"].mean(axis=1)
    bulk = _trapz(prof * r_th, r_th) / _trapz(r_th, r_th)
    bulk_t = _trapz(exact * r_th, r_th) / _trapz(r_th, r_th)
    sl = slice(1, nr - 1)  # 内部行 = 剔除轴行与壁面行（与主矩阵 l2_interior 同口径）
    if not rec["finite"]:
        l2_full = l2_int = float("nan")
        bulk_r = u_axis = u_wall = float("nan")
    else:
        l2_full = float(np.linalg.norm(prof - exact) / np.linalg.norm(exact))
        l2_int = float(np.linalg.norm(prof[sl] - exact[sl])
                       / np.linalg.norm(exact[sl]))
        bulk_r = bulk / plug
        u_axis = float(prof[0] / plug)
        u_wall = float(prof[-1] / plug)
    return {"dc_si": rec["dc_si"], "lam_r": rec["lam_r"], "nr": nr,
            "beta": beta, "delta_cells": float(np.sqrt(oracle.NU_LU / beta)),
            "g": g, "plug": plug, "lane": rec["lane"],
            "finite": rec["finite"],
            "rho_min": float(rec["rho"].min()), "rho_max": float(rec["rho"].max()),
            "bulk_over_plug": bulk_r, "bulk_theory_over_plug": bulk_t / plug,
            "u_axis_over_plug": u_axis, "u_wall_over_plug": u_wall,
            "l2_full": l2_full, "l2_interior": l2_int}


def run_dc_ladder(dc_list: list[float], nr: int,
                  plug_target: float = PLUG_TARGET) -> list[dict]:
    """阻力梯级：每档 Dc_SI × 两 lane 一腿，g 按 plug 目标自动抬升。

    目的：识别 darcy-high 的"阻力饱和值"——bulk 幅值/剖面精度随 Dc_SI 的
    衰减曲线，以及它与 δ=1 格红线（DC_STAR_SI）的关系。各档 g 不同
    （Brinkman 线性于 g，定态形状不变，仅信噪比变），故 g/plug 入表。
    """
    recs: list[dict] = []
    for dc_si in dc_list:
        lam_r, beta = dc_to_lam_r(dc_si, nr)
        g = plug_target * beta / oracle.EPS
        for lane in LANES:
            rec = run_leg_fields(lam_r, nr, lane, accel=g)
            rec["dc_si"] = dc_si
            recs.append(rec)
            flush_fields(recs, nr)  # 增量合并写（accel 进键）
            print(f"  [梯级] Dc_SI={dc_si:.0e} nr={nr} λR={lam_r:9.2f} "
                  f"β={beta:8.4g} δ={np.sqrt(oracle.NU_LU / beta):7.4f}格 "
                  f"g={g:8.3g} {lane:>10}: finite={rec['finite']}  "
                  f"rho[{rec['rho'].min():.4f},{rec['rho'].max():.4f}]  "
                  f"vz[{rec['vz'].min():.3e},{rec['vz'].max():.3e}]  "
                  f"n={rec['steps']}", flush=True)
    return recs


def plot_drag_ladder(field_recs: list[dict], nr: int) -> list[Path]:
    """fig15：阻力梯级四联图——darcy-high 的阻力饱和值识别。

    x = Dc_SI（log）；两竖线：δ=1 格红线 Dc*=1/(ε·DX²) 与生产点 4e6。
      [0,0] bulk/plug vs Dc_SI（幅值饱和？）
      [0,1] 壁面格 u/plug：模拟 vs 闭式（闭式在 δ≪1 时壁面格心就是 plug，
            二者之差 = 壁面离散伪影，随 β 的走向即"剖面饱和"曲线）
      [1,0] L2 全域/内部行（semilogy）
      [1,1] rho  span（守恒）
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter, NullFormatter

    matplotlib.use("Agg")
    for fp in (ROOT / "font" / "simhei.ttf",):
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
            plt.rcParams["font.family"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 对数轴刻度写纯文本（SimHei 缺 U+2212，与 fig13/14 同款处理）
    logfmt = FuncFormatter(lambda v, _: f"{v:.0e}")

    rows = [ladder_row(rec, nr) for rec in field_recs]
    dc_all = sorted({r["dc_si"] for r in rows})
    dot = {"default": "#c0392b", "darcy-high": "#1f6fb2"}
    lane_label = {"default": "default (algebraic)",
                  "darcy-high": "darcy-high (A22 lane)"}

    def series(lane, key):
        pts = [(r["dc_si"], r[key]) for r in rows
               if r["lane"] == lane and r["finite"]]
        if not pts:
            return np.array([]), np.array([])
        a = np.array(pts, dtype=np.float64)
        return a[:, 0], a[:, 1]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    (ax_b, ax_w), (ax_l, ax_r) = axes
    for ax in axes.flat:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(logfmt)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.axvline(DC_STAR_SI, color="#c0392b", ls="--", lw=1.2)
        ax.axvline(DC_PROD_SI, color="#7f8c8d", ls=":", lw=1.2)
        ax.grid(alpha=0.3, which="both")
        ax.set_xlabel("Dc_SI [m$^{-2}$]")

    # [0,0] bulk/plug
    for lane in ("default", "darcy-high"):
        x, y = series(lane, "bulk_over_plug")
        if len(x):
            ax_b.plot(x, y, "o-", ms=4, color=dot[lane], label=lane_label[lane])
        nan_dc = [r["dc_si"] for r in rows
                  if r["lane"] == lane and not r["finite"]]
        if nan_dc:
            ax_b.plot(nan_dc, [0.96] * len(nan_dc), "x", ms=7, mew=2,
                      color=dot[lane])
            for xv in nan_dc:
                ax_b.annotate("NaN", (xv, 0.962), fontsize=7,
                              color=dot[lane], ha="center")
    ax_b.axhline(1.0, color="k", ls=":", lw=0.8)
    ax_b.set_ylim(0.94, 1.03)
    ax_b.set_ylabel("bulk / plug")
    ax_b.set_title("bulk amplitude vs drag — saturation?", fontsize=10)
    ax_b.legend(fontsize=8, loc="lower left")
    ax_b.text(DC_STAR_SI, 1.025, " Dc* (δ=1 cell)", fontsize=7.5,
              color="#c0392b", ha="left")
    ax_b.text(DC_PROD_SI, 0.945, "production 4e6 ", fontsize=7.5,
              color="#7f8c8d", ha="right")

    # [0,1] 壁面格 u/plug：模拟 vs 闭式
    x, y = series("darcy-high", "u_wall_over_plug")
    if len(x):
        ax_w.plot(x, y, "o-", ms=4, color=dot["darcy-high"],
                  label="darcy-high, last cell")
    # 闭式壁面格心值（同 g 归一后与 g 无关）
    xw, yw = [], []
    for r in rows:
        if r["lane"] != "darcy-high":
            continue
        r_th, exact = oracle.brinkman(nr, oracle.EPS, oracle.NU_LU,
                                      r["beta"], 1.0)
        plug1 = oracle.EPS / r["beta"]
        xw.append(r["dc_si"])
        yw.append(float(exact[-1] / plug1))
    if xw:
        ax_w.plot(xw, yw, "k-", lw=1.3, label="Brinkman exact, last cell")
    ax_w.axhline(1.0, color="gray", ls=":", lw=0.8)
    ax_w.set_ylabel("u_z(last cell) / plug")
    ax_w.set_title("wall-cell deficit vs closed form (profile artefact)",
                   fontsize=10)
    ax_w.legend(fontsize=8, loc="lower right")

    # [1,0] L2
    for key, lbl, sty in (("l2_full", "L2 full", "o-"),
                          ("l2_interior", "L2 interior (no axis/wall)", "s--")):
        x, y = series("darcy-high", key)
        if len(x):
            ax_l.plot(x, 100 * np.asarray(y), sty, ms=4, lw=1.2,
                      color=dot["darcy-high"], label=lbl)
    ax_l.set_yscale("log")
    ax_l.yaxis.set_major_formatter(logfmt)
    ax_l.yaxis.set_minor_formatter(NullFormatter())
    ax_l.set_ylabel("L2 vs exact [%]")
    ax_l.set_title("profile error vs drag (same-g closed form)", fontsize=10)
    ax_l.legend(fontsize=8)

    # [1,1] rho span
    for lane in ("default", "darcy-high"):
        x, y = series(lane, "rho_max")
        x2, y2 = series(lane, "rho_min")
        if len(x):
            ax_r.plot(x, np.abs(np.asarray(y) - np.asarray(y2)), "o-", ms=4,
                      color=dot[lane], label=lane_label[lane])
    ax_r.set_yscale("log")
    ax_r.yaxis.set_major_formatter(logfmt)
    ax_r.yaxis.set_minor_formatter(NullFormatter())
    ax_r.set_ylabel("rho span (max-min)")
    ax_r.set_title("density conservation", fontsize=10)
    ax_r.legend(fontsize=8)

    gs = sorted({r["g"] for r in rows})
    fig.suptitle(f"Drag ladder (--dc-ladder): nr = {nr}, plug target "
                 f"{PLUG_TARGET:g} LU per rung (g auto-lifted: "
                 + ", ".join(f"{v:g}" for v in gs)
                 + f"); δ = 1/λ = nr/λR cells; Dc* = {DC_STAR_SI:.2e} m^-2 "
                   "is the δ=1-cell line", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    p = FIG_DIR / "fig15_drag_ladder.png"
    fig.savefig(p)
    plt.close(fig)
    return [p]


def plot_extreme_fields(field_recs: list[dict], nr: int,
                        extra_lam_rs: list[float]) -> list[Path]:
    """fig14+：--lam-rs 极端档的「流场 + 界面曲线」配套图（每档一张）。

    主题是 default 发散与 darcy-high 存活的场级对照：
      [0,0] default vz 场（NaN ⇒ 红色文本标注"求解发散、密度归零"）
      [0,1] darcy-high vz 场（最大压差腿，信噪比最好）
      [1,0] 剖面 vs 闭式，按 plug 归一化（多 --fields-accel 时叠多档点序列——
            锯齿若是 float32 噪声底，大 g 归一化后应显著收敛）
      [1,1] rho 径向曲线（z 平均）+ 各压差腿的归一化 L2 量化注记
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter, NullFormatter

    matplotlib.use("Agg")
    for fp in (ROOT / "font" / "simhei.ttf",):
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
            plt.rcParams["font.family"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    lane_label = {"default": "default (algebraic)",
                  "darcy-high": "darcy-high (A22 lane)"}
    dot = {"default": "#c0392b", "darcy-high": "#1f6fb2"}
    g_style = ["#1f6fb2", "#e67e22", "#27ae60", "#8e44ad", "#16a085"]

    def fget(lam_r, lane, accel=None):
        for rec in field_recs:
            if rec["lam_r"] == lam_r and rec["lane"] == lane and \
                    (accel is None or rec["accel"] == accel):
                return rec
        return None

    for k, lam_r in enumerate(extra_lam_rs):
        accels = sorted({rec["accel"] for rec in field_recs
                         if rec["lam_r"] == lam_r})
        fr_h = fget(lam_r, "darcy-high", accels[-1])
        fr_d = fget(lam_r, "default", accels[-1])
        beta = fr_h["beta"]
        a_pade = (1.0 - beta / 2) / (1.0 + beta / 2)
        dc_si = beta / (oracle.EPS * oracle.NU_LU) / DX_SQ_LU
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        (ax_vd, ax_vh), (ax_p, ax_rho) = axes
        # [0,0] default vz 场（或 NaN 标注）
        if fr_d is None or not fr_d["finite"]:
            ax_vd.text(0.5, 0.5,
                       "default lane: u_z field NaN\n"
                       "（求解发散，rho 归零 → 该 lane 在此阻力下不可用）",
                       transform=ax_vd.transAxes, ha="center", va="center",
                       fontsize=11, color="#c0392b",
                       bbox=dict(fc="#fff3cd", ec="#c0392b", alpha=0.95))
            ax_vd.set_title(f"u_z(r,z) — {lane_label['default']}", fontsize=10)
        else:
            pc = ax_vd.pcolormesh(fr_d["z"], fr_d["r"], fr_d["vz"],
                                  cmap="viridis", shading="auto")
            fig.colorbar(pc, ax=ax_vd, fraction=0.046, label="u_z (LU)")
            ax_vd.set_title(f"u_z(r,z) — {lane_label['default']}", fontsize=10)
        ax_vd.set_xlabel("z (axial, periodic)")
        ax_vd.set_ylabel("r (radial cell centres)")
        # [0,1] darcy-high vz 场（最大压差）
        if fr_h is None or not fr_h["finite"]:
            ax_vh.text(0.5, 0.5, "darcy-high: NaN", transform=ax_vh.transAxes,
                       ha="center", va="center", fontsize=11, color="#1f6fb2")
        else:
            pc = ax_vh.pcolormesh(fr_h["z"], fr_h["r"], fr_h["vz"],
                                  cmap="viridis", shading="auto")
            fig.colorbar(pc, ax=ax_vh, fraction=0.046, label="u_z (LU)")
        ax_vh.set_xlabel("z (axial, periodic)")
        ax_vh.set_ylabel("r (radial cell centres)")
        ax_vh.set_title(f"u_z(r,z) — {lane_label['darcy-high']} "
                        f"(g = {fr_h['accel']:g})", fontsize=10)
        # [1,0] 剖面 vs 闭式，按 plug 归一化（多压差叠点）
        r_th, exact0 = oracle.brinkman(nr, oracle.EPS, oracle.NU_LU, beta,
                                       accels[-1])
        plug0 = oracle.EPS * accels[-1] / beta
        ax_p.plot(r_th, exact0 / plug0, "k-", lw=1.4,
                  label="Brinkman exact / plug")
        l2_notes = []
        for gi, g in enumerate(accels):
            fr = fget(lam_r, "darcy-high", g)
            if fr is None or not fr["finite"]:
                continue
            _, exact_g = oracle.brinkman(nr, oracle.EPS, oracle.NU_LU, beta, g)
            plug_g = oracle.EPS * g / beta
            norm = fr["vz"].mean(axis=1) / plug_g
            ax_p.plot(fr["r"], norm, "o", ms=3.0, color=g_style[gi % len(g_style)],
                      label=f"g = {g:g}")
            l2 = float(np.linalg.norm(norm - exact_g / plug_g)
                       / np.linalg.norm(exact_g / plug_g))
            l2_notes.append(f"g={g:g}: L2 {100 * l2:.2f}%")
        ax_p.set_yscale("log")
        ax_p.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax_p.yaxis.set_minor_formatter(NullFormatter())
        ax_p.axhline(1.0, color="gray", ls=":", lw=0.8)
        ax_p.set_xlabel("r (cell centres)")
        ax_p.set_ylabel("u_z / plug (normalised)")
        ax_p.set_title("radial profile / plug — sawtooth vs drive strength",
                       fontsize=10)
        ax_p.grid(alpha=0.3, which="both")
        ax_p.legend(fontsize=8)
        # [1,1] rho 径向曲线（z 平均）+ L2 量化注记
        for lane in ("default", "darcy-high"):
            fr = fget(lam_r, lane, accels[-1])
            if fr is None:
                continue
            ax_rho.plot(fr["r"], fr["rho"].mean(axis=1), "-", color=dot[lane],
                        lw=1.5, label=lane_label[lane])
        ax_rho.axhline(1.0, color="k", ls=":", lw=1.0, label="rho = 1 (initial)")
        ax_rho.set_xlabel("r (cell centres)")
        ax_rho.set_ylabel("rho (z-averaged)")
        ax_rho.set_title("density profile — collapse check", fontsize=10)
        ax_rho.grid(alpha=0.3)
        ax_rho.legend(fontsize=8, loc="lower right")
        if l2_notes:
            ax_rho.text(0.03, 0.04, "normalised L2 (u/plug vs exact):\n"
                         + "\n".join(l2_notes), transform=ax_rho.transAxes,
                         fontsize=8, va="bottom",
                         bbox=dict(fc="w", ec="gray", alpha=0.9))
        sweep = "accel sweep: " + ", ".join(f"g={g:g}" for g in accels) \
            if len(accels) > 1 else f"g = {accels[0]:g}"
        fig.suptitle(f"Extreme drag Dc_SI = {dc_si:.2e} m^-2 — nr = {nr}, "
                     f"λR = {lam_r:g}, β = {beta:.4g}, A_pade = {a_pade:+.3f}, "
                     f"{sweep}", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        # 编号 16+k：fig15 预留给阻力梯级图（--dc-ladder）；nr 进文件名，
        # 不同径向网格的极端档场图各存各的（不互踩）。
        p = FIG_DIR / f"fig{16 + k}_extreme_field_lamR{lam_r:g}_nr{nr}.png"
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="只跑 nr=16（跳过收敛序），冒烟用")
    ap.add_argument("--nrs", type=str, default=None,
                    help="逗号分隔的 nr 列表（默认 8,12,16,24）；分块跑用，"
                         "每块增量追加落盘，避免长跑中断丢数据")
    ap.add_argument("--force", action="store_true",
                    help="忽略已完成集合，重跑本块全部腿（补剖面数据用）")
    ap.add_argument("--fields", action="store_true",
                    help="场模块（ax 多孔验证模块的第二入口）：只采集 nr=--fields-nr "
                         "十二腿 2D 场（vz/rho）并出「流场+界面曲线」配套图 fig6-12；"
                         "不跑主矩阵、不跑稳态确认")
    ap.add_argument("--fields-nr", type=int, default=FIELDS_NR,
                    help=f"场采集径向网格（默认 {FIELDS_NR}；nr=16 时与主矩阵 "
                         f"fig1 同格。加密仅提升图的可读性与剖面分辨率，"
                         f"物理结论不变）")
    ap.add_argument("--lam-rs", type=str, default=None,
                    help="逗号分隔的 λR 列表，覆盖默认矩阵（极端阻力延伸用；"
                         "Dc_SI=1e8/1e9/1e10 ↔ nr=16 时 λR≈71.6/226.3/715.5，"
                         "β=ν(λR/nr)²）。数据并入 legs_summary.csv，"
                         "极端档另出 fig13")
    ap.add_argument("--fields-accel", type=str, default=None,
                    help="--fields 模式的边界压差（体力 g，LU）逗号分隔列表，"
                         "默认 oracle.ACCEL=2e-5。Brinkman 解线性于 g ⇒ 加大 g "
                         "只抬升速度信噪比（判别锯齿=float32 噪声 vs drag "
                         "离散化伪影的旋钮）。例：--fields-accel 2e-3,2e-2")
    ap.add_argument("--dc-ladder", type=str, default=None,
                    help="阻力梯级（Dc_SI 逗号分隔，m^-2）：识别 darcy-high 的"
                         "阻力饱和值。每档两 lane，g 按 --dc-plug 目标自动抬升"
                         "（Brinkman 线性于 g，定态形状不变）。δ=1 格红线 "
                         "Dc*=1/(ε·DX²)=5e6，生产点 4e6。例：--dc-ladder "
                         "1e8,1e9,1e10,1e11,1e12,1e13")
    ap.add_argument("--dc-ladder-nr", type=int, default=FIELDS_NR,
                    help=f"梯级径向网格（默认 {FIELDS_NR}）")
    ap.add_argument("--dc-plug", type=float, default=PLUG_TARGET,
                    help=f"梯级各档目标 plug（LU，默认 {PLUG_TARGET:g}；"
                         "速度信号 ~1e-4 对噪声底 ~1e-8 有 1e4 信噪比）")
    args = ap.parse_args()

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    if args.dc_ladder:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        dc_list = [float(x) for x in args.dc_ladder.split(",")]
        recs = run_dc_ladder(dc_list, args.dc_ladder_nr, args.dc_plug)
        rows = [ladder_row(rec, args.dc_ladder_nr) for rec in recs]
        cols = ["dc_si", "lam_r", "nr", "beta", "delta_cells", "g", "plug",
                "lane", "finite", "rho_min", "rho_max", "bulk_over_plug",
                "bulk_theory_over_plug", "u_axis_over_plug",
                "u_wall_over_plug", "l2_full", "l2_interior"]
        lad_path = DATA_DIR / "drag_ladder.csv"
        with open(lad_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"\n{'Dc_SI':>8} {'β':>9} {'δ(格)':>8} {'g':>9} {'lane':>10} "
              f"{'bulk/plug':>9} {'u_wall/plug':>11} {'L2full':>8} {'L2int':>8}")
        for r in rows:
            if r["finite"]:
                print(f"{r['dc_si']:8.0e} {r['beta']:9.4g} "
                      f"{r['delta_cells']:8.4f} {r['g']:9.3g} "
                      f"{r['lane']:>10} {r['bulk_over_plug']:9.4f} "
                      f"{r['u_wall_over_plug']:11.4f} "
                      f"{100 * r['l2_full']:7.2f}% "
                      f"{100 * r['l2_interior']:7.2f}%")
            else:
                print(f"{r['dc_si']:8.0e} {r['beta']:9.4g} "
                      f"{r['delta_cells']:8.4f} {r['g']:9.3g} "
                      f"{r['lane']:>10}       NaN")
        print(f"\nδ=1 格红线 Dc* = {DC_STAR_SI:.3e} m^-2（β=ν）；"
              f"生产点 {DC_PROD_SI:.1e} m^-2")
        figs = plot_drag_ladder(recs, args.dc_ladder_nr)
        print("\n图件：")
        for p in figs:
            print("  " + str(p.relative_to(ROOT)))
        print(f"数据：{lad_path.relative_to(ROOT)}")
        return 0
    if args.fields:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        fields_nr = args.fields_nr
        fields_lam_rs = (tuple(float(x) for x in args.lam_rs.split(","))
                         if args.lam_rs else LAM_R)
        fields_accels = ([float(x) for x in args.fields_accel.split(",")]
                         if args.fields_accel else [None])
        field_recs: list[dict] = []
        t0 = time.time()
        for lam_r in fields_lam_rs:
            for g in fields_accels:
                for lane in LANES:
                    rec = run_leg_fields(lam_r, fields_nr, lane, accel=g)
                    field_recs.append(rec)
                    flush_fields(field_recs, fields_nr)  # 增量：每腿合并写
                    print(f"  [场] λR={lam_r:5.2f} nr={fields_nr} "
                          f"g={rec['accel']:g} {lane:>10}: "
                          f"finite={rec['finite']}  "
                          f"vz[{rec['vz'].min():.3e},{rec['vz'].max():.3e}]  "
                          f"rho[{rec['rho'].min():.4f},{rec['rho'].max():.4f}]  "
                          f"n={rec['steps']}", flush=True)
        print(f"\n场采集完成（{len(field_recs)} 腿，{time.time() - t0:.0f}s）",
              flush=True)
        figs = plot_field_pairs(field_recs, fields_nr)
        extra = sorted({rec["lam_r"] for rec in field_recs
                        if rec["lam_r"] not in LAM_R})
        if extra:
            figs += plot_extreme_fields(field_recs, fields_nr, extra)
        print("\n图件：")
        for p in figs:
            print("  " + str(p.relative_to(ROOT)))
        print(f"数据：fields_nr{fields_nr}_vz.csv / fields_nr{fields_nr}_rho.csv")
        return 0
    if args.nrs:
        nrs = tuple(int(x) for x in args.nrs.split(","))
    elif args.quick:
        nrs = (16,)
    else:
        nrs = NR
    lam_rs = (tuple(float(x) for x in args.lam_rs.split(","))
              if args.lam_rs else LAM_R)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 增量落盘：每腿完成即 append（含表头管理）。分块重跑不会重复——
    # 已存在的 (lam_r, nr, lane) 行先读入并跳过（断点续跑）。
    csv_path = DATA_DIR / "legs_summary.csv"
    prof_path = DATA_DIR / "profiles_all.csv"
    done: set[tuple] = set()
    if csv_path.exists():
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((float(row["lam_r"]), int(row["nr"]), row["lane"]))
    cols = ["lam_r", "nr", "lane", "darcy_lu", "beta", "steps", "finite",
            "u_axis", "u_bulk", "plug", "bulk_over_plug", "l2_full",
            "l2_interior", "axis_over_exact", "rho_min", "rho_max", "mass_M",
            "wall_s"]

    def flush(recs: list[dict]) -> None:
        # 标量与剖面都走**合并写**：断点续跑/分块跑不得把上一块
        # （进程内存可能已失）的行冲掉。
        scal: dict[tuple, dict] = {}
        if csv_path.exists():
            with open(csv_path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    key = (float(row["lam_r"]), int(row["nr"]), row["lane"])
                    scal[key] = dict(row)
        for rec in recs:
            scal[(rec["lam_r"], rec["nr"], rec["lane"])] = {
                c: (rec[c] if not isinstance(rec[c], float) or np.isfinite(rec[c])
                    else "NaN") for c in cols}
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for key in sorted(scal):
                w.writerow([scal[key][c] for c in cols])
        merged: dict[tuple, dict] = {}
        if prof_path.exists():
            with open(prof_path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    key = (float(row["lam_r"]), int(row["nr"]), row["lane"])
                    rec = merged.setdefault(key, {"lam_r": key[0], "nr": key[1],
                                                  "lane": key[2]})
                    rec.setdefault("profile", []).append(float(row["u"]))
                    rec.setdefault("exact", []).append(float(row["u_exact"]))
                    rec.setdefault("r", []).append(float(row["r"]))
        for rec in recs:
            if "profile" not in rec:
                continue
            key = (rec["lam_r"], rec["nr"], rec["lane"])
            merged[key] = {"lam_r": key[0], "nr": key[1], "lane": key[2],
                           "profile": list(rec["profile"]),
                           "exact": list(rec["exact"]), "r": list(rec["r"])}
        with open(prof_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["lam_r", "nr", "lane", "i", "r", "u", "u_exact"])
            for key in sorted(merged):
                rec = merged[key]
                for i, (rv, uv) in enumerate(zip(rec["r"], rec["profile"])):
                    w.writerow([key[0], key[1], key[2], i, rv, uv,
                                rec["exact"][i]])

    def load_all() -> list[dict]:
        """从盘上聚合全部腿（标量 + 剖面），供画图/汇总——分块跑可出全图。"""
        out: dict[tuple, dict] = {}
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (float(row["lam_r"]), int(row["nr"]), row["lane"])
                rec = dict(row)
                for k in ("lam_r", "nr", "darcy_lu", "beta", "steps", "u_axis",
                          "u_bulk", "plug", "bulk_over_plug", "l2_full",
                          "l2_interior", "axis_over_exact", "rho_min", "rho_max",
                          "mass_M", "wall_s"):
                    try:
                        rec[k] = float(rec[k])
                    except (ValueError, KeyError):
                        rec[k] = float("nan")
                rec["finite"] = row["finite"] == "True"
                rec["nr"] = int(rec["nr"])
                out[key] = rec
        with open(prof_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (float(row["lam_r"]), int(row["nr"]), row["lane"])
                rec = out.setdefault(key, {"lam_r": key[0], "nr": key[1],
                                           "lane": key[2], "finite": True})
                rec.setdefault("profile", []).append(float(row["u"]))
                rec.setdefault("exact", []).append(float(row["u_exact"]))
                rec.setdefault("r", []).append(float(row["r"]))
        for rec in out.values():
            pass  # profile/exact/r 按 CSV 行序（i 升序）聚合，无需重排
        return list(out.values())

    records: list[dict] = []
    t_all = time.time()
    for nr in nrs:
        for lam_r in lam_rs:
            for lane in LANES:
                if (lam_r, nr, lane) in done and not args.force:
                    continue
                rec = run_leg(lam_r, nr, lane)
                records.append(rec)
                flush(records)  # 增量：每腿落盘
                flag = "ok" if rec["finite"] else "NaN"
                print(f"nr={nr:>2} λR={lam_r:5.2f} {lane:>10}: {flag}  "
                      f"L2i={100 * rec['l2_interior']:6.2f}%  "
                      f"bulk/plug={rec['bulk_over_plug']:6.3f}  "
                      f"rho[{rec['rho_min']:.3f},{rec['rho_max']:.3f}]  "
                      f"M={rec['mass_M']:.4f}  n={rec['steps']}  "
                      f"{rec['wall_s']:.0f}s", flush=True)
    print(f"\n主矩阵完成（{len(records)} 新腿，{time.time() - t_all:.0f}s）", flush=True)

    steady = steady_state_check(16)
    disk = load_all()
    summary_records = [{k: v for k, v in rec.items() if k not in
                        ("profile", "exact", "r")} for rec in disk]

    # profiles_nr16.csv（报告用的人读版）与 R_eff：从盘上 nr=16 全集取
    # （>= 而非 ==：--lam-rs 极端档并入后仍写，lam_r 列区分）
    nr16 = [rec for rec in disk if rec["nr"] == 16 and "profile" in rec]
    if len({rec["lam_r"] for rec in nr16}) >= len(LAM_R) and \
            len({rec["lane"] for rec in nr16}) >= len(LANES):
        with open(DATA_DIR / "profiles_nr16.csv", "w", encoding="utf-8",
                  newline="") as f:
            w = csv.writer(f)
            w.writerow(["r", "u_default", "u_darcy_high", "u_exact", "lam_r"])
            for lam_r in sorted({rec["lam_r"] for rec in nr16}):
                recs = {rec["lane"]: rec for rec in nr16 if rec["lam_r"] == lam_r}
                if len(recs) < 2:
                    continue
                for i, rv in enumerate(recs["darcy-high"]["r"]):
                    w.writerow([rv,
                                recs["default"]["profile"][i] if recs["default"]["finite"] else "NaN",
                                recs["darcy-high"]["profile"][i],
                                recs["darcy-high"]["exact"][i], lam_r])
        r_eff = fit_wall_radius(next(r for r in nr16
                                     if r["lam_r"] == 0.05 and r["lane"] == "darcy-high"))
    else:
        r_eff = float("nan")

    with open(DATA_DIR / "steady_state.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(steady[0].keys()))
        w.writeheader()
        w.writerows(steady)

    summary = {
        "date": "2026-10-23",
        "head": "ax darcy/darcy-high porous pipe verification (develop 25f6fd8e)",
        "lanes": {k: list(v) for k, v in LANES.items()},
        "constants": {"nu_lu": oracle.NU_LU, "eps": oracle.EPS,
                      "accel": oracle.ACCEL, "nz": oracle.NZ},
        "records": summary_records,
        "steady_state": steady,
        "r_eff_fit_lamR0p05_nr16": r_eff,
    }
    with open(DATA_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    # 画图：fig1/3/4/5 钉在 nr=16（全 12 腿），fig2 需要 ≥2 个 nr。
    # 门槛 = nr=16 全集齐（分块跑的最后一个含 nr=16 的块收尾时自动满足）。
    # 自定义 --lam-rs 延伸档不进来（LAM_R 之外的档由 fig13 单独出）。
    nr16_disk = [rec for rec in disk if rec["nr"] == 16 and "profile" in rec]
    have_nr = {rec["nr"] for rec in disk if "profile" in rec}
    if len(nr16_disk) >= len(LAM_R) * len(LANES) and len(have_nr) >= 2:
        figs = plot_all(disk, steady, summary)
        extra = sorted({rec["lam_r"] for rec in disk
                        if rec["lam_r"] not in LAM_R and "profile" in rec})
        if extra:
            figs += plot_extreme(disk, extra)
        print("\n图件：")
        for p in figs:
            print("  " + str(p.relative_to(ROOT)))
    else:
        print(f"\n[分块跑] nr=16 剖面 {len(nr16_disk)}/{len(LAM_R) * len(LANES)}、"
              f"nr 覆盖 {sorted(have_nr)}——图件未生成，待 nr=16 块收尾。")
    print(f"R_eff(λR=0.05, nr=16, darcy-high) = {r_eff:.3f} 格 "
          f"（约定 R=nr=16 / nr+0.5=16.5）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
