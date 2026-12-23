"""床层 20 K/min 升温的解析基线（圆柱径向导热，Crank-Nicolson）+ 可选叠 LBM 快照。

回答的问题：**48mm 直径的床，壁温按 20 K/min 线性升到 1100 K（2400 s），
床心跟不跟得上？** 纯导热下只有两个参数说了算：
    R      = 床半径（m）
    alpha  = 床内有效热扩散率（m^2/s）
特征时间 R^2/alpha 一算就知道答案。

模型（与算例几何一一对应）：
    0 <= r <= R，初值 T0；r=R 处 T_w(t)=T0+beta*t（到 T_MAX 后保持）；r=0 对称。
    dT/dt = alpha*(1/r)*d/dr(r dT/dr)

**为什么不用本征函数级数**：J0 级数在 r<R 的收敛是 O(N^-0.5)，
200 项只到 0.95（本脚本早期版本就是这样踩的）。这里改成 1D 有限体积
Crank-Nicolson（三对角、scipy.linalg.solve_banded），无收敛性隐患，
并且用线性 ramp 的**准稳态渐近解**做独立校验：
    T(r,t) -> T_w(t) - beta*(R^2 - r^2)/(4*alpha)   （瞬态衰减后）
即轴心的滞后量恒为 beta*R^2/(4*alpha)，与 t 无关 —— 这条是本脚本的断言。

alpha 取哪几个值，是唯一有争议的输入 —— 所以给三条并排：
  2.17e-7  配置里 thermalPropertiesSolid.thermalDiff 的干床值
           = k 0.20487 / (rho_app 630 * cp 1500)
  1.6e-7   2026-11-01 从 LBM 实测 sqrt(t) 锋面律反推（600K 等温线 a=0.381 mm/sqrt(s)）
  1.0e-7   LBM 侧偏保守的估计（含 0.25mm 气隙接触热阻 + 气固交换的双向耦合损失）

用法：
  python scripts/experiments/ax_bed_ramp_duhamel.py
  python scripts/experiments/ax_bed_ramp_duhamel.py --run qz350_bed_ramp20
"""
import os
import re
import sys

import matplotlib
import numpy as np
from scipy.linalg import solve_banded

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ── 算例口径（与 configs/ax_qz350_bed_ramp20.yaml 一致）────────────────
T0 = 300.0          # K，初值 = 进气温度
TMAX = 1100.0       # K，ramp 终点
RATE_KMIN = 20.0    # K/min
BETA = RATE_KMIN / 60.0                 # 0.33333 K/s
TM = (TMAX - T0) / BETA                 # 2400 s
R_BED = 24.0e-3     # m，床**自身**外边界。最外一圈径向格被 trap 强制 solid=0，
                    #    所以床格中心最大 23.875mm、床面约 24.0mm；壁在 24.25mm，
                    #    中间 0.25mm 是气隙。解析解这里把气隙当零热阻，T(R)=T_wall。
ALPHAS = [(2.17e-7, "2.17e-7（配置干床 k/rho_app/cp）", "C0"),
          (1.6e-7, "1.6e-7（LBM 实测 sqrt(t) 反推）", "C1"),
          (1.0e-7, "1.0e-7（LBM 保守：含气隙+交换损失）", "C2")]
NR = 240            # 径向节点数（dr = 0.1mm）
LZ = 0.350
V_REF, V_SCALE = 300.0, 1000.0


# ── 1D 圆柱导热（有限体积 + Crank-Nicolson）────────────────────────────
def _grid(nr=NR, R=R_BED):
    dr = R / nr
    rf = np.arange(nr + 1) * dr               # 面：r_{-1/2}..r_{N-1/2}，末面 = R
    rc = 0.5 * (rf[:-1] + rf[1:])             # 格心
    return dr, rf, rc


def solve_ramp(alpha, T=T0, tmax=TM, dt=0.05, nr=NR, R=R_BED, beta=BETA,
               tmax_at=TMAX, store=None):
    """返回 (t 数组, 各存储时刻的径向剖面)。T(r,t) 为全局数组。"""
    dr, rf, rc = _grid(nr, R)
    # 内部算子 A（行 N-1 先留空，稍后换成 Dirichlet 行）
    # a0[i] 乘 T_{i-1}，用面 r_{i-1/2} = rf[i]；c0[i] 乘 T_{i+1}，用面 r_{i+1/2} = rf[i+1]
    a0 = np.zeros(nr); c0 = np.zeros(nr)
    a0[1:] = alpha * rf[1:nr] / (rc[1:] * dr * dr)
    c0[:-1] = alpha * rf[1:nr] / (rc[:-1] * dr * dr)
    b0 = -(a0 + c0)
    n = nr
    store = sorted(store or [])
    out_t, out_prof = [], []
    k = 0
    x = np.full(n, float(T))
    t = 0.0
    # solve_banded 布局：ab[u+i-j, j] = A[i,j]。u=1 ⇒ 上对角在 ab[0]、下对角在 ab[2]。
    iL, iD, iU = 2, 1, 0
    while t < tmax - 1e-12:
        h = min(dt, tmax - t)
        tw_new = min(T0 + beta * (t + h), tmax_at)
        # 显式半边
        b = x + 0.5 * h * (a0 * np.roll(x, 1) + b0 * x + c0 * np.roll(x, -1))
        b[0] = x[0] + 0.5 * h * (b0[0] * x[0] + c0[0] * x[1])          # r=0 对称
        b[n - 1] = x[n - 1]                                             # 旧壁温
        # 隐式半边 L = I - h/2*A
        lo = -0.5 * h * a0; dd = 1.0 - 0.5 * h * b0; up = -0.5 * h * c0
        lo[0] = 0.0
        # 行 n-1 换成 Dirichlet，并把 n-2 行的列 n-1 移到右端
        lo[n - 1] = 0.0; dd[n - 1] = 1.0; up[n - 1] = 0.0
        b[n - 2] -= up[n - 2] * tw_new
        up[n - 2] = 0.0
        b[n - 1] = tw_new
        ab = np.zeros((3, n))
        ab[iU, 1:] = up[:-1]
        ab[iD, :] = dd
        ab[iL, :-1] = lo[1:]
        x = solve_banded((1, 1), ab, b)
        t += h
        while k < len(store) and t >= store[k] - 1e-9:
            out_t.append(t); out_prof.append(x.copy()); k += 1
    return np.array(out_t), np.array(out_prof), rc


def T_ramp(r, t, alpha, **kw):
    """单点温度（r 标量 / 数组皆可；t 标量）。内部用短算例，仅供校验与曲线。"""
    t = float(t)
    tt, prof, rc = solve_ramp(alpha, tmax=max(t, 1e-6), store=[t], **kw)
    if not len(prof):
        return np.full_like(np.asarray(r, float), T0)
    p = prof[-1]
    return np.interp(np.asarray(r, float), rc, p)


# ── 派生量 ──────────────────────────────────────────────────────────
def area_fraction(rc, T, thr):
    """床截面上 T>thr 的**面积**占比（轴对称权重 r）。"""
    return float((rc * (T > thr)).sum() / rc.sum())


def isotherm_radius(rc, T, thr):
    """T=thr 等温线半径。

    注意方向：热量从 r=R 的壁面传入，所以 T 沿 r **递增**，
    >=thr 的区间是 [r*, R]，r* 要从轴侧数**第一个** >=thr 的点。
    （早先用 idx[-1] 取到的是最后一格，恒等于 R−dr，等于没算。）"""
    idx = np.nonzero(T >= thr)[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    if i == 0:
        return 0.0
    t0v, t1v = T[i - 1], T[i]
    if abs(t1v - t0v) < 1e-12:
        return float(rc[i])
    return float(rc[i - 1] + (thr - t0v) / (t1v - t0v) * (rc[i] - rc[i - 1]))


# ── 可选：读 LBM 快照 ───────────────────────────────────────────────
def load_lbm(run):
    dirn = os.path.join("runs", run)
    if not os.path.isdir(dirn):
        print(f"[warn] 没有目录 {dirn}，只出解析解")
        return None
    pat = re.compile(r"^full_snap_(\d+)\.npz$")
    files = sorted((int(pat.match(f).group(1)), f) for f in os.listdir(dirn) if pat.match(f))
    if not files:
        print(f"[warn] {dirn} 里没有 full_snap_*.npz，只出解析解")
        return None
    snaps = []
    for _, f in files:
        d = np.load(os.path.join(dirn, f))
        s = np.asarray(d["solid"], dtype=np.float64)
        nr, nz = s.shape
        dx = float(os.environ.get("LBM_QZ_DX", LZ / nz))
        if "sp_wood" in d.files:
            wood = np.asarray(d["sp_wood"], dtype=np.float64)
            jz = np.nonzero(wood.max(axis=0) > 0.0)[0]
        else:
            jz = np.array([], dtype=int)
        jm = int(jz[len(jz) // 2]) if jz.size else nz // 2
        snaps.append({
            "t": float(d["t_phys"]), "dx": dx, "jm": jm,
            "r": (np.arange(nr) + 0.5) * dx,
            "solid": s[:, jm],
            "bed": s[:, jm] > 0.0,
            "TS": V_REF + np.asarray(d["TS"][:, jm], dtype=np.float64) * V_SCALE,
            "TF": V_REF + np.asarray(d["TF"][:, jm], dtype=np.float64) * V_SCALE,
        })
    print(f"[lbm] {run}: {len(snaps)} 快照，末态 t={snaps[-1]['t']:g}s，"
          f"DX={snaps[-1]['dx']*1e3:g}mm，床行 j={snaps[-1]['jm']}")
    return snaps


def main():
    run = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv else None
    snaps = load_lbm(run) if run else None

    # ── 快照时刻统一（LBM 与解析同一批 t）────────────────────────────
    ts_tab = [1200.0, 1800.0, 2400.0]
    ts_store = sorted(set(ts_tab) | set(np.linspace(0.0, TM, 97).round(3).tolist()))
    ts_store = [0.001] + [t for t in ts_store if t > 0.0]
    results = {}
    print(f"\n壁面 {RATE_KMIN:g} K/min（{BETA:.5f} K/s），{T0:g}->{TMAX:g} K，"
          f"ramp 结束 t={TM:g}s，床半径 R={R_BED*1e3:g}mm")
    for alpha, lab, _ in ALPHAS:
        tt, prof, rc = solve_ramp(alpha, store=ts_store)
        results[alpha] = {"t": tt, "prof": prof, "rc": rc, "lab": lab}
        # 准稳态校验：轴心滞后应等于 beta*R^2/(4*alpha)
        lag_pred = BETA * R_BED ** 2 / (4.0 * alpha)
        t_axis_end = prof[-1][0]
        lag_meas = min(T0 + BETA * tt[-1], TMAX) - t_axis_end
        print(f"  alpha={alpha:.2e}  R^2/(4a)={R_BED**2/(4*alpha):6.0f}s  "
              f"轴心滞后 预测 {lag_pred:6.1f}K / 实测 {lag_meas:6.1f}K  "
              f"({'OK' if abs(lag_pred-lag_meas) < 0.03*lag_pred else '偏差大（瞬态未衰完）'})")

    # ── 表格 ────────────────────────────────────────────────────────
    print(f"\n{'alpha':>9s}{'R^2/a':>8s}"
          f"{'T轴@1200':>10s}{'T轴@1800':>10s}{'T轴@2400':>10s}{'轴滞后':>8s}"
          f"{'轴到700K':>10s}{'|  700K 锋面@1200/1800/2400 [mm]':>34s}{'>700K面积':>11s}")
    for alpha, lab, _ in ALPHAS:
        R = results[alpha]
        tt, prof, rc = R["t"], R["prof"], R["rc"]
        ax_prof = prof[:, 0]
        i12 = int(np.argmin(np.abs(tt - 1200.0)))
        i18 = int(np.argmin(np.abs(tt - 1800.0)))
        a_end = ax_prof[-1]
        hit = np.nonzero(ax_prof >= 700.0)[0]
        t700 = f"{tt[hit[0]]:.0f}s" if hit.size else "未到达"
        fr = [isotherm_radius(rc, prof[i], 700.0) * 1e3 for i in (i12, i18, len(tt) - 1)]
        frs = "".join(f"{'  —  ' if not np.isfinite(v) else f'{v:9.1f}'}" for v in fr)
        print(f"{alpha:9.2e}{R_BED**2/alpha:8.0f}"
              f"{ax_prof[i12]:10.1f}{ax_prof[i18]:10.1f}{a_end:10.1f}"
              f"{TMAX-a_end:8.1f}{t700:>10s}"
              f"{'|':>3s}{frs}"
              f"{100*area_fraction(rc, prof[-1], 700.0):10.1f}%")

    # ── 半径敏感性：时间 ∝ R²，这是唯一便宜的杠杆 ──────────────────
    # 口径：α=1.6e-7、同样 20K/min、床高不变。准稳态下轴心滞后恒为
    # βR²/(4α)，所以"轴心滞后 < 50K"近似等价于"床跟得上"。
    alpha0 = 1.6e-7
    print(f"\n半径敏感性（α={alpha0:.1e}，20K/min，ramp 到 {TMAX:.0f}K）："
          f"轴心滞后 ≈ βR²/(4α)")
    print(f"{'R[mm]':>7s}{'床直径':>8s}{'R^2/(4a)':>10s}{'准稳态滞后':>11s}"
          f"{'T轴@2400':>10s}{'轴到700K':>10s}")
    for Rmm in (24.0, 18.0, 12.0, 8.0, 5.0):
        R = Rmm * 1e-3
        lag = BETA * R * R / (4.0 * alpha0)
        _t2, _p2, _ = solve_ramp(alpha0, R=R, nr=max(60, int(Rmm * 10)),
                                 store=np.linspace(0, TM, 121).round(3).tolist())
        axis_end = _p2[-1][0] if len(_p2) else float("nan")
        hit = np.nonzero(_p2[:, 0] >= 700.0)[0]
        t700 = f"{_t2[hit[0]]:.0f}s" if hit.size else "未到达"
        print(f"{Rmm:7.0f}{2*Rmm:7.0f}mm{R*R/(4*alpha0):10.0f}s{lag:11.1f}K"
              f"{axis_end:10.1f}{t700:>10s}")

    # ── 图 ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))
    tgrid = np.linspace(0.0, TM, 200)

    ax = axes[0][0]
    ax.plot(tgrid, np.minimum(T0 + BETA * tgrid, TMAX), "k--", lw=1.6, label="壁面 T_w")
    for alpha, lab, c in ALPHAS:
        R = results[alpha]
        ax.plot(R["t"], R["prof"][:, 0], "-", color=c, lw=2.0, label=f"轴心 a={alpha:.1e}")
        ax.plot(R["t"], [np.interp(12e-3, R["rc"], p) for p in R["prof"]], ":",
                color=c, lw=1.3, alpha=.9)
    ax.axhline(700.0, color="0.6", lw=0.9, ls="-.")
    ax.text(30, 712, "700 K（热解显著起始）", fontsize=8, color="0.35")
    ax.set_xlabel("t [s]"); ax.set_ylabel("T [K]")
    ax.set_title("轴心（实线）/ r=12mm（点线）vs 壁面 ramp", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(alpha=.3)

    ax = axes[0][1]
    ax2 = ax.twinx()
    for alpha, lab, c in ALPHAS:
        R = results[alpha]
        rad = [isotherm_radius(R["rc"], p, 700.0) * 1e3 for p in R["prof"]]
        ax.plot(R["t"], rad, "-", color=c, lw=2.0, marker=".", ms=5,
                label=f"a={alpha:.1e}")
        ax2.plot(R["t"], [100 * area_fraction(R["rc"], p, 700.0) for p in R["prof"]],
                 "--", color=c, lw=1.1, alpha=.75)
    ax2.set_ylabel("截面 >700K 面积占比 [%]（虚线）")
    ax.set_xlabel("t [s]"); ax.set_ylabel("700K 等温线半径 [mm]（实线）")
    ax.set_title("热透深度：锋面半径 / 面积占比", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=.3)

    ax = axes[1][0]
    for alpha, lab, c in ALPHAS:
        R = results[alpha]
        ax.plot(R["rc"] * 1e3, R["prof"][-1], "-", color=c, lw=2.0,
                label=f"a={alpha:.1e}")
        ax.fill_between(R["rc"] * 1e3, T0, R["prof"][-1], color=c, alpha=.07)
    ax.axhline(700.0, color="0.6", lw=0.9, ls="-.")
    ax.set_xlabel("r [mm]"); ax.set_ylabel("T [K]")
    ax.set_title(f"t={TM:.0f}s（ramp 结束）径向剖面", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right"); ax.grid(alpha=.3)

    ax = axes[1][1]
    if snaps:
        for s in snaps:
            m = s["bed"] & (s["r"] < R_BED)
            ax.plot(s["r"][m] * 1e3, s["TS"][m], "-", color="C3", lw=1.0, alpha=.35)
        sN = snaps[-1]
        m = sN["bed"] & (sN["r"] < R_BED)
        ax.plot(sN["r"][m] * 1e3, sN["TS"][m], "-", color="C3", lw=2.6,
                label=f"LBM TS t={sN['t']:g}s")
        ax.plot(sN["r"][m] * 1e3, sN["TF"][m], ":", color="C0", lw=1.6, label="LBM TF")
        for alpha, lab, c in ALPHAS:
            R = results[alpha]
            ax.plot(R["rc"] * 1e3, R["prof"][-1], "--", color=c, lw=1.0, alpha=.6)
        ax.legend(fontsize=8)
    else:
        ax.axis("off")
        ax.text(.5, .62, "LBM 曲线待生产腿完成", ha="center", va="center",
                fontsize=13, color="0.30")
        ax.text(.5, .44, "python scripts/experiments/ax_bed_ramp_duhamel.py "
                "--run qz350_bed_ramp20",
                ha="center", va="center", fontsize=8, color="0.5")
        R1 = results[ALPHAS[1][0]]
        p1 = R1["prof"][-1]
        fr1 = isotherm_radius(R1["rc"], p1, 700.0) * 1e3
        ax.text(.5, .24, f"解析预期（a={ALPHAS[1][0]:.1e}）：\n"
                f"t={TM:.0f}s 轴心 {p1[0]:.0f} K / 壁 {TMAX:.0f} K，滞后 {TMAX-p1[0]:.0f} K\n"
                + (f"700 K 锋面已到轴心（≥700K 占 "
                   f"{100-area_fraction(R1['rc'], p1, 700.0)*100:.0f}%）"
                   if fr1 < 1e-9 else
                   f"700 K 锋面停在 r={fr1:.1f}mm，轴心仍 {p1[0]:.0f} K"),
                ha="center", va="center", fontsize=9.5, color="0.35", linespacing=1.9)
        ax.set_title("LBM 径向剖面叠解析解（待跑）", fontsize=10)
    ax.set_xlabel("r [mm]"); ax.set_ylabel("T [K]")
    if snaps:
        ax.set_title("LBM 径向剖面叠解析解", fontsize=10)
    ax.grid(alpha=.3)

    fig.suptitle(f"床段 20 K/min 升温解析基线（R={R_BED*1e3:g}mm；"
                 f"轴心滞后 = beta*R^2/(4a)，与 t 无关）", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = f"scripts/experiments/bed_ramp20_duhamel{('_' + run) if run else ''}.png"
    fig.savefig(out, dpi=135)
    print(f"\n[fig] {out}")


if __name__ == "__main__":
    main()
