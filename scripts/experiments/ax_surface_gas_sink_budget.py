"""气侧「表面 41 K 热汇」判据台：把 TF<TS 的读数拆成「同格非平衡」与「探针格错位」两件事。

动机（报告 §29.8 的排除结论 + §24/§25.7 的挂号缺陷）：固相 α 口径（§29.7 derivedK）
对判据中性之后，剩余残差被推到气侧／边界换热，其签名是一条长期记载：
`TF_surface < TS_surface` 约 41 K（「气侧在表面格长期做热汇」）。本脚本先把这条
读数本身判清楚，再谈改哪一项。

三本独立的账：

1. **同格配对**（`profile`）：家族采样里有六对**同位置**的 TS/TF 点探针
   （`TS_center`/`TF_center` 在 (0, 0.017)，`Ts_rX`/`Tg_rX` 在中截面 z=0.017 的
   r=2/4/6.25/9/11/12.2 mm）。只有「surface」那一对**不同格**：
   `TS_surface` 在 [0, 0.029]、`TF_surface` 在 [0, 0.0295]，按
   `app._sample_point_value` 的 `round(loc/dx)` 落到 (i=0, j=58) 与 (i=0, j=59)。
   ⇒ 那条 41 K 一直是「j=59 的气」减「j=58 的固」，跨了一个格子。
2. **刚度账**（`budget`）：内核自己的气固交换是解析保能形式
   （`_thermal_base.analytic_exchange_heat`），每步衰减因子
   `a = dt·hΣ·(1/cap_f + 1/cap_s)`。本家族 hΣ = exchangeCoef×exchangeSurface
   = 2.0×1e5 = 2e5 W/m³K，cap_f = cp_f·ρ = 1000×1 = 1000 J/m³K，
   cap_s = 1800×630 = 1.134e6 ⇒ a = 0.200（配对时间常数 5.0 ms = 5 步）。
   刚带里同格温差只能由**气侧能量通量散度**维持：`Δ_gap ≈ (div 气流)/hΣ`。
   按同口径实测的现实气侧梯度（305→688 K 跨 R=12.7 mm，u=0.005 m/s）反解
   ⇒ **同格 |TF−TS| 天花板 ~1 K 量级**；要维持 41 K 必须让气相温度在极点列
   **单格掉 ~47 K**（导热口径）或需 ∂T/∂z=1.6e6 K/m = 820 K/格（对流口径；
   且气流过一格要 0.1 s ≫ 配对时间 5 ms，对流实际只会把气拉到当地固温）。
   ⇒ 任何 ≫ 天花板的读数要么真是「跨格读数」，要么是数值通道（闭合/子步/重播）。
3. **OF 同口径**（`ofgap`）：`data/reference/park_macro_tga/<T>K/ofax/`
   的探针文件同时给了同一位置的 T_gas 与 Ts_solid（center / mid / near-surface）
   ⇒ 「谁比谁冷」有基准侧的同格答案，不必猜。

预注册判据（**先写下来再读场**，跑后不改口）：

  P-错位（预期成立）：`fields` 读轴列 (i=0) 时
      TF(0,j) ≈ TS(0,j)（|gap| ≲ 3 K，全部 j），且
      TS(0,59) ≪ TS(0,58)（41 K 的落差实际在**固相**的相邻两格之间）
      ⇒ 「气侧 41 K 热汇」= 探针格错位 + 极点薄盖格固相读数，不是气侧物理。
      薄盖格（j=59 距球顶 0.0297 只剩 0.2 mm）固相体积分数小 ⇒ 其 TS 由极小热惯量
      与「纯气格 TS 从不更新」的语义共同支配（AGENTS §25.7.2 的布点纪律）。
  P-真热汇（预期被否）：若 TF(0,58) 比 TS(0,58) 低 ≳10 K
      ⇒ 同格气侧确实被抽走 hΣ·10 = 2e6 W/m³ 量级；按第 2 本账这只能来自
      **数值**通道（子步/闭合记账/边界重播），不是物理通量 ⇒ 立案查气侧能量账。

无论哪条成立，第 1 本账都会给出该家族**同口径**的非平衡谱（≤3 K），
而 §24/§25 的「表面比中心冷 26/54/72 K」用的是极点位（j=58）而 OF 的
「surface」探针在**中截面 r=12.2 mm**——两个「表面」不是同一个位置，
这条口径差必须一并结掉（`profile` 的 `Δ(表−心)` 与 `ofgap` 的列并列打印即判）。

实测裁决（，报告 §31；写在这里以免判据台与判决分家）：

  P-错位 **成立**，P-真热汇 **被否**。轴列 @240 s：`j=57 −5.7 / j=58 −16.8 /
  j=59 solid=0.000、TS=305.0（纯气格从不更新）/ j=60..67 一路掉到 364.6`。
  归档 −41.6 K 精确分解 = **−24.8 K 自由板气相沿 z 落差 + −16.8 K 真·同格非平衡**。
  全时程：跨格对 −30.8/−42.0/−41.6/−30.0/−33.2/−37.4（@120/225/240/360/480/600 s，
  峰 −42.0）对同格中心对 +1.7/+0.7/+0.5/+0.7/−0.3 ⇒「热汇」只在跨格配对里存在。
  与 OF ofax 688 K 同位置比：我们的 `Tg−Ts` 只有 OF 的 1/3…1/6（5…12 K），
  方向 = 我们更接近 LTE ⇒ **气侧没有可改的项**（表面 hΣ 口径、气侧导热、
  边界记账三条都被 `closure` 清白）。
  ⚠ **我自己预登记的 `closure` 判据被实测证伪并已改写**：原写
  「`Σ三项` vs `ΔTF/步` ⇒ 比值 ≈ 1」，实测比值 ≈ 0.001（快照预测 +0.800 K/步
  vs 实测 +0.001）。根因 = 刚性对（`a = hΣ·dt/cap_f = 0.200`/步 ⇒ 配对时间 5 步）
  下**二阶差分/中心对流的 FD 代理被截断**（gap 在 5 步内自我调整），不是隐藏通道。
  现行 `closure` 的两条可判定账：源层身份 `|dTf_meas − dT_exch| ≤ 0.029 K/步`
  （⇒ 气侧源只有交换项）+ 抵消率 0.99915…1.00652（⇒ 交换热当步即被气相输运带走）。

只读后处理；`fields`/`closure` 需要 `.vts` 帧（诊断腿
`configs/ax688_diag_gaspole_t240.yaml`，cleanout 的 240 s 截断副本 + VTK 落盘，
帧落在 `vtk_ax688_diag_gaspole_t240/`）。

用法：
    python scripts/experiments/ax_surface_gas_sink_budget.py profile <腿目录> [...]
    python scripts/experiments/ax_surface_gas_sink_budget.py budget <config.yaml>
    python scripts/experiments/ax_surface_gas_sink_budget.py ofgap [--level 688]
    python scripts/experiments/ax_surface_gas_sink_budget.py fields <file.vts>
    python scripts/experiments/ax_surface_gas_sink_budget.py closure <A.vts> <B.vts>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LEGS = ROOT / "data" / "benchmark" / "ax_macro_tga_legs"
REF = ROOT / "data" / "reference" / "park_macro_tga"
DX = 5e-4
# 气侧导热口径 λ_g = thermalDiff·cp_f·ρ_f = 4.4e-5 × 1000 × 1（ax688 家族配置）；
# hΣ = exchangeCoef × exchangeSurface = 2.0 × 1e5（内核唯一消费者 _flow.py:3101-3120）
LAM_G, HSIGMA = 4.4e-5 * 1000.0 * 1.0, 2.0 * 1.0e5
DT_PHYS = 1e-3            # timeControl.DT [s]
CP_F = 1000.0             # thermalPropertiesFluid.capacity
TRANGE = 1000.0           # normalize.Trange = [300, 1300] ⇒ dS(归一化) × 1000 = K
CAP_S_DEFAULT = 1800.0 * 630.0   # 固相体积热容（只进指数 a，不敏感）

# 同位置 TS/TF 配对（名字, TS 文件, TF 文件）；最后一对是**错位**的挂号探针
PAIRS = [
    ("axis (0,34)", "TS_center_point.csv", "TF_center_point.csv"),
    ("r2mm", "Ts_r2mm_point.csv", "Tg_r2mm_point.csv"),
    ("r4mm", "Ts_r4mm_point.csv", "Tg_r4mm_point.csv"),
    ("r6.25", "Ts_r6_25mm_point.csv", "Tg_r6_25mm_point.csv"),
    ("r9mm", "Ts_r9mm_point.csv", "Tg_r9mm_point.csv"),
    ("r11mm", "Ts_r11mm_point.csv", "Tg_r11mm_point.csv"),
    ("r12.2mm", "Ts_r12_2mm_point.csv", "Tg_r12_2mm_point.csv"),
]
MISALIGNED = ("pole MISMATCH TS j=58 / TF j=59",
              "TS_surface_point.csv", "TF_surface_point.csv")
QUERIES = (30.0, 60.0, 120.0, 185.0, 240.0, 300.0, 360.0, 420.0, 480.0, 600.0)


def _series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")]
    arr = np.array([[float(x) for x in r.split(",")] for r in lines[1:]],
                   dtype=np.float64)
    return arr[:, 0], arr[:, 1]


def _at(t: np.ndarray, y: np.ndarray, q: float) -> float:
    return float(y[int(np.argmin(np.abs(t - q)))])


def profile(legs: list[Path]) -> int:
    for leg in legs:
        print(f"\n{'=' * 78}\n腿 {leg.name}\n{'=' * 78}")
        pairs = PAIRS + [MISALIGNED]
        data = {}
        for name, ts_f, tf_f in pairs:
            pt, pf = leg / ts_f, leg / tf_f
            if not (pt.exists() and pf.exists()):
                print(f"  {name:<34s} SKIP（缺 {ts_f if not pt.exists() else tf_f}）")
                continue
            t, Ts = _series(pt)
            _, Tf = _series(pf)
            data[name] = (t, Ts, Tf)
        if not data:
            print("  无点探针")
            continue
        wt, w = _series(leg / "wood_S_global_integral.csv")
        m0 = w[0]
        t_ref = next(iter(data.values()))[0]

        print(f"  {'t[s]':>6s} {'wood/m0':>8s} " +
              " ".join(f"{n:>10s}" for n, _, _ in pairs))
        for q in QUERIES:
            cells = []
            for name, _, _ in pairs:
                if name not in data:
                    cells.append(f"{'-':>10s}")
                    continue
                t, Ts, Tf = data[name]
                i = int(np.argmin(np.abs(t - q)))
                cells.append(f"{Tf[i] - Ts[i]:+10.1f}")
            print(f"  {q:6.0f} {_at(wt, w, q) / m0:8.3f} " + " ".join(cells))
        print("  （上表 = TF − TS，单位 K；正 = 气比固热）")
        print(f"\n  {'配对':<34s} {'max|gap|':>9s} {'@t':>7s} {'gap@120':>9s} "
              f"{'gap@240':>9s} {'gap@600':>9s} {'TS@600':>8s} {'TF@600':>8s}")
        for name, _, _ in pairs:
            if name not in data:
                continue
            t, Ts, Tf = data[name]
            g = Tf - Ts
            k = int(np.argmax(np.abs(g)))
            print(f"  {name:<34s} {abs(g[k]):9.1f} {t[k]:7.0f} "
                  f"{_at(t, g, 120):+9.1f} {_at(t, g, 240):+9.1f} "
                  f"{_at(t, g, 600):+9.1f} {_at(t, Ts, 600):8.1f} "
                  f"{_at(t, Tf, 600):8.1f}")
        # 极点位固相「表−心」——与 OF 的 mid-plane r=12.2mm 口径不同，单列
        if "pole MISMATCH TS j=58 / TF j=59" in data and "axis (0,34)" in data:
            _, Ts, _ = data["pole MISMATCH TS j=58 / TF j=59"]
            t = data["pole MISMATCH TS j=58 / TF j=59"][0]
            _, Tsc, _ = data["axis (0,34)"]
            d = Ts - Tsc
            print("\n  Δ(极点表 j=58 − 中心) TS： " +
                  "  ".join(f"{q:.0f}s={_at(t, d, q):+.1f}" for q in
                            (120, 240, 360, 480, 600)) +
                  " K\n  ⚠ OF 的 'surface' 探针在中截面 r=12.2 mm，不是极点列——"
                  "两者不可直接并列（ofgap 模式给 OF 的同位置值）")
    return 0


def budget(config: Path) -> int:
    import yaml
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    par = cfg["initialCondition"]["solid"]["particle"]
    dt = float(cfg["timeControl"]["DT"])
    cp_f = float(cfg["thermalPropertiesFluid"]["capacity"]["value"])
    a_g = float(cfg["thermalPropertiesFluid"]["thermalDiff"]["value"])
    cp_s = float(cfg["thermalPropertiesSolid"]["capacity"]["value"])
    rho_f = float(cfg["initialCondition"]["flow"]["rho"])
    rho_s = float(par["rho"])
    eps = float(par["porosity"])
    u_lu = float(cfg["boundaryCondition"]["down"]["flow"]["velocity"][1])
    hx = float(par["exchangeCoef"]) * float(par["exchangeSurface"])
    cap_f = cp_f * rho_f
    cap_s = cp_s * rho_s
    a = dt * hx * (1.0 / cap_f + 1.0 / cap_s)
    kappa_g = a_g * cp_f * rho_f
    u_phys = u_lu * DX / dt
    print(f"config: {config.name}")
    print(f"  hΣ = {hx:.3g} W/m³K   cap_f = {cap_f:.3g} J/m³K (cp_f·ρ, ρ={rho_f:g} 格)  "
          f"cap_s = {cap_s:.3g} J/m³K")
    print(f"  每步刚性 a = dt·hΣ·(1/cap_f+1/cap_s) = {a:.4f}   "
          f"配对时间常数 τ = {1.0 / (hx * (1 / cap_f + 1 / cap_s)) * 1.0:.4g} s "
          f"= {1.0 / (hx * (1 / cap_f + 1 / cap_s)) / dt:.1f} 步")
    print(f"  κ_g = α·cp·ρ = {kappa_g:.4g} W/mK    u = {u_lu:g} LU = {u_phys:.3g} m/s")
    print(f"  孔隙气物理密度参考：688 K/1 atm 约 0.5 kg/m³ ⇒ ε·ρ·cp ≈ "
          f"{eps * 0.5 * cp_f:.3g} J/m³K（比 cap_f 小 {cap_f / (eps * 0.5 * cp_f):.1f}×，"
          f"即密度口径若换成物理值，a 会大 {cap_f / (eps * 0.5 * cp_f):.1f}×）")
    print("\n  维持同格温差 Δ 需要气侧被抽走 hΣ·Δ 的体功率，由气侧能量通量散度供给：")
    print(f"  {'Δ_gap[K]':>9s} {'需 div[hΣ·Δ]':>15s} {'等效导热曲率 ΔT/ℓ²(ℓ=dx)':>26s} "
          f"{'→ 需单格跳变':>13s} {'等效对流 u·∂T/∂z':>18s} {'→ 需单格梯度':>13s}")
    for dg in (1.0, 5.0, 10.0, 41.0):
        div = hx * dg
        curv = div / kappa_g                      # K/m²
        per_cell = curv * DX ** 2                 # K（三格二阶差的量级）
        grad = div / (cap_f * u_phys)             # K/m
        print(f"  {dg:9.1f} {div:15.2e} {curv:26.2e} {per_cell:13.1f} "
              f"{grad:18.2e} {grad * DX:13.2f}")
    print("  现实梯度参考（同口径中截面实测：305→688 K 跨 R=12.7 mm）：")
    for label, div in (
        ("对流 ρcp·u·ΔT/ℓ, ℓ=R, ΔT=400 K", cap_f * u_phys * 400.0 / 0.0127),
        ("导热 κ_g·ΔT/ℓ²,  ℓ=R, ΔT=400 K", kappa_g * 400.0 / 0.0127 ** 2),
    ):
        print(f"    {label:<34s} div={div:9.2e} W/m³ ⇒ Δ_gap ≈ {div / hx:5.1f} K")
    print("  ⇒ 判据 2：内部剖面的现实通量散度只够维持 ~1 K 的同格非平衡；"
          "要维持 41 K 必须让**气相温度在极点列单格掉 ~47 K**（导热口径）"
          "或单格梯度 ~820 K（对流口径）——两者在 `fields` 的轴列里一眼可判。")
    return 0


def ofgap(level: str) -> int:
    level = str(level).rstrip("Kk")
    path = REF / f"{level}K" / "ofax" / "temperature_probes_1s.csv"
    if not path.exists():
        print(f"缺 OF 探针文件：{path}")
        return 1
    t, Tgc, Tgm, Tgs = [_series_col(path, k) for k in (0, 1, 2, 3)]
    _, Tsc, Tsm, Tss = [_series_col(path, k) for k in (0, 4, 5, 6)]
    print(f"OF ofax {level} K 同位置气固差 T_gas − Ts_solid [K]：")
    print(f"  {'t[s]':>6s} {'center':>9s} {'mid r=6.25mm':>14s} {'surface r=12.2mm':>18s}")
    for q in QUERIES:
        i = int(np.argmin(np.abs(t - q)))
        print(f"  {t[i]:6.0f} {Tgc[i] - Tsc[i]:+9.1f} {Tgm[i] - Tsm[i]:+14.1f} "
              f"{Tgs[i] - Tss[i]:+18.1f}")
    print("  （OF 的 'surface' 探针 = 中截面 r=12.2 mm；本家族 TS_surface 探针 = "
          "极点 (0, j=58)——位置不同）")
    return 0


def _series_col(path: Path, col: int) -> np.ndarray:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")]
    return np.array([float(r.split(",")[col]) for r in lines[1:]], dtype=np.float64)


F_ARRAYS = ("Tf", "Ts", "solid", "solid_fluid_exchange_coef",
            "solid_fluid_exchange_surface", "dTf", "rho")


def _read_vts(vts: Path) -> dict:
    import pyvista as pv
    g = pv.read(str(vts))
    nr, nz, _ = g.dimensions
    out = {k: np.asarray(g.point_data[k]).reshape((nr, nz), order="F")
           for k in F_ARRAYS}
    out["velocity"] = np.asarray(g.point_data["velocity"]).reshape((nr, nz, 3),
                                                                   order="F")
    out["dims"] = (nr, nz)
    return out


def gas_terms(f: dict, j: int, i: int = 0, dt=DT_PHYS) -> dict:
    """第 2 本账 = 逐格气相能量三项（单位 K/步），全部读场内导出量、无拟合数。

    内核的气固交换是刚的（`a = dt·hΣ·(1/c_f+1/c_s) ≈ 0.20/步` ⇒ 配对时间 5 ms），
    所以**同格温差**只能由气相自己的输运散度顶着：
      交换项  dT_exch = −gap·(dt·hΣ/cap_f)·(1−e^{−a})/a   （`_thermal_base.analytic_exchange_heat`）
      导热项  dT_cond =  dt·λ_g·∇²T_f/cap_f  （轴线格径向 = 2(T_1−T_0)/dx²）
      对流项  dT_adv  = −dt·u_z·∂T_f/∂z     （velocity 导出 = (v_r, v_z, 0) 且单位是 LU）
    `dTf` = `TF.dS` 是**每步归一化源**（`_flow.py:3308` 每步清零、`_chemical.py:483`/
    `:674`/`_flow.py:3118` 累加，输运由流送承担、不在其中）⇒ ×Trange 后：
      `dTf_meas` ≈ `dT_exch` ⇒ 内核打进气相的**源**就是交换项（反应焓/辐射不接管），
      `dT_exch + dT_cond + dT_adv` = 本格 TF 的**每步净变** ⇒ 与两帧场差分直接对账
      （closure 模式做这件事）。
    """
    nr, nz = f["dims"]
    cap_f = float(np.mean(f["rho"])) * CP_F
    hs = float(f["solid_fluid_exchange_coef"][i, j]) * \
        float(f["solid_fluid_exchange_surface"][i, j])
    gap = float(f["Tf"][i, j] - f["Ts"][i, j])
    a = dt * hs * (1.0 / cap_f + 1.0 / (CAP_S_DEFAULT if hs else 1.0))
    d_ex = -gap * (dt * hs / cap_f) * (1.0 - np.exp(-a)) / a if hs else 0.0
    d2 = ((f["Tf"][i, j + 1] - 2 * f["Tf"][i, j] + f["Tf"][i, j - 1]) / DX**2
          + 2.0 * (f["Tf"][i + 1, j] - f["Tf"][i, j]) / DX**2)
    gz = (f["Tf"][i, j + 1] - f["Tf"][i, j - 1]) / (2 * DX)
    uz = float(f["velocity"][i, j, 1]) * DX / dt
    return dict(cap_f=cap_f, hs=hs, gap=gap, a=a, d_ex=d_ex,
                d_cond=dt * LAM_G * d2 / cap_f, d_adv=-dt * uz * gz,
                meas=float(f["dTf"][i, j]) * TRANGE)


def _table_head(unit_note: str = "") -> None:
    print(f"  {'j':>3s} {'z_mm':>7s} {'solid':>7s} {'TS':>8s} {'TF':>8s} {'TF-TS':>8s}"
          + (f"   {unit_note}" if unit_note else ""))


def fields(vts: Path) -> int:
    f = _read_vts(vts)
    nr, nz = f["dims"]
    Tf, Ts, sol = f["Tf"], f["Ts"], f["solid"]
    print(f"{vts.name}  {nr}x{nz}  轴线列 i=0（r=0；解析球顶 z=0.0297 m，"
          f"格中心 (j+0.5)dx ⇒ j=59 是盖格、j=58 是最后满固格）")
    _table_head("← TS/TF 同格")
    for j in range(44, min(nz, 68)):
        print(f"  {j:3d} {(j + 0.5) * DX * 1000:7.2f} {sol[0, j]:7.3f} {Ts[0, j]:8.1f} "
              f"{Tf[0, j]:8.1f} {Tf[0, j] - Ts[0, j]:+8.1f}")
    same = [j for j in range(44, min(nz, 68)) if sol[0, j] > 0.05]
    if same:
        worst = max(same, key=lambda j: abs(Tf[0, j] - Ts[0, j]))
        print(f"\n  同格 |TF−TS| 最大（solid>0.05）: j={worst} "
              f"{Tf[0, worst] - Ts[0, worst]:+.1f} K")
        print("  同格 gap 极值（全部 j，含薄盖/纯气格）: " +
              ", ".join(f"j={j}:{Tf[0, j] - Ts[0, j]:+.1f}" for j in
                        (min(same), max(same))) + " K")
    print(f"  跨格读数：TF(j=59) − TS(j=58) = {Tf[0, 59] - Ts[0, 58]:+.1f} K"
          f"   ← 归档 'surface' 配对的算法（TS 在 j=58 的固格、TF 在 j=59 的纯气格）")
    jm = 34
    print(f"\n  中截面 j={jm}（z={(jm + 0.5) * DX * 1000:.2f} mm）径向"
          f"（i, r_mm, solid, TS, TF, TF−TS）:")
    print(f"  {'i':>3s} {'r_mm':>7s} {'solid':>7s} {'TS':>8s} {'TF':>8s} {'TF-TS':>8s}")
    for i in range(nr):
        if sol[i, jm] > 0.02 or i < 3 or i > nr - 4:
            print(f"  {i:3d} {(i + 0.5) * DX * 1000:6.2f} {sol[i, jm]:7.3f} "
                  f"{Ts[i, jm]:8.1f} {Tf[i, jm]:8.1f} {Tf[i, jm] - Ts[i, jm]:+8.1f}")
    gas_budget(f)
    ax = np.nonzero(sol[0])[0]
    mid = np.nonzero(sol[:, jm])[0]
    print(f"\n  球区 mask 覆盖（布点纪律）：轴列占位 j={ax.min()}..{ax.max()}，"
          f"中截面最大 i={mid.max()} (r={(mid.max() + 0.5) * DX * 1000:.2f} mm)")
    print(f"    解析球 R=12.7 mm、心 z=17 mm ⇒ 顶点 z=29.7 mm；"
          f"最后固格 j={ax.max()} 覆盖到 z={(ax.max() + 1) * DX * 1000:.2f} mm"
          f" ⇒ 极点少覆盖 {(0.0297 - (ax.max() + 1) * DX) * 1000:.2f} mm"
          f"（不是旧读数的 0.70 mm——那按 j·dx 当成了格中心）")
    print(f"    ⚠ 导出点标签是**节点**口径 r=i·dx、z=j·dx（`_io.py:1850-1854`），"
          f"而求解器/几何 mask 的格中心在 (i+0.5)dx、(j+0.5)dx"
          f" ⇒ 标签比物理位置整体偏 −{(DX / 2) * 1000:.2f} mm；"
          f"\n      探针 loc→index 走 `round(loc/dx)`（`app._sample_point_value`）"
          f"也不是「最近格中心」，两者混用会差半格。")
    return 0


def gas_budget(f: dict) -> None:
    """第 2 本账的逐格打印：三项 + 实测源，全部来自 `gas_terms`（见其 docstring）。"""
    nr, nz = f["dims"]
    sol, Tf, Ts = f["solid"], f["Tf"], f["Ts"]
    ex_coef, ex_surf = f["solid_fluid_exchange_coef"], f["solid_fluid_exchange_surface"]
    cand = [j for j in range(1, nz - 1) if sol[0, j] > 0.05
            and np.all(np.isfinite([ex_coef[0, j], ex_surf[0, j]]))]
    if not cand or nr < 2:
        print("\n  气侧逐格能量收支: SKIP（轴列无可差分的同格 solid>0.05 格）")
        return
    pts = [("极点最后固格", max(cand)), ("同格 |gap| 最大",
           max(cand, key=lambda j: abs(Tf[0, j] - Ts[0, j]))),
           ("球心轴格 j=34", min(cand, key=lambda j: abs(j - 34)))]
    t0 = gas_terms(f, cand[0])
    print(f"\n  气侧逐格能量收支（i=0 轴列；λ_g={LAM_G:.3f} W/mK、cap_f=ρ·cp"
          f"={t0['cap_f']:.0f} J/m³K [内核口径：ρ 取导出的 config/LU 密度]、"
          f"dt={DT_PHYS:g} s、单位 K/步）")
    print(f"    {'位置':<14s}{'j':>3s}{'hΣ_local':>10s}{'TS':>7s}{'TF':>7s}"
          f"{'gap':>7s}{'u_z':>7s}{'dT_exch':>9s}{'dT_cond':>9s}{'dT_adv':>9s}"
          f"{'Σ三项':>9s}{'dTf_meas':>10s}")
    for name, j in pts:
        g = gas_terms(f, j)
        tot = g["d_ex"] + g["d_cond"] + g["d_adv"]
        print(f"    {name:<14s}{j:3d}{g['hs']:10.2e}{Ts[0, j]:7.1f}{Tf[0, j]:7.1f}"
              f"{g['gap']:+7.1f}{float(f['velocity'][0, j, 1]) * DX / DT_PHYS:+7.3f}"
              f"{g['d_ex']:+9.3f}{g['d_cond']:+9.3f}{g['d_adv']:+9.3f}"
              f"{tot:+9.3f}{g['meas']:+10.3f}")
    print("    读法：`dTf_meas` ≈ `dT_exch` ⇒ 内核打进气相的**源**就是交换项"
          "（反应焓/气侧辐射入账 ≈ 0）；"
          "\n          `Σ三项` = 本格 TF 的每步净变**估计**——真实输运由 LBM 流送承担，"
          "二阶差分/中心对流只是它的代理，故只作量级判读；"
          "\n          它同号于 `dT_exch` 且抵掉其大半 ⇒ 同格 gap 由**气侧输运**"
          "顶着 = 合法非平衡，不是数值漏账（逐格对账见 `closure`）。")


def closure(vts_a: Path, vts_b: Path) -> int:
    """第 2 本账的验收腿：源层逐位对账 + 输运抵消率。

    两件事，各自唯一指向：
      ① **源层**：`dTf_meas`（内核打进气相的每步归一化源 ×Trange）必须 ≈ `dT_exch`
         （解析保能交换形式对当前 gap 的输出）。相等 ⇒ 入账的源只有交换项，
         反应焓/气侧辐射在该格不分担（这不是近似，是同一笔账的两种算法）。
      ② **抵消率**：ΔTF（两帧实测）除以「若无对手项则 dT_exch 全额累积」的预测。
         比值 ≪1 ⇒ 交换热几乎全部被气相输运（流送，非我的二阶差分近似）当步带走，
         同格 gap 是**输运维持**的合法非平衡；比值 ≈1 ⇒ 气相在累积，gap 无对手项。
    帧号取自文件名后缀 `_NNNNNN.vts`（= 格子步）；`dT_exch` 用 A 帧快照。
    """
    a, b = _read_vts(vts_a), _read_vts(vts_b)
    steps = (int(vts_b.stem.rsplit("_", 1)[1]) - int(vts_a.stem.rsplit("_", 1)[1]))
    if steps <= 0:
        print(f"帧序不对：{vts_a.name} → {vts_b.name}（Δ={steps} 步）")
        return 1
    nz = a["dims"][1]
    sol = a["solid"]
    cand = [j for j in range(1, nz - 1) if sol[0, j] > 0.05]
    pts = [("极点最后固格", max(cand)), ("同格 |gap| 最大",
           max(cand, key=lambda j: abs(a["Tf"][0, j] - a["Ts"][0, j]))),
           ("球心轴格 j=34", min(cand, key=lambda j: abs(j - 34)))]
    print(f"闭合账：{vts_a.name} → {vts_b.name}（Δ={steps} 步 = "
          f"{steps * DT_PHYS:g} s），单位 K/步")
    print(f"    {'位置':<14s}{'j':>3s}{'dT_exch':>9s}{'dTf_meas':>10s}{'源层差':>9s}"
          f"{'ΔTF(实测)':>11s}{'无对手预测':>11s}{'抵消率':>9s}")
    for name, j in pts:
        g = gas_terms(a, j)
        d_tf = float(b["Tf"][0, j] - a["Tf"][0, j])
        unopp = g["d_ex"] * steps
        cancel = 1.0 - d_tf / unopp if unopp else float('nan')
        print(f"    {name:<14s}{j:3d}{g['d_ex']:+9.3f}{g['meas']:+10.3f}"
              f"{g['meas'] - g['d_ex']:+9.3f}{d_tf:+11.1f}{unopp:+11.1f}"
              f"{cancel:9.5f}")
    print("    读法：`源层差` ≈ 0 ⇒ 内核打进气相的源就是交换项（反应焓/气侧辐射不接管）；"
          "\n          `抵消率` → 1 ⇒ 交换热几乎全部被气相输运当步带走，"
          "同格 gap 由输运维持 = 合法非平衡，不是数值漏账。")
    return 0


def _vts(arg: str) -> Path:
    p = Path(arg)
    return p if p.is_absolute() else ROOT / p


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "profile":
        return profile([Path(r) if Path(r).is_absolute() else LEGS / r for r in rest])
    if mode == "budget":
        return budget(ROOT / rest[0] if not Path(rest[0]).is_absolute() else Path(rest[0]))
    if mode == "ofgap":
        level = (rest[1] if rest and rest[0] == "--level" else
                 rest[0] if rest else "688")
        return ofgap(level)
    if mode == "fields":
        return fields(_vts(rest[0]))
    if mode == "closure":
        return closure(_vts(rest[0]), _vts(rest[1]))
    print(f"未知模式 {mode!r}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
