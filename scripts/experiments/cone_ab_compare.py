#!/usr/bin/env python
"""qz350「带锥 vs 直筒」严格 A/B 对比器（按快照目录，任意时刻）。

`scripts/experiments/analyze_qz350_cone_ab.py` 是 2026-11-08 那轮 50 s A/B 的专用分析器，
道次名与时刻都写死在里面。本脚本只吃两个 run 目录，用来复现旧结论、也用来跑新的
高温短时 A/B（例如 1100 K / 200 s）。

用法：

```bash
# 旧 50 s A/B（800 K 等温炉）
python scripts/experiments/cone_ab_compare.py \
    --a runs/qz350_cone_Afull --b runs/qz350_cone_Bfull

# 高温短时 A/B（1100 K，200 s）
python scripts/experiments/cone_ab_compare.py \
    --a runs/qz350_cone1100_A --b runs/qz350_cone1100_B

# 取指定时刻（就近匹配快照）
python scripts/experiments/cone_ab_compare.py --a ... --b ... --t 150
```

口径（写死在这里，别在调用处改）：

* 气相物种 = `sp_N2` / `sp_tar` / `sp_syngas`（**质量分数 Y**）；
  `sp_wood` / `sp_char` / `sp_intermediate` 是**固相密度 kg/m³**，不参与气相统计。
* 体元 `dV = 2πr·dx²`，`r = (i+0.5)dx`。`r` 已含一个 `dx`，**只能再乘 `dx²`**。
* char 收率 = `Σ(sp_char·dV)/Σ(sp_wood|t0·dV)`（**环体积加权**，不是逐格求和；
  逐格求和会高 0.2 pp）。
* **床段温度走 `analyze_qz350_cone_ab.py` 的口径**，否则读数与 2026-11-08 报告对不上：
  `z ∈ [180, 200] mm` 的**窗口**且 `fluid = solid < 0.95`（含石英棉 0.1 与气隙），
  不是 `solid == 0.6` 的床格集。旧版我按 `solid == 0.6` 取，床气相读出 332.27 K，
  而报告是 423.63 K —— 差别全在「窗口内所有流体格」vs「只床格」。
  两套都打出来（`*_bedwin_*` 对齐报告，`*_bedcell_*` 是床格自身），别混引。
* 出口：从轴心往外数到第一格 `solid >= 0.5` 为止的「连续气相核」
  （用 `solid < 0.95` 全列会把锥外气隙算进面积 —— 旧口径踩过，面积比虚增一倍）。
* 快照只有 `vmag`（无分量），所以流量是 `Q_proxy = Σ vmag·2πr·dx`。
  两臂同口径可比，**不要**把它当物理体积流量。
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np

GAS_SPECIES = ("N2", "tar", "syngas")
BED_SOLID = 0.6
WOOL_SOLID = 0.1


def snapshots(leg: str) -> list[str]:
    return sorted(glob.glob(os.path.join(leg, "*.npz")))


def pick(leg: str, t_target: float | None) -> str:
    files = snapshots(leg)
    if not files:
        raise SystemExit(f"{leg}: 没有快照")
    if t_target is None:
        return files[-1]
    ts = [float(np.load(f)["t_phys"]) for f in files]
    return files[int(np.argmin([abs(x - t_target) for x in ts]))]


def load(path: str) -> dict:
    d = np.load(path)
    rho = d["rho"]
    solid = d["solid"]
    nr, nz = rho.shape
    dx = 0.5e-3 if nr < 60 else 0.25e-3
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    dV = np.broadcast_to(2.0 * np.pi * r[:, None] * dx * dx, (nr, nz))
    # 快照存归一化 S，Trange=[300,1300] ⇒ T = 300 + 1000·S。
    # 在**数组层**先反归一化再取均值，与参考分析器逐位一致（先均值再乘也等价，线性）。
    TF = d["TF"] if "TF" in d.files else None
    TS = d["TS"] if "TS" in d.files else None
    sp = {k[3:]: d[k] for k in d.files if k.startswith("sp_")}
    return {
        "path": path,
        "t": float(d["t_phys"]),
        "rho": rho,
        "solid": solid,
        "fluid": solid < 0.95,
        "vmag": d.get("vmag"),
        "TF": (300.0 + 1000.0 * TF) if TF is not None else None,
        "TS": (300.0 + 1000.0 * TS) if TS is not None else None,
        "sp": sp,
        "dV": dV,
        "dx": dx,
        "r": r,
        "z": z,
        "nr": nr,
        "nz": nz,
    }


def exit_core(s: dict) -> np.ndarray:
    """出口面上从轴心到第一格 solid>=0.5 的连续气相核（布尔掩膜，长度 nr）。

    与 `analyze_qz350_cone_ab.py::exit_channel` 逐位一致：**无墙时（B 臂直筒）
    要排除最外 1 格** `n = len(col) - 1`，那是轴对称 trap 规则下 r=R 处的
    离散气隙伪影。若写成 `mask[:len(col)]`，B 的出口面积会读成 1885.74 mm²
    而不是 1809.56 mm²（虚增 4.2%，把面积比从 28.44× 稀释成 29.6×）。
    """
    col = s["solid"][:, -1]
    wall = np.flatnonzero(col >= 0.5)
    n = int(wall[0]) if wall.size else len(col) - 1
    mask = np.zeros(len(col), dtype=bool)
    mask[:n] = True
    return mask


def metrics(s: dict, wood0_dV: float, bed_z: tuple[float, float]) -> dict:
    fluid = s["fluid"]
    bed = s["solid"] == BED_SOLID
    wool = s["solid"] == WOOL_SOLID
    dV, rho, z = s["dV"], s["rho"], s["z"]
    sp = s["sp"]

    out = {
        "t": s["t"],
        "cells_gas": int(fluid.sum()),
        "cells_bed": int(bed.sum()),
        "cells_wool": int(wool.sum()),
        "cells_wall": int((s["solid"] >= 1.0).sum()),
    }

    if "char" in sp:
        out["char_yield_pct"] = 100.0 * float((sp["char"] * dV).sum() / wood0_dV) if wood0_dV else float("nan")
        out["wood_left_pct"] = 100.0 * float((sp["wood"] * dV).sum() / wood0_dV) if wood0_dV else float("nan")
        out["inter_pct"] = 100.0 * float((sp["intermediate"] * dV).sum() / wood0_dV) if wood0_dV else float("nan")
        # 质量账本用 dV 加权（sp_wood/char/intermediate 是固相 kg/m³）
        for k in ("wood", "char", "intermediate"):
            if k in sp:
                out[f"m_{k}_kg"] = float((sp[k] * dV).sum())

    if all(k in sp for k in GAS_SPECIES):
        named = sum(sp[k] for k in GAS_SPECIES)
        out["sumY"] = float((named * rho * dV)[fluid].sum() / (rho * dV)[fluid].sum())
        for k in GAS_SPECIES:
            # ΣY·V：与报告同口径（体积权，不带 rho）
            out[f"sumYV_{k}"] = float((sp[k] * dV)[fluid].sum())
        out["m_tar"] = float((rho * sp["tar"] * dV)[fluid].sum())
        out["m_syngas"] = float((rho * sp["syngas"] * dV)[fluid].sum())

    # --- 温度：报告口径（z 窗口 + fluid）---
    # 快照里的 z 是**米**；`--bed-z` 是**毫米**。混用会让窗口恒为空集，
    # 于是只打得出 bedcell 口径（旧版本就这样静默少了两行）。
    zlo, zhi = bed_z
    z_mm = z * 1e3
    win = (z_mm >= zlo) & (z_mm <= zhi)
    b3 = win[None, :] & fluid
    c3 = ((z_mm >= zlo + 7.0) & (z_mm <= zlo + 10.0))[None, :] & fluid   # 187–190 mm 床核
    for fld in ("TF", "TS"):
        arr = s.get(fld)
        if arr is None:
            continue
        if b3.any():
            out[f"{fld}_bedwin_K"] = float(arr[b3].mean())
        if c3.any():
            out[f"{fld}_bedcore_K"] = float(arr[c3].mean())
        if bed.any():
            out[f"{fld}_bedcell_K"] = float(arr[bed].mean())
        if wool.any():
            out[f"{fld}_woolcell_K"] = float(arr[wool].mean())

    v = s.get("vmag")
    if v is not None:
        core = exit_core(s)
        vv = v[:, -1][core]
        if vv.size:
            dA = 2.0 * np.pi * s["r"][core] * s["dx"]
            out["exit_rmax_mm"] = float(s["r"][core].max() * 1e3)
            out["exit_area_mm2"] = float(dA.sum() * 1e6)
            out["exit_v_peak_mm_s"] = float(vv.max() * 1e3)
            out["exit_v_mean_mm_s"] = float((vv * dA).sum() / dA.sum() * 1e3)
            out["Q_proxy_m3_s"] = float((vv * dA).sum())
            if s.get("TF") is not None:
                tf = s["TF"][:, -1][core]
                if tf.size:
                    out["TF_outlet_K"] = float(tf.mean())
    return out


def wood_reference(leg: str) -> float:
    """t=0 的 wood 总量（环体积加权），作为 char 收率的分母。"""
    files = snapshots(leg)
    if not files:
        return 0.0
    s = load(files[0])
    if "wood" not in s["sp"]:
        return 0.0
    return float((s["sp"]["wood"] * s["dV"]).sum())


def fmt(key: str) -> str:
    if "pct" in key or key.startswith("sumY"):
        return f"{'{:12.4f}'}"
    if "cells" in key:
        return "{:12d}"
    return "{:12.6g}"


SERIES_COLS = (
    # (字段, 表头, 格式, 缩放)
    ("char_yield_pct", "char%", "{:10.4f}", 1.0),
    ("wood_left_pct", "wood%", "{:10.3f}", 1.0),
    ("TF_bedwin_K", "TFbed", "{:10.2f}", 1.0),
    ("TS_bedwin_K", "TSbed", "{:10.2f}", 1.0),
    ("TS_bedcore_K", "TScore", "{:10.2f}", 1.0),
    ("TF_outlet_K", "TFout", "{:10.2f}", 1.0),
    ("Q_proxy_m3_s", "Q[e-6]", "{:10.5f}", 1e6),
)


def series(leg_a: str, leg_b: str, bed_z: tuple[float, float]) -> None:
    """逐帧时间序列：A 与 B 各自一行一帧，末尾给差值列。

    比只看末帧有用得多 —— 「锥对产率的影响」要看**差值随时间的走向**：
    若 A−B 在热解起量后单调张开，才是几何真的影响了反应；若一直贴着
    噪声（±0.01 pp）就说明锥在这个时间窗里仍是纯下游几何。
    """
    fa, fb = snapshots(leg_a), snapshots(leg_b)
    if not fa or not fb:
        raise SystemExit("缺快照")
    ta = {(round(float(np.load(f)["t_phys"]), 6)): f for f in fa}
    tb = {(round(float(np.load(f)["t_phys"]), 6)): f for f in fb}
    common = sorted(set(ta) & set(tb))
    wa, wb = wood_reference(leg_a), wood_reference(leg_b)
    if not common:
        raise SystemExit(f"两臂没有共同时刻的快照：A {len(ta)} 帧 / B {len(tb)} 帧")

    hdr = f"{'t[s]':>8s}" + "".join(
        f" {lbl + 'A':>10s} {lbl + 'B':>10s} {lbl + 'Δ':>10s}" for _, lbl, _, _ in SERIES_COLS)
    print(f"A = {leg_a}\nB = {leg_b}\nwood(t=0) A={wa:.6e}  B={wb:.6e}\n")
    print(hdr)
    print("-" * len(hdr))
    for t in common:
        ma = metrics(load(ta[t]), wa, bed_z)
        mb = metrics(load(tb[t]), wb, bed_z)
        row = f"{t:8.1f}"
        for key, _, f, s in SERIES_COLS:
            va, vb = ma.get(key, float("nan")) * s, mb.get(key, float("nan")) * s
            row += f" {f.format(va)} {f.format(vb)} {f.format(va - vb)}"
        print(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="A 臂（带锥）run 目录")
    ap.add_argument("--b", required=True, help="B 臂（直筒）run 目录")
    ap.add_argument("--t", type=float, default=None, help="目标物理时刻 [s]，就近匹配；缺省取末帧")
    ap.add_argument("--bed-z", type=float, nargs=2, default=(180.0, 200.0),
                    metavar=("MM", "MM"), help="床段 z 窗口 [mm]（默认 180 200，与 2026-11-08 报告同口径）")
    ap.add_argument("--series", action="store_true", help="逐帧时间序列（不打印单帧全表）")
    args = ap.parse_args()

    if args.series:
        series(args.a, args.b, tuple(args.bed_z))
        return

    sa = load(pick(args.a, args.t))
    sb = load(pick(args.b, args.t))
    wa = wood_reference(args.a)
    wb = wood_reference(args.b)

    ma = metrics(sa, wa, tuple(args.bed_z))
    mb = metrics(sb, wb, tuple(args.bed_z))
    keys = [k for k in ma if k in mb and k not in ("cells_gas", "cells_bed", "cells_wool", "cells_wall")]
    if ma["cells_wall"] and mb["cells_wall"]:
        keys.insert(0, "cells_wall")

    print(f"A = {args.a}   t = {sa['t']:.2f} s   snapshot {os.path.basename(sa['path'])}")
    print(f"B = {args.b}   t = {sb['t']:.2f} s   snapshot {os.path.basename(sb['path'])}")
    print(f"wood(t=0)  A = {wa:.6e}   B = {wb:.6e}")
    print()
    print(f"{'量':28s} {'A 带锥':>14s} {'B 直筒':>14s} {'A−B':>12s} {'A/B':>9s}")
    print("-" * 82)
    for k in keys:
        va, vb = ma[k], mb[k]
        d = va - vb
        ratio = (va / vb) if vb not in (0, None) and abs(vb) > 1e-30 else float("nan")
        fa = fmt(k).format(va) if "cells" not in k else f"{va:12d}"
        fb = fmt(k).format(vb) if "cells" not in k else f"{vb:12d}"
        print(f"{k:28s} {fa} {fb} {d:12.5g} {ratio:9.4f}")


if __name__ == "__main__":
    main()
