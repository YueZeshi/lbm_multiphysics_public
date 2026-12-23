#!/usr/bin/env python
"""qz350 物种/质量账本与掩膜普查（ρ 归因报告的取数器）。

配套报告：`tests/docs/experiments/qz350_rho_drift_attribution_2026-11-15.md`
（2026-11-17 按 6189 掩膜重打时把 `_tmp/` 的三个探针合并成这一支，避免证据被清理）。

三种口径，全部踩过坑，写在这里免得下次再犯：

1. **气相只有三个物种**：`sp_N2` / `sp_tar` / `sp_syngas`，存的是**质量分数 Y**。
   `sp_wood` / `sp_char` / `sp_intermediate` 是**固相密度 [kg/m³]**（床格里是 600），
   与气相挤在同一个 `sp_*` 命名空间。六个一起求和，床格 `ΣY` 会读到 **602**。
2. **轴对称体元 `dV = 2πr·dx²`**，`r = (i+0.5)·dx` 自身已含一个 `dx`，只能再乘 `dx²`。
   写成 `2πr·dx³` 会让一切质量整体小 `1/dx = 2000` 倍 —— 而**所有相对量仍然正确**，
   所以只比对相对变化时永远不会发现。
3. **`shape = (nr, nz)`：首维径向 `i`、次维轴向 `j`**。`np.unravel_index` 顺序写反，
   峰值位置会从 `(47, 376)` 变成 `(376, 47)`。

用法：

```bash
# 掩膜版本普查（哪些腿是旧 5897、哪些是现行 6189，各有多少死腔格）
python scripts/experiments/rho_ledger_qz350.py mask

# 质量/物种账本（报告 §3、§4.1、§4.2）
python scripts/experiments/rho_ledger_qz350.py ledger

# ΣY 的精确两项分解（报告 §4.5）
python scripts/experiments/rho_ledger_qz350.py decomp

# 死腔质量占比与 ΣY 排除口径（报告 §4.2）
python scripts/experiments/rho_ledger_qz350.py deadcavity

# 长腿过 250 s 后回填报告 §7 的待补行
python scripts/experiments/rho_ledger_qz350.py ledger --legs runs/qz350_ifc_3rxn_long
```
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np

# 气相三物种（质量分数）；固相三物种是 kg/m3，不参与任何气相统计。
GAS_SPECIES = ("N2", "tar", "syngas")
SOLID_SPECIES = ("wood", "char", "intermediate")

# 报告 §1.1 的腿清单：旧掩膜（5897）与现行掩膜（6189）。
LEGACY_MASK = 5897
CURRENT_MASK = 6189

DEFAULT_LEGS = (
    "runs/qz350_cone_Afix250",  # 旧掩膜，250 s，化学开
    "runs/qz350_cone_stabB",    # 旧掩膜，150 s，化学关（无 sp_*）
    "runs/qz350_cone_seal",     # 现行掩膜，50 s
    "runs/qz350_fold",          # 现行掩膜，50 s，折键后
)


def load_snapshot(path: str) -> dict:
    """读一份快照，返回统一口径的字段。

    dx 由形状反推：生产的 0.5 mm 网格是 49 列，细网格孪生是 97 列。
    """
    d = np.load(path)
    rho = d["rho"]
    solid = d["solid"]
    nr, nz = rho.shape
    dx = 0.5e-3 if nr < 60 else 0.25e-3
    r = (np.arange(nr) + 0.5) * dx
    dV = np.broadcast_to(2.0 * np.pi * r[:, None] * dx * dx, (nr, nz))
    sp = {k[3:]: d[k] for k in d.files if k.startswith("sp_")}
    has_gas = all(k in sp for k in GAS_SPECIES)
    return {
        "t": float(d["t_phys"]),
        "rho": rho,
        "solid": solid,
        "dV": dV,
        "sp": sp,
        "has_gas": has_gas,
        "y_gas": sum(sp[k] for k in GAS_SPECIES) if has_gas else None,
        "dx": dx,
        "nr": nr,
        "nz": nz,
    }


def snapshots(leg: str) -> list[str]:
    """按文件名排序；末帧 `*_final.npz` 与最后一个 `*_snap_*.npz` 通常是同一时刻，去重交给调用方。"""
    return sorted(glob.glob(os.path.join(leg, "*.npz")))


def mask_census(leg: str) -> dict:
    """掩膜版本 + 死腔普查。

    `solid>=1` 的格数由掩膜决定，逐帧不变；死腔格（纯气 & `ΣY<0.05`）也是结构性的，
    所以格数取首帧。但**气相最小 `ΣY` 必须扫全部帧**——它随时程下降，
    只取首帧会把 0.9893 读成 0.9896（本次踩过）。
    """
    files = snapshots(leg)
    if not files:
        return {"leg": leg, "missing": True}
    s = load_snapshot(files[0])
    solid = s["solid"]
    gas_all = solid < 1.0
    pure = solid == 0.0
    out = {
        "leg": leg,
        "t0": s["t"],
        "dx": s["dx"],
        "solid_ge1": int((solid >= 1.0).sum()),
        "gas_all": int(gas_all.sum()),
        "gas_pure": int(pure.sum()),
        "has_gas": s["has_gas"],
        "dead": None,
        "sumy_min_pure": None,
    }
    if not s["has_gas"]:
        return out

    dead = pure & (s["y_gas"] < 0.05)
    out["dead"] = int(dead.sum())
    if dead.any():
        idx = np.argwhere(dead)
        out["dead_cols"] = sorted({int(v) for v in idx[:, 0]})
        out["dead_j"] = (int(idx[:, 1].min()), int(idx[:, 1].max()))
        out["dead_dV_share"] = float(
            (s["rho"] * s["dV"])[dead].sum() / (s["rho"] * s["dV"])[gas_all].sum() * 100.0
        )

    ymin, ymin_all = 9.0, 9.0
    for f in files:
        sf = load_snapshot(f)
        ymin = min(ymin, float(sf["y_gas"][sf["solid"] == 0.0].min()))
        ymin_all = min(ymin_all, float(sf["y_gas"][sf["solid"] < 1.0].min()))
    out["sumy_min_pure"] = ymin
    out["sumy_min_all"] = ymin_all
    return out


def ledger(leg: str) -> list[dict]:
    rows, seen = [], set()
    for f in snapshots(leg):
        s = load_snapshot(f)
        key = round(s["t"], 3)
        if key in seen:
            continue
        seen.add(key)
        gas = s["solid"] < 1.0
        rho, dV = s["rho"], s["dV"]
        row = {
            "t": s["t"],
            "m_gas": float((rho * dV)[gas].sum()),
            "i_max": None,
            "j_max": None,
            "solid_at_max": None,
            "rho_max_all": float(rho.max()),
            "rho_max_gas": None,
            "i_max_gas": None,
            "j_max_gas": None,
        }
        i, j = np.unravel_index(np.argmax(rho), rho.shape)
        row["i_max"], row["j_max"] = int(i), int(j)
        row["solid_at_max"] = float(s["solid"][i, j])
        pure = s["solid"] == 0.0
        if pure.any():
            ig, jg = np.unravel_index(np.argmax(np.where(pure, rho, -1.0)), rho.shape)
            row["i_max_gas"], row["j_max_gas"] = int(ig), int(jg)
            row["rho_max_gas"] = float(rho[ig, jg])
        if s["has_gas"]:
            mk = {k: float((rho * s["sp"][k] * dV)[gas].sum()) for k in GAS_SPECIES}
            row["m_named"] = sum(mk.values())
            row["m_n2"] = mk["N2"]
            row["m_tar"] = mk["tar"]
            row["m_syn"] = mk["syngas"]
            row["sumy"] = row["m_named"] / row["m_gas"]
        rows.append(row)
    return rows


def print_census(legs: list[str]) -> None:
    print("腿                                  solid>=1  气相(s<1)  纯气相(s==0)  死腔格  气相 min ΣY  死腔列     z 范围[mm]  死腔占 M_gas")
    for leg in legs:
        c = mask_census(leg)
        if c.get("missing"):
            print(f"{leg:34s} (无快照)")
            continue
        dead = "-" if c["dead"] is None else f"{c['dead']:4d}"
        ymin = "-" if c["sumy_min_pure"] is None else f"{c['sumy_min_pure']:.4f}"
        cols = ",".join(str(x) for x in c.get("dead_cols", [])) or "-"
        zr = (
            f"{c['dead_j'][0] * c['dx'] * 1e3:.1f}-{c['dead_j'][1] * c['dx'] * 1e3:.1f}"
            if "dead_j" in c
            else "-"
        )
        share = f"{c['dead_dV_share']:.2f}%" if "dead_dV_share" in c else "-"
        tag = "旧" if c["solid_ge1"] == LEGACY_MASK else ("现行" if c["solid_ge1"] == CURRENT_MASK else "?")
        print(f"{leg:34s} {c['solid_ge1']:6d}({tag})  {c['gas_all']:7d}  {c['gas_pure']:10d}  "
              f"{dead:>6s}  {ymin:>10s}  {cols:>7s}  {zr:>10s}  {share:>9s}")


def print_ledger(legs: list[str]) -> None:
    for leg in legs:
        rows = ledger(leg)
        if not rows:
            print(f"\n== {leg}  (无快照)")
            continue
        c = mask_census(leg)
        print(f"\n== {leg}   solid>=1={c['solid_ge1']}   快照 {len(rows)} 帧")
        print("     t[s]      M_gas     M_named   M_N2       M_tar      M_syn      ΣY      "
              "rho_max(全格) @(i,j) solid  rho_max(纯气) @(i,j)")
        for r in rows:
            named = "" if "m_named" not in r else (
                f"{r['m_named']:.5e}  {r['m_n2']:.5e}  {r['m_tar']:.4e}  {r['m_syn']:.4e}  {r['sumy']:.5f}"
            )
            gas = "" if r["rho_max_gas"] is None else f"{r['rho_max_gas']:.5f}  ({r['i_max_gas']:2d},{r['j_max_gas']:3d})"
            print(f"  {r['t']:8.2f}  {r['m_gas']:.5e}  {named:>60s}  "
                  f"{r['rho_max_all']:.5f}  ({r['i_max']:2d},{r['j_max']:3d})  {r['solid_at_max']:.2f}   {gas}")


def print_decomp(legs: list[str]) -> None:
    for leg in legs:
        rows = [r for r in ledger(leg) if "m_named" in r]
        if not rows:
            print(f"\n== {leg}  (无气相物种快照)")
            continue
        print(f"\n== {leg}  ΣY 两项分解（pp，相对首帧）")
        print("     t[s]      M_gas     M_named    压缩项[pp]  命名项[pp]  ΣY[pp]   校验[pp]")
        r0 = rows[0]
        for r in rows:
            comp = -100.0 * (r["m_gas"] / r0["m_gas"] - 1.0)
            named = 100.0 * (r["m_named"] / r0["m_named"] - 1.0)
            total = 100.0 * (r["sumy"] - r0["sumy"])
            print(f"  {r['t']:8.2f}  {r['m_gas']:.5e}  {r['m_named']:.5e}  "
                  f"{comp:+10.3f}  {named:+10.3f}  {total:+8.3f}  {comp + named - total:+.4f}")


def print_deadcavity(legs: list[str]) -> None:
    for leg in legs:
        files = snapshots(leg)
        if not files:
            print(f"\n== {leg}  (无快照)")
            continue
        s = load_snapshot(files[0])
        if not s["has_gas"]:
            print(f"\n== {leg}  (无气相物种，跳过)")
            continue
        rho, dV, solid, y = s["rho"], s["dV"], s["solid"], s["y_gas"]
        gas_all = solid < 1.0
        pure = solid == 0.0
        tot = float((rho * dV)[gas_all].sum())
        print(f"\n== {leg}  t={s['t']:.1f}s  M_gas(s<1)={tot:.5e}")
        i_grid = np.arange(s["nr"])[:, None]
        for label, mask in (
            ("死腔（纯气 & ΣY<0.05）", pure & (y < 0.05)),
            ("i=nr-1 整列（纯气）", pure & (i_grid == s["nr"] - 1)),
            ("i=nr-2 整列（纯气）", pure & (i_grid == s["nr"] - 2)),
            ("i>=nr-2 两列（纯气）", pure & (i_grid >= s["nr"] - 2)),
        ):
            n = int(mask.sum())
            if n == 0:
                print(f"  {label:26s} cells=0")
                continue
            m = float((rho * dV)[mask].sum())
            print(f"  {label:26s} cells={n:5d}  M={m:.5e}  占 M_gas {100.0 * m / tot:5.2f}%")
        print("  ΣY 口径：", end="")
        parts = []
        for label, mask in (
            ("全部气相", gas_all),
            ("排 i>=nr-2", gas_all & (i_grid < s["nr"] - 2)),
            ("排 i>=nr-3", gas_all & (i_grid < s["nr"] - 3)),
        ):
            yy = float((y * rho * dV)[mask].sum() / (rho * dV)[mask].sum())
            parts.append(f"{label}={yy:.5f}")
        print("  ".join(parts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("mask", "ledger", "decomp", "deadcavity", "all"))
    ap.add_argument("--legs", nargs="+", default=list(DEFAULT_LEGS), help="运行目录（可多个）")
    args = ap.parse_args()

    legs = [x for x in args.legs if os.path.isdir(x)]
    missing = [x for x in args.legs if not os.path.isdir(x)]
    for x in missing:
        print(f"[跳过] 目录不存在: {x}")
    if not legs:
        raise SystemExit("没有可读的运行目录")

    if args.mode in ("mask", "all"):
        print_census(legs)
    if args.mode in ("ledger", "all"):
        print_ledger(legs)
    if args.mode in ("decomp", "all"):
        print_decomp(legs)
    if args.mode in ("deadcavity", "all"):
        print_deadcavity(legs)


if __name__ == "__main__":
    main()
