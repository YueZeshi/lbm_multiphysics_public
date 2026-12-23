"""A/B 四臂对比：内边界气固界面（flowProperties.solidInterfaceBC）。

  off        归档行为：TF 分布没有 solid 障碍判据，气相温度直穿锥壁
             (alpha_g 2.58e-5 vs 石英 alpha_s 2.17e-7，119 倍)
  wall       只有壁：TF 不进/不出 solid>=1 格，界面绝热
  flux       只有面通量：跨壁传热恢复，但 TF 仍然"住"在固相里
  wall+flux  壁 + 面通量（物理正确的那条）

读 runs/qz350_ifc_{off,wall,flux,wallflux}/full_snap_0020000.npz。
用法: python scripts/experiments/cmp_qz350_ifc.py [STEPS]
"""
import json
import os
import sys

import numpy as np

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
TAG = f"full_snap_{STEPS:07d}.npz"
ARMS = ["off", "wall", "flux", "wallflux"]
LABEL = {"off": "off (归档)", "wall": "wall", "flux": "flux", "wallflux": "wall+flux"}
VREF, VSCALE = 300.0, 1000.0  # Trange [300, 1300]
DX = 5e-4


def load(arm):
    p = os.path.join("runs", f"qz350_ifc_{arm}", TAG)
    if not os.path.exists(p):
        return None
    d = np.load(p)
    out = {
        "TF": VREF + d["TF"] * VSCALE,
        "TS": VREF + d["TS"] * VSCALE,
        "solid": d["solid"],
        "t": float(d["t_phys"]),
    }
    for k in ("wood", "char", "tar"):
        key = f"sp_{k}"
        if key in d.files:
            out[k] = float(np.asarray(d[key]).sum())
    return out


def stats(d):
    s, TF, TS = d["solid"], d["TF"], d["TS"]
    cone = s >= 1.0
    gas = s < 1.0
    nz = s.shape[1]
    # 出口列的气相（开口 4mm 半径、z=350）
    out_col = gas[:, nz - 1]
    r = (np.arange(s.shape[0]) + 0.5) * DX
    out_r = r[out_col]
    out_T = TF[:, nz - 1][out_col]
    # 喉部轴心 z=300mm
    j300 = int(300e-3 / DX)
    i1 = int(1.0e-3 / DX)
    # 床内 z=188.5mm
    jbed = int(188.5e-3 / DX)
    ibed = [int(x * 1e-3 / DX) for x in (12.0, 22.0, 23.5)]
    return {
        "cone_n": int(cone.sum()),
        "cone_TF_lo": float(TF[cone].min()),
        "cone_TF_hi": float(TF[cone].max()),
        "cone_TF_mean": float(TF[cone].mean()),
        "cone_TS_lo": float(TS[cone].min()),
        "cone_TS_hi": float(TS[cone].max()),
        "cone_TS_mean": float(TS[cone].mean()),
        "phantom_mean": float((TF[cone] - TS[cone]).mean()),
        "phantom_max": float((TF[cone] - TS[cone]).max()),
        "TF_all_lo": float(TF.min()),
        "TF_all_hi": float(TF.max()),
        "TS_all_lo": float(TS.min()),
        "TS_all_hi": float(TS.max()),
        "out_gas_mean": float(out_T.mean()) if out_T.size else float("nan"),
        "out_gas_min": float(out_T.min()) if out_T.size else float("nan"),
        "out_r_max_mm": float(out_r.max() * 1e3) if out_r.size else float("nan"),
        "throat_axis_TF": float(TF[i1, j300]),
        "bed_TS_12": float(TS[ibed[0], jbed]),
        "bed_TS_22": float(TS[ibed[1], jbed]),
        "bed_TS_235": float(TS[ibed[2], jbed]),
        "bed_TF_12": float(TF[ibed[0], jbed]),
        "wood": d.get("wood", float("nan")),
        "char": d.get("char", float("nan")),
        "tar": d.get("tar", float("nan")),
    }


def main():
    D = {a: load(a) for a in ARMS}
    missing = [a for a in ARMS if D[a] is None]
    if missing:
        raise SystemExit(f"缺少快照: {missing} (先跑 run_qz350_full.py，LBM_QZ_SNAP={STEPS})")
    S = {a: stats(D[a]) for a in ARMS if D[a]}
    t = D["off"]["t"]
    print(f"t = {t:.1f} s   ({STEPS} 步, DX={DX*1e3:.2f}mm)\n")

    rows = [
        ("锥内气相 TF 上限 [K]", "cone_TF_hi", "{:.1f}"),
        ("锥内气相 TF 均值 [K]", "cone_TF_mean", "{:.1f}"),
        ("锥内固相 TS 均值 [K]", "cone_TS_mean", "{:.1f}"),
        ("幽灵温差 TF-TS 均值 [K]", "phantom_mean", "{:.1f}"),
        ("幽灵温差 TF-TS 最大 [K]", "phantom_max", "{:.1f}"),
        ("—— 气相通量 ——", None, None),
        ("出口气相平均 T [K]", "out_gas_mean", "{:.1f}"),
        ("出口气相最低 T [K]", "out_gas_min", "{:.1f}"),
        ("喉部轴心(z=300) TF [K]", "throat_axis_TF", "{:.1f}"),
        ("—— 床层（不应回退）——", None, None),
        ("床 TS r=12mm [K]", "bed_TS_12", "{:.1f}"),
        ("床 TS r=22mm [K]", "bed_TS_22", "{:.1f}"),
        ("床 TS r=23.5mm [K]", "bed_TS_235", "{:.1f}"),
        ("wood 存量 [kg]", "wood", "{:.4e}"),
        ("tar 存量 [kg]", "tar", "{:.3e}"),
    ]
    w = 26
    print(f"{'':{w}s}" + "".join(f"{LABEL[a]:>12s}" for a in ARMS))
    for name, key, fmt in rows:
        if key is None:
            print(name)
            continue
        line = f"{name:{w}s}"
        for a in ARMS:
            v = S[a][key]
            line += f"{fmt.format(v):>12s}"
        print(line)

    # ---- 回归判据: off 必须与归档 qz350_full 逐位一致 ----
    ref = "runs/qz350_full/full_snap_0020000.npz"
    if os.path.exists(ref):
        r0 = np.load(ref)
        d0 = D["off"]
        same = (
            np.array_equal(r0["TF"], np.load(os.path.join("runs", "qz350_ifc_off", TAG))["TF"])
            and np.array_equal(r0["TS"], np.load(os.path.join("runs", "qz350_ifc_off", TAG))["TS"])
        )
        print(f"\n回归: off 臂 vs 归档 runs/qz350_full 逐位一致 = {same}")
        print(f"      (参考 TF mean={VREF + r0['TF'].mean() * VSCALE:.4f} K, "
              f"off TF mean={d0['TF'].mean():.4f} K)")

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), constrained_layout=True)
    for ax, a in zip(axes.ravel(), ARMS):
        d, s = D[a], S[a]
        zz = np.linspace(0, 350, d["TF"].shape[1])[None, :] * np.ones((d["TF"].shape[0], 1))
        rr = (np.arange(d["TF"].shape[0])[:, None] + 0.5) * DX * 1e3 * np.ones((1, d["TF"].shape[1]))
        m = np.ma.masked_where(d["solid"] >= 1.0, d["TF"])
        pc = ax.pcolormesh(zz[0], rr[:, 0], m, cmap="inferno", vmin=300, vmax=1000,
                           shading="auto")
        ax.contour(zz, rr, d["solid"], levels=[0.5], colors="w", linewidths=0.7)
        ax.set_title(f"{LABEL[a]}  |  锥内 TF {s['cone_TF_lo']:.0f}-{s['cone_TF_hi']:.0f} K"
                     f" / TS {s['cone_TS_mean']:.0f} K", fontsize=10)
        ax.set_xlabel("z [mm]")
        ax.set_ylabel("r [mm]")
        ax.set_ylim(0, 25)
        fig.colorbar(pc, ax=ax, label="TF [K]")
    fig.suptitle(f"气相温度 TF（锥体内部 = 挖空） t={t:.0f}s  "
                 f"wall/flux 会把「幽灵气相」和跨壁赝扩散一起去掉", fontsize=11)
    out = "scripts/experiments/qz350_ifc_cmp.png"
    fig.savefig(out, dpi=130)
    print(f"\nsaved {out}")

    with open("scripts/experiments/qz350_ifc_cmp.json", "w", encoding="utf-8") as f:
        json.dump({"t": t, "steps": STEPS, "arms": S}, f, indent=1, ensure_ascii=False)
    print("saved scripts/experiments/qz350_ifc_cmp.json")


if __name__ == "__main__":
    main()
