"""A/B: solid>=1 里挡不挡物种（solidInterfaceBC.wall 的 species 半边）。

两条腿是同一配置、同一 BC、同一 5000 步（t=2.5 s），只在"物种能不能进 solid>=1"
上不同：

  runs/qz350_ifc_annulus     挡住之前（只有 TF 被挡，物种自由穿壁）
  runs/qz350_ifc_annulus_sp  挡住之后（TF + 全部物种）

结论（实测）：不挡物种时 N2 沿整个收敛段渗进石英、再从顶部抛出去 —— 出口气相
只剩 1.3% N2（进气是 100% N2），全场 N2 库存丢掉 17%。挡住之后 solid>=1 内
物种恒 0，出口恢复 ~91%，而 TF / TS / 流场逐位不变。
"""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DX = 5e-4
LEGS = [
    ("物种未挡（改前）", "runs/qz350_ifc_annulus/full_snap_0005000.npz"),
    ("物种已挡（改后）", "runs/qz350_ifc_annulus_sp/full_snap_0005000.npz"),
]
OUT = "scripts/experiments/qz350_species_cmp.png"


def load(path):
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return {"t": float(d["t_phys"]),
            "solid": np.asarray(d["solid"], dtype=np.float64),
            "sp": {k[3:]: np.asarray(d[k], dtype=np.float64)
                   for k in d.files if k.startswith("sp_")}}


def main():
    data = [(n, load(p)) for n, p in LEGS]
    data = [(n, d) for n, d in data if d is not None]
    if len(data) < 2:
        raise SystemExit("需要两条腿的快照（见模块 docstring 的文件名）")

    print("=" * 70)
    print(f"{'':26s}" + "".join(f"{n:>20s}" for n, _ in data))
    print("=" * 70)
    for name, sel in [("N2 总量", "N2"), ("tar 总量", "tar"), ("syngas 总量", "syngas")]:
        cells = []
        for _, d in data:
            a = d["sp"].get(sel)
            cells.append("       —" if a is None else f"{a.sum():>20.4e}")
        print(f"{name:26s}" + "".join(cells))
    print()
    for z in (50, 190, 210, 300, 345):
        j = min(int(z * 1e-3 / DX), data[0][1]["solid"].shape[1] - 1)
        cells = []
        for _, d in data:
            g = d["solid"][:, j] < 0.01
            a = d["sp"]["N2"][g, j]
            cells.append(f"{a.mean():>20.4f}" if a.size else f"{'—':>20s}")
        print(f"N2 气相 mean @ z={z:3d}mm  " + "".join(cells))
    print()
    for _, d in data:
        m = d["solid"] >= 1.0
        inside = {k: d["sp"][k][m] for k in d["sp"] if k in ("N2", "tar", "syngas")}
        txt = "  ".join(f"{k}: max={v.max():.3e}" for k, v in inside.items())
        print(f"  solid>=1 内物种  {txt}")

    # ---- figure ----
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.6))
    nz = data[0][1]["solid"].shape[1]
    zz = (np.arange(nz) + 0.5) * DX * 1e3
    for row, (name, d) in enumerate(data):
        nr = d["solid"].shape[0]
        ext = [0, nz * DX * 1e3, 0, nr * DX * 1e3]
        n2 = np.where(d["solid"] < 1.0, d["sp"]["N2"], np.nan)
        ax = axes[row][0]
        im = ax.imshow(n2, origin="lower", extent=ext, cmap="viridis",
                       aspect="auto", vmin=0, vmax=1, interpolation="nearest")
        ax.set_facecolor("#d9d9d9")
        ax.set_title(f"N2 质量浓度（固相不画）   |   {name}", fontsize=9)
        ax.set_xlabel("z (mm)")
        ax.set_ylabel("r (mm)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

        ax2 = axes[row][1]
        prof = []
        for j in range(nz):
            g = d["solid"][:, j] < 0.01
            prof.append(d["sp"]["N2"][g, j].mean() if g.any() else np.nan)
        ax2.plot(zz, prof, lw=1.4, color="C0")
        ax2.axvline(182, color="orange", lw=0.8, ls=":")
        ax2.axvline(195, color="orange", lw=0.8, ls=":")
        ax2.axvspan(200, 350, color="grey", alpha=0.12)
        ax2.text(202, 0.05, "收敛锥段", fontsize=8, color="0.35")
        ax2.set_ylim(-0.02, 1.05)
        ax2.set_xlim(0, nz * DX * 1e3)
        ax2.set_xlabel("z (mm)")
        ax2.set_ylabel("N2 气相截面平均")
        ax2.grid(alpha=0.25)
        ax2.set_title(f"N2 轴向剖面   |   {name}", fontsize=9)
    fig.suptitle("qz350：物种能不能穿过 solid>=1 的石英锥壁   t=2.5s  wall=1000K",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT, dpi=130)
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
