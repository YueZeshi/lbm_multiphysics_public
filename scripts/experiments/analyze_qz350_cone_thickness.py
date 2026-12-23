"""qz350 出口锥「加厚」能不能消掉体素化阶梯？—— 严格几何 A/B。

用户反馈：当前收口锥的斜边「看起来太阶梯了」，希望把出口锥加厚试一试。
本脚本把「加厚」拆成两种做法，并用真实 loader 导出的 solid 场逐格判定：

  正确加厚  size[1] 0.024 -> T，同时 center 沿厚度方向外移 (T-0.024)/2
            => 内表面（决定气相壁线）严格不动，只让盒子外侧更厚
  错误加厚  只改 size[1]，center 不动
            => 盒子两面对称外扩，内表面内移 (T-0.024)/2，喉口被吃掉

几何依据（src/LBM/LBM_ax/_io.py::load_stl）：
  AX 把 rotate [0,-82.218,0] 重映射为 [0,0,-82.218]，即绕 reader Z 轴在
  (r,z) 半平面内旋转。局部 x 轴（size[0]=155.937mm 长边）转到
  (0.1354,-0.9908) 沿 -z；局部 y 轴（size[1]=24mm 厚边）转到
  (0.9908, 0.1354)，正是锥壁外法向。因此厚度方向的全局单位向量
      N = (0.9908, 0.1354)
  与 configs/ax_qz350_ifc_dx025.yaml 里的注释一致。

阶梯口径：逐列从轴心往外数连续的 solid<0.5 格，得到气相核半径 r_open(z)。
台阶级数 = r_open 相邻列变化的次数；台阶高度/平台长度据此统计。
设计壁线 r(z) = 24.5 - 0.136667*(z-200) mm（半角 7.782°）。

用法: PYTHONPATH=. python scripts/experiments/analyze_qz350_cone_thickness.py
产物: scripts/experiments/qz350_cone_thickness.png
      scripts/experiments/qz350_cone_thickness_profiles.npz
"""
from __future__ import annotations

import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from LBM.config import load_config
from LBM.run.runner import SimulationRunner

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BASE = os.path.join(ROOT, "configs/ax_qz350_ifc.yaml")
FINE = os.path.join(ROOT, "configs/ax_qz350_ifc_dx025.yaml")

N = np.array([0.9908, 0.1354])       # 厚度方向（局部 y 轴）的全局 (r,z) 方向
T0 = 0.024                           # 基准厚度 (m)

VARIANTS = [
    # (标签, 新厚度 m, center 沿 N 的平移 m, 颜色, 含义)
    ("基准 24mm",      0.024,  0.0000, "0.20", "当前生产配置"),
    ("加厚 32mm 正确", 0.032,  0.0040, "#2980b9", "内表面不动，只加外侧"),
    ("加厚 40mm 正确", 0.040,  0.0080, "#8e44ad", "内表面不动，只加外侧"),
    ("加厚 32mm 错误", 0.032,  0.0000, "#c0392b", "center 不动，内表面内移"),
]


def boot_solid(cfg_path, mutate=None):
    """用真实 loader 建一个最小 flow-only 算例并导出 solid 掩膜。"""
    logging.disable(logging.CRITICAL)
    cfg = load_config(cfg_path)
    cfg["basic"]["arch"] = "cpu"
    if mutate is not None:
        mutate(cfg)
    for k in ("temperature", "radiation", "chemistry"):
        cfg["module"][k] = False
    cfg["basic"]["pyroMassSourceEnthalpy"] = False
    for k in ("thermalPropertiesFluid", "thermalPropertiesSolid",
              "radiationProperties", "chemicalProperties"):
        cfg.pop(k, None)
    for face in cfg["boundaryCondition"].values():
        for k in ("thermalFluid", "thermalSolid", "chemical"):
            face.pop(k, None)
    for k in ("thermal", "chemical"):
        cfg.get("initialCondition", {}).pop(k, None)

    r = SimulationRunner(cfg, logging.getLogger("cone"))
    r.mode = "verify"
    r.restart_path = None
    r._load_all()
    lb = r.lb
    r._load_initial()
    lb.init_simulation()
    return (np.asarray(lb.solid.to_numpy(), dtype=np.float64),
            float(cfg["spaceControl"]["DX"]))


def mutator(thick, shift):
    def _f(cfg):
        box = cfg["geometry"]["outlet_cone"]
        box["size"][1] = thick
        box["center"][0] += float(N[0] * shift)
        box["center"][1] += float(N[1] * shift)
    return _f


def profile(s, dx):
    """逐列连续气相核半径 (mm) + 对应 z (mm)，只取锥段 200..350mm。"""
    nr, nz = s.shape
    j0, j1 = int(0.200 / dx), min(int(0.350 / dx), nz)
    ro = np.empty(j1 - j0)
    for k, j in enumerate(range(j0, j1)):
        w = np.flatnonzero(s[:, j] >= 0.5)
        ro[k] = (w[0] if w.size else nr) * dx * 1e3
    return ro, np.arange(j0, j1) * dx * 1e3


def stairs(ro, z, dx):
    d = np.diff(ro)
    ch = np.flatnonzero(d != 0)
    lens = np.diff(np.r_[0, ch + 1, len(ro)]) * dx * 1e3
    design = 24.5 - 0.136667 * (z - 200.0)
    return {
        "n_step": len(ch),
        # 存成 python float，别把 np.float64 repr 印进图例/表格
        "heights": sorted({round(float(h), 4) for h in np.abs(d[ch])}) if ch.size else [],
        "lens": sorted({round(float(x), 3) for x in lens}),
        "len_med": float(np.median(lens)),
        "err_max": float(np.abs(ro - design).max()),
        "err_mean": float(np.abs(ro - design).mean()),
        "r_out": float(ro[-1]),
    }


def fmt_h(hs):
    return "/".join(f"{h:g}" for h in hs) if hs else "0"


def main():
    results = []
    for name, thick, shift, color, note in VARIANTS:
        mut = None if (thick == T0 and shift == 0.0) else mutator(thick, shift)
        s, dx = boot_solid(BASE, mut)
        ro, z = profile(s, dx)
        st = stairs(ro, z, dx)
        st.update(name=name, color=color, note=note, dx=dx,
                  solid=s, ro=ro, z=z,
                  nwall=int((s >= 0.95).sum()), thick=thick, shift=shift)
        results.append(st)
        print(f"{name:16s} DX={dx*1e3:.2f}mm  墙格={st['nwall']:5d}  "
              f"出口气相半径={st['r_out']:.2f}mm  台阶={st['n_step']:2d}  "
              f"台高={st['heights']}  偏差max/mean={st['err_max']:.3f}/"
              f"{st['err_mean']:.3f}mm")

    # 细网格孪生（不加厚），用来看真正能消阶梯的手段
    sf, dxf = boot_solid(FINE)
    rof, zf = profile(sf, dxf)
    stf = stairs(rof, zf, dxf)
    stf.update(name="细网格 DX0.25", color="#16a085",
               note="同一盒子，只把 DX 减半", dx=dxf,
               solid=sf, ro=rof, z=zf, nwall=int((sf >= 0.95).sum()))
    print(f"{'细网格 DX0.25':16s} DX={dxf*1e3:.2f}mm  墙格={stf['nwall']:5d}  "
          f"出口气相半径={stf['r_out']:.2f}mm  台阶={stf['n_step']:2d}  "
          f"台高={stf['heights']}  偏差max/mean={stf['err_max']:.3f}/"
          f"{stf['err_mean']:.3f}mm")

    base = results[0]
    print("\n=== 与基准逐位比较 ===")
    for st in results[1:]:
        same = np.array_equal(st["ro"], base["ro"])
        dsolid = int(np.count_nonzero(st["solid"] != base["solid"]))
        print(f"  {st['name']:16s} r_open 逐位相同={same}  "
              f"solid 场不同格数={dsolid:5d}  "
              f"出口半径变化={st['r_out']-base['r_out']:+.2f}mm")
    print(f"  细网格相对基准: 台高 {stf['heights']} vs {base['heights']}, "
          f"偏差 max {stf['err_max']:.3f} vs {base['err_max']:.3f} mm")

    # 保存剖面供复现/后续绘图
    np.savez_compressed(
        os.path.join(HERE, "qz350_cone_thickness_profiles.npz"),
        z_base=base["z"], ro_base=base["ro"],
        z_fine=zf, ro_fine=rof,
        **{f"ro_{i}": r["ro"] for i, r in enumerate(results)})

    # ---------------- 出图 ----------------
    fig, ax = plt.subplots(2, 2, figsize=(14.6, 8.8))
    design = 24.5 - 0.136667 * (base["z"] - 200.0)

    # (a) 全锥段气相壁线：加厚变体是否偏离
    ax[0][0].plot(base["z"], design, "--", color="0.55", lw=1.4,
                  label="设计壁线 7.782°")
    for st in results:
        ax[0][0].plot(st["z"], st["ro"], "-", color=st["color"], lw=1.7,
                      label=st["name"], alpha=0.9)
    ax[0][0].set_xlabel("z (mm)"); ax[0][0].set_ylabel("气相核半径 (mm)")
    ax[0][0].set_xlim(200, 350); ax[0][0].set_ylim(0, 26)
    ax[0][0].grid(alpha=0.3); ax[0][0].legend(fontsize=7.6, loc="upper right")
    ax[0][0].set_title("(a) 加厚后气相壁线：正确加厚基本重合，错误加厚堵死喉口",
                       fontsize=10)

    # (b) 阶梯放大
    m = (base["z"] >= 235) & (base["z"] <= 275)
    mf = (zf >= 235) & (zf <= 275)
    ax[0][1].plot(base["z"][m], design[m], "--", color="0.55", lw=1.3,
                  label="设计壁线")
    ax[0][1].step(base["z"][m], base["ro"][m], where="post", color="0.20",
                  lw=2.0, label=f"粗 DX=0.5mm（台高 {fmt_h(base['heights'])} mm）")
    ax[0][1].step(zf[mf], rof[mf], where="post", color="#16a085", lw=1.3,
                  label=f"细 DX=0.25mm（台高 {fmt_h(stf['heights'])} mm）")
    ax[0][1].set_xlabel("z (mm)"); ax[0][1].set_ylabel("气相核半径 (mm)")
    ax[0][1].grid(alpha=0.3); ax[0][1].legend(fontsize=7.8, loc="lower left")
    ax[0][1].set_title("(b) 阶梯放大 235–275 mm：台高由 DX 决定，不是厚度",
                       fontsize=10)

    # (c) 与设计壁线的偏差曲线
    ax[1][0].plot(base["z"], base["ro"] - design, color="0.20", lw=1.6,
                  label=f"粗 DX=0.5mm  mean={base['err_mean']:.3f}mm")
    ax[1][0].plot(zf, rof - (24.5 - 0.136667 * (zf - 200.0)),
                  color="#16a085", lw=1.2,
                  label=f"细 DX=0.25mm  mean={stf['err_mean']:.3f}mm")
    ax[1][0].axhline(0, color="0.6", lw=0.8)
    ax[1][0].set_xlabel("z (mm)"); ax[1][0].set_ylabel("r_open − 设计壁线 (mm)")
    ax[1][0].set_xlim(200, 350)
    ax[1][0].grid(alpha=0.3); ax[1][0].legend(fontsize=8)
    ax[1][0].set_title("(c) 体素化误差：细网格把振幅约减半", fontsize=10)

    # (d) 结论表
    ax[1][1].axis("off")
    rows = [[st["name"], str(st["n_step"]), fmt_h(st["heights"]),
             f"{st['r_out']:.2f}", f"{st['err_max']:.3f}"] for st in results]
    rows.append(["细网格 DX0.25", str(stf["n_step"]), fmt_h(stf["heights"]),
                 f"{stf['r_out']:.2f}", f"{stf['err_max']:.3f}"])
    tbl = ax[1][1].table(
        cellText=rows,
        colLabels=["变体", "台阶", "台高 mm", "出口 mm", "偏差 max"],
        cellLoc="center", colLoc="center",
        colWidths=[0.30, 0.11, 0.20, 0.18, 0.21],
        bbox=[0.0, 0.55, 1.0, 0.41],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    for (rr, cc), cell in tbl.get_celld().items():
        cell.set_edgecolor("#c8c8c8")
        cell.set_linewidth(0.6)
        if rr == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", weight="bold", fontsize=8)
        elif rr == 4:            # 错误加厚
            cell.set_facecolor("#fdecea")
        elif rr == 5:            # 细网格
            cell.set_facecolor("#e8f8f5")

    nd = [int(np.count_nonzero(r["solid"] != base["solid"])) for r in results[1:3]]
    points = [
        "正确加厚（center 沿 N 外移 Δ/2）：台高/级数不变，",
        f"  但边界格翻转 {nd[0]}/{nd[1]} 格、偏差 max "
        f"{base['err_max']:.3f} -> {results[1]['err_max']:.3f} -> "
        f"{results[2]['err_max']:.3f} mm",
        "  => 不消阶梯，壁线反而更毛（台高只由 DX 决定）",
        f"错误加厚（只改 size）：出口 {base['r_out']:.2f} -> "
        f"{results[3]['r_out']:.2f} mm，喉口几乎堵死",
        "  => 出口速度爆炸、必发散，且毁掉 4.0 mm 出口定案",
        "真正有效：换 DX=0.25mm 细网格，台高 0.5/1 -> 0.25/0.5 mm，",
        f"  偏差 max {base['err_max']:.3f} -> {stf['err_max']:.3f} mm，"
        "出口 4.00 mm 逐格吻合设计",
    ]
    ax[1][1].text(0.01, 0.48, "\n".join(points), transform=ax[1][1].transAxes,
                  va="top", fontsize=8.4,
                  bbox=dict(boxstyle="round,pad=0.45", fc="#f7f9fb", ec="#c8c8c8"))
    ax[1][1].set_title("(d) 量化结论", fontsize=10)

    fig.suptitle("qz350 出口锥「加厚」A/B · 体素化阶梯由 DX 决定，与锥厚无关",
                 fontsize=13, weight="bold")
    fig.text(0.5, 0.018,
             "厚度方向 N=(0.9908, 0.1354) 来自 rotate [0,-82.218,0] 在 AX 的 Z 轴重映射；"
             "正确加厚必须同时把 center 外移 Δ/2。\n"
             "要真正让斜边平滑，请用 configs/ax_qz350_ifc_dx025.yaml（DX=0.25mm）或做亚格子壁面，"
             "加厚盒子只会让外侧更冗余。",
             ha="center", fontsize=9.2)
    fig.tight_layout(rect=[0.01, 0.075, 0.99, 0.95])
    out = os.path.join(HERE, "qz350_cone_thickness.png")
    fig.savefig(out, dpi=140, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
