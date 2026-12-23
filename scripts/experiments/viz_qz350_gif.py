"""qz350 场演化 GIF：四联面板 流场(vmag) + 温度场(TS) + tar(质量分数) + char(密度)，
固定色标以显示演化，Pillow 合成 GIF。读 runs/<RUN>/full_snap_*.npz。

轴对称场以 (z 轴, r 半径) 矩形显示：横轴=轴向 z，纵轴=半径 r(底=轴心 r=0，顶=管壁 r=R)。

用法:
  python scripts/experiments/viz_qz350_gif.py RUN [OUT.gif] [--fps 8] [--dpi 85] [--wood]
    RUN   : runs/ 下的算例目录名（如 qz350_sens_rate20）
    --wood: 把 tar 面板换成 wood（生物质密度），便于看"生物质消耗"视角
"""
import os
import re
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from PIL import Image

# 显式注册 Windows 自带 CJK 字体，避免 Agg 后端把中文渲染成豆腐块（tofu）。
for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
           "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        try:
            fm.fontManager.addfont(_fp)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

V_REF, V_SCALE = 300.0, 1000.0


def _snaps(run):
    d = os.path.join("runs", run)
    if not os.path.isdir(d):
        raise SystemExit(f"没有目录 {d}")
    out = []
    for f in sorted(os.listdir(d)):
        m = re.match(r"^full_snap_(\d+)\.npz$", f)
        if m:
            out.append((int(m.group(1)), os.path.join(d, f)))
    if not out:
        raise SystemExit(f"{d} 里没有 full_snap_*.npz")
    return out


def _load(path):
    d = np.load(path)
    s = np.asarray(d["solid"], dtype=np.float64)
    nr, nz = s.shape
    dx = 5.0e-4 if nr < 60 else 2.5e-4
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    sp = {k[3:]: np.asarray(d[k], dtype=np.float64)
          for k in d.files if k.startswith("sp_")}
    return {"t": float(d["t_phys"]), "dx": dx, "r": r, "z": z, "solid": s,
            "TF": V_REF + np.asarray(d["TF"], float) * V_SCALE,
            "TS": V_REF + np.asarray(d["TS"], float) * V_SCALE,
            "vmag": np.asarray(d["vmag"], float),
            "sp": sp}


def main():
    if len(sys.argv) < 2:
        raise SystemExit("用法: RUN [OUT.gif] [--fps 8] [--dpi 85] [--wood]")
    run = sys.argv[1]
    out = re.sub(r"[^A-Za-z0-9_]", "_", run) + "_field.gif"
    fps, dpi, use_wood = 8, 85, False
    i = 2
    while i < len(sys.argv):
        a = sys.argv[i]
        if a == "--fps" and i + 1 < len(sys.argv):
            fps = float(sys.argv[i + 1]); i += 2
        elif a == "--dpi" and i + 1 < len(sys.argv):
            dpi = float(sys.argv[i + 1]); i += 2
        elif a == "--wood":
            use_wood = True; i += 1
        else:
            out = sys.argv[i]; i += 1

    snaps = _snaps(run)
    frames = [_load(p) for _, p in snaps]
    n = len(frames)

    # 固定色标：先扫全局极值（GIF 必须恒定刻度才看得出演化）
    vmag_max = max(fr["vmag"].max() for fr in frames)
    char_max = max(fr["sp"]["char"].max() for fr in frames)
    if use_wood:
        third_name, third_vmax = "wood 生物质密度 (kg/m3)", 600.0
    else:
        tar_max = max(fr["sp"]["tar"].max() for fr in frames)
        third_name, third_vmax = "tar 焦油质量分数", max(tar_max * 1.05, 1e-6)
    TS_VMIN, TS_VMAX = 300.0, 1150.0
    vmag_vmax = max(vmag_max * 1.05, 1e-6)
    char_vmax = max(char_max * 1.05, 10.0)

    figs = []
    for k, fr in enumerate(frames):
        z, r = fr["z"], fr["r"]
        ext = [z[0], z[-1], r[0], r[-1]]
        fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=dpi)

        im0 = ax[0][0].imshow(fr["vmag"], origin="lower", extent=ext,
                              vmin=0, vmax=vmag_vmax, cmap="viridis")
        ax[0][0].set_title(f"流场 vmag (m/s)  t={fr['t']:.0f}s", fontsize=9)
        ax[0][0].set_xlabel("z (m)"); ax[0][0].set_ylabel("r (m)")
        fig.colorbar(im0, ax=ax[0][0], fraction=0.046, pad=0.04)

        im1 = ax[0][1].imshow(fr["TS"], origin="lower", extent=ext,
                              vmin=TS_VMIN, vmax=TS_VMAX, cmap="inferno")
        ax[0][1].set_title("温度场 TS (K)", fontsize=9)
        ax[0][1].set_xlabel("z (m)")
        fig.colorbar(im1, ax=ax[0][1], fraction=0.046, pad=0.04)

        third = (fr["sp"]["wood"] if use_wood else fr["sp"]["tar"])
        im2 = ax[1][0].imshow(third, origin="lower", extent=ext,
                              vmin=0, vmax=third_vmax,
                              cmap=("Greens" if use_wood else "plasma"))
        ax[1][0].set_title(third_name, fontsize=9)
        ax[1][0].set_xlabel("z (m)"); ax[1][0].set_ylabel("r (m)")
        fig.colorbar(im2, ax=ax[1][0], fraction=0.046, pad=0.04)

        im3 = ax[1][1].imshow(fr["sp"]["char"], origin="lower", extent=ext,
                              vmin=0, vmax=char_vmax, cmap="Reds")
        ax[1][1].set_title("char 焦炭密度 (kg/m3)", fontsize=9)
        ax[1][1].set_xlabel("z (m)")
        fig.colorbar(im3, ax=ax[1][1], fraction=0.046, pad=0.04)

        fig.suptitle(f"qz350 场演化 | {run}  ({k+1}/{n})", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        canvas = fig.canvas
        canvas.draw()
        buf = np.asarray(canvas.buffer_rgba())
        figs.append(Image.fromarray(buf[:, :, :3]))
        plt.close(fig)
        print(f"  frame {k+1}/{n} t={fr['t']:.0f}s", flush=True)

    dur = int(1000.0 / fps)
    figs[0].save(out, save_all=True, append_images=figs[1:],
                 duration=dur, loop=0, optimize=True)
    print(f"saved {out}  ({n} frames, {fps} fps, {dur} ms/frame)  "
          f"[vmag_vmax={vmag_vmax:.4g}, tar/wood_vmax={third_vmax:.4g}, "
          f"char_vmax={char_vmax:.4g}]")


if __name__ == "__main__":
    main()
