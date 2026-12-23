"""Visualize the solid field of the full-physics 350mm config (tube + 3 beds +
outlet cone with its current porosity).  Reads the mask from the real loader.
"""
import logging
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CFG = os.environ.get("LBM_QZ_CFG", "configs/ax_qz350_ifc.yaml")
logging.disable(logging.CRITICAL)
cfg = load_config(CFG)
# 网格必须跟着 config 走：写死 5e-4 会把 dx025 孪生 (97x1400) 的坐标轴
# 缩放成两张 350mm/24mm 的错图。
DX = float(cfg["spaceControl"]["DX"])
cfg["basic"]["arch"] = "cpu"
runner = SimulationRunner(cfg, logging.getLogger("v"))
runner.mode = "verify"; runner.restart_path = None
runner._load_all(); lb = runner.lb
runner._load_initial(); lb.init_simulation()
solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
nr, nz = solid.shape
ext = [0, nz*DX*1e3, 0, nr*DX*1e3]

fig, ax = plt.subplots(figsize=(10, 4))
im = ax.imshow(solid, origin="lower", extent=ext, cmap="gray_r", vmin=0, vmax=1, aspect="auto")
cs = ax.contour(np.linspace(0, ext[1], nz), np.linspace(0, ext[3], nr), solid,
                levels=[0.05, 0.5, 0.95], colors=["tab:red", "tab:blue", "k"], linewidths=0.7)
ax.clabel(cs, fmt={0.05: "0.05", 0.5: "0.5", 0.95: "0.95"}, fontsize=7)
# 标题从真实场统计，不再硬编码旧几何（10-31 的旧图标着
# "cone z~310-350mm / porosity 0.2 -> solid 0.8"，那是陡锥时代的产物）。
wall = solid >= 0.95
yy, xx = np.where(wall)
z0 = xx.min() * DX * 1e3 if len(xx) else float("nan")
n_wall = int(wall.sum())
ax.set_title(f"{os.path.basename(CFG)} solid field  DX={DX*1e3:.2f}mm  "
             f"grid={nr}x{nz}  max={solid.max():.2f}\n"
             f"beds z~182-195mm | cone wall from z~{z0:.1f}mm, "
             f"solid>=0.95: {n_wall} cells (phi=0 quartz)")
ax.set_xlabel("z (mm)"); ax.set_ylabel("r (mm)")
ax.set_xticks(np.arange(0, ext[1]+1, 50)); ax.set_yticks(np.arange(0, ext[3]+1, 5))
ax.set_xticks(np.arange(0, ext[1]+1, 10), minor=True); ax.set_yticks(np.arange(0, ext[3]+1, 1), minor=True)
ax.grid(True, which="minor", color="0.7", alpha=0.3, lw=0.3)
plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="solid fraction")
fig.tight_layout()
# 旧 qz350_full_solid.png (10-31, 陡锥 310-350mm / solid=0.8) 留作历史证据，
# 当前配置另存新名，避免把过时掩膜图当成生产口径。
out = "scripts/experiments/qz350_full_solid_current.png"
fig.savefig(out, dpi=130); print("saved", out, " solid max=", solid.max(),
                                 " wall cells=", n_wall)
