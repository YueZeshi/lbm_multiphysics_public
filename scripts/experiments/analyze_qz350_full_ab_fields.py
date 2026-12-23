"""qz350 全炉阻力车道 A/B —— 速度格式失真会不会污染温度场与物种场？

背景：2026-11-07 用同一份 configs/ax_qz350_ifc.yaml、只切
initialCondition.solid.*.porousModel，跑出两条 t=50 s / step=100000 的全炉腿：
    darcy-high : runs/qz350_full_ab_darcy_high/full_snap_final.npz
    darcy      : runs/qz350_full_ab_darcy/full_snap_final.npz
已证明 default(darcy) 在多孔床轴线放大出 10x 虚假射流。当时只量化了速度，
本脚本补上「温度/物种/质量分数账本/内边界」是否也被污染，作为把三份
canonical 全炉配置统一切到 darcy-high 的完整依据。

快照里的 TF/TS 是归一化 S（Trange=[300,1300] => T = 300 + 1000*S），
wood/char/intermediate 是 kg/m3 表观密度，N2/tar/syngas 是质量分数 Y。
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DH = np.load(os.path.join(ROOT, "runs/qz350_full_ab_darcy_high/full_snap_final.npz"))
DF = np.load(os.path.join(ROOT, "runs/qz350_full_ab_darcy/full_snap_final.npz"))

DX = 5.0e-4
T_REF, T_SCALE = 300.0, 1000.0
nr, nz = DH["solid"].shape
r = (np.arange(nr) + 0.5) * DX
z = (np.arange(nz) + 0.5) * DX
w = 2.0 * np.pi * r[:, None] * DX * DX          # 轴对称体积权 (m3)


def T(a):
    return T_REF + T_SCALE * a


def total(a):
    return float((a * w).sum())


solid = DH["solid"]
wall = solid >= 1.0
fluid = ~wall
pure = solid < 1e-6
# 床段 z=180..200 mm（含前后石英棉）
bed = (z >= 0.180) & (z <= 0.200)
bed3 = bed[None, :] & fluid
# 生物质床 z=187..190 mm
core = (z >= 0.187) & (z <= 0.190)
core3 = core[None, :] & fluid

vm_dh, vm_df = DH["vmag"], DF["vmag"]
tf_dh, tf_df = T(DH["TF"]), T(DF["TF"])
ts_dh, ts_df = T(DH["TS"]), T(DF["TS"])
dTF = tf_df - tf_dh
dTS = ts_df - ts_dh

axis_dh = vm_dh[0, :]
axis_df = vm_df[0, :]
band = (z >= 0.180) & (z <= 0.200)

rows = []
rows.append(("床段轴线 |u| 均值 (mm/s)",
             axis_dh[band].mean() * 1e3, axis_df[band].mean() * 1e3))
rows.append(("床段轴线 |u| 峰值 (mm/s)",
             axis_dh[band].max() * 1e3, axis_df[band].max() * 1e3))
rows.append(("全域 |u| 峰值 (m/s)", vm_dh.max(), vm_df.max()))
rows.append(("床段气相 T_F 均值 (K)",
             tf_dh[bed3].mean(), tf_df[bed3].mean()))
rows.append(("床段固相 T_S 均值 (K)",
             ts_dh[bed3].mean(), ts_df[bed3].mean()))
rows.append(("床核气相 T_F 均值 (K)",
             tf_dh[core3].mean(), tf_df[core3].mean()))
rows.append(("气相 N2 体积权均值",
             total(DH["sp_N2"] * fluid) / total(fluid.astype(float)),
             total(DF["sp_N2"] * fluid) / total(fluid.astype(float))))
rows.append(("tar 全域总量 (sum Y*V)",
             total(DH["sp_tar"]), total(DF["sp_tar"])))
rows.append(("wood 全域总量 (kg)",
             total(DH["sp_wood"]), total(DF["sp_wood"])))
rows.append(("rho 域均值",
             DH["rho"].mean(), DF["rho"].mean()))

print("=== A/B 温度/物种污染量化 (t=50 s, step=100000) ===")
for name, a, b in rows:
    rel = (b / a - 1.0) * 100.0 if abs(a) > 1e-30 else float("nan")
    print(f"  {name:28s}  darcy-high={a:12.6g}  darcy={b:12.6g}  相对差={rel:+8.3f}%")

# 内边界 / 账本
for tag, d in (("darcy-high", DH), ("darcy", DF)):
    y = d["sp_N2"] + d["sp_tar"] + d["sp_syngas"]
    print(f"  [{tag}] wall内 |Y|max={np.abs(y[wall]).max():.3e}  "
          f"pure-gas char max={d['sp_char'][pure].max():.3e}  "
          f"sumY-1 (gas, 体均)={((y - 1.0) * fluid).sum() / fluid.sum():+.4e}")
print(f"  |dTF| max(气相)={np.abs(dTF[fluid]).max():.4f} K, "
      f"|dTS| max(气相)={np.abs(dTS[fluid]).max():.4f} K")
print(f"  bed 气相 |dTF| 均值={np.abs(dTF[bed3]).mean():.4f} K")

# ---------------- figure ----------------
fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.6))
zoom = (z >= 0.165) & (z <= 0.215)

ax = axes[0, 0]
ax.plot(z[zoom] * 1e3, axis_dh[zoom] * 1e3, lw=2.0, color="#1f77b4",
        label="darcy-high")
ax.plot(z[zoom] * 1e3, axis_df[zoom] * 1e3, lw=2.0, color="#d62728",
        label="default (darcy)")
ax.axvspan(182, 187, color="#999999", alpha=0.18)
ax.axvspan(187, 190, color="#cc7a00", alpha=0.22)
ax.axvspan(190, 195, color="#999999", alpha=0.18)
ax.set_title("(a) 床段轴线速度：default 放大出虚假射流")
ax.set_xlabel("z (mm)")
ax.set_ylabel("|u| (mm/s)")
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.3)

ax = axes[0, 1]
im = ax.imshow(dTF[:, zoom], origin="lower", cmap="RdBu_r", aspect="auto",
               extent=[z[zoom][0] * 1e3, z[zoom][-1] * 1e3, 0, nr * DX * 1e3],
               vmin=-max(1e-9, np.abs(dTF).max()), vmax=max(1e-9, np.abs(dTF).max()))
ax.contour(solid[:, zoom] >= 1.0, levels=[0.5], colors="white", linewidths=0.7,
           extent=[z[zoom][0] * 1e3, z[zoom][-1] * 1e3, 0, nr * DX * 1e3])
plt.colorbar(im, ax=ax, label="delta T_F (K)")
ax.set_title(f"(b) 气相温度差 default - darcy-high\n"
             f"max |dTF| = {np.abs(dTF[fluid]).max():.1f} K / "
             f"床段均值 |dTF| = {np.abs(dTF[bed3]).mean():.1f} K")
ax.set_xlabel("z (mm)")
ax.set_ylabel("r (mm)")

ax = axes[1, 0]
jc = int(np.argmin(np.abs(z - 0.1885)))
ax.plot(r * 1e3, tf_dh[:, jc], lw=2.0, color="#1f77b4", label="darcy-high")
ax.plot(r * 1e3, tf_df[:, jc], lw=2.0, ls="--", color="#d62728",
        label="default (darcy)")
ax.plot(r * 1e3, ts_dh[:, jc], lw=1.4, color="#1f77b4", alpha=0.5)
ax.plot(r * 1e3, ts_df[:, jc], lw=1.4, ls="--", color="#d62728", alpha=0.5)
ax.set_title(f"(c) z={z[jc]*1e3:.1f} mm 径向温度 (实线 T_F / 浅线 T_S)")
ax.set_xlabel("r (mm)")
ax.set_ylabel("T (K)")
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1, 1]
pairs = [(0, "床轴线|u|均值"), (1, "床轴线|u|峰值"), (2, "全域|u|峰值"),
         (3, "床气相TF均值"), (4, "床固相TS均值"), (5, "床核TF均值"),
         (6, "气相N2均值"), (7, "tar总量"), (9, "rho域均值")]
labels = [lab for _, lab in pairs]
vals = [(rows[k][2] / rows[k][1]) if abs(rows[k][1]) > 1e-30 else 1.0
        for k, _ in pairs]
ypos = np.arange(len(pairs))
bars = ax.barh(ypos, vals, color=["#d62728" if abs(v - 1) > 0.02 else "#2ca02c"
                                  for v in vals])
ax.axvline(1.0, color="black", lw=1.2)
ax.set_yticks(ypos, labels, fontsize=9)
ax.set_xlabel("default / darcy-high 比值")
ax.set_title("(d) 标量比值：速度与气相 TF 被污染，固相/物种不动")
for b, v in zip(bars, vals):
    ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:.3f}", va="center", fontsize=8)
ax.set_xlim(0, max(11.0, max(vals) * 1.15))
ax.grid(axis="x", alpha=0.3)

fig.suptitle("实验 · 全炉阻力车道 A/B 的温场 / 物种场污染核验"
             "   (同一配置，仅切 porousModel；t = 50 s)", fontsize=13, y=0.985)
fig.text(0.5, 0.010,
         "结论：default(darcy) 把床段轴线速度放大 10x，并借平流把壁侧热气卷进床内 => 气相 T_F 局部差达 "
         f"{np.abs(dTF[fluid]).max():.0f} K、床段气相均值 +4.9%；\n"
         "但固相 T_S (+0.18%)、床核 T_F (+0.43%)、N2 (+0.016%)、wood (逐位相同)、rho (逐位相同) 均未动"
         " => t=50 s 尚未反馈到热解，长腿才会经气固换热传导。统一切 darcy-high 更有必要。",
         ha="center", fontsize=8.6)
fig.tight_layout(rect=(0, 0.055, 1, 0.955))
out = os.path.join(HERE, "qz350_full_ab_field_contamination.png")
fig.savefig(out, dpi=140)
print("saved", out)
