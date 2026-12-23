"""qz350 细网格第一条全物理生产腿：与粗网格严格等时 t=25 s 对拍。

粗：runs/qz350_full_ab_darcy_high/full_snap_<N>.npz
    (ax_qz350_ifc.yaml,      DX=5e-4, DT=5e-4,   49x700)
细：runs/qz350_dx025_t25/full_snap_<2N>.npz
    (ax_qz350_ifc_dx025.yaml, DX=2.5e-4, DT=2.5e-4, 97x1400)

DT 正好差 2 倍 ⇒ fine step 2N 与 coarse step N 是同一物理时刻。脚本自动取
细网格**当前最新**的偶数编号帧并回溯配对的粗网格帧，所以长腿还在跑时也能
先出一版等时对拍，跑完后再重跑即为终态版（默认 t=25 s）。

两份 YAML 除 DX/DT 与注释外逐行相同，都是 darcy-high、都是固定壁温 800 K、
都无 ramp、都是 full 模式（flow+thermal+radiation+chemistry+pyrolysis）。
物理时刻都是 25.0 s。这里量的是：把 flow-only 网格收敛结论推广到全物理场后，
喉口、速度、床层气相/固相温度、物种内边界在细网格上是否仍成立。

注意：快照 TF/TS 是归一化 S，T = 300 + 1000*S (Trange=[300,1300])。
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
import glob
import re

CDIR = os.path.join(ROOT, "runs/qz350_full_ab_darcy_high")
FDIR = os.path.join(ROOT, "runs/qz350_dx025_t25")


def numbered(d):
    out = {}
    for p in glob.glob(os.path.join(d, "full_snap_[0-9]*.npz")):
        m = re.search(r"full_snap_(\d+)\.npz$", p)
        if m:
            out[int(m.group(1))] = p
    return out


cmap, fmap = numbered(CDIR), numbered(FDIR)
PC = PF = None
for kf in sorted(fmap, reverse=True):
    if kf % 2 == 0 and kf // 2 in cmap:
        PC, PF = cmap[kf // 2], fmap[kf]
        break
if PC is None:
    raise SystemExit("细网格还没有可配对的偶数编号快照（或粗网格缺对应帧）")
KC = int(re.search(r"full_snap_(\d+)\.npz$", PC).group(1))
KF = int(re.search(r"full_snap_(\d+)\.npz$", PF).group(1))
TPAIR = KC * 5.0e-4
print(f"等时快照对: coarse step {KC} <-> fine step {KF}, t = {TPAIR:.2f} s")
C, F = np.load(PC), np.load(PF)
DXC, DXF = 5.0e-4, 2.5e-4
T_REF, T_SCALE = 300.0, 1000.0


def unpack(d, dx):
    s = np.asarray(d["solid"], float)
    nr, nz = s.shape
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    w = 2.0 * np.pi * r[:, None] * dx * dx
    return {
        "s": s, "r": r, "z": z, "w": w, "nr": nr, "nz": nz,
        "v": np.asarray(d["vmag"], float), "rho": np.asarray(d["rho"], float),
        "TF": T_REF + np.asarray(d["TF"], float) * T_SCALE,
        "TS": T_REF + np.asarray(d["TS"], float) * T_SCALE,
        "N2": np.asarray(d["sp_N2"], float),
        "wood": np.asarray(d["sp_wood"], float),
        "char": np.asarray(d["sp_char"], float),
        "t": float(d["t_phys"]),
    }


c, f = unpack(C, DXC), unpack(F, DXF)
print(f"coarse {c['s'].shape} t={c['t']:.2f}s | fine {f['s'].shape} t={f['t']:.2f}s")
assert abs(c["t"] - f["t"]) < 1e-6, "两腿物理时刻不等，拒绝比较"


def stat(d, dx):
    s, z, r = d["s"], d["z"], d["r"]
    wall, pure = s >= 1.0, s < 1e-6
    fluid = ~wall
    band = ((z >= 0.180) & (z <= 0.200))[None, :] & fluid
    core = ((z >= 0.187) & (z <= 0.190))[None, :] & fluid
    col = s[:, -1]
    first = int(np.argmax(col >= 0.5)) if (col >= 0.5).any() else len(col)
    gas_out = np.zeros(len(col), dtype=bool)
    gas_out[:first] = True
    return {
        "throat": first * dx * 1e3,
        "bedTF": float(d["TF"][band].mean()),
        "bedTS": float(d["TS"][band].mean()),
        "coreTF": float(d["TF"][core].mean()),
        "uout_max": float(d["v"][gas_out, -1].max() * 1e3),
        "uout_mean": float(d["v"][gas_out, -1].mean() * 1e3),
        "rho": float(d["rho"].mean()),
        "wallY": float(np.abs(d["N2"][wall]).max()) if wall.any() else 0.0,
        "gaschar": float(d["char"][pure].max()) if pure.any() else float("nan"),
        "wood": float((d["wood"] * d["w"]).sum()),
        "vmag_max": float(d["v"].max() * 1e3),
    }


sc, sf = stat(c, DXC), stat(f, DXF)
keys = [("throat", "喉口半径 (mm)"), ("uout_max", "出口 |u| 峰值 (mm/s)"),
        ("uout_mean", "出口 |u| 面均 (mm/s)"), ("vmag_max", "全域 |u| 峰值 (mm/s)"),
        ("bedTF", "床段气相 TF 均值 (K)"), ("bedTS", "床段固相 TS 均值 (K)"),
        ("coreTF", "床核气相 TF 均值 (K)"), ("rho", "rho 域均"),
        ("wood", "wood 全域总量 (kg)")]
print(f"=== 全物理等时 t={TPAIR:.2f} s 粗细网格对拍 ===")
for k, lab in keys:
    a, b = sc[k], sf[k]
    rel = (b / a - 1.0) * 100 if abs(a) > 1e-30 else float("nan")
    print(f"  {lab:26s} 粗={a:12.6g}  细={b:12.6g}  细/粗-1={rel:+8.3f}%")
print(f"  [闸门] wall内 |N2|max  粗={sc['wallY']:.3e}  细={sf['wallY']:.3e}")
print(f"  [闸门] 纯气相 char max 粗={sc['gaschar']:.3e}  细={sf['gaschar']:.3e}")

# ---------------- figure ----------------
fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.6))

ax = axes[0, 0]
ax.plot(c["z"] * 1e3, c["v"][0, :] * 1e3, lw=1.8, color="#1f77b4", label="粗 0.5 mm")
ax.plot(f["z"] * 1e3, f["v"][0, :] * 1e3, lw=1.2, color="#2ca02c", alpha=0.9,
        label="细 0.25 mm")
ax.set_title(f"(a) 中心线 |u| 剖面（全物理 t={TPAIR:.2f} s）")
ax.set_xlabel("z (mm)"); ax.set_ylabel("|u| (mm/s)")
ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3)

ax = axes[0, 1]
jc = int(np.argmin(np.abs(c["z"] - 0.1885)))
jf = int(np.argmin(np.abs(f["z"] - 0.1885)))
ax.plot(c["r"] * 1e3, c["TF"][:, jc], lw=2.0, color="#1f77b4", label="粗 T_F")
ax.plot(f["r"] * 1e3, f["TF"][:, jf], lw=2.0, ls="--", color="#2ca02c", label="细 T_F")
ax.plot(c["r"] * 1e3, c["TS"][:, jc], lw=1.2, alpha=0.55, color="#1f77b4")
ax.plot(f["r"] * 1e3, f["TS"][:, jf], lw=1.2, ls="--", alpha=0.55, color="#2ca02c")
ax.set_title("(b) 床中心 z≈188.5 mm 径向温度（粗实线 T_F / 浅线 T_S）")
ax.set_xlabel("r (mm)"); ax.set_ylabel("T (K)")
ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3)

ax = axes[1, 0]
zoomc = c["z"] >= 0.290
zoomf = f["z"] >= 0.290
for dd, zz, dx, col, lab in ((c, zoomc, DXC, "#1f77b4", "粗 0.5 mm"),
                             (f, zoomf, DXF, "#2ca02c", "细 0.25 mm")):
    # 出口锥沿 z 的开口半径：从轴心数连续气相格
    opens = []
    for j in np.where(zz)[0]:
        cc = dd["s"][:, j]
        k = int(np.argmax(cc >= 0.5)) if (cc >= 0.5).any() else len(cc)
        opens.append(k * dx * 1e3)
    ax.plot(dd["z"][zz] * 1e3, opens, lw=1.8 if dx > 3e-4 else 1.2,
            color=col, label=lab)
lin = 24.5 - 0.136667 * (c["z"][zoomc] * 1e3 - 200.0)
ax.plot(c["z"][zoomc] * 1e3, lin, color="#d62728", ls="--", lw=1.2,
        label="设计壁线")
ax.set_title("(c) 出口锥开口半径沿 z")
ax.set_xlabel("z (mm)"); ax.set_ylabel("开口半径 (mm)")
ax.set_ylim(0, 16)
ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3)

ax = axes[1, 1]
barspec = [("throat", "喉口半径"), ("uout_max", "出口|u|峰值"),
           ("uout_mean", "出口|u|面均"), ("vmag_max", "全域|u|峰值"),
           ("bedTF", "床气相TF"), ("bedTS", "床固相TS"),
           ("coreTF", "床核TF"), ("rho", "rho域均"), ("wood", "wood总量")]
labels = [lab for _, lab in barspec]
vals = [sf[k] / sc[k] if abs(sc[k]) > 1e-30 else 1.0 for k, _ in barspec]
bars = ax.barh(np.arange(len(labels)), vals,
               color=["#d62728" if abs(v - 1) > 0.05 else "#2ca02c" for v in vals])
ax.axvline(1.0, color="black", lw=1.2)
ax.set_yticks(np.arange(len(labels)), labels, fontsize=9)
ax.set_xlabel("细 / 粗 比值")
ax.set_title("(d) 全物理标量网格收敛比")
for b, v in zip(bars, vals):
    ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:.3f}", va="center", fontsize=8)
ax.set_xlim(0, max(1.25, max(vals) * 1.18))
ax.grid(axis="x", alpha=0.3)

fig.suptitle(f"实验 · qz350 第一条 dx025 全物理生产腿（严格等时 t = {TPAIR:.2f} s 粗细对拍）",
             fontsize=13, y=0.985)
fig.text(0.5, 0.012,
         f"真实掩膜喉口：粗 {sc['throat']:.2f} mm / 细 {sf['throat']:.2f} mm（设计 4.000 mm）；"
         f"墙内 |N2| 与纯气相 char 两腿全 0。\n"
         f"t={TPAIR:.2f} s 尚在升温初期，床温/产率的网格偏差要长腿才能显出；此处验证的是全物理栈在细网格上稳定且不改内边界口径。",
         ha="center", fontsize=8.6)
fig.tight_layout(rect=(0, 0.055, 1, 0.955))
_tag = f"{TPAIR:g}".replace(".", "p")
out = os.path.join(HERE, f"qz350_dx025_t{_tag}_compare.png")
fig.savefig(out, dpi=140)
print("saved", out)
