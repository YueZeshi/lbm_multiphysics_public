"""一次性读数：ax 诊断腿的 TS/TF 径向剖面 vs OF 三探针（r=0/6.25/12.2 mm，中截面）。

OF 参照取自入库数据 data/reference/park_macro_tga/<L>K/<source>/temperature_probes_1s.csv。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAMP = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "sampling_ax688_diag_volumetricSV"
LEVEL = 688

RAD = ["center", "r2mm", "r4mm", "r6_25mm", "r9mm", "r11mm", "r12_2mm", "surface"]
OF_R = {"center": 0.0, "r6_25mm": 6.25, "r12_2mm": 12.2}
EVERY = 10          # 打印步长 [s]（150/600 s 腿全打印会淹没 dT 走势）


def read(name):
    # ax 采样文件 = 1 行 # 注释 + 1 行表头；genfromtxt 的 skip_header 先于 comments 生效
    # （吃掉 # 行却把表头当数据 → NaN 首行，np.interp 会被毒化），故按「丢弃非有限行」清洗。
    a = np.atleast_2d(
        np.genfromtxt(SAMP / f"{name}_point.csv", delimiter=",", comments="#", encoding="utf-8"))
    a = a[np.isfinite(a[:, 0])]
    return a[:, 0].astype(float), a[:, 1].astype(float)


of3 = np.genfromtxt(
    ROOT / "data/reference/park_macro_tga" / f"{LEVEL}K/of3d/temperature_probes_1s.csv",
    delimiter=",", comments="#", encoding="utf-8")
ofx = np.genfromtxt(
    ROOT / "data/reference/park_macro_tga" / f"{LEVEL}K/ofax/temperature_probes_1s.csv",
    delimiter=",", comments="#", encoding="utf-8")


def of_at(arr, t, col):
    return float(np.interp(t, arr[:, 0], arr[:, col]))


TS_FILES = {"center": "TS_center", "surface": "TS_surface"}
TG_FILES = {"center": "TF_center", "surface": "TF_surface"}
ts = {k: read(TS_FILES.get(k, f"Ts_{k}")) for k in RAD}
tg = {k: read(TG_FILES.get(k, f"Tg_{k}")) for k in RAD}
t = ts["center"][0]

print(f"{'t[s]':>5} | ax 固相 Ts [K]  " + " ".join(f"{k:>9}" for k in RAD) + "  dT(表-心)")
print(f"{'':>5} | ax 气相 Tg [K]  " + " ".join(f"{k:>9}" for k in RAD))
print(f"{'':>5} | OF of3d        center(0) mid(6.25) surf(12.2)  dT   | OF ofax 同三探针      dT")
for i in range(len(t)):
    ti = t[i]
    if abs(ti / EVERY - round(ti / EVERY)) > 1e-9:
        continue
    s = " ".join(f"{ts[k][1][i]:9.1f}" for k in RAD)
    g = " ".join(f"{tg[k][1][i]:9.1f}" for k in RAD)
    dt_ax = ts["r12_2mm"][1][i] - ts["center"][1][i]
    o3 = [of_at(of3, ti, 4), of_at(of3, ti, 5), of_at(of3, ti, 6)]
    ox = [of_at(ofx, ti, 4), of_at(ofx, ti, 5), of_at(ofx, ti, 6)]
    og = [of_at(of3, ti, 1), of_at(of3, ti, 2), of_at(of3, ti, 3)]
    print(f"{ti:5.0f} | {s} {dt_ax:9.1f}")
    print(f"{'':>5} | {g}")
    print(f"{'':>5} | of3d {o3[0]:9.1f}{o3[1]:9.1f}{o3[2]:9.1f} {o3[2]-o3[0]:7.1f}   "
          f"| ofax {ox[0]:9.1f}{ox[1]:9.1f}{ox[2]:9.1f} {ox[2]-ox[0]:7.1f}   "
          f"| of3d 气 {og[0]:7.1f}{og[1]:7.1f}{og[2]:7.1f}")
    print()
