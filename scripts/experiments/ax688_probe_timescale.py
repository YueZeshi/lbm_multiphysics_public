"""同判据时间平移诊断：LBM 探针值 → OF 达到该值的时刻（三根径向探针各自换算）。

若三根探针给出**同一个**时间倍率 ⇒ 整场只是导热时间尺度错了（α 或热惯量口径），
剖面形状是对的；若倍率随半径发散 ⇒ 剖面形状本身错了（源项位置/闭合）。

用法：python ax688_probe_timescale.py <sampling_dir> [t_query_s ...]
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAMP = Path(sys.argv[1])
QUERIES = [float(x) for x in sys.argv[2:]] or [60.0, 90.0]

# LBM 探针 ↔ OF 探针（r=0 / 6.25 / 12.2 mm，中截面 z=0.017）
PAIRS = [
    ("TS_center", "solid_center", 4),
    ("Ts_r6_25mm", "solid_mid", 5),
    ("Ts_r12_2mm", "solid_surface", 6),
]


def read(name):
    p = SAMP / f"{name}_point.csv"
    a = np.genfromtxt(p, delimiter=",", comments="#", skip_header=1)
    return a[:, 0], a[:, 1]


def of(level_dir, source, col):
    a = np.genfromtxt(ROOT / "data/reference/park_macro_tga" / level_dir / source
                      / "temperature_probes_1s.csv",
                      delimiter=",", comments="#", encoding="utf-8")
    return a[:, 0], a[:, col]


for src in ("ofax", "of3d"):
    print(f"\n--- vs {src} ---")
    for tq in QUERIES:
        row = [f"t_lbm={tq:5.0f}s"]
        for lbm_name, _label, col in PAIRS:
            t, y = read(lbm_name)
            v = float(np.interp(tq, t, y))
            to, yo = of("688K", src, col)
            # OF 首越该值的时刻（超出记录尾则外推标注）
            idx = np.argmax(yo >= v) if yo[-1] >= v else None
            if idx is None or idx == 0:
                row.append(f"{_label}={v:6.1f}K  >{to[-1]:.0f}s")
            else:
                t_cross = to[idx - 1] + (v - yo[idx - 1]) / (yo[idx] - yo[idx - 1]) * (
                    to[idx] - to[idx - 1])
                row.append(f"{_label}={v:6.1f}K @OF{t_cross:6.1f}s (x{t_cross / tq:4.2f})")
        print("  " + "  ".join(row))
