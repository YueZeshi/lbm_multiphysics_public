"""从 porGasiFoam 实跑结果重算 macro-TGA 688K 对标锚点（纯后处理，无 JIT）。

用法: python scripts/cases/of_macro_tga_anchors.py
数据: //wsl.localhost/Ubuntu2204/home/yzs/dev/benchmarks/of8/macroTGA_688K-{wedge,full3D}/yields.csv
      列 = t, m_total, m_wood, m_char1, m_char, Ts_avg（5 s 间隔，SI 单位）

LBM 侧各分析脚本的 te 判据互不相同（wood<=10% / 固体总质量分数 Y 的 te_90 / char
达终值 90% / OF 原生 wood<=0.1%），锚点必须按**同判据**取，不能混用同一个数。
Zuk 论文文字给的 te=591 s 是 "first time Y_char=1" 的图读数：实跑曲线的
char 纯度 0.99 (523 s) 与 0.999 (679 s) 之间，本身不是可复现阈值。
"""
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):  # Windows cp936 控制台下中文表格
    sys.stdout.reconfigure(encoding="utf-8")

RUNS = {
    "wedge": "//wsl.localhost/Ubuntu2204/home/yzs/dev/benchmarks/of8/macroTGA_688K-wedge/yields.csv",
    "full3D": "//wsl.localhost/Ubuntu2204/home/yzs/dev/benchmarks/of8/macroTGA_688K-full3D/yields.csv",
}
# (判据名, 提取函数) —— 与 LBM 侧分析脚本一一对应
CRITERIA = [
    ("Y_solid<=0.90  (analyze_macro_tga_timeline/_zuk_macro_tga te_90)", lambda d: d["te_Ys"]),
    ("Y_solid<=0.75", lambda d: d["te_Ys75"]),
    ("Y_solid<=0.50  (半失重)", lambda d: d["te_Ys50"]),
    ("Y_solid<=0.25", lambda d: d["te_Ys25"]),
    ("wood<=0.50*m0", lambda d: d["te_wood50"]),
    ("wood<=0.10*m0  (analyze_macro_sep 判据)", lambda d: d["te_wood10"]),
    ("wood<=0.01*m0", lambda d: d["te_wood01"]),
    ("wood<=1e-3*m0  (OF 原生 te)", lambda d: d["te_wood001"]),
    ("char->0.90*char_final  (analyze_park_open te_90)", lambda d: d["te_char90"]),
]


def crossing(t, y, thr):
    """单调序列（升/降皆可）首次穿越 thr 的线性插值时刻；未穿越返回 None。"""
    for i in range(1, len(y)):
        a, b = y[i - 1], y[i]
        if (a >= thr > b) or (a < thr <= b):
            return t[i - 1] + (thr - a) / (b - a) * (t[i] - t[i - 1])
    return None


def extract(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    t, m0 = d["t"], d["m_total"][0]
    wood, char1, char = d["m_wood"], d["m_char1"], d["m_char"]
    y_solid = (wood + char1 + char) / m0
    purity = char / np.maximum(wood + char1 + char, 1e-300)
    out = {
        "m0": m0,
        "char_final_frac": char[-1] / m0,
        "Ts_avg_end": d["Ts_avg"][-1],
        "char_purity_99": crossing(t, purity, 0.99),
        "char_purity_999": crossing(t, purity, 0.999),
        "te_char90": crossing(t, char, 0.90 * char[-1]),
        "te_Ys": crossing(t, y_solid, 0.90),
        "te_Ys75": crossing(t, y_solid, 0.75),
        "te_Ys50": crossing(t, y_solid, 0.50),
        "te_Ys25": crossing(t, y_solid, 0.25),
        "te_wood50": crossing(t, wood, 0.50 * m0),
        "te_wood10": crossing(t, wood, 0.10 * m0),
        "te_wood01": crossing(t, wood, 0.01 * m0),
        "te_wood001": crossing(t, wood, 1e-3 * m0),
    }
    return out


def fmt(v):
    return "  --  " if v is None else f"{v:6.1f}"


def main():
    try:
        data = {name: extract(p) for name, p in RUNS.items()}
    except OSError as e:
        print(f"读不到 OF 结果（WSL 未挂载或路径变动）: {e}", file=sys.stderr)
        return 1

    print("porGasiFoam macroTGA_688K 锚点（25.4 mm 球，炉温 688 K 阶跃，endTime 1200 s）")
    print(f"{'判据':<56s} {'wedge[s]':>9s} {'full3D[s]':>10s}")
    for label, getter in CRITERIA:
        w, f = (getter(data[k]) for k in ("wedge", "full3D"))
        print(f"{label:<56s} {fmt(w):>9s} {fmt(f):>10s}")
    print()
    for k, d in data.items():
        print(f"[{k}] m0={d['m0']:.6e} kg  char/m0@end={d['char_final_frac']:.4f}  "
              f"Ts_avg@1200s={d['Ts_avg_end']:.1f} K  "
              f"char纯度0.99/0.999 = {fmt(d['char_purity_99'])}/{fmt(d['char_purity_999'])} s")
    print("\n论文文字 te=591 s 落在 char 纯度 0.99~0.999 之间（图读数，非可复现阈值）；"
          "char 0.27 是 Park 实验值，OF 实跑 = 0.2275/0.2302。")
    print("879 K 腿上盘内无结果目录（tutorials 有模板未跑）——其 te=280 s 仅论文读数，不可复核。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
