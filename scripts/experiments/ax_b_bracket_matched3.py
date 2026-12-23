"""一次分支比 b 的**跨代码等尺**核对：LBM 腿与 OF 参考腿走同一个 3 探针求积。

背景：`ax_b_from_temperature.py` 把一条腿实测的 b 夹在「壳体积加权」与「局部总速率
(k1+k2) 加权」之间，用它自己的固相温度历史 + Arrhenius 反算——但它需要 LBM 的 6 个
径向探针，而 OF 只输出了 3 个（center / mid / surface），所以两边的 α 不可比。
本脚本把**四条腿全部**降采样到同一套 3 探针求积、各自用**自己的**动力学常数，
于是 α（消耗沿半径落在 brackets 的哪个位置）成为跨代码可读量。

关键判读：`ax688_long1200_ofEa` 携带的正是 OF 字典自己的 Ea ⇒ ofEa vs of3d 是
**同化学、只换场**的对照。此时 b 的任何差额只能来自温度场，而 b_inst 对 T 单调
（d ln b/dT = −(1−b)·sens，sens = (Ea1−Ea2)/(R·T²) = 0.01036 /K @600 K），
所以脚本直接打印速率加权燃烧温度 T_rate，给出与线性化**独立**的第二次读数。

新腿要加进 LEGS 必须显式写它自己的 Ta 对（脚本绝不猜腿的动力学——猜错会把 α
静默算成另一个量，本仓库「不静默降级」约定）。

只读物后处理，无求解器。

用法：`python scripts/experiments/ax_b_bracket_matched3.py`
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

R_GAS = 8.314441
A1, A2 = 2.0e10, 2.51e7
GAMMA = 0.65
SENS = 0.01036                      # d ln(k1/k2)/dT @600 K, 报告 §18.a
R_PART = 12.7
RADII = (0.0, 6.25, 12.2)           # center / mid / surface, mm
PARK = (148000.0 / R_GAS, 117000.0 / R_GAS)      # Park 原文 3 位有效数字
OF_DICT = (1.78e4, 1.4e4)                        # OF chemistryProperties, 2 位

LEGS = {
    "LBM derivedk": ("sampling_ax688_long1200_derivedk", PARK),
    "LBM ofEa": ("sampling_ax688_long1200_ofEa",
                 (147997.0 / R_GAS, 116402.2 / R_GAS)),
    "LBM ofEa+solidConst": ("sampling_ax688_long1200_ofEa_solidconst",
                            (147997.0 / R_GAS, 116402.2 / R_GAS)),
    "OF of3d": ("data/reference/park_macro_tga/688K/of3d", OF_DICT),
    "OF ofax": ("data/reference/park_macro_tga/688K/ofax", OF_DICT),
}


def read_csv(path: str) -> np.ndarray:
    """两个归档的 '#' 头行数不同，numpy 的 skiprows 数不了没读过的行——
    所以先滤注释，再滤掉唯一那一行非数字表头。"""
    text = Path(path).read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    try:
        float(lines[0].split(",")[0])
    except ValueError:
        lines = lines[1:]
    return np.array([[float(x) for x in ln.split(",")] for ln in lines])


def load_lbm(root: str):
    t = read_csv(f"{root}/wood_S_global_integral.csv")[:, 0]

    def probe(name):
        a = read_csv(f"{root}/{name}")
        return np.interp(t, a[:, 0], a[:, 1])

    T = np.stack([probe(n) for n in ("TS_center_point.csv",
                                     "Ts_r6_25mm_point.csv",
                                     "Ts_r12_2mm_point.csv")])
    w = read_csv(f"{root}/wood_S_global_integral.csv")
    inter = read_csv(f"{root}/intermediate_S_global_integral.csv")
    char = read_csv(f"{root}/char_S_global_integral.csv")
    return t, T, w[:, 1], inter[:, 1], char[:, 1]


def load_of(root: str):
    p = read_csv(f"{root}/temperature_probes_1s.csv")
    y = read_csv(f"{root}/mass_yields.csv")
    t = y[:, 0]
    T = np.stack([np.interp(t, p[:, 0], p[:, k]) for k in (4, 5, 6)])
    return t, T, y[:, 6], y[:, 7], y[:, 8]


def shell_weights() -> np.ndarray:
    """每个探针认领相邻探针半径中点之间的球壳；中心探针认领到第一个中点的整球。"""
    r = list(RADII) + [R_PART]
    edges = [0.0] + [0.5 * (r[i] + r[i + 1]) for i in range(1, len(r) - 1)] + [R_PART]
    w = np.array([edges[i + 1] ** 3 - edges[i] ** 3 for i in range(len(RADII))])
    return w / w.sum()


def bracket(T: np.ndarray, dw: np.ndarray, ta) -> tuple[float, float, float]:
    """返回 (速率加权 b, 体积加权 b, 速率加权燃烧温度)，都对消耗增量 dw 求和。"""
    k1 = A1 * np.exp(-ta[0] / T)
    k2 = A2 * np.exp(-ta[1] / T)
    b = k2 / (k1 + k2)
    wv = shell_weights()[:, None]
    kt = k1 + k2
    b_rate = (wv * kt * b).sum(0) / (wv * kt).sum(0)
    b_vol = (wv * b).sum(0)
    t_rate = (wv * kt * T).sum(0) / (wv * kt).sum(0)
    dwsum = dw.sum()
    return (float((b_rate * dw).sum() / dwsum),
            float((b_vol * dw).sum() / dwsum),
            float((t_rate * dw).sum() / dwsum))


def main() -> int:
    rows = []
    for label, (root, ta) in LEGS.items():
        loader = load_of if root.startswith("data/") else load_lbm
        try:
            t, T, wood, inter, char = loader(root)
        except OSError as exc:
            print(f"{label:14s} SKIP  {exc}")
            continue
        n = inter + char / GAMMA
        dw = np.maximum(-np.diff(wood), 0.0)
        live = np.where(dw > 0)[0]
        if live.size == 0:
            print(f"{label:14s} SKIP  无木料消耗窗口")
            continue
        i0, i1 = live[0], live[-1] + 1
        b_meas = float((n[i1] - n[i0]) / (wood[i0] - wood[i1]))
        b_rate, b_vol, t_rate = bracket(T[:, i0:i1], dw[i0:i1], ta)
        alpha = (b_meas - b_rate) / (b_vol - b_rate)
        rows.append((label, b_meas, alpha, t_rate))
        print(f"{label:14s} b_meas {b_meas:.4f}  bracket [{b_rate:.4f}, {b_vol:.4f}]"
              f"  alpha {alpha:+.3f}   T_rate {t_rate:6.1f} K"
              f"   窗口 t={t[i0]:.0f}..{t[i1]:.0f} s   余木 {wood[i1]:.5f}")

    ref = next((r for r in rows if r[0] == "OF of3d"), None)
    if ref is None or len(rows) < 2:
        print("\n缺 OF of3d 参考腿，不做跨腿比较。")
        return 1
    _, ref_b, _, ref_t = ref
    print(f"\n--- vs OF of3d: b = {ref_b:.4f}, T_rate = {ref_t:.1f} K ---")
    for label, b_meas, alpha, t_rate in rows:
        db = b_meas / ref_b - 1.0
        # 线性化：Δb/b = -(1-b)·sens·ΔT ⇒ 实测 b 差额折算成等效 ΔT
        dt_lin = -db / ((1.0 - b_meas) * SENS)
        print(f"{label:14s} b/b_of3d = {b_meas / ref_b:.4f}   alpha {alpha:+.3f}"
              f"   dT_rate {t_rate - ref_t:+5.1f} K   等效 dT(线性化) {dt_lin:+5.1f} K")
    print("\n读法：同化学两腿（ofEa/of3d）之间 alpha 相近 ⇒ b 差额是**温度场**；"
          "dT_rate 与\n等效 dT 是两个独立口径，吻合即恒等式闭合，不吻合即 3 探针求积太粗。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
