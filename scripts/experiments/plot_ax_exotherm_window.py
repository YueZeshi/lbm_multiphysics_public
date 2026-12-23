"""plot_ax_exotherm_window -- 736 K 放热峰窗口：实验 / OF / 我们各腿的对照图。

三面板：
  (a) 中心固相温度：实验（COMSOL 736 K，含表面带）/ OF ofax / 我们各腿 —— 谁能造出过冲
  (b) 全局净反应热 Q_rxn(t)（ckpt 现算）：放热的功率与时刻
  (c) 剩余显热亏欠 deficit(t) vs 未释放放热 E3rem(t)（真正决定过冲的赛跑）

数据源（约定各不相同，见 ）：
  实验 = docs/comsol/pyrolysis_wood_experimental_data_T_{center,surface}.txt（';' 分隔）
  OF   = data/reference/park_macro_tga/736K/ofax/temperature_probes_1s.csv（列 5 = Ts_solid centre）
  我们 = sampling_<leg>/TS_{center,surface}_point.csv（两行表头）+ ckpt_<leg>/*.npz

用法：.venv/Scripts/python.exe scripts/experiments/plot_ax_exotherm_window.py
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import ax_exotherm_criteria as crit  # noqa: E402

T_BATH = 736.0
COMSOL = os.path.join(ROOT, "docs", "comsol")
OF_736 = os.path.join(ROOT, "data", "reference", "park_macro_tga", "736K", "ofax",
                      "temperature_probes_1s.csv")
LEGS = ["ofcp_T736_paperprop", "ofcp_T736_park6", "ofcp_T736_exo_h0",
        "ofcp_T736_exo_h1e5", "ofcp_T736_exo_rhosfix"]


def read_comsol(stem):
    """docs/comsol 的 ';' 分隔两列（t, T），'#' 注释。"""
    p = os.path.join(COMSOL, f"pyrolysis_wood_experimental_data_T_{stem}.txt")
    if not os.path.exists(p):
        return None
    rows = []
    for ln in open(p, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if not ln or ln.startswith("#") or ln.startswith(";"):
            continue
        f = [x.strip() for x in ln.replace(",", ";").split(";") if x.strip()]
        try:
            rows.append((float(f[0]), float(f[1])))
        except (ValueError, IndexError):
            continue
    return np.array(rows) if rows else None


def read_of():
    if not os.path.exists(OF_736):
        return None
    a = np.genfromtxt(OF_736, delimiter=",", names=True, encoding="utf-8")
    return np.column_stack([a[a.dtype.names[0]], a[a.dtype.names[4]]])


def series(leg, stem):
    return crit.read_series(os.path.join(ROOT, "sampling_" + leg), stem)


def ledger(leg):
    ck = os.path.join(ROOT, "ckpt_" + leg)
    steps = sorted(int(os.path.basename(p).split("_")[1].split(".")[0])
                   for p in __import__("glob").glob(os.path.join(ck, "step_*.npz")))
    ch = series(leg, "char_S_global_integral")
    E3T = 210000.0 * (float(ch[-1, 1]) / 0.65 if ch is not None else 0.0)
    out = []
    for st in steps:
        f = crit.load_ckpt(ck, st)
        if f is None:
            continue
        d = crit.fields(f, T_BATH)
        m_char = float((d["sp"]["char"] * d["W"]).sum())
        out.append((float(f["t"]), d["Q_rxn"], d["Q_exch"], d["Q_rad"],
                    d["C_true"] * (T_BATH - d["Tbar"]),
                    max(E3T - 210000.0 * m_char / 0.65, 0.0), d["Tbar"], E3T))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "_viz_flow_attribution", "sweep",
                                                  "exotherm_window.png"))
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(17.0, 4.9))

    # ---- (a) centre temperature
    ec, es = read_comsol("center"), read_comsol("surface")
    if ec is not None:
        ax[0].fill_between(ec[:, 0], np.interp(ec[:, 0], es[:, 0], es[:, 1]),
                           ec[:, 1], color="0.82", alpha=0.55, lw=0,
                           label="experiment centre-surface band")
        ax[0].plot(ec[:, 0], ec[:, 1], "-", color="0.15", lw=2.2,
                   label=f"experiment centre (peak {ec[:,1].max():.1f} K)")
    of = read_of()
    if of is not None:
        ax[0].plot(of[:, 0], of[:, 1], "-", color="#c0392b", lw=1.6,
                   label=f"OF ofax Ts centre (peak {of[:,1].max():.1f} K)")
    cols = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    for leg, c in zip(LEGS, cols):
        s = series(leg, "TS_center_point")
        if s is None:
            continue
        pk = s[:, 1].max()
        ax[0].plot(s[:, 0], s[:, 1], "-", color=c, lw=1.5,
                   label=f"{leg.replace('ofcp_T736_', '')} (peak {pk:.2f} K)")
    ax[0].axhline(T_BATH, color="k", ls=":", lw=0.9)
    ax[0].text(0.02, 0.03, f"furnace {T_BATH:.0f} K", transform=ax[0].transAxes, fontsize=8)
    ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("T (K)")
    ax[0].set_title("(a) particle centre: who overshoots the furnace?")
    ax[0].legend(fontsize=7.2, loc="lower right"); ax[0].set_xlim(0, 850)

    # ---- (b)+(c) ledger for the legs that have checkpoints
    led = {leg: ledger(leg) for leg in ("ofcp_T736_paperprop", "ofcp_T736_park6")}
    styles = {"ofcp_T736_paperprop": ("#1f77b4", "-"),
              "ofcp_T736_park6": ("#2ca02c", "-")}
    for leg, rows in led.items():
        if not rows:
            continue
        c, ls = styles[leg]
        t = [r[0] for r in rows]
        ax[1].plot(t, [r[1] for r in rows], ls, color=c, marker="o", ms=3.5,
                   label=f"{leg.replace('ofcp_T736_', '')} Q_rxn  (E3 tot {rows[0][7]:.0f} J)")
        ax[1].plot(t, [r[2] for r in rows], ":", color=c, lw=1.1,
                   label=f"{leg.replace('ofcp_T736_', '')} Q_exch (loss)")
        ax[1].plot(t, [r[3] for r in rows], "--", color=c, lw=1.3,
                   label=f"{leg.replace('ofcp_T736_', '')} Q_rad (bath 736 K)")
        ax[2].plot(t, [r[4] for r in rows], ls, color=c, marker="o", ms=3.5,
                   label=f"{leg.replace('ofcp_T736_', '')} sensible deficit")
        ax[2].plot(t, [r[5] for r in rows], "--", color=c, marker="s", ms=3.0,
                   label=f"{leg.replace('ofcp_T736_', '')} unreleased exotherm")
    ax[1].axhline(0.0, color="gray", lw=0.7)
    ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("global power (W)")
    ax[1].set_title("(b) global source terms from the checkpoints")
    ax[1].legend(fontsize=7.0); ax[1].set_xlim(0, 850)
    ax[2].axhline(0.0, color="gray", lw=0.7)
    ax[2].set_xlabel("t (s)"); ax[2].set_ylabel("energy (J)")
    ax[2].set_title("(c) the race: sensible deficit vs exotherm left")
    ax[2].legend(fontsize=7.0); ax[2].set_xlim(0, 850); ax[2].set_yscale("symlog", linthresh=10)

    fig.suptitle("ax 736 K: the missing centre exotherm -- experiment vs OpenFOAM vs our arms",
                 fontsize=11.5)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(f"PNG -> {a.out}")
    for leg, rows in led.items():
        if rows:
            t = [r[0] for r in rows]
            i = int(np.argmax([r[1] for r in rows]))
            print(f"  {leg}: Q_rxn peak {rows[i][1]:.3f} W @ {t[i]:.0f} s, "
                  f"Tbar peak {max(r[6] for r in rows):.2f} K, E3 tot {rows[0][7]:.1f} J")


if __name__ == "__main__":
    main()
