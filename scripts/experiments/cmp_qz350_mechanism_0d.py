#!/usr/bin/env python
"""qz350 char 收率的 0 维对拍：机理是唯一定义，LBM 只负责把它积分出来。

## 这个脚本回答什么问题

"我们的 ax 三层 cone 热解仿真到底能不能算准？" —— 拆成两个独立的问题：

1. **求解器把机理积分对了吗？** 把同一套机理、同一条温度斜坡交给
   `scipy.integrate.solve_ivp` 的 0 维间歇反应器，看它给出的 char 收率
   与 LBM 床段腿差多少。若差 <1 pp，则 LBM 的反应-输运-传热耦合是忠实的，
   剩余不确定性 100% 来自机理选择，不是数值误差。
2. **机理本身定没定？** 生产配置用 Park model-3（M1/M2/M3 三反应），
   灵敏度套件用 COMSOL 六反应（R1…R6）。两条腿的 char 收率差近一倍。

## 结论（2026-11-16 实测，见 devlog e-2026-11-16-39）

    斜坡 300→1100K / 2400s      0 维      LBM 细(0.25mm)  LBM 粗(0.5mm)
    M3 三反应（ifc 生产）      24.69%        25.18%          24.94%
    6rxn（sens 基准）          48.79%        48.49%          48.01%

⇒ 求解器准；char 收率被机理锁死在 25% 或 49%，二者不可混引。
  机理差 23.07 pp 是在**同一网格**上量的（49×70、同一 ramp、同一 2.5e6 步），
  与 DX 无关；两套机理各自对 DX 的位移只有 +0.24 / +0.48 pp。

24.10 pp 的机理差可**精确加和**拆解（同一斜坡，见 --decomp）：

    M3 24.69%  +7.38 pp 速率常数与 R2 通道  +16.72 pp 化学计量  =  6rxn 48.79%
                        (M1→R1 减半、                      (intermediate→char
                         M2→R3 减至 0.4×、                 0.65→1.0；其中
                         新增 R2 wood→syngas)               R5/R6 只占 1.02)

## 用法

    PYTHONPATH=. python scripts/experiments/cmp_qz350_mechanism_0d.py
    PYTHONPATH=. python scripts/experiments/cmp_qz350_mechanism_0d.py --t-end 1200
    PYTHONPATH=. python scripts/experiments/cmp_qz350_mechanism_0d.py --decomp

机理从 YAML 直接读（`chemicalProperties.reactions`），不在此处硬编码，
避免配置改了读数还停在旧值。化学计量从 `equation` 解析；缺省质量基准
按 1:1，`intermediate => 0.65 char + 0.35 syngas` 这种带系数的照抄。
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import yaml
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

R_GAS = 8.314462618

# 两套机理的配置来源（生产口径 vs 灵敏度基准口径）
CONFIGS = {
    "M3 三反应（ax_qz350_ifc 生产）": "configs/ax_qz350_ifc.yaml",
    "6rxn（ax_qz350_bed_ramp20_6rxn）": "configs/ax_qz350_bed_ramp20_6rxn.yaml",
}

# LBM 参照腿：机理 -> 快照目录。char 收率**从快照现算**（环体积加权），
# 不在表里写死数字 —— 写死会让配置或掩膜一改、读数还停在旧值。
LBM_RUNS = {
    "M3 三反应（ax_qz350_ifc 生产）": "runs/qz350_bed_ramp20",
    "6rxn（ax_qz350_bed_ramp20_6rxn）": "runs/qz350_bed_ramp20_6rxn",
}

SPECIES = ["wood", "tar", "intermediate", "char", "syngas"]


def lbm_char_yield(run_dir: str) -> float | None:
    """末帧 Σsp_char / 首帧 Σsp_wood，**环体积加权**（轴对称的正确口径）。

    逐格求和会低估大 r 格的权重，比体积加权高约 0.2 pp（实测 48.69 vs 48.49）。
    """
    import glob

    files = sorted(glob.glob(os.path.join(ROOT, run_dir, "full_snap_[0-9]*.npz")))
    if len(files) < 2:
        return None
    a, b = np.load(files[0]), np.load(files[-1])
    nr = np.asarray(a["solid"]).shape[0]
    dx = 5.0e-4 if nr < 60 else 2.5e-4
    r = (np.arange(nr) + 0.5) * dx
    dV = np.broadcast_to(2.0 * np.pi * r[:, None] * dx * dx,
                         np.asarray(a["solid"]).shape)
    w0 = np.asarray(a["sp_wood"], np.float64)
    c1 = np.asarray(b["sp_char"], np.float64)
    if w0.sum() <= 0:
        return None
    return float(100.0 * (c1 * dV).sum() / (w0 * dV).sum())


def _parse_equation(eq: str) -> tuple[str, dict[str, float]]:
    """`intermediate => 0.65 char + 0.35 syngas` -> ('intermediate', {'char':.65,...})."""
    lhs, rhs = [s.strip() for s in eq.split("=>")]
    lhs = re.sub(r"^\d+(\.\d+)?\s*\*?\s*", "", lhs).strip()
    products: dict[str, float] = {}
    for term in rhs.split("+"):
        term = term.strip()
        m = re.match(r"^(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*\*?\s*([A-Za-z_][\w]*)$", term)
        if m:
            products[m.group(2)] = products.get(m.group(2), 0.0) + float(m.group(1))
        else:
            products[term] = products.get(term, 0.0) + 1.0
    return lhs, products


def load_mechanism(path: str) -> list[tuple[str, str, dict[str, float], float, float]]:
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    rx = cfg["chemicalProperties"]["reactions"]
    out = []
    for r in rx:
        lhs, prods = _parse_equation(r["equation"])
        rc = r["rate-constant"]
        out.append((r["name"], lhs, prods, float(rc["A"]), float(rc["Ea"])))
    return out


def run_0d(mech, t_ramp: float = 2400.0, T_end: float = 1100.0,
           T0: float = 300.0, t_hold: float = 3600.0) -> dict[str, float]:
    """0 维间歇反应器：wood=1 起，T 按 T0→T_end 线性斜坡后再恒温 t_hold。"""
    idx = {s: i for i, s in enumerate(SPECIES)}

    def T_of(t: float) -> float:
        return T0 + (T_end - T0) * min(t, t_ramp) / t_ramp

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        T = T_of(t)
        d = np.zeros(len(SPECIES))
        for _name, src, prods, A, Ea in mech:
            k = A * np.exp(-Ea / (R_GAS * T))
            rate = k * max(y[idx[src]], 0.0)
            d[idx[src]] -= rate
            for to, nu in prods.items():
                d[idx[to]] += nu * rate
        return d

    y0 = np.zeros(len(SPECIES))
    y0[idx["wood"]] = 1.0
    sol = solve_ivp(rhs, (0.0, t_ramp + t_hold), y0, method="BDF",
                    rtol=1e-9, atol=1e-13, max_step=2.0)
    return {s: float(sol.y[i, -1]) for i, s in enumerate(SPECIES)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-end", type=float, default=1100.0, help="斜坡终点温度 K")
    ap.add_argument("--t-ramp", type=float, default=2400.0, help="斜坡时长 s")
    ap.add_argument("--decomp", action="store_true", help="追加 24 pp 的可加性拆解")
    a = ap.parse_args()

    print(f"0 维间歇反应器 / 斜坡 {300:.0f}→{a.t_end:.0f}K / {a.t_ramp:.0f}s")
    print(f"{'机理':30s} {'char%':>7} {'tar%':>7} {'syn%':>7}  | LBM char%   差")
    mechs = {}
    for label, path in CONFIGS.items():
        mech = load_mechanism(path)
        mechs[label] = mech
        r = run_0d(mech, a.t_ramp, a.t_end)
        lbm = lbm_char_yield(LBM_RUNS[label])
        tail = (f"  | {lbm:7.2f}% {r['char']*100-lbm:+5.2f} pp"
                if lbm is not None else "  | (LBM 腿不在)")
        print(f"{label:30s} {r['char']*100:6.2f} {r['tar']*100:6.2f} "
              f"{r['syngas']*100:6.2f}{tail}")
    print("\n口径：LBM 为末帧 Σsp_char / 首帧 Σsp_wood，**环体积加权**（轴对称正解）；"
          "\n      逐格求和会高约 0.2 pp（48.69 vs 48.49），不要用。")

    if not a.decomp:
        return 0

    m3 = mechs["M3 三反应（ax_qz350_ifc 生产）"]
    r6 = mechs["6rxn（ax_qz350_bed_ramp20_6rxn）"]

    def rescale(mech, src: str, factor: float):
        """把 src 源项的反应产物里 char 的系数乘 factor，缺口补给 syngas（保质量）。"""
        out = []
        for name, s, prods, A, Ea in mech:
            if s == src:
                p = dict(prods)
                c = p.get("char", 0.0)
                p["char"] = c * factor
                delta = c - c * factor
                if delta > 0:
                    p["syngas"] = p.get("syngas", 0.0) + delta
                prods = p
            out.append((name, s, prods, A, Ea))
        return out

    print("\n可加性拆解（都算成 char 收率，pp）：")
    full = run_0d(r6, a.t_ramp, a.t_end)["char"] * 100
    no_stoich = run_0d(rescale(r6, "intermediate", 0.65), a.t_ramp, a.t_end)["char"] * 100
    no_tar = run_0d([r for r in r6 if not r[0].startswith(("R5", "R6"))],
                    a.t_ramp, a.t_end)["char"] * 100
    m3_c = run_0d(m3, a.t_ramp, a.t_end)["char"] * 100
    print(f"  6rxn 完整                                {full:6.2f}")
    print(f"  - R5/R6 tar 二次转化                     {full-no_tar:+6.2f}  (6rxn 独有)")
    print(f"  - 化学计量 intermediate→char 1.0→0.65    {full-no_stoich:+6.2f}")
    print(f"  = 6rxn 速率常数 + 0.65 化学计量          {no_stoich:6.2f}")
    print(f"  M3 完整（含 M1/M2 更快支化）             {m3_c:6.2f}")
    print(f"  ~ 速率常数与 R2 通道的净贡献             {no_stoich-m3_c:+6.2f}")
    print(f"  合计 6rxn - M3                           {full-m3_c:+6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
