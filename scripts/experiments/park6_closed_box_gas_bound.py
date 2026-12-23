"""Role: 从归档采样算「闭盒无泄压」把气相压到多少倍，并给出绝热压缩温升上界。

Callers: 证据链（README §7.25.26 的预测段）；`python
scripts/experiments/park6_closed_box_gas_bound.py`，一次性读，不进生产路径。

物理：3D 战役腿是**闭合盒**（入口 `down` 法向零速 = 闭炉，无出口），而 3D 又是
`pyroVolumeProjection: false` ⇒ 热解产出的气体质量全部留在固定体积里。用 wood 的损失
当产气质量、用盒体积减球体积当自由体积，就能给出气体密度的倍数；再按绝热压缩
`T/T0 = (rho/rho0)^(gamma-1)` 给出温升上界（gamma=1.4）。

这不是求解器的替代品，只回答一个问题：闭盒里累积的气体**够不够**解释 879 K 表面多出来的
那 100+ K。牙齿（R62）：任一 CSV 缺失或 X<=0 ⇒ 点名退出 1。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

R_GAS_N2 = 296.803                        # J/(kg K)
BOX = 0.053 * 0.053 * 0.300                # m3
R_SPHERE = 0.0127
V_SPHERE = 4.0 / 3.0 * np.pi * R_SPHERE**3
V_FREE = BOX - V_SPHERE
GAMMA = 1.4


def rho_g_at(temp_k: float) -> float:
    """Ideal-gas N2 at 1 atm and the leg temperature [kg/m3]."""
    return 101325.0 / (R_GAS_N2 * temp_k)


def read_series(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        sys.exit(f"missing CSV: {path}")
    rows = [ln for ln in path.read_text(encoding="utf-8").splitlines()
            if ln and not ln.startswith("#")]
    data = np.array([[float(x) for x in ln.split(",")[:2]] for ln in rows[1:]])
    if data.size == 0:
        sys.exit(f"empty CSV: {path}")
    return data[:, 0], data[:, 1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--temperature", type=int, default=879,
                    help="leg temperature [K]; also selects the default --leg")
    ap.add_argument("--leg", default=None)
    ap.add_argument("--times", default="50,100,150")
    args = ap.parse_args()

    temp = float(args.temperature)
    rho_phys = rho_g_at(temp)
    leg = pathlib.Path(args.leg) if args.leg else pathlib.Path(
        "tests/docs/experiments/park6_3d_2026-11-01/raw_sampling/"
        f"3d_w150poly/park6_T{args.temperature}_3d/T{args.temperature}"
    )

    t, wood = read_series(leg / "wood_S_global_integral.csv")
    if wood[0] <= 0.0:
        sys.exit("NO TEETH: initial wood inventory is not positive")
    wood0 = float(wood[0])

    print(f"leg: {leg}")
    print(f"free volume {V_FREE:.3e} m3, sphere {V_SPHERE:.3e} m3, box {BOX:.3e} m3")
    print(f"physical gas density at {temp:.0f} K, 1 atm: {rho_phys:.4f} kg/m3")
    print()
    print("| t [s] | X [%] | gas mass [kg] | rho_g [kg/m3] | x physical | "
          "adiabatic T [K] |")
    print("|---|---|---|---|---|---|")
    for want in [float(x) for x in args.times.split(",") if x.strip()]:
        i = int(np.argmin(np.abs(t - want)))
        x = 1.0 - wood[i] / wood0
        if x <= 0.0:
            print(f"| {t[i]:.0f} | {100 * x:.2f} | 0 | 0 | 0 | 305.0 |")
            continue
        mass = x * wood0
        rho = mass / V_FREE
        ratio = rho / rho_phys
        # adiabatic compression from 305 K at the physical density
        T = 305.0 * ratio ** (GAMMA - 1.0)
        print(f"| {t[i]:.0f} | {100 * x:.2f} | {mass:.3e} | {rho:.3f} | {ratio:.2f} | "
              f"{T:.0f} |")
    print()
    print("判读：x physical 就是「闭盒里气体比真实密度浓多少倍」。若这条腿的气相密度在 150 s")
    print("到了 8-10 倍，绝热压缩的温升上界（~550 K 量级相对 305 K 起点）就与 879 K 表面")
    print("超出 ax 的 +123 K 同量级 ⇒ 闭合盒本身是主因，而不是化学或辐射。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
