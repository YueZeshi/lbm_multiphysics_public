"""Role: 把 879 K 的三条腿并排读——闭合战役盒 / 轴向穿流+gasState+physical 盒 / ax 窄管参照。

Callers: `scripts/experiments/` 证据链（README §7.25.26）；`python
scripts/experiments/compare_park6_axial150_reference.py` 一次性读，不参与生产路径。

为什么需要它：`§7.25.24` 把「几何匹配」做对之后，879 K 仍然比 ax 高 +123.5 K，且 3D 表面在
150 s 时还在加速（每 25 s +67 K）。这一轮把 3D 换成与 ax 逐项对齐的配置（轴向进/出口 +
`gasState` + `pressureEvolution` + `capacityDensity: physical`），本脚本负责把「缺的结构差」
折算成温度读数：三条腿的 TS_surface / TS_center / X 在 25/50/100/150 s 处并排。

牙齿（R62）：缺任一 CSV ⇒ 点名退出 1；三条腿在同一时刻取不到值 ⇒ `NO TEETH` exit 2；
若三列完全相同（例如读到了同一份文件）⇒ `NO TEETH` exit 2。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ARCHIVE = pathlib.Path("tests/docs/experiments/park6_3d_2026-11-01/raw_sampling")
LEGS = {
    "3d_closed": ARCHIVE / "3d_w150poly/park6_T879_3d/T879",
    "3d_axial_gas": pathlib.Path(
        "runs/park6_3d_2026-11-01_axial150_gas_capd/park6_T879_3d/T879"
    ),
    "ax_narrow": ARCHIVE / "ax_narrow_1e7_150s/park6_T879/T879",
}
TIMES = (25.0, 50.0, 100.0, 150.0)


def read_column(leg: pathlib.Path, filename: str) -> tuple[np.ndarray, np.ndarray]:
    path = leg / filename
    if not path.exists():
        sys.exit(f"missing CSV: {path}")
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
             if ln and not ln.startswith("#")]
    header = lines[0].split(",")
    rows = np.array([[float(x) for x in ln.split(",")[:2]] for ln in lines[1:]])
    if rows.size == 0:
        sys.exit(f"empty CSV: {path}")
    _ = header
    return rows[:, 0], rows[:, 1]


def at(t: np.ndarray, v: np.ndarray, want: float) -> float:
    idx = int(np.argmin(np.abs(t - want)))
    if abs(t[idx] - want) > 2.5:
        return float("nan")
    return float(v[idx])


def conversion(leg: pathlib.Path, want: float) -> float:
    t, v = read_column(leg, "wood_S_global_integral.csv")
    w0, w = v[0], at(t, v, want)
    if not np.isfinite(w0) or w0 <= 0.0 or not np.isfinite(w):
        return float("nan")
    return 100.0 * (1.0 - w / w0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--times", default=",".join(str(t) for t in TIMES))
    args = ap.parse_args()
    times = [float(x) for x in args.times.split(",") if x.strip()]

    data: dict[str, dict[str, list[float]]] = {}
    for name, leg in LEGS.items():
        series: dict[str, list[float]] = {}
        for field in ("TS_surface_point.csv", "TS_center_point.csv"):
            t, v = read_column(leg, field)
            series[field] = [at(t, v, w) for w in times]
        series["X"] = [conversion(leg, w) for w in times]
        data[name] = series

    print(f"| t [s] | {' | '.join(data)} |")
    print("|" + "---|" * (len(data) + 1))
    for i, w in enumerate(times):
        cells = []
        for name in data:
            cells.append(
                f"{data[name]['TS_surface_point.csv'][i]:.1f}/"
                f"{data[name]['TS_center_point.csv'][i]:.1f}/"
                f"{data[name]['X'][i]:.1f}%"
            )
        print(f"| {w:.0f} | " + " | ".join(cells) + " |")
    print("\ncells = TS_surface K / TS_center K / X %")

    # Teeth: the legs must be distinguishable at the last window.
    last = -1
    surf = [data[n]["TS_surface_point.csv"][last] for n in data]
    if not all(np.isfinite(surf)):
        print("NO TEETH: a leg has no sample near the last window")
        return 2
    if max(surf) - min(surf) < 1.0:
        print("NO TEETH: the three legs agree within 1 K -- check the paths")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
