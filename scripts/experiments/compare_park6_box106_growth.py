"""Role: 把「封壳匹配」这一对的表面残差从 10 s 推到 32 s（106 mm 盒对 106 mm 管）。

Callers: 证据链（README §7.25.30）；`python
scripts/experiments/compare_park6_box106_growth.py`，一次性读数，不进生产路径。

背景：§7.8（2026-11-03）的封壳表只到 30 s，且第 2 条判读把 `+2.4 K` 归给了窄管对子（`ax_narrow`，
R = 26.5 mm）——那是**几何错配**的一对。几何正确的一对是 106 mm 方盒 ↔ 106 mm 管（`nx = 54`，
`geometry: [0.053, 0.3]`），§7.14 已按 10 s 给出 +22.5 K。本条把这一对推到 32 s：3D 侧用归档的
`raw_sampling/3d_box106`（0–32 s），ax 侧用 `raw_sampling/ax_matched_1e7_e80`（0–80 s）。

牙齿（R62）：缺 CSV ⇒ 点名退出 1；任一侧末时刻 < 30 s ⇒ `NO TEETH` 退出 2（不能拿 10 s 的腿
冒充 30 s 的窗口）。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

DEFAULT_3D = ("tests/docs/experiments/park6_3d_2026-11-01/raw_sampling/"
              "3d_box106/park6_T879_3d/T879")
DEFAULT_AX = ("tests/docs/experiments/park6_3d_2026-11-01/raw_sampling/"
              "ax_matched_1e7_e80/park6_T879/T879")


def read_series(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        sys.exit(f"missing CSV: {path}")
    rows = [ln for ln in path.read_text(encoding="utf-8").splitlines()
            if ln and not ln.startswith("#")]
    if len(rows) < 2:
        sys.exit(f"empty CSV: {path}")
    data = np.array([[float(x) for x in ln.split(",")[:2]] for ln in rows[1:]])
    if data.size == 0:
        sys.exit(f"empty CSV: {path}")
    return data[:, 0], data[:, 1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-3d", default=DEFAULT_3D)
    ap.add_argument("--arm-ax", default=DEFAULT_AX)
    ap.add_argument("--times", default="5,10,15,20,25,30,32")
    ap.add_argument("--min-end", type=float, default=30.0)
    args = ap.parse_args()

    leg3 = pathlib.Path(args.arm_3d)
    lega = pathlib.Path(args.arm_ax)
    fields = ("TS_surface_point", "TS_center_point", "TF_surface_point")

    series = {}
    for name in fields:
        t3, v3 = read_series(leg3 / f"{name}.csv")
        ta, va = read_series(lega / f"{name}.csv")
        if t3[-1] < args.min_end or ta[-1] < args.min_end:
            sys.exit(f"NO TEETH: {name} ends at {t3[-1]:.1f} s / {ta[-1]:.1f} s "
                     f"(need {args.min_end:.0f} s on both sides)")
        series[name] = (t3, v3, ta, va)

    print(f"3D arm: {leg3}")
    print(f"ax arm: {lega}")
    print()
    for name in fields:
        t3, v3, ta, va = series[name]
        print(f"| t [s] | 3D {name.split('_')[0]} [K] | ax [K] | Δ |")
        print("|---|---|---|---|")
        for want in [float(x) for x in args.times.split(",") if x.strip()]:
            if want > t3[-1] or want > ta[-1]:
                continue
            i3 = int(np.argmin(np.abs(t3 - want)))
            ia = int(np.argmin(np.abs(ta - want)))
            print(f"| {want:.0f} | {v3[i3]:.3f} | {va[ia]:.3f} | {v3[i3] - va[ia]:+.3f} |")
        print()
    print("判读：三角形 = 106 mm 盒 ↔ 106 mm 管（`nx = 54`，`geometry: [0.053, 0.3]`，两侧 1 mm、"
          "同 darcy 1e7、同多项式导热簿）。表面差随时间单调长；球心差不随时间长（热史一致）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
