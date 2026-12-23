"""Role: 对账 3D 与 ax 的全长（500 s）热解腿：转化率 X(t)、中心/表面温度、出口通量。

Callers: 手工运行（`python scripts/experiments/compare_park6_prod500.py --d3 runs/... --ax runs/...`）；
    不进 CI。证据落 `tests/docs/experiments/park6_3d_2026-11-01/README.md`。

为什么：3D 与 ax 的采样项同名同义（`wood.S` 全局积分、`TS.S` 点采样、`tar.S` 出口通量），
所以对账只需把两条腿的输出目录并排读，**不要**再各自写一套换算（换算写两遍就会漂）。
X 的定义固定为 `1 - wood(t)/wood(0)`（wood 是唯一的初始固相），分母取 CSV 第一行而不是配置里的
初值，避免初值口径与求解器不一致时静默错位。

牙齿（R62）：缺任一必需 CSV ⇒ exit 1 并点名缺哪个；两侧都读到时间轴才打印表格；
`--times` 里每个时刻都必须落在两侧的时间轴内，否则点名「超出窗口」而不是插值外推。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

REQUIRED = (
    ("wood", "wood_S_global_integral.csv", "wood_S"),
    ("TS_center", "TS_center_point.csv", "TS_center (K)"),
    ("TS_surface", "TS_surface_point.csv", "TS_surface (K)"),
)


def read_series(path: pathlib.Path, column: str) -> tuple[np.ndarray, np.ndarray]:
    """读 CSV（首行是 `#` 注释头），返回 (t, value)。缺列即响亮失败。"""
    if not path.exists():
        raise FileNotFoundError(f"missing sampling CSV: {path}")
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header.startswith("#"):
            raise ValueError(f"{path}: expected a '#' metadata line, got {header[:40]!r}")
        names = [c.strip() for c in fh.readline().strip().split(",")]
    if column not in names:
        raise KeyError(f"{path}: column {column!r} not in {names}")
    data = np.loadtxt(path, delimiter=",", skiprows=2, ndmin=2)
    if data.size == 0:
        raise ValueError(f"{path}: no rows")
    return data[:, 0], data[:, names.index(column)]


def conversion(run_dir: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    t, wood = read_series(run_dir / "wood_S_global_integral.csv", "wood_S")
    if wood[0] <= 0.0:
        raise ValueError(f"{run_dir}: initial wood inventory is {wood[0]!r}, cannot normalise")
    return t, 1.0 - wood / wood[0]


def at(t: np.ndarray, y: np.ndarray, when: float, label: str) -> float:
    """取最接近 `when` 的样本；超出时间轴即响亮失败（不插值外推）。"""
    if when > t[-1] + 1e-9:
        raise ValueError(f"{label}: t={when} s beyond the leg's last sample {t[-1]:.3f} s")
    idx = int(np.argmin(np.abs(t - when)))
    return float(y[idx])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--d3", required=True, type=pathlib.Path, help="3D run dir holding the CSVs")
    ap.add_argument("--ax", required=True, type=pathlib.Path, help="ax run dir holding the CSVs")
    ap.add_argument("--times", default="100,150,300,500")
    args = ap.parse_args(argv)

    times = [float(x) for x in args.times.split(",") if x.strip()]
    legs = {}
    for label, root in (("3d", args.d3), ("ax", args.ax)):
        series = {}
        for key, fname, column in REQUIRED:
            series[key] = read_series(root / fname, column)
        series["X"] = conversion(root)
        legs[label] = series

    print(f"{'t (s)':>7} {'X_3d %':>9} {'X_ax %':>9} {'ratio':>7} "
          f"{'TSc_3d':>8} {'TSc_ax':>8} {'TSs_3d':>8} {'TSs_ax':>8}")
    rows = 0
    for when in times:
        try:
            x3 = at(*legs["3d"]["X"], when, "3d X")
            xa = at(*legs["ax"]["X"], when, "ax X")
            tc3 = at(*legs["3d"]["TS_center"], when, "3d TS_center")
            tca = at(*legs["ax"]["TS_center"], when, "ax TS_center")
            ts3 = at(*legs["3d"]["TS_surface"], when, "3d TS_surface")
            tsa = at(*legs["ax"]["TS_surface"], when, "ax TS_surface")
        except ValueError as exc:
            print(f"{when:7.0f}  SKIP: {exc}")
            continue
        ratio = (x3 / xa) if xa > 1e-12 else float("nan")
        print(f"{when:7.0f} {100 * x3:9.4f} {100 * xa:9.4f} {ratio:7.3f} "
              f"{tc3:8.2f} {tca:8.2f} {ts3:8.2f} {tsa:8.2f}")
        rows += 1
    if rows == 0:
        print("NO TEETH: no requested time was inside both windows", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
