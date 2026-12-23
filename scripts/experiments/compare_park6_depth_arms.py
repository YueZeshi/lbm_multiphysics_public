"""Role: 把多支腿在「同一单元中心深度」上的表面温度排成对照表。

为什么需要它：`src/LBM/sampling.py` 用 `int(round(z/dx))` 定位采样格，同一固定 z
在不同网格上落在不同物理深度（等深度修正见 README §7.10（六））。因此跨网格比较
必须先按单元中心对齐深度，再比较温度；本工具只读各支腿已经导出的
`TS_d<depth>_point.csv` / `TF_d<depth>_point.csv`（由
`scripts/experiments/build_park6_depth_profiles.py` 生成的配置产出）。

Callers:
    scripts/experiments/build_park6_depth_profiles.py  生成等深度采样配置
    scripts/experiments/compare_park6_depth_profiles.py 三点外推收敛值（本工具给原始臂表）
    tests/docs/experiments/park6_3d_2026-11-01/README.md §7.10/§7.11 引用本工具的读数

用法示例（封壳对照）：
    python scripts/experiments/compare_park6_depth_arms.py \
        --arm "box53_1mm=runs/park6_depth/3d_1mm/T879" \
        --arm "box106_1mm=runs/park6_depth/3d_box106/T879" \
        --arm "ax_1mm=runs/park6_depth/ax_1mm/T879" \
        --arm "ax_0p5mm=runs/park6_depth/ax_0p5mm/T879" \
        --depth 11.5 --times "6,7,9,10"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _read_csv(path: Path):
    """Read `t,value` CSV; strip NUL bytes (mid-write truncation) and non-finite rows."""
    if not path.is_file():
        return None, None
    raw = path.read_bytes().decode("utf-8", errors="replace").replace("\x00", "")
    rows = []
    for line in raw.splitlines()[1:]:
        parts = line.split(",")
        if len(parts) < 2:
            continue
        try:
            t, v = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if not (np.isfinite(t) and np.isfinite(v)):
            continue
        rows.append((t, v))
    if not rows:
        return None, None
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0], arr[:, 1]


def _tag(depth: float) -> str:
    """11.5 -> '11p5' (sampling tags use 'p' for the decimal point)."""
    text = f"{depth:g}".replace(".", "p")
    return text


def _interp(times: np.ndarray, values: np.ndarray, want: np.ndarray) -> np.ndarray:
    order = np.argsort(times)
    return np.interp(want, times[order], values[order], left=np.nan, right=np.nan)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", action="append", default=[], metavar="LABEL=DIR",
                    help="一条腿：标签=目录（目录里有 TS_d<depth>_point.csv）")
    ap.add_argument("--depth", type=float, default=11.5, help="单元中心深度 [mm]")
    ap.add_argument("--times", type=str, default="3,5,7,9,10", help="逗号分隔的时刻 [s]")
    ap.add_argument("--field", choices=("TS", "TF"), default="TS")
    ap.add_argument("--csv", type=Path, default=None, help="可选：把表写成 CSV")
    args = ap.parse_args(argv)

    if not args.arm:
        print("no --arm given", file=sys.stderr)
        return 1
    times = np.asarray([float(x) for x in args.times.split(",") if x.strip()], dtype=float)
    tag = _tag(args.depth)

    arms: list[tuple[str, np.ndarray]] = []
    for spec in args.arm:
        if "=" not in spec:
            print(f"bad --arm spec: {spec!r} (want LABEL=DIR)", file=sys.stderr)
            return 1
        label, path_text = spec.split("=", 1)
        directory = Path(path_text)
        if not directory.is_absolute():
            directory = ROOT / directory
        fname = f"{args.field}_d{tag}_point.csv"
        t, v = _read_csv(directory / fname)
        if t is None:
            print(f"! {label}: missing/empty {fname} in {directory}", file=sys.stderr)
            continue
        arms.append((label, _interp(t, v, times)))
    if not arms:
        print("no arm had the requested depth — nothing to compare", file=sys.stderr)
        return 1

    header = f"{args.field} at cell-centre depth {args.depth:g} mm [K]"
    print(header)
    print("| t [s] | " + " | ".join(label for label, _ in arms) + " |")
    print("|---" * (len(arms) + 1) + "|")
    for i, t in enumerate(times):
        cells = []
        for _, series in arms:
            value = series[i]
            cells.append("–" if not np.isfinite(value) else f"{value:.2f}")
        print(f"| {t:g} | " + " | ".join(cells) + " |")

    if args.csv is not None:
        out = Path(args.csv)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = ["t_s," + ",".join(label for label, _ in arms)]
        for i, t in enumerate(times):
            row = [f"{t:g}"]
            for _, series in arms:
                value = series[i]
                row.append("" if not np.isfinite(value) else f"{value:.6f}")
            lines.append(",".join(row))
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
