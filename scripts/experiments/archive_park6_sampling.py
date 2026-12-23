"""Role: 把求解器跑出来的采样 CSV 收进证据目录（run-tree 布局，便于 comparator 复现）。

Callers: 每次战役收尾时由 agent 手动跑一遍，把 `runs/` 里的易失产物固化成可提交的
         `tests/docs/experiments/<evidence>/raw_sampling/`。

为什么需要：`runs/`、`*.log`、`sampling/` 都被 .gitignore 忽略（R73），而报告里的表必须能被
脚本从仓库内文件复现（R68）。本脚本只做「复制 + 计数校验」，不做数值加工：

- 源：`runs/<campaign>/park6_T{T}_{suffix>/T{T}/*.csv`
- 目标：`tests/docs/experiments/<evidence>/raw_sampling/<dest>/park6_T{T}_{suffix}/T{T}/*.csv`

计数校验（R62 有牙）：每个温度至少 `--min-files` 个 CSV（默认 13，14 份采样里 `TF_surface_point.csv`
在极少数腿可能缺席），否则非 0 退出；一个都没复制也非 0 退出。
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_EVID = REPO / "tests/docs/experiments/park6_3d_2026-11-01"


def copy_leg(src_root: Path, dest_root: Path, temp: int, suffix: str, min_files: int) -> int:
    """Copy one leg's CSVs into the evidence tree; return the number of files copied."""
    src = src_root / f"park6_T{temp}_{suffix}" / f"T{temp}"
    if not src.is_dir():
        raise FileNotFoundError(f"leg dir not found: {src}")
    files = sorted(src.glob("*.csv"))
    if len(files) < min_files:
        raise ValueError(f"T{temp}: only {len(files)} CSVs in {src} (want >= {min_files})")
    dst = dest_root / f"park6_T{temp}_{suffix}" / f"T{temp}"
    dst.mkdir(parents=True, exist_ok=True)
    for path in files:
        shutil.copyfile(path, dst / path.name)
    return len(files)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src-root", required=True, help="campaign run root, e.g. runs/park6_3d_2026-11-01_w150poly")
    ap.add_argument("--dest", required=True, help="subdirectory under raw_sampling/, e.g. 3d_w150poly")
    ap.add_argument("--suffix", default="3d", help="leg dir suffix after park6_T{T}_ (default 3d)")
    ap.add_argument("--temps", required=True, help="comma-separated temperatures")
    ap.add_argument("--evidence", default=str(DEFAULT_EVID))
    ap.add_argument("--min-files", type=int, default=13)
    args = ap.parse_args()

    src_root = Path(args.src_root)
    if not src_root.is_absolute():
        src_root = REPO / src_root
    dest_root = Path(args.evidence) / "raw_sampling" / args.dest
    temps = [int(t) for t in args.temps.replace(" ", ",").split(",") if t]
    total = 0
    for temp in temps:
        count = copy_leg(src_root, dest_root, temp, args.suffix, args.min_files)
        total += count
        print(f"T{temp}: copied {count} CSVs -> {dest_root.relative_to(REPO)}")
    print(f"total {total} files over {len(temps)} temperatures")
    return 0 if total else 1


if __name__ == "__main__":
    raise SystemExit(main())
