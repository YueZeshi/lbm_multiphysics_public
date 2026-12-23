"""macro-TGA 688K sep（辐射/换热解耦）对比分析 — 纯后处理，无 JIT。

对比基线（exchangeSurface=100 共享辐射/换热）与 sep（exchangeSurface=100 换热
+ radiationProperties.surfaceSV=13 辐射）的 sampling 输出，提取：
  - te: wood 积分降至初值 10% 的时刻（本脚本口径；OF 论文的 te 定义是 "char 纯度
    达 1"，两者不同口径，锚点已按本脚本口径从 OF 实跑结果重算，见下）
  - char 终态分数（char/wood0）
  - TS_center 终态

参考锚点（porGasiFoam macroTGA_688K 实跑，判据同本脚本 wood<=10%·m0）：
  te = 345.8 s (wedge) / 369.7 s (full3D)；char/m0@end = 0.2275 / 0.2302。
  重算：python scripts/cases/of_macro_tga_anchors.py
  旧引用 te=591 s 是 Zuk 论文 "first time Y_char=1" 的图读数（实跑 char 纯度
  0.99~0.999 之间 = 523~679 s），char=0.27 是 Park 实验值 —— 二者都不可与本脚本
  的 wood<=10% 判据直接比。
基线 3D 688K：te=380s，char=0.211（sampling_3d_macro，600s 完整曲线）。

用法：
    .venv/Scripts/python.exe scripts/experiments/analyze_macro_sep.py \
        sampling_3d_macro_688_sep [更多目录...]
不传目录时自动对比基线 + sep 默认输出目录（若存在）。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):  # Windows cp936 控制台下中文表格
    sys.stdout.reconfigure(encoding="utf-8")

# (目录名, 说明) — 688K macro-TGA 家族
DEFAULT_RUNS = [
    ("sampling_3d_macro", "3D 688K 基线 (S/V=100 共享)"),
    ("sampling_3d_macro_688_sep", "3D 688K sep (换热100/辐射13)"),
    ("sampling_3d_macro_688_sep_ext", "3D 688K sep 延长 1000s (取 char 终态)"),
    ("sampling_3d_macro_sep", "3D 879K sep (换热100/辐射13)"),
]

# porGasiFoam macroTGA_688K 实跑锚点，判据与本脚本一致（wood<=10%·m0；char/m0@end）。
# 元组 = (wedge 1960 格, full3D 18132 格)；重算见 scripts/cases/of_macro_tga_anchors.py。
# 勿与 Zuk 论文文字的 te=591 s（"Y_char=1" 图读数 ≈ char 纯度 0.99~0.999 = 523~679 s）、
# 或 Park 实验 char=0.27 混用。
OF_TE_688 = (345.8, 369.7)
OF_CHAR_688 = (0.2275, 0.2302)
OF_TS_CENTER_END = (703.4, 702.4)  # K，OF 中心探针 Ts@1200 s（对应本脚本 TS_center 列）


def read_series(csv_path: Path) -> dict[float, float]:
    """读 sampling 单列 CSV → {t: value}，跳过 # 头与表头行。"""
    if not csv_path.exists():
        raise FileNotFoundError(str(csv_path))
    out: dict[float, float] = {}
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    for r in rows[1:]:
        if not r or not r[0]:
            continue
        try:
            out[float(r[0])] = float(r[1])
        except ValueError:
            continue  # 表头行 't (s),...'
    return out


def metrics(run_dir: Path) -> tuple[str, str, str]:
    wood = read_series(run_dir / "wood_S_global_integral.csv")
    char = read_series(run_dir / "char_S_global_integral.csv")
    ts = read_series(run_dir / "TS_center_point.csv")
    w0 = next(iter(wood.values()))
    te = next((t for t in sorted(wood) if wood[t] <= 0.10 * w0), None)
    char_frac = char[max(char)] / w0
    te_s = f"{te:.0f}" if te is not None else f">{max(wood):.0f}"
    return te_s, f"{char_frac:.3f}", f"{ts[max(ts)]:.1f}"


def main(argv: list[str]) -> int:
    runs = [(Path(d), d) for d in argv[1:]] or [
        (Path(d), f"{d} — {note}") for d, note in DEFAULT_RUNS
    ]
    print(f"{'run':44s} {'te[s]':>7s} {'char':>7s} {'TS_c[K]':>8s}")
    for leg, (te, ch, tsc) in zip(("wedge", "full3D"),
                                  zip(OF_TE_688, OF_CHAR_688, OF_TS_CENTER_END)):
        print(f"{'OF porGasiFoam 688K 锚点 (' + leg + ', wood<=10%)':44s} "
              f"{te:7.0f} {ch:7.4f} {tsc:8.1f}")
    for run_dir, label in runs:
        try:
            te, ch, tsc = metrics(run_dir)
        except FileNotFoundError as e:
            # read_series 手动 raise → e.filename 为 None，路径在 args[0]
            print(f"{label:44s} {'—':>7s} {'—':>7s} {'—':>8s}  (缺 {e.args[0]})")
            continue
        print(f"{label:44s} {te:>7s} {ch:>7s} {tsc:>8s}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
