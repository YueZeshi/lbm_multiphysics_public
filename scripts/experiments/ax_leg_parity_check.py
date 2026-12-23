"""两条腿的采样 CSV 逐列比对：判断「代码变了、算例没变」时输出是否仍然相同。

用途 = 合并/重构后的**逐位 parity** 检查（AGENTS 的「不静默降级」在数据侧的对应物）：
把同一份 config 在两棵代码树上跑出来的 `sampling_<leg>/*.csv` 对齐比较。

判定位用**文本行**（runner 写的是全精度科学计数，文本相同 ⇒ 数值逐位相同，
比 float 往返更严），幅度用解析后的 float。三种结局：

  bit-identical —— 公共行文本完全相同（该代码路径未被触碰）
  DRIFTED       —— 有非零差 ⇒ 行为变了，需归因
  SKIP          —— 只在单边存在 / 无公共行

用法：
  python scripts/experiments/ax_leg_parity_check.py <dirA> <dirB> [--cols a.csv,b.csv]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def _load(path: Path) -> tuple[np.ndarray, list[str], list[str]]:
    with open(path, encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    hdr = lines[0].split(",")
    rows = [ln.split(",") for ln in lines[1:]]
    return np.array([[float(x) for x in r] for r in rows], dtype=np.float64), hdr, lines[1:]


def compare(dir_a: Path, dir_b: Path, only: set[str] | None = None) -> bool:
    names_b = {p.name for p in dir_b.glob("*.csv")}
    drift = False
    for pa in sorted(dir_a.glob("*.csv")):
        if only and pa.name not in only:
            continue
        if pa.name not in names_b:
            print(f"{pa.name:<44s} SKIP (missing in B)")
            continue
        A, hdr, ta = _load(pa)
        B, _, tb = _load(dir_b / pa.name)
        n = min(len(ta), len(tb))
        if n == 0:
            print(f"{pa.name:<44s} no common rows")
            continue
        same = all(ta[k] == tb[k] for k in range(n))
        drift |= not same
        worst_rel, worst_abs, worst_col = 0.0, 0.0, "—"
        for k in range(1, min(A.shape[1], B.shape[1])):
            d = np.abs(A[:n, k] - B[:n, k])
            scale = max(float(np.abs(A[:n, k]).max()), 1e-300)
            if float(d.max()) / scale > worst_rel:
                worst_rel, worst_abs = float(d.max()) / scale, float(d.max())
                worst_col = hdr[k] if k < len(hdr) else f"col{k}"
        print(f"{pa.name:<44s} rows={n:5d}  {'bit-identical' if same else 'DRIFTED':13s}  "
              f"worst rel={worst_rel:.3e} (abs {worst_abs:.3e}) col={worst_col}"
              + ("" if len(ta) == len(tb) else f"  [截断: A={len(ta)} B={len(tb)}]"))
    return drift


def main(argv: list[str]) -> int:
    only, pos, i = None, [], 0
    while i < len(argv):
        if argv[i] == "--cols":
            only = {c.strip() for c in argv[i + 1].split(",")}
            i += 2
        else:
            pos.append(argv[i]); i += 1
    a, b = Path(pos[0]), Path(pos[1])
    print(f"A = {a}\nB = {b}\n")
    return 1 if compare(a, b, only) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
