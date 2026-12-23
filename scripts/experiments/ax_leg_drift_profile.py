#!/usr/bin/env python3
"""Growth profile of a bit-parity drift: rounding seed, or a behaviour change?

`ax_leg_parity_check.py` 只回答「是否逐位相同」。当答案为 DRIFTED 时必须再问一步：
差是**舍入分支**（LLVM fp-contraction / 语句序列变化，物理未变）还是**行为变化**。
本脚本按序列打印公共行的**首 / 中 / 末**相对差（取该行各列最坏值）与
**每帧成长因子中位数**：

  舍入分支   —— 首帧即非零、成长因子中位数 ≈ 1.00（温度差不再放大），
                存量类序列回到 f32 往返地板（~1e-15…1e-10）
  行为变化   —— 首帧为零、在某个物理时刻（新分支首次点火处）之后单调增长

Usage:
  python scripts/experiments/ax_leg_drift_profile.py <dirA> <dirB>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def rows(path: Path) -> np.ndarray:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")]
    return np.array([[float(x) for x in r.split(",")] for r in lines[1:]],
                     dtype=np.float64)


def main() -> int:
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    for pa in sorted(a.glob("*.csv")):
        pb = b / pa.name
        if not pb.exists():
            print(f"{pa.name:<44s} SKIP (missing in B)")
            continue
        A, B = rows(pa), rows(pb)
        n = min(len(A), len(B))
        if n < 2:
            print(f"{pa.name:<44s} 公共行不足（A={len(A)} B={len(B)}）")
            continue
        scale = np.maximum(np.abs(B[:n]).max(axis=1), 1e-300)
        d = np.abs(A[:n] - B[:n]).max(axis=1) / scale
        # 成长因子只在分母已非零的帧上取：0→x 的「首步比值」无意义（会炸成天文数字），
        # 而「首帧恰为 0」本身正是要打印的信息（见 d[0]）。
        live = d[:-1] > 0.0
        k = d[1:][live] / d[:-1][live]
        med = np.median(k) if k.size else float("nan")
        mx = k.max() if k.size else float("nan")
        print(f"{pa.name:<44s} first={d[0]:.2e} mid={d[n // 2]:.2e} "
              f"last={d[-1]:.2e}  growth/frame median={med:.4f} max={mx:.4f} "
              f"(n={k.size})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
