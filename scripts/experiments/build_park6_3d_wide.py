#!/usr/bin/env python3
"""Role: 从 53 mm 方箱孪生派生出「忠实包络」106 mm 方箱孪生（几何敏感度单腿）。

Callers: 六温度主战役跑完后，由 agent 手动跑一条 T879、短窗的对照腿，用来量化
         「方箱半宽 53 mm vs ax 圆柱半径 53 mm」这一几何残差对加热的影响。

背景：ax 是 2D 轴对称、径向域 r∈[0, 53] mm（= 直径 106 mm 炉管），球在轴上，球面到
侧壁 40.3 mm；本次主战役的 3D 方箱是 53×53 mm，球心在半宽处，球面到侧壁只有 13.8 mm。
两者都叫「53」，但包络尺度差一倍，所以另做 106×106×300 mm 方箱（球面到侧壁 40.3 mm，
与 ax 一致）的短窗对照，作为证据目录 README §7.2 的几何敏感度证据。

只做文本外科（R50：读—改—写、显式 utf-8、保留 LF），不重排 YAML。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "configs/park6_3d_2026-11-01/T{T}_park6_3d.yaml"
OUT = REPO / "configs/park6_3d_2026-11-01/wide/T{T}_park6_3d_box106.yaml"


def build(temp: int, end: float) -> Path:
    """Rewrite one 53 mm twin into the 106 mm enclosure variant."""
    src = Path(str(SRC).format(T=temp))
    lines = src.read_text(encoding="utf-8").split("\n")

    # 1) spaceControl geometry: 0.053, 0.053 -> 0.106, 0.106 (axial 0.3 unchanged)
    geo_start = lines.index("  geometry:")
    replaced = 0
    for idx in range(geo_start + 1, geo_start + 4):
        if lines[idx].strip() == "- 0.053":
            lines[idx] = lines[idx].replace("0.053", "0.106")
            replaced += 1
    if replaced != 2:
        raise SystemExit(f"geometry rewrite hit {replaced} entries (want 2)")

    # 2) every 0.0265 coordinate (sphere centre x/y + 7 sampling points x/y) -> 0.053
    coord_hits = sum(1 for line in lines if "0.0265" in line)
    if coord_hits != 16:
        raise SystemExit(f"coordinate rewrite would hit {coord_hits} lines (want 16)")
    lines = [line.replace("0.0265", "0.053") for line in lines]

    # 3) name / run root / end time (single occurrence each)
    def sub_one(pattern: str, repl: str, *, regex: bool = False) -> None:
        hits = [i for i, line in enumerate(lines)
                if (re.search(pattern, line) if regex else pattern in line)]
        if len(hits) != 1:
            raise SystemExit(f"{pattern!r} matched {len(hits)} lines (want 1)")
        idx = hits[0]
        lines[idx] = (re.sub(pattern, repl, lines[idx]) if regex
                      else lines[idx].replace(pattern, repl))

    sub_one(f"name: park3_T{temp}_park6_3d", f"name: park3_T{temp}_park6_3d_box106")
    # run root appears in 4 output blocks (vtk / checkpoint / snapshot / sampling)
    root_hits = sum(1 for line in lines if "runs/park6_3d_2026-11-01/" in line)
    if root_hits != 4:
        raise SystemExit(f"run-root rewrite would hit {root_hits} lines (want 4)")
    lines = [line.replace("runs/park6_3d_2026-11-01/", "runs/park6_3d_2026-11-01_box106/")
             for line in lines]
    sub_one(r"^(\s*endTime:\s*)\S+\s*$", rf"\g<1>{end:g}", regex=True)
    # the twin keeps ax's darcy 6e10; the sensitive leg must use the campaign's stable 1e7
    sub_one(r"^(\s*darcy:\s*)\S+\s*$", r"\g<1>10000000.0", regex=True)

    out = Path(str(OUT).format(T=temp))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", type=int, default=879)
    ap.add_argument("--end", type=float, default=20.0)
    args = ap.parse_args()
    out = build(args.temp, args.end)
    print(f"wrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
