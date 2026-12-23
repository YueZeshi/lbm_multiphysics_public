"""Role: 对比 3D 盒形与 ax 环形两个卡尺的**转化率径向分布**（只读档案，不跑求解器）。

Callers: 人工（`python scripts/experiments/probe_conversion_profile.py ...`）与
`tests/misc/test_probe_conversion_profile.py`。

为什么需要：150 s 判据已经显示「同 X 下 3D 球心冷 17–23 K」「点燃后 3D 速率高 15–23 %」。
如果两侧总转化率相同却是**不同的径向分配**（3D 更多在壳层、更少在芯部），那么球心温度差就是
分配差的后果，而不是能量账差。本工具把这条假设变成可量化的表。

做法：
  1. 读每侧 t=0 与 t=t_end 的 `specie_wood_S`；
  2. 逐格 `X = 1 − wood(t)/wood(0)`（`wood(0) > 0` 的格才算固相）；
  3. 用**球半径**（两侧同一约定：`r = sqrt(r_cyl² + (z−z_c)²)`）分箱，权重 3D `dx³`、
     ax `2πr·dr·dz`（R23/R29）；
  4. 打印每箱的固相体积份额、两侧 `X`、以及「同总 X 下」的分布差。

无牙即退：缺文件、形状不符、`wood(0)` 全域为 0、箱内无固相 ⇒ exit 2。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _load(path: Path) -> dict:
    if not path.exists():
        print(f"NO TEETH: missing archive {path}", file=sys.stderr)
        raise SystemExit(2)
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _sphere_3d(a: dict, dx: float, zc: float, bins: np.ndarray):
    """3D 场按 `(nx, ny, nz)` 存（见 `validate_ckpt_shapes`）；球心在盒子横截面中心。"""
    wood = np.asarray(a["specie_wood_S"], dtype=np.float64)
    if wood.ndim != 3:
        print(f"NO TEETH: 3D wood rank {wood.ndim} != 3", file=sys.stderr)
        raise SystemExit(2)
    nx, ny, nz = wood.shape
    xc = nx * dx / 2.0
    yc = ny * dx / 2.0
    ii, jj, kk = np.ogrid[0:nx, 0:ny, 0:nz]
    r = np.sqrt(
        ((ii + 0.5) * dx - xc) ** 2
        + ((jj + 0.5) * dx - yc) ** 2
        + ((kk + 0.5) * dx - zc) ** 2
    )
    frac = np.asarray(a["solid"], dtype=np.float64)
    solid = frac > 0.0
    w = np.where(solid, dx**3 * frac, 0.0)
    return wood, r, w


def _ring_ax(a: dict, dx: float, zc: float, bins: np.ndarray):
    """ax 场是 `(nz, nr)` 半平面，每格是环（R23/R29）。"""
    wood = np.asarray(a["specie_wood_S"], dtype=np.float64)
    if wood.ndim != 2:
        print(f"NO TEETH: ax wood rank {wood.ndim} != 2", file=sys.stderr)
        raise SystemExit(2)
    nr, nz = wood.shape
    r_cyl = (np.arange(nr) + 0.5) * dx
    r = np.sqrt(r_cyl[:, None] ** 2 + ((np.arange(nz) + 0.5) * dx - zc)[None, :] ** 2)
    frac = np.asarray(a["solid"], dtype=np.float64)
    solid = frac > 0.0
    w = np.where(solid, 2.0 * np.pi * r_cyl[:, None] * dx * dx * frac, 0.0) * np.ones((1, nz))
    return wood, r, w


def profile(a0: dict, a1: dict, kind: str, dx: float, centre: float, edges: np.ndarray):
    if kind == "3d":
        w0, r, w = _sphere_3d(a0, dx, centre, edges)
        w1, _, _ = _sphere_3d(a1, dx, centre, edges)
    else:
        w0, r, w = _ring_ax(a0, dx, centre, edges)
        w1, _, _ = _ring_ax(a1, dx, centre, edges)

    solid = (np.asarray(a0["solid"], dtype=np.float64) > 0.0) & (w0 > 0.0)
    if not np.any(solid):
        print("NO TEETH: no solid cells (solid>0 and wood(0)>0)", file=sys.stderr)
        raise SystemExit(2)

    out = []
    idx = np.digitize(r[solid], edges) - 1
    vol = w[solid]
    m0 = vol * w0[solid]
    m1 = vol * np.clip(w1[solid], 0.0, None)
    for b in range(len(edges) - 1):
        m = idx == b
        if not np.any(m) or m0[m].sum() <= 0.0:
            out.append((edges[b], edges[b + 1], 0.0, float("nan")))
            continue
        out.append((edges[b], edges[b + 1], float(vol[m].sum()), float(1.0 - m1[m].sum() / m0[m].sum())))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--three-d0", required=True, type=Path)
    ap.add_argument("--three-d1", required=True, type=Path)
    ap.add_argument("--ax0", required=True, type=Path)
    ap.add_argument("--ax1", required=True, type=Path)
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--centre", type=float, default=0.15)
    ap.add_argument("--rmax", type=float, default=0.013)
    ap.add_argument("--nbins", type=int, default=13)
    args = ap.parse_args()

    edges = np.linspace(0.0, args.rmax, args.nbins + 1)
    p3 = profile(_load(args.three_d0), _load(args.three_d1), "3d", args.dx, args.centre, edges)
    pa = profile(_load(args.ax0), _load(args.ax1), "ax", args.dx, args.centre, edges)

    v3 = sum(p[2] for p in p3)
    va = sum(p[2] for p in pa)
    if v3 <= 0.0 or va <= 0.0:
        print("NO TEETH: empty solid volume", file=sys.stderr)
        raise SystemExit(2)

    x3 = sum(p[2] * p[3] for p in p3 if p[2] > 0) / v3
    xa = sum(p[2] * p[3] for p in pa if p[2] > 0) / va

    print(f"# 固相体积 3D {v3*1e9:.3f} mm^3 / ax {va*1e9:.3f} mm^3；总转化率 3D {x3*100:.3f} % / ax {xa*100:.3f} %")
    print("| r [mm] | 固相份额 3D | X_3D [%] | 固相份额 ax | X_ax [%] | ΔX [pp] |")
    print("|---|---|---|---|---|---|")
    for (lo, hi, v3b, c3), (_, _, vab, ca) in zip(p3, pa):
        s3 = v3b / v3 * 100.0
        sa = vab / va * 100.0
        d = (c3 - ca) * 100.0 if np.isfinite(c3) and np.isfinite(ca) else float("nan")
        print(
            f"| {lo*1e3:.1f}–{hi*1e3:.1f} | {s3:5.1f} % | {c3*100:6.2f} | {sa:5.1f} % | {ca*100:6.2f} | {d:+5.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
