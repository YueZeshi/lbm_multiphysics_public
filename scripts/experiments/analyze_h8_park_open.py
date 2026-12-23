"""analyze_h8_park_open.py — H8 §13.5③ park_open 对照分析（纯后处理）。

对比 baseline（无气相辐射）与 fex（radiationProperties.
fluidExchangeSurface=5.0）两腿的 sampling 输出：
  - tar 积分终态 + tar 出流累计（R5 产物去向）
  - syngas 积分终态 + 出流累计（R2/R6 通路）
  - TF_center 终态（尾流/气相温度响应）
判据（REFIX §13.5③ 动机）：fluidExchangeSurface 开启后尾流 TF 升温，
R6（tar→syngas，气相，用 TF）裂解加速 → fex 腿 tar 出流/积分低于
baseline、syngas 相应更高。

用法：
    .venv/Scripts/python.exe scripts/experiments/analyze_h8_park_open.py \
        sampling_3d sampling_3d_open_fex
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def _read_series(path: Path):
    """读 sampling CSV → (t, value) 列表（跳过 # 注释与表头）。"""
    if not path.exists():
        return None
    ts, vs = [], []
    with path.open() as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#") or row[0] == "t (s)":
                continue
            try:
                ts.append(float(row[0]))
                vs.append(float(row[-1]))
            except ValueError:
                continue
    return (ts, vs) if ts else None


def _summarize(tag: str, d: str):
    p = Path(d)
    out = {"dir": d}
    for key, fname in (
        ("tar", "tar_S_global_integral.csv"),
        ("syngas", "syngas_S_global_integral.csv"),
        ("tar_out", "tar_outlet_outlet_flux.csv"),
        ("syngas_out", "syngas_outlet_outlet_flux.csv"),
        ("tf_center", "TF_center_point.csv"),
    ):
        ser = _read_series(p / fname)
        out[key] = ser
    parts = [f"[{tag}] {d}"]
    if out["tar"]:
        ts, vs = out["tar"]
        parts.append(f"tar_integral(t={ts[-1]:.0f}s)={vs[-1]:.4e}")
    if out["syngas"]:
        ts, vs = out["syngas"]
        parts.append(f"syngas_integral={vs[-1]:.4e}")
    if out["tar_out"]:
        ts, vs = out["tar_out"]
        parts.append(f"tar_out_cum={vs[-1]:.4e} kg")
    if out["syngas_out"]:
        ts, vs = out["syngas_out"]
        parts.append(f"syngas_out_cum={vs[-1]:.4e} kg")
    if out["tf_center"]:
        ts, vs = out["tf_center"]
        parts.append(f"TF_center_final={vs[-1]:.1f} K (max={max(vs):.1f})")
    print("  ".join(parts))
    return out


def main():
    dirs = sys.argv[1:] or ["sampling_3d", "sampling_3d_open_fex"]
    tag = ("baseline", "fex")
    results = [_summarize(tag[i] if i < len(tag) else f"leg{i}", d) for i, d in enumerate(dirs)]
    if len(results) == 2 and all(r.get("tar_out") for r in results):
        (b, f) = results
        tb = b["tar_out"][1][-1]
        tf_ = f["tar_out"][1][-1]
        if tb > 0:
            print(f"\nH8③ 判据: fex tar 出流 = {tf_:.3e} vs baseline {tb:.3e} "
                  f"({(tf_ - tb) / tb:+.1%})——负值 = R6 裂解加速（尾流 TF 升温）")


if __name__ == "__main__":
    main()
