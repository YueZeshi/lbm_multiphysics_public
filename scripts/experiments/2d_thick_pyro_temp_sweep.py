"""2D 热厚颗粒热解——炉温扫描（configs/thick_particle_2d.yaml 参数化）。

对 configs/thick_particle_2d.yaml（16 mm 方域、R=3 mm 圆颗粒、6 反应机理、
闭炉、45 s）做炉温扫描：patch 四面 thermalFluid fixedValue 为目标炉温，
生产模式运行并解析 sampling CSV，输出转化率曲线特征、char/tar/syngas
产率、TS_c 峰值与终态。

用法：
    .venv/Scripts/python.exe scripts/experiments/2d_thick_pyro_temp_sweep.py \
        --temps 673 773 873 973 [--steps 45000] [--out tmp/pyro_sweep]
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import ruamel.yaml  # noqa: E402  # 与 CLI 同源：YAML 1.2，`5e-4` 解析为 float


def load_base_config() -> dict:
    yp = ruamel.yaml.YAML()
    with open(REPO / "configs" / "thick_particle_2d.yaml", encoding="utf-8") as f:
        cfg = yp.load(f)
    return cfg


def patch_config(cfg: dict, t_amb: float, out_root: Path, steps: int) -> dict:
    """Patch furnace temperature (4 faces) + per-T output isolation."""
    import copy

    cfg = copy.deepcopy(cfg)
    cfg["basic"]["name"] = f"thick2d_T{t_amb}"
    cfg["basic"]["arch"] = "cpu"  # 本机无独显；32×32 CPU 最优（AGENTS 性能基线）
    for face in ("left", "right", "down", "up"):
        fv = cfg["boundaryCondition"][face]["thermalFluid"]
        assert fv["type"] == "fixedValue", f"unexpected thermal BC {fv['type']}"
        fv["value"] = float(t_amb)
    tag = f"_T{t_amb:g}"
    cfg["outputControl"]["vtk"]["path"] = f"vtk_2d{tag}"
    cfg["outputControl"]["snapshot"]["path"] = f"snapshot_2d{tag}"
    cfg["outputControl"]["vtk"]["clear"] = False
    sampling = cfg.get("sampling", {})
    sampling["output_dir"] = str(out_root / f"sampling{tag}")
    sampling["clear"] = True
    cfg["sampling"] = sampling
    # 生产循环由 endTime/DT 决定步数；--steps 仅用于缩短（调试用）
    if steps:
        cfg["timeControl"]["endTime"] = int(steps) * float(cfg["timeControl"]["DT"])
    return cfg


def read_sampling(out_dir: Path, item: str, kind: str) -> list[tuple[float, float]]:
    path = out_dir / f"{item}_{kind}.csv"
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # "#,\"LBM simulation: ...\"" 元信息行
        next(reader)  # "t (s),<name>" 表头行
        for row in reader:
            rows.append((float(row[0]), float(row[1])))
    return rows


def analyze(t_amb: float, out_dir: Path) -> dict:
    wood = read_sampling(out_dir, "wood_S", "global_integral")
    char = read_sampling(out_dir, "char_S", "global_integral")
    tar = read_sampling(out_dir, "tar_S", "global_integral")
    gas = read_sampling(out_dir, "syngas_S", "global_integral")
    ts_c = read_sampling(out_dir, "TS_center", "point")

    w0 = wood[0][1]
    m0_scale = w0  # conv 定义与 报告一致：1 - W(t)/W(0)
    conv = [(t, 1.0 - w / m0_scale) for t, w in wood]

    def final(rows):
        return rows[-1][1]

    t_conv5 = next((t for t, c in conv if c >= 0.05), None)
    t_conv_half_max = next((t for t, c in conv if c >= conv[-1][1] / 2.0), None)
    ts_peak = max(v for _, v in ts_c)
    ts_final = ts_c[-1][1]
    return {
        "conv_final": conv[-1][1],
        "conv_t": conv,
        "char_mf": final(char) / m0_scale,
        "tar_mf": final(tar) / m0_scale,
        "gas_mf": final(gas) / m0_scale,
        "ts_peak": ts_peak,
        "ts_final": ts_final,
        "t_conv5": t_conv5,
        "t_half_of_final": t_conv_half_max,
        "umax_note": None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temps", type=float, nargs="+", default=[673, 773, 873, 973])
    ap.add_argument("--steps", type=int, default=None, help="覆盖步数（调试）")
    ap.add_argument("--out", default="tmp/pyro_sweep")
    args = ap.parse_args()

    out_root = REPO / args.out
    out_root.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pyro_sweep")
    logger.addHandler(logging.NullHandler())

    from LBM.app import run_case

    base = load_base_config()
    summary = []
    for t_amb in args.temps:
        print(f"\n=== 炉温 {t_amb} K ===", flush=True)
        cfg = patch_config(base, t_amb, out_root, args.steps)
        run_case(cfg, mode="production", logger=logger)
        out_dir = out_root / f"sampling_T{t_amb:g}"
        res = analyze(t_amb, out_dir)
        summary.append(res)
        print(f"conv_final={res['conv_final']:.4f}  char={res['char_mf']:.4f}  "
              f"tar={res['tar_mf']:.4f}  gas={res['gas_mf']:.4f}  "
              f"TS_peak={res['ts_peak']:.1f} K  TS_final={res['ts_final']:.1f} K  "
              f"t(conv5%)={res['t_conv5']} s", flush=True)
        # 保存转化曲线供后续绘图/比对
        curve = out_root / f"conv_T{t_amb:g}.csv"
        with open(curve, "w", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t (s)", "conv"])
            writer.writerows(res["conv_t"])

    print("\n=== 扫描汇总 ===")
    print(f"{'T_amb':>6} {'conv':>8} {'char_mf':>8} {'tar_mf':>8} {'gas_mf':>8} "
          f"{'TS_peak':>8} {'TS_fin':>8} {'t5%(s)':>8}")
    for t_amb, res in zip(args.temps, summary):
        t5 = f"{res['t_conv5']:.1f}" if res["t_conv5"] is not None else "-"
        print(f"{t_amb:>6.0f} {res['conv_final']:>8.4f} {res['char_mf']:>8.4f} "
              f"{res['tar_mf']:>8.4f} {res['gas_mf']:>8.4f} "
              f"{res['ts_peak']:>8.1f} {res['ts_final']:>8.1f} {t5:>8}")


if __name__ == "__main__":
    main()
