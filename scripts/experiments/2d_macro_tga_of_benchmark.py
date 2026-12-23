"""2D 宏观 TGA OF 对标驱动（Park 25.4mm model-3，configs/park_macro_2d_m3.yaml）。

变体参数：炉温（patch 四面 TF fixedValue + radiation.Tambient）与颗粒半径
（S/V 匹配等效圆柱 R_cyl = (2/3)·R_sph ≈ 8.47 mm）。运行后从 sampling CSV
提取 te_90（char 积分达终值 90% 的时刻）、char 终态、conv 终态、TS_c 峰值。

用法：
    .venv/Scripts/python.exe scripts/experiments/2d_macro_tga_of_benchmark.py \
        --tag 879_R127 --furnace 879 --radius 0.0127
    # Zuk Table 6 wood 相物性腿（）：
    .venv/Scripts/python.exe scripts/experiments/2d_macro_tga_of_benchmark.py \
        --tag 879_R127_wood --furnace 879 --solid-cp 2400 --solid-k 0.25 \
        --solid-diff 1.65e-7
"""

from __future__ import annotations

import argparse
import copy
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

import ruamel.yaml  # noqa: E402  # 与 CLI 同源：YAML 1.2，`1e-3` 解析为 float


def load_config() -> dict:
    yp = ruamel.yaml.YAML()
    with open(REPO / "configs" / "park_macro_2d_m3.yaml", encoding="utf-8") as f:
        return yp.load(f)


def patch(cfg: dict, tag: str, furnace: float, radius: float, steps: int | None,
          solid_cp: float | None, solid_k: float | None,
          solid_diff: float | None) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["basic"]["name"] = f"park_macro_2d_{tag}"
    # 入口速度列表补齐 3 分量（CLI 路径有预填充；直接传 dict 需自己做）
    vel = cfg["boundaryCondition"]["left"]["flow"].get("velocity")
    if isinstance(vel, list) and len(vel) < 3:
        cfg["boundaryCondition"]["left"]["flow"]["velocity"] = (
            [float(x) for x in vel] + [0.0] * (3 - len(vel)))
    cfg["geometry"]["wood_particle"]["radius"] = float(radius)
    for face in ("left", "right", "down", "up"):
        tf = cfg["boundaryCondition"][face]["thermalFluid"]
        if tf["type"] == "fixedValue":
            tf["value"] = float(furnace)
    cfg["radiationProperties"]["Tambient"] = float(furnace)
    # 固相物性 override（Zuk Table 6 wood 相：cp=2400 / k=0.25 /
    # thermalDiff=1.65e-7；cp 通过 TS 源项容量 ρ_s·c_p 生效，thermalDiff
    # 在 DX=DT=1e-3 下低于 D_lu 扩散底 4.27e-3、被地板抬高，见
    # _scalarField._init_mrt_rates——conduction 数值不受其影响，如实记录）
    sol = cfg["thermalPropertiesSolid"]
    if solid_cp is not None:
        sol["capacity"]["value"] = float(solid_cp)
    if solid_k is not None:
        sol["conductivity"]["value"] = float(solid_k)
    if solid_diff is not None:
        sol["thermalDiff"]["value"] = float(solid_diff)
    tag_s = tag.replace(".", "p")
    cfg["basic"]["name"] = f"park_macro_2d_{tag_s}"
    cfg["outputControl"]["vtk"]["path"] = f"vtk_2d_macro_{tag_s}"
    cfg["outputControl"]["snapshot"]["path"] = f"snapshot_2d_macro_{tag_s}.yaml"
    cfg["sampling"]["output_dir"] = str(REPO / "tmp" / f"tga2d_{tag_s}")
    if steps:
        cfg["timeControl"]["endTime"] = int(steps) * float(cfg["timeControl"]["DT"])
    return cfg


def read_csv(path: Path) -> list[tuple[float, float]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        next(reader)
        for row in reader:
            if len(row) >= 2:
                rows.append((float(row[0]), float(row[1])))
    return rows


def analyze(out_dir: Path) -> dict:
    wood = read_csv(out_dir / "wood_S_global_integral.csv")
    char = read_csv(out_dir / "char_S_global_integral.csv")
    ts = read_csv(out_dir / "TS_center_point.csv")
    w0 = wood[0][1]
    conv = [(t, 1.0 - w / w0) for t, w in wood]
    ch_fin = char[-1][1]
    te90 = (next((t for t, c in char if c >= 0.9 * ch_fin), None)
            if ch_fin > 1e-9 else None)
    return {
        "w0": w0,
        "conv_fin": conv[-1][1],
        "char_fin_mf": ch_fin / w0,
        "tar_fin_mf": read_csv(out_dir / "tar_S_global_integral.csv")[-1][1] / w0,
        "gas_fin_mf": read_csv(out_dir / "syngas_S_global_integral.csv")[-1][1] / w0,
        "te90": te90,
        "te_conv95": next((t for t, c in conv if c >= 0.95), None),
        "ts_peak": max(v for _, v in ts),
        "ts_fin": ts[-1][1],
        "conv_t": conv,
        "char_t": char,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="变体标签，如 879_R127")
    ap.add_argument("--furnace", type=float, required=True)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--steps", type=int, default=None, help="覆盖步数（调试）")
    ap.add_argument("--solid-cp", type=float, default=None,
                    help="覆盖 thermalPropertiesSolid.capacity（Zuk wood=2400）")
    ap.add_argument("--solid-k", type=float, default=None,
                    help="覆盖 thermalPropertiesSolid.conductivity（Zuk wood=0.25）")
    ap.add_argument("--solid-diff", type=float, default=None,
                    help="覆盖 thermalPropertiesSolid.thermalDiff（Zuk wood=1.65e-7）")
    args = ap.parse_args()

    out_dir = REPO / "tmp" / f"tga2d_{args.tag.replace('.', 'p')}"
    cfg = patch(load_config(), args.tag, args.furnace, args.radius, args.steps,
                args.solid_cp, args.solid_k, args.solid_diff)

    logger = logging.getLogger("tga2d")
    logger.addHandler(logging.NullHandler())
    from LBM.app import run_case

    run_case(cfg, mode="production", logger=logger)

    res = analyze(out_dir)
    print(f"\n=== 2D macro-TGA {args.tag} (furnace={args.furnace} K, "
          f"R={args.radius*1e3:.2f} mm) ===")
    print(f"conv_final = {res['conv_fin']:.4f}")
    print(f"char_mf_final = {res['char_fin_mf']:.4f}   (OF 同机理 γ=0.65; "
          f"Park 实验 0.17@879K / 0.27@688K)")
    print(f"tar_mf_final = {res['tar_fin_mf']:.4f}  gas_mf_final = {res['gas_fin_mf']:.4f}")
    print(f"te_90 (char) = {res['te90']:.1f} s   "
          f"(OF te: 280s@879K / 591s@688K; ax LBM: ~175s@879K / ~425s@688K)")
    print(f"te_conv95    = {res['te_conv95'] if res['te_conv95'] is None else round(res['te_conv95'],1)} s")
    print(f"TS_c peak/final = {res['ts_peak']:.1f} / {res['ts_fin']:.1f} K")

    curve = out_dir / "conv_curve.csv"
    with open(curve, "w", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t (s)", "conv", "char_mf"])
        for (t, c), (_, ch) in zip(res["conv_t"], res["char_t"]):
            writer.writerow([t, c, ch / res["w0"]])
    print(f"curves → {curve}")


if __name__ == "__main__":
    main()
