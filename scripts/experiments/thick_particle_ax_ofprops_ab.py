"""热厚颗粒 ax 腿 A/B——原热参数 vs 远程最新 ax 热参数（OF v2606 体相基准）。

两腿除固相热物性外逐字同配置（configs/thick_particle_ax.yaml）：

- baseline：constant thermalDiff 3.4e-7（k/(rho_s*cp)=0.20487/(400*1500)）、
  constant conductivity 0.20487、constant capacity 1500
- ofstrict：远程最新 ax 家族（benchmarks/park3_ax/final_u01_）同款——
  Trange [250,2300]、thermalDiff **derived**（α=k/(cp·rhos_ref)，rhos_ref 冻结
  t=0 表观密度，Zuk Table 6 配对口径， d3692667 定）、conductivity/
  capacity **mixture**（wood 1800/0.2046、intermediate/char 1054/0.0936，
  OF v2606 体相基准 k 已含 (1−ε)）

几何/动力学/BC/归档钉位全部不动（含 pyroMassSource/pyroMassSourceEnthalpy=false
与 dragSeedCompensation/wallMassProjection）。生产模式 45 s 全程，解析
sampling CSV，汇总转化率、产率、TS/TF 中心温度与质量闭合。

用法：
    .venv/Scripts/python.exe scripts/experiments/thick_particle_ax_ofprops_ab.py \
        [--steps 45000] [--legs baseline,ofstrict] [--out tmp/thick_ax_ab]
"""

from __future__ import annotations

import argparse
import csv
import json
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

LEGS = ("baseline", "ofstrict")
CONFIGS = {
    "baseline": "thick_particle_ax.yaml",
    "ofstrict": "thick_particle_ax_ofstrict.yaml",
}


def load_config(name: str) -> dict:
    yp = ruamel.yaml.YAML()
    with open(REPO / "configs" / name, encoding="utf-8") as f:
        return yp.load(f)


def patch_config(cfg: dict, leg: str, out_root: Path, steps: int | None) -> dict:
    """arch→cpu（本机无独显）+ 输出目录按腿隔离。"""
    import copy

    cfg = copy.deepcopy(cfg)
    cfg["basic"]["arch"] = "cpu"
    cfg["basic"]["name"] = f"thick_ax_ab_{leg}"
    tag = f"_ab_{leg}"
    cfg["outputControl"]["vtk"]["path"] = f"runs/vtk{tag}"
    cfg["outputControl"]["snapshot"]["path"] = f"runs/snapshot{tag}.yaml"
    cfg["outputControl"]["vtk"]["clear"] = False
    sampling = cfg.get("sampling", {})
    sampling["output_dir"] = str(out_root / f"sampling{tag}")
    sampling["clear"] = True
    cfg["sampling"] = sampling
    # 生产循环由 endTime/DT 决定步数；--steps 仅用于缩短（冒烟/调试用）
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
            if not row or not row[0].strip():
                continue
            rows.append((float(row[0]), float(row[1])))
    return rows


def analyze(out_dir: Path) -> dict:
    wood = read_sampling(out_dir, "wood_S", "global_integral")
    inter = read_sampling(out_dir, "intermediate_S", "global_integral")
    char = read_sampling(out_dir, "char_S", "global_integral")
    tar = read_sampling(out_dir, "tar_S", "global_integral")
    gas = read_sampling(out_dir, "syngas_S", "global_integral")
    ts_c = read_sampling(out_dir, "TS_center", "point")
    tf_c = read_sampling(out_dir, "TF_center", "point")

    w0 = wood[0][1]
    m0_scale = w0  # conv 定义与 报告一致：1 - W(t)/W(0)
    conv = [(t, 1.0 - w / m0_scale) for t, w in wood]

    def final(rows):
        return rows[-1][1]

    t_conv5 = next((t for t, c in conv if c >= 0.05), None)
    ts_peak = max(v for _, v in ts_c)
    return {
        "conv_final": conv[-1][1],
        "conv_t": conv,
        "wood_final": final(wood),
        "inter_mf": final(inter) / m0_scale,
        "char_mf": final(char) / m0_scale,
        "tar_mf": final(tar) / m0_scale,
        "gas_mf": final(gas) / m0_scale,
        "mass_closure": (
            final(wood) + final(inter) + final(char) + final(tar) + final(gas)
        )
        / (wood[0][1] + inter[0][1] + char[0][1] + tar[0][1] + gas[0][1]),
        "ts_peak": ts_peak,
        "ts_final": final(ts_c),
        "tf_final": final(tf_c),
        "t_conv5": t_conv5,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=None, help="覆盖步数（冒烟/调试）")
    ap.add_argument("--legs", type=str, default=",".join(LEGS))
    ap.add_argument("--out", default="tmp/thick_ax_ab")
    args = ap.parse_args()

    out_root = REPO / args.out
    out_root.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("thick_ax_ab")
    logger.addHandler(logging.NullHandler())

    from LBM.app import run_case

    summary = {}
    for leg in [x.strip() for x in args.legs.split(",") if x.strip()]:
        print(f"\n=== 腿 {leg}（{CONFIGS[leg]}）===", flush=True)
        cfg = patch_config(load_config(CONFIGS[leg]), leg, out_root, args.steps)
        run_case(cfg, mode="production", logger=logger)
        out_dir = out_root / f"sampling_ab_{leg}"
        res = analyze(out_dir)
        res.pop("conv_t")
        summary[leg] = res
        print(
            f"conv_final={res['conv_final']:.4f}  char={res['char_mf']:.4f}  "
            f"tar={res['tar_mf']:.4f}  gas={res['gas_mf']:.4f}  "
            f"TS_peak={res['ts_peak']:.1f} K  TS_final={res['ts_final']:.1f} K  "
            f"TF_final={res['tf_final']:.1f} K  mass_close={res['mass_closure']:.4f}",
            flush=True,
        )

    with open(out_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== A/B 汇总 ===")
    print(f"{'leg':>10} {'conv':>8} {'char':>8} {'tar':>8} {'gas':>8} "
          f"{'TS_pk':>8} {'TS_fin':>8} {'TF_fin':>8} {'mass':>8}")
    for leg, res in summary.items():
        print(f"{leg:>10} {res['conv_final']:>8.4f} {res['char_mf']:>8.4f} "
              f"{res['tar_mf']:>8.4f} {res['gas_mf']:>8.4f} "
              f"{res['ts_peak']:>8.1f} {res['ts_final']:>8.1f} "
              f"{res['tf_final']:>8.1f} {res['mass_closure']:>8.4f}")


if __name__ == "__main__":
    main()
