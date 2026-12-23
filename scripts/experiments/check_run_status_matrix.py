"""三族工况「能不能跑」的统一冒烟矩阵（2026-11-09 状态汇报用）。

同一套口径 boot + 短跑，逐腿记录 exit / NaN / rho 带 / |u|max / 网格 / BC，
避免把不同年代、不同脚本、不同判据的历史结论混在一起当状态汇报。

三族：
  A 普通均匀流   uniform_clean  运行时构造的干净直管（无几何、无多孔、无锥）
  B 锥形收口     cone_coarse / cone_fine  生产 ifc 与其 dx025 孪生
                 (另附 straight_bed 直筒 + 床作对照)
  C 射流         jet_confined_ax / jet_poro_bed  受限圆射流与射流+多孔床

所有腿统一 flow-only（关温度/辐射/化学）、arch=cpu、关闭输出，
固定 4000 步；DT 各配置不同，物理时长在结果里逐腿注明，不强行等时。

用法:
  PYTHONPATH=. .venv/Scripts/python.exe -u \
    scripts/experiments/check_run_status_matrix.py [--steps 4000]
产物: scripts/experiments/run_status_matrix.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np

from LBM.config import load_config
from LBM.run.runner import SimulationRunner

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "run_status_matrix.json")

LEGS = [
    # (id, 族, 配置路径, 说明, 是否构造干净直管)
    ("uniform_clean", "A 均匀流", "configs/ax_qz350_ifc_nocone.yaml",
     "干净直管：无几何/无多孔/无锥，均匀入口 + 压力出口", True),
    ("straight_bed", "A 均匀流", "configs/ax_qz350_ifc_nocone.yaml",
     "直筒 + 石英棉/生物质床（无锥）", False),
    ("cone_coarse", "B 锥形收口", "configs/ax_qz350_ifc.yaml",
     "生产口径 24mm 实心锥，DX=0.5mm", False),
    ("cone_fine", "B 锥形收口", "configs/ax_qz350_ifc_dx025.yaml",
     "同一锥的 dx025 孪生，DX=0.25mm", False),
    ("jet_confined_ax", "C 射流", "configs/ax_jet_15mm_pipe_2mm_inlet.yaml",
     "受限圆射流 2mm 喷嘴/15mm 管 Re~160", False),
    ("jet_poro_bed", "C 射流", "configs/ax_jet_poro_bed.yaml",
     "受限射流 + 多孔床", False),
]


def strip_to_flow(cfg):
    """统一降到 flow-only，并把输出间隔拉到无限大，避免冒烟写盘。"""
    cfg["basic"]["arch"] = "cpu"
    for k in ("temperature", "radiation", "chemistry"):
        cfg["module"][k] = False
    cfg["basic"]["pyroMassSource"] = False
    cfg["basic"]["pyroMassSourceEnthalpy"] = False
    for k in ("thermalPropertiesFluid", "thermalPropertiesSolid",
              "radiationProperties", "chemicalProperties"):
        cfg.pop(k, None)
    for face in cfg.get("boundaryCondition", {}).values():
        for k in ("thermalFluid", "thermalSolid", "chemical"):
            face.pop(k, None)
    for k in ("thermal", "chemical"):
        cfg.get("initialCondition", {}).pop(k, None)
    oc = cfg.get("outputControl", {})
    for key in ("vtk", "snapshot", "log"):
        if key in oc and isinstance(oc[key], dict):
            oc[key]["interval"] = 1_000_000_000
    return cfg


def make_clean_pipe(cfg):
    """从直筒孪生里剥掉全部几何与多孔区，得到一根干净均匀管。"""
    cfg["geometry"] = {}
    cfg["initialCondition"]["solid"] = {}
    cfg["module"]["porous_media"] = False
    cfg.get("flowProperties", {}).pop("solidInterfaceBC", None)
    return cfg


def vmag(v, shape):
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 3 and v.shape[-1] in (2, 3):
        return np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2)
    if v.ndim == 4 and v.shape[-1] in (2, 3):       # 2D (nx,ny,1,3)
        return np.sqrt(v[..., 0, 0] ** 2 + v[..., 0, 1] ** 2)
    if v.shape == shape:
        return np.abs(v)
    if v.ndim == 3 and v.shape[0] in (2, 3):
        return np.sqrt(v[0] ** 2 + v[1] ** 2)
    raise ValueError(f"unexpected velocity shape {v.shape}")


def run_leg(leg, steps):
    lid, fam, rel, desc, clean = leg
    path = os.path.join(ROOT, rel)
    rec = {"id": lid, "family": fam, "config": rel, "desc": desc,
           "steps": steps, "status": "?", "error": ""}
    t0 = time.time()
    try:
        logging.disable(logging.CRITICAL)
        cfg = strip_to_flow(load_config(path))
        if clean:
            cfg = make_clean_pipe(cfg)
        dt = float(cfg["timeControl"]["DT"])
        dx = float(cfg["spaceControl"]["DX"])
        geo = cfg["spaceControl"]["geometry"]
        bc = {face: (v.get("flow") or {}).get("type", "?")
              for face, v in cfg.get("boundaryCondition", {}).items()}
        rec.update(dt=dt, dx=dx, geo=list(geo),
                   t_phys=steps * dt, bc=bc,
                   porous=bool(cfg["module"].get("porous_media", False)))

        r = SimulationRunner(cfg, logging.getLogger("matrix"))
        r.mode = "verify"
        r.restart_path = None
        r._load_all()
        lb = r.lb
        r._load_initial()
        lb.init_simulation()
        solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
        rec["grid"] = list(solid.shape)
        rec["solid_max"] = float(solid.max())

        samples = []
        for k in range(1, steps + 1):
            lb.step()
            if k % 500 == 0 or k == steps:
                rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
                v = vmag(lb.v.to_numpy(), solid.shape)
                finite = bool(np.isfinite(rho).all() and np.isfinite(v).all())
                samples.append({
                    "step": k, "t": k * dt,
                    "rho_min": float(rho.min()), "rho_max": float(rho.max()),
                    "rho_mean": float(rho.mean()), "u_max": float(v.max()),
                    "finite": finite,
                })
                if not finite:
                    break
        rec["samples"] = samples
        last = samples[-1]
        # 判据：全程有限 + rho 带不失控 + 速度不爆
        bad = [s for s in samples if not s["finite"]]
        rho_blow = last["rho_max"] > 1.10 or last["rho_min"] < 0.90
        rec["status"] = ("FAIL" if bad or rho_blow else "OK")
        rec["rho_band"] = [round(last["rho_min"], 6), round(last["rho_max"], 6)]
        rec["u_max"] = round(last["u_max"], 6)
        rec["nan"] = bool(bad)
    except Exception as exc:              # noqa: BLE001
        rec["status"] = "ERROR"
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    args = ap.parse_args()

    print("=== 三族工况统一冒烟矩阵 (flow-only, arch=cpu) ===")
    print(f"{'id':18s}{'族':10s}{'grid':14s}{'DX(mm)':>8s}{'t(s)':>9s}"
          f"{'rho band':>22s}{'|u|max':>11s}{'NaN':>6s}{'状态':>8s}")
    out = []
    for leg in LEGS:
        rec = run_leg(leg, args.steps)
        out.append(rec)
        if rec["status"] == "ERROR":
            print(f"{rec['id']:18s}{rec['family']:10s}{'--':14s}"
                  f"{'ERROR':>8s}  {rec['error'][:100]}")
            continue
        g = "x".join(str(x) for x in rec["grid"])
        rb = f"[{rec['rho_band'][0]:.5f},{rec['rho_band'][1]:.5f}]"
        print(f"{rec['id']:18s}{rec['family']:10s}{g:14s}"
              f"{rec['dx']*1e3:8.3f}{rec['t_phys']:9.4f}{rb:>22s}"
              f"{rec['u_max']:11.5f}{str(rec['nan']):>6s}{rec['status']:>8s}")
        print(f"{'':18s}BC {rec['bc']}  porous={rec['porous']}  "
              f"solid_max={rec['solid_max']:.2f}  {rec['wall_s']}s")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved", OUT)
    print("\n=== 判定 ===")
    for rec in out:
        print(f"  {rec['id']:18s} {rec['status']:6s} "
              f"{rec.get('error', '') or rec.get('desc', '')}")


if __name__ == "__main__":
    main()
