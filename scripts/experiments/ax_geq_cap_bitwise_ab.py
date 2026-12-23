"""`_geq` 的 1/eps 钳位 = 位级不变性 A/B + 对流窗口告示的现场校验。

钳位只对 eps < 1e-6 生效，所以判据是「所有既有算例逐位不动」。两棵树各跑一次
（隔离树建法见 AGENTS「方法论铁律」，并核验打印的 `LBM.__file__`）：

    git archive HEAD src | tar -x -C _tmp/ab_head
    PYTHONPATH=_tmp/ab_head/src .venv/Scripts/python.exe \\
        scripts/experiments/ax_geq_cap_bitwise_ab.py      # 修复前
    PYTHONPATH=src .venv/Scripts/python.exe \\
        scripts/experiments/ax_geq_cap_bitwise_ab.py      # 修复后

判据：
  1. 两条腿的 rho/v/G_comp SHA256 **两树全等**（钳位不绑定 => 零行为改动）。
  2. 修复后 `vv_sphere_flow_darcy`（eps=0.05、入口 5e-3 LU、a=8）打出
     AX porous advection window 告示且 Re_adv ≈ 8（= 实测失稳腿的 Re_adv），
     而生产 `thick_particle_ax_dt5e4`（四面 wall、无体力）**沉默**——
     它没有可判定的速度尺度，告示不得声称安全。
"""
from __future__ import annotations

import hashlib
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

ROOT = Path(__file__).resolve().parents[2]
# 由 PYTHONPATH 决定用哪棵树（隔离 A/B 的前提）；只有环境里找不到 LBM 时
# 才回落到工作树 src —— 否则 sys.path.insert 会盖掉 PYTHONPATH，两棵树变成同一棵。
try:
    import LBM  # noqa: F401
except ImportError:      # pragma: no cover
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402
from ruamel.yaml import YAML  # noqa: E402

import LBM  # noqa: E402,F401  (打印来源以核验 A/B 树)
from LBM.config._config_loader import normalise_numeric_strings  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402

ti.init(arch=ti.cpu, offline_cache=True)

LEGS = [
    ("_vv_darcy_scan_base.yaml", 300),          # eps=0.05 多孔球 + 速度入口
    ("thick_particle_ax_dt5e4.yaml", 60),       # 生产热解（多孔 + 热 + 化学）
]


def sha(field) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(field.to_numpy()).tobytes()).hexdigest()[:16]


def run_leg(name: str, steps: int) -> dict:
    cfg = YAML().load(open(ROOT / "configs" / name, encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"          # arch: gpu -> Vulkan SPIR-V u64 RUN-FAIL
    cfg["outputControl"]["vtk"]["interval"] = 1e30
    cfg["outputControl"]["log"]["interval"] = 1e30
    cfg, _ = normalise_numeric_strings(cfg)

    records: list[str] = []
    log = logging.getLogger("LBM.LBM_ax._io")
    log.setLevel(logging.WARNING)
    log.addHandler(logging.Handler())
    log.handlers[-1].emit = lambda r: records.append(r.getMessage())  # type: ignore

    runner = SimulationRunner(cfg, log)
    runner._load_all()
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    for _ in range(steps):
        lb.step()
    fired = [r for r in records if "AX porous advection window" in r]
    print(f"  {name:<32} rho={sha(lb.rho)} v={sha(lb.v)} "
          f"G={sha(lb.G_comp)}  advisory={'FIRED' if fired else 'silent'}")
    if fired:
        print(f"      {fired[0][:180]}...")
    return {"rho": sha(lb.rho), "v": sha(lb.v), "G": sha(lb.G_comp),
            "advisory": bool(fired)}


print(f"LBM.__file__ = {Path(LBM.__file__)}")
out = {}
for name, n in LEGS:
    try:
        out[name] = run_leg(name, n)
    except Exception as exc:                    # 腿失败必须点名，不能静默少一条
        print(f"  {name:<32} LEG FAILED: {type(exc).__name__}: {exc}")
        out[name] = f"FAILED:{type(exc).__name__}"
print("\ncombined digest:",
      hashlib.sha256(repr(sorted(out.items())).encode()).hexdigest()[:24])
