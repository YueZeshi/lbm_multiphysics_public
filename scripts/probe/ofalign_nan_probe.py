"""ofalign NaN(step 5000)的 A/B 分离探针（）。

用法: PYTHONPATH=src python _tmp/ofalign_nan_probe.py <darcy> <tc_on|tc_off> <steps>
  A: 6e10 tc_off   —— darcy 单独（隔离）
  B: 6e10 tc_on    —— 组合（复现 verify NaN + 增长签名对比）
  C: 2.5e6 tc_on   —— 候选 ofalign 内容（必须干净）

每 200 步打印 step / u_max / rho[min,max](argmax 位置) / TFn_max；
任一场非有限即停。一腿一进程（Taichi 状态隔离，AGENTS 规矩）。
假设机制：6e10 下孔隙对流冻结、热解气只能靠 ρ 梯度挤出 ⇒ 所需
Δρ ∝ D_lu（粗算 ~1e3-1e4），弱可压格子压强载体（cs²·δρ, Ma 约束
δρ~1e-2）装不下 ⇒ ρ 指数增长 → feq 破坏 → NaN。
"""
import logging
import os
import sys
import time

import numpy as np
from ruamel.yaml import YAML

from LBM.run.runner import SimulationRunner

DARCY = float(sys.argv[1])
TC_ON = sys.argv[2] == "tc_on"
N_STEPS = int(sys.argv[3])

_repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
cfg_path = os.path.join(_repo, "configs",
                        "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml")
with open(cfg_path, encoding="utf8") as f:
    cfg = YAML().load(f)

cfg["initialCondition"]["solid"]["particle"]["darcy"] = DARCY
if TC_ON:
    cfg["basic"]["pyroMassSourceTCalib"] = 305.0
else:
    cfg["basic"].pop("pyroMassSourceTCalib", None)

# 静音输出（防 clear:true 清洗归档数据集）+ endTime 裁剪到探针窗
cfg["timeControl"]["endTime"] = N_STEPS * float(cfg["timeControl"]["DT"])
out = cfg.get("outputControl", {})
for key in ("vtk", "snapshot", "log"):
    if key in out:
        out[key]["interval"] = 1.0e12
samp = cfg.get("sampling")
if samp:
    samp["output_dir"] = os.path.join("_tmp", "ofalign_probe_scratch",
                                      f"d{DARCY:.1e}_{'tc' if TC_ON else 'notc'}")

log = logging.getLogger("probe")
logging.disable(logging.CRITICAL)
runner = SimulationRunner(cfg, log)
runner._load_all()
lb = runner.lb
runner._load_initial()
lb.init_simulation()

print(f"# leg darcy={DARCY:.1e} tcalib={'on' if TC_ON else 'off'} "
      f"steps={N_STEPS}", flush=True)
t0 = time.time()
for k in range(1, N_STEPS + 1):
    lb.step()
    if k % 200 == 0 or k == N_STEPS:
        v = lb.v.to_numpy()
        rho = lb.rho.to_numpy()
        tf = lb.TF_S.to_numpy()
        umax = float(np.abs(v).max())
        rmin, rmax = float(rho.min()), float(rho.max())
        imax = int(np.argmax(rho))
        nz = rho.shape[1]
        ok = bool(np.isfinite(v).all() and np.isfinite(rho).all()
                  and np.isfinite(tf).all())
        print(f"step {k:6d}  u_max {umax:.4g}  rho [{rmin:.4g},{rmax:.4g}]"
              f" @({imax // nz},{imax % nz})  TFn_max {float(tf.max()):.4g}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
        if not ok:
            print(f"DIVERGED at step {k}", flush=True)
            break
print("DONE", flush=True)
