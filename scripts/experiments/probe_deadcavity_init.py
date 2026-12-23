#!/usr/bin/env python
"""探针：锥外环隙（`i=nr-2/nr-1`，z>200 mm）的物种初值与第一步后的值。

配套报告 §4.3：`tests/docs/experiments/qz350_rho_drift_attribution_2026-11-15.md`
（原 `_tmp/probe_n2_deadcavity.py`，2026-11-17 入库）。

**它证明的是旧掩膜下的缺陷，现行掩膜已无法复现该读数。**

2026-11-15 的读数（旧掩膜 `solid>=1 = 5897`，`sealOuterFilm` 尚未落地）：

```
init  i=47 j=500 z=250mm solid=1.00 N2=1.0000
init  i=48 j=500 z=250mm solid=0.00 N2=1.0000   ← 死腔，初值是对的
step 1: (47,500)N2=0.0000  (48,500)N2=0.0000    ← 一步之内就变 0
step 2: (47,500)N2=0.0000  (48,500)N2=0.0000
```

`i=nr-1` 那一列（z=204.0–349.5 mm 共 292 格）是锥壳与 r=R 之间的赝气膜：`solid=0` 却被
`solid=1` 的锥夹住，与固相格连通 ⇒ 第一步就被扫空且不再回补。它带质量、不带物种，
把体积权 `ΣY` 稀释 **2.22%**（报告 §4.2）。

**现在跑会看到 `solid=1.00`**（292 格已被 `app.py::_load_poro_solid` 无条件补齐，
`sealOuterFilm` 这个键已不存在）。要复现 2026-11-15 的读数，得 checkout 当时的 `app.py`。

用法：

```bash
PYTHONPATH=. python scripts/experiments/probe_deadcavity_init.py
PYTHONPATH=. python scripts/experiments/probe_deadcavity_init.py --cfg configs/ax_qz350_ifc_dx025.yaml
```
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import yaml

from LBM.run.runner import SimulationRunner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/ax_qz350_ifc.yaml")
    ap.add_argument("--steps", type=int, default=3, help="走几步再读（默认 3）")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.cfg, encoding="utf-8"))
    # 探针不需要落盘，把所有输出间隔推到无穷远，避免污染 runs/。
    for key in ("vtk", "snapshot", "log"):
        if key in cfg.get("outputControl", {}):
            cfg["outputControl"][key]["interval"] = 1e9

    runner = SimulationRunner(cfg, logging.getLogger("probe"))
    runner.mode = "verify"
    runner.restart_path = None
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    solid = lb.solid.to_numpy()
    nr = solid.shape[0]
    print("solid 唯一值", np.unique(solid))

    names = [o.name for o in lb.species_objs if not getattr(o, "FIX", False)]
    idx = {n: k for k, n in enumerate(names)}
    print("non-FIX 物种顺序", names)

    # 锥段环隙：z≈250 mm 的格子（粗网格 j=500 → 250.0 mm）
    probes = [(nr - 2, 500), (nr - 1, 500), (10, 500), (nr - 2, 100), (30, 380)]
    sp = [f.to_numpy() for f in lb.sp_S]
    for (i, j) in probes:
        vals = {n: float(sp[idx[n]][i, j]) for n in names}
        print(f"init  i={i} j={j} solid={solid[i, j]:.2f} "
              + " ".join(f"{n}={v:.4f}" for n, v in vals.items()))

    for step in range(1, args.steps + 1):
        lb.step()
        sp = [f.to_numpy() for f in lb.sp_S]
        line = "  ".join(f"({i},{j})N2={sp[idx['N2']][i, j]:.4f}" for (i, j) in probes[:3])
        print(f"step {step}: {line}")


if __name__ == "__main__":
    main()
