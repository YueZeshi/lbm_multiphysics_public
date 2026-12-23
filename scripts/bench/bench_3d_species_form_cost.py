"""每步成本：mass_fraction 形态相对 concentration 形态在 LBM3D 上加了多少。

本轮把 2D 的 plain `mass_fraction` 本构律移植到 3D (D3Q7)。它引入的每步额外
工作 = 一枚预计算+校验融合核（`_prepare_species_transport_step`）、一枚快照核
+ 一枚固定值面重建核（仅在有 fixedValue 面时干活），以及碰撞里每条方向的
`w7·Y·e·grad(C)` 修正。本工具把它变成可比的 ms/step。

用法（每腿一进程；同进程两个 solver 会让 Taichi 特化缓存互相污染）：

    .venv/Scripts/python.exe scripts/bench/bench_3d_species_form_cost.py concentration 64
    .venv/Scripts/python.exe scripts/bench/bench_3d_species_form_cost.py mass_fraction 64

读数按 CPU 串行（`OMP/MKL/OPENBLAS=1, TI_CPU_MULTI_THREAD=0`）——与 ax 性能
基线同一口径；GPU 上 launch 开销比例更大，需另测。
"""

from __future__ import annotations

import os
import sys
import time

for _k, _v in (("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"),
               ("OPENBLAS_NUM_THREADS", "1"), ("TI_CPU_MULTI_THREAD", "0")):
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402

FACES = ("left", "right", "down", "up", "forward", "back")
STEPS = 200


def _case(form: str, n: int):
    from copy import deepcopy

    from LBM.config._case_factory import build_case

    cfg = build_case(dim=3, nx=n, ny=n // 2, nz=n // 2, dx=1.0 / n, dt=1.0 / n**2,
                     name=f"form_{form}", chemistry=True, temperature=False,
                     viscosity=0.05, bc=dict.fromkeys(FACES, "periodic"))
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chem = cfg["chemicalProperties"]
    template = deepcopy(chem["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.02}
    chem["species"] = {name: deepcopy(template) for name in ("N2", "A", "B")}
    chem["inertSpecie"] = "N2"
    chem["reactions"] = []
    chem["diffusionForm"] = form
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic"}
    return cfg


def main(form: str, n: int) -> int:
    import LBM
    from LBM.app import run_case

    print("LBM.__file__ =", LBM.__file__, flush=True)
    lb = run_case(_case(form, n), steps=0)
    shape = (int(lb.nx), int(lb.ny), int(lb.nz))
    x = np.arange(shape[0], dtype=np.float64)[:, None, None] / shape[0]
    rho = np.broadcast_to((1.0 + 0.05 * np.sin(2 * np.pi * x)), shape)
    y_a = np.broadcast_to((0.2 + 0.05 * np.cos(2 * np.pi * x)), shape)
    lb.rho.from_numpy(rho.astype(np.float32))
    lb.v.fill(0)
    species = {sp.name: sp for sp in lb.species if not sp.isInert}
    species["A"].S.from_numpy(y_a.astype(np.float32))
    species["B"].S.from_numpy(np.full(shape, 0.1, dtype=np.float32))
    lb.inertSpecie.S.from_numpy((1.0 - y_a - 0.1).astype(np.float32))
    lb.init_simulation()
    assert lb.species_diffusion_form == form
    cells = shape[0] * shape[1] * shape[2]
    warm = 20
    for _ in range(warm):
        lb.step()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        lb.step()
    elapsed = time.perf_counter() - t0
    per_step = 1000.0 * elapsed / STEPS
    print(f"form={form:14s} grid={shape} cells={cells} "
          f"ms/step={per_step:.3f} MLUPS={cells / (per_step / 1000.0) / 1e6:.2f}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "concentration",
                  int(sys.argv[2]) if len(sys.argv) > 2 else 64))
