"""LBM2D mass_fraction 封闭腿位级不变性：入口面修复（）前后必须逐位相同。

同一对 `apply_mass_fraction_fixed_AB` 在 2D/3D 各有一份逐字相同的实现，所以修
入口面自引用（将 fixedValue 从「整面覆写 + 邻居非平衡外推」改为「只写来向槽、
到达槽保持流送值」）时两边一起改。3D 那条用
`scripts/experiments/lbm3d_species_form_bitwise_ab.py` 把门；本脚本是它的 2D 对应，
腿的设计不同——**LBM2D 没有 Python 级门控**（只要编译期形式是 mass_fraction，
快照+重建那对核每步都启动），所以连 `mf2d_closed` 这条「没有任何 fixedValue 面」
的腿也会跑过改了源的核 ⇒ 它是比 3D 更严的死代码检验。

用法（两棵树各跑一次并比对哈希；隔离树建法见 AGENTS「方法论铁律」，本环境
`git archive | tar` 管道损坏，用文件式）：

    git archive 39be68de -o _tmp/ab_pre_inlet.zip
    powershell -Command "Expand-Archive _tmp/ab_pre_inlet.zip _tmp/ab_pre_inlet"
    PYTHONPATH=_tmp/ab_pre_inlet/src .venv/Scripts/python.exe \\
        scripts/experiments/lbm2d_species_inlet_bitwise_ab.py mf2d_fixedface
    PYTHONPATH=src .venv/Scripts/python.exe \\
        scripts/experiments/lbm2d_species_inlet_bitwise_ab.py mf2d_fixedface

判据：同名腿的全部场 SHA256 全等，`LBM.__file__` 指向预期树，且活性指标先过
（静止的场会让两棵树平凡相同，那不算证据）。每腿一个进程。
"""

from __future__ import annotations

import hashlib
import os
import sys

for _k, _v in (("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"),
               ("OPENBLAS_NUM_THREADS", "1"), ("TI_CPU_MULTI_THREAD", "0")):
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402

FACES_2D = ("left", "right", "down", "up")


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def _case(leg: str):
    from copy import deepcopy

    from LBM.config._case_factory import build_case
    from LBM.config._config_validator import validate_config

    n, ny = 12, 6
    cfg = build_case(dim=2, nx=n, ny=ny, dx=1.0 / n, dt=1.0 / n**2,
                     name="ab2d_mf", chemistry=True, temperature=False,
                     viscosity=0.05, bc=dict.fromkeys(FACES_2D, "wall"))
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk",
                        units="lattice")
    chem = cfg["chemicalProperties"]
    template = deepcopy(chem["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chem["species"] = {k: deepcopy(template) for k in ("N2", "A", "B")}
    for k in ("B", "N2"):
        chem["species"][k]["diffusitivity"]["value"] = 0.015
    chem["inertSpecie"] = "N2"
    chem["reactions"] = []
    chem["diffusionForm"] = "mass_fraction"
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "zeroGradient"}
    if leg == "mf2d_fixedface":
        # a fixedValue face on a CLOSED wall — the all-N extrapolation branch,
        # which the inlet fix must not have touched.
        cfg["boundaryCondition"]["left"]["chemical"] = {
            "type": "fixedValue", "A": 0.4, "B": 0.1, "N2": 0.5}
    assert validate_config(cfg, dim=2) == 0, cfg
    return cfg


def main(leg: str) -> int:
    import LBM
    from LBM.app import run_case

    print("LBM.__file__ =", LBM.__file__, flush=True)
    print("leg =", leg, flush=True)
    lb = run_case(_case(leg), steps=0)
    assert lb.species_diffusion_form == "mass_fraction", lb.species_diffusion_form

    # LBM2D scalar fields are (nx, ny, 1) — the pad axis is part of the shape,
    # so every seeded array carries it (from_numpy rejects a 2-D array).
    shape = (int(lb.nx), int(lb.ny), 1)
    x = np.arange(shape[0])[:, None, None] / shape[0]
    a = np.array(np.broadcast_to(0.2 + 0.1 * np.cos(2 * np.pi * x), shape),
                 dtype=np.float32)
    b = np.array(np.broadcast_to(np.float32(0.1), shape), dtype=np.float32)
    lb.rho.fill(1.0)
    lb.v.fill(0)
    lb.solid.fill(0)
    by_name = {sp.name: sp for sp in lb.species if not sp.fix}
    by_name["A"].S.from_numpy(a)
    by_name["B"].S.from_numpy(b)
    lb.inertSpecie.S.from_numpy((1.0 - a - b).astype(np.float32))
    lb.init_kernel()
    lb._species_transport_error[None] = 0

    a0 = np.asarray(lb._logical_arr(by_name["A"].S)).astype(np.float64).copy()
    steps = 12
    for _ in range(steps):
        lb.step()
        err = int(lb._species_transport_error[None])
        assert err == 0, f"transport net flagged during the leg (flags={err})"

    moved = float(np.abs(np.asarray(lb._logical_arr(by_name["A"].S))
                         .astype(np.float64) - a0).max())
    print(f"activity S_A_delta={moved:.6e}", flush=True)
    assert moved > 1e-5, moved

    fields = {"rho": lb.rho, "v": lb.v,
              "S_A": by_name["A"].S, "S_B": by_name["B"].S,
              "S_N2": lb.inertSpecie.S}
    for q in range(5):
        fields[f"gA_{q}"] = by_name["A"].g_comp[q]
    for name, field in fields.items():
        arr = np.asarray(lb._logical_arr(field))
        print(f"{name:10s} shape={arr.shape} sha={_digest(arr)}", flush=True)
    print("steps =", steps, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "mf2d_closed"))
