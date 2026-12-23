"""3D concentration 路径位级不变性：mass_fraction 移植前后必须逐位相同。

本轮把 2D 的 plain `mass_fraction` 物种本构律移植到 LBM3D (D3Q7)。新增的
核（校验网、固定值面重建、容量梯度预计算）全部挂在 Python 级
`_species_transport_net_active` 门上，concentration 算例不启动它们；但
`_scalarField.init_g_from_S` / `boundary_condition_scalar` /
`_ab_scalar_collide_source` 的物种分支里多了一层
`ti.static(form == "mass_fraction")`——按仓库铁律（「加了零值的算术也不等价」
= LLVM 寄存器分配随语句序列变化），这必须实测而不是推断。

用法（两棵树各跑一次并比对哈希；隔离树建法见 AGENTS「方法论铁律」）：

    git archive HEAD src | tar -x -C _tmp/ab_head
    PYTHONPATH=_tmp/ab_head/src .venv/Scripts/python.exe \\
        scripts/experiments/lbm3d_species_form_bitwise_ab.py conc_chem
    PYTHONPATH=src .venv/Scripts/python.exe \\
        scripts/experiments/lbm3d_species_form_bitwise_ab.py conc_chem

判据：同名腿的全部场 SHA256 全等，且打印的 `LBM.__file__` 指向预期树。
每腿一个进程（同进程 monkeypatch 会被 Taichi 特化缓存复用 = 假 A/B）。

入口修复（）的 2D 一侧由
`scripts/experiments/lbm2d_species_inlet_bitwise_ab.py` 把门（LBM2D 没有 Python
级门控，封闭算例也会启动那对核 ⇒ 更严的死代码检验）。

WP5（ 开放对流出口）另加两条 **mass_fraction 封闭腿**：重建核
`_apply_mass_fraction_boundary` 的源变了（新增出口缺失槽分支 + fixedValue
循环改写为 `has_fixed` 前置），封闭算例上那条新分支必须死代码化。两条腿分
别把住两个不同的口子：
* `mf_closed` —— 无 fixedValue、无开放出口 ⇒ Python 级
  `_species_fixed_face_present()` 为假，快照+重建两次启动整个跳过（门控层）；
* `mf_fixedface` —— 有 fixedValue 面 ⇒ 重建核**会**跑，走的是改写后的
  fixedValue 分支（语句序列层）。这才是「源变了」真正的那道门。
"""

from __future__ import annotations

import hashlib
import os
import sys

for _k, _v in (("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"),
               ("OPENBLAS_NUM_THREADS", "1"), ("TI_CPU_MULTI_THREAD", "0")):
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402

FACES = ("left", "right", "down", "up", "forward", "back")


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def _case(leg: str):
    from copy import deepcopy

    from LBM.config._case_factory import build_case

    kwargs = dict(dim=3, nx=10, ny=6, nz=6, dx=0.1, dt=0.01, name="ab3d",
                  viscosity=0.05, chemistry=True, temperature=False,
                  bc=dict.fromkeys(FACES, "periodic"))
    if leg == "conc_thermal_poro":
        kwargs.update(temperature=True, porous_media=True)
    cfg = build_case(**kwargs)
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chem = cfg["chemicalProperties"]
    chem["diffusionForm"] = "concentration"      # the historical law under test
    chem["inertSpecie"] = "N2"
    # build_case's default species are N2 (fluid) + wood (solid); the gas
    # product has to be registered before the reaction can name it.
    if "tar" not in chem["species"]:
        chem["species"]["tar"] = deepcopy(chem["species"]["N2"])
    chem["reactions"] = [{
        "name": "pyrolysis",
        "equation": "wood => tar + N2",
        "rate-constant": {"A": 1.0e6, "b": 0.0, "Ea": 8000.0},
        "deltaH": 0.0,
        "unit": "mass-based",
        "kinetics": "mass-based",
    }]
    if leg == "conc_thermal_poro":
        cfg["initialCondition"]["solid"] = {
            "s1": {"zone": "ALL", "type": "poro", "porosity": 0.5,
                   "porousModel": "ergun"}}
        cfg["module"]["porous_media"] = True
    # 活性 IC：没有 initialCondition.chemical 时所有组分从 0 开始 ⇒ 反应无反应物
    # ⇒ 场近乎静止，两棵树的哈希会「平凡相同」。这条是活性自检的前提。
    cfg["initialCondition"]["chemical"] = {
        "wood": {"value": 0.6}, "N2": {"value": 0.9}, "tar": {"value": 0.0}}
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic"}
    return cfg


def _mf_case(leg: str):
    """mass_fraction closed-box fixtures (WP5 dead-code gate).

    No reactions => drho stays 0 and the flow is quiescent; the species field
    still moves (diffusion / the fixed face pumps composition), which is what
    the activity self-check reads.
    """
    from copy import deepcopy

    from LBM.config._case_factory import build_case
    from LBM.config._config_validator import validate_config

    n = 12
    cfg = build_case(
        dim=3, nx=n, ny=4, nz=4, dx=1.0 / n, dt=1.0 / n**2,
        name="ab3d_mf", chemistry=True, temperature=False, viscosity=0.05,
        bc=dict.fromkeys(FACES, "wall"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chem = cfg["chemicalProperties"]
    template = deepcopy(chem["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chem["species"] = {k: deepcopy(template) for k in ("N2", "A", "B")}
    for k in ("B", "N2"):
        chem["species"][k]["diffusitivity"]["value"] = 0.015
    chem["inertSpecie"] = "N2"
    chem["reactions"] = []
    chem["diffusionForm"] = "mass_fraction"
    for face, entry in cfg["boundaryCondition"].items():
        entry["chemical"] = {"type": "zeroGradient"}
    if leg == "mf_fixedface":
        # a closed (flow wall) fixedValue face — the reconstruction kernel runs
        cfg["boundaryCondition"]["left"]["chemical"] = {
            "type": "fixedValue", "A": 0.4, "B": 0.1, "N2": 0.5}
    assert validate_config(cfg, dim=3) == 0, cfg
    return cfg


def _mf_seed(lb, leg: str) -> None:
    """Prescribed macro IC + re-seeded populations (mirrors the test fixture)."""
    shape = (int(lb.nx), int(lb.ny), int(lb.nz))
    x = np.arange(shape[0])[:, None, None] / shape[0]
    ramp = np.array(np.broadcast_to(0.2 + 0.1 * np.cos(2 * np.pi * x), shape),
                    dtype=np.float32)
    flat = np.array(np.broadcast_to(np.float32(0.2), shape), dtype=np.float32)
    lb.rho.fill(1.0)
    lb.v.fill(0)
    lb.solid.fill(0)
    a = flat if leg == "mf_fixedface" else ramp
    b = np.array(np.broadcast_to(np.float32(0.1), shape), dtype=np.float32)
    by_name = {sp.name: sp for sp in lb.species if not sp.fix}
    by_name["A"].S.from_numpy(a)
    by_name["B"].S.from_numpy(b)
    lb.inertSpecie.S.from_numpy((1.0 - a - b).astype(np.float32))
    lb.init_kernel()
    lb._reset_pending_species_sources()
    lb._species_transport_error[None] = 0


def _main_mf(leg: str) -> int:
    from LBM.app import run_case

    lb = run_case(_mf_case(leg), steps=0)
    assert lb.species_diffusion_form == "mass_fraction"
    assert lb._species_fixed_face_present() is (leg == "mf_fixedface"), (
        "the gate itself moved — this leg no longer measures what it claims",
        leg, lb._species_fixed_face_present())
    _mf_seed(lb, leg)
    sp = {s.name: s for s in lb.species if not s.fix}
    a0 = np.asarray(lb._logical_arr(sp["A"].S)).copy()
    steps = 12
    for _ in range(steps):
        lb.step()
        err = int(lb._species_transport_error[None])
        assert err == 0, f"transport net flagged during the leg (flags={err})"
    a_now = np.asarray(lb._logical_arr(sp["A"].S)).astype(np.float64)
    moved = float(np.abs(a_now - a0.astype(np.float64)).max())
    # 活性自检：静止的场会让两棵树「平凡相同」，那不算证据。
    print(f"activity S_A_delta={moved:.6e}", flush=True)
    assert moved > 1e-5, moved
    fields = {"rho": lb.rho, "v": lb.v}
    for name in ("A", "B", "N2"):
        target = sp.get(name) or lb.inertSpecie
        fields["S_" + name] = target.S
    for q in range(7):
        fields[f"gA_{q}"] = sp["A"].g_comp[q]
    for name, field in fields.items():
        arr = np.asarray(lb._logical_arr(field))
        print(f"{name:10s} shape={arr.shape} sha={_digest(arr)}", flush=True)
    print("steps =", steps, flush=True)
    return 0


def main(leg: str) -> int:
    import LBM
    from LBM.app import run_case

    print("LBM.__file__ =", LBM.__file__, flush=True)
    print("leg =", leg, flush=True)
    if leg.startswith("mf_"):
        return _main_mf(leg)
    lb = run_case(_case(leg), steps=0)
    assert lb.species_diffusion_form == "concentration", lb.species_diffusion_form
    rho0 = np.asarray(lb._logical_arr(lb.rho)).copy()
    wood0 = np.asarray(lb._logical_arr(lb.species[lb.specieName.index("wood")].S)).copy()
    steps = 12
    for _ in range(steps):
        lb.step()
    fields = {"rho": lb.rho, "v": lb.v}
    # 活性自检（AGENTS「每条 (b) 门必须配活性自检」）：一场静止的夹具会让两棵树
    # 平凡地哈希相同，那证明不了任何事。反应必须已经改动 rho 与 wood。
    rho_now = np.asarray(lb._logical_arr(lb.rho))
    wood_now = np.asarray(lb._logical_arr(
        lb.species[lb.specieName.index("wood")].S))
    moved = float(np.abs(rho_now - rho0).max())
    burned = float(np.abs(wood_now - wood0).max())
    print(f"activity rho_delta={moved:.6e} wood_delta={burned:.6e}", flush=True)
    assert moved > 1e-9 and burned > 1e-6, (moved, burned)
    for name in ("tar", "N2"):
        if name in lb.specieName:
            fields["S_" + name] = lb.species[lb.specieName.index(name)].S
    if lb.temperature:
        fields.update({"TF": lb.TF.S, "TS": lb.TS.S, "solid": lb.solid})
    if lb.chemistry:
        fields["drho"] = lb.drho
        fields["wood_S"] = lb.species[lb.specieName.index("wood")].S
    for name, field in fields.items():
        arr = np.asarray(lb._logical_arr(field))
        print(f"{name:10s} shape={arr.shape} sha={_digest(arr)}", flush=True)
    print("steps =", steps, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "conc_chem"))
