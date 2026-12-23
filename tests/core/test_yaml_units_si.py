"""`basic.units: si` — yaml 单位制哨兵与 SI-first 迁移的回归门（）。

背景：yaml 的流驱动键（BC/IC `velocity`、`bodyForce`、`uconv`）历史上是格子
单位，材料物性是 SI —— 混域只靠注释人工记忆（模板曾把 velocity 注成
`# [m/s]` 而实际是 LU）。`basic.units: si` 声明流驱动键为物理量，loader 在
解析点按本文件 DX/DT 换算成 LU；缺省 `lattice` = 历史语义逐字保留。

四条门：
  1. 哨兵语义（缺省/合法值/非法值）；
  2. 换算数学（v_lu = v_si·dt/dx，a_lu = a_si·dt²/dx）；
  3. BC 盖章（si 配置换算后进 v_BC；lattice 配置逐字）；
  4. **迁移不变式**：configs/_units_migration_manifest.json 里每条
     lu_old 经 si_new 往返后 f32 逐位不变（155 文件 768 键），且凡带非零
     流驱动键的配置都声明了 `units: si`。
"""
import json
from pathlib import Path

import numpy as np
import pytest

from LBM.config._config_loader import (
    _load_flow_bc,
    si_accel_to_lattice,
    si_velocity_to_lattice,
    yaml_units,
)
from LBM.util.flag import BC_FLOW

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs" / "_units_migration_manifest.json"


# ── 桩求解器（loader 单测；无 taichi 场）────────────────────────────────
class _Comp:
    def __init__(self, n):
        self.n = n


class _StubLB:
    def __init__(self, dx=5e-4, dt=1e-3, n_comp=3):
        self.dx = dx
        self.dt = dt
        self.v_BC = [_Comp(n_comp) for _ in range(4)]
        self.stamps = {}

    def set_BC(self, i, t):
        self.stamps.setdefault(i, {})["bc"] = t

    def set_v_BC_value(self, i, v):
        self.stamps.setdefault(i, {})["v"] = list(v)

    def set_rho_BC_value(self, i, r):
        self.stamps.setdefault(i, {})["rho"] = r


def test_units_marker_semantics():
    assert yaml_units({}) == "lattice"                       # 缺省 = 历史
    assert yaml_units({"basic": {}}) == "lattice"
    assert yaml_units({"basic": {"units": "si"}}) == "si"
    assert yaml_units({"basic": {"units": "lattice"}}) == "lattice"
    with pytest.raises(ValueError, match="basic.units"):
        yaml_units({"basic": {"units": "SI"}})               # 大小写敏感，显式拒绝
    with pytest.raises(ValueError, match="basic.units"):
        yaml_units({"basic": {"units": "m/s"}})


def test_si_conversion_math():
    # 旗舰家族：dx=5e-4, dt=1e-3 ⇒ 0.005 m/s = 0.01 LU（历史注释的换算）
    assert si_velocity_to_lattice([0.005], 5e-4, 1e-3) == [0.01]
    # thin_layer：dx=2.5e-4, dt=1e-4 ⇒ 0.1 m/s = 0.04 LU
    assert si_velocity_to_lattice([0.1], 2.5e-4, 1e-4) == [0.04]
    # 加速度：a_lu = a_si·dt²/dx（5 m/s² → 0.01 LU/步）
    assert si_accel_to_lattice(5.0, 5e-4, 1e-3) == pytest.approx(0.01)
    assert si_accel_to_lattice(0.0, 1e-5, 1e-5) == 0.0


def test_flow_bc_si_stamp_vs_lattice_verbatim():
    bc_si = {"type": "inlet", "velocity": [0.0, 0.005]}
    lb = _StubLB()
    _load_flow_bc(2, bc_si, lb, "down", units="si")
    assert lb.stamps[2]["v"][:2] == [0.0, 0.01]              # 换算成 LU
    assert lb.stamps[2]["v"][2] == 0.0
    assert lb.stamps[2]["bc"] == BC_FLOW.inlet

    bc_lu = {"type": "inlet", "velocity": [0.0, 0.005]}
    lb2 = _StubLB()
    _load_flow_bc(2, bc_lu, lb2, "down", units="lattice")
    assert lb2.stamps[2]["v"][:2] == [0.0, 0.005]            # 逐字历史语义

    # 2 分量补零到场的分量数；si 换算发生在补零之前
    lb3 = _StubLB(n_comp=3)
    _load_flow_bc(2, {"type": "inlet", "velocity": [0.005]}, lb3, "down",
                  units="si")
    assert lb3.stamps[2]["v"] == [0.01, 0.0, 0.0]


def test_manifest_round_trip_f32_exact():
    """迁移不变式：manifest 每条 si_new 经 loader 同式换算回 LU，f32 逐位 = lu_old。"""
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert len(entries) >= 100, "manifest 缺失或被截断——迁移没跑？"
    n = 0
    for fname, keys in entries.items():
        assert (ROOT / fname).exists(), fname
        for e in keys:
            dx, dt, lu_old, si_new = (e["dx"], e["dt"], e["lu_old"], e["si_new"])
            if e["kind"] == "vel":
                back = si_velocity_to_lattice([si_new], dx, dt)[0]
            else:
                back = si_accel_to_lattice(si_new, dx, dt)
            assert np.float32(back) == np.float32(lu_old), (
                f"{fname} {e['path']}: f32 往返失配 "
                f"(back={back!r}, lu_old={lu_old!r})")
            n += 1
    # 文本外科只记录**非零值**编辑（123 条 @；零值在 si 语义下不变）
    assert n >= 100, f"manifest 编辑条目过少（{n}）——迁移没跑全？"


def flow_driver_keys(cfg) -> list[str]:
    """配置里**非零**的流驱动键（BC/IC velocity、bodyForce）—— 口径敏感的那一类。"""
    out: list[str] = []
    bc = cfg.get("boundaryCondition") or {}
    for face, fc in (bc or {}).items():
        fl = (fc or {}).get("flow") or {} if isinstance(fc, dict) else {}
        v = fl.get("velocity")
        if v and any(float(c) != 0 for c in v):
            out.append(f"{face}.velocity")
    ic_flow = ((cfg.get("initialCondition") or {}).get("flow") or {})
    iv = ic_flow.get("velocity") if isinstance(ic_flow, dict) else None
    if iv and any(float(c) != 0 for c in iv):
        out.append("initialCondition.flow.velocity")
    bf = (cfg.get("flowProperties") or {}).get("bodyForce") or {}
    if isinstance(bf, dict) and any(
            float(bf.get(k, 0) or 0) != 0 for k in ("x", "y", "z")):
        out.append("bodyForce")
    return out


def unit_contract_violation(cfg) -> list[str]:
    """三态契约：**没写** basic.units 却有非零流驱动键 = 违规。

    这个函数的 docstring 一直写的是三态（si / 显式 lattice / 静默），而原先的断言
    写成 `units == "si"` —— 「散文说三态、代码判一态」，等于把归档腿的合法钉位
    （显式 lattice，行为与缺省逐字相同但看得见）也判成违规。要防的只有第三态：
    写了值却不声明口径，loader 静默默认 lattice 按 LU 读。
    """
    if not isinstance(cfg, dict):
        return []
    drivers = flow_driver_keys(cfg)
    if not drivers:
        return []
    basic = cfg.get("basic")
    declared = basic.get("units") if isinstance(basic, dict) else None
    return drivers if declared is None else []


def test_all_configs_with_flow_driver_keys_declare_si():
    """未来守卫：带非零流驱动键的配置必须声明 `basic.units: si`（或 lattice
    显式声明历史语义），不允许第三种「写了值却不声明」的状态。

    语料口径 = `config_corpus.shipped_configs()`（git 跟踪 + 递归）。原先这里是
    `configs/*.yaml` 的非递归 glob，两个方向都错：看不见 `configs/studies/**`
    （本支 11 条灵敏性腿 + develop 的 jet_bed 腿），又把未跟踪残件
    `configs/my_case.yaml`（`.gitignore` 明列的文档串产物）算进在役集 ——
    实测它一个人把三道仓门喊红，而同一枚非递归口径让
    `scripts/migrate_yaml_units_si.py` 的默认 `--glob configs/*.yaml` **漏掉 12 份**
    嵌套跟踪配置（本轮实测数出来的）。
    """
    from config_corpus import shipped_configs
    from ruamel.yaml import YAML

    yaml = YAML()
    checked = 0
    silent = []
    for path in shipped_configs():
        if path.name.startswith("_units_migration"):
            continue
        cfg = yaml.load(path.read_text(encoding="utf-8"))
        if not cfg:
            continue
        drivers = flow_driver_keys(cfg)
        if drivers:
            checked += 1
            if unit_contract_violation(cfg):
                silent.append((path.relative_to(ROOT).as_posix(), drivers))
    assert not silent, (
        f"{len(silent)} 份配置写了非零流驱动键却没声明 basic.units：{silent[:8]}"
        "——新配置写 units: si；保归档的腿显式钉 units: lattice 并附出处")
    assert checked >= 100, f"声明守卫扫到的文件过少（{checked}）——语料口径断了？"


def test_the_unit_contract_accepts_both_declared_states():
    """accept 腿：si 与显式 lattice 都不算违规（缺一条就是把合法钉位判成缺陷）。"""
    drivers = {"boundaryCondition": {"down": {"flow": {"velocity": [0.0, 0.02]}}}}
    for declared in ("si", "lattice"):
        cfg = {"basic": {"units": declared}, **drivers}
        assert unit_contract_violation(cfg) == [], declared


def test_the_unit_contract_rejects_silence_and_has_teeth():
    """raise 腿 + 种回：静默（basic.units 缺席）必须被点名，零驱动则不该报。"""
    silent = {"basic": {}, "boundaryCondition": {
        "down": {"flow": {"velocity": [0.0, 0.02]}}}}
    assert unit_contract_violation(silent) == ["down.velocity"]
    zero = {"basic": {}, "boundaryCondition": {
        "down": {"flow": {"velocity": [0.0, 0.0]}}}}
    assert unit_contract_violation(zero) == []
    body_force = {"basic": {}, "flowProperties": {"bodyForce": {"x": 1e-3}}}
    assert unit_contract_violation(body_force) == ["bodyForce"]
