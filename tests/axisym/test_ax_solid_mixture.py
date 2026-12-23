"""test_ax_solid_mixture.py — 固相 cp/k 的质量分数加权（Zuk Table 3/6）。

Zuk 2022 §2.4 Table 3 把固相导热率与热容定义为**固体组分质量分数加权**
(k_s = Σ Y_s,k·k_s,k, c_p,s = Σ Y_s,k·c_p,s,k)，Table 6 给出逐组分数值
(moisture 0.58/4200, wood 0.25/2400, char1 0.2/1500, char 0.2/1500)。
LBM_ax 此前只在反应热归一化里加权，输运源项（换热/辐射/扩散）吃常数——
同一算例两套 cp 口径；且 `capacity/conductivity.type: mixture` 在 ax 上
没有内核分支（静默当常数）。 统一到 _collision.solid_capacity_model
单一实现，并修好 _ScalarFieldProxy 丢失 `conductivity_model` 写入的桥接缺口。

判据：
  1. Python 侧属性表随 FIX 物种注册顺序与 solid 标记正确展开；
  2. mixture 编译期开关确实落到 ax 字段（proxy 桥接回归）；
  3. 干木（moisture=0） virgin 格的加权值 = wood 自身值；
  4. **物理等价锚点**：干木下 mixture(derived) 与「用同一 k/cp 手算的常数
     thermalDiff」腿在化学尚未启动的窗口内 TS 轨迹一致——证明加权值真的
     进入了导热与热容两条链路，而不只是被读出来。
"""

import numpy as np
import pytest

pytestmark = pytest.mark.slow

_BASE = "configs/park_macro_ax_m3_688_plic_paper.yaml"


def _cfg(steps_s=0.02):
    """Paper macro-TGA config, CPU, a handful of steps, nothing written to disk."""
    from ruamel.yaml import YAML

    cfg = YAML(typ="safe").load(open(_BASE, encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"
    cfg["basic"]["name"] = "ax_solid_mixture_test"
    cfg["timeControl"]["endTime"] = steps_s
    out = cfg.setdefault("outputControl", {})
    for section in ("vtk", "snapshot"):
        if section in out:
            out[section] = dict(out[section], interval=10**9)
    if "vtk" in out:
        out["vtk"]["clear"] = False  # 不得 rmtree 归档腿的输出目录
    cfg.pop("sampling", None)
    return cfg


def _run(cfg, steps):
    from LBM.app import run_case

    return run_case(cfg, steps=steps)


def _dry(cfg):
    """Zuk Table 9 macro-TGA: moisture = 0, wood = 1.0."""
    cfg["initialCondition"]["chemical"]["moisture"]["value"] = 0.0
    return cfg


def _solid_mixture(cfg):
    tps = cfg["thermalPropertiesSolid"]
    tps["capacity"] = {"type": "mixture"}
    tps["conductivity"] = {"type": "mixture"}
    tps["thermalDiff"] = {"type": "derived"}
    species = cfg["chemicalProperties"]["species"]
    table = {
        "wood": (2400.0, 0.25), "intermediate": (1500.0, 0.2),
        "char": (1500.0, 0.2), "moisture": (4200.0, 0.58),
    }
    for name, (cp, conductivity) in table.items():
        species[name]["thermal"] = {"capacity": cp, "conductivity": conductivity}
    return cfg


def _fix_index(lb, name):
    """Index into the COMPACT ``sp_FIX_S`` list (own counter, not the position
    in ``species_objs`` — see test_ax_multiphysics_evolution)."""
    k = 0
    for sp in lb.species_objs:
        if sp.FIX:
            if sp.name == name:
                return k
            k += 1
    raise KeyError(name)


def _weighted(table, S, mask):
    den = np.maximum(S[mask].sum(0), 1e-30)
    return (np.array(table)[mask][:, None, None] * S[mask]).sum(0) / den


def _fix_fields(lb):
    """Read the arrays this module asserts on while the solver is still live —
    constructing the next one re-inits Taichi and invalidates the old fields."""
    S = np.array([np.maximum(sp.to_numpy(), 0.0) for sp in lb.sp_FIX_S])
    return {
        "solid": lb.solid.to_numpy(),
        "S": S,
        "mask": np.array(lb.sp_fix_is_solid, dtype=bool),
        "TS": lb.TS_S.to_numpy(),
        "cp": _weighted(lb._fix_cp, S, np.array(lb.sp_fix_is_solid, dtype=bool)),
        "k": _weighted(lb._fix_cond, S, np.array(lb.sp_fix_is_solid, dtype=bool)),
    }


def test_mixture_models_reach_ax_fields():
    """capacity/conductivity.type=mixture 必须落到 TS_capacity_model / TS_cond_model。

    回归 _ScalarFieldProxy._MODEL_ATTRS：shared setter 写 `self.TS.conductivity_model`
    / `self.TS.cond` / `self.TS.thermal_diff`，此前不在桥接表里 → 写到一次性代理
    对象上静默丢失，mixture 腿实际按 CONSTANT 跑。
    """
    from LBM.util.flag import CONDUCTIVITY_MODEL, THERMAL_DIFF_MODEL, THERMO_MODEL

    lb = _run(_solid_mixture(_dry(_cfg())), steps=1)
    assert lb.TS_capacity_model == THERMO_MODEL.MIXTURE
    assert lb.TS_cond_model == CONDUCTIVITY_MODEL.MIXTURE
    assert lb.TS_diff_model == THERMAL_DIFF_MODEL.DERIVED


def test_fix_property_tables_follow_species_order():
    """_fix_cp/_fix_cond按chemicalProperties.species thermal值展开。"""
    cfg = _solid_mixture(_dry(_cfg()))
    # species order in this config: wood, intermediate, char, moisture
    lb = _run(cfg, steps=1)
    fix = [sp.name for sp in lb.species_objs if sp.FIX]
    assert lb._fix_cp == [2400.0, 1500.0, 1500.0, 4200.0]
    assert lb._fix_cond == [0.25, 0.2, 0.2, 0.58]
    assert len(lb._fix_cp) == len(lb.sp_FIX_S) == len(fix)
    assert lb.sp_fix_is_solid == [True, True, True, True]


def test_dry_virgin_cell_uses_wood_properties():
    """干木 virgin 格（Y_wood=1）的加权值 = wood 自身 2400 / 0.25。"""
    lb = _run(_solid_mixture(_dry(_cfg())), steps=1)
    f = _fix_fields(lb)
    env = f["solid"] > 0
    assert env.any(), "no solid cell found"
    # dry + no chemistry progress in 1 step → every solid cell is virgin wood
    np.testing.assert_allclose(f["cp"][env], 2400.0, rtol=1e-6)
    np.testing.assert_allclose(f["k"][env], 0.25, rtol=1e-6)


def test_moisture_enters_the_weighted_solid_properties():
    """Table 3 对全部固体组分求和：10% 水分（63/693）必须把 cp 抬到 ~2564。

    旧的三名字硬编码（wood/intermediate/char）会把 moisture 整个丢掉，
    cp 停在 2400 —— 这条判据把它钉住。
    """
    lb = _run(_solid_mixture(_cfg()), steps=1)  # 未 _dry：moisture = 63
    f = _fix_fields(lb)
    im = _fix_index(lb, "moisture")
    env = (f["solid"] > 0) & (f["S"][f["mask"]].sum(0) > 1e-9) & (f["S"][im] > 1e-6)
    assert env.any()
    y_m = f["S"][im][env] / f["S"][f["mask"]].sum(0)[env]
    np.testing.assert_allclose(f["cp"][env], (1 - y_m) * 2400.0 + y_m * 4200.0, rtol=1e-6)
    assert f["cp"][env].max() > 2500.0, "moisture cp dropped (3-name hardcode regression)"


def test_mixture_conduction_matches_constant_anchor():
    """干木 mixture(derived) ≡ 同一 k/cp 的常数扩散率腿（化学启动前窗口）。"""
    steps = 20
    k_wood, cp_wood, rho_s = 0.25, 2400.0, 630.0

    f_mix = _fix_fields(_run(_solid_mixture(_dry(_cfg())), steps=steps))

    cfg_const = _dry(_cfg())
    tps = cfg_const["thermalPropertiesSolid"]
    tps["capacity"] = {"type": "constant", "value": cp_wood}
    tps["conductivity"] = {"type": "constant", "value": k_wood}
    tps["thermalDiff"] = {"type": "constant", "value": k_wood / (cp_wood * rho_s)}
    f_const = _fix_fields(_run(cfg_const, steps=steps))

    env = f_mix["solid"] > 0
    ts_mix = f_mix["TS"][env]
    ts_const = f_const["TS"][env]
    assert np.isfinite(ts_mix).all() and np.isfinite(ts_const).all()
    # 305 K 初值、0.02 s 窗口：固相刚被加热，两条链路一致 → 差值在 1e-3 内
    np.testing.assert_allclose(ts_mix, ts_const, rtol=1e-6, atol=1e-3)
