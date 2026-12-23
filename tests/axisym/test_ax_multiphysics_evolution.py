"""test_ax_multiphysics_evolution.py — 转化驱动的多物理场演化 + 物性 UDF。 特性(全部编译期 flag,OFF 时与历史行为逐字相同):
  A. porosityEvolution — 固相分数随剩余固相密度演化(solid = rho_sol/rho_matrix,
     rho_matrix = rho0/(1-eps0) 恒定),Darcy β 与 rhos 分母随之(Zuk Eq.24);
  B. emissivity UDF — 发射率写成温度的公式字符串(AST 白名单编译为 ti.func,
     Park Eq.15 的 ε(T) 即一条公式);
  C. darcy UDF — Darcy 系数写成转化度 X/孔隙率 eps 的公式字符串(Park
     B=(1-X)Bw+X·Bc 在 Zuk Dc=ε/B 约定下即一条调和公式)。

UDF 编译器单测(纯 Python,无 JIT)见 test_udf_rejects_*。
"""

import numpy as np
import pytest


def _base_cfg():
    from ruamel.yaml import YAML

    cfg = YAML(typ="safe").load(
        open("configs/park_macro_ax_m3_688_zukrad_sep.yaml", encoding="utf-8")
    )
    cfg["basic"]["arch"] = "cpu"
    cfg["timeControl"]["endTime"] = 0.003  # 3 步:足够化学 dS 应用一次
    out = cfg.setdefault("outputControl", {})
    if "vtk" in out:
        out["vtk"]["interval"] = 10**9
        out["vtk"]["clear"] = False  # 不得 rmtree 归档腿的输出目录
    if "snapshot" in out:
        out["snapshot"]["interval"] = 10**9
    cfg.pop("sampling", None)
    # 基线 = 全部演化 flag 显式 OFF(zukrad_sep 配置自带它们,测试自控)
    part = cfg["initialCondition"]["solid"]["particle"]
    for k in ("porosityEvolution", "darcyUdf", "emissivityUdf"):
        part.pop(k, None)
    return cfg


def _run(cfg, steps=3):
    from LBM.app import run_case

    return run_case(cfg, steps=steps)


def _evolution_fields(lb):
    solid = lb.solid.to_numpy()
    rhos = lb.rhos.to_numpy()
    rho_sol = np.zeros_like(solid)
    fix_k = 0
    for sp in lb.species_objs:
        if sp.FIX:
            # sp_FIX_S is the COMPACT fix-species list — indexed by its own
            # counter, not by the position in species_objs.
            if getattr(sp, "is_solid", False):
                rho_sol += lb.sp_FIX_S[fix_k].to_numpy()
            fix_k += 1
    return solid, rhos, rho_sol


def test_porosity_evolution_tracks_solid_density():
    """演化开:solid = rho_sol/rho_matrix 逐格成立,rhos = rho_sol。"""
    cfg = _base_cfg()
    cfg["initialCondition"]["solid"]["particle"]["porosityEvolution"] = True
    lb = _run(cfg)

    solid, rhos, rho_sol = _evolution_fields(lb)
    rho_matrix = 630.0 / (1.0 - 0.4)
    env = solid > 0
    assert env.any(), "particle envelope missing"
    np.testing.assert_allclose(rhos[env], rho_sol[env], rtol=1e-6)
    np.testing.assert_allclose(solid[env], rho_sol[env] / rho_matrix, rtol=1e-6)


def test_porosity_evolution_off_is_static():
    """flag OFF:solid/rhos 是静态初始 mask(历史行为)。"""
    lb = _run(_base_cfg())
    solid, rhos, _ = _evolution_fields(lb)
    env = solid > 0
    np.testing.assert_allclose(rhos[env], 630.0, rtol=1e-6)
    np.testing.assert_allclose(solid[env], 0.6, rtol=1e-6)


def test_udf_darcy_and_porosity_compile_together():
    """darcy 公式 + 孔隙率演化同开:可编译可运行,solid0 快照可用。"""
    cfg = _base_cfg()
    part = cfg["initialCondition"]["solid"]["particle"]
    part["porosityEvolution"] = True
    part["darcyUdf"] = "1/((1-X)/2.5e6 + X/1.25e4)"
    lb = _run(cfg)
    assert lb.darcy_udf_on is True and lb.poro_evo is True
    solid0 = lb.solid0.to_numpy()
    assert (solid0[lb.solid.to_numpy() > 0] > 0).all()


def test_emissivity_udf_runs():
    """发射率 UDF(公式字符串)可编译可运行。"""
    cfg = _base_cfg()
    cfg["initialCondition"]["solid"]["particle"]["emissivityUdf"] = (
        "0.6 + 0.32*min(max((T-450)/100, 0), 1)"
    )
    lb = _run(cfg)
    assert lb.emis_udf_on is True


def test_udf_rejects_non_whitelisted_expression():
    """公式白名单:属性/未知名字/任意调用必须显式拒绝(公式来自 yaml,不可信)。"""
    from LBM.common._udf import compile_expression

    with pytest.raises(ValueError, match="not allowed"):
        compile_expression("T.__class__", ["T"])
    with pytest.raises(ValueError, match="unknown name"):
        compile_expression("T + y", ["T"])
    with pytest.raises(ValueError, match="syntax error"):
        compile_expression("T +", ["T"])
    with pytest.raises(ValueError, match="calls allowed"):
        compile_expression("open('x')", ["T"])
