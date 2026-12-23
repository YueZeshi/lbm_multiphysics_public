"""test_ax_temperature_mapping.py — Trange 双契约：线性映射（场可外推）+ 输入越带响亮报错。

契约 1（ 修复，保留）：mode 20 宏量恢复不钳制 TS/TF——Trange
[Tmin, Tmax] 只是归一化映射 (T = v_ref + S·v_scale)，场值合法地外推出
[0, 1]（辐射/放热驱动超过标称 Tmax 的算例，如 879K 炉 + R4 放热）。旧钳制
会静默冻结全部超界格的真实温度，毒化焓账本与化学速率。
探针 = BC 输入全部收进带内（400K）+ 辐射 Tambient 688K（Tambient 不入
app._check_T_in_band 的输入检查）⇒ 场经辐射加热穿过 Tmax ⇒ TS_S 必须出现
>1.0（外推），而不是被钳回带界。

契约 2（ Trange 响亮化）：BC/初值等*输入*归一化严格越带 = 配置
错误，加载即 ValueError。这是卫生门（带声明应覆盖算例的全部驱动温度），
**不是机制断言**——外推仍然工作；本门初版的「内核每步钳 [0,1]」文案描述的
是 09-22 修复前的行为，三个求解器里被引用的钳制位均已不存在（
refactor/ax-dead-code 轮核实并改正文案）。
"""
import numpy as np
import pytest
from ruamel.yaml import YAML

# 实测（2026-12-08）：本模块在快道里跑生产级 ax 算例 120000 步，单批超过 40 min；
# 连 500 步的探针 30 min 都没返回 ⇒ 成本由 JIT 编译主导，砍步数收益有限。
# 按 pyproject 的 slow 定义（>30 s 编译+运行）入慢道，快道不再被它拖住。
pytestmark = pytest.mark.slow


def _cfg():
    cfg = YAML(typ="safe").load(
        open("configs/park_macro_ax_m3_688_zukrad_sep.yaml", encoding="utf-8")
    )
    cfg["basic"]["arch"] = "cpu"
    # 窄 Trange：辐射驱动下表面格物理温度穿过 Tmax=400K
    cfg["thermalPropertiesFluid"]["normalize"]["Trange"] = [300, 400]
    cfg["thermalPropertiesSolid"]["normalize"]["Trange"] = [300, 400]
    cfg["timeControl"]["endTime"] = 120.0
    out = cfg.setdefault("outputControl", {})
    if "vtk" in out:
        out["vtk"]["interval"] = 10**9
        out["vtk"]["clear"] = False  # 不得 rmtree 归档腿的输出目录
    if "snapshot" in out:
        out["snapshot"]["interval"] = 10**9
    cfg.pop("sampling", None)
    return cfg


def test_trange_inputs_outside_band_raise():
    """契约 2：688K BC 配 [300,400] 带 = 加载期 ValueError（带内值不受影响）。"""
    from LBM.app import run_case

    with pytest.raises(ValueError, match="strictly outside"):
        run_case(_cfg(), steps=120000, mode="production")


def test_trange_is_mapping_not_clamp():
    """契约 1：输入全带内 + 辐射驱动越带 ⇒ 场外推 >1.0，不被钳回带界。"""
    from LBM.app import run_case

    cfg = _cfg()
    # BC 输入全部收进带内；辐射 Tambient 688K 不入输入带检查，继续驱动
    for face in ("right", "down"):
        tf = cfg["boundaryCondition"][face].get("thermalFluid")
        if tf is not None and tf.get("type") == "fixedValue":
            tf["value"] = 400.0
    lb = run_case(cfg, steps=120000, mode="production")
    ts_s = lb.TS_S.to_numpy()
    tf_s = lb.TF_S.to_numpy()
    solid = lb.solid.to_numpy() > 0
    # 表面格经辐射越过标称 Tmax=400K，归一化 > 1.0（线性外推，非钳制）
    assert (ts_s[solid] > 1.0).any(), (
        f"TS_S max={ts_s.max():.4f} — field clamped at 1.0: Trange treated as "
        "a physical limit instead of a linear map"
    )
    # 整体有限(NaN 防护仍需成立)
    assert np.isfinite(ts_s).all() and np.isfinite(tf_s).all()
