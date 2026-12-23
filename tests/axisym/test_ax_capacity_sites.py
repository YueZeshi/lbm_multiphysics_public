"""P0 的现场：ax 固相体积热容的站点普查，以及 ``capacityReference`` 的空转事实。

背景（```` §P0）：``thermalPropertiesSolid.
capacityReference: true`` 只改 ``common/_thermal_base.volumetric_heat_capacity_solid``，
而 ax 的固相热源站点各自**直接**写 ``solid_capacity_model(...) * rhos``，从不经过那个
函数 —— 于是该键在 ax 上是端到端 no-op（armed/off 的 ``C_rxn`` 逐位相同，见
``test_ax_thermal_books.py`` 的 G3）。本文件把这件事钉成可执行判据：

* 站点普查：新增/删除站点必须同步改这里的表（否则红）——「一个 T 方程里两套容量账」
  不会悄悄回来；
* 账本一致：三个体积热容站点必须读**瞬时** ``rhos``；扩散率那个站点合法地读
  ``rhos_ref``（材料属性），两件事分开断言，谁串了就红；
* 空转事实：``_p_capacity_ref`` 在 ax 两个模块里 0 命中，用 strict xfail 登记；接线后
  这条 XPASS→红，强制本文件与 ``books.md`` 一起翻正（R86）；
* 读点唯一：``_p_capacity_ref`` 的**写入点**只允许 loader，**读取点**只允许
  ``common/_thermal_base.py``。

Role:
    Gate for the solid volumetric-heat-capacity account in the axisymmetric AB/BGK path.
Callers:
    ``pytest`` (fast lane). Related: ``test_ax_thermal_books.py``, ``books.md`` §P0.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AX = ROOT / "src" / "LBM" / "LBM_ax"

#: 站点普查：文件 -> ``solid_capacity_model(self.LBM|lbm, ...)`` 调用次数。
#: ``_collision.py`` 里的是定义。``_step_sources.py`` 的 5 处 =
#: 2 处材料属性 cp（扩散率 / 固相面源）+ 3 处体积热容（换热 C_s、换热写入、辐射分母）。
CALL_SITES = {
    "_chemical.py": 1,      # _effective_solid_cp -> _route_reaction_heat
    # 5 处 = 2 处材料属性 cp + 3 处体积热容（第 5 处是辐射分母 :1717）。
    "_step_sources.py": 5,
}

_SITE_RE = re.compile(r"solid_capacity_model\(\s*(?:self\.LBM|lbm)\s*,")

#: 体积热容站点：必须与瞬时 ``rhos`` 相乘的那三行（以代码原文为锚，不绑行号）。
VOLUMETRIC_ANCHORS = (
    "solid_capacity_model(self.LBM, TS_phys, i, j) * rhos,",
    "solid_capacity_model(self.LBM, TS_phys, i, j) * rhos * self.LBM.TS_v_scale",
)


def _read(name: str) -> str:
    return (AX / name).read_text(encoding="utf-8")


def test_the_capacity_site_census_is_pinned() -> None:
    """站点普查：多一个/少一个都必须显式改表（否则同一 T 方程里会再长出第二套账）。"""
    got = {name: len(_SITE_RE.findall(_read(name))) for name in CALL_SITES}
    assert got == CALL_SITES, (
        f"固相热容站点普查变了：{got} != {CALL_SITES}；"
        "改这里之前先读 books.md §B 的站点表并同步 allowlist")


def test_the_three_volumetric_sites_read_the_instantaneous_rhos() -> None:
    """三个体积热容站点必须读瞬时 ``rhos``；出现 ``rhos_ref`` 即两套账混用。"""
    text = _read("_step_sources.py")
    for anchor in VOLUMETRIC_ANCHORS:
        assert anchor in text, f"体积热容站点的原文锚点不在了：{anchor!r}"
    # 换热/辐射的 rhos 取自本函数顶部那一行（瞬时账），不是冻结账。
    assert "rhos = ti.max(self.LBM.rhos[i, j], self.LBM.tol)" in text
    # 站点区内不允许出现冻结账。
    for anchor in VOLUMETRIC_ANCHORS:
        idx = text.index(anchor)
        assert "rhos_ref" not in text[idx: idx + 160], (
            f"体积热容站点混进了冻结账 rhos_ref：{text[idx: idx + 160]!r}")
    # 反应热（_chemical.py）同样走瞬时 rhos。
    chem = _read("_chemical.py")
    assert "dT = -dH_solid / (cp_s * rhos * self.LBM.TS_v_scale)" in chem
    assert "rhos = ti.max(self.LBM.rhos[i, j], EPS)" in chem


def test_the_diffusivity_site_has_both_arms_and_the_reference_default() -> None:
    """扩散率是材料属性：默认读冻结参考密度，开关臂读瞬时——两支都必须在。"""
    text = _read("_step_sources.py")
    assert "D = k / (cp_s * ti.max(lbm.rhos_ref[i, j], EPS))" in text, "默认臂（参考密度）不见了"
    assert "D = k / (cp_s * ti.max(lbm.rhos[i, j], EPS))" in text, "instantaneous 臂不见了"
    # 默认臂是 reference：diffusivityDensity 的闸门在 loader。
    loader = (ROOT / "src" / "LBM" / "config" / "_config_loader.py").read_text(encoding="utf-8")
    assert "diffusivityDensity" in loader, "loader 不再读 diffusivityDensity"


@pytest.mark.xfail(
    strict=True,
    reason="P0: capacityReference 在 ax 是端到端 no-op（books.md §P0）；接线后翻正本文件",
)
def test_capacity_reference_has_a_consumer_in_the_ax_heat_path() -> None:
    text = _read("_chemical.py") + _read("_step_sources.py")
    assert "_p_capacity_ref" in text, (
        "ax 的固相热源站点没有一个读 _p_capacity_ref —— "
        "thermalPropertiesSolid.capacityReference 在 ax 上是静默 no-op（违反 R16）")


def _classify(rel: str, stripped: str) -> str | None:
    """把一行含 ``_p_capacity_ref`` 的源码归到 声明点 / 配置写入 / 读取 / 无关。

    声明点 = 构造器里的 ``self._p_capacity_ref = False``（每个格式一份；2D/3D 在
    036f1869 后也要声明，否则共享热基类编译不过）。值不是 ``False`` 的那一行会掉进
    ``write`` 桶 ⇒ 写入点断言红（默认被偷偷翻开的腿）。
    """
    if stripped.startswith("#"):
        return None
    # loader 的 hasattr 存在性校验不是「消费容量参考」的读点：它只确认三格式都
    # 声明了这个字段，真正读值的仍然只有 common/_thermal_base.py。
    if "hasattr(" in stripped and "_p_capacity_ref" in stripped:
        return None
    if rel.endswith("_core.py") and stripped == "self._p_capacity_ref = False":
        return "declaration"
    if stripped.startswith(("self._p_capacity_ref =", "lb._p_capacity_ref =")):
        return "write"
    if "_p_capacity_ref" in stripped:
        return "read"
    return None


def _sites() -> dict[str, list]:
    """全 ``src/LBM`` 扫描 ``_p_capacity_ref``，按 声明 / 写入 / 读取 分桶。"""
    buckets: dict[str, list] = {"declaration": [], "write": [], "read": []}
    for path in (ROOT / "src" / "LBM").rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "_p_capacity_ref" not in line:
                continue
            kind = _classify(rel, line.strip())
            if kind == "read":
                buckets[kind].append((rel, lineno))
            elif kind is not None:
                buckets[kind].append((rel, line.strip()))
    return buckets


def test_capacity_reference_is_written_in_one_place_and_read_in_one_place() -> None:
    """写入点只允许 loader，读取点只允许 ``common/_thermal_base.py``，声明点只在核心。

    与上一条配对：要么接线（读点增加，两条一起翻正），要么删键（读点消失，本行红）——
    不允许「接受但没人用」。
    """
    sites = _sites()
    writes, reads = sites["write"], sites["read"]
    assert writes == [("src/LBM/config/_config_loader.py", "lb._p_capacity_ref = True")], (
        f"写入点变了：{writes}")
    assert [rel for rel, _ in reads] == ["src/LBM/common/_thermal_base.py"], (
        f"_p_capacity_ref 的读取点变了：{reads}")
    # 非空腿（R62）：三个格式各一行构造器默认，值必须是 False（`= True` 会落进 write 桶）。
    assert [rel for rel, _ in sites["declaration"]] == [
        "src/LBM/LBM2D/_core.py", "src/LBM/LBM3D/_core.py", "src/LBM/LBM_ax/_core.py",
    ], f"_p_capacity_ref 的构造器声明点变了：{sites['declaration']}"


def test_the_classifier_has_teeth() -> None:
    """种回验证：声明 / 写入 / 读取 / 无关 四类必须分得开（否则上面的普查是纸的）。"""
    assert _classify("src/LBM/LBM2D/_core.py", "self._p_capacity_ref = False") == "declaration"
    assert _classify("src/LBM/LBM_ax/_core.py", "self._p_capacity_ref = True") == "write"
    assert _classify("src/LBM/config/_config_loader.py", "lb._p_capacity_ref = True") == "write"
    assert _classify(
        "src/LBM/common/_thermal_base.py", "if ti.static(ts.LBM._p_capacity_ref):") == "read"
    assert _classify("src/LBM/LBM_ax/_flow.py", "# _p_capacity_ref is ax-inert") is None
    assert _classify("src/LBM/LBM_ax/_flow.py", "rho = 1.0") is None
