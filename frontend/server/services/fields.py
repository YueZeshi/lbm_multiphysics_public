"""场目录 —— 后处理能显示哪些场、各自单位。
"""
from __future__ import annotations

from typing import Any

# ────────────────────────────────────────────────────────────────
# Field catalogue (what the post-processor can display)
# ────────────────────────────────────────────────────────────────
FIELD_CATALOGUE: list[dict[str, Any]] = [
    {"key": "umag", "label": "速度模量 |u|", "group": "流场 FLOW", "unit": "m/s"},
    {"key": "ux", "label": "速度 Ux", "group": "流场 FLOW", "unit": "m/s"},
    {"key": "uy", "label": "速度 Uy", "group": "流场 FLOW", "unit": "m/s"},
    {"key": "uz", "label": "速度 Uz", "group": "流场 FLOW", "unit": "m/s"},
    {"key": "rho", "label": "密度 ρ", "group": "流场 FLOW", "unit": "—"},
    # `p` 是从格点密度推的**无量纲**格点压力 (ρ−1)/3，不是 Pa。它和 p_abs 的
    # 关系是 p_abs = P0 + ρ_ref(T)·u_ref²·p，且斜率 ρ_ref(T)=P0/(R·T) 取各自格点
    # 的局地温度——**不能用单一标量在控制台侧反推**（620 K / T_ref=305 K 下实测
    # 差 2.03×）。所以两条并列保留，但单位必须各归各：这条标无量纲。
    {"key": "p", "label": "格点压力 (ρ−1)/3", "group": "流场 FLOW", "unit": "—"},
    # 压力台账（basic.pressureEvolution，ax 专有）的真实导出场。三个都不依赖
    # 任何 module 开关，只依赖 basic.pressureEvolution —— 见 fields_for 的过滤。
    {"key": "p_abs", "label": "绝对压力 p_abs", "group": "压力台账 PRESSURE", "unit": "Pa"},
    {"key": "rho_g", "label": "气相真实密度 ρ_g", "group": "压力台账 PRESSURE", "unit": "kg/m³"},
    {"key": "div_u", "label": "胀量 ∇·u", "group": "压力台账 PRESSURE", "unit": "1/s"},
    {"key": "vort", "label": "涡量 ω", "group": "流场 FLOW", "unit": "1/s"},
    {"key": "Tf", "label": "流体温度 T_f", "group": "温度场 THERMAL", "unit": "K"},
    {"key": "Ts", "label": "固体温度 T_s", "group": "温度场 THERMAL", "unit": "K"},
    {"key": "T", "label": "温度 T", "group": "温度场 THERMAL", "unit": "K"},
    {"key": "Y_N2", "label": "N₂ 质量分数", "group": "组分 SPECIES", "unit": "—"},
    {"key": "Y_wood", "label": "wood 质量分数", "group": "组分 SPECIES", "unit": "—"},
    {"key": "conversion", "label": "转化率 α", "group": "组分 SPECIES", "unit": "—"},
    {"key": "solid", "label": "固相标记 solid", "group": "几何 GEOMETRY", "unit": "—"},
    {"key": "epsilon", "label": "孔隙率 ε", "group": "几何 GEOMETRY", "unit": "—"},
]


def fields_for(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Filter the catalogue by the modules actually enabled in a config.

    三个过滤维度对应三种「场会不会真的出现在帧里」的原因：温度组看 temperature
    模块、组分组看 chemistry 模块，而压力台账组看的是
    ``basic.pressureEvolution`` —— 它既不是 module 开关，也只在 ax/2D 上有实现。
    """
    module = ((config or {}).get("module") or {})
    basic = ((config or {}).get("basic") or {})
    pres_on = bool(basic.get("pressureEvolution", False))
    out = []
    for f in FIELD_CATALOGUE:
        enabled = True
        if f["group"].startswith("温度") and not module.get("temperature", True):
            enabled = False
        if f["group"].startswith("组分") and not module.get("chemistry", True):
            enabled = False
        if f["group"].startswith("压力台账") and not pres_on:
            enabled = False
        out.append({**f, "enabled": enabled})
    return out
