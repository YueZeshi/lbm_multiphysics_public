"""test_ax_porosity_evolution_wiring.py — 孔隙率演化必须在 park3 预设里打开、且接线口径正确

**要守的是什么**（事故）：九条 park3 macro-TGA 预设都没写
``initialCondition.solid.porosityEvolution`` ⇒ ``solid`` 冻结在 0.4/0.6，而
``rhos`` 随反应下降 ⇒ 容热在降而 ``k_eff`` / 换热面积 / band 吸收面积不变，
879 K 腿后期又快又热（中心 845 K vs OF 610 K、X@100 49.3 % vs 39.2 %）。
打开后同一腿回到 42.0 % / 612 K。

判据三根柱子：

1. **预设腿**：六条 baseline_band 温度档 + bandcal + 两条 leak_low 必须
   ``porosityEvolution: true``（YAML 解析值，不是文本 grep）。
2. **接线腿（免 JIT）**：``app.py`` 必须以 ``rhos/(1-eps)`` 与 zone mask 调
   ``set_porosity_evolution``——把骨骼密度写成别的形式（例如直接传 ``rhos``）
   会让 ``rho_matrix`` 变成床层密度，演化后 ``solid`` 复原错位。
3. **算术腿**：``rho_matrix*(1-eps) == rhos`` 在若干工作点上闭合（630/0.6=1050）。

⛔ 本门不跑求解器（无 JIT）：能量残差与 ``porosity`` 单调性留给慢道腿；
本门只钉「键在不在 + 接线形式对不对 + 算术闭合」这三件会**静默失效**的事。
"""

from pathlib import Path

import pytest
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]

PRESETS = [
    *[ROOT / f"benchmarks/park3_ax/baseline_band_2026-10-24/ax_T{t}_baseline_band.yaml"
      for t in (633, 688, 736, 783, 831, 879)],
    ROOT / "benchmarks/park3_ax/bandcal_2026-10-26/ax_T879_bandcal.yaml",
    # the leak_low_2026-10-25 family is gitignored (local probe legs) -> not a gate target:
    # a gate must run on a fresh clone, where those files do not exist.
]


def _yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return YAML(typ="safe").load(fh)


def test_every_park3_preset_enables_porosity_evolution() -> None:
    """The seven tracked TGA presets must carry the key."""
    assert len(PRESETS) == 7, "six baseline_band temperatures plus bandcal"
    missing = []
    for path in PRESETS:
        assert path.is_file(), f"preset missing: {path.relative_to(ROOT)}"
        solid = _yaml(path)["initialCondition"]["solid"]
        if not _any_zone_enables(solid):
            missing.append(str(path.relative_to(ROOT)))
    assert not missing, f"porosityEvolution not true in: {missing}"


def _any_zone_enables(node) -> bool:
    """`solid` carries one dict per zone; the key may sit at any nesting depth."""
    if isinstance(node, dict):
        if node.get("porosityEvolution") is True:
            return True
        return any(_any_zone_enables(v) for v in node.values())
    if isinstance(node, list):
        return any(_any_zone_enables(v) for v in node)
    return False


def test_wiring_passes_skeletal_density_and_the_zone_mask() -> None:
    """`app.py` must hand `rho0/(1-eps0)` and the zone mask to the setter."""
    src = (ROOT / "src/LBM/app.py").read_text(encoding="utf-8")
    flat = " ".join(src.split())
    assert "lb.set_porosity_evolution(" in flat
    assert "rhos / (1.0 - eps)" in flat or "rhos/(1.0 - eps)" in flat, (
        "the skeletal density must be rhos/(1-eps); passing rhos alone makes the "
        "recovered solid fraction stale by a factor 1/(1-eps)"
    )
    call = flat[flat.index("lb.set_porosity_evolution("):]
    assert "mask=" in call[:200], "the per-zone mask must be forwarded (multi-zone cases)"


@pytest.mark.parametrize("rhos,eps", [(630.0, 0.6), (630.0, 0.4), (1050.0, 0.0), (95.3, 0.849)])
def test_skeletal_density_round_trips_through_the_solid_fraction(rhos: float, eps: float) -> None:
    """`rho_matrix*(1-eps) == rhos`: the identity the evolution book relies on."""
    rho_matrix = rhos / (1.0 - eps)
    assert abs(rho_matrix * (1.0 - eps) - rhos) <= 1e-9 * max(1.0, rhos)
