"""park6 3D 双胞胎的「记账口径」契约门：把 2026-11-02/03 定下的四个记账改动钉住。

为什么需要这道门：这四条改动都不是求解器内核，而是**配置层的记账口径**
（辐射带按固体体积权重、演化场刷新走 device、流体导热按 ax Eucken 换算成
`κ(T)/ρ_g(T)` 的多项式、阻力降到 `darcy=1e7` 之外的 6e10 保留在双胞胎里），
一旦被谁顺手改回常量/主机刷新，3D 会重新出现「跑得完但表面温度系统性偏高」
或「每步主机 numpy 往返」——两者都不会让任何有限性检查变红。

判据（每条都点名读数，读不到即红）：
  * 六个双胞胎配置全部存在且可加载（分母 = 6，不是「扫到几个算几个」）；
  * `radiationProperties.bandVolumeWeighting == solid`（缺陷⑦：
    cell 权重会把 1/f 功率灌进 PLIC 切片，曾让 T879 在 30 步内 NaN）；
  * `initialCondition.solid.particle.refreshBackend == kernel`（缺陷③：
    numpy 后端每步把 solid/rhos/TS.S/coefDarcy 全网格往返主机）；
  * `thermalPropertiesFluid.conductivity` 是 `type: polynomial` 且系数等于
    `fit_park6_3d_conductivity.fit_for_leg` 的 T879 结果（缺陷⑥：常数导热
    在冷端高 2.6 倍、热端低 2.8 倍）；
  * `flowProperties.viscosity.basis == kinematic` 且**没有** `gasState`
    （3D 没有气体状态账，`dynamic` 会直接 raise —— 这是登记的残余差）；
  * 双胞胎本体保留 ax 的 `darcy: 6e10`（改用 `1e7` 是**战役变体**
    `run_park6_3d_campaign.py --darcy 1e7` 的文本外科，不写回双胞胎）；
  * 采样间隔 1 s、表面温度探针 z=0.1615 m（在固相内）、气体膜探针 z=0.1629 m
    —— z=0.162 正好落在体素球边界上，曾让 `TS_surface` 永远是 305 K。

道次：快道（只做加载期读配置，不编译内核、不建求解器）。
"""
from __future__ import annotations

import json
import pathlib

import pytest

from LBM.config import load_config

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs" / "park6_3d_2026-11-01"
WIDE = CONFIG_DIR / "wide" / "T879_park6_3d_box106.yaml"
TEMPS = (633, 688, 736, 783, 831, 879)
T879_FIT = [
    -0.009255600343004608,
    7.308998215371574e-05,
    1.1287964963198195e-07,
    7.513427219199786e-11,
    -2.605279096318738e-14,
]


def _twins() -> dict[int, pathlib.Path]:
    found = {t: CONFIG_DIR / f"T{t}_park6_3d.yaml" for t in TEMPS}
    missing = [str(p) for p in found.values() if not p.is_file()]
    assert not missing, f"missing 3D twins (denominator={len(found)}): {missing}"
    return found


@pytest.mark.parametrize("temp", TEMPS)
def test_twin_keeps_the_four_parity_book_entries(temp: int) -> None:
    path = _twins()[temp]
    cfg = load_config(str(path), plain=True)

    assert cfg["basic"]["dimension"] == 3
    assert "axisym" not in cfg["basic"]

    rad = cfg["radiationProperties"]
    assert rad["deposition"] == "band"
    assert rad["bandVolumeWeighting"] == "solid", (
        "defect ⑦: cell weighting puts 1/f power into PLIC slivers"
    )

    particle = cfg["initialCondition"]["solid"]["particle"]
    assert particle["refreshBackend"] == "kernel", (
        "defect ③: numpy refresh round-trips the whole grid through the host every step"
    )
    assert particle["porousModel"] == "darcy-high"
    assert particle["darcy"] == 6.0e10, (
        "twins keep ax's darcy; the 1e7 rebooking belongs to the campaign variant"
    )

    cond = cfg["thermalPropertiesFluid"]["conductivity"]
    assert cond["type"] == "polynomial", "defect ⑥: constant kappa is 2.6x high cold / 2.8x low hot"
    assert len(cond["data"]) == 5
    assert cond["data"] == pytest.approx(T879_FIT, rel=1e-12, abs=0.0), (
        "the polynomial must be the fitted kappa(T)/rho_g(T) of the leg temperature"
    )

    visc = cfg["flowProperties"]["viscosity"]
    assert visc["type"] == "sutherland"
    assert visc["basis"] == "kinematic", "3D has no gas-state book; dynamic raises"
    assert "gasState" not in cfg["flowProperties"]

    sampling = cfg["sampling"]
    assert sampling["interval"] == 1.0
    points = {
        item["name"]: item["location"]
        for item in sampling["items"]
        if item["type"] == "point"
    }
    assert points["TS_surface"][2] == pytest.approx(0.1615)
    assert points["TF_surface"][2] == pytest.approx(0.1629)


def test_wide_twin_is_the_ax_enclosure() -> None:
    assert WIDE.is_file(), f"missing {WIDE}"
    cfg = load_config(str(WIDE), plain=True)
    geometry = cfg["spaceControl"]["geometry"]
    assert geometry[0] == pytest.approx(0.106)
    assert geometry[1] == pytest.approx(0.106)
    assert geometry[2] == pytest.approx(0.3)


def test_twin_manifest_counts_the_recorded_changes() -> None:
    manifest = CONFIG_DIR / "manifest.json"
    assert manifest.is_file(), f"missing {manifest}"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    legs = data["legs"]
    assert isinstance(legs, dict)
    assert sorted(legs) == [f"T{t}" for t in TEMPS], f"manifest legs={sorted(legs)}"
    for name, leg in legs.items():
        changes = leg.get("changes", [])
        assert len(changes) >= 20, f"{name} recorded only {len(changes)} changes"
        assert any(c.get("path") == "radiationProperties.bandVolumeWeighting" for c in changes), (
            f"{name} does not record the shortage ⑦ rebooking"
        )
        assert any(c.get("path") == "initialCondition.solid.particle.refreshBackend" for c in changes), (
            f"{name} does not record the shortage ③ rebooking"
        )
