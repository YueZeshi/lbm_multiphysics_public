"""声明了的固相区覆盖 0 格 = 整条腿什么都没算，必须加载期失败而不是静默跑完。

触发是一次「benchmark 有点损坏」的追查（）：`configs/park_open_2d.yaml`
的 `--verify` 在 之后开始在第 0 步抛 A39 发射率守卫
「emissivityUdf is armed but the TS.emissivity field is zero everywhere」。
守卫报的是**后果**不是根因。根因在它上面两行：该配置的固相是
``type: cylinder`` + ``axis: [0,0,1]`` + ``center: [0.008, 0.15, 0.15]``，
而 2D 域只有一格厚（z≈0，`Z=DX`）⇒ 体素化后**占用率整场为零**
（日志自证：`surface radiation (porous): S/V=100 m^-1, emissivity=0.7,
applied on 0 cells`，终诊断 `wood: 0.0000`、`Solid (FIX) 0.0000`）。
⇒ 这条腿自建立起就没有固相：没有热解、没有气固换热、没有辐射面，
而所有有限性检查全绿 ——「跑完了、有数、数是空的」。

判据（A4/A8/A9 同族）：`initialCondition.solid.zone` 点名的区若覆盖 0 格 ⇒
**加载期 ValueError**，消息点名区名与「占用率为零」。

道次：①② 真建求解器 ⇒ slow；③ 是源码级 AST 腿，默认道跑，防的是守卫被人顺手删掉。
"""
from __future__ import annotations

import ast
import pathlib

import pytest

from LBM.config._case_factory import build_case

ROOT = pathlib.Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "LBM" / "app.py"


def _cfg(centre_z: float) -> dict:
    """2D 域里放一个圆柱固相区：`centre_z` 决定它落在不在那一格厚的 slab 里。

    域 = 24 x 60 格 x DX=5e-4 ⇒ X=12 mm、Y=30 mm、Z=一格（2D 的 z 只有一格厚，
    体素化在 z~0 处取片）。圆柱 r=2 mm、h=5 mm、轴 z。
    """
    return build_case(
        dim=2, nx=24, ny=60, dx=5e-4, dt=1e-3, viscosity=1e-4,
        temperature=True, porous_media=True,
        geometry={"wood_particle": {
            "type": "cylinder",
            "center": [0.006, 0.015, centre_z],
            "radius": 0.002,
            "height": 0.005,
            "axis": [0, 0, 1],
        }},
        initial_conditions={
            "flow": {"rho": 1.0, "velocity": [0.0, 0.0, 0.0]},
            "thermal": {"T": 400.0},
            "solid": {"particle": {
                "zone": "wood_particle", "type": "poro",
                "rho": 400, "porosity": 0.4,
                "exchangeSurface": 100, "exchangeCoef": 1000,
                "porousModel": "darcy", "darcy": 2.5e6,
            }},
        },
    )


def _load(cfg):
    """两相都跑：固相区是在 `_load_initial` -> `load_initial_conditions` 里落进场
    的（`_load_all` 只到 `load_geometry`），只调前者就永远走不到守卫。
    """
    import logging

    from LBM.run.runner import SimulationRunner
    log = logging.getLogger("empty-zone-test")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    # mode is normally set by the CLI before _load_all; without it the loader raises
    # AttributeError before reaching the guard this file is about (stale test, 2026-11-23).
    runner.mode = "production"
    runner._load_all()
    runner._load_initial()
    return runner


@pytest.mark.slow
def test_a_zone_covering_no_cell_fails_at_load():
    """raise 腿：把圆柱中心放到 z=0.015 m（域外，2D 只在 z≈0 有一格）。"""
    ti = pytest.importorskip("taichi")
    ti.init(arch=ti.cpu, offline_cache=False)
    cfg = _cfg(centre_z=0.015)
    with pytest.raises(ValueError) as exc:
        _load(cfg)
    msg = " ".join(str(exc.value).split())
    assert "wood_particle" in msg, f"消息没点名区名：{msg[:200]}"
    assert "0 cells" in msg, f"消息没说清失败的是「覆盖零格」：{msg[:200]}"


@pytest.mark.slow
def test_the_same_zone_instantiated_inside_the_domain_loads():
    """accept 腿：只把中心搬回 z=0（同一形状、同一键），必须正常加载。

    没有这条，「让固相区必须非空」的守卫会被写成「让 2D 不能放圆柱」。
    """
    ti = pytest.importorskip("taichi")
    ti.init(arch=ti.cpu, offline_cache=False)
    cfg = _cfg(centre_z=0.0)
    runner = _load(cfg)
    solid = runner.lb.solid.to_numpy()
    assert solid.max() > 0.0, "域内实例化后仍然没有固相 ⇒ 上面那条 raise 腿判的是别的东西"
    assert int((solid > 0).sum()) < solid.size, "整场都是固相 ⇒ 夹具形状不对"


def test_the_guard_is_still_wired_in_the_loader():
    """源码级：AST 里必须还能找到那条「占用率为零即 raise」的守卫。"""
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    func = next((n for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef) and n.name == "_load_poro_solid"), None)
    assert func is not None, "_load_poro_solid 不在了：本腿需重判"
    guards = [n for n in ast.walk(func)
              if isinstance(n, ast.Raise) and "covers 0 cells" in ast.dump(n)]
    assert guards, "app.py 里那条空区守卫被删了：静默零固相会重新变成可跑状态"
