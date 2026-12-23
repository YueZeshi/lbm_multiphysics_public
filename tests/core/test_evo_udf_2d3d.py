"""test_evo_udf_2d3d.py — 转化驱动物性 UDF 的 2D/3D 共享接入(common._evolution_udf)。

与 ax 同语义的配置键(porosityEvolution / darcyUdf / emissivityUdf)现在在
2D/3D config 路径可用;刷新走共享 host numpy 路径(step kernel 零接触)。
钉:
  1. 3D:三键全开 + X=0(无反应)时与不开 UDF 的同配置跑逐位一致;
  2. 3D:开反应后刷新生效(solid 下降、coefDarcy 随 X 演化、有限);
  3. 2D:键接线 + 刷新执行 + 场有限;
  4. 2D/3D 请求 kernel 刷新后端 → NotImplementedError(ax-only,不静默)。
"""

from copy import deepcopy

import numpy as np
import pytest

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config

_UDF_KEYS = {
    "porosityEvolution": True,
    "darcyUdf": "1/((1-X)/2.5e6 + X/1.25e4)",
    "emissivityUdf": "0.6 + 0.32*min(max((T-450)/100, 0), 1)",
}


def _cfg(dim):
    nx, ny, nz = (8, 8, 8) if dim == 3 else (16, 8, 1)
    size = nx * 0.125
    kw = dict(
        dim=dim, nx=nx, ny=ny, dx=0.125, dt=0.015625,
        name=f"evo_udf_{dim}d", chemistry=True, porous_media=True,
        temperature=True, radiation=True, viscosity=0.05,
        bc=dict.fromkeys(
            ("left", "right", "down", "up", "forward", "back") if dim == 3
            else ("left", "right", "down", "up"), "periodic"),
    )
    if dim == 3:
        kw["nz"] = nz
    cfg = build_case(**kw)
    # porous solid zone: a box blob fully inside the domain (drives ic["solid"])
    zc = (kw.get("nz", 1) * 0.125) / 2
    cfg["geometry"] = {
        "blob": {"type": "box", "center": [size / 2, size / 2, zc],
                 "size": [0.5 * size, 0.5 * size, min(0.5 * size, zc * 2)]},
    }
    ic = cfg["initialCondition"]
    ic["solid"] = {
        "solid1": {
            "zone": "blob",
            "type": "poro",
            "porosity": 0.4,
            "porousModel": "darcy",
            "darcy": 2.5e6,
            "rho": 630.0,
            "exchangeSurface": 100.0,
            "exchangeCoef": 10.0,
            "emissivity": 0.6,
        }
    }
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    cfg["chemicalProperties"]["reactions"] = []
    if dim == 3:
        # 3D chemistry requires the concentration form (mass_fraction is 2D-AB-only)
        cfg["chemicalProperties"]["diffusionForm"] = "concentration"
    cfg["initialCondition"] = cfg.get("initialCondition", {})
    ic["chemical"] = {
        "wood": {"zone": "ALL", "value": 630.0},
        "char": {"zone": "ALL", "value": 0.0},
    }
    return cfg


def _run(dim, udf=False, steps=2, reactions=None):
    cfg = _cfg(dim)
    if reactions is not None:
        cfg["chemicalProperties"]["reactions"] = reactions
    if udf:
        cfg["initialCondition"]["solid"]["solid1"].update(deepcopy(_UDF_KEYS))
    assert validate_config(cfg, dim=dim) == 0
    lb = run_case(cfg, steps=steps)
    fields = {
        "solid": lb.solid.to_numpy(),
        "dc": lb.coefDarcy.to_numpy() if hasattr(lb, "coefDarcy") else None,
        "emis": lb.TS.emissivity.to_numpy(),
        "rho": float(lb.rho.to_numpy().mean()),
    }
    flags = (lb.poro_evo, lb.darcy_udf_on, lb.emis_udf_on)
    return lb, fields, flags


@pytest.mark.slow
def test_3d_udf_x0_matches_static_seed_bitwise():
    """X=0(无反应):三键全开 vs 全关——solid/rhos/coefDarcy 逐位一致。"""
    lb0, f0, flags0 = _run(3, udf=False)
    lb1, f1, flags1 = _run(3, udf=True)
    assert flags0 == (False, False, False)
    assert flags1 == (True, True, True)
    np.testing.assert_array_equal(f0["solid"], f1["solid"])
    np.testing.assert_array_equal(f0["dc"], f1["dc"])
    np.testing.assert_array_equal(f0["emis"], f1["emis"])


@pytest.mark.slow
def test_3d_udf_refresh_actually_evolves():
    """开反应:刷新生效——solid 下降(转化)、coefDarcy 场有限且离开种子值。"""
    rxn = [{
        "name": "wood decomposition",
        "equation": "wood <=> char",
        "rate-constant": {"A": 1.08e9, "b": 0.0, "Ea": 60000.0},
        "deltaH": 0,
        "unit": "mass-based",
        "kinetics": "mass-based",
    }]
    lb, f, flags = _run(3, udf=True, steps=60, reactions=rxn)
    assert all(np.isfinite(v).all() for v in (f["solid"], f["dc"]) if v is not None)
    env = f["solid"] > 0
    assert env.any()
    assert (f["solid"] < 0.6).any(), "solid fraction never evolved (refresh dead?)"
    # 转化后 Darcy β 离开 X=0 种子(2.5e6·dx²)——UDF 随 X 演化
    seed = 2.5e6 * 0.125**2
    assert abs(float(f["dc"][env].mean()) - seed) > 1e-3 or \
        (np.abs(f["dc"][env] - seed) > 1e-6).any()


@pytest.mark.slow
def test_2d_udf_keys_plumb_and_run():
    """2D:三键接线、2 步运行、场有限。"""
    lb, f, flags = _run(2, udf=True)
    assert flags == (True, True, True)
    assert np.isfinite(f["solid"]).all()
    assert np.isfinite(f["emis"]).all()
    if f["dc"] is not None:
        assert np.isfinite(f["dc"]).all()


def test_kernel_backend_accepted_on_2d3d():
    """2D/3D 现在也接受 kernel 刷新后端(与 ax 对齐，不再是 ax-only)。"""
    from LBM.common._evolution_udf import PorousEvolutionMixin

    class _Dummy(PorousEvolutionMixin):
        def __init__(self):
            self.evo_refresh_backend = "numpy"

    d = _Dummy()
    d.set_evolution_refresh_backend("kernel")   # must not raise
    assert d.evo_refresh_backend == "kernel"
    d.set_evolution_refresh_backend("numpy")
    assert d.evo_refresh_backend == "numpy"
