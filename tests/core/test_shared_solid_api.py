"""test_shared_solid_api.py — 2D/3D 共享固体/表面 API 一致性测试 (审计 R9 第一增量)。

背景: app.py 的维度无关固体管线 (_load_poro_solid / _load_solid_density /
表面换热与辐射) 调用的 4 个方法曾只定义在 LBM2D/_io.py, 3D 求解器运行
pyrolysis 类算例时抛 AttributeError。现将这组方法迁入 common/_shared_io.py
的 SharedIOMixin, 本测试锁定:

1. 两个求解器暴露同名方法且解析到同一 mixin 函数对象;
2. 相同输入下, 两维度对 solid/rhos/TS.exchangeSurface/exchangeCoef/
   radiation_surface/emissivity 的写入逐位一致;
3. check_python 在未定义 inertSpecie 的合法配置下不再抛 AttributeError。
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.common._shared_io import SharedIOMixin
from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.flow, pytest.mark.regression]

_METHODS = (
    "set_porous_solid",
    "set_solid_density",
    "apply_surface_convection",
    "set_radiation_surface",
)


def _solver_kw(name):
    return dict(
        X=0.004, Y=0.004, Z=0.004, dx=0.001, dt=1e-4,
        name=name, isThermal=True, isChemical=False, isPoro=True,
        isRadiation=True,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )


def _make(dim, name):
    s = (LBM3DSolver if dim == 3 else LBM2DSolver)(**_solver_kw(name))
    s.init_simulation()
    return s


def _fill_center(m):
    m[1:3, 1:3] = 1.0  # 2D 索引 (nx,ny[,nz]) → 沿 z 均匀


def _fill_left_wall(m):
    m[0, :] = 1.0


def _masked(s, fill):
    """按求解器自身场形状构造 mask (2D 为 nx×ny×1)。"""
    mask = np.zeros_like(s.solid.to_numpy())
    fill(mask)
    return mask


def _z0(arr):
    """取 z=0 切片, 使 2D(nx,ny,1) 与 3D(nx,ny,nz) 可比。"""
    return arr[:, :, :1]


def test_shared_methods_resolve_to_mixin():
    """4 个方法必须来自 SharedIOMixin (2D/3D 同一函数对象)。"""
    for m in _METHODS:
        f2 = getattr(LBM2DSolver, m)
        f3 = getattr(LBM3DSolver, m)
        assert f2 is f3, f"{m}: 2D/3D resolve to different implementations"
        assert f2 is getattr(SharedIOMixin, m), f"{m}: not owned by SharedIOMixin"


def test_porous_solid_field_parity():
    """set_porous_solid: 两维度对 solid/rhos/exchange 场写入逐位一致。"""
    s2, s3 = _make(2, "poro2d"), _make(3, "poro3d")
    # mask 沿 z 均匀, 保证 2D(nx,ny,1) 与 3D z=0 切片可比
    for s in (s2, s3):
        s.set_porous_solid(_masked(s, _fill_center), porosity=0.4, rhos=500.0,
                           exchange_surface=1000.0, exchange_coef=100.0)

    np.testing.assert_array_equal(s2.solid.to_numpy(), _z0(s3.solid.to_numpy()))
    np.testing.assert_array_equal(s2.rhos.to_numpy(), _z0(s3.rhos.to_numpy()))
    np.testing.assert_array_equal(
        s2.TS.exchangeSurface.to_numpy(), _z0(s3.TS.exchangeSurface.to_numpy()))
    np.testing.assert_array_equal(
        s2.TS.exchangeCoef.to_numpy(), _z0(s3.TS.exchangeCoef.to_numpy()))
    # 语义抽查: solid_frac = 1 - porosity
    assert s3.solid.to_numpy()[2, 2, 0] == pytest.approx(0.6)
    assert s3.rhos.to_numpy()[2, 2, 0] == pytest.approx(500.0)


def test_solid_density_radiation_convection_parity():
    """set_solid_density / set_radiation_surface / apply_surface_convection 一致性。"""
    s2, s3 = _make(2, "rad2d"), _make(3, "rad3d")
    m2, m3 = _masked(s2, _fill_left_wall), _masked(s3, _fill_left_wall)

    s2.set_solid_density(m2, rhos=780.0)
    s3.set_solid_density(m3, rhos=780.0)
    s2.set_radiation_surface(m2, exchange_sv=1000.0, emissivity=0.6)
    s3.set_radiation_surface(m3, exchange_sv=1000.0, emissivity=0.6)
    s2.apply_surface_convection(h_ext=10.0, border_mask=m2, exchange_surface=1000.0)
    s3.apply_surface_convection(h_ext=10.0, border_mask=m3, exchange_surface=1000.0)

    np.testing.assert_array_equal(s2.solid.to_numpy(), _z0(s3.solid.to_numpy()))
    np.testing.assert_array_equal(s2.rhos.to_numpy(), _z0(s3.rhos.to_numpy()))
    np.testing.assert_array_equal(
        s2.TS.radiation_surface.to_numpy(), _z0(s3.TS.radiation_surface.to_numpy()))
    np.testing.assert_array_equal(
        s2.TS.emissivity.to_numpy(), _z0(s3.TS.emissivity.to_numpy()))
    np.testing.assert_array_equal(
        s2.TS.exchangeCoef.to_numpy(), _z0(s3.TS.exchangeCoef.to_numpy()))
    assert s3.TS.emissivity.to_numpy()[0, 2, 0] == pytest.approx(0.6)


def test_check_python_without_inert_specie():
    """chemistry 开启但 inertSpecie 未定义 (合法配置) 时 check_python 不抛。"""
    s = _make(3, "noinert")
    # 直接激活 chemistry 分支而不注册物种 — 复现 pyrolysis 配置的 None 路径
    s.chemistry = True
    s.species = []
    s.inertSpecie = None
    s.check_python()  # must not raise AttributeError
