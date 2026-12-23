"""test_solver_protocol.py — 三求解器协议一致性测试 (审计 R10)。

背景: app.py / runner.py 通过鸭子类型消费 LBM2D/LBM3D/LBM_ax 三种求解器,
历史上靠 hasattr 适配器弥合差异。R10 在 common/_protocols.py 定义了
ScalarFieldAPI / SolidTemperatureAPI / SolverInterface /
RunnableSolverInterface 四个 typing.Protocol, 本测试锁定:

1. 三格式的 TS/TF 标量场均满足 ScalarFieldAPI, 单位换算往返一致;
2. TS.Tambient 在三格式上以统一方式可读写 (退役 app.py 的
   hasattr(lb, "TS_Tambient") 适配器);
3. 三求解器均满足 SolverInterface;
4. RunnableSolverInterface 三格式均满足 — LBM_ax 于 R10 补齐
   log_info / export_snapshot / export_VTK_pyvista / export_checkpoint /
   import_checkpoint / check_python (AxialOutput 表面方法)。
"""

from __future__ import annotations

import pytest

from LBM.common._protocols import (
    RunnableSolverInterface,
    ScalarFieldAPI,
    SolidTemperatureAPI,
    SolverInterface,
)
from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.flow, pytest.mark.regression]


def _solver_kw(name):
    return dict(
        X=0.004, Y=0.004, Z=0.004, dx=0.001, dt=1e-4,
        name=name, isThermal=True, isChemical=False, isPoro=True,
        isRadiation=True,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )


@pytest.fixture(scope="module")
def solvers():
    """All three solver formats, thermal + radiation enabled."""
    lb2d = LBM2DSolver(**_solver_kw("proto2d"))
    lb2d.init_simulation()
    lb3d = LBM3DSolver(**_solver_kw("proto3d"))
    lb3d.init_simulation()
    lbax = LBM2DAxialSolver(
        Lx=0.004, Ly=0.004, nz=4, dx=0.001, dt=1e-4,
        name="protoax", isThermal=True, isRadiation=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    lbax.allocate_scalar_fields()
    return {"LBM2D": lb2d, "LBM3D": lb3d, "LBM_ax": lbax}


@pytest.mark.parametrize("fmt", ["LBM2D", "LBM3D", "LBM_ax"])
def test_scalar_field_api(solvers, fmt):
    """TS/TF conform to ScalarFieldAPI with consistent unit round-trip."""
    lb = solvers[fmt]
    for field in (lb.TS, lb.TF):
        assert isinstance(field, ScalarFieldAPI)
        t_norm = field.get_normalized_value(350.0)
        assert field.get_physical_value(t_norm) == pytest.approx(350.0)


@pytest.mark.parametrize("fmt", ["LBM2D", "LBM3D", "LBM_ax"])
def test_tambient_uniform_access(solvers, fmt):
    """TS.Tambient read/write works identically across formats (R10)."""
    lb = solvers[fmt]
    assert isinstance(lb.TS, SolidTemperatureAPI)
    lb.TS.Tambient[None] = 350.0
    assert float(lb.TS.Tambient[None]) == pytest.approx(350.0)


@pytest.mark.parametrize("fmt", ["LBM2D", "LBM3D", "LBM_ax"])
def test_solver_interface(solvers, fmt):
    lb = solvers[fmt]
    assert isinstance(lb, SolverInterface)
    # spot-check members actually usable through the protocol surface
    assert lb.name.startswith("proto")
    assert lb.dx > 0 and lb.dt > 0
    assert isinstance(lb.specieName, list)


@pytest.mark.parametrize("fmt", ["LBM2D", "LBM3D", "LBM_ax"])
def test_runnable_solver_interface(solvers, fmt):
    """All three formats expose the full run-loop surface ."""
    assert isinstance(solvers[fmt], RunnableSolverInterface)
    lb = solvers[fmt]
    # spot-check protocol members are callable on the instance
    assert isinstance(lb.log_info(), str)
    assert callable(lb.export_snapshot)
    assert callable(lb.export_VTK_pyvista)
    assert callable(lb.export_checkpoint)
    assert callable(lb.import_checkpoint)
    assert callable(lb.check_python)
