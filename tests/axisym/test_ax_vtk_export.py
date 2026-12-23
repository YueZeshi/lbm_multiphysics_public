"""LBM_ax 全字段 `.vts` 导出（console 适配，）。

历史行为：LBM_ax 的 export_VTK_pyvista 走 legacy ASCII `.vtk`（只有 rho +
velocity），而 console 帧发现只认 `*.vt[ris]` 且字段目录需要 Tf/Ts/物种——
轴对称算例在控制台的可视化因此完全不可见。修复后 ax 与 LBM2D/LBM3D 同走
pyvista StructuredGrid 管线（SharedIOMixin.get_data_pyvista），帧维度
`(nr, nz, 1)` 与 2D 帧 `(nx, ny, 1)` 同构（VTK X=径向、Y=轴向）。
"""

from __future__ import annotations

import os

import numpy as np
import pytest

taichi = pytest.importorskip("taichi")

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402


@pytest.fixture()
def thermal_solver(tmp_path):
    s = LBM2DAxialSolver(
        Lx=8.0, Ly=6.0, nz=6, dx=1.0, dt=1.0,
        isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.set_viscosity(0.02)
    s.set_specie("N2", False, 28.0)
    s.set_specie("wood", True, 100.0)
    s.set_inert_specie("N2")
    s.set_specie_diff("N2", 0.04)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs([BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall])
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    # 温度初值必须在 init_simulation 之前经代理写入（AGENTS 铁律）
    s.TF.S.fill(s.TF.get_normalized_value(700.0))
    s.TS.S.fill(s.TS.get_normalized_value(650.0))
    s.init_specie("N2", 1.0)
    s.init_specie("wood", 0.8)
    s.init_simulation()
    s.exportPath = str(tmp_path)
    return s


def test_export_vts_full_fields(thermal_solver, tmp_path):
    pv = pytest.importorskip("pyvista")
    s = thermal_solver
    s.export_VTK_pyvista()

    frame = tmp_path / f"{s.name}_0.vts"
    pvd = tmp_path / f"{s.name}.pvd"
    assert frame.exists(), "frame not written"
    assert pvd.exists(), "pvd not written"

    grid = pv.read(str(frame))
    # (nr, nz, 1) — 与 2D 帧 (nx, ny, 1) 同构，console 零特判
    assert tuple(grid.dimensions) == (s.nr, s.nz, 1)

    keys = set(grid.point_data.keys())
    for required in ("rho", "velocity", "solid", "Tf", "Ts", "dTf", "dTs", "N2", "wood(S)"):
        assert required in keys, f"missing point data {required!r} in {sorted(keys)}"

    n = s.nr * s.nz
    for name in ("rho", "Tf", "Ts", "solid"):
        assert grid.point_data[name].size == n
    assert grid.point_data["velocity"].shape == (n, 3)
    # Tf 已换算回物理单位（K）
    assert np.allclose(grid.point_data["Tf"], 700.0, atol=1e-3)
    assert np.allclose(grid.point_data["Ts"], 650.0, atol=1e-3)


def test_export_pvd_registers_time(thermal_solver, tmp_path):
    s = thermal_solver
    s.tLattice = 5
    s.export_VTK_pyvista()
    pvd = tmp_path / f"{s.name}.pvd"
    text = pvd.read_text(encoding="utf-8")
    assert f"{s.name}_5.vts" in text
    assert os.path.exists(tmp_path / f"{s.name}_5.vts")
