"""AX 导出几何的轴位置门（）。

`LBM_ax.__init__` 的 "Grid and BC Conventions" 明文钉住一个**有意的不对称**：

* **r 是格心**：`r_i = (i + 0.5)·dx`，**对称轴 = 0 号行的左面** ⇒ 第一个格心在 `dx/2`，**不是 0**；
* **z 没有 z_field**：`j` 是普通索引、间距 `dx` ⇒ `z_j = j·dx`。

两条导出路径（pyvista `.vts` 与 legacy `STRUCTURED_POINTS`）原来都在**宿主侧**用
`arange(nr)*dx` 重造径向轴 ⇒ 把第一个**格**画在 `r = 0` ⇒ 轴穿过 0 号格中心、每个径向量偏半格
（用户报告的"中心轴位置有点问题"）。修法 = 导出几何**只从求解器自己的 `r_field`（核内算的太极场）
取**，不在宿主侧重算 ⇒ 两处不可能再漂移。

三条腿：r 必须等于 `r_field` 且首值为 `dx/2`（**有齿**：与旧写法必须处处差 `dx/2`）；
legacy VTK 的 `ORIGIN` 必须是 `dx/2 0 0`；z 必须仍是 `j·dx`（防止"顺手把 z 也平移"）。
"""
import os

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 12, 8
DX = 1.0


def _solver(dx=DX):
    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=dx, dt=1.0,
        isThermal=False, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    s.set_specie("wood", True, 18.0, is_solid=True)
    s.set_specie("N2", False, 28.0)
    s.set_inert_specie("N2")
    for f in range(4):
        s.set_specie_BC("N2", f, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.sp_FIX_S[0].fill(1.0)
    s.sp_S[0].fill(1.0)
    s.init_simulation()
    return s


def test_export_radius_is_cell_centred_not_node_centred():
    """The exported radius must BE `r_field`, and the old `arange*dx` form must be wrong."""
    s = _solver()
    r, z = s._ax_export_coords()
    r_field = np.asarray(s.r_field.to_numpy(), dtype=np.float64)

    assert np.array_equal(r, r_field), "the export radius drifted from the solver's r_field"
    assert r[0] == pytest.approx(DX / 2.0), (
        "the first exported cell centre is not at dx/2 -- the axis of symmetry is the LEFT FACE "
        "of row 0, so putting a cell centre at r = 0 draws the axis half a cell too far out"
    )
    assert r[0] != 0.0, "the radial axis collapsed onto row 0's centre (node-centred export)"
    assert np.allclose(np.diff(r), DX), "the radial spacing is not dx"

    # TEETH: the historical form must differ from the fixed one EVERYWHERE by exactly dx/2 --
    # otherwise this leg would pass on a tree that never had the defect.
    old = np.arange(s.nr) * DX
    assert np.allclose(r - old, DX / 2.0), (
        "the fixed radius does not differ from the old node-centred form by half a cell -- the "
        "leg has no teeth against the defect it exists for"
    )


def test_legacy_vtk_origin_is_half_a_cell(tmp_path):
    """The ASCII path expresses the cell-centred axis through ORIGIN dx/2 (z stays at 0)."""
    s = _solver()
    s.exportPath = str(tmp_path)
    s._write_vtk("probe")
    path = os.path.join(str(tmp_path), "probe.vtk")
    assert os.path.isfile(path), "the legacy writer produced no file -- the leg would be vacuous"
    text = open(path, encoding="utf-8", errors="replace").read()
    assert "ORIGIN 0.5 0 0" in text, (
        "the legacy VTK ORIGIN is not dx/2 on the radial axis (dx = 1 here) -- r is cell-centred"
    )
    assert "ORIGIN 0 0 0" not in text, "the node-centred ORIGIN survived"


def test_z_axis_stays_a_plain_index():
    """z has no field and must NOT be shifted: `z_j = j*dx` starting at 0."""
    s = _solver()
    _, z = s._ax_export_coords()
    assert z[0] == 0.0, "z was shifted -- only the radial axis is cell-centred"
    assert np.allclose(np.diff(z), DX), "the axial spacing is not dx"
