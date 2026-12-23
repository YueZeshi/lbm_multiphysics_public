"""3D VTK 导出必须自己建目录（R13 三格式同角色同算术 / R16 响亮失败的对立面）。

现状（2026-11-15 实测）：`LBM2D` 的两个 VTK 导出入口都先 `os.makedirs(self.exportPath,
exist_ok=True)`，`LBM3D` 的两个入口都没有——配置文件把 `outputControl.vtk.path` 指到一个**尚不
存在**的树下时，求解器跑完第 0 步才在 pyvista 里抛

    FileNotFoundError: Parent directory does not exist: ...\\vtk_879

而 checkpoint 写出（同一文件 `_io_output.py`）是建目录的。本门两条腿：
① 源码普查（三格式都建目录）；② 功能腿（指向嵌套新目录，导出后帧与 pvd 都在）。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("taichi")

REPO = Path(__file__).resolve().parents[2]
MK = "os.makedirs(self.exportPath, exist_ok=True)"


def _census(path: Path) -> int:
    return path.read_text(encoding="utf-8").count(MK)


def test_every_format_creates_its_vtk_directory():
    """三格式同角色：2D 两条导出腿 + 3D 两条导出腿都要建目录（ax 走共享 mixin）。"""
    c2 = _census(REPO / "src/LBM/LBM2D/_io_output.py")
    c3 = _census(REPO / "src/LBM/LBM3D/_io_output.py")
    assert c2 >= 2, f"LBM2D 的两条导出腿应各有一次 mkdir，实际 {c2}"
    assert c3 >= 2, (
        f"LBM3D 的两条导出腿（pyevtk/pyvista）都应先建目录，实际 {c3}；"
        "缺了它，指到新树的配置会在第 0 步抛 pyvista FileNotFoundError"
    )


@pytest.fixture()
def tiny_solver():
    from LBM.LBM3D import LBM3DSolver

    s = LBM3DSolver(X=0.008, Y=0.008, Z=0.008, dx=0.001, dt=1e-4, isThermal=True)
    s.visco[None] = 0.01
    s.init_simulation()
    s.rho.fill(1.0)
    s.TF.S.fill(0.01)
    s.TS.S.fill(0.01)
    return s


def test_export_into_a_brand_new_tree(tiny_solver, tmp_path):
    """功能腿：`exportPath` 是两层都不存在的新目录 ⇒ 导出后帧与 pvd 都要在。"""
    pytest.importorskip("pyvista")
    target = tmp_path / "fresh" / "vtk_879"
    assert not target.exists(), "腿必须从「目录不存在」起步，否则测不到那条缺陷"

    tiny_solver.set_vtk_path(str(target))
    tiny_solver.export_VTK_pyvista()

    frame = target / f"{tiny_solver.name}_0.vts"
    assert frame.exists(), "帧没写出来：导出入口没有建目录"
    assert (target / f"{tiny_solver.name}.pvd").exists(), "pvd 没写出来"
    assert os.path.getsize(frame) > 0, "帧是空文件"
