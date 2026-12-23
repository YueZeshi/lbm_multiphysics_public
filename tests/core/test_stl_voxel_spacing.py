"""STL 体素化分辨率必须钉在 dx 上，而不是几何自身的厚度。

回归背景（2026-11-01）：`voxel_stl` 早先调用 `pv.DataSetFilters.voxelize(mesh)`
不带 spacing。pyvista>=0.46 在缺省时用「输入网格单元长度的 10 分位数」估体素
尺寸，于是**同一个 box 几何只改厚度就会炸**：

    厚度 1 mm  -> 体素 1.00 mm（恰好=dx，掩膜正确）
    厚度 24 mm -> 体素 11.22 mm（4x13 的稀疏体素）

在 0.5 mm 网格上采样后，24 mm 那个掩膜塌成几块平板：z=200..235 mm 整段没有
壁面、锥喉口被判成实心。这正是「把锥外环隙填成固相」看起来完全坏掉的原因。
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from LBM.GEO.STL import StlGenerator, StlReader

DX = 5e-4           # 0.5 mm
DOM = 0.040         # 40 mm 立方域


@pytest.fixture(scope="module")
def unit_box():
    return StlGenerator(logging.getLogger("voxel-spacing-test")).create_box()


def _occupy(unit_box, scale):
    reader = StlReader(DOM, DOM, DOM, DX, 3, logging.getLogger("voxel-spacing"))
    occ, _surface, _dist = reader.voxel_stl(
        unit_box, scale=list(scale), translate=[DOM / 2] * 3
    )
    return np.asarray(occ)


def test_thick_box_keeps_dx_resolution(unit_box):
    """24 mm 厚的盒子必须按 24/0.5 = 48 层体素分辨，而不是被压成 2 层。"""
    sx, sy, sz = 0.032, 0.024, 0.024
    occ = _occupy(unit_box, (sx, sy, sz))

    # 每个方向上有多少个「非空切片」——直接量体素尺寸，与体积总和无关
    layers = [int(np.count_nonzero((occ > 0).any(axis=tuple(a for a in (0, 1, 2) if a != ax)))
                  ) for ax in (0, 1, 2)]
    expect = [sx / DX, sy / DX, sz / DX]
    for got, want, name in zip(layers, expect, "xyz"):
        assert got == pytest.approx(want, rel=0.10), (
            f"{name} 方向只分到 {got} 层体素，期望 ~{want:.0f} 层（体素尺寸没钉在 dx）"
        )

    # 体积也要对得上：24 mm 厚盒子在旧行为下只剩个位数的体素
    target = sx * sy * sz / DX**3
    assert occ.sum() == pytest.approx(target, rel=0.20)


def test_thin_and_thick_plates_agree_on_the_same_voxel_size(unit_box):
    """只改厚度，体素尺寸不能变 —— 这是缺省 spacing 的直接指纹。"""
    thin = _occupy(unit_box, (0.032, 0.001, 0.024))
    thick = _occupy(unit_box, (0.032, 0.024, 0.024))
    for occ, thickness in ((thin, 0.001), (thick, 0.024)):
        got = int(np.count_nonzero((occ > 0).any(axis=(0, 2))))
        assert got == pytest.approx(thickness / DX, rel=0.20), (
            f"厚度 {thickness * 1e3:.0f} mm 的板分到 {got} 层，期望 ~{thickness / DX:.0f}"
        )
