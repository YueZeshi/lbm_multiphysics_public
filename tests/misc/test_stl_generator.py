"""test_stl_generator.py — StlGenerator 单元测试。"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

pv = pytest.importorskip("pyvista", reason="pyvista 未安装")
from LBM.GEO.STL import StlGenerator


def test_stl_generator_importable():
    from LBM.GEO.STL import StlGenerator

    assert StlGenerator is not None


def test_stl_generator_init():
    logger = logging.getLogger("test_stl")
    gen = StlGenerator(logger)
    assert gen is not None


def test_create_cone_and_read(tmp_path):
    """测试锥体 STL 生成与读取。"""
    logger = logging.getLogger("test_cone")
    gen = StlGenerator(logger)
    stl_path = gen.create_cone()
    assert Path(stl_path).exists(), "STL 文件未生成"

    mesh = pv.read(str(stl_path))
    assert mesh.n_points > 0
    assert mesh.n_cells > 0
    assert mesh.volume > 0
    assert mesh.area > 0

    bounds = mesh.bounds
    assert bounds[1] > bounds[0]
    assert bounds[3] > bounds[2]
    assert bounds[5] > bounds[4]


def test_invalid_path():
    """无效路径应抛出异常。"""
    logger = logging.getLogger("test_invalid")
    gen = StlGenerator(logger)
    with pytest.raises(Exception):
        gen.create_cone("/invalid/path/cone.stl")
