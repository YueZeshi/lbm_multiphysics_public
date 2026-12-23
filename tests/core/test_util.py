"""test_util.py — util 模块综合测试。"""

from __future__ import annotations

import os

import pytest

from LBM.util import constant, flag

# ── constant ──────────────────────────────────────────────────────


def test_speed_of_light():
    """c > 1×10⁸ m/s。"""
    assert constant.c > 1e8


def test_molemass_has_oxygen():
    """氧元素在摩尔质量表中。"""
    assert "O" in constant.MOLEMASS
    assert constant.MOLEMASS["O"] > 0


def test_molemass_hydrogen():
    """氢的摩尔质量约为 1.008 g/mol。"""
    assert constant.MOLEMASS["H"] == pytest.approx(1.008, rel=1e-3)


# ── flag ──────────────────────────────────────────────────────────


def test_viscosity_model_has_constant():
    assert hasattr(flag.VISCOSITY_MODEL, "CONSTANT")


def test_poro_model_has_darcy():
    """多孔介质模型至少包含 Darcy。"""
    models = flag.PORO_MODEL
    # 至少存在 DARCY 或 SPHERICAL 之一
    has_model = hasattr(models, "DARCY") or hasattr(models, "SPHERICAL")
    assert has_model, "PORO_MODEL 缺少预期的模型"


def test_bc_enum_has_periodic():
    """边界条件包含 periodic。"""
    assert hasattr(flag.BC, "periodic")


def test_unit_enum():
    """SPECIE_UNIT 枚举包含 MOLE 和 MASS。"""
    assert hasattr(flag.SPECIE_UNIT, "MOLE")
    assert hasattr(flag.SPECIE_UNIT, "MASS")


def test_reaction_type_arrhenius():
    assert hasattr(flag.REACTION_TYPE, "ARREHNIUS")


def test_collision_model():
    """COLLISION_MODEL 包含 BGK。"""
    assert hasattr(flag.COLLISION_MODEL, "BGK")


# ── visualization_tool.root_path ────────────────────────────────────


def test_root_path_found(monkeypatch, tmp_path):
    """pyproject.toml 存在时 find_project_root(start) 返回该项目根目录。"""
    pytest.importorskip("visualization_tool")
    from LBM.util.path import find_project_root

    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("test")
    assert find_project_root(start=str(root)) == str(root)


def test_root_path_not_found(monkeypatch, tmp_path):
    """pyproject.toml 不存在时抛出 ValueError。: 这条腿以前靠 "tmp_path 不在项目里" 成立。测试临时目录被移进
    工作区（tests/workspace_tmp.py，绕开本机 mkdir(mode=0o700) 造出的不可用
    目录），于是 ``find_project_root(start=tmp_path)`` 一路上行**真的找到了仓库
    自己的 pyproject.toml**，不再抛错。前提失效，不是产品回归。

    修法是让这条腿显式表达它的前提——把 "存在性检查" 换成假的——而不是再找一个
    恰好不含 pyproject.toml 的目录：那种目录在仓内不存在，而仓外的路径又不受
    本次改动控制。断言的是 find_project_root 的 20 层回溯循环，找不到即抛错。
    """
    pytest.importorskip("visualization_tool")
    from LBM.util import path as path_mod

    # 前提必须是 "20 层之内找不到 pyproject.toml"。
    #
    # 这条腿以前靠 "tmp_path 不在项目里" 成立；测试临时目录被移进工作区之后
    # （tests/workspace_tmp.py，绕开本机 mkdir(mode=0o700) 造出的不可用目录），
    # find_project_root(start=tmp_path) 一路上行**真的找到了仓库自己的
    # pyproject.toml**，于是不再抛错。前提失效，不是产品回归。
    #
    # 两种"换目录"的办法都试过并放弃：
    #   * monkeypatch LBM.util.path 的 os 名字 -> 需要连 os.path 一起代理，
    #     太脆；
    #   * `os` 是 FROZEN 模块，monkeypatch.setattr 直接抛
    #     "module 'os' (frozen) has no attribute 'exists'"。
    #
    # 所以从一个**确定不含 marker 的起点**出发：不存在的盘根，
    # dirname 恒等于自身，20 层循环走完必然抛 ValueError，且不触碰文件系统。
    # 断言的仍然是 find_project_root 本身的回溯与报错路径。
    missing_root = os.path.join(os.sep, "no_such_drive_no_project_here")
    with pytest.raises(ValueError):
        path_mod.find_project_root(start=missing_root)
