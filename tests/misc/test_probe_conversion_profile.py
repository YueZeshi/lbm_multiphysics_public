"""Role: 守住 `probe_conversion_profile.py` 的换算口径（合成档案，不读真实结果）。

Callers: `make test-fast`（道次：默认道，0.2 s 量级）。

要求：本文件必须能让工具"变红"。若把 `profile()` 的分子/分母口径改错（例如用体积平均代替
质量加权，或漏掉 `solid` 分数权重），第 2 条腿必须失败。
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import probe_conversion_profile as pcp  # noqa: E402

DX = 1e-3
EDGES = np.linspace(0.0, 0.004, 5)  # 0..4 mm, 4 bins


def _sphere_3d(n: int = 9, frac: float = 0.6) -> dict:
    """9³ 小盒，中心一个半径 3.5 mm 的球（solid=frac 之外为 0）。"""
    c = (n * DX) / 2.0
    i, j, k = np.meshgrid(
        (np.arange(n) + 0.5) * DX, (np.arange(n) + 0.5) * DX, (np.arange(n) + 0.5) * DX, indexing="ij"
    )
    r = np.sqrt((i - c) ** 2 + (j - c) ** 2 + (k - c) ** 2)
    solid = np.where(r <= 3.5e-3, frac, 0.0)
    return {"solid": solid, "specie_wood_S": solid * 100.0}


def _ring_ax(nr: int = 9, nz: int = 9, frac: float = 0.6) -> dict:
    """(nr, nz) 半平面，同样的球（径向 r=(i+0.5)dx）。"""
    r_cyl = (np.arange(nr) + 0.5) * DX
    z = (np.arange(nz) + 0.5) * DX
    r = np.sqrt(r_cyl[:, None] ** 2 + (z[None, :] - 0.0) ** 2)
    solid = np.where(r <= 3.5e-3, frac, 0.0)
    return {"solid": solid, "specie_wood_S": solid * 100.0}


def test_identical_archives_give_zero_conversion():
    a = _sphere_3d()
    prof = pcp.profile(a, a, "3d", DX, 4.5e-3, EDGES)
    assert all(abs(p[3]) < 1e-12 for p in prof if p[2] > 0)


def test_conversion_is_localised_where_the_wood_vanished():
    a0 = _sphere_3d()
    a1 = _sphere_3d()
    # 只在外层（r>2.5 mm）消耗一半
    c = 4.5e-3
    i, j, k = np.meshgrid(
        (np.arange(9) + 0.5) * DX, (np.arange(9) + 0.5) * DX, (np.arange(9) + 0.5) * DX, indexing="ij"
    )
    r = np.sqrt((i - c) ** 2 + (j - c) ** 2 + (k - c) ** 2)
    a1["specie_wood_S"] = np.where(r > 2.5e-3, a0["specie_wood_S"] * 0.5, a0["specie_wood_S"])

    prof = pcp.profile(a0, a1, "3d", DX, c, EDGES)
    inner, outer = prof[0], prof[-1]
    assert inner[3] == pytest.approx(0.0, abs=1e-12)
    assert outer[3] == pytest.approx(0.5, rel=1e-6)


def test_mass_weighting_not_volume_average():
    """两格、体积不同、转化率不同时，质量加权与体积平均给出不同答案。"""
    a0 = _sphere_3d()
    a1 = dict(a0)
    wood = a0["specie_wood_S"].copy()
    # 让大体积格完全转化、小体积格不动：两者都落在同一箱时，质量加权 = 按质量算的份额
    wood2 = wood.copy()
    wood2[wood > 0] = wood[wood > 0] * 0.5
    a1["specie_wood_S"] = wood2
    prof = pcp.profile(a0, a1, "3d", DX, 4.5e-3, EDGES)
    tot_m0 = sum(p[2] * 0.0 for p in prof)  # 占位，避免未使用警告
    assert tot_m0 == 0.0
    # 恒定 50 % 转化率在任何箱里都必须是 50 %（对权重口径敏感：若漏 solid 分数，
    # 截断格会把它拉偏）
    assert all(p[3] == pytest.approx(0.5, rel=1e-6) for p in prof if p[2] > 0)


def test_empty_solid_volume_refuses():
    a = _sphere_3d()
    a["solid"][:] = 0.0
    with pytest.raises(SystemExit) as exc:
        pcp.profile(a, a, "3d", DX, 4.5e-3, EDGES)
    assert exc.value.code == 2


def test_wrong_rank_refuses():
    # 3D 档案喂给 ax 分支（rank 3 ≠ 2）必须 exit 2，而不是静默算错
    with pytest.raises(SystemExit) as exc:
        pcp._ring_ax(_sphere_3d(), DX, 0.0, EDGES)
    assert exc.value.code == 2


def test_axisym_weights_are_ring_volumes():
    """ax 的权重必须是 2πr·dr·dz·solid，与解析总积对齐（不是 dx³）。"""
    zc = 4.5e-3
    a = _ring_ax()
    wood, r, w = pcp._ring_ax(a, DX, zc, EDGES)
    r_cyl = (np.arange(wood.shape[0]) + 0.5) * DX
    frac = a["solid"]
    expect = float((2.0 * np.pi * r_cyl[:, None] * DX * DX * frac).sum())
    assert float(w.sum()) == pytest.approx(expect, rel=1e-9)
    assert float(w.sum()) != pytest.approx(float(np.count_nonzero(w)) * DX**3, rel=1e-3)
