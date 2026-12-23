"""test_aa_single_buffer_memory.py — AA 单分布函数内存契约。

AA 的全部价值在内存减半：流场与标量场都只允许**单**分布函数缓冲
（f/g_comp + 稠密镜像），F/F_comp 与 G/G_comp 仅 AB 分配（_core.py
流场注册表与 _scalarField.py 标量构造均按 streaming_model 条件化）。

本契约钉住三件事：
  1. 结构：AA/ET/SLBM 不存在 F/F_comp（SLBM 连 f_comp 都没有）；
     标量侧 AA 无 G/G_comp。
  2. 字节：AA 的分布函数存储恰好是 AB 的一半（任意模块组合下恒等——
     流场 18 vs 36 槽/格，每个非 fix 标量场 10 vs 20 槽/格）。
  3. ET 的条带快照与 SLBM 的 u_slbm 按需存在。

背景： MRT-Guo/AA 对齐工作后用户要求"确保 AA 的内存一直
保持单分布函数"——本契约防止未来修复无意中把 AA 推回双缓冲。
"""

from __future__ import annotations

import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

NX, NY = 16, 12


def _make(sm, thermal=False):
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(
        X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name=f"mem_{sm.name}_{thermal}",
        isThermal=thermal, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=sm, collision_model=COLLISION_MODEL.BGK,
    )
    s._allocate_fields()
    return s


def _soa_slots(fields) -> int:
    """D2Q9 SOA 族槽位/格：每个方向场每格 1 个 float。"""
    return len(fields)


def _dist_slots_flow(s) -> int:
    """流场分布函数槽位/格：SOA 族 + 稠密 AOS 镜像；SLBM 无分布 → 0。"""
    if not hasattr(s, "f_comp"):
        return 0
    slots = _soa_slots(s.f_comp) + 9  # f_comp + f(Vector9)
    if hasattr(s, "F_comp"):
        slots += _soa_slots(s.F_comp) + 9
    return slots


def _dist_slots_scalar(s) -> int:
    """每个非 fix 标量场的槽位/格（TF+TS 均计入）。"""
    per = 10  # g(Vector5) + g_comp(5)
    total = 0
    for name in ("TF", "TS"):
        sp = getattr(s, name, None)
        if sp is None or sp.fix:
            continue
        total += per
        if hasattr(sp, "G_comp"):
            total += per
    return total


def test_ab_is_dual_buffer_reference():
    """AB 是双缓冲参照：f+F 全套存在。"""
    s = _make(STREAMING_MODEL.AB)
    assert hasattr(s, "f_comp") and hasattr(s, "F_comp")
    assert hasattr(s, "f") and hasattr(s, "F")
    assert _dist_slots_flow(s) == 36


def test_aa_has_no_second_distribution_ever():
    """AA 单分布：任何路径都不得出现 F/F_comp。"""
    s = _make(STREAMING_MODEL.AA)
    assert not hasattr(s, "F"), "AA 分配了稠密 F 镜像（双缓冲回归）"
    assert not hasattr(s, "F_comp"), "AA 分配了 F_comp（双缓冲回归）"
    assert _dist_slots_flow(s) == 18


def test_aa_memory_is_exactly_half_of_ab():
    """字节级：流场-only 与 flow+thermal 两种组合下 AA/AB == 0.5 精确。"""
    ab_flow = _make(STREAMING_MODEL.AB)
    aa_flow = _make(STREAMING_MODEL.AA)
    assert _dist_slots_flow(aa_flow) * 2 == _dist_slots_flow(ab_flow)

    ab_th = _make(STREAMING_MODEL.AB, thermal=True)
    aa_th = _make(STREAMING_MODEL.AA, thermal=True)
    ab_total = _dist_slots_flow(ab_th) + _dist_slots_scalar(ab_th)
    aa_total = _dist_slots_flow(aa_th) + _dist_slots_scalar(aa_th)
    assert aa_total * 2 == ab_total, (aa_total, ab_total)
    # 标量侧 AA 也不得有 G/G_comp
    for name in ("TF", "TS"):
        assert not hasattr(getattr(aa_th, name), "G_comp"), (
            f"AA 标量 {name} 分配了 G_comp（双缓冲回归）"
        )


def test_et_single_buffer_with_strips():
    """ET 单分布（同 AA）+ 4 条 start-of-half 条带。"""
    s = _make(STREAMING_MODEL.ET)
    assert not hasattr(s, "F_comp")
    assert _dist_slots_flow(s) == 18
    for strip in ("_et_strip_x0", "_et_strip_x1", "_et_strip_y0", "_et_strip_y1"):
        assert hasattr(s, strip), f"ET 缺少条带快照 {strip}"


def test_slbm_has_no_distribution_at_all():
    """SLBM 无任何分布函数：只有速度级 u_slbm。"""
    s = _make(STREAMING_MODEL.SLBM)
    assert not hasattr(s, "f_comp") and not hasattr(s, "F_comp")
    assert hasattr(s, "u_slbm")
    assert _dist_slots_flow(s) == 0
