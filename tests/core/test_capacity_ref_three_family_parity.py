"""``_p_capacity_ref`` 的三家族声明齐备性，以及它在 2D 上的实际语义。

缺陷现场（`origin/release/v0.2.0-paper-clean` 的 ``036f1869``）：
``common/_thermal_base.volumetric_heat_capacity_solid`` 经 ``ti.static`` 读
``ts.LBM._p_capacity_ref``，但当时只有 LBM3D 与 LBM_ax 声明过它 —— 任何走到该函数的
**2D** 算例在编译期就以 ``AttributeError`` 退出而不是仿真。它之所以能长期静默，是因为
仓库里**没有任何 2D 用例触到这条路径**（哪怕是被动冒烟也碰不到），而 vigilance 的通常
承担者——不适用时对着的 3D/ax ——恰恰都有声明。本文件把这颗缺失的图钉钉回去：

* 声明普查：三个家族的 ``_core.py`` 必须各自恰好声明一次默认值 ``False``（多了会变死角，
  少了会重演上述 AttributeError）；
* 站点普查：写入点只允许 config loader（唯一的合法赋予处）与三个家族的默认值声明，
  读取点只允许共享热量基类；
* 编译路径：真的在 2D 上编译一次 ``volumetric_heat_capacity_solid``，并让两套读物给出
  可区分的数值（rhos=1000 / rhos_ref=500 ⇒ 1e6 / 5e5），以证明两个 ``ti.static``
  分支都活着，而不是「谁都不过也是绿的」。

Role:
    Gate keeping the ``capacityReference`` switch declared on every solver family and
    semantically alive in 2D.
Callers:
    ``pytest`` (fast lane). Related: ``tests/axisym/test_ax_capacity_sites.py`` (the
    same switch's no-op census on the ax side), ``src/LBM/common/_thermal_base.py``.
"""

import re
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from LBM.common._thermal_base import volumetric_heat_capacity_solid
from LBM.LBM2D import LBM2DSolver

pytestmark = [pytest.mark.flow, pytest.mark.regression]

SRC = Path(__file__).resolve().parents[2] / "src"

#: 三个求解器家族各自的 core 模块（相对 ``src/LBM``）。
FAMILY_CORES = ("LBM2D/_core.py", "LBM3D/_core.py", "LBM_ax/_core.py")

_DECL_RE = re.compile(r"self\._p_capacity_ref\s*=\s*False\b")
_WRITE_RE = re.compile(r"\._p_capacity_ref\s*=")
_READ_RE = re.compile(r"\._p_capacity_ref(?!\s*=)")

RHOS = 1000.0
RHOS_REF = 500.0


def _count_in(rel_path: str, pattern) -> int:
    text = (SRC / "LBM" / rel_path).read_text(encoding="utf-8")
    return len(pattern.findall(text))


def _build_solver(name: str, cap_ref, seed_ref: bool):
    """极小 2D 热求解器。

    ``cap_ref=None`` = **不动开关**，让它落到家族自己声明的默认值 —— 这正是缺陷那年的
    现场（编译期 AttributeError）。其余情况才显式赋值，模拟 loader 的赋予。
    ``seed_ref=True`` 才填充 ``rhos_ref``（模拟多孔播种 ``set_porous_solid``）。
    """
    s = LBM2DSolver(
        X=0.05,
        Y=0.05,
        Z=0.001,
        dx=0.01,
        dt=0.001,
        name=name,
        isThermal=True,
    )
    s.init_simulation()
    s.init_kernel()
    if cap_ref is not None:
        s._p_capacity_ref = cap_ref
    s.rhos.from_numpy(np.full(tuple(s.rhos.shape), RHOS))
    if seed_ref:
        s.rhos_ref.from_numpy(np.full(tuple(s.rhos_ref.shape), RHOS_REF))
    return s


def _compile_probe():
    """编一次就用一次的内核。

    ``ti.static`` 是在**编译时**把 flag 烤进内核的，而 Taichi 会按实参复用已常驻的
    特化版本 —— 所以每个被测口径都用一只新的内核，避免跨 test 拿到对方的编译结果。
    """

    @ti.kernel
    def probe(ts: ti.template(), out: ti.template()):
        idx = ti.Vector([0, 0, 0])
        out[None] = volumetric_heat_capacity_solid(ts, idx)

    return probe


def _capacity(s) -> float:
    out = ti.field(float, shape=())
    _compile_probe()(s.TS, out)
    return float(out[None])


def test_every_family_declares_the_default_false():
    """三个家族都必须各自声明一次默认值，缺一个就重演 2D 的 AttributeError。"""
    bad = {rel: _count_in(rel, _DECL_RE) for rel in FAMILY_CORES}
    bad = {rel: n for rel, n in bad.items() if n != 1}
    assert not bad, (
        "_p_capacity_ref 的默认值声明数不是 1（dict=实际计数）："
        f"{bad}。common/_thermal_base.py 经 ti.static 读该属性，"
        "任何未声明的家族上一走到 volumetric_heat_capacity_solid 就是编译期 "
        "AttributeError —— 2026-10-31 的 origin/release/v0.2.0-paper-clean "
        "就是在补 LBM2D 缺的那一行。"
    )


def test_write_read_sites_are_exactly_the_known_ones():
    """写入点只有 loader 与三个家族的声明，读取点只有共享热量基类。"""
    writes = {}
    reads = {}
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        w = len(_WRITE_RE.findall(text))
        r = len(_READ_RE.findall(text))
        rel = path.relative_to(SRC).as_posix()
        if w:
            writes[rel] = w
        if r:
            reads[rel] = r

    expected_writes = {
        "LBM/config/_config_loader.py": 1,  # 唯一合法的赋予处（capacityReference: true）
        "LBM/LBM2D/_core.py": 1,
        "LBM/LBM3D/_core.py": 1,
        "LBM/LBM_ax/_core.py": 1,
    }
    assert writes == expected_writes, (
        f"_p_capacity_ref 的写入点变了：{writes} != {expected_writes}。"
        "家族外的任何赋值都会绕过 loader 的校验。"
    )
    assert reads == {"LBM/common/_thermal_base.py": 1}, (
        f"_p_capacity_ref 的读取点变了：{reads}。读点散开意味着同一个开关被多处语义化。"
    )


def test_2d_default_reads_the_instantaneous_mass():
    """默认口径：2D 上确实编译通过，且除以**瞬时**固相质量 rhos。"""
    s = _build_solver("cap_ref_default", cap_ref=None, seed_ref=True)
    assert s._p_capacity_ref is False
    assert _capacity(s) == pytest.approx(s.TS.cm * RHOS, rel=1e-9)


def test_2d_reference_flag_reads_the_frozen_mass():
    """开关键后：同一处换读冻结的 rhos_ref —— 证明两个分支在 2D 上都活着。"""
    s = _build_solver("cap_ref_true", cap_ref=True, seed_ref=True)
    assert _capacity(s) == pytest.approx(s.TS.cm * RHOS_REF, rel=1e-9)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "已知缺口：2D/3D 无条件建有 rhos_ref 字段（见对应 _core.py），只在 "
        "common/_shared_io.py::set_porous_solid 里播种。config loader 里那句"
        "「2D/3D have no rhos_ref」的 hasattr 拦截因此永远不触发 —— 在非多孔 2D 算例"
        "上开 capacityReference: true 不会报错，而是拿全零的 rhos_ref 去除，容量塌到 "
        "cm*tol（tol=1e-8，本腿实测 1e-5 而不是 1e6）。退役条件：要么把拦截改成准确的"
        "判据（看品种/是否播种），要么在有 rhos 的地方无条件同步播种 rhos_ref。"
        "修好后本条 XPASS -> 红，强制同步这里的说明。"
    ),
)
def test_reference_flag_without_seeding_does_not_silently_collapse():
    """未播种 rhos_ref 时开关键：不得静默退化，应当报错或读到有效参考质量。"""
    s = _build_solver("cap_ref_unseeded", cap_ref=True, seed_ref=False)
    assert _capacity(s) == pytest.approx(s.TS.cm * RHOS, rel=1e-6), (
        f"未播种 rhos_ref 时容量 = {_capacity(s)}，只有 cm*tol 量级"
        f"（期望 cm*rhos = {s.TS.cm * RHOS}）"
    )
