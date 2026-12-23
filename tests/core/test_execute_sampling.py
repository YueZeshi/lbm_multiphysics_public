"""test_execute_sampling.py — execute_sampling R12 分解行为锁定测试。

背景: app.py `execute_sampling` (CC=43) 被拆为按类型分派的助手
(_execute_sampler / _sample_global_integral / _sample_point_value /
_sample_face_flux / _sample_source_integral 等)。本测试用假求解器与
numpy 场锁定各分支数值语义 (含 outlet/inlet 手动积分的符号约定、
kernel 路径参数、间隔/去重门控), 防止后续回归。
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.app import (
    _face_flux_manual,
    _face_flux_scale,
    _face_index,
    _parse_flux_face,
    _sample_global_integral,
    _sampling_cell_vol,
    _sampling_setup_inlet_flux,
    _sampling_setup_outlet_flux,
    _sampling_write_header,
    execute_sampling,
)

pytestmark = [pytest.mark.regression]


class _FakeField:
    """Stands in for a ti.field: to_numpy() + direct indexing + shape."""

    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=float)

    def to_numpy(self):
        return self._arr

    @property
    def shape(self):
        return self._arr.shape

    def __getitem__(self, idx):
        return self._arr[idx]


class _NoReadField(_FakeField):
    def to_numpy(self):
        raise AssertionError("exact boundary-ledger sampling must not copy the full field")


class _Writer:
    def __init__(self):
        self.rows = []

    def writerow(self, row):
        self.rows.append(row)


class _FakeLB:
    name = "fake"
    dx = 1.0
    dt = 0.1
    nx = 4
    ny = 4
    nz = 1


class _FakeAxLB(_FakeLB):
    """Minimal stand-in for an ax solver: `setup_sampling` sets `_ax_rings`
    from `r_field`, so the fake needs one."""

    def __init__(self, r_field):
        self.r_field = _FakeField(np.asarray(r_field, dtype=float))


def _sampler(**kw):
    base = dict(
        interval=0.1,
        last_tick=-1,
        type="global_integral",
        field_expr="rho",
        field=_FakeField(np.zeros((4, 4, 1))),
        dx=1.0,
        dt=0.1,
        writer=_Writer(),
    )
    base.update(kw)
    return base


# ── helpers ────────────────────────────────────────────────────────


def test_cell_vol_2d_3d():
    assert _sampling_cell_vol({"dx": 2.0}) == 4.0
    assert _sampling_cell_vol({"dx": 2.0, "nz": 3}) == 8.0


def test_global_integral_plain_and_rho():
    arr = np.full((4, 4, 1), 2.0)
    s = _sampler()
    _sample_global_integral(s, arr, t_physical=0.5)
    assert s["writer"].rows == [["5.000000e-01", "3.2000000000e+01"]]

    s = _sampler(_rho_ref=_FakeField(np.full((4, 4, 1), 0.5)), nz=2)
    _sample_global_integral(s, arr, t_physical=0.5)
    # sum(2*0.5)=16 over 16 cells * dx^3=1 → 16
    assert float(s["writer"].rows[0][1]) == pytest.approx(16.0)


def test_face_flux_manual_outlet_vs_inlet():
    arr = np.ones((4, 4, 1))
    v_arr = np.zeros((4, 4, 1, 2))
    v_arr[3, :, 0, 0] = [0.5, -0.5, 0.25, 0.0]
    s = {"_vx": _FakeField(v_arr), "dx": 1.0, "dt": 0.1}
    # outlet: Σ S*vx*dx^3/dt over all rows
    out = _face_flux_manual(s, arr, face_ix=3, inlet=False)
    assert out == pytest.approx((0.5 - 0.5 + 0.25 + 0.0) * 10.0)
    # inlet: only vx<0, subtracted → -Σ_{vx<0} S*vx*dx^3/dt > 0
    inn = _face_flux_manual(s, arr, face_ix=3, inlet=True)
    assert inn == pytest.approx(-(-0.5) * 10.0)


def test_face_flux_scale_2d_vs_3d():
    # 2D unit-thickness faces: dx^2/dt; 3D: dx^3/dt (mirrors _sampling_cell_vol)
    assert _face_flux_scale({"dx": 0.5, "dt": 0.1}) == pytest.approx(0.25 / 0.1)
    assert _face_flux_scale({"dx": 0.5, "dt": 0.1, "nz": 3}) == pytest.approx(0.125 / 0.1)


def test_face_flux_manual_ax_inlet_is_sigma_aware():
    """ax 入口是低面 (z-, sigma=-1)，流入是 v_z>0。

    旧实现把 ``vz < 0`` 硬编码成“流入”，只在高面成立；在默认的 ax 低面入口上它记账的
    是**回流**，整股载气流入被丢掉。runs/cf_t03_2026-12-02/T736_p3 因此写出
    1.77e-07 kg/s（真值 8.99e-05，低 508 倍），rho_inlet_flux.csv 实际是回流量 1.28e-04。
    """
    nr, nz = 3, 4
    arr = np.ones((nr, nz))
    v_arr = np.zeros((nr, nz, 3))
    v_arr[:, 0, 1] = 0.02     # 低面：正 v_z = 流入
    v_arr[:, -1, 1] = 0.02    # 高面：正 v_z = 流出
    r_row = np.array([0.5, 1.5, 2.5])
    s = {"_vx": _FakeField(v_arr), "_r_field": r_row, "dx": 0.1, "dt": 0.01}
    ring = 2.0 * np.pi * r_row * 0.1 ** 2 / 0.01
    expect = float(np.sum(0.02 * ring))

    # 低面入口（默认 ax 面）：必须记满整股流入
    assert _face_flux_manual(s, arr, 0, inlet=True, axis=1, sigma=-1) == pytest.approx(expect)
    # 高面出口
    assert _face_flux_manual(s, arr, nz - 1, inlet=False, axis=1, sigma=+1) == pytest.approx(expect)

    # 低面出口 / 高面入口是同一套 sigma 语义的镜像
    assert _face_flux_manual(s, arr, 0, inlet=False, axis=1, sigma=-1) == pytest.approx(-expect)
    v_arr2 = v_arr.copy()
    v_arr2[:, -1, 1] = -0.02  # 高面入口：流入是 v_z<0
    s2 = {**s, "_vx": _FakeField(v_arr2)}
    assert _face_flux_manual(s2, arr, nz - 1, inlet=True, axis=1, sigma=+1) == pytest.approx(expect)

    # 回流（v_z<0 的低面格）不计入入口流入，但出口侧照常记账
    v_arr3 = np.zeros((nr, nz, 3))
    v_arr3[:, 0, 1] = -0.01
    s3 = {**s, "_vx": _FakeField(v_arr3)}
    assert _face_flux_manual(s3, arr, 0, inlet=True, axis=1, sigma=-1) == pytest.approx(0.0)
    assert _face_flux_manual(s3, arr, 0, inlet=False, axis=1, sigma=-1) == pytest.approx(
        float(np.sum(0.01 * ring)))


def test_face_flux_manual_2d_uses_area_scale():
    # dx=0.5 separates the conventions: dx^2/dt is half of dx^3/dt.
    arr = np.ones((4, 4, 1))
    v_arr = np.zeros((4, 4, 1, 2))
    v_arr[3, :, 0, 0] = 0.5
    s = {"_vx": _FakeField(v_arr), "dx": 0.5, "dt": 0.1}
    out = _face_flux_manual(s, arr, face_ix=3, inlet=False)
    assert out == pytest.approx(4 * 0.5 * 0.25 / 0.1)


def test_axis_gas_flux_header_names_distribution_ledger():
    class _AxLB(_FakeLB):
        name = "ax"
        dx = 1.0
        r_field = object()

    writer = _Writer()
    _sampling_write_header(writer, "tar", "outlet_flux", "tar.S", _AxLB(), True)
    assert "distribution-ledger" in writer.rows[1][1]

    writer = _Writer()
    _sampling_write_header(writer, "tar", "outlet_flux", "tar.S", _FakeLB(), True)
    assert "rho-weighted" in writer.rows[1][1]


def test_ax_boundary_ledger_dispatch_skips_full_field_copy():
    lb = _FakeLB()
    sampler = _sampler(
        type="outlet_flux",
        field_expr="tar.S",
        field=_NoReadField(np.zeros((4, 4))),
        _boundary_H=_FakeField(np.array([0.0, 0.0, 0.0, 2.0])),
        _boundary_face=3,
        _boundary_last_H=0.0,
        _boundary_scale=0.5,
        _outlet_ix=3,
        _vx=_FakeField(np.zeros((4, 4, 2))),
        _cumulative=0.0,
        _last_t=-1.0,
    )
    _run(lb, [sampler])
    assert float(sampler["writer"].rows[0][2]) == pytest.approx(1.0)


# ── execute_sampling dispatch ─────────────────────────────────────


def _run(lb, samplers, t=0.5, tick=1):
    execute_sampling(samplers, lb, t, tick)


def test_global_integral_dispatch():
    lb = _FakeLB()
    s = _sampler(field=_FakeField(np.full((4, 4, 1), 2.0)))
    _run(lb, [s])
    assert float(s["writer"].rows[0][1]) == pytest.approx(32.0)


def test_point_dispatch_and_clamp():
    lb = _FakeLB()
    arr = np.zeros((4, 4, 1))
    arr[3, 0, 0] = 5.0  # ix clamps from 100/1=100 → nx-1=3, iy=0
    s = _sampler(type="point", field=_FakeField(arr), location=[100.0, 0.0])
    _run(lb, [s])
    assert float(s["writer"].rows[0][1]) == pytest.approx(5.0)


def test_outlet_flux_manual_cumulative():
    lb = _FakeLB()
    arr = np.ones((4, 4, 1))
    v_arr = np.zeros((4, 4, 1, 2))
    v_arr[3, :, 0, 0] = 0.5
    s = _sampler(
        type="outlet_flux",
        field=_FakeField(arr),
        _vx=_FakeField(v_arr),
        _outlet_ix=3,
        _cumulative=0.0,
        _last_t=-1.0,
    )
    _run(lb, [s], t=0.5, tick=1)
    flux1 = float(s["writer"].rows[0][1])
    assert flux1 == pytest.approx(4 * 0.5 * 10.0)
    assert float(s["writer"].rows[0][2]) == 0.0  # _last_t<0 → no accumulation yet
    s["last_tick"] = -1
    _run(lb, [s], t=0.6, tick=2)
    assert float(s["writer"].rows[1][2]) == pytest.approx(flux1 * 0.1)


def test_flux_kernel_path_args():
    calls = []

    class _KernelLB(_FakeLB):
        rho = _FakeField(np.ones((4, 4, 1)))

        def face_flux(self, field, vx, rho_arg, ix, side, use_rho):
            calls.append((ix, side, use_rho))
            return 2.0

    lb = _KernelLB()
    vx = _FakeField(np.zeros((4, 4, 1, 2)))
    s = _sampler(
        type="inlet_flux",
        field=_FakeField(np.zeros((4, 4, 1))),
        _vx=vx,
        _inlet_ix=0,
        _cumulative=0.0,
        _last_t=-1.0,
    )
    _run(lb, [s])
    assert calls == [(0, 1, 0)]
    # kernel value 2.0 * dx^3/dt = 20
    assert float(s["writer"].rows[0][1]) == pytest.approx(20.0)


def test_source_integral_paths():
    lb = _FakeLB()
    dS = _FakeField(np.full((4, 4, 1), 0.25))
    s = _sampler(type="source_integral", _dS_field=dS, _cumulative=0.0, _last_t=-1.0)
    _run(lb, [s])
    # np.sum path: 16*0.25*1 / dt=0.1 → 40 kg/s
    assert float(s["writer"].rows[0][1]) == pytest.approx(40.0)

    class _SumLB(_FakeLB):
        def sum_field(self, f):
            return 7.0

    s2 = _sampler(type="source_integral", _dS_field=dS, _cumulative=0.0, _last_t=-1.0)
    _run(_SumLB(), [s2])
    assert float(s2["writer"].rows[0][1]) == pytest.approx(7.0 / 0.1)


def test_source_integral_uses_the_ax_ring_volume_not_the_cartesian_one():
    """The two integral samplers must agree on what a cell volume is.

    `_sample_global_integral` weights ax cells by the ring element
    `2*pi*r*dx^2`; `setup_sampling` therefore hands it `_ax_rings`.  Until `source_integral` was NOT in that list and took the Cartesian
    `dx^3` path, so the PRODUCTION ledger and the INVENTORY ledger integrated the
    same field on different volumes.

    Measured consequence on the 879 K macro-TGA leg (DT=1.5e-3, 150 s): the
    first well-formed closure attempt, `exported_cumulative /
    produced_cumulative`, read **32.75** for tar.  With the ring volume it
    reads **0.939** and rises monotonically toward 1 -- which is the physically
    correct shape.  The correction factor here is not the domain average
    (169.65) but the volume-weighted one over the cells where the source
    actually lives (inside the particle, r < 12.7 cells).

    This gate pins the CONVENTION, not the campaign numbers: a uniform dS over
    a 4-row axisymmetric grid must integrate with each row weighted by its own
    circumference, so row 0 (r=0.5) is weighted 1/4 of row 3 (r=3.5).
    """
    r_field = (np.arange(4) + 0.5) * 1.0  # dx = 1 -> r = 0.5 .. 3.5
    dS = _FakeField(np.full((4, 4, 1), 1.0))  # uniform source
    ax = _FakeAxLB(r_field)

    s_prod = _sampler(
        type="source_integral", _dS_field=dS, _cumulative=0.0, _last_t=-1.0, _ax_rings=r_field
    )
    _run(ax, [s_prod])
    got = float(s_prod["writer"].rows[0][1])  # kg/s

    expected_vol = np.sum(2.0 * np.pi * r_field * 1.0**2 * 4.0)
    expected = expected_vol / ax.dt
    # The row is written with `f"{v:.10e}"` and parsed back, so only ~11
    # significant digits survive -- 1e-9 is the tightest honest tolerance, and
    # it is still nine orders of magnitude below the ~35x separation being
    # pinned here.
    assert got == pytest.approx(expected, rel=1e-9)

    # and it must NOT be the Cartesian value the bug produced.  On ax the ring
    # element is the LARGER one (2*pi*r*dx^2 vs dx^3, and r/dx >= 0.5), so the
    # separation runs in THIS direction; a fixture whose two conventions nearly
    # agree would pass even with the bug back.
    cartesian = 4 * 4 * 1.0**3 / ax.dt
    assert expected > cartesian * 10, (
        "fixture is too weak to separate the conventions -- it would pass even "
        "with the Cartesian path back"
    )


def test_source_integral_still_uses_sum_field_off_axis():
    """The ax ring branch is a numpy path because `sum_field` cannot apply a
    PER-CELL volume; off axis the fast path must survive.

    `test_source_integral_paths` already pins the value, but not that the fast
    path is still TAKEN -- a future refactor could keep the number and drop the
    optimisation.  This pins the branch itself.
    """
    calls = []

    class _CountLB(_FakeLB):
        def sum_field(self, f):
            calls.append(f)
            return 7.0

    dS = _FakeField(np.full((4, 4, 1), 0.25))
    s = _sampler(type="source_integral", _dS_field=dS, _cumulative=0.0, _last_t=-1.0)
    _run(_CountLB(), [s])
    assert len(calls) == 1, "off-axis source_integral stopped using sum_field"

    # with _ax_rings present it must go through numpy instead (per-cell volume)
    calls.clear()
    s2 = _sampler(
        type="source_integral",
        _dS_field=dS,
        _cumulative=0.0,
        _last_t=-1.0,
        _ax_rings=(np.arange(4) + 0.5) * 1.0,
    )
    _run(_CountLB(), [s2])
    assert calls == [], "ax source_integral must not use sum_field (no per-cell vol)"


def test_interval_and_tick_gating():
    lb = _FakeLB()
    s = _sampler(field=_FakeField(np.full((4, 4, 1), 1.0)))
    execute_sampling([s], lb, 0.5, tLattice=3)  # interval 0.1/dt 0.1 → every step
    assert len(s["writer"].rows) == 1
    execute_sampling([s], lb, 0.6, tLattice=3)  # same tick → dedup
    assert len(s["writer"].rows) == 1

    s2 = _sampler(interval=1.0, field=_FakeField(np.full((4, 4, 1), 1.0)))
    execute_sampling([s2], lb, 0.5, tLattice=5)  # steps=10, 5%10 != 0 → skip
    assert len(s2["writer"].rows) == 0


def test_sampler_error_isolated():
    lb = _FakeLB()
    bad = _sampler(field=None)  # to_numpy on None raises inside dispatch
    good = _sampler(field=_FakeField(np.full((4, 4, 1), 1.0)))
    _run(lb, [bad, good])
    assert len(bad["writer"].rows) == 0
    assert len(good["writer"].rows) == 1


# ── 采样面（face）｜ ─────────────────────────────────────
# inlet_flux / outlet_flux 原先硬编码 x=0 / x=nx-1，右进左出或上下进出的算例
# 只能得到错误的面通量。以下锁定 `face` 的解析、缺省兼容性与符号约定。


class _LB2D:
    nx, ny, nz = 40, 20, 1


class _LB3D:
    nx, ny, nz = 40, 20, 10


class _LBAx:
    """ax 把 nx/ny 别名成 nr/nz，场是 (nr, nz)。"""

    nr, nz = 30, 80
    nx = 30
    ny = 80
    r_field = object()  # sentinel：_is_ax 判 `is not None`


def test_face_default_preserves_legacy_geometry():
    # 缺省必须是历史行为：2D/3D → x 轴；inlet 低面、outlet 高面
    assert _parse_flux_face(_LB2D(), {}, "inlet_flux") == ("x-", 0, -1)
    assert _parse_flux_face(_LB2D(), {}, "outlet_flux") == ("x+", 0, 1)
    assert _parse_flux_face(_LB3D(), {}, "outlet_flux") == ("x+", 0, 1)
    # ax → 轴向（场轴 1）
    assert _parse_flux_face(_LBAx(), {}, "inlet_flux") == ("z-", 1, -1)
    assert _parse_flux_face(_LBAx(), {}, "outlet_flux") == ("z+", 1, 1)
    # 缺省索引 == 旧硬编码值
    assert _face_index(_LB2D(), 0, 1) == _LB2D.nx - 1
    assert _face_index(_LBAx(), 1, 1) == _LBAx.nz - 1
    assert _face_index(_LB3D(), 2, -1) == 0


def test_face_explicit_axis_and_side():
    assert _parse_flux_face(_LB3D(), {"face": "y-"}, "inlet_flux") == ("y-", 1, -1)
    assert _parse_flux_face(_LB3D(), {"face": "z+"}, "outlet_flux") == ("z+", 2, 1)
    # 容错：大小写 / 空白
    assert _parse_flux_face(_LB3D(), {"face": " Z- "}, "outlet_flux") == ("z-", 2, -1)
    assert _face_index(_LB3D(), 1, 1) == _LB3D.ny - 1
    assert _face_index(_LB3D(), 2, 1) == _LB3D.nz - 1


@pytest.mark.parametrize("bad_face", ["q-", "x", "x*", "", "left"])
def test_face_invalid_is_a_hard_error(bad_face):
    # 静默降级会把采样器挂到错误的面且不留痕迹 ⇒ 必须报错
    with pytest.raises(ValueError):
        _parse_flux_face(_LB3D(), {"face": bad_face}, "inlet_flux")


@pytest.mark.parametrize("bad_face", ["x-", "x+", "y-", "y+"])
def test_face_radial_rejected_for_axisymmetric(bad_face):
    with pytest.raises(ValueError, match="z-"):
        _parse_flux_face(_LBAx(), {"face": bad_face}, "outlet_flux")


def test_face_manual_sign_follows_outward_normal():
    """符号以外法向为准：低面上 +x 速度是「流入」，当作高面看就是「流出」。"""
    arr = np.ones((4, 4, 1))
    v = np.zeros((4, 4, 1, 2))
    v[0, :, 0, 0] = 0.5  # 低 x 面上 +x 速度 = 指向域内
    s = {"_vx": _FakeField(v), "dx": 1.0, "dt": 0.1}
    scale = 4 * 0.5 * 10.0  # 4 个面格 × S·v·dx²/dt

    # 低面（外法向 = −x）：该速度是流入 → inlet 记正、outlet 记负
    assert _face_flux_manual(s, arr, 0, True, axis=0, sigma=-1) == pytest.approx(scale)
    assert _face_flux_manual(s, arr, 0, False, axis=0, sigma=-1) == pytest.approx(-scale)
    # 同一个面若按高面规则读（外法向 = +x）：同一速度变成流出
    assert _face_flux_manual(s, arr, 0, False, axis=0, sigma=1) == pytest.approx(scale)
    assert _face_flux_manual(s, arr, 0, True, axis=0, sigma=1) == 0.0


def test_face_manual_offaxis_uses_that_component_only():
    """y 面只能看到 vy——历史实现恒取 v[...,0]，会把 vx 串进来。"""
    arr = np.ones((5, 5, 1))
    v = np.zeros((5, 5, 1, 3))
    v[:, 4, 0, 1] = 0.25  # vy
    v[:, 4, 0, 0] = 99.0  # vx：噪声，必须不被计入
    s = {"_vx": _FakeField(v), "dx": 1.0, "dt": 0.1}
    out = _face_flux_manual(s, arr, 4, False, axis=1, sigma=1)
    assert out == pytest.approx(5 * 0.25 * 10.0)


class _FluxLB:
    """setup 侧需要的求解器替身。"""

    nx, ny, nz = 40, 20, 10
    dx = dt = 1.0
    v = _FakeField(np.zeros((40, 20, 10, 3)))

    def __init__(self):
        self.rho = _FakeField(np.ones((40, 20, 10)))
        self.specieName = []


def test_setup_records_face_and_keeps_legacy_indices():
    lb = _FluxLB()
    out = _sampling_setup_outlet_flux(lb, "rho", {})
    inn = _sampling_setup_inlet_flux(lb, "rho", {})
    assert out["_outlet_ix"] == lb.nx - 1  # 与旧代码一致
    assert inn["_inlet_ix"] == 0
    assert out["_face_label"] == "x+" and out["_face_axis"] == 0 and out["_face_sigma"] == 1

    y = _sampling_setup_outlet_flux(lb, "rho", {"face": "y-"})
    assert (y["_outlet_ix"], y["_face_axis"], y["_face_sigma"]) == (0, 1, -1)


def test_offaxis_face_skips_the_x_normal_kernel():
    """face_flux 内核是 x 法向/向外为正，只有这一种情况能用它。"""
    calls = []

    class _KernelLB(_FakeLB):
        rho = _FakeField(np.ones((4, 4, 1)))

        def face_flux(self, field, vx, rho_arg, ix, side, use_rho):
            calls.append(ix)
            return 2.0

    lb = _KernelLB()
    vx = _FakeField(np.zeros((4, 4, 1, 2)))
    arr = np.ones((4, 4, 1))
    # x+ outlet → 走内核
    s = _sampler(
        type="outlet_flux",
        field=_FakeField(arr),
        _vx=vx,
        _outlet_ix=3,
        _face_axis=0,
        _face_sigma=1,
        _cumulative=0.0,
        _last_t=-1.0,
    )
    _run(lb, [s])
    assert calls == [3]
    # y+ outlet → 必须绕开内核（内核只会算 vx）
    s2 = _sampler(
        type="outlet_flux",
        field=_FakeField(arr),
        _vx=vx,
        _outlet_ix=3,
        _face_axis=1,
        _face_sigma=1,
        _cumulative=0.0,
        _last_t=-1.0,
    )
    _run(lb, [s2])
    assert calls == [3]
    assert float(s2["writer"].rows[0][1]) == 0.0
