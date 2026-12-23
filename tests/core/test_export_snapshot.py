"""test_export_snapshot.py — export_snapshot 冒烟测试 (审计项 3')。

覆盖:
1. snapshot 默认关闭: export_snapshot 为显式 no-op, 不落盘
2. 3D 启用后: export_snapshot 委托 export_checkpoint 写全量状态,
   新求解器 import_checkpoint 恢复后所有场逐位一致 (往返)
3. 2D 启用后同样落盘 (与 3D 行为一致)
4. load_time_and_output_control 解析 snapshot.enabled / path 默认值

背景: export_snapshot 曾是无实现空壳 ("reserved interface"), snapshot
配置静默跳过。R8 checkpoint 实现后语义收敛: snapshot 作为遗留 resume
机制委托 checkpoint 格式, 且默认关闭避免旧配置每 interval 全量落盘。
"""

from __future__ import annotations

import glob
import logging
import os
from types import SimpleNamespace

import numpy as np
import pytest

from LBM.app import load_time_and_output_control
from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
from tests.core.test_checkpoint_restart import (
    _assert_fields_equal,
    _field_dict_2d,
    _field_dict_3d,
    _logger,
)

pytestmark = [pytest.mark.flow, pytest.mark.regression]


def _solver_kw(name, dim):
    kw = dict(
        X=0.004, Y=0.004, dx=0.001, dt=1e-4,
        name=name, isThermal=False, isChemical=False, isPoro=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    if dim == 3:
        kw["Z"] = 0.004
    else:
        kw["Z"] = 0.001
    return kw


def test_snapshot_disabled_by_default(tmp_path):
    """未设置 snapshot_enabled 时 export_snapshot 为显式 no-op。"""
    s = LBM3DSolver(**_solver_kw("snap_off", 3))
    s.init_simulation()
    snap_dir = str(tmp_path / "snap")
    s.snapshotPath = snap_dir
    s.export_snapshot({})
    assert not os.path.exists(snap_dir), "disabled snapshot must not write files"


def test_3d_snapshot_roundtrip(tmp_path):
    """3D: 启用 snapshot → 落盘 → 新求解器 import → 场逐位一致。"""
    kw = _solver_kw("snap3d", 3)
    s = LBM3DSolver(**kw)
    s.init_simulation()
    for _ in range(5):
        s.step()

    s.snapshot_enabled = True
    s.snapshotPath = str(tmp_path / "snap")
    s.export_snapshot({})

    files = glob.glob(os.path.join(s.snapshotPath, "step_*.npz"))
    assert len(files) == 1, f"expected exactly one snapshot, got {files}"
    before = _field_dict_3d(s)

    s2 = LBM3DSolver(**kw)
    s2.import_checkpoint(files[0], None, _logger())
    _assert_fields_equal(before, _field_dict_3d(s2))
    assert s2.tLattice == s.tLattice

    for _ in range(3):
        s2.step()
    assert np.all(np.isfinite(s2.rho.to_numpy()))


def test_2d_snapshot_enabled(tmp_path):
    """2D: 启用 snapshot 后与 3D 行为一致 (落盘 + 可恢复)。"""
    kw = _solver_kw("snap2d", 2)
    s = LBM2DSolver(**kw)
    s.init_simulation()
    for _ in range(5):
        s.step()

    s.snapshot_enabled = True
    s.snapshotPath = str(tmp_path / "snap")
    s.export_snapshot({})

    files = glob.glob(os.path.join(s.snapshotPath, "step_*.npz"))
    assert len(files) == 1
    before = _field_dict_2d(s)

    s2 = LBM2DSolver(**kw)
    s2.import_checkpoint(files[0], None, _logger())
    _assert_fields_equal(before, _field_dict_2d(s2))


def _mock_lb():
    return SimpleNamespace(dt=1e-4, tLattice=0, PVD=SimpleNamespace())


def _base_config(tmp_path, snapshot_extra=None):
    snap = {"interval": 1e-3, "path": str(tmp_path / "snap")}
    if snapshot_extra:
        snap.update(snapshot_extra)
    return {
        "timeControl": {"startTime": 0, "endTime": 1e-3},
        "outputControl": {
            "log": {"interval": 1e-3},
            "vtk": {"interval": 1e-3, "path": str(tmp_path / "vtk")},
            "snapshot": snap,
        },
    }


def test_snapshot_flag_parsing(tmp_path):
    """load_time_and_output_control: enabled 默认 False, 显式 True 生效, path 缺省回退。"""
    lg = logging.getLogger("snap_parse")
    lg.addHandler(logging.NullHandler())

    lb = _mock_lb()
    load_time_and_output_control(_base_config(tmp_path), lb, lg)
    assert lb.snapshot_enabled is False
    assert lb.snapshotPath == str(tmp_path / "snap")

    lb = _mock_lb()
    load_time_and_output_control(
        _base_config(tmp_path, {"enabled": True}), lb, lg
    )
    assert lb.snapshot_enabled is True

    # path 缺省 → 回退 "snapshot"
    cfg = _base_config(tmp_path)
    del cfg["outputControl"]["snapshot"]["path"]
    lb = _mock_lb()
    load_time_and_output_control(cfg, lb, lg)
    assert lb.snapshotPath == "snapshot"


def _vtk_cfg(tmp_path, interval, end_time=120.0):
    return {
        "timeControl": {"startTime": 0, "endTime": end_time},
        "outputControl": {
            "log": {"interval": 100.0},
            "vtk": {"interval": interval, "path": str(tmp_path / "vtk")},
            "snapshot": {"interval": 100.0},
        },
    }


def test_vtk_interval_is_physical_time(tmp_path):
    """vtk.interval 按物理时间解析：int(interval/dt)，与 log/snapshot 同口径。"""
    lg = logging.getLogger("vtk_parse")
    lg.addHandler(logging.NullHandler())
    lb = SimpleNamespace(dt=1e-3, tLattice=0, PVD=SimpleNamespace())
    out = load_time_and_output_control(_vtk_cfg(tmp_path, 20.0), lb, lg)
    assert out[2] == 20000          # 20 s / 1e-3 s


def test_vtk_interval_beyond_run_length_warns(tmp_path):
    """interval 折算的步数超过 run 长度时显式警告——循环只在 tLattice % interval == 0
    落盘，所以这种配置只会写出 step-0 一帧（对标家族把 dt=1 时代的 10000/20000
    直接搬进 DT=1e-3 的腿，全程无场可复核）。"""
    class _Collect(logging.Handler):
        def __init__(self):
            super().__init__()
            self.msgs = []

        def emit(self, record):
            self.msgs.append(record.getMessage())

    lg = logging.getLogger("vtk_unreachable")
    h = _Collect()
    lg.addHandler(h)
    lg.setLevel(logging.WARNING)
    try:
        lb = SimpleNamespace(dt=1e-3, tLattice=0, PVD=SimpleNamespace())
        out = load_time_and_output_control(_vtk_cfg(tmp_path, 10000), lb, lg)
        assert out[2] == 10_000_000 > out[0]
        # The advisory text says "step 0 only" (src/LBM/run/_vtk_cadence.py:47); the
        # gate used to pin the older "step-0" spelling and silently rotted (R86).
        assert any("step 0" in m for m in h.msgs), h.msgs

        h.msgs.clear()
        lb = SimpleNamespace(dt=1e-3, tLattice=0, PVD=SimpleNamespace())
        load_time_and_output_control(_vtk_cfg(tmp_path, 20.0), lb, lg)
        assert h.msgs == []
    finally:
        lg.removeHandler(h)
