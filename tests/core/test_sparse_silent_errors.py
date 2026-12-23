"""Sparse-grid silent-error regression suite (审计 S1/S2/S3/S4/S5 修复的红测试). 稀疏审计（）
锁定的静默错误与本文件的对应关系：
  - S3（pointer 子节点数 T∈{3,6,7} struct-for 漏访）→ 构造期 ValueError（不静默）；
  - S1（fill/from_numpy 不物化块 → IC/restart 静默丢数据）→ 预激活 + pad-aware
    写入 + 两阶段激活的本测试钉住；
  - S4/S5（checkpoint 镜像死数据 / padding 污染）→ roundtrip 测试验证分布级
    restart 与 dense/sparse 互 operable。

运行（JIT 用例标 slow；纯 Python 守卫用例默认跑）：
    .venv/Scripts/python.exe -m pytest tests/core/test_sparse_silent_errors.py -q
    .venv/Scripts/python.exe -m pytest tests/core/test_sparse_silent_errors.py -q -m slow
"""
import logging
import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

os.environ.setdefault("TI_SKIP_VERSION_CHECK", "ON")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, STREAMING_MODEL

# ─── S3：构造期守卫（纯构造，无 step，JIT 极轻） ──────────────────────


def _make_2d_sparse(nx, ny):
    s = LBM2DSolver.__new__(LBM2DSolver)
    s.sparse_grid = True
    LBM2DSolver.__init__(
        s, X=nx * 1e-3, Y=ny * 1e-3, Z=1e-3, dx=1e-3, dt=1e-3, name=f"2d_{nx}x{ny}"
    )
    return s


def _make_3d_sparse(nx, ny, nz):
    s = LBM3DSolver.__new__(LBM3DSolver)
    s.sparse_grid = True
    LBM3DSolver.__init__(
        s, X=nx * 1e-3, Y=ny * 1e-3, Z=nz * 1e-3, dx=1e-3, dt=1e-3,
        name=f"3d_{nx}x{ny}x{nz}",
    )
    return s


def test_s3_guard_rejects_pointer_count_3_2d():
    # 12x4 blk=4 → nb=(3,1)，T=3 ∈ {3,6,7} 坏集合
    with pytest.raises(ValueError, match="漏访"):
        _make_2d_sparse(12, 4)


def test_s3_guard_rejects_pointer_count_6_3d():
    # 12x8x3 blk=4 → nb=(3,2,1)，T=6 ∈ 坏集合
    with pytest.raises(ValueError, match="漏访"):
        _make_3d_sparse(12, 8, 3)


@pytest.mark.slow
def test_s3_runtime_gate_rejects_missed_geometry_3d():
    """权威门卫：漏访几何（实测 (3,2,2) 块布局漏 10 格）在首次激活即报错。"""
    with pytest.raises(ValueError, match="完整性校验失败"):
        s = _make_3d_sparse(10, 6, 5)  # nb=(3,2,2)——审计抽样误判为"好集合"
        for b in range(4):
            s.set_BC(b, BC_FLOW.periodic)
        s._activate_fluid_blocks()


def test_s3_guard_allows_good_pointer_count():
    # 16x8x4 → nb=(4,2,1)，T=8 ∉ 坏集合：构造成功
    s = _make_3d_sparse(16, 8, 4)
    assert s.sparse_grid is True


# ─── S1/S4/S5：稀疏 IC + restart roundtrip（JIT，标 slow） ────────────

RHO_IC, VX_IC = 1.002, 0.01


def _run_ic_and_init(s, solid=None):
    """app.load_initial_conditions 的稀疏序列：预激活 → IC → init_simulation。"""
    s.set_viscosity(0.02)
    for b, bc in ((0, BC_FLOW.periodic), (1, BC_FLOW.periodic),
                  (2, BC_FLOW.periodic), (3, BC_FLOW.periodic)):
        s.set_BC(b, bc)
    if solid is not None:
        s.solid.from_numpy(solid)
    if getattr(s, "sparse_grid", False):
        s._activate_fluid_blocks()
    from LBM.app import _load_flow_ic

    _load_flow_ic({"flow": {"rho": RHO_IC, "velocity": [VX_IC, 0.0, 0.0]}},
                  s, logging.getLogger("test"))
    s.init_simulation()


@pytest.mark.slow
def test_sparse_ic_survives_two_phase_activation_3d():
    """S1 红测试：IC 在预激活后写入、init_simulation 二次激活不得覆盖。"""
    s = _make_3d_sparse(13, 6, 5)  # 非 blk 对齐；nb=(4,2,2) 实测无漏访
    _run_ic_and_init(s)
    rho = s._logical_arr(s.rho)
    vx = s._logical_arr(s.v)[..., 0]
    assert np.isfinite(rho).all()
    assert abs(float(rho[2:11, 1:5, 1:4].mean()) - RHO_IC) < 1e-6, (
        "稀疏 IC 被二次激活的默认宏量覆盖（S1 回归）"
    )
    assert abs(float(vx[2:11, 1:5, 1:4].mean()) - VX_IC) < 1e-6


@pytest.mark.slow
def test_sparse_deep_solid_stays_unmaterialized_3d():
    """深固体块不激活（文档化语义 S8）：内部宏量读回 0，ghost 层为 IC 值。"""
    s = _make_3d_sparse(13, 16, 5)  # nb=(4,4,2) 实测无漏访
    solid = np.zeros((13, 16, 5), dtype=np.float32)
    solid[:, 3:9, :] = 1.0  # 6 厚板：y=3/8 为 ghost，y=4..7 为深固体
    _run_ic_and_init(s, solid)
    rho = s._logical_arr(s.rho)
    assert abs(float(rho[6, 1, 2]) - RHO_IC) < 1e-6          # 流体
    assert rho[6, 5, 2] == 0.0 and rho[6, 7, 2] == 0.0       # 深固体未物化
    assert rho[6, 3, 2] == 1.0  # ghost 固体格：skipSolid 语义，保持默认宏量


@pytest.mark.slow
def test_sparse_restart_roundtrip_3d(tmp_path):
    """S4/S5：分布级 restart + dense/sparse checkpoint 互 operable。"""
    s = _make_3d_sparse(13, 6, 5)
    s.streaming_model = STREAMING_MODEL.AB
    _run_ic_and_init(s)
    for _ in range(5):
        s.step()

    ckpt_dir = tmp_path / "ckpt"
    s.export_checkpoint(str(ckpt_dir))
    ckpt_path = s.find_latest_checkpoint(str(ckpt_dir))
    assert ckpt_path

    # 分布级：镜像 f 在导出时与 f_comp 逐位一致（sync 后）
    f_mirror = s.f.to_numpy()
    for k in (0, 3, 8):
        assert np.array_equal(f_mirror[:, :, :, k], s._logical_arr(s.f_comp[k]))

    # 新 solver 导入（sparse）：rho/v/f_comp 逻辑域逐位一致
    r = _make_3d_sparse(13, 6, 5)
    r.streaming_model = STREAMING_MODEL.AB
    r.import_checkpoint(ckpt_path, None, logging.getLogger("test"))
    assert r.tLattice == s.tLattice
    assert np.array_equal(r._logical_arr(r.rho), s._logical_arr(s.rho))
    assert np.array_equal(r._logical_arr(r.v), s._logical_arr(s.v))
    for k in (0, 3, 8):
        assert np.array_equal(
            r._logical_arr(r.f_comp[k]), s._logical_arr(s.f_comp[k])
        ), "分布未恢复（S4：镜像死数据回归）"

    # dense↔sparse 互 operable：sparse 存档 → dense solver 导入
    d = LBM3DSolver.__new__(LBM3DSolver)
    d.sparse_grid = False
    LBM3DSolver.__init__(
        d, X=13 * 1e-3, Y=6 * 1e-3, Z=5 * 1e-3, dx=1e-3, dt=1e-3, name="dense_roundtrip"
    )
    d.streaming_model = STREAMING_MODEL.AB
    d.import_checkpoint(ckpt_path, None, logging.getLogger("test"))
    assert np.array_equal(d.rho.to_numpy(), s._logical_arr(s.rho))


@pytest.mark.slow
def test_sparse_restart_roundtrip_2d(tmp_path):
    s = LBM2DSolver.__new__(LBM2DSolver)
    s.sparse_grid = True
    LBM2DSolver.__init__(
        s, X=10 * 1e-3, Y=10 * 1e-3, Z=1e-3, dx=1e-3, dt=1e-3, name="2d_sp_rt"
    )
    s.streaming_model = STREAMING_MODEL.AB
    _run_ic_and_init(s)
    for _ in range(5):
        s.step()

    ckpt_dir = tmp_path / "ckpt2d"
    s.export_checkpoint(str(ckpt_dir))
    ckpt_path = s.find_latest_checkpoint(str(ckpt_dir))

    r = LBM2DSolver.__new__(LBM2DSolver)
    r.sparse_grid = True
    LBM2DSolver.__init__(
        r, X=10 * 1e-3, Y=10 * 1e-3, Z=1e-3, dx=1e-3, dt=1e-3, name="2d_sp_rt2"
    )
    r.streaming_model = STREAMING_MODEL.AB
    r.import_checkpoint(ckpt_path, None, logging.getLogger("test"))
    assert np.array_equal(r._logical_arr(r.rho), s._logical_arr(s.rho))
    for k in (0, 3, 8):
        # 2D f_comp 是 2D 场（ti.ij 树）——同网格下 padded 形状一致，直接比较
        assert np.array_equal(r.f_comp[k].to_numpy(), s.f_comp[k].to_numpy())


@pytest.mark.slow
def test_sparse_dense_equivalence_after_init_3d():
    """dense≡sparse（初始化态）：同 IC 下宏量一致到 f32。"""
    s = _make_3d_sparse(13, 6, 5)
    _run_ic_and_init(s)
    d = LBM3DSolver.__new__(LBM3DSolver)
    d.sparse_grid = False
    LBM3DSolver.__init__(
        d, X=13 * 1e-3, Y=6 * 1e-3, Z=5 * 1e-3, dx=1e-3, dt=1e-3, name="dense_ic"
    )
    _run_ic_and_init(d)
    assert np.allclose(
        s._logical_arr(s.rho), d.rho.to_numpy(), rtol=0, atol=1e-6
    )
    assert np.allclose(
        s._logical_arr(s.v), d.v.to_numpy(), rtol=0, atol=1e-6
    )
