"""AX 最外径向列「贴壁固相」补齐（掩膜采样工件的标准处理）。

背景：`voxel_stl` 的采样网格是 padded 网格裁掉两侧各一格，实测**最外径向列
i=nr-1 恒采不到**（同一块 24 mm 锥板：`nr=49` → i=48 覆盖 0 行；`nr=50` → i=48
覆盖 299 行，见 `_tmp/probe_cone_mask_column.py`）。于是「固相填满到 r=R」的几何
总会和管壁之间剩一条单格气膜。该膜在 qz350 上是水力死区（|u|~1e-5）且物种单调
渗漏（N2@z=345mm 50 s 内 1.00→0.81）。

这是掩膜工件、不是几何选择，所以 `_load_poro_solid` **无条件**补齐，没有开关：
  · 判据落在**固相分数**（(1-φ)·occ）上：φ<1 的多孔床不受影响（那条「固相不贴壁、
    靠气相导热进热」的通道是 config 明写口径）；
  · 2D/3D 没有径向 trap 列（无 `r_field`），整段跳过。

**夹具口径**：多孔区的 occupancy 在生产里是 **1.0**（`porous` 角色掩膜），φ 只在
`set_porous_solid` 里以 `(1-φ)·occ` 出现。早先这条测试用 `occ=0.1` 代表石英棉，
于是「内侧邻居 = 1.0」永远不成立、测试常绿，而 qz350 上真的把床层最外环盖成了
0.1/0.6（26 格）。现在两档都给：整掩膜（1.0）与分片（0.9/0.1）都必须不补。
"""
import logging

import numpy as np

from LBM.app import _load_poro_solid

_LOG = logging.getLogger("test_wall_touching_solid")
_LOG.addHandler(logging.NullHandler())


class _StubField:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float64)

    def to_numpy(self):
        return self._arr

    def from_numpy(self, arr):
        self._arr[...] = arr


class _AxStub:
    """Duck-typed AX solver: `r_field` is the LBM_ax marker."""

    def __init__(self, nr, nz):
        self.nr, self.nz = nr, nz
        self.r_field = _StubField((np.arange(nr) + 0.5) * 1e-3)
        # no `porous_fraction` on purpose: that attribute is the 2D/3D marker
        # `_install_geometry_roles` keys off.
        self.calls = []
        self.solid = _StubField(np.zeros((nr, nz)))
        self.rhos = _StubField(np.zeros((nr, nz)))
        self.rhos_ref = _StubField(np.zeros((nr, nz)))
        self.solid0 = _StubField(np.zeros((nr, nz)))
        self.temperature = False
        self.TS_exchangeSurface = _StubField(np.zeros((nr, nz)))
        self.TS_exchangeCoef = _StubField(np.zeros((nr, nz)))

    def set_porous_solid(self, mask, porosity, rhos, exchange_surface, exchange_coef):
        self.calls.append(np.array(mask, copy=True))


class _PlanarStub:
    """2D/3D-style solver: no `r_field`, so the radial column patch must not fire."""

    def __init__(self, nx, ny, nz):
        self.nx, self.ny, self.nz = nx, ny, nz
        self.calls = []

    def set_porous_solid(self, mask, porosity, rhos, exchange_surface, exchange_coef):
        self.calls.append(np.array(mask, copy=True))


def _geo_dict(occ):
    zeros = np.zeros_like(occ)
    return {"cone": (occ, zeros, zeros, {"material_role": "porous"})}


def _cone_like(nr, nz):
    """不可透锥：末列（i=nr-1）空，内侧邻居在 z>=3 完全固相。"""
    occ = np.zeros((nr, nz))
    occ[: nr - 1, 3:] = 1.0
    return occ


def test_impermeable_solid_is_sealed_flush_with_the_wall():
    nr, nz = 6, 8
    occ = _cone_like(nr, nz)
    lb = _AxStub(nr, nz)
    cfg = {"zone": "cone", "porosity": 0.0, "rho": 2200}
    _load_poro_solid(cfg, lb, False, False, _geo_dict(occ), {}, _LOG)
    got = lb.calls[-1]
    # 末列：只补内侧邻居固相的那几行；z<3 内侧是空 → 保持空
    assert got[-1, 3:].tolist() == [1.0] * (nz - 3)
    assert got[-1, :3].tolist() == [0.0, 0.0, 0.0]
    # 其余各列逐位不变
    assert np.array_equal(got[:-1, :], occ[:-1, :])


def test_porous_bed_is_left_open():
    """φ>0 的床不满足「内侧是**不可透**固相」⇒ 末列一格都不补。

    occupancy = 1.0（生产口径：多孔区掩膜是满的，φ 只在 setter 里乘）。
    """
    nr, nz = 6, 8
    occ = np.ones((nr, nz))
    occ[nr - 1, :] = 0.0  # 最外径向列：采样工件，本来就空
    lb = _AxStub(nr, nz)
    cfg = {"zone": "cone", "porosity": 0.9, "rho": 2200}
    _load_poro_solid(cfg, lb, False, False, _geo_dict(occ), {}, _LOG)
    got = lb.calls[-1]
    assert got[-1, :].tolist() == [0.0] * nz, "φ>0 的床最外环被补齐了（qz350 上落成 0.1/0.6）"
    assert np.array_equal(got[:-1, :], occ[:-1, :])


def test_porous_bed_with_fractional_cut_cells_is_left_open():
    """分片占用（0.9）同样不补：判据不是 `occ >= 1`，而是「这个区非多孔」。"""
    nr, nz = 6, 8
    occ = np.zeros((nr, nz))
    occ[: nr - 1, :] = 0.9
    lb = _AxStub(nr, nz)
    cfg = {"zone": "cone", "porosity": 0.4, "rho": 600}
    _load_poro_solid(cfg, lb, False, False, _geo_dict(occ), {}, _LOG)
    got = lb.calls[-1]
    assert got[-1, :].tolist() == [0.0] * nz
    assert np.allclose(got[:-1, :], 0.9)  # occupancy 原样传入；(1-eps) 在 setter 内部乘


def test_planar_solvers_are_untouched():
    """2D/3D 没有径向 trap 列：末列必须逐位保留（这里给的是「整块实心」）。"""
    lb = _PlanarStub(6, 8, 1)
    occ = np.ones((6, 8, 1))
    cfg = {"zone": "cone", "porosity": 0.0, "rho": 2200}
    _load_poro_solid(cfg, lb, False, False, _geo_dict(occ), {}, _LOG)
    assert np.array_equal(lb.calls[-1], occ)
