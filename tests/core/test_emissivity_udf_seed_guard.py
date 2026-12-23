"""门：2D/3D 发射率 UDF 的「字段种子」契约（纯 numpy，零 Taichi，默认道）。

背景 = 反射率迁移（`migrate_emissivity_park_eq15.py`）时发现的非对称：

* LBM_ax 在内核里直接算 eps(T)（`_step_sources._emissivity_local`），所以只声明
  `emissivityUdf` 就够；
* 2D/3D 走**宿主刷新**（`common/_evolution_udf.refresh_evolution_fields`），它
  `np.where(emis > 0, eps_udf(T), emis)` —— 只改「标量已经播过种」的格，因为那枚
  mask 就是表面辐射的沉积 mask（strictGeometry/analyticSphere 只给辐射格播种）。

⇒ 若把标量删掉只留 UDF，2D/3D 的场恒为 0、刷新无处落地、**辐射静默关闭**，
不报错不警告（= 本仓 A4/A8/A9 那一族「键写了不生效」）。本轮把它变成硬失败。

三条腿：
1. 未播种 + UDF 已武装 ⇒ 必须 raise，且消息点名 `emissivityUdf` 与修法；
2. 已播种 ⇒ 播种格按局部 T 取到 Eq.15 的两端（冷 0.7 / 热 0.92），活性自检；
3. mask 语义 ⇒ 未播种的格必须**保持 0**（这条钉的是陷阱本体：刷新不是全场写）。
   篡改探针：把 `np.where(seeded, ...)` 改成全写 ⇒ 第 3 条红。
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("src")

from LBM.common._evolution_udf import PorousEvolutionMixin  # noqa: E402

EQ15 = "0.7 + 0.22*min(max((T-450)/100,0),1)"


def _eps15(T):
    """numpy twin of the compiled UDF, same expression as the config string."""
    T = np.asarray(T, dtype=float)
    return 0.7 + 0.22 * np.minimum(np.maximum((T - 450.0) / 100.0, 0.0), 1.0)


class _Arr:
    def __init__(self, a):
        self._a = np.asarray(a, dtype=np.float32)

    def to_numpy(self):
        return self._a.copy()

    def from_numpy(self, a):
        self._a = np.asarray(a, dtype=np.float32)


class _TS:
    def __init__(self, S, emissivity, v_ref=300.0, v_scale=2000.0, Trange=(0.0, 0.0)):
        self.S = _Arr(S)
        # The canonical affine pair (what every thermal config gets from
        # `check_Trange`) ...
        self.v_ref = v_ref
        self.v_scale = v_scale
        # ... and `Trange` left in the state a capacity-less config leaves behind
        # -- see the A4 leg below: the refresh must NOT read this list.
        self.Trange = list(Trange)
        self.emissivity = _Arr(emissivity)


class _Stub(PorousEvolutionMixin):
    """Only what `refresh_evolution_fields` actually touches; the mixin's own
    __init__ builds Taichi fields, which this pure-numpy gate must not need."""

    def __init__(self, S, emissivity):
        self._evo_mask = _Arr(np.ones(S.shape, dtype=np.float32))
        self.poro_evo = False
        self.darcy_udf_on = False
        self.emis_udf_on = True
        self.TS_emis_udf_np = _eps15
        self.TS = _TS(S, emissivity)
        self.dx = 1.0


def _stub(S, emissivity):
    return _Stub(S, emissivity)


def test_unseeded_field_with_udf_armed_raises():
    """The trap this guard closes: eps(T) armed on a field nothing ever seeded."""
    stub = _stub(S=np.full(6, 0.5), emissivity=np.zeros(6))
    with pytest.raises(ValueError, match="emissivityUdf"):
        PorousEvolutionMixin.refresh_evolution_fields(stub)


def test_seeded_cells_get_the_local_equilibrium_emissivity():
    """Activity: the refresh must actually move eps with T -- cold leg to eps_w,
    hot leg to eps_c.  An implementation that computed nothing would pass the
    raise-leg-by-absence and fail here."""
    S = np.array([0.0, 1.0, 0.3565, 0.0])       # 300 K, 2300 K, 1000 K, 300 K
    seed = np.array([0.6, 0.6, 0.0, 0.6])       # cell 2 was never a radiating cell
    stub = _stub(S, seed)
    PorousEvolutionMixin.refresh_evolution_fields(stub)
    got = stub.TS.emissivity.to_numpy()
    assert got[0] == pytest.approx(0.7, abs=1e-6)     # below the 450 K ramp start
    assert got[1] == pytest.approx(0.92, abs=1e-6)    # above 550 K
    assert got[3] == pytest.approx(0.7, abs=1e-6)


def test_unseeded_cells_stay_zero_the_mask_is_the_deposition_mask():
    S = np.array([1.0, 1.0, 0.0, 0.0])
    seed = np.array([0.6, 0.0, 0.6, 0.0])
    stub = _stub(S, seed)
    PorousEvolutionMixin.refresh_evolution_fields(stub)
    got = stub.TS.emissivity.to_numpy()
    assert got[1] == 0.0 and got[3] == 0.0, "refresh must not write outside the seed"
    assert got[0] == pytest.approx(0.92, abs=1e-6) and got[2] == pytest.approx(0.7, abs=1e-6)


def test_park_eq15_endpoints_are_what_the_configs_declare():
    """The config string and this numpy twin must agree at the ramp endpoints --
    otherwise the migration installs one law and the test checks another."""
    assert _eps15([300.0, 400.0]) == pytest.approx((0.7, 0.7), abs=1e-12)
    assert _eps15([550.0, 1500.0]) == pytest.approx((0.92, 0.92), abs=1e-12)
    assert _eps15([500.0]) == pytest.approx((0.81,), abs=1e-12)


def test_physical_temperature_comes_from_the_affine_map_not_Trange():
    """A4 : `Trange` is written only by the capacity setters
    (`set_solid_capacity_NASA7`), so a config that declares thermal properties
    with no capacity model leaves it at its `[0.0, 0.0]` constructor value.  The
    refresh used to build `t_phys` from that list, which pinned the UDF argument
    at 0 K for every cell -- `eps(T)` collapsed to the cold end of every ramp,
    silently.  Two legs:

    * honest: the canonical affine pair (v_ref 300, v_scale 2000) with
      `Trange = [0.0, 0.0]` (the A4 state) must still give eps(300) = 0.7 and
      eps(2300) = 0.92;
    * decoy: a `Trange` that disagrees with the affine pair must not move the
      answer.  An implementation that reads `Trange` again returns
      eps(1234 K) = 0.92 for the first cell and this leg goes red.
    """
    S = np.array([0.0, 1.0])
    seed = np.array([0.6, 0.6])

    honest = _stub(S, seed)
    PorousEvolutionMixin.refresh_evolution_fields(honest)
    assert honest.TS.emissivity.to_numpy() == pytest.approx((0.7, 0.92), abs=1e-6)

    decoy = _Stub(S, seed)
    decoy.TS = _TS(S, seed, Trange=(1234.0, 5678.0))
    PorousEvolutionMixin.refresh_evolution_fields(decoy)
    assert decoy.TS.emissivity.to_numpy() == pytest.approx((0.7, 0.92), abs=1e-6), (
        "the refresh read Trange instead of v_ref/v_scale (A4 regression)"
    )
