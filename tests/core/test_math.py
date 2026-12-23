"""test_math.py — 数学工具单元测试。"""

from __future__ import annotations

import math

import numpy as np

from LBM.util import math as lbmm


class TestVectorToEuler:
    """向量转欧拉角工具。：本类原来两条腿挂 `xfail(reason="vectors_to_euler convention
    differs")`，但**那个成因从未被执行过**——它们按标量调用
    `vectors_to_euler(1.0, 0.0, 0.0)`，而签名是 `(v1, v2, seq, degrees)` 两个向量：
    于是 `v2 = 0.0` 命中 `np.linalg.norm(v2) == 0` 的早退分支，恒返回 `np.zeros(3)`，
    断言必然失败。红的原因是调用形状，不是约定。现按真契约（把 v1 转到 v2）重写，
    并用 `Rotation.from_euler(...).apply(v1) == v2` 的往返判据，不钉任何分量约定。
    """

    def test_zero_vector_returns_zeros(self):
        """任一输入为零向量时返回 (0, 0, 0)（不抛、不 NaN）。"""
        for v1, v2 in (((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
                       ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0))):
            assert np.allclose(lbmm.vectors_to_euler(v1, v2), [0.0, 0.0, 0.0]), (v1, v2)

    def test_same_direction_returns_zeros(self):
        """同向（含长度不同）走特例分支，返回 (0, 0, 0)。"""
        assert np.allclose(lbmm.vectors_to_euler([1.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
                           [0.0, 0.0, 0.0])

    def test_rotates_x_to_y_round_trip(self):
        """x→y 的欧拉角必须真的把 x 转到 y（不假设分量约定）。"""
        from scipy.spatial.transform import Rotation

        eul = lbmm.vectors_to_euler([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        got = Rotation.from_euler("zyx", eul).apply([1.0, 0.0, 0.0])
        assert np.allclose(got, [0.0, 1.0, 0.0], atol=1e-9), (eul, got)

    def test_rotates_x_to_z_round_trip(self):
        """x→z（另一条非共线路径，覆盖一般分支的轴叉乘）。"""
        from scipy.spatial.transform import Rotation

        eul = lbmm.vectors_to_euler([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        got = Rotation.from_euler("zyx", eul).apply([1.0, 0.0, 0.0])
        assert np.allclose(got, [0.0, 0.0, 1.0], atol=1e-9), (eul, got)

    def test_opposite_direction_reverses(self):
        """反向是最难的特例（叉乘退化，需换轴），必须仍然精确反向。"""
        from scipy.spatial.transform import Rotation

        eul = lbmm.vectors_to_euler([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0])
        got = Rotation.from_euler("zyx", eul).apply([1.0, 0.0, 0.0])
        assert np.allclose(got, [-1.0, 0.0, 0.0], atol=1e-9), (eul, got)

    def test_direction_to_euler_matches_vectors_to_euler(self):
        """`direction_to_euler` 是 (0,0,1)→目标 的别名，两者必须逐值一致。"""
        assert np.allclose(
            lbmm.direction_to_euler(0.0, 1.0, 0.0),
            lbmm.vectors_to_euler([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        )


class TestClamp:
    """数值范围限制。"""

    def test_clamp_below_min(self):
        assert lbmm.clamp(0.5, 1.0, 2.0) == 1.0

    def test_clamp_above_max(self):
        assert lbmm.clamp(3.0, 1.0, 2.0) == 2.0

    def test_clamp_within_range(self):
        assert lbmm.clamp(1.5, 1.0, 2.0) == 1.5


class TestUtilityFunctions:
    """通用工具函数。"""

    def test_safe_div_nonzero(self):
        """非零除数应正常计算。"""
        result = lbmm.safe_div(6.0, 2.0)
        assert math.isclose(result, 3.0)

    def test_safe_div_zero_denominator(self):
        """零除数应返回零（而非 NaN 或异常）。"""
        result = lbmm.safe_div(1.0, 0.0)
        assert result == 0.0

    def test_safe_div_both_zero(self):
        """0/0 应返回零。"""
        result = lbmm.safe_div(0.0, 0.0)
        assert result == 0.0
