"""test_mrt_D2Q9_matrix.py — D2Q9 MRT 矩阵验证。

验证 inlined MRT 变换/逆变换矩阵的正交性（M @ invM = I）。
同时验证旧（错误）系数的差异，防止回归。
"""

import numpy as np

# Reference D2Q9 M matrix (d'Humieres 2002)
_REF_M = np.array(
    [
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
        [-4, -1, -1, -1, -1, 2, 2, 2, 2],
        [4, -2, -2, -2, -2, 1, 1, 1, 1],
        [0, 1, 0, -1, 0, 1, -1, -1, 1],
        [0, -2, 0, 2, 0, 1, -1, -1, 1],
        [0, 0, 1, 0, -1, 1, 1, -1, -1],
        [0, 0, -2, 0, 2, 1, -1, 1, -1],
        [0, 1, -1, 1, -1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, -1, 1, -1],
    ],
    dtype=np.float64,
)


def _build_new_invM():
    """Reconstruct the new (correct) inlined invM."""
    invM = np.zeros((9, 9), dtype=np.float64)
    for j in range(9):
        m = np.zeros(9)
        m[j] = 1.0
        f = np.zeros(9)
        f[0] = (1.0 / 9.0) * m[0] - (1.0 / 9.0) * m[1] + (1.0 / 9.0) * m[2]
        f[1] = (
            (1.0 / 9.0) * m[0]
            - (1.0 / 36.0) * m[1]
            - (1.0 / 18.0) * m[2]
            + (1.0 / 6.0) * m[3]
            - (1.0 / 6.0) * m[4]
            + (1.0 / 4.0) * m[7]
        )
        f[2] = (
            (1.0 / 9.0) * m[0]
            - (1.0 / 36.0) * m[1]
            - (1.0 / 18.0) * m[2]
            - (1.0 / 4.0) * m[6]
            - (1.0 / 4.0) * m[7]
            + (1.0 / 4.0) * m[8]
        )
        f[3] = (
            (1.0 / 9.0) * m[0]
            - (1.0 / 36.0) * m[1]
            - (1.0 / 18.0) * m[2]
            - (1.0 / 6.0) * m[3]
            + (1.0 / 6.0) * m[4]
            + (1.0 / 4.0) * m[7]
        )
        f[4] = (
            (1.0 / 9.0) * m[0]
            - (1.0 / 36.0) * m[1]
            - (1.0 / 18.0) * m[2]
            + (1.0 / 4.0) * m[6]
            - (1.0 / 4.0) * m[7]
            - (1.0 / 4.0) * m[8]
        )
        f[5] = (
            (1.0 / 9.0) * m[0]
            + (1.0 / 18.0) * m[1]
            + (1.0 / 36.0) * m[2]
            + (1.0 / 6.0) * m[3]
            + (1.0 / 12.0) * m[4]
            + (1.0 / 4.0) * m[5]
            + (1.0 / 8.0) * m[6]
            + (1.0 / 8.0) * m[8]
        )
        f[6] = (
            (1.0 / 9.0) * m[0]
            + (1.0 / 18.0) * m[1]
            + (1.0 / 36.0) * m[2]
            - (1.0 / 6.0) * m[3]
            - (1.0 / 12.0) * m[4]
            + (1.0 / 4.0) * m[5]
            + (1.0 / 8.0) * m[6]
            - (3.0 / 8.0) * m[8]
        )
        f[7] = (
            (1.0 / 9.0) * m[0]
            + (1.0 / 18.0) * m[1]
            + (1.0 / 36.0) * m[2]
            - (1.0 / 6.0) * m[3]
            - (1.0 / 12.0) * m[4]
            - (1.0 / 4.0) * m[5]
            - (1.0 / 8.0) * m[6]
            + (3.0 / 8.0) * m[8]
        )
        f[8] = (
            (1.0 / 9.0) * m[0]
            + (1.0 / 18.0) * m[1]
            + (1.0 / 36.0) * m[2]
            + (1.0 / 6.0) * m[3]
            + (1.0 / 12.0) * m[4]
            - (1.0 / 4.0) * m[5]
            - (1.0 / 8.0) * m[6]
            - (1.0 / 8.0) * m[8]
        )
        invM[:, j] = f
    return invM


def _build_old_invM():
    """Reconstruct the old (incorrect) inlined invM for regression reference."""
    invM = np.zeros((9, 9), dtype=np.float64)
    for j in range(9):
        m = np.zeros(9)
        m[j] = 1.0
        f = np.zeros(9)
        f[0] = (1.0 / 9.0) * m[0] - (1.0 / 9.0) * m[1] + (1.0 / 9.0) * m[2]
        f[1] = (
            (1.0 / 9.0) * m[0]
            - (1.0 / 36.0) * m[1]
            - (1.0 / 18.0) * m[2]
            + (1.0 / 6.0) * m[3]
            - (1.0 / 6.0) * m[4]
            + (1.0 / 4.0) * m[7]
        )
        # OLD: wrong m4 coefficient + wrong m6 term
        f[2] = (
            (1.0 / 9.0) * m[0]
            - (1.0 / 36.0) * m[1]
            - (1.0 / 18.0) * m[2]
            + (1.0 / 6.0) * m[3]
            + (1.0 / 12.0) * m[4]
            - (1.0 / 4.0) * m[6]
            - (1.0 / 4.0) * m[7]
        )
        f[3] = (
            (1.0 / 9.0) * m[0]
            - (1.0 / 36.0) * m[1]
            - (1.0 / 18.0) * m[2]
            - (1.0 / 6.0) * m[3]
            + (1.0 / 6.0) * m[4]
            + (1.0 / 4.0) * m[7]
        )
        # OLD: wrong m4 coefficient
        f[4] = (
            (1.0 / 9.0) * m[0]
            - (1.0 / 36.0) * m[1]
            - (1.0 / 18.0) * m[2]
            - (1.0 / 6.0) * m[3]
            - (1.0 / 12.0) * m[4]
            + (1.0 / 4.0) * m[6]
            - (1.0 / 4.0) * m[7]
        )
        # OLD: wrong m3, m4 coefficients
        f[5] = (
            (1.0 / 9.0) * m[0]
            + (1.0 / 18.0) * m[1]
            + (1.0 / 36.0) * m[2]
            + (1.0 / 12.0) * m[3]
            + (1.0 / 24.0) * m[4]
            + (1.0 / 4.0) * m[5]
            + (1.0 / 8.0) * m[6]
            + (1.0 / 4.0) * m[8]
        )
        # OLD: wrong m3, m4 coefficients
        f[6] = (
            (1.0 / 9.0) * m[0]
            + (1.0 / 18.0) * m[1]
            + (1.0 / 36.0) * m[2]
            - (1.0 / 4.0) * m[3]
            - (1.0 / 8.0) * m[4]
            + (1.0 / 4.0) * m[5]
            + (1.0 / 8.0) * m[6]
            - (1.0 / 4.0) * m[8]
        )
        # OLD: wrong m3, m4 coefficients
        f[7] = (
            (1.0 / 9.0) * m[0]
            + (1.0 / 18.0) * m[1]
            + (1.0 / 36.0) * m[2]
            - (1.0 / 12.0) * m[3]
            - (1.0 / 24.0) * m[4]
            - (1.0 / 4.0) * m[5]
            - (1.0 / 8.0) * m[6]
            + (1.0 / 4.0) * m[8]
        )
        # OLD: wrong m3, m4 coefficients
        f[8] = (
            (1.0 / 9.0) * m[0]
            + (1.0 / 18.0) * m[1]
            + (1.0 / 36.0) * m[2]
            + (1.0 / 4.0) * m[3]
            + (1.0 / 8.0) * m[4]
            - (1.0 / 4.0) * m[5]
            - (1.0 / 8.0) * m[6]
            - (1.0 / 4.0) * m[8]
        )
        invM[:, j] = f
    return invM


def test_mrt_D2Q9_new_roundtrip():
    """新（正确）系数：M @ invM = I，精度 < 1e-7。"""
    invM = _build_new_invM()
    roundtrip = _REF_M @ invM
    err = float(np.max(np.abs(roundtrip - np.eye(9))))
    assert err < 1e-7, f"New coefficients: M @ invM error = {err:.2e}"


def test_mrt_D2Q9_old_roundtrip_fails():
    """旧（错误）系数：M @ invM ≠ I，误差 > 0.01（验证修正的必要性）。"""
    invM = _build_old_invM()
    roundtrip = _REF_M @ invM
    err = float(np.max(np.abs(roundtrip - np.eye(9))))
    assert err > 0.01, (
        f"Old coefficients unexpectedly accurate: error = {err:.2e}. "
        "If this passes, the 'old' coefficients may have been updated."
    )


def test_mrt_D2Q9_matches_collision_module():
    """验证 _collision.py 中的 inlined 矩阵与参考一致。

    NOTE: _verify_inlined_matrices() was removed from _collision.py as dead code
    cleanup (commit 7036f41). The source matrices are now verified by
    test_source_mrt_transform_matches_reference, which directly imports
    mrt_transform_D2Q9 from the source module and compares the extracted
    matrix against the standard d'Humieres reference (catches source bugs;
    test_mrt_D2Q9_new_roundtrip uses independently rebuilt matrices and
    cannot).
    """
    import warnings

    warnings.warn(
        "_verify_inlined_matrices() removed from _collision.py. "
        "Source matrix correctness is verified by "
        "test_source_mrt_transform_matches_reference.",
        stacklevel=2,
    )


def test_source_mrt_transform_matches_reference():
    """直接导入源码 mrt_transform_D2Q9 提取 M 并与标准参考比对 (回归).

    历史背景: 源码 m6(qy) 行的 f7/f8 符号写反 (f5-f6-f7+f8 而非标准
    d'Humieres 的 f5-f6+f7-f8), 导致 M @ invM 不互逆 (误差 1.0)。
    既有测试 (test_mrt_D2Q9_new_roundtrip 等) 用独立重建的矩阵, 未导入
    源码函数, 故未捕获该缺陷; test_mrt_D2Q9_matches_collision_module 亦
    已退化为仅 warning。本测试直接调用源码 @ti.func, 锁定修复。
    """
    import taichi as ti

    from LBM.LBM2D import _collision as collision

    ti.init(arch=ti.cpu)

    M_src = np.zeros((9, 9), dtype=np.float64)

    @ti.kernel
    def _extract_M(j: ti.i32, out: ti.types.ndarray(dtype=ti.f64, ndim=2)):
        f = ti.Vector([0.0] * 9)
        f[j] = 1.0
        m = collision.mrt_transform_D2Q9(f, ti.f32)
        for q in ti.static(range(9)):
            out[q, j] = m[q]

    for j in range(9):
        _extract_M(j, M_src)

    err = float(np.max(np.abs(M_src - _REF_M)))
    assert err < 1e-14, (
        f"source mrt_transform_D2Q9 matrix deviates from standard d'Humieres "
        f"reference: max|M_src - M_ref| = {err:.2e}"
    )
