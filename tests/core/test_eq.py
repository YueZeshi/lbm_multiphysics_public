"""_eq.py 共享平衡态函数单元测试 —— F4。 重写：本文件原先整体 `pytestmark = pytest.mark.skip`，理由写
「Ti 对独立 field 索引的限制」，唯一测试体是 `pass`。**该理由已不成立**：把
`equilibrium_cs3` 放进 `@ti.kernel` 里对 9 个方向逐个求值可以正常编译并执行，且
rest 态与解析值 `w_i * rho` **逐位相同**（max|diff| = 0.000e+00，探针
`_tmp/eq_probe.py`）。按仓规「门在给出绿判据之前先自证读到了东西」，占位 skip 换成
真判据；判据取平衡态的**定义性质**（密度守恒 + 动量守恒），不钉分量约定——原文件两条
`xfail(reason="... convention differs")` 正是栽在调用形状上（同族更正见
`tests/core/test_math.py`）。

本文件同时钉住一条**实测出来的契约**：`equilibrium_cs3` 把 `cs² = 1/3`
**写死**在展开式里，而不是从传入的 `w`/`e` 反推。平面 9 速度集（Σ w e e = 1/3·I）
因此逐项守恒；7 速度集（D3Q7，Σ w e e = 1/4·I）必然留下 `rho·(1 − 0.375|u|²)`
的量级缺口——那是 1/3 与 1/4 之差，不是 bug。把这条写成断言，是为了让「把 helper
改成通用 cs²」的人立刻看见调用侧要一起改。

⚠ 两条实测教训（本文件第一版各踩一次，都不是被测代码的问题）：
① 不要按标量调用 `vectors_to_euler` 式的多向量 API（见 test_math.py），也不要用
   平面速度集去测 3 分量动量——`u_z ≠ 0` 而 stencil 无 z 方向时，`Σ feq e_z` 必然为 0。
② **不要在测试模块的 import 期建 Taichi field**：`tests/conftest.py` 有一个 autouse
   session fixture 会 `ti.init`，「import 期先 init + 建 field」再「conftest 再 init」
   会让先那批 field 的运行时句柄失效，表现为 kernel launch 上的
   `Windows fatal exception: access violation`（exit −1073741819），而不是可读的断言失败。
   现按仓内约定把 field 创建挪进测试体（kernel 收 `ti.template()` 形参）。
"""

import numpy as np
import taichi as ti

from LBM.common._eq import equilibrium_cs3

_E9_DATA = [
    [0, 0, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [1, 1, 0],
    [-1, 1, 0],
    [1, -1, 0],
    [-1, -1, 0],
]
_W9_DATA = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36]
_E7_DATA = [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
_W7_DATA = [1 / 4, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8]

_RHO = 1.3
# 平面速度：9 速度集是 x-y 平面 stencil（全部 e_i,z = 0），动量腿必须用 u_z = 0。
_U2 = np.array([0.10, -0.05, 0.0], dtype=np.float64)
# 含 z 的 3D 速度：只用于与本 helper 的 cs²=1/3 约定做对照。
_U3 = np.array([0.10, -0.05, 0.02], dtype=np.float64)


@ti.kernel
def _fill_feq(rho: ti.f32, ux: ti.f32, uy: ti.f32, uz: ti.f32,
              n: ti.template(), w: ti.template(), e: ti.template(), f: ti.template()):
    u = ti.Vector([ux, uy, uz])
    for i in ti.static(range(n)):
        f[i] = equilibrium_cs3(i, rho, u, w, e)


def _feq(rho: float, u, e_data, w_data) -> np.ndarray:
    """按仓内约定在**测试体内**建 field（import 期不建，见模块 docstring 教训②）。"""
    n = len(w_data)
    e = ti.Vector.field(3, dtype=ti.f32, shape=(n))
    w = ti.field(dtype=ti.f32, shape=(n))
    f = ti.field(dtype=ti.f32, shape=(n))
    for i in range(n):
        e[i] = ti.Vector(e_data[i])
        w[i] = w_data[i]
    _fill_feq(rho, float(u[0]), float(u[1]), float(u[2]), n, w, e, f)
    return f.to_numpy()


def test_rest_state_matches_wi_times_rho():
    """u = 0 时 feq_i 必须恰是 w_i * rho（本腿是「有内容」的自证）。"""
    got = _feq(2.0, (0.0, 0.0, 0.0), _E9_DATA, _W9_DATA)
    exp = (np.array(_W9_DATA, dtype=np.float32) * np.float32(2.0)).astype(np.float32)
    assert np.max(np.abs(got - exp)) == 0.0, (got, exp)


def test_planar_equilibrium_conserves_density():
    """Σ_i feq_i = rho（平面速度 + 9 速度集，二次项正好相消）。"""
    got = _feq(_RHO, _U2, _E9_DATA, _W9_DATA)
    assert abs(float(got.sum()) - _RHO) < 3e-6, (got.sum(), _RHO)


def test_planar_equilibrium_conserves_momentum():
    """Σ_i feq_i e_i = rho * u（平面两条分量分别判；z 分量恒 0，故不在此列）。"""
    got = _feq(_RHO, _U2, _E9_DATA, _W9_DATA)
    mom = np.array(_E9_DATA, dtype=np.float32).T @ got
    exp = np.float32(_RHO) * _U2.astype(np.float32)
    assert np.max(np.abs(mom - exp)) < 1e-6, (mom, exp)
    assert abs(float(mom[2])) < 1e-9, mom


def test_helper_assumes_cs2_is_one_third():
    """契约：cs² = 1/3 写死在展开式里，不由传入的 w/e 反推。

    D3Q7 的二阶矩是 `Σ w e e = (1/4)·I`（不是 1/3）⇒ 二次项不相消，
    `Σ feq = rho·(1 + (4.5/4 − 1.5)|u|²) = rho·(1 − 0.375|u|²)`。
    这条断言把该约定钉住：谁把 helper 改成通用 cs²，这里会红，提醒他同步检查调用侧。
    """
    got = _feq(_RHO, _U3, _E7_DATA, _W7_DATA)
    u2 = float(_U3 @ _U3)
    exp = _RHO * (1.0 - 0.375 * u2)
    assert abs(float(got.sum()) - exp) < 3e-6, (got.sum(), exp)


def test_equilibrium_is_linear_in_rho():
    """已知的解析性质：同 u 下 feq 对 rho 一次齐次（成比例）。"""
    a = _feq(1.0, _U3, _E9_DATA, _W9_DATA)
    b = _feq(2.5, _U3, _E9_DATA, _W9_DATA)
    assert np.max(np.abs(b - 2.5 * a)) < 1e-6, (a, b)
