"""r^alpha 闭合代数——设计空间封闭的常驻回归门（纯 numpy，无 JIT）。

钉住两个已结案事实（CONTRIBUTING.md 圆柱闭合节 / 结案报告）：
  1. H = w·g 的纯位移 D2Q5 一步映射恒为
         dg = (dr^2/6)*(w*g)_rr/w + (dz^2/6)*g_zz
     （任意 w，机器精度）——输运层只实现平直扩散，几何全在权重里。
  2. 连续极限含势项 alpha(alpha-1)/r^2，仅 alpha in {0,1} 消失
     => 不存在给出纯圆柱算子的权重；柱坐标闭合必须活在流空间。

若有人改动标量流送/碰撞语义，此测试先红。
"""
import numpy as np

NR = 48
NZ = 48
DR = 1.0 / NR
DZ = 1.0 / NZ
R = 1.0 + (np.arange(NR) + 0.5) * DR      # 环面 r∈[1,2)，隔离算子恒等式
W5 = np.array([1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
SHIFTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
TAU = 0.55


def _lap(f, axis, h):
    """roll-pair 二阶差分（精确离散 Laplacian，含全部偶阶项）。"""
    return (np.roll(f, 1, axis) - 2.0 * f + np.roll(f, -1, axis)) / h ** 2


def _one_step(w, g):
    """纯位移 D2Q5 一步（静止平衡碰撞 + 周期回绕流送），返回浓度漂移 dg。"""
    pop = np.stack([w[:, None] * W5[q] * g for q in range(5)])
    total = pop.sum(axis=0)
    collided = pop - (pop - W5[:, None, None] * total[None]) / TAU
    streamed = np.stack(
        [np.roll(collided[q], SHIFTS[q], axis=(0, 1)) for q in range(5)]
    )
    return streamed.sum(axis=0) / w[:, None] - g


def test_one_step_map_is_plane_diffusion_of_wg():
    """事实1：任意权重下，一步漂移 = (DR^2/6)*(w g)_rr/w + (DZ^2/6)*g_zz。"""
    rng = np.random.default_rng(11)
    worst = 0.0
    for alpha in (0.0, 0.5, 0.75, 1.0):
        w = R ** alpha
        for _ in range(6):
            g = np.zeros((NR, NZ))
            for _k in range(6):
                kr = int(rng.integers(1, 8))
                kz = int(rng.integers(1, 5))
                phase_r = rng.uniform(0.0, 2.0 * np.pi)
                phase_z = rng.uniform(0.0, 2.0 * np.pi)
                g = g + 0.3 * np.sin(
                    2.0 * np.pi * kr * (R[:, None] - 1.0) + phase_r
                ) * np.cos(
                    2.0 * np.pi * kz * np.arange(NZ)[None, :] / NZ + phase_z
                )
            dg = _one_step(w, g)
            wg = w[:, None] * g
            pred = (DR ** 2 / 6.0) * _lap(wg, 0, DR) / w[:, None] \
                + (DZ ** 2 / 6.0) * _lap(g, 1, DZ)
            box = (slice(6, -6), slice(6, -6))
            scale = float(np.abs(dg[box]).max())
            if scale <= 0.0:
                continue
            worst = max(
                worst, float(np.abs((dg - pred)[box]).max()) / scale
            )
    assert worst < 1e-12, f"一步映射偏离封闭解 {worst:.2e}"


def test_cylindrical_potential_is_unavoidable():
    """事实2：常数模隔离势项。alpha=1（线性 w）无势；alpha=1/2（√r·g 猜想）
    必然出现负的体汇（−1/(4r^2)）——圆柱闭合不可由重加权达成。"""
    core = slice(2, NR - 2)          # 排除环面接缝行（w 在 wrap 处跳变）
    lin = _one_step(R ** 1.0, np.ones((NR, NZ)))[core].mean(axis=1)
    assert float(np.abs(lin).max()) < 1e-14, "线性 w 内部不应有势项"
    sink = _one_step(R ** 0.5, np.ones((NR, NZ))).mean(axis=1)[core]
    assert float(sink.max()) < 0.0, "√r 权重的势项应为汇（负）"
    assert float(np.abs(sink).max()) > 1e-6, "体汇幅值异常小"
    theory = -(DR ** 2 / 6.0) * 0.25 / R ** 2
    dev = float(np.abs(sink - theory[core]).max()) / float(np.abs(theory).max())
    assert dev < 5e-3, f"体汇偏离 alpha(alpha-1)/r^2 预测 {dev:.2e}"
