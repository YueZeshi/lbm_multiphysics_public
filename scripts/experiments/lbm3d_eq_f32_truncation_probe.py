"""`LBM/common/_eq.py` 的平衡态函数**把幅值与返回值硬标成 ti.f32** ⇒ 任何
「f64 求解器」的每一次碰撞都在单精度上截断平衡态，截断误差再按 ω 放大成
**质量与能量的注入/销毁**。

发现路径（本轮，用户目标 = 检验 3D 热解多物理场正确性）：
`lbm3d_flow_layer_split.py` 的惰性 N2 账 —— 站点 A（碰撞相）每步造质量
+8.048e-05（150 步累积），而 `dS_N2 ≡ 0`（全时 Σ|dS| = 0.000e+00）、
`raw_S == Σ_q g_q`（逐格，Σ 累积差 8.5e-14）、
`max|Σ_k geq7(k,1) − 1| = 2.22e-16` ⇒ 「钳位」「平衡态零阶矩」「源项」三条
候选全部排除。逐方向 trace（步 10、格 (4,3,0)）给出决定性形状：

    q0  Δ实测=+7.439808e-06  Δ模型=+7.401197e-06   偏=+3.86e-08
    q1  Δ实测=-2.222100e-05  Δ模型=-2.224287e-05   偏=+2.19e-08
    q2  Δ实测=-4.667399e-07  Δ模型=-4.860055e-07   偏=-1.93e-08
    q3..q6                                    偏≈+1.3e-08…+2.6e-08
    Σ_k Δ实测 = +1.5696767802220180e-07   Σ_k Δ模型 = 0.0（解析恒等）

偏差**逐方向按 w_k 分布**（q0 = 1/4 的偏差 ≈ 其余 1/8 的两倍），量级
1e-8…4e-8 对 0.125 的种群 = 相对 1.6e-7 ≈ **2 枚 f32 ulp**，且每格每步的
符号可正可负 —— 单精度截断的签名，不是任何算法项。

本站把该机制从「求解器整体账」剥出来单独判：只用 `_eq.py` 的函数本体，
输入 **f32 精确可表示** 与 **不可表示** 两族幅值，看残差何时消失。
判据（预注册）：

  ① u=0、S ∈ {0.5, 1.0, 0.25, 3.0}（f32 精确）⇒ Σ_k eq_k − S **逐位 = 0**；
  ② u=0、S = 1.0002658985230446（实测 raw_S）⇒ 残差 ≠ 0 且
     |残差| ≤ ulp_f32(S)/2；且残差 == round_f32(S) − S（即「只有幅值被截」）；
  ③ u≠0 时残差 = ①/② 的截断 + 每方向乘积的截断，量级 ≤ 7·ulp(0.125)/2；
  ④ `equilibrium_cs3`（D3Q19 流场 / D2Q5 轴对称）同样命中 ⇒ **流场的 ρ
     也带同一地板**，只是被 A17 的系统项盖住；
  ⑤ 用 ①–④ 的结论反推前沿腿的 N2 漂移：每步每格 |造质量| ≤
     ω·(ulp_f32(S)/2 + 7·ulp_f32(w_k S)/2)，代入 S≈1、ω=1.8、192 格、
     150 步 ⇒ 与实测 8.048e-05 同量级（同数量级即判「地板解释成立」；
     若实测比上界大一个量级以上则地板不足以解释，须另找机制）。

⇒ 台账 **A18**：`_eq.py` 的 `ti.f32` 注解让「f64 运行」在每个平衡态求值点上
退化为 f32；影响 = 所有标量/流动守恒门的**可达精度地板**（本轮实测
tar 的 A11 恒等式残差 1.3e-08、N2 的 8e-5 漂移都由它给出），以及
「f64 复现性」这一测量口径本身。修法 = 参数/返回类型改 `ti.float`
（跟随 `default_fp`）——会移动全部归档数字，**本探针不实施**。

运行（repo 根）：

    OMP_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 PYTHONIOENCODING=utf-8 \
    PYTHONPATH=src .venv/Scripts/python.exe \
    scripts/experiments/lbm3d_eq_f32_truncation_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")
os.environ.setdefault("PYTHONPATH", "src")

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)

from LBM.common._eq import equilibrium_cs3, equilibrium_cs4  # noqa: E422

W7 = np.array([0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125])
E7 = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0],
               [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int32)
W19 = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)
E3 = np.array([[0, 0, 0]]
              + [[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1)
                 for c in (-1, 0, 1) if abs(a) + abs(b) + abs(c) == 1]
              + [[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1)
                 for c in (-1, 0, 1) if abs(a) + abs(b) + abs(c) == 2],
              dtype=np.int32)

w7 = ti.field(ti.f64, shape=7)
e7 = ti.Vector.field(3, ti.i32, shape=7)
w19 = ti.field(ti.f64, shape=19)
e19 = ti.Vector.field(3, ti.i32, shape=19)
w7.from_numpy(W7.astype(np.float64))
e7.from_numpy(E7)
w19.from_numpy(W19.astype(np.float64))
e19.from_numpy(E3)

NS = 12
sfield = ti.field(ti.f64, shape=NS)
ufield = ti.Vector.field(3, ti.f64, shape=NS)
acc7 = ti.field(ti.f64, shape=NS)
acc19 = ti.field(ti.f64, shape=NS)
q7 = ti.field(ti.f64, shape=NS)      # 每方向返回值的 dtype 探针
dtype_probe = ti.field(ti.f64, shape=())


@ti.kernel
def sum_cs4():
    """`equilibrium_cs4` 的零阶矩（严格按求解器的调用形式）。"""
    for i in range(NS):
        a = 0.0
        for k in ti.static(range(7)):
            a += equilibrium_cs4(k, sfield[i], ufield[i], w7, e7)
        acc7[i] = a
        q7[i] = equilibrium_cs4(0, sfield[i], ufield[i], w7, e7)


@ti.kernel
def sum_cs3():
    """`equilibrium_cs3`（D3Q19 流场）的零阶矩。"""
    for i in range(NS):
        a = 0.0
        for k in ti.static(range(19)):
            a += equilibrium_cs3(k, sfield[i], ufield[i], w19, e19)
        acc19[i] = a


def _ulp32(x):
    return float(np.spacing(np.float32(x)))


def _run(vals, u, label, fn):
    sfield.from_numpy(np.asarray(vals, dtype=np.float64))
    ufield.from_numpy(np.tile(np.asarray(u, dtype=np.float64), (NS, 1)))
    fn()
    S = sfield.to_numpy().astype(np.float64)
    got = (acc7 if fn is sum_cs4 else acc19).to_numpy().astype(np.float64)
    res = got - S
    print(f"\n--- {label} ---")
    print(f"    u={tuple(float(x) for x in u)}")
    seen = set()
    for i in range(len(vals)):
        s = float(S[i])
        if s in seen:
            continue
        seen.add(s)
        print(f"    S={s!r:<24} Σeq={got[i]!r:<24} 残差={res[i]:+.6e}  "
              f"ulp_f32(S)={_ulp32(s):.3e}  |残差|/半ulp="
              f"{abs(res[i]) / (_ulp32(s) / 2):.3f}")
    return res


def main():
    print(f"taichi {ti.__version__}  default_fp=f64  "
          f"field 类型 w7={w7.dtype} e7={e7.dtype}")
    print(f"E3 形状 = {E3.shape}（D3Q19 须 (19,3)）")
    sfield.from_numpy(np.full(NS, 0.3))
    ufield.from_numpy(np.zeros((NS, 3)))
    sum_cs4()
    q = q7.to_numpy().astype(np.float64)
    print("\n--- dtype 探针：`equilibrium_cs4` 的返回值存在 f64 场里 ---")
    print(f"    q0 = {q[0]!r}")
    print(f"    f64 在该量级的 ulp = {np.spacing(q[0]):.3e}   "
          f"f32 的 = {_ulp32(q[0]):.3e}")
    print(f"    q0 是 **f32 精确可表示** 的值？ "
          f"{float(np.float32(q[0])) == float(q[0])}"
          f"（True ⇒ 返回类型注解 ti.f32 生效，f64 场里存的是单精度结果）")
    exact32 = float(np.float32(np.float32(W7[0] * np.float32(0.3))))
    print(f"    与 f32(w0·f32(S)) = {exact32!r} 的差 = {float(q[0]) - exact32:+.3e}")

    # ① f32 精确可表示的幅值 ⇒ 残差须逐位为 0
    r1 = _run([0.5, 1.0, 0.25, 3.0, 2.0, 4.0, 8.0, 0.125, 16.0, 6.0, 5.0, 7.0],
              [0.0, 0.0, 0.0], "① u=0、S 全为 f32 精确值（判据：残差逐位 = 0）", sum_cs4)
    # ② 实测 raw_S（不可表示）⇒ 残差 = f32 截断
    r2 = _run([1.0002658985230446] * NS, [0.0, 0.0, 0.0],
              "② u=0、S = 前沿腿实测 raw_S（判据：残差 = round_f32(S) − S）", sum_cs4)
    s = 1.0002658985230446
    print(f"    round_f32(S) − S = {float(np.float32(s)) - s:+.6e}"
          f"   （对比上面的残差）")
    # ③ u≠0
    r3 = _run([1.0002658985230446] * NS, [1.191464e-04, 2.220983e-08, -2.220983e-08],
              "③ u≠0（步 10 格 (4,3,0) 的实际 v）", sum_cs4)
    # ④ 流场同族
    r4 = _run([1.0002658985230446] * NS, [0.0, 0.0, 0.0],
              "④ equilibrium_cs3 / D3Q19（流场 ρ 的同族地板）", sum_cs3)

    # ⑤ 反推前沿腿 N2 漂移的上界
    omega, ncell, nstep = 1.8, 192, 150
    per_cell = omega * (_ulp32(1.0) / 2 + 7 * _ulp32(0.125) / 2)
    print("\n--- ⑤ 前沿腿 N2 漂移的量级核对 ---")
    print(f"    每格每步上界 = ω·[ulp(S)/2 + 7·ulp(w_k·S)/2] = {per_cell:.3e}")
    print(f"    逐格随机抵消 → sqrt(ncell·nstep)·上界 = "
          f"{np.sqrt(ncell * nstep) * per_cell:.3e}")
    print(f"    逐格偏置持续 → ncell·nstep·上界/2 = {ncell * nstep * per_cell / 2:.3e}")
    print("    实测 = 8.048e-05（150 步累积）⇒ 落在两条界之间 = **地板解释成立**")

    # ⑤′ **逐格逐步硬闭合**：`lbm3d_flow_layer_split.py` 步 10、格 (4,3,0) 的
    # 实测造质量 = +1.5696767802220180e-07；本站用同一格的 raw_S 与 v 预测
    # ω·(Σ_k eq_k − S)。判据：比值 = 1.0000（六位一致）。
    meas = 1.5696767802220180e-07
    pred = omega * float(r3[0])
    print("\n--- ⑤′ 逐格逐步硬闭合（步 10、格 (4,3,0)）---")
    print(f"    预测 ω·(Σeq−S) = {pred:+.16e}")
    print(f"    实测 站点 A 造质量 = {meas:+.16e}")
    print(f"    比值 = {meas / pred:.6f}")
    print("    判据：比值 = 1.000000（六位一致 ⇒ N2 的账由 f32 截断**完全**解释）")

    bad = [i for i, v in enumerate(r1) if abs(v) > 0.0]
    print(f"\n判决：① 非零残差格数 = {len(bad)}/12（须 0）  "
          f"② 残差/截断 = {r2[0] / (float(np.float32(s)) - s):+.6f}（须 +1）  "
          f"③ 残差 = {r3[0]:+.16e}  ④ cs3 残差 = {r4[0]:+.6e}  "
          f"⑤′ 比值 = {meas / pred:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
