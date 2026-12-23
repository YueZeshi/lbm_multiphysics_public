"""高阻爆发通道追踪：δ=0.5 格那腿到底是谁先长起来（rho / uz / ur），住在哪一行。

判据用途：决定「指数动量交换」能不能治它——
  * 若 uz（被阻力直接作用的那个分量）先长、且增长率 ~ 离散阻尼率与 β 的差
    => 是阻力时间积分的欠阻尼（指数积分器对症）；
  * 若 rho 或 ur 先长、增长率与 β 无关 => 是壁/轴闭合在跨不到一格的速度
    梯度上的动量记账，指数积分器不治此症。

mode（第 1 位置参数；全部显式钉时间积分腿，不吃缺省）：
  `off` 代数基线 · `exp` 精确指数 · `seed`/`seed_alg` derived 速度 ⊕ 代数
  · `seed_exp` derived 速度 ⊕ 精确指数 · `axisphys` 轴行掩码（仅代数可达）
  · `factor` 一步实际映射表（不跑长程）
用法：`python scripts/experiments/ax_porous_high_beta_blowup_trace.py <mode> <δ格> <步数>`
"""
import logging
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import taichi as ti

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
logging.basicConfig(level=logging.CRITICAL)

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

ti.init(arch=ti.cpu, offline_cache=True)

NR, NZ = 16, 16
NU = 0.2
ACC = 1e-4
EPS = 0.5
MODE = sys.argv[1] if len(sys.argv) > 1 else "off"
DELTA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5   # 边界层格子数
DC = 1.0 / (DELTA ** 2 * EPS)        # delta = sqrt(nu/beta) cells => beta = nu/delta^2
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1500

if MODE == "factor":
    # 一步实际映射：代数解 = Padé (1-b/2)/(1+b/2)（b>2 变负 = 反射而非耗散），
    # 指数支 = exp(-b)。探针在核心格、只走 1 步（sqrt(nu*t)<1 格，壁影响未到）。
    print(f"{'beta':>6} {'exp(-b)':>9} {'pade':>9} {'alg 实测':>10} {'exp 实测':>10}")
    for bt in (0.2, 0.8, 2.0, 8.0):
        dc_i = bt / (EPS * NU)
        row = [bt, np.exp(-bt), (1 - bt / 2) / (1 + bt / 2)]
        for ex in (False, True):
            s = LBM2DAxialSolver(Lx=19.0, Ly=20.0, nz=20, dx=1.0, dt=1.0,
                                 isPoro=True,
                                 streaming_model=STREAMING_MODEL.AB,
                                 collision_model=COLLISION_MODEL.BGK)
            s.eos = 1
            s.visco = NU
            s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
            s.solid.fill(1.0 - EPS)
            s.coefDarcy.fill(dc_i)
            s.coefForchheimer.fill(0.0)
            s.rho.fill(1.0)
            for i in range(s.nr):
                for j in range(s.nz):
                    s.v_raw[i, j] = ti.Vector([0.0, 0.02, 0.0])
                    s.v[i, j] = ti.Vector([0.0, 0.02, 0.0])
            s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
            # 两列一律显式钉位，不吃缺省：`darcyExactIntegrator` 的缺省朝向在
            # 变过一次（翻 ON 当日按预登记发货下限判负、回退），若只在
            # ex=True 时调钩子，`alg 实测` 那列就会静默打印成另一条腿（列名不变、
            # 换腿无痕）——反方向回退同样会改写它。
            s.set_drag_exact_integrator(bool(ex))
            s.flow.init_flow_strict()
            s.set_time_lattice(1.0)
            i0, j0 = s.nr // 2, s.nz // 2
            u0 = float(s.v[i0, j0][1])
            s.step()
            row.append(float(s.v[i0, j0][1]) / u0)
        print(f"{row[0]:6.2f} {row[1]:9.5f} {row[2]:+9.5f} {row[3]:+10.5f} "
              f"{row[4]:+10.5f}")
    sys.exit(0)

s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                    isPoro=True, streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
s.eos = 1
s.visco = NU
s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
s.solid.fill(1.0 - EPS)
s.coefDarcy.fill(DC)
s.coefForchheimer.fill(0.0)
s.rho.fill(1.0)
s.v.fill(0.0)
s.v_raw.fill(0.0)
s.ext_f[None] = ti.Vector([0.0, ACC, 0.0])
# 时间积分口径（`darcyExactIntegrator`）是**研究开关、缺省 OFF**（ 翻
# 默认的尝试按预登记判据 G2 判负并回退，见
#  §6）。
# 本工具因此每个 mode 都**显式钉位**、不吃缺省——否则列名与实际映射会随缺省变动
# 脱钩（本仓「不静默降级」红线的探针版）。`seed` = derived 速度 ⊕ 代数映射（归档
# §32.5 的那条腿）；`seed_exp` = derived 速度 ⊕ 精确积分（径向速率 β·f，即 16 条
# dragSeedCompensation 生产配置若开精确腿时的轨迹）。
if MODE == "off":
    s.set_drag_exact_integrator(False)      # 归档基线 = 代数隐式解（Padé 映射）
elif MODE == "axisphys":
    s.set_drag_exact_integrator(False)      # axis 无精确腿 ⇒ 互斥，先摘时间积分腿
    s.set_axis_drag_physical(True)          # 轴行阻力只吃物理速度（既有钩子）
elif MODE == "seed":
    # A22 判别（gitee/feat/ax-darcy-range §32.5 报「一开即消 NaN」）：
    # 阻力速度里扣掉动量重构的 -1/(6 r_lu) 种子极化；钉在代数映射上
    s.set_drag_exact_integrator(False)
    s.set_drag_seed_compensation(True)
elif MODE == "seed_alg":
    s.set_drag_exact_integrator(False)
    s.set_drag_seed_compensation(True)
elif MODE == "seed_exp":
    s.set_drag_exact_integrator(True)
    s.set_drag_seed_compensation(True)
elif MODE == "exp":
    s.set_drag_exact_integrator(True)       # 显式钉住（与缺省不同值，防读表歧义）
s.flow.init_flow_strict()
s.set_time_lattice(1.0)

beta = EPS * NU * DC
rw = NR + 0.5
# The algebraic solve `u = (u0 + F/2)/(1 + beta/2)` with `a = F - beta*u`
# realizes the homogeneous step u1 = u0*(1 - beta/2)/(1 + beta/2): POSITIVE only
# for beta < 2, and -> -1 as beta grows (sign flip with almost no decay =
# period-2 resonance).  The exact integrator gives exp(-beta) in (0, 1].
realized = (1.0 - 0.5 * beta) / (1.0 + 0.5 * beta)
print(f"mode={MODE} delta={DELTA:.2f}格 beta={beta:.3f} "
      f"lamR={rw * np.sqrt(EPS * DC):.2f} u_plug={ACC / (NU * DC):.2e}")
print(f"  per-step factor of the dragged momentum: "
      f"algebraic=(1-b/2)/(1+b/2)={realized:+.4f}  "
      f"exact=exp(-b)={np.exp(-beta):.4f}  "
      f"{'SIGN FLIPS' if realized < 0 else 'no flip'}")
print(f"{'step':>6} {'max|rho-1|':>11} {'rho[min,max]':>22} {'argmax row':>10} "
      f"{'max|uz|':>10} {'max|ur|':>10} {'row(ur)':>8} {'wall|uz|':>10} {'core|uz|':>10}")
for n in range(STEPS):
    s.step()
    if (n + 1) % 50 and n + 1 != 1:
        continue
    v = s.v.to_numpy()
    rho = s.rho.to_numpy()
    if not np.isfinite(v).all():
        print(f"{n + 1:6d}  DIVERGED (non-finite)")
        break
    uz, ur = np.abs(v[:, :, 1]), np.abs(v[:, :, 0])
    ir, irr = np.unravel_index(ur.argmax(), ur.shape)
    jr = int(np.argmax(np.abs(rho - 1.0).max(axis=1)))
    print(f"{n + 1:6d} {np.abs(rho - 1.0).max():11.3e} "
          f"[{rho.min():.4f}, {rho.max():.4f}]".ljust(41)
          + f" {jr:6d}(i) {uz.max():10.3e} {ur.max():10.3e} "
          f"{f'({ir},{irr})':>8} {uz[NR - 1, :].max():10.3e} "
          f"{uz[:NR - 2, :].max():10.3e}")
