# DEM 门复跑读数（二审回环第 2 轮）
> 路径迁移说明（2026-12-01）：本文为历史读数，文中 `src/LBM/DEM` / `python -m LBM.DEM` 为迁移前路径；现行路径为 `src/DEM` / `python -m DEM`（正文按 R72 不回写）。

- 树：`develop` @ `c6c5525d5` + 工作区改动（dirty），2026-12-01
- 机：Windows 11 (10.0.26200)，python 3.12.12，taichi 1.7.4 `arch=x64`，CPU 单线程
- 道次：`DEM_GATES=1 .venv/Scripts/python.exe -m tests.dem.run_benchmarks --isolate`
  （`--isolate` = 每道门独立子进程，R60）
- 结果：**23 道门，0 FAIL，0 SKIP**；同一份读数由 runner 自动落盘到
  `tests/docs/experiments/dem_validation_benchmarks_2026-12-01.md`（本文件只解读，不复制判据）。

## 1 上一轮 7 项失败的现状

| # | 门 | 上一轮读数 | 本轮读数 | 判决 |
|---|---|---|---|---|
| 1 | restitution 3D e=0.9 | `contact_window` 2.75e-4（上界 1.6e-4） | `contact_resolved = contact_window = 8.03719e-06 s` = `t_contact` | PASS |
| 2 | restitution 3D e=0.5 | `e_measured` 0.45968 / `contact_window` 4.85e-4 | `e_measured` 0.503686 / 窗口 8.037e-6 | PASS |
| 3 | coulomb 3D | `normal_impulse` 0.275362（目标 0.25±6%） | 0.253570，`friction_ratio` 0.397798 | PASS |
| 4 | coulomb-mu0 3D | `normal_impulse` 0.275045 | 0.253297，`slip_abs` 4.580e-4 | PASS |
| 5 | coupling 2D | `ledger_residual` 0.844118 | **8.569e-4**（阈值 2e-3），`booked_residual` 5.74e-11 | PASS |
| 6 | coupling-control | `--isolate` 下进程 abort | `seeded_flow` 1.91999e-06，`momentum_drift` **0** | PASS |
| 7 | packing 3D | `settled_legs` 0/2，`diff_1` −0.004163 | `settled_legs` 2/2，`eps_high_minus_low` 0.2847，`diff_1` **5.05e-08** | PASS |

2D 侧同名的四道门与 3D 一并复跑：`e_measured` 0.899950 / 0.498937、`normal_impulse` 0.248250 /
0.250237、`slip_abs` 1.868e-3，全 PASS。

## 2 根因

1. **3D 接触分辨不足**（#1 #2 #3 #4）。同一 `dt = 5e-7 s` 下，3D 球的质量是 2D 圆盘的 `(4/3)r`
   倍（r = 5e-4 ⇒ 6.67e-4），接触周期 `π√(m_eff/k)` 因此短 38.7 倍：2D 每次接触约 622 帧，
   3D 只有约 16 帧。由此 e 偏低 0.04、转向点晚一帧（= `dt/t_contact` 6%），法向冲量高 10%。
   修法：门按维度取步长 `_pair_dt = min(dt, t_contact/80)`，2D 仍是 5e-7（读数不变），3D 降到
   4.02e-8。
2. **`contact_window` 量错了对象**（#1 #2）。旧实现把「接触后漂移出 1% 带」的帧数记作接触时长，
   而 3D 的 `t_contact` 只有 8.04e-6 s，20 倍容差 1.6e-4 比漂移时间还小。修法：`_separate` 分别
   统计 `frames`（出带）与 `contact_frames`（`dist ≤ 2r`），窗口用后者，并新增下界
   `contact_resolved ≥ 0.25·t_contact`，保证门不是「越小越好」的空命题。
3. **`coupling-control` 在 `--isolate` 下没点火**（#6）。该门是唯一不调用 `_begin()` 的腿，
   新进程里 `ti` 未初始化，LBM 构造期报
   `TaichiRuntimeError: Cannont create field, maybe you forgot to call ti.init() first?`。
   修法：只调 `ensure_taichi()`（保持「不依赖 DEM 包」的初衷），并在记账前跑 100 帧清掉
   priming 瞬变——那段瞬变本身是 1.1e-11 kg·m/s，是颗粒腿信号的 2.6 倍，正是旧 0.84 残差的一半。
4. **`_core.py` 的墙钳位不认 `wall_mode`**（#5 #7，实现缺陷）。`src/LBM/DEM/_core.py` 的
   位置钳位块无条件执行，`set_wall_bc("none")` 不生效：耦合门里 0.1 m/s 的颗粒在飞出盒面后被
   `e_rest = 0.9` 弹回 −0.09 m/s，把 `dp_particle` 抬到 7.5e-4 kg·m/s（流体侧只有 1.05e-9）。
   修法：整块包进 `if self.wall_mode[None] == 1:`，`project`（缺省 1）行为不变。修好后
   `booked_residual` 从 1.0 掉到 5.7e-11。
5. **3D 堆积的三条腿初始装料不同**（#7）。`gate_packing` 原来按腿号挪 `seed`，三条腿的床不是
   同一个初始条件，`eps` 差里混着重排噪声（`diff_1 = −0.0042` 就是这么来的；同 `seed` 实测
   两腿 `eps` 逐位相同 0.799655）。另外 `demModel.timeStep.dt`（`dem_3d_packing.yaml` 第 91 行）
   仍是 1e-06 = 14 ms 物理时间，床根本没沉完（`ratio` 1.15）。修法：`seed_shift = 0` 统一装料；
   `dt` 改 1.0e-05，`maxSteps` 20000 → 14000（= 140 ms）。

## 3 读数口径

- **耦合记账**是个 1e-9 kg·m/s 量级的差，测量本身有地板：
  - 源项进入分布时以 `3·w·F_lu` 叠加在 O(0.1) 的量上，单格低于 `eps(0.1) = 7.5e-9` 的增量被整体
    舍掉（实测：7.3e-9 的槽与「无源」对照逐位相同）。
  - 64×64 域里流体动量本身带 ~1e-9 的 f32 结构，残差因此卡在 4%（200 帧与 5000 帧都是 4%，
    而逐帧增量与 `booked` 对到 0.2% ⇒ 是测量噪声不是泄漏）。
  - 因此本轮把算例改成 16×16、`dt = 1e-4`：单格槽 2.9e-8（4 倍于地板），每帧交换 1.65e-11，
    累积噪声 ~2e-13，残差落到 8.6e-4。
- 门自己带两条独立判据：`booked_residual`（耦合器记账 vs 颗粒实际交出的动量，纯 DEM 侧）与
  `ledger_residual`（流场动量 vs 颗粒动量）。前者 5.7e-11，后者 8.6e-4，两者都在阈值内，
  所以「记账自洽」与「力学交换」是分别证过的。

## 4 仍未覆盖

- 3D 耦合记账没有对应的门（`gate_coupling` 只有 2D 实现）。
- `_fluid_momentum` 按 `ρ·dx^ndim·Σv·dx/dt` 求和，2D 是「单位深度」口径；3D 若复用需重新标定
  单元体积。
- 本文件只记门读数；实现改动见 `CHANGELOG.md` 与 devlog。
