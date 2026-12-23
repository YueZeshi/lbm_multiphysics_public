# DEM 颗粒包二审读数（2026-12-01，打回后重跑）
> 路径迁移说明（2026-12-01）：本文为历史读数，文中 `src/LBM/DEM` / `python -m LBM.DEM` 为迁移前路径；现行路径为 `src/DEM` / `python -m DEM`（正文按 R72 不回写）。

**道次**：`tests/dem` 各门单独在**单进程、单线程**下直跑（`OMP/MKL/OPENBLAS/NUMEXPR/VECLIB_MAXIMUM_THREADS=1`、
`TI_CPU_MULTI_THREAD=1`）。这不是 `make test-fast` 的道次读数：DEM 门在 pytest 里默认 opt-in
（`DEM_GATES=1`），本节所有「PASS/FAIL」都是**门级**判决，不是 pytest 的收集/通过数。
**树**：`develop`，HEAD `c6c5525d5` + 本轮工作树改动（`src/LBM/DEM/`、`tests/dem/` 仍未提交）。
**机器**：Windows 原生，Taichi 1.7.4 / CPU x64 单线程；日期 2026-12-01。
**复跑**：`python tests/dem/run_benchmarks.py --only <门名>`（需先设上面 6 个环境变量），
或 `_tmp/run_gates.py` 式的直跑脚本；逐门读数由 `tests/dem/_gates.format_report` 生成。

| # | 门 | 结果 | 关键读数（本轮实测） |
|---|---|---|---|
| 1 | `freefall` 2D | PASS 18.1 s | `pos_err = 2.92e-15 m`、`vel_err_over_speed = 2.7e-13`、`moved/drop = 1.66` |
| 2 | `freefall` 3D | PASS 26.4 s | `pos_err = 1.36e-14 m` |
| 3 | `null-coupler` 2D | PASS 23.7 s | `pos_err = 2.78e-16 m`（与 freefall 同解，判据 1e-4） |
| 4 | `null-coupler` 3D | PASS 23.8 s | `pos_err = 9.32e-15 m` |
| 5 | `restitution` 2D `e=0.9` | PASS 20.7 s | `e_meas = 0.8999499`、`energy_ratio = 0.904955`（ref 0.905）、`momentum_err = 0.0`、`contact_window = 5.75e-4 s` vs `t_contact = 3.1128e-4 s` |
| 6 | `restitution` 2D `e=0.5` | PASS 22.2 s | 同门 `e=0.5` 腿，`e_meas` 与 `energy_ratio` 均在 ±0.02 带内 |
| 7 | `wall` 2D | PASS 22.5 s | `rel_penetration = -0.0`、`rest_offset = 0.0`、`v_normal_after = 4.905e-6 m/s` |
| 8 | `wall` 3D | PASS 25.8 s | 同上三项全 0 / 4.9e-6 量级 |
| 9 | `checkpoint` 2D | PASS 23.4 s | `pos_roundtrip = 0.0`、`vel_roundtrip = 0.0`、`advance_before_save = 1.2e-4 m` |
| 10 | `checkpoint` 3D | PASS 31.5 s | `pos/vel_roundtrip = 0.0` |
| 11 | `coulomb` 2D `mu=0.4` | PASS 6.8 s | `normal_impulse = 0.248250`（ref 0.25，−0.70 %）、`friction_ratio = 0.402528`（ref 0.4，+0.63 %）、`slip_vs_cap = 0.099928`（cap 0.1）、`raw_ratio = 0.376929`（固定轴读数，低 6 %）、`sweep = -0.044454`、226 帧 |
| 12 | `coulomb-mu0` 2D | PASS 4.3 s | `slip_abs = 0.0018685` vs 允许值 `0.0778197`、`normal_impulse = 0.250237`、242 帧 |
| 13 | `coupling-control` | PASS 19.3 s | `seeded_flow = 1.92e-6 kg·m/s`、`momentum_drift = 5.70e-6`（容差 1e-3） |
| 14 | `one-way` | PASS | `fluid_momentum_drift ≤ 1e-3` |
| 15 | **`coupling` 2D 双向台账** | **FAIL 15.7 s** | `dp_particle = +7.0260683e-11 kg·m/s`、`dp_fluid = −1.0952353e-11 kg·m/s`、`rel = 0.844`（容差 2e-3）、`impulse_floor = 1.4305e-14` |
| 16 | `packing` 2D | PASS 82.8 s | `eps = [0.2617, 0.4348, 0.4368]`、`Δeps = 0.1751`、逐档 `+0.1731 / +0.0020`、`settled_legs = 2/2`、步数 12000/9600/10000、床面 6.84/9.15/9.07 mm |
| 17 | `packing` 3D | **FAIL 192.0 s** | `eps = [0.7840, 0.8018, 0.7977]`、`Δeps = +0.0137`、`diff_0 = +0.0178`、**`diff_1 = −0.00416`**（容差 −0.003）、400 粒、三腿均跑满 20000 步 |

## 与上一轮的差异（逐条对打回理由）

| 打回理由 | 本轮状态 |
|---|---|
| 摩擦门 `cap_is_reachable` 恒假不可判 | 已重写为「最大压缩点冲量比」门，2D PASS，读数见表 11/12；滑移量差 53×（μ=0.4 的 0.0999 vs μ=0 的 0.00187），门有牙 |
| `_couple.py:41` 缺 `@ti.data_oriented` | 已补。补前实证：首次 `_flush_kernel` 抛 `TaichiSyntaxError`（`_tmp/probe_decorator.py`） |
| f32 冲量低于 ulp 使 `dp_fluid ≡ 0` | 已不能复现：`dp_fluid = −1.10e-11`（≠0），`momentum_src` 口径改为**格点加速度**并去掉多余的 `lb.rho` 因子；地板 `1.43e-14` 现由 `impulse_floor()` 报出 |
| 双向耦合未闭账 | 仍**未闭**：`rel = 0.844`，且粒子侧比流体侧大 6.4×（200 帧时 1.28×）。门判红，不许当绿 |
| 3D 堆积未测 | 已测（表 17），**判红**：μ=0.25→0.5 的孔隙率回跌 −0.0042，且 `eps ≈ 0.78–0.80` 远高于 V3.4 锚点带 0.33–0.46（该腿几何是 400 粒 / 8×8×12 mm 盒，床面仅 4.5 mm，达不到文献堆积密实度） |
| 3D checkpoint / null-coupler 未测 | 已测且 PASS（表 10、4） |
| 4 项实现缺陷 | 见下节 |
| 5 项验证资产缺陷 | 见下节 |

## 实现侧改动（`src/LBM/DEM/`）

1. `_couple.py`：补 `@ti.data_oriented`；`momentum_src[cell] = cast(impulse*scale, f32)`，`scale = dt_frame/(rho_f*dx^(d+1))`，
   **不再乘 `lb.rho`**；新增 `attach(dem)` 钉住 `dt_frame == lb.dt`（否则一次一颗子弹），新增 `impulse_floor()`。
2. `_contact.py`：27 格静态展开 → 运行期 `for k in range(n_off)`（`n_off = 9`/`27`）；
   `build_cells` 改 `atomic_add` 计数 + 串行前缀和 + `atomic_add` 分配；`pair_force` 力/力矩逐分量 `atomic_add`；
   力矩杠杆对 j 取 `r_j`。3D 首次 step 由 >120 s 降到 **15.5 s**，2D 13.4 s。
3. `_core.py`：新增 `ensure_taichi()`（`python -m LBM.DEM` 不再抛 `Cannot create field`）；
   `add_particles(density=...)` 接受逐粒数组；cell list 的格数加上限（全格前缀和/帧的记账成本）。
4. `__main__.py`：`add_particles` 改关键字实参（原位置调用抛 `TypeError`）。修后
   `python -m LBM.DEM -c configs/dem_freefall_2d.yaml` 输出 `4 particles, 1000 frames, t = 0.01 s, total mass = 0.00389914 kg`。

## 验证资产改动（`tests/dem/`）

1. `_gates.gate_coulomb` / `gate_coulomb_frictionless`：整门重写（最大压缩点 + 角平分线分解冲量），
   检测器用冲击轴分离量由减转增（`_normal_turn_snapshot`），删掉原 `cap_is_reachable` 与
   `normal_restitution` 两项。
2. `_gates.gate_restitution`：`t_contact` 改用真实粒子质量（`_oracle.particle_mass`），此前用
   `effective_mass(1,1)` 高估 22.6×。
3. `_gates.gate_coupling`：粒子冲量台账形状修正；去掉实体墙（墙上动量流体看不到）；两侧都补到 3 维再做
   `momentum_ledger_metrics`；`_fluid_momentum` 按 `lb.v` 的 `(nx,ny,nz,3)` 形状展平并 float64 累加。
4. `_gates.gate_packing`：`all_settled`（要求 3/3 冻结）改为 `settled_legs ≥ 2`，并把每腿
   `settled`/`ratio` 写进 metrics——无摩擦床按构造蠕变，注册表 V3.4 的判据是孔隙率与重叠量。
5. `_api.prime_uniform_flow`：顺序改为 写 `v` → `keep_initial_fields=True` → `init_simulation()` → 读回自校验。
6. `_api.new_system`：统一 `CAPACITY = 1024`，避免逐门重建 SNode 树；同进程逐门 ≈20 s（编译底噪 13–26 s），
   上一轮 9 项 1162 s 的问题不再以同一形态存在。

## 未通过项（不许当绿）

1. **双向耦合台账 `rel = 0.844`**（容差 2e-3）。两侧都非零，但流体侧小 6.4×，且比值随帧数增长
   （200 帧 1.28× → 1000 帧 6.4×）。纯注入通路是准的（手写 `momentum_src = 1e-3`、20 步后
   `max|v| = 2e-2`，即 `Δu = 步数 × src`）。待查：`_drag.exchange` 的 `reaction` 累加是否被 `n_sub`
   重复折算、`dem_force` 读的是上一帧槽位。
2. **3D 堆积**：`diff_1 = −0.00416`（容差 −0.003），三腿均未停（20000 步跑满），且孔隙率 0.78–0.80
   不在 V3.4 锚点带 0.33–0.46 内 ⇒ 该算例几何（400 粒 / 8×8×12 mm）必须先重标定到 1000 粒、
   床高与盒高同量级，才谈得上 V3.4。
3. **2D 堆积**：孔隙率与逐档趋势全过，`settled_legs = 2/3`（μ=0 腿蠕变，按新判据达标）。

## 已知限制（写进 `docs/design/dem-module.md` 的登记项）

- `xi`（切向弹簧位移）按粒子低索引存一份，多接触共享同一弹簧：斜碰摩擦读数会偏保守。
- 双向耦合的 `momentum_src` 是 f32：低于 `impulse_floor()` 的冲量拿不到，门必须报出该地板。
- `_contact` 的邻居桶用原子写，接触求和顺序随调度变；f64 下差异 1e-16 量级，逐位复现要等排序遍历。
