# DEM 颗粒包验证复核 — 2026-12-01
> 路径迁移说明（2026-12-01）：本文为历史读数，文中 `src/LBM/DEM` / `python -m LBM.DEM` 为迁移前路径；现行路径为 `src/DEM` / `python -m DEM`（正文按 R72 不回写）。

**用途**：对 `src/LBM/DEM/` 当前工作树做独立验证，给出可被「判断验收」直接引用的读数与阻塞项。
**口径**：`develop` @ `c6c5525d5`（工作树 dirty，141 项），2026-12-01，Windows 11 x64 / Python 3.12.12 / Taichi 1.7.4。
行号绑 `c6c5525d5` 的工作树，非 commit。道次：快道 `-m "not slow"`；物理门逐门独立进程直调（`_tmp/verify_dem_gate*.py`，线程环境变量=1）。
本文件不替代 `tests/docs/experiments/dem_validation_benchmarks_2026-11-30.md`（实现侧证据），只记录复核读数与判据缺陷。

## 1 结论

| 门 | 读数 | 判定 |
|---|---|---|
| freefall 2D / 3D | `pos_err` = 2.92e-15 / 6.19e-15 m | PASS |
| restitution 2D e=0.9 / e=0.5 | `e_meas` = 0.89995 / 0.498937 | PASS |
| restitution 3D e=0.9 | `e_meas` = 0.88914，`energy_ratio` = 0.89528 | PASS |
| restitution 刚度无关性（对照，k=1e5…1e8） | 0.8999 / 0.8999 / 0.8995 / 0.9009 | PASS |
| wall 2D / 3D | `rel_penetration` = 0，`v_after` = 4.905e-6 m/s | PASS |
| checkpoint 2D | `pos/vel_roundtrip` = 0 | PASS |
| null-coupler 2D | `pos_err` = 2.78e-16 m，`vel_err` = 5.75e-15 m/s | PASS |
| coupling-control（补 seed 适配后） | `p0` = 1.92e-6，`momentum_drift` = 5.7e-6（tol 1e-3） | PASS（非原门，见 §4.4） |
| harness / decoupling | 13/13；`files_read=4`、`violations=0`、`bridge_refs=0` | PASS |
| coulomb μ=0.5 / μ=0 | `dv_t` = 0.023102（cap 0.0475）；`e_meas` = 0.1436 / 0.0707 | **判据不可用，见 §4.1/§5.1** |
| packing 2D | `all_settled` = 2/3；eps = 0.26169 / 0.43482 / 0.43684 | FAIL（μ=0 腿未静止） |
| coupling / one-way / 3D packing / 3D checkpoint / 3D null-coupler | — | 未测（§6） |

## 2 2D 读数（单门独立进程）

| 门 | 关键读数 |
|---|---|
| freefall | `pos_err` = 2.92e-15 m，`pos_err_over_drop` = 1.95e-13，`velocity_err_over_speed` = 2.73e-13 |
| restitution e=0.9 | `e_meas` = 0.89995，`energy_ratio` = 0.904955（ref 0.905），`momentum_err` = 0，steps = 1150 |
| restitution e=0.5 | `e_meas` = 0.498937，`energy_ratio` = 0.624469（ref 0.625），`momentum_err` = 2.78e-15，steps = 1520 |
| wall | `rel_penetration` = 0，`rest_offset` = 0，`normal_velocity_after` = 4.905e-6 m/s（speed 2.0） |
| checkpoint | `pos/vel_roundtrip` = 0，`advance_before_save` = 1.2e-4 |
| null-coupler | `pos_err` = 2.78e-16 m，`vel_err` = 5.75e-15 m/s |
| coulomb μ=0.5 | `dv_t` = 0.023102，`cap` = 0.0475，`normal_restitution` = 0.1436，`momentum_err` = 2.08e-15 |
| coulomb μ=0 | `dv_t` = 0.004387，`normal_restitution` = 0.0707 |
| packing | `all_settled` = 2/3；eps = 0.26169 / 0.43482 / 0.43684；`diffs` = 0.17312 / 0.00202；steps = 12000 / 9600 / 10000；n = 120 |

## 3 3D 读数（探针把域 span 夹到 0.02 m；freefall/restitution 与域无关）

| 门 | 关键读数 |
|---|---|
| freefall steps=2000 | `pos_err` = 6.19e-15 m，`pos_err_over_drop` = 1.03e-12，`velocity_err_over_speed` = 5.21e-13 |
| restitution e=0.9 | `e_meas` = 0.88914（tol 0.02），`energy_ratio` = 0.89528（ref 0.905），`momentum_err` = 1.39e-16，steps = 550 |
| wall | `rel_penetration` = 0，`rest_offset` = 0，`normal_velocity_after` = 4.905e-6 m/s |

## 4 验证资产缺陷（本步实测，均仍存在于工作树）

1. `tests/dem/_gates.py:273` `cap_is_reachable` 用 `Check(..., value, target, tol, unit, kind="min")`；`tests/dem/_metrics.py:47-48` 的 `min` 语义是 `value >= target`，而实参是 `0.095 >= 0.5`，恒假 ⇒ `gate_coulomb` 永远 FAIL，与实现无关。
2. `tests/dem/_gates.py:222` 用 `effective_mass(1.0, 1.0)`（= 0.5 kg）算 `t_contact`，而 `_pair_system` 的粒子真实质量为 `π·(5e-4)²·2500 = 1.9635e-3 kg`；`t_contact` 被高估 `√(0.5/9.8e-4) = 22.6×`（k=1e5 时打印 7.025e-3 s，真实半周期 3.1e-4 s）。`contact_window` 的容差是 `20×t_contact`（≈0.14 s），实际无牙；`tests/dem/test_dem_collision.py:52` 的 `steps*dt >= t_contact` 则因此恒红（1150×5e-7 = 5.75e-4 < 7.02e-3）。
3. `tests/dem/_gates.py:486` `pre["mass"] * (post["vel"] - pre["vel"])`：`mass` 形状 `(n,)`、速度差 `(n,3)`，广播直接 `ValueError` ⇒ coupling 台账在修好前置缺陷后仍跑不到。
4. `tests/dem/_api.py:293-295` `prime_uniform_flow` 要求构造后立刻有 `keep_initial_fields`，但 `LBM2D` 在 `init_simulation` 内才用 `getattr(...,False)` 读取（`src/LBM/LBM2D/_initialize.py:103`），`src/LBM/app.py:760` 才动态赋值 ⇒ 所有 FLBM 耦合门在 seed 处抛 `ContractMismatchError`。探针改为「写 v → 置 `keep_initial_fields=True` → `init_simulation()`」后可构造。
5. `tests/dem/_pytest_support.py:32` 在同一进程内直跑各门，每换一个 `DEMSystem` 实例都触发一次 Taichi 重编译；`DEM_GATES=1 pytest tests/dem/test_dem_freefall.py tests/dem/test_dem_collision.py -q` 实测 **4 failed, 5 passed in 1162.04 s**，其中 2 条失败是 §4.2 的判据错，2 条是 Coulomb。

## 5 数值/物理观察

1. **斜碰 Coulomb 门的 `normal_restitution` 不是有效的恢复系数**：μ=0、k=1e5、v_n=0.1 时扫 v_t 得 `e_meas` = 0.8999 (0) / 0.8999 (0.01) / 0.8906 (0.05) / 0.8617 (0.1) / 0.6668 (0.25) / 0.0707 (0.5)；同一几何把速度整体 ×10 得 `e_meas` = −0.935；k=1e8、dt=5e-8、`separated=True` 时仍只有 0.6746。斜碰的接触法向在滑动中旋转，固定 x 轴的投影不再等于恢复系数，故该门当前既不能证伪也不能证实摩擦律（**不是**「摩擦实现已判红」）。
2. **法向律本身是自洽的**：head-on 恢复系数在 k=1e5/1e6/1e8 下为 0.8999/0.8999/0.9009，刚度无关，说明 `normal_magnitude` 的 `γ=2ζ√(k·m_eff)` 缩放正确。
3. **双向耦合的 f32 地板**：`src/LBM/LBM2D/_core.py:660/666/680` 的 `f_comp` 是 f32；`LbmCoupler` 每帧只写当帧冲量（Δu_lu ≈ 7e-9），Guo 源项 ≈ 7e-10，低于 f32 在 f≈1 处的 ulp（1.2e-7）⇒ 分布函数更新被舍入成 0，流体动量精确为 0（`dp_fluid = 0.0`、`max|v|` 恒 0，300 步），而粒子侧冲量记账精确（`dp_particle = −2.107835e-11 N·s` 与 `booked_impulse` 相等，ledger_rel = 1.0）。手写 `momentum_src = 1e-3` 时 20 步内 `max|v| = 2e-2`（16×16）与 `1e-2`（40×40），证明 hook 已接通，问题在门参数的冲量标度/累加方式，不在接线。
4. **packing 的 μ=0 腿**在 12000 步仍是蠕变压实（top 0.00684，`all_settled` 2/3），另两腿 9600/10000 步收敛；孔隙率判据（`eps_high−low = 0.173`、逐 `diff_i ≥ −0.003`）全过。

## 6 未测 / 未完成

- `gate_coupling`、`gate_one_way_non_reacting`：被 §4.1–§4.4 四个缺陷串行阻塞，补丁探针也未跑满 1000 步的正式读数（只到 300/1000 步的台账探针）。
- `gate_packing` 3D、`gate_checkpoint` 3D、`gate_null_coupler` 3D：3D `DEMSystem` 在 `max_particles=3` 的 Taichi 特化编译上 >55 s/次未返回（栈在 `taichi/lang/ast/ast_transformer.py`），本步预算内未取得读数。
- `python -m LBM.DEM` 端到端：`src/LBM/DEM/__main__.py` 未调用 `ti.init()`，实测 `TaichiRuntimeError: Cannont create field` 于 `src/LBM/DEM/_core.py:72`；`python -m cli -c configs/dem_freefall_2d.yaml --check-config` 正常（0 error / 1 warning），未知键测试 EXIT=1 且文案点名键。

## 7 复现

```bash
# 快道（结构 + 门接线，物理门 opt-in）
.venv/Scripts/python.exe -m pytest tests/dem -q -m "not slow"
# 单门读数（独立进程；门函数在 tests/dem/_gates.py）
DEM_GATES=1 .venv/Scripts/python.exe -m pytest tests/dem/test_dem_freefall.py -q
.venv/Scripts/python.exe -m pytest tests/dem -q -m slow          # 不建议：19 min
```

`_tmp/verify_dem_gate.py <gate> [ndim=N] [key=value…]` 与 `_tmp/probe_*.py` 为本次复核的一次性探针（未入库、`_tmp` 被 gitignore），其参数与读数已逐条写在上表，可直接按 `_gates.py` 的签名复算。
