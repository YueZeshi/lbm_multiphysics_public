# 气相物种周期性"重置为纯 N2"：证据与调试计划（2026-12-19）

算例：`/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_380um_L2_fiber_bed12_inbuf8_park6_20261217`
（40 目 2 mm 纤维、12 mm 床、28×40 mm、Park6 Table 10）。机名 yuezeshi，日期 2026-12-19。

## 现象（可从 checkpoint 复现）

- step 8,150,480 → 8,151,000（t≈407.5 s）之间：rho、气体/固相温度、wood/intermediate 库存不变；
  N2 中位数 0.6606 → 0.99982，tar 0.2925 → 1.52e-4，syngas 0.0469 → 2.4e-5。
- 事件周期约 3.35 s，事件后 tar/syngas 从近零重新增长（锯齿）。
- tar 场无棋盘模式：|k|>0.35 Nyquist（两轴）功率占比 4.6e-12。

## 已排除

- **不是反应动力学的过冲**：t≈407 s、气体约 680 K，tar 的 k·dt 量级为 1e-9/步，520 步累计约 1e-6，
  而观测到的 φ 变化约 0.3（差约 4e5 倍）。
- **不是惰性残余直接给出 N2=1**：`_macro_inert_residual` 给出的是 `(ρ−Σφ)/ρ`；实测 Σφ≈+1.8e-4·ρ，
  只能解释 N2≈1 而 tar 被 `max(0,φ/ρ)` 钳成 0 的结果，不能解释 φ 本身为何归零。

## 因此问题在 g（种群）到 φ 的恢复/边界阶段，而不是 S 的钳位本身

候选位置（`src/LBM/LBM2D/`）：
- `_step_sources.py` L582 `specie.S[i]=max(0,phi/r)`、L586–599 `_macro_inert_residual`、
  L625–635 `_macro_species_concentration`；
- `_evolution.py` L737 `dS_local=specie.dS[idx]`（进入 `bgk_collide_D2Q5`，源项以 `invar*dS` 加到 g）；
- `_collision.py` L50–73（`Σ invar = 1`，故碰撞对 φ 的改变恰为 dS）；
- `_scalarField.py` L220–253（NEE 标量边界，出口 zeroGradient 分支）。

## 下一步（小算力诊断）

1. 从 step 8,150,480 起跑 600 步，每步落盘 tar/syngas/N2 的 `φ`、`dS`、`S`、`g_0..g_4`、
   `_species_transport_error` 标志与边界列的 g/G；
2. 找第一帧偏离 `φ^{n+1}=φ^n+dS^n` 的格子与量；
3. 定位后按 R10–R12 改内核，并加逐步账本门：`Y_i≥0`、`ΣY=1`、N2 单步中位数不跳变、
   `Δφ = dS + 边界通量`；
4. 用 `tests/core/test_gas_solid_ledger_2d3d_ax.py` 作对照腿。

## 附：出口边界的既有观察

出口列长期保持初始值（tar=0、N2=1）；通量账本（`outlet_flux_ledger.py`）显示出口 N2 通量可达入口
的约 5.4 倍。这可能是同一问题的另一面，诊断时应一起看。
