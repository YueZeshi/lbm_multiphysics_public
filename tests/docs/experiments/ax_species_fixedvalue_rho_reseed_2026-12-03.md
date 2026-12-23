# ax 物种 fixedValue 水库按 rho 重播种（2026-12-03）

## 0 结论速览

T03 的 ρ 总账闭合到 0.17–0.25 %，但组分账不闭合。根因不是出口采样器，也不是
`LBM2D/_bchandler_scalar.py`：AX 有自己的 `apply_scalar_BC` /
`sync_scalar_g_at_boundary`，且 `sp_S` 存的是**质量分数** `Y`，D2Q5 分布 `g` 携带的是
**绝对浓度** `phi = rho·Y`（`H = r·phi`）。`/io.py::set_specie_BC_value` 的文档已写明
`sp_bc_val` 是质量分数，但 `/LBM_ax/_step_sources.py::sync_scalar_g_at_boundary` 在
`fixedValue` 面上直接拿 `sp_bc_val` 重播种 `g`，相当于把 `Y` 当成 `phi`。
入口 `rho_in ≈ 1.0168` 时，处方 `N2: 1.0` 被输运成 `phi=1`，宏观恢复又读回
`Y = 1/rho ≈ 0.9835`，缺口随流动铺满全域。

修复：所有物种 `fixedValue` 面（径向壁 `face=1`、`z-min` 入口、`z-max`、轴-入口角）
重播种时统一用 `sp_bc_val × rho[i,j]`。`apply_scalar_BC` 仍把 `sp_S` 盖章为质量分数，
口径不变。30 s A/B 中入口实测 `phi/rho` 从 0.9835 回到 1.0000，全域绝对浓度缺口从
2.18 % 降到 0.54 %；100 s 验证为 0.51 %（旧归档同法为 2.33 %）。

## 1 为什么前两次补丁无效

| 尝试 | 改动位置 | 30 s A/B | 原因 |
|---|---|---|---|
| 1 | `LBM2D/_bchandler_scalar.py` 的 `total_target *= rho[ni,nj,k]` | 与基线逐位一致 | 既找错文件，又找错变量 |
| 2 | 同文件 `S = s_BC * rho` | 与基线逐位一致 | AX 不走 LBM2D 的标量 BC 函数 |

`LBM_ax/__init__.py` 是独立组合类，步骤 8/9 调用的是
`AxialScalarSolver.apply_scalar_BC()` 与 `sync_scalar_g_at_boundary()`，不调用
`LBM2D._scalarField.boundary_condition_scalar*`。两次无效补丁已回退，未进提交。

## 2 审计口径也要改

旧 `scripts/experiments/audit_species_density_gap.py` 把 `Σ sp_S` 与 `rho` 直接相减，
这是把质量分数与绝对浓度混在一把尺上。现已改为：

- 每个物种 `phi_k = Σ_q g_q / r`；
- 缺口 = `(Σ rho·V − Σ (Σ_k phi_k)·V) / Σ rho·V`；
- `Σ sp_S` 只作质量分数诊断量另报，不参与缺口；
- 入口组成 = `Σ phi / rho`，而不是 `Σ sp_S / rho`。

修正后的绝对浓度口径下，旧 `runs/cf_t03_2026-12-02/ckpt_T736_p3` 在 650 s 的缺口是
**+2.45 %**（不是旧脚本的 +3.26 %），入口组成仍是 0.9810；该归档由旧代码产生，
需要重跑才能用新口径引用。

## 3 A/B 设置

配置来自 `_tmp/ax_bc_base.yaml` / `_tmp/ax_bc_fixed.yaml`，即
`configs/cf_t03_2026-12-02/T736_p3_budget.yaml` 的 30 s 短腿，只改 `endTime` 与输出路径。
基线用修复前代码跑，固定腿用修复后代码跑。100 s 验证配置
`_tmp/ax_bc_fixed_100s.yaml` 仅把 `endTime` 改为 100 s。

```bash
.venv/Scripts/python.exe -m src.cli -c _tmp/ax_bc_base.yaml
.venv/Scripts/python.exe -m src.cli -c _tmp/ax_bc_fixed.yaml
.venv/Scripts/python.exe -X utf8 scripts/experiments/audit_species_density_gap.py \
    --case _tmp/ax_bc_base/ckpt
.venv/Scripts/python.exe -X utf8 scripts/experiments/audit_species_density_gap.py \
    --case _tmp/ax_bc_fixed/ckpt
```

## 4 30 s A/B 结果

| 判据 | 基线 | 修复后 |
|---|---:|---:|
| 入口 `phi/rho`（由 `g` 反算） | 0.98348 | 1.00000 |
| 入口 `Σ phi / rho`（通量加权） | 0.9815 | 1.0000 |
| 入口赤字 `Σ rho v − Σ phi v` | +2.70376e−05 | −7.68e−11 |
| 出口组成 | 0.9848 | 0.9970 |
| 全域绝对浓度缺口（末帧） | +2.18 % | +0.54 % |
| N2 绝对库存（首→末） | 2.748265e−03 → 2.710173e−03 | 2.748265e−03 → 2.755686e−03 |

`sp_S` 在入口仍被 `apply_scalar_BC` 盖章成 1.0，所以只看检查点的 `S` 会误以为入口
组成一直是 1；真正被输运的是 `g`，必须除以 `r` 得 `phi` 后再除以 `rho`。

## 5 100 s 验证

`_tmp/ax_bc_fixed_100s/ckpt`（21 帧，0–100 s）：

- 绝对浓度缺口：末帧 **+0.51 %**，区间 −0.00 % / +0.60 %；
- 入口组成 1.0000，入口赤字 −2.73e−10；
- 出口组成 0.9954；
- 旧归档同法在 100 s 为 +2.33 %。

缺口停在 0.5 % 判据附近，说明 `fixedValue` 水库的单位错误已经消掉，但
`diffusionForm: concentration` 自身没有 `Σ phi = rho` 的约束；不能据此宣称
物种级质量闭合。要不要进一步切到 `mass_fraction` 扩散形式，是独立的物理/口径变更。

## 6 测试

```
tests/axisym/test_ax_species_fixedvalue_reservoir.py  5 passed
tests/axisym/test_ax_setter_contract.py              20 passed
tests/axisym/test_ax_fixed_value_face_reservoir.py    2 passed
ruff check / compileall                               OK
```

新增回归用例 `test_fixed_value_reservoir_reseeds_rho_times_mass_fraction` 直接钉住
`rho=1.2, Y=0.8` 时重播种后的 `phi = 0.96`；旧代码会给 0.8。
