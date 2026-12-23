# h300 六炉温扫描归档（）

报告 = `tests/docs/experiments/ax_h300_furnace_sweep.md`

| 项 | 值 |
|---|---|
| 码树 | `a4f2e018`（branch `refactor/solver-format-unification`，含 `043d2ea8` 热化学钳位三处修复） |
| 基配置 | `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml` |
| 腿 | 12 = 6 炉温 {633, 688, 736, 783, 831, 879} × 2 支 {base, eq15} |
| 炉温注入点 | `boundaryCondition.right.thermalFluid.value` + `.down.thermalFluid.value` + `radiationProperties.Tambient`（三处一起动，缺一个就是混合炉温） |
| eq15 支额外键 | `initialCondition.solid.particle.emissivityUdf = "0.7 + 0.22*min(max((T-450)/100,0),1)"`（Park Table 7 / Eq.15） |
| 窗口 | 1200 s = 240 000 步 @ DT=5e-3，DX=1e-3，53×300 格，scalarStreamMode 20，AB+BGK，strict，arch cpu 串行 |
| 采样 | interval 2.0 s；global_integral(wood/inter/char/tar/syngas) + outlet_flux(tar/syngas) + point(TS/TF center, TS/TF surface@满固格 j=162) |
| 驱动器 | `scripts/experiments/ax_h300_temp_sweep.py --jobs 4`（每腿一子进程；4 并发实测 ~30 min/波） |
| 读数器 | `scripts/experiments/ax_h300_of_compare.py`（零 JIT 后处理；判据/反演/拟合口径见其 docstring） |
| 门 | `tests/misc/test_ax_h300_of_compare.py`（13 项，默认道；含「只读本归档目录即可复述报告读数」那条，2026-10-31 按「仅摘要」重新界定，见下） |

重跑读数（不需要再花机时）：

```
PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/ax_h300_of_compare.py --json _tmp/h300.json
```

`leg_series` 先找 `_tmp/`（在飞的腿），找不到就读本目录归档 ⇒ `_tmp` 清空后结论仍可复核。

**本归档 = 仅摘要。** 每腿一份 `leg_<tag>.json`（锚点 `te/S`、tree 路径、override 列表、
墙钟、`sampling_dir` 原路径），外加一份合并表 `h300_compare_full.json`（`levels` 的逐腿
读数 + `slopes` 的拟合）。**没有** `sampling_matrix_<tag>/` 原始 CSV 序列。

> ⚠ **边界（2026-10-31 正式重新界定，不要再当成待办）**
> 那 12 个采样目录从未入库：`git log --all --diff-filter=A -- "*sampling_matrix_h300T*"`
> 在任何 ref 上都查不到。而跑这轮扫描的码树 `a4f2e018`（branch
> `refactor/solver-format-unification`）**也已不在库中** —— `git cat-file -e a4f2e018`
> 报 `Not a valid object name`，`rev-list --all` 搜不到，松散对象也没有。
> ⇒ **补跑不能复原这些读数**，只会得到今天这棵树的另一组数；要复原就得连 `a4f2e018`
> 一起恢复。所以本归档的契约是「**摘要级可复核**」：
> `te90/te50/te10` 与各终值可从摘要直接核对，`T_eff` 与 `export closure` 只能读合并表
> （它们由原始序列反演/积分而来，没有序列就无法复演）。
> 门已按此收窄：`tests/misc/test_ax_h300_of_compare.py` 只断言「12 腿不缺 + 每份摘要自洽
> （炉温三处一起注入、eq15 恰好一条 `emissivityUdf`）+ 两份归档件在共有读数上逐位一致
> + 报告引用值仍在」。**不许**把它改回「从序列复演」除非有人真的把采样目录补进来。

`sampling_matrix_h300T688base` 同时是**控制腿**：与上一轮的 `_tmp/sampling_matrix_base1200`
（`043d2ea8` 之前的树）对比，用来量钳位修复对旗舰腿的影响（报告 §5）。
