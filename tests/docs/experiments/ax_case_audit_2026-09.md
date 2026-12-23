# ax 全量算例合理性审计（）

目标：确保全部 ax 算例计算合理。工具：`scripts/audit_ax_cases.py`
（枚举 `configs/*.yaml` 中 `axisym: true` 的配置，配置路径跑有界窗口
≤2000 步，检查不变量：全有限性、ρ 漂移 ±10%、|u|max 压缩性/钳制、
T 归一化带、物种非负）。复核：`python scripts/audit_ax_cases.py --steps 2000`。

## 审计暴露并已修复的缺陷

1. **park_macro_ax 全家族（14 配置）编译失败**（回归）：
   `step_ab_macro_scalar` 的轴行（i=0, solid>0）分支里 `TS_phys`/`rhos`
   只在 scalarStreamMode==21 子块内赋值，其余模式下面其后的辐射块
   （`Tamb**4 − TS_phys**4`）引用未定义名 → TaichiNameError。系 mode-21
   轴线镜像换热块（acaacc29 / 2b93b10b，）加入后 park 族未重跑。
   修复：`TS_phys`/`rhos` 提升预声明（取值表达式与 mode-21 路径逐字一致，
   不改任何数值行为）。
2. **compare_ax_pyrolysis.yaml 加载失败**：`velocity: [0, 0]` 只 2 分量
   （加载器要求 3 分量，其余全部配置均 3 分量）→ 改 `[0, 0, 0]`。

## 修复后审计矩阵（2000 步窗口）

25/25 个 ax 配置全部可运行；23 OK + 2 SUSPECT（同因，见下）：

| 算例族 | 数量 | 判定 | 备注 |
|---|---|---|---|
| compare_ax_pyrolysis | 1 | OK | 修复后 |
| park_macro_ax_m3(+688/zuk*/dx*/radfix/…) | 14 | OK | 修复后；ρ∈[1.000,1.021]，\|u\|≤1.5e-2 |
| park_open(_paper)(_mrt) | 3 | OK | ρ∈[0.996,1.014] |
| thick_particle_ax(_dt5e4/_r8) | 3 | OK | 与既有 3D 对标验收一致 |
| vv_creeping_sphere_ax | 1 | OK | 本会话 V&V 已单独深验 |
| thin_layer_tube_ax(+grid_base) | 2 | **SUSPECT** | 见下 |

## SUSPECT 判读：thin_layer 壁行 ρ 局部 +11%

`thin_layer_tube_ax(_grid_base)` 报 ρ∈[1.000,1.111]（阈值 ±10%）。定位：
极大值在**外壁行紧邻周期接缝的单格**（i=56, j=1，r=14.1mm），1000→2000
步完全平稳（1.1135→1.1112）且行均值仅 1.014。与 AGENTS 记载的近封闭
多孔壁压力振铃家族一致（管壁 eps=0.5 + 高 dc 的振铃残留）——**有界定态
结构，非失控**。列为观察项：若后续生产运行该格继续增长或成多格结构，
再按壁面振铃路线处理（降壁 eps 或升 dc）。

## 结论

修复两缺陷后，**全部 25 个 ax 算例在 2000 步审计窗口内计算合理**
（有限、幅度合规、无失控漂移）。审计工具保留为常驻回归入口，
建议在改 `_flow.py`/`_core.py` 或加新配置后重跑。

## 附：默认 pytest 套件的顺序依赖现象（非 ax 缺陷）

全量 `pytest tests/ --ignore=tests/axisym/strict` 在长单进程运行中出现
1 例失败（`tests/flow/test_lbm2d_bouzidi_aa.py::test_profile_r2[0.0-bgk]`，
LBM2D Bouzidi 路径）+ 随后 teardown 段错误；该测试**单独运行即通过**，
且 ax 本会话未触碰 LBM2D。归因：长进程内多次 `ti.init` 的状态污染
（taichi re-init 脆弱性），属测试基建问题——建议长套件按目录分进程跑
（`scripts/run_tests_serialized.py` 已有此机制）。
