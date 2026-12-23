# 350 mm Axisymmetric Schematic Reactor — Historical Failed Geometry Trial

> Historical one-step smoke test on tree `13d0f7be897533cb26d277a6eec4c04f696ec3da`; not a current-tree validation. The porous/material mask was not loaded (porous cells=0), so this is not a valid porous-bed flow result. Geometry/config reconstruction needs correction and a new run before reuse.

**判定：首步数值通过，但材料层未真正加载，不能作为有效多孔床层结果。** 本次已发现并留档一个待修配置问题：`invert` 在当前IC循环中的位置与之后porous写入互相冲突，需按调用顺序重构几何mask后重跑。

## 模型与几何

| 项 | 实测值 |
|---|---|
| 配置 | `configs/ax_qz_biomass_qz_350mm_schematic.yaml` |
| 原始Fluent网格 | `exp_33757.msh` 未提供；未导入，不等价于原网格 |
| 轴对称求解器 | LBM_ax，BGK/AB，CPU f32 |
| 结构网格 | nr=49 × nz=700 = **34,300 cells**，DX=0.5 mm； radial actual extent=24.5 mm，axial=350 mm |
| 图示目标Fluent数量 | 33,757 quads（结构格较目标多543，+1.61%） |
| 图示尺寸 | L=350 mm，最大半径24 mm，入口半径1.5 mm，出口半径4 mm；出口圆锥用5 mm分段的旋转矩形/阶梯近似 |
| 材料层 | quartz wool 182–187 mm、BIO 187–190 mm、quartz wool 190–195 mm |

材料参数是暂用旧案例值，不是图中给出的测量数据：quartz wool ε=0.90、Darcy=5e5；BIO ε=0.40、Darcy=2.5e6；BIO密度暂设600 kg/m³。入口速度暂按相关旧案例假设0.01 m/s。

## 首步试跑读数

| 项 | 读数 |
|---|---:|
| 请求/完成步数 | 1 / 1 |
| 模拟时间 | 0.001667 s |
| 计算用时（含首步初始化/JIT） | 56.66 s |
| 流体密度范围 | 0.9999998–1.0344828 |
| 全域最大速度 | 0.0100000 m/s（与入口指定值同量级） |
| 有限性 | 首步流体 rho/v 均有限 |

**重要：这只是初始化后的一步烟雾测试，不是稳态速度或压降结果。** 它不能用于判断床层内速度分布或流动收敛。

## 几何掩膜核验（发现失败）

脚本从求解器实际 `solid` 场读到 7,136 个 solid mask cells，但 porosity field 未创建/未识别，报告实际 porous cells=0。掩膜可视化也证实材料层未呈现为绿色多孔区；因此不能把配置声明的三段层误报为实际加载成功。下一轮应先拆分“通道墙 mask”与“多孔层 solid fraction”，确保invert不会覆盖多孔层或其标志，然后重新跑完整首步与mask断言。

## 证据文件

- `actual_material_mask.png`：实际已加载 mask 分类（本轮显示出多孔层缺失）
- `velocity_final.png`：首步速度大小场（只作初始化烟雾测试）
- `trial_fields.npz`：保存的场数据与实际材料分类
- `trial_report.json`：脚本生成的原始统计和配置哈希
- 运行脚本：`scripts/experiments/run_ax_350mm_schematic_trial.py`

试验基于工作树 HEAD `13d0f7be897533cb26d277a6eec4c04f696ec3da`；配置哈希 `e68d4d747f31b5dff3e4123220099da437f7df727d91b0dc96d2f57cf7aaf55b`。