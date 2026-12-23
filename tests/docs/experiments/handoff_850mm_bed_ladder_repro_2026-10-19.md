# 交接文档 850mm 三层床阶梯复现 + 求解器缺陷定级（）

> 对应交接文档：_tmp/legacy_import/untracked_progress/docs/handoff_biomass_pyrolysis_simulation.md
> 复现目标算例：石英棉 | 生物质(5mm) | 石英棉 夹心，R=15mm x L=850mm 轴对称管，15 K/min 升温 300->800 K。
> 仓库真实匹配配置：configs/ax_bed_850mm_full.yaml（非交接文档里不存在的 configs/studies/packed_bed_biomass_*.yaml）。
> 分支：develop @ 5a09c2565。环境：.venv (py3.12.12, taichi 1.7.4)。

## TL;DR
交接文档描述的三阶段阶梯（Phase1 流场 / Phase2 传热 / Phase3 化学反应）从未被该文档作者实际跑过（其脚本 run_flow.py 路径写死 D:/YZS/lbm/、pipeline_run_all_phases.ps1 用被禁的 uv run lbm 且在配置缺失时直接 exit 1）。
我按文档意图依次重建了三个 leg 并复现：
- Leg 1（普通流场）PASS —— 与归档读数一致，求解器无漂移。
- Leg 2（传热）未能按文档意图出结果，但定位并修复了一个真实的求解器缺陷 —— ax 标量 streaming kernel 的 scatter-race 把固体温度场（TS）在第一步后冻结。修复后传导回归测试从红变绿。
- Leg 3（化学反应）machinery 验证通过，但未点燃 —— 因为 TS 冻结导致床层最高只到 350 K，远低于点燃所需的 ~700 K；动力学（Park model-3）本身正确，只是窗口太短（200 s 只到 350 K，要到 700 K 需 ~33 min）。

## 关键缺陷发现（影响 leg 2 / leg 3）

### 缺陷 1（真实，已修）：ax 标量 fused kernel 的 scatter-race 冻结 TS
- 位置：src/LBM/LBM_ax/_step_sources.py 的 _fused_scalar_body（@ti.func 单 ndrange 循环：先清零本 cell 的 *_G_comp，再 collide+stream 散射到邻居）。
- 因果：邻居在迭代序中更早被处理时，已经把出射 population 散射进本 cell 的 G_comp；本 cell 的清零随后抹掉它。Phase-5 性能融合（提交 2c82c691）把原先两个独立 @ti.kernel（reset_scalar_G 仅清零 + step_ab_scalar_sources 仅处理，顺序调用）合并成了一个 ndrange 循环，引入了竞争。
- 量级：LU 单步失守 21.88% 库存；DF2Q5 守恒 numpy 复刻精确守恒，而 Taichi 路径欠扩散到冻结。传导回归 test_ax_slab_conduction_mode20 RMS=0.418（门 0.06）红。
- 修复（本树）：保留 fused body，新增独立 @ti.kernel _zero_scalar_G + 宿主侧 _zero_then_step_scalar_sources，把清零与处理拆成两个 launch，恢复融合前的调用序。
- 上游同缺陷的另一种修法：gitee/develop 的提交 8c222cd37（fix(ax): restore the scalar kernels the Phase-5 fusion broke）选择回退融合（恢复两个 kernel + 调用点回到 reset_scalar_G() + step_ab_scalar_sources()）。两修法冲突，合并时需二选一（见末尾 open items）。
- 验证：pytest tests/axisym/test_ax_conduction_analytic.py -o addopts='' -> 2 passed, 2 xfailed（修复前 1 failed, 1 passed）。

### 缺陷 2（配置层，非求解器）：交接算例的几何/BC 语义错误
交接文档 / 我初版探针把升温 ramp 放在 thermalFluid（气流）且管壁行 solid==0（圆柱 zone 半径 0.016 落在轴网格最后一行之外，体素化留空）。实际传热/反应只在固体 cell 发生（_step_sources.py:1422-1423 门控 solid[i,j]>0）。参照仓库自带三明治配置 configs/studies/ax_bed_sweep/ramp15.yaml + configs/thin_layer_tube_ax_r15.yaml 修正：
- 几何 cylinder -> box（让最后一行 i=nr-1 有 solid）；
- ramp 从 thermalFluid 移到 thermalSolid；
- 石英棉/生物质补 exchangeSurface/Coef（沿用 configs/qz_wool_biomass_bed_2d.yaml 的 100/100、468/8）。
- 注：configs/studies/packed_bed_biomass_*.yaml 是 zone: ALL 整管多孔 + DX=0.0002,DT=0.005（nu_LU=1.875 超 BGK 稳定限，R20 反例），不是文档描述的三明治，且不可直接跑。

### 缺陷 3（驱动脚本层，已修）：ax 物种双列表读错槽
ax 把 FIX 物种（wood/intermediate/char）存 sp_FIX_S，其余（N2/tar/syngas）存 sp_S；lb.specieName 是全局序。探针脚本 sp_field('wood') 用全局序索引 sp_S 读了 tar 的存储（wood sum=0）。修正为按 lb.species_objs[].FIX 映射各自列表。求解器 init_specie 本身正确（wood 落 sp_FIX_S[0]）。

## Leg 结果

### Leg 1（流场，PASS）
scripts/experiments/ax_bed_850mm_flow_leg1.py，161700 步（=1 滞留时间 42.5 s），OMP8，墙钟 1747 s。
| 判据 | 预测 | 实测 |
|---|---|---|
| A 三层堆 d(rho) | 3.3e-2 | 2.5745e-2 (-22.0%) |
| B 全域 d(rho) | 6.9e-2 | 6.6257e-2 (-4.0%) |
| C Poiseuille u_cl/u_mean | 2.0000 | 1.99927 |
| D 质量通量 M_out/M_in | 1 | 1.00125 |
| E 有限性 | - | PASS, rho in [1.00000,1.09539] |
与归档 devlog e--2 读数（2.64e-2/6.48e-2/1.9993/1.00177）一致 -> 尽管 _evolution.py 自上次读数后 +59/-14，求解器无漂移。

### Leg 2（传热，修复前冻结；修复后判据待重写）
修复 scatter-race 后，参照 test_ax_wall_dirichlet_max_principle.py 的标准 LU 装置验证 TS 墙体 Dirichlet + 交换路径真实工作。判据需基于"墙体 15 K/min 升温、TS 前缘按 erfc 推进、床中心在合理时间被加热"重写（原文档无定量判据）。

### Leg 3（化学反应，machinery PASS / 未点燃）
scripts/experiments/ax_bed850_leg3_pyrolysis_probe.py，157700 步=200 s，OMP8，墙钟 562 s，exit 0。
- A 冷启动 wood 守恒 1.80e5->1.80e5（k(300K)=3.4e-16, k(800K)=4.34，比值 1.28e16，Arrhenius 在 300 K 休眠）PASS
- B wood 单调降 = True；C char 在 wood 降后升 = True；D 固体质量守恒 = True
- E 气体产物 tar=9.47e-11, syngas=1.13e-23（约0）
- F 有限性 PASS；rho in [0.99999988,1.23617]；TF_max=300.0（气流只被交换加热，床只到 350 K）
- 结论：反应 machinery 全链路工作（物种初始化、FIX/非FIX 存储、反应接线、质量守恒、有限），但 200 s 窗口只到 350 K，远低于点燃；需更长 endTime 或更快 ramp 才能实际点燃（约短 30 倍）。

## 复现产物（落盘，非 _tmp）
- 脚本：scripts/experiments/ax_bed_850mm_flow_leg1.py、ax_bed850_leg2_heat_probe.py、ax_bed850_leg3_pyrolysis_probe.py
- 配置：configs/ax_bed850_leg2_heat_probe.yaml、configs/ax_bed_850mm_leg2_heat.yaml、configs/ax_bed_850mm_leg3_pyrolysis.yaml、configs/ax_bed850_leg3_pyrolysis_probe.yaml
- 读数：runs/ax_bed850_leg1/summary.json、runs/ax_bed850_leg3probe/summary.json、runs/ax_bed850_leg2probe/（冻结诊断）
- 缺陷探针（已归档）：_probe_g/_probe_20k/_pure_ts_lu*/_fd_ref/_stage_dump/_iso_scalar/_np_d2q5/_fullgrid/_gradprobe/_ab_probe2/_mech/_diag_ts/_radial_test/_bc_dump2/_probe_counts 等

## Open items（待用户决策）
1. 旧仓库迁移：gitee/develop（=6f2882727）含 85 个近期提交，含 8c222cd37（同缺陷的回退式修复）。是否整合并入 vs 只 cherry-pick？以及 scatter-race 修法采纳上游回退 vs 保留本树 fused 修法（二者冲突）。
2. 重写 leg-2 定量判据并据冻结修复后重跑判分。
3. leg-3 用更长 endTime / 更快 ramp 重跑以实际演示点燃（machinery 已验证）。
