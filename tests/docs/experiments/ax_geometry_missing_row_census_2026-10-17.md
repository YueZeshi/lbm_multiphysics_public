# ax 几何栅格器缺行：从「射流个案的绕法」升级为实测的结构性缺陷清单

日期：（ 勘误） | 分支：`fix/ax-fused-scalar-body-kernel-nesting` | 码树：工作树（HEAD 在后续记录为 `c0be4389`；原判决生成时为 `7427cd0c`）

## 0. 目的与判决范围

`tests/docs/experiments/jet_setup_root_cause.md` §5 登记：ax zone 无法覆盖最外径向行，候选修法是按格心栅格化或扩展几何网格；任何修改都影响所有 ax geometry 构型，因此需 `scripts/audit_ax_cases.py` 全量与 OpenFOAM 锚点 A/B。

本文保留已核验的几何事实、配置暴露面与流量读数；修订此前未经证实的温度短路判断。无生产求解器/栅格器代码改动。

## 1. 几何缺行机制

1. ax 场 `r_field=(i+0.5)dx`，`nr=int(Lr/dx)+1`；几何网格经 `StlReader` 创建，再因 `voxel_array[1:-1,1:-1,1:-1]` 裁掉一圈，ax loader padding 回 `(nr,nz)` 时末行留空（出处：`src/LBM/LBM_ax/_io.py:403,422-427`、`src/LBM/GEO/stl_reader.py:42-44,275`）。
2. strict PLIC 几何虽用 `gx=arange(nr+1)dx`、`gz=(arange(nz+1)-0.5)dx`，消费者按 cell index 及 `r0=i*dx` 解释，中心位置与场一致；此前“径向 node/轴向 cell-centre 混合约定”的推断已证伪。角点数组形状不能替代消费者索引语义。
3. 实际代码事实是栅格器结果在最外径向场行有缺口；这不是只影响射流的个案。

## 2. 配置暴露面

`_tmp/ax_geometry_outer_row_census.py` 当时扫描 314 个 ax 配置、403 个 zone：24 个 zone 有最外行缺口或声明越界，分布在 21 个配置。14 个 zone 外缘恰落在声明边界（1-cell gap）；10 个 zone 以越界 overshoot 规避。典型族包括 `configs/studies/ax_bed_sweep/*.yaml`、`configs/thin_layer_tube_ax*.yaml`、`configs/ax_jet_15mm_pipe_2mm_inlet.yaml`、`configs/ax_jet_poro_bed.yaml`、若干 jet-bed/QZ wool 配置。该普查是既有工作树数据，具体清单见本文件历史版本/仪器输出；须在修栅格器前重新跑以绑定新码树。

## 3. `ax_bed_sweep/ref.yaml` 实测

### 3.1 几何与流量侧

配置网格 `nr=69,nz=240,dx=0.25 mm`。真实 loader/solver 探针当时测得：zone_wall 在 row60-67（8 行）为 solid=0.5、Darcy=15.625；row68（r=17.125 mm）为 solid=0、Darcy=0，在 240/240 个 z 平面开放。旧 20k 发展段通量探针记载 row68 的环加权流量份额约 0.0516%，wall ring 0.3648%，bore 99.5837%。这说明该配置下流量贡献较小，不等于缺行无物理影响；数字仍应由完整日志复核后再作严格量化。

### 3.2 温度侧：实测 A/B（，已结案为「结构性 BC-on-void 伪影」）

**配置与读法升级**：此前的温度结论停留在代码审查（缺活性固相容量夹具）。 用 `_tmp/ax_wall_gap_ab.py` 跑了一组**隔离几何效应**的 A/B：基准 `_tmp/ax_wall_gap_ic_probe.py` 先证实 `initialCondition` 确实加载（IC 后全场 `TS_S` 有限=300 K，右边界 `fixedValue 873 K` 正确盖章），且 `add_rho_solid` 的温度门控（`src/LBM/common/_shared_io.py:271`）使墙行 IC `rhos=2200 kg/m3` - 推翻了早先「固体行 TS=0/未加载」的误读（该误读源自手搓的陈旧夹具，非真实 config 路径）。

**A/B 设计（60k 步，frozen `rhos`）**：旧 A/B 被一个隐藏混淆因子破坏 - `DSH_AX_REFRESH_RHOS` 默认开启，`seed_rhos_refresh_envelope` 在无 `porosityEvolution`/`darcyUdf` 的 config 上每步重写 `rhos` 为木材 FIX 之和（墙行该和为 0）；探针实测墙行 `rhos` 在 500 步内从 2200 蒸到 0。于是两臂墙都成了零热容，任何热偏差都被该 bug 主导。本组 A/B 设 `DSH_AX_REFRESH_RHOS=0` 冻结墙的 `rhos=2200`，且 patched 臂额外把 `rhos` 一并拷到 row68（使补行是「真墙」而非只补 solid 掩码）。

**结果（base vs patched，frozen `rhos`）**：

| 量 | base（缺行） | patched（补行=真墙） | 判读 |
|---|---|---|---|
| 最后行 \|M\| 份额 | 0.0515 % | 0.0014 % | 流量侧忽略（与 §3.1 普查 0.05 % 同族） |
| bore 份额 | 99.5837 % | 99.9656 % | 同上 |
| Q_out/Q_in | 1.0015 | 0.9980 | ~1，流动无扰动 |
| 外环 row68 BC 温度 | **873.0 K** | **873.0 K** | 两臂 identically - 炉温 BC 无条件盖章在最外行 |
| 真实墙行 60-67 TS | **NaN** | **NaN** | 两臂 identically - 真实墙没有有限固相温度 |
| wall-ring TS 能量 | 3.699273e-03 | 3.699273e-03 | 逐位相同 |
| layer/wall-ring TF 能量 | 0.0 / 0.0 | 0.0 / 0.0 | 未引入气相热 |

**判决**：(1) 缺行缺陷**结构性确认**为「炉温 BC 落在 void 的最外行」 - `fixedValue` 只认几何边界行，不受栅格器缺口影响，故补行与否两臂都在 row68 显示 873 K；(2) 该 A/B **不能给出热偏置的物理幅度** - 因为真实墙行的固相温度在两臂都独立为 NaN，且 `fixedValue` 不向真实墙传导；补行只把「被盖章的格」从 void 变成墙，但两臂都仍只在 row68 见到 873 K，wall-ring 能量逐位相同。早先「C2 热短路成立」仍作废；(3) 留下的真实问题是**独立缺陷**：真实墙行 60-67 的 `TS_S=NaN`，与缺行无关（`initialCondition` 加载了 300 K，但 stepping 后 NaN - 指向 `set_porous_solid` to `add_rho_solid` 路径或 porous solid 的 TS 播种在 ref 这条「木材 FIX 在 wall 无声明」的配置上未对墙生效）。它是「缺行」之外需另开专项的 bug。

**仍成立的方法论**：「BC 字段被写入」 != 「物理热量已传递」；温度 A/B 必须在有活性固相容量（`rhos>tol` 且 TS 有限）的格上按真实能量比较，否则读数无意义（本组正是靠冻结 `rhos` 才消除了第一层混淆，却撞上第二层 - 真实墙 TS=NaN）。

## 4. 射流关联与修法

射流孔板另有 `invert_solid` 全场翻转绕法，既有射流几何闭合结果不由本报告推翻；但它不能证明其他 ax zone 的末行都已覆盖。

候选修法仍为：(a) ax zone 按格心栅格化（可能整体移动几何）；(b) 扩展 ax 几何网格/调整裁剪与 padding（避免修改共用 2D/3D 行为）。任何生产修法都要先做隔离树逐位/几何 A/B，并满足 `scripts/audit_ax_cases.py` 全量及 OF 锚点重跑；不得仅凭该报告直接改生产栅格器。

## 5. 本轮结论与后续

- **已确认（几何）**：zone 栅格流程会留下最后径向行；当配置外壁恰止于声明域时，存在一格几何缺口；流量侧影响 <=0.05 %（`Q_out/Q_in`~1、bore 份额~99.6 %），可忽略。
- **已结案（温度，）**：缺行缺陷结构性确认为「炉温 `fixedValue` BC 落在 void 的最外行」 - 该 BC 只认几何边界行、不受栅格缺口影响，故 base/patched 两臂 row68 都显示 873 K、真实墙行都 NaN、wall-ring 能量逐位相同。A/B **未能**给出热偏置的物理幅度（真实墙 TS 在两臂都独立 NaN）。旧「C2 热短路成立」维持作废。
- **新发现的独立缺陷（与缺行正交）**：真实墙行 60-67 的 `TS_S` 在 stepping 后为 NaN（`initialCondition` 确实加载了 300 K，但 ref 这条「wall 未声明木材 FIX」的配置上 porous solid 的 TS 播种未对墙生效）。需另开专项排查（指向 `set_porous_solid`/`add_rho_solid` 路径或 porous-solid TS 播种），不在本栅格器修复范围内。
- **修法门槛不变**：候选修法 (a) 按格心栅格化 (b) 扩展几何网格/裁剪 padding，任一都需 `scripts/audit_ax_cases.py` 全量 + OF 锚点 A/B 隔离树逐位/几何复核；不得仅凭本报告改生产栅格器。
- **仪器纪律**：判据参考系须与被测对象同族；网格约定由消费者索引语义决定；「BC 字段被写入」≠「物理热量已传递」；A/B 的隐藏混淆因子（本例 `DSH_AX_REFRESH_RHOS` 默认重写 `rhos`）必须在读数前显式隔离并验证其惰性。
