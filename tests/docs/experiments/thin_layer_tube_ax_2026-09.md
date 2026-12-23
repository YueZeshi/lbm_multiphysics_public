# 管内生物质薄层热解算例: thin_layer_tube_ax 

## 1. 算例目标与设置

用户需求: 管内生物质**薄层**热解 — 考虑辐射、两侧大孔隙率石棉固定、一侧射流入口、
**圆柱壁面建模**、沿用 Park 2010 六步动力学、生物质高孔隙率全大孔 (Darcy 系数与
厚颗粒算例差数量级)。

格式: **LBM_ax** (轴对称 r-z) — 圆柱几何+壁面环域的自然选择。

| 项 | 值 |
|---|---|
| 域 | r∈[0,14 mm], z∈[0,60 mm], DX=0.25 mm → nr=57, nz=240 (13,440 格) |
| 时间 | DT=1e-4 s, 90 s (9e5 步) |
| 射流 | z=0 面孔板 (r∈[6,12] mm 全固体) 中央孔口 r<6 mm, 入口 0.04 LU (=0.1 m/s, 300 K N2) |
| 石棉塞 | z∈[10,13] 与 [16,19] mm, eps=0.95, darcy 2.5e3 (石棉, 极易渗透) |
| 生物质层 | z∈[13,16] mm (3 mm 薄层, 全截面), eps=0.9, darcy 2.5e4 (比厚颗粒 2.5e6 低 100 倍, 全大孔), wood 150 kg/m³ |
| 管壁 | r∈[12,14] mm 全长, eps=0.5, darcy 2.5e8 (近封闭+导热+气固交换), 右面 TS fixedValue 873 K (炉) |
| 辐射 | SURFACE_UNIFORM (mean_temp), Tambient=873 K, surfaceSV=100, 分区 emissivity (壁 0.9/板 0.2/石棉 0.8/生物质 0.9) |
| 动力学 | Park 2010 六步 (paper R6=4.28e6, 同 thick_particle_3d) |
| 边界 | left=r0 轴对称, right=壁面+TS 873, down=射流入口, up=outlet_pressure |

配置: `configs/thin_layer_tube_ax.yaml`; 分析: `_tmp/analyze_thin_layer.py`;
采样: `sampling_ax_thin/` (0.5 s 间隔, 全组分质量+TS/TF 点+出口通量)。

## 2. 修复的框架缺陷

### 2.1 set_poro_Darcy 多分区整场覆盖 (LBM2D/LBM3D/LBM_ax 共有)

`init_field` 语义是整场 from_numpy — 配置路径逐分区调用 `set_poro_Darcy(s, coef)`
时, 第二个分区会把第一个分区的系数场清零。本算例需要 3 种渗透率 (生物质/石棉/壁),
暴露此缺陷。**修复**: 三格式的 `set_poro_Darcy`/`set_poro_Darcy_Forchheimer` 改为对
现存场取 `np.maximum` 逐分区累积 (场初始为零, 首次调用精确; 与 set_porous_solid
的交换系数 max 累积模式一致)。掩膜探针确认 4 系数 (1e8/2.5e7/2.5e4/2.5e3) 各就各位。

### 2.2 z 面 flow BC 对含固格点强制盖章 (LBM_ax)

`apply_flow_BC`/`_aa`/`_aaax` 对 z 面全部格点 (含固体/近封闭多孔格) 重建入口/出口
平衡态 → 被盖章的近封闭壁面格成为"被泵压的封闭腔" (rho 0↔4.5e9, 200 步内爆炸)。
**修复**: 三个调用内核对 `solid[i,j] > 0` 的面格跳过盖章 (开放部分由流体邻居驱动)。
注: 入口速度 `bc_v` 按 **LU** 直接使用 (非物理 m/s), 0.1 m/s = 0.04 LU。

### 2.3 BC 名称映射表过期 (LBM_ax _info.py, 仅显示)

横幅名称表 {1:"wall",2:"inlet",3:"outlet"} 与 BC_FLOW enum (1=inlet,2=outlet,3=wall)
正好颠倒, 造成"边界错乱"假象 (实际赋值一直正确)。已按 enum 修正。

### 2.4 近封闭多孔壁 (eps<0.2) 阻尼不足

Guo 2009 阻力按 eps 缩放 (β=eps·ν·dc): eps=0.05 的壁面格几乎无阻尼、惯性仅 5%,
压力波持续振铃并与其他数值扰动耦合放大。eps=0.5 + darcy 2.5e8 (β≈0.19/步) 稳定。
**经验**: ax 近封闭固体区用 eps≥0.5 + 高 dc, 或 eps=0 全固体 (孔板)。

## 3. 轴线列 TS 过热: 已定位根因并修复 

### 3.1 根因链 (三层)

1. **pure-shift 轴面细致平衡破坏**: TS 体积分布 H=r·g 的 pure-shift 流送
   (H_dst=H_src) 在内部格成对抵消, 但轴线格 (i=0, 交错 r0=dx/2) 的 q3(−r)
   出域弹回自身、q1(+r) 只发出 r0 加权, 却从格 1 收到 r1=3·r0 加权 —
   单侧 O(1) 入流, 逐格平衡给出 φ₀ⁿ⁺¹ = (5/6)(φ₀+dS) + (1/2)φ₁,
   系数和 4/3 > 1, 不动点 **φ₀ ≈ 3φ₁**。
2. **static pure 旁路**: `if ti.static(dest == -2): h_val = H_collided[q]`
   使 TS 无视 _scalar_stream_mode 恒走 pure shift (mode 表成死代码) —
   历史提交 d77328f 当时就记录过 "pure shift over-heats — TS_c 3906 K"。
3. **ω≈2 到达量反转饥饿**: ω≈1.994 碰撞 H_coll = 2Heq − H 把带源格权重的
   到达量 (r_{i+1}/r_i 倍 Heq) 反转为近零/负 (负侧折叠进 q0) — 跨面通量
   被饥饿, 轴线格无法积累热量, 与 3× 钉扎竞争形成自加速 runaway
   (5 s 触及 1300 K 钳制)。

### 3.2 修复 (src/LBM/LBM_ax/_flow.py `_ab_scalar_stream` step 2)

最终实现按流送模式分派（`_scalar_stream_mode`，新增配置键
`basic.scalarStreamMode`，默认 16 = 分支尖端实验值不变）：

- **删除 TS static pure 旁路**（`if ti.static(dest == -2): h_val = H`）—
  TS 回归 mode 表（默认 mode 0 = r-ratio，历史验证基线；到达量恒为局部
  权重，无 ω≈2 反转）。
- **轴面 (i=0↔1) 分支**：
  - **r-ratio 内部（mode 0）**：跨面种群**重定向弹回**源格对面槽（无通量
    解耦）— r-ratio 内部所有其他到达量均为局部权重，此时双弹回在两侧都
    严格精确（均匀保持 + 守恒）；轴线格仅丢失 O(D) 径向导热。
  - **pure 内部（mode≥1）**：非对称修复 — 轴格发出不缩放、到达轴格按
    r0/r1 缩放（更新系数和恰为 1：φ₀ⁿ⁺¹=(5/6)(φ₀+dS)+(1/6)φ₁）。
  - **物种（恒 pure）：不修复** — 温度非守恒量可用非对称修复，物种质量
    守恒测试会失败（任何缩放跨面都泄漏全局 H）；物种轴线浓度 quirk 为
    既有独立问题。
- **新增配置键** `basic.scalarStreamMode`（默认 16 不变；本算例用 0）。

中途否决的候选（记录避免重蹈）：pure-shift 轴面双弹回 — 破坏格 1 的均匀
保持（其 q1 槽到达量需轴格的 r₀ 加权 0.0833φ，自弹回给 0.25φ → +11%/步
膨胀）；face 权重 (r₀+r₁)/2 传输 — 不动点 2φ₁ 仍 >1；τ 下限抬高与
cylCorrection=1.0 — 实测均无效（反转饥饿与过弛豫无关）。

### 3.3 验证

- 均匀+源探针: 轴线 = 中径 = 4.0 K/s (源项完整积分, runaway 消除)。
- 回归: tests/axisym 全套 (除 slow) — TS confinement / 物种守恒 / 
  config path / Poiseuille / Womersley 全过; 4 个失败 (AA/SLBM+MRT 的
  Guo half-step 解耦、force impulse) 在干净树上同样失败 — 既有, 与本修复
  无关 (分支尖端 mode-15 实验遗留)。

## 4. 90 s 运行结果 (修复后: mode 0 + 轴面修复, SV=100, α_s=3.4e-7)

| 量 | 修复前 | 修复后 |
|---|---|---|
| 转化率 X(90s) | 0.641 | **0.986** |
| char 产率 | 0.144 | **0.540** |
| tar / syngas (盒内+出口) | 0.017+0.049 / 0.055+0.188 | 0.022+0.087 / 0.038+0.163 |
| 轴线 TS 峰值 | 1300 K (钳制, 5 s 即触) | 1213 K (放热峰, 有界回落) |
| TS 层近壁 (90 s) | 588 K | 707 K |
| 全程稳定性 | 无 NaN 但轴线钳制 | 无 NaN 无钳制, u_max=0.04 恒定 |

物理图像 (修复后): 均匀物理速率升温 (~13 K/s, 与 εσSV·ΔT⁴/ρcp 解析值
吻合) → ~45 s 放热点火 (R4/R5, 轴线峰 1213 K 后回落) → 转化 98.6% 完成
→ 慢速升温路径产 char 为主 (R4/R5 竞争 R6), 部分挥发物被射流扫出出口。
图: `output_thin_layer/analysis.png`。

残留近似: 轴面解耦使轴线列丢失 O(D) 径向导热 + 放热峰略高 (1213 K > 炉温
873 K, 有界回落, 非钳制); 物种轴线浓度 quirk 既有。

## 5. 后续工作

1. ~~**AA 路径同型修复**~~ — 已合并主 worktree 扩展: `apply_axis_temperature_
   conduction` (保守轴面径向导热 FV 通量) 已接线 AB/AA/AAax/SLBM 四路;
   `_ab_scalar_stream` 轴面修复为 AB 专有 (AA 读侧 r-ratio 约定自平衡)。
2. **炉壁外表面 fixedValue 873 的实际加热通路**: STL 体素化网格在 r=14 mm
   处截断, 外侧一列补零格 (框架约定) 使壁区与右面 TS BC 隔离 — 目前炉
   加热主要靠辐射 (壁面导热通道弱)。可考虑 ax 支持 r 向 zone 直写掩膜。
3. ~~**采样器出口通量绝对值**~~ — 主 worktree 扩展用 `sp_boundary_H` 笼记
   账本实现精确端面物种通量 (0.25 mm 重跑验证: 账本逃逸 1.56e-4 kg vs
   质量余额 1.66e-4 kg = 94% 闭合; 旧采样口径 36.8-53.3%)。global_
   integral 本身的归一化单位仍待统一 (相对量正确)。
4. **物种轴线浓度 quirk** (pure 内部 + 历史轴面行为): 独立问题, 修复需
   满足 N2 闭环守恒测试。主 worktree 的 `_reseed_species_face_adv` 与
   `sp_boundary_H` 账本为后续基础。
5. pure-shift 内部模式的 (2/r) 球形算子残留 (mode-8/14/15/16 线) 与本修复
   正交, 待该线自行收敛。
6. **网格收敛重跑** : 轴面导热内核验证 — 0.25 mm 重跑峰值
   1210 K 尖峰消失 (终态 max T 781.7 K 平滑), 转化时间线前移 ~10%
   (t50 53.50 vs 59.65 s), 账本闭合 94%; DX=0.20 mm 腿已启动 (config `output_thin_layer_ax_grid/configs/dx200.yaml`,
   1.125M 步, 日志 `_tmp/dx200_run.log`; 机器负载下预计 ~3.5 h), 待确认
   峰值/产物分配网格无关性恢复 — 判据: 峰值 TS 应停在 ~782 K 附近
   (而非修复前 0.2 mm 的 1295.5 K), 产物分配向 0.25 mm 修复后行靠拢。
   主 worktree 网格研究报告:
   `docs/audit/thin_layer_tube_ax_grid_independence.md`。
