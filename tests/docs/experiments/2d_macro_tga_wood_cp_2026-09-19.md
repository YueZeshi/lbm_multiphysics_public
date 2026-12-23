# OF 对标第二轮: Zuk Table 6 wood 相物性腿（LBM2D 平面，879K + 688K）

> 分支: feat/lbm2d | | 基准: `configs/park_macro_2d_m3.yaml` + 物性 override
> 驱动: `scripts/experiments/2d_macro_tga_of_benchmark.py --solid-cp/--solid-k/--solid-diff`
> 前序: `2d_macro_tga_of_benchmark.md`（cp=1500 旧腿 + 两个未归因偏差）
> 参考数据: `data/reference/zuk2022_tga_reference.md`（Zuk Table 6/10、Park Fig.2）

## 1. 动机与设置

旧对标（）留了两个系统性偏差：te@879K 偏快 −39%（归因已知：
cp=1500 是 Zuk char 相值，wood 相应为 2400——文档点名的"提升真实性最短
路径"）与 688K char −56%（未归因）。本轮做**单变量物性升级**检验归因：

- `capacity: 1500 → 2400`（Zuk Table 6 wood cp；经 TS 源项容量 ρ_s·c_p
  生效——辐射/气固换热/反应热全部 ÷1.6）
- `conductivity: 0.20487 → 0.25`、`thermalDiff: 2.17e-7 → 1.65e-7`
  （Zuk wood k 与对应扩散率；**仅记录用**——DX=DT=1e-3 下 D_lu=1.65e-4
  低于 ω=1.95 扩散底 4.27e-3，被 `_scalarField._init_mrt_rates` 地板抬高
  ~26×，新旧两腿 conduction 同在地板上，**cp 是唯一有效变量**，归因干净）
- 其余全部不动（辐射 emissivity 0.6、exchangeCoef、几何、动力学、网格
  40×40 DX=1 mm、AB+BGK）。时长：879K 600 s；688K 1200 s（te 预期 ×1.6，
  旧 600 s 窗口会截断——旧腿 590 s 已贴边）。

运行警告（如实记录，均既有）：TS 扩散底（见上）与气相 ν ω 钳位
（1.5e-5 m²/s → ω=1.83 > 1.8 被钳，~2% 等效 ν 偏差）。

## 2. 结果总表

| 量 | 旧 cp1500 | **wood cp2400** | Park/OF 目标 | 判定 |
|----|----|----|----|----|
| char @879K | 0.1905 | 0.1941 | 0.17 | +14%（旧 +12%，微离） |
| char @688K | 0.1183 | **0.2344** | 0.27 | **−56% → −13%** |
| char-T 曲线形状 | 0.118→0.19（平） | **0.234→0.194（陡）** | 0.27→0.17 | **实验斜率恢复** |
| te_90 @879K | 170 s（−39%） | 220 s（−21%） | OF te 280 s | 缺口收窄 ~一半 |
| te_90 @688K | 590 s（≈OF 591） | 895 s（+51%） | OF te 591 s | 巧合抵消被拆穿 |
| te_conv95 @688K | — | 590 s | — | 与旧 te90 数值巧合 |
| TS_c 峰值 @879K | 879.2 K | 879.4 K | — | 放热过冲保持 |
| TS_c 峰值 @688K | 692.4 K | 692.5 K | — | +4 K 过冲保持 |
| conv（质量守恒） | 1.0000 | 1.0000 / 1.0000 | — | 精确 |

688K 过程读数（1200 s 窗口的价值）：wood 98.3% 耗尽 @620 s 时 char 仅
0.0283 mf；char1（中间物）库存 0.109 mf @780 s 才开始大量转 char；
char1 排空 @~1090 s → char 终值 0.2344。**没有加长窗口就会误读为
"char 更少了"**——实际是反应列车整体后移，终值反而大幅上升。

## 3. 归因结论

1. **688K char −56% 未归因偏差 → 基本归因于固相 cp 相位**。单变量
   cp 1500→2400 使 688K char 0.118→0.234（Park 0.27，残差 −13%），
   char-T 曲线从"平"恢复到接近实验斜率（0.234→0.194 vs 0.27→0.17）。
   机理：cp 加大 → 升温放慢 → 颗粒在中间温度带暴露更久，M2（wood→char1，
   Ea=117 kJ）相对 M1（→tar，Ea=148 kJ）受益，char 路线产量上升。
2. **te@879K −39% 的主项确是 cp**：−39% → −21%。残差 −21%（~60 s）
   候选：conduction 地板 26×（球偏近等温、加热偏快）、气相 ν ω 钳位、
   圆柱 S/V 几何。879K 档 char 微升 +0.004（0.1905→0.1941）与"慢加热
   利 M2"方向一致，但仍 +14% 高于 Park——γ=0.65 机理骨架决定高炉温档
   产率的既有判断不变。
3. **旧"te 590≈591 s 精确命中"正式证伪**：正确 wood cp 下 688K te90
   = 895 s（+51%）—— 复核的"两个反向误差巧合抵消"判断被
   单变量实验直接证实。方向翻转（879K 偏快 / 688K 偏慢）提示剩余 te
   偏差不是单一物性标度，而是几何-换热路径差异（圆柱 vs 球、conduction
   地板在两档的作用不同），留待 ax/3D 腿交叉归因。
4. **形态量（放热过冲、守恒）对 cp 不敏感**：TS_c 峰值两档与旧腿一致
   （879.4 / 692.5 K）——R4 放热过冲是机理骨架性质，鲁棒。

## 4. 适用边界（沿用并加码）

2D 平面圆柱 vs Park 25.4 mm 球仍是跨几何量级对照（S/V 低 33%、DX 粗
一倍、气路横穿）；conduction 在地板上跑（有效 ~26× 物理值）是两代
2D 对标共有的已知畸变——要跑真 wood 扩散率需 DX ≤1.25e-4 m（网格
×64，单腿 ~day 级），或接入 ax mode-20 式标量子循环。本轮全部结论
限于"同几何同离散下的单变量物性敏感性"，不构成对 OF/实验的定量验证。

## 5. 复现

```bash
# 879K 腿（~67 min CPU 单线程）
.venv/Scripts/python.exe scripts/experiments/2d_macro_tga_of_benchmark.py \
    --tag 879_R127_wood --furnace 879 --radius 0.0127 \
    --solid-cp 2400 --solid-k 0.25 --solid-diff 1.65e-7
# 688K 腿（1200 s 窗口，~130 min；--steps 1200000）
.venv/Scripts/python.exe scripts/experiments/2d_macro_tga_of_benchmark.py \
    --tag 688_R127_wood --furnace 688 --radius 0.0127 --steps 1200000 \
    --solid-cp 2400 --solid-k 0.25 --solid-diff 1.65e-7
# 产物: tmp/tga2d_{tag}/（采样 CSV + conv_curve.csv）
```
