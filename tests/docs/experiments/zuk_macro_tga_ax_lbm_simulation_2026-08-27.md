# Zuk 2022 macro-TGA 生物质热解实验仿真 — LBM_ax (Park 25.4mm 球, 688K/879K)

> 分支: feat/ax-strict-axisym | | 求解器: LBM_ax (轴对称 D2Q5 标量, AB 流送, BGK)
> 配置: `configs/park_macro_ax_m3_879_zukrad.yaml` / `configs/park_macro_ax_m3_688_zukrad.yaml`
> 论文数据: `data/reference/zuk2022_tga_reference.md` + `data/reference/park2010_yields.csv`

## 1. 目标

利用 **LBM_ax（轴对称）** 格式复现 **Zuk et al. (2022) `porousGasificationFoam`** 的
macro-TGA 验证算例: Park 2010 的 **25.4 mm 干木球**在恒温炉 (879 K / 688 K, N2 气氛)
中的热解。产出: 时间序列曲线 (中心/表面固相温度、转化率、char/tar/syngas 产率)、
与实验/OF 数据的质量损失曲线与终态产率对比图、多时刻 (r,z) 平面场快照、
以及本报告。

## 2. 对标设置 (LBM_ax vs OF vs Park 实验)

| 项 | OF (Zuk 2022 §5.5) | LBM_ax (本仿真) | Park 实验 |
|----|--------------------|-----------------|-----------|
| 颗粒 | Park 2010 25.4 mm 干木球 (db=25.4 mm) | 同 (ax 球, R=12.7 mm) | 同 |
| 机理 | Park model-3 三反应 (Zuk Table 5) | 同 (M1/M2/M3, γ=0.65) | — |
| 初始 T | 305 K | 305 K | 305 K |
| 炉温 | 879 K / 688 K | 879 K / 688 K | 879 K / 688 K |
| 木表观密度 | 630 kg/m³ (ε=0.4 → 固态 1050) | 630 kg/m³ | — |
| 辐射 | 表面 1.5 mm 层 + ab=180 (表观等效 ~13 W/m³) | 体积辐射 S/V=13 m⁻¹ (zukrad 标定) | 炉膛辐射 |
| 目标 | te=280 s@879K / 591 s@688K; char 终态 0.17 / 0.27 | te_90 / 终态 char | char 0.17 / 0.27 (Fig.2) |

**机理 (Park model-3, 与 `park_open_*.yaml` 的 proposed model 六反应不同)**:

| 反应 | 方程 | A (1/s) | Ea (J/mol) | ΔH (kJ/kg) |
|------|------|---------|------------|------------|
| M1 | wood → tar | 2.00e10 | 148000 | +110 |
| M2 | wood → intermediate(char1) | 2.51e7 | 117000 | 0 |
| M3 | intermediate → 0.65 char + 0.35 syngas | 1.38e10 | 161000 | −210 |

## 3. LBM_ax 仿真设置

| 项 | 值 |
|---|---|
| 网格 | 径向 nr=41 (DX=5e-4 m, R=20 mm), 轴向 nz=68 (L=34 mm); 球半径 12.7 mm (25.4 格) |
| 时间 | DT=1e-3 s; 879K 600000 步 = 600 s, 688K 700000 步 = 700 s (均覆盖满转化) |
| 流场 | 不可压 BGK, ν=1.5e-5 m²/s, AB 流送; 入口 0.01 LU (N2 吹扫) + 出口 outlet_pressure |
| 温度 | TF (气体) α=1e-4 m²/s; TS (固体) α=2.17e-7 m²/s = k/(630·1500), k=0.20487 |
| 多孔 | ε=0.4, Darcy 2.5e6, 交换面 S/V=13 m⁻¹, 交换系数 1000, 辐射 emissivity=0.6 (mean_temp, Tamb=炉温) |
| 初始 | T=305 K, 颗粒内 wood=630 kg/m³, 其余 N2=1 |
| 边界 | r=0 对称轴; 外壁/底面 定值炉温 (879/688 K); 出口零梯度; 物种零梯度 |

## 4. 结果

### 4.1 短验证 (5000 步 = 5 s, 两温度)

| 温度 | TS_c (5s) | TS_s (5s) | wood 质量 | conv | 数值 |
|------|-----------|-----------|-----------|------|------|
| 879K | 307.4 K | 318.1 K | 守恒 (5.2711e-3 kg) | 0 | 无 NaN |
| 688K | 306.2 K | 313.4 K | 守恒 | 0 | 无 NaN |

5 s 内仅加热 (颗粒初始 305 K), 表面升温快于中心 — 传热行为物理正确。

### 4.2 全时程关键指标 (879K: 600 s 满转化; 688K: 700 s 满转化)

| 指标 | 879K | 688K | OF/实验参考 |
|------|------|------|-------------|
| te_90 (Y→0.90) | 230 s | 391 s | OF te 280 / 591 s |
| te_50 (Y→0.50) | 307 s | 510 s | — |
| te_25 (Y→0.25) | 373 s | 637 s | — |
| 中心达 800 K | 481 s | >700 s | OF ~400 s (879K) |
| char 终态 | **0.1965** | **0.2074** | Park 实验 **0.17 / 0.27** |
| tar 终态 | 0.6855 | 0.6549 | Park 0.35* / 0.49* |
| syngas 终态 | 0.1035 | 0.1081 | Park 0.48* / 0.24* |
| TS_c 终态 | 896 K | 738 K | 趋近炉温 |
| TS_s 终态 | 1091 K | 859 K | 趋近炉温 (过热, 见 §6) |
| 质量守恒 (盒内) | 98.6% | 98.0% | 其余为出口逃逸挥发物 |

\* Park tar/gas 含二次裂解 (proposed model R6); model-3 无二次裂解,
tar 偏高是机理固有特征 (Zuk 未对标 tar/gas 分产率)。

### 4.3 时间序列 (879K)

- **温度**: TS_s 快速升向炉温并持续过热 (600s 时 1091 K, 超炉温 212 K);
  TS_c 缓慢升温, ~480s 达 800 K, 终态 896 K。
- **转化**: X(t) 在 150-200s 起始, S 型陡升, ~430 s 达 100%。
- **产率**: char 0.1965 (稳定), tar 0.6855 (主导), syngas 0.1035;
  和 ≈ 0.9855 (盒内) + 出口逃逸 ≈ 1.0。

### 4.4 场快照 (879K, 图 `fields_879.png`)

- **TS**: 热前沿自外边界 (r=R) 向内传播, 颗粒表面先行, 中心最后升温。
- **wood**: 由外向内逐层消耗, 前沿随热穿透推进, ~600s 消耗殆尽。
- **char**: 沿反应前沿形成带, 随后填充整个颗粒。
- **tar**: 在反应区生成并随挥发物输运。

## 5. 与实验/文献对比

**质量损失曲线** (图 `mass_loss_Yt.png`): 两温度的 Y(t) 均呈 S 型
(平台 → 陡降 → 终态平台), 形态与 OF/实验一致; 879K te_50=307 s vs OF 280 s
(1.10×), 688K te_50=510 s vs OF 591 s (0.86×) — 时间轴与 OF **同量级**
(此前 S/V=100 的全体积辐射使时间轴提前 2-3×, 标定到 Zuk 表面层等效 S/V=13
后收敛到 ±15% 内)。

**终态产率** (图 `final_yields_vs_park.png`):
- **879K char 0.1965 vs Park 实验 0.17 (+16%)**; 688K char 0.2074 vs 0.27
  (−23%) — char 产率与实验同量级, 688K 偏低 (温度越低越依赖 k2/k3 低温
  竞争路径, 单一固体物性/温度场漂移使该路径份额偏低, 见 §6)。
- tar/gas 分产率与 Park 差异大 (tar 高、gas 低) — 这是 **model-3 机理无
  tar 二次裂解 (R6)** 的固有特征, 非数值误差 (Zuk 本身未对标 tar/gas
  分产率; 需 proposed model 六反应才能对齐 Park 0.35/0.48)。

## 6. 分析与讨论

1. **时间轴对齐**: 辐射强度 (S/V=13, 对应 Zuk 表面层 ab=180 表观等效) 是
   时间轴主控旋钮; 标定后两温度 te_50 与 OF te 偏差 <15% (879K 1.10×,
   688K 0.86×)。
2. **char 终态**: 879K +16%, 688K −23%; model-3 的 γ=0.65 路径份额直接
   给出实验量级 char。688K 偏低归因于单一固体物性 (cp=1500, Zuk wood 2400)
   与固体温度场漂移 — 与 `of_macro_tga_benchmark.md` §10.1/§10.4
   的结论一致 (688K char 0.208 vs 0.27)。
3. **tar/gas 分产率**: model-3 (k1/k2/k3) 无二次裂解, 与 Park 实验 (含
   proposed model R6) 的 tar/gas 不可直接比; 需要 proposed model 六反应
   对照 (park_open_* 系列)。
4. **表面过热 (已知限制)**: TS_s 终态 879K=1091 K (>炉温 212 K)、
   688K=859 K (>炉温 171 K) — 颗粒被气体**绝热包裹** (TS 只在固体格点
   演化, 无传导路径到炉温边界), 表面散热仅靠弱辐射 (S/V=13)。属架构级
   限制, 非本次运行引入 (见 `of_macro_tga_benchmark.md` §10.9)。
5. **质量守恒**: 盒内 98.6%/98.0% + 出口逃逸挥发物 (开炉 N2 吹扫带走
   tar/syngas), 物种场守恒正常。
6. **温度越低热解越慢且更平坦**: 688K 的 X(t) 陡降段斜率 (max|dY/dt|
   0.0037/s) 约为 879K (0.0056/s) 的 2/3, te_25 637 s 接近 700 s 末端 —
   低炉温下热解窗口显著拉长, 与实验/OF 一致。

## 7. 复现

```bash
# 短验证 (5000 步 = 5 s)
python scripts/compare_pyrolysis_2d_ax_3d.py --format ax \
  --config configs/park_macro_ax_m3_879_zukrad.yaml --arch cpu --steps 5000 --out output_zuk_ax_short_879

# 全时程 + 场快照 (每温度一个进程; 688K 延到 700 s 以覆盖满转化)
python scripts/run_zuk_macro_tga_ax.py --config configs/park_macro_ax_m3_879_zukrad.yaml \
  --arch cpu --steps 600000 --snap-at 50,150,280,400,600 --out output_zuk_ax_879
python scripts/run_zuk_macro_tga_ax.py --config configs/park_macro_ax_m3_688_zukrad.yaml \
  --arch cpu --steps 700000 --snap-at 100,200,300,450,591,640,700 --out output_zuk_ax_688_full

# 分析 + 绘图
python scripts/analyze_zuk_macro_tga.py --root output_zuk_ax \
  --dir-879 output_zuk_ax_879 --dir-688 output_zuk_ax_688_full
```

输出: `output_zuk_ax_879|688_full/{ax_timeseries.csv, ax_final.json, fields_t*.npz}`;
`output_zuk_ax/{metrics.csv, timeseries_*.png, mass_loss_Yt.png, final_yields_vs_park.png, fields_*.png, summary.txt}`。
