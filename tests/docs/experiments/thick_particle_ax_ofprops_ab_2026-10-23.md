# 热厚颗粒 ax 腿 A/B：原热参数 vs 远程最新 ax 热参数（OF v2606 体相基准）

日期 · 分支 `develop`（`100e9fa7`，含 P0 冻结表观口径修复）· 算例 `configs/thick_particle_ax.yaml` 家族

## 0 这份报告回答什么

把热厚单颗粒 ax 算例的**固相热物性**从原配置（constant α=3.4e-7 / k=0.20487 /
cp=1500）切换为**远程最新 ax 家族同款**（`benchmarks/park3_ax/final_u01/`：
Trange [250,2300]、thermalDiff **derived** = k/(cp·rhos_ref) 冻结表观口径、
conductivity/capacity **mixture**，OF v2606 体相基准 species 热值），45 s 闭炉
热解的响应是什么？其余一切（几何、动力学、BC、归档钉位）逐字不动。

这不是"哪个参数对"的裁决——本算例（闭炉 873 K、6 mm 球）没有直接实验锚点，
Zuk macro-TGA 是薄床小球场景不能搬。本报告记录**切换的定量影响**，供后续
参数选型与 2D/3D 同参数对照使用。

## 1 A/B 设计

| 项 | baseline | ofstrict |
|---|---|---|
| 配置 | `thick_particle_ax.yaml` | `thick_particle_ax_ofstrict.yaml`（本报告新增） |
| thermalDiff | constant 3.4e-7 | **derived**（α=k/(cp·rhos_ref)，rhos_ref=400 冻结） |
| conductivity | constant 0.20487 | **mixture**（wood 0.2046 / inter、char 0.0936） |
| capacity | constant 1500 | **mixture**（wood 1800 / inter、char 1054） |
| Trange | [300, 2000] | [250, 2300] |
| 其余 | 几何/动力学/BC/采样/归档钉位两腿逐字相同 | 同左 |

- 有效 α 初值：baseline 3.40e-7 恒定；ofstrict wood 相 0.2046/(400·1800)=**2.84e-7**，
  炭化/中间体化后降至 0.0936/(400·1054)=**2.22e-7**（mixture 相质量加权，随反应漂移）。
- rhos_ref 冻结语义：IC 加载 rho=400 / porosity=0.4 → `set_porous_solid` 的
  `add_rho_solid` 后冻结 t=0 表观密度 400（2D/3D/ax 同机制；见 `100e9fa7` P0）。
- 参数忠实性：ofstrict 的热物性五项与远程 `ax_T688_final_u01.yaml` 逐项一致
  （含注释口径）；远程的 rhos_ref=630 属其 Zuk 球 IC，本算例按自身 IC 取 400。
- runner：`scripts/experiments/thick_particle_ax_ofprops_ab.py`（仿
  `2d_thick_pyro_temp_sweep.py`：ruamel 加载 → patch arch=cpu → production 45 s
  → 解析 sampling CSV）。两腿均 arch=cpu（本机无独显），同硬件对比有效。

## 2 运行设置

| 项 | 值 |
|---|---|
| 几何 | 球心 (0, 0.150) m、R=3 mm，轴对 0.300 m 炉管；DX=5e-4 |
| 网格 | nx=33（径向含轴行）× ny=600 = 19800 格 |
| 时长 | endTime 45 s、DT=1e-3 → 45000 步；采样每 0.5 s |
| 炉温 | 四面 thermalFluid fixedValue **873 K**；thermalSolid none |
| 工况 | 闭炉零流（flow 静止）；porousModel darcy 2.5e6、ε=0.4 |
| 耗时 | 两腿合计 8m17s（cpu 串行） |

DERIVED 模型下 host 无法求 d_lu，径向-FV 子步进不武装（m=1，既有提示）：
α·dt/dx² ≈ 2.8e-7·1e-3/(5e-4)² ≈ 1.1e-3 ≪ 0.25，显式 CFL 内，无稳定性风险。

## 3 结果汇总（45 s 终点读数）

| 指标 | baseline | ofstrict | Δ（ofstrict − baseline） |
|---|---|---|---|
| conv（1−W/W₀） | **1.0000** | 0.9196 | −0.0804 |
| wood 残留（mf） | 1.2e-19 | 3.99e-06 | +0.0804 |
| char（mf） | 0.1479 | 0.0388 | −0.1091 |
| tar（mf） | 0.0001 | 0.0641 | +0.0640 |
| syngas（mf） | 0.8521 | 0.7145 | −0.1376 |
| intermediate（mf） | 2.6e-12 | 0.1023 | +0.1023 |
| TS 中心峰（K） | 941.8 | **731.1** | −210.7 |
| TS 中心终值（K） | 897.1 | 731.1（=峰，仍在升） | −166.0 |
| TF 中心终值（K） | 892.6 | 760.4 | −132.2 |
| t(conv 5%)（s） | 25.0 | 29.5 | +4.5 |
| 质量闭合 | 1.00006 | 1.00008 | 两腿均守恒 |

产物合计校验：baseline 0.1479+0.0001+0.8521+~0+~0 = 1.0001；
ofstrict 0.0388+0.0641+0.7145+0.1023+0.0804 = 1.0001（均含 wood 残留）✓。

转化曲线数据：`tests/docs/experiments/data/thick_particle_ax_ofprops_ab.csv`
（91 点 × 2 腿）。ofstrict 末段斜率仍陡（44→45 s conv +3.1 个百分点），
**反应在 45 s 末明显未完成**；baseline 在 ~40 s 前已收敛到 1.0。

## 4 解读

1. **α 更低且随相变漂移 → 中心升温慢一档**。ofstrict 有效 α 初值就低 17%
   （2.84e-7 vs 3.40e-7），炭化后进一步降到 2.22e-7（−35%）；baseline 恒定。
   后果直接写在温度上：TS 峰 941.8 → 731.1 K（−211 K），且 ofstrict 的峰即终值
   （单调上升未回落），说明 45 s 结束时固相还在被气相加热。
2. **温度水平决定反应路径完成度**。941.8 K 下三反应走完：intermediate→char+
   syngas 无残留（2.6e-12）、tar 二次反应完全（1.2e-4）。731.1 K 下
   wood→intermediate 走完大半，但 intermediate→char+syngas 未完成（10.2% 残留）、
   tar 未完全二次反应（6.4% 残留）。这与低温热解"中间体/焦油累积"的定性图像一致。
3. **baseline 中心超炉温 68.8 K 是既有行为**（TS 941.8 > 炉 873；2D/3D 厚颗粒
  对照中 641.7–653.4 K 的过热记录同源），非本次引入。
4. **两腿质量均闭合（6–8e-5 相对）**，无 NaN、无发散；切换参数不破坏守恒与稳定。
5. t(conv5%) 25.0→29.5 s（+18%）：点火判据（5% 转化）推迟，同样源于升温慢一档。

## 5 结论与后续

- 切换远程最新 ax 热参数后，本算例 45 s 内**不再完全转化**（1.0000→0.9196），
  中心温度峰值降 211 K，产物从"syngas 主导（85.2%）"变为
  "syngas 71.4% + intermediate 10.2% + tar 6.4% + char 3.9%"的混合分布。
  影响全部来自固相热物性，量级与 α 差（−17% → −35%）自洽。
- 本算例无直接实验锚点，不据此裁决参数优劣；建议后续：
  1. ofstrict 腿延长至 90–120 s，取完全转化时间 te 与终态产物，检查
     "intermediate/tar 残留"是否随加热继续清零；
  2. 与 2D/3D 同参数（derived+mixture）对照，验证跨格式一致性（R13 精神）；
  3. 若有闭炉实验数据（873 K、6 mm 球），以 te 与 TS 峰为标定量再做选型。

## 附：复现

```bash
.venv/Scripts/python.exe scripts/experiments/thick_particle_ax_ofprops_ab.py --out tmp/thick_ax_ab
# 单腿/冒烟：--legs ofstrict --steps 200
```

- ofstrict 配置：`configs/thick_particle_ax_ofstrict.yaml`（输出隔离 `runs/*_ax_ofstrict`）
- 原始 sampling：`tmp/thick_ax_ab/sampling_ab_{baseline,ofstrict}/`（91 点 × 7 项）
- 汇总：`tmp/thick_ax_ab/summary.json`
