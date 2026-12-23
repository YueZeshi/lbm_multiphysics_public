# porousGasificationFoam @ OpenFOAM-v2606 — OF × 实验 整理数据集

本目录把 **上游原版 `porousGasificationFoam`（`pjzuk/porousGasificationFoam` @ `a9da3e5`，OpenFOAM-v2606）**
的六炉温运行结果，与 **Park macro-TGA 实验**（失重 + 中心/表面温度）整理成可直接对比的表。

- **求解器实跑**： 03:53–07:27（六温度并行，均 `t = 0 → 800 s`）
- **生成脚本**：`docs/audit/tools/build_dataset.py`（可重跑，无手抄）
- **上游报告**：`docs/audit/porousGasificationFoam_v2606_six_temperature.md`
- **本目录取代**：`data/reference/park_macro_tga/*/ofax/`（ 带 R1/R2 回归的旧构建）

---

## 文件

| 文件 | 内容 |
|---|---|
| `of_ax_level<K>.csv` | OF 轴对称结果，161 行（每 5 s）：气相/固相 中心/表面 温度、气体平均/最高温、固相各组分归一化质量、累计产气、产气速率、压强峰峰值、球内速度 |
| `exp_level<K>.csv` | 实验，时间轴为「失重 40 s 网格 ∪ 温度曲线原始采样」：失重、失重误差（仅 683/879 K 有）、中心温度、表面温度、`T_source` 列标明温度来源 |
| `summary.csv` | 每温度一行：模型/实验中心峰与峰时、实验表面峰、峰值差、末态质量、失重 RMSE、行数 |

### 列说明（`of_ax_level<K>.csv`）

| 列 | 单位 | 说明 |
|---|---|---|
| `time_s` | s | 输出时刻（5 s 间隔，`writeInterval 5`） |
| `T_gas_center_K` | K | 球心格（r=0.44 mm, z=−1.0 mm）气相温度 |
| `T_solid_center_K` | K | 同格固相温度 |
| `T_gas_surface_K` / `T_solid_surface_K` | K | 贴球面 52 格均值 |
| `T_gas_mean_K` / `T_gas_max_K` | K | 332 个球内格的气相均值 / 最大值 |
| `m_*_m0` | – | 固相各组分质量 / m0；`m_total_m0` 为三者之和 |
| `gas_produced_kg` | kg | 累计产气 `∫SρdV·dt`（**总体积基**，见下） |
| `gas_rate_kg_s` | kg/s | 产气速率 |
| `p2p_Pa` | Pa | 全场压强峰峰值 |
| `U_pellet_mean_m_s` / `U_pellet_max_m_s` | m/s | 球内速度均值 / 最大值 |

`m0 = 1050 · Σ(1−ε₀)·V = 4.451175e-05 kg = 44.51 mg`（几何初始固相质量，与温度无关）。

---

## 数据来源与已知问题

### OF 侧

- 网格：轴对称 3° 楔形（±1.5°），4180 格；球 R=12.7 mm，332 格，ε₀=0.40，初温 305 K。
- 六温度**只改 `0/T`**（球内 332 格保持 305 K，球外与 inlet/wall 改炉温），网格/物性/动力学全同。
- 体积/坐标由 `constant/polyMesh` 散度定理现算（网格经 `renumberMesh`，**结构化索引不成立**）。

### 实验侧

| 来源 | 内容 | 覆盖 |
|---|---|---|
| `park_macro_tga/<K>K/experiment/massdrop_{K}K_column.csv` | 失重曲线 | 全六温度 |
| `park_macro_tga/<K>K/experiment/temperature_park.csv` | 中心/表面温度 | 仅 633 / 688 / 879 |
| `park_macro_tga/fig3/park_fig3_T{K}_{center,surface}.csv` | **Park 2010 Fig.3 矢量数字化** | **全六温度** |
| `park_macro_tga/massdrop_errors.txt` | 失重误差 | 683 / 879 |
| `park_macro_tga/688K_temperature_errors.dat` | 中心温度误差 | 688 |
| `park_macro_tga/879K_temperatura_errors.dat` | 中心温度误差 | 879 |

**本数据集一律用 `fig3/` 作为实验温度来源**（六温度齐全）。该数字化来自 Park 2010 Fig.3 第 5 页的
**矢量图元**（非位图 OCR），标定残差 0.12 s / 0.04 K，并做过四重独立验证（636.92/722.42/794.40/862.58 K
对独立记录差 ≤ 0.5 K）。早期只有三档的 `temperature_park.csv` 在六温度对照里会留下 736/783/831 的空洞。

### ⚠️ `massdrop_errors.txt` 两列标签标反了

文件头写 `#879K ... #688K`，但数值与 `massdrop_park.dat` 逐点比对：

| 标着 `#879K` 的列 | 683 K 列 | 标着 `#688K` 的列 | 879 K 列 |
|---|---|---|---|
| 0.983 (t=100) | **0.980** | 0.670 (t=100) | **0.670** |
| 0.893 (t=200) | **0.891** | 0.462 (t=150) | **0.461** |
| 0.669 (t=300) | **0.663** | 0.300 (t=200) | **0.296** |

⇒ 标 879 的实为 **683 K**，标 688 的实为 **879 K**。本数据集在读取时按实际温度归位
（`build_dataset.py::massdrop_errors` 有注释）。

### ⚠️ 实验温度曲线的非单调性

实验中心峰减自身炉温：

| 炉温 | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| 实验超温 K | +3.9 | +34.4 | **+58.4** | +25.3 | −5.9 | −16.4 |

**非单调**（783 正、831 负）。不要在这两档之间插值，也不要当成趋势读。

---

## 对照结论（`summary.csv` 直接读出）

| 炉温 | 模型中心峰 K | 实验中心峰 K | 差 K | 失重 RMSE |
|---|---|---|---|---|
| 633 | 596.73 | 636.92 | **−40.19** | 0.0678 |
| 688 | 849.63 | 722.42 | **+127.21** | 0.0313 |
| 736 | 846.73 | 794.40 | +52.33 | 0.0373 |
| 783 | 866.23 | 808.24 | +57.99 | 0.0340 |
| 831 | 839.71 | 825.04 | +14.67 | 0.0481 |
| 879 | 865.11 | 862.58 | **+2.53** | 0.0380 |

三点读法：

1. **高温端几乎准确**：879 K 差 2.5 K，831 K 差 15 K。
2. **中温端偏差最大**：688 K 差 +127 K、736 K 差 +52 K，而 **736 K 的实验本身超炉温 +58.4 K**（六档最大），
   模型的超温方向正确但幅度偏大。
3. **633 K 是唯一反向**：模型 −40 K，因为反应结束后球内温度被冻结（能量方程 0 次迭代判收敛，
   见上游报告 §2.8 的 O7），而实验继续升到 637 K。

⇒ O6（末段放热过冲）的偏差**随温度非单调**，不是单一系数偏大，而是 char1→char 放热的温度敏感性占主导。

---

## 未包含：3D

`data/reference/park_macro_tga/*/of3d/` 仍是 旧构建（同样带 R1/R2 回归）。
3D 六温度已于 重跑（18132 格，`mpirun -np 4`），跑完后会以 `of_3d_level<K>.csv`
补充进本目录。**在此之前不要混用 `of_ax_*` 与 `of3d/`。**

---

## 复现

```bash
# 重跑本数据集（只读上游算例目录 + 仓库已有参考数据，不重新跑 CFD）
cd /mnt/d/YZS/lbm_multiphysics
.venv/Scripts/python.exe - < docs/audit/tools/build_dataset.py
```

作图：`docs/audit/tools/make_of_vs_exp_T6.py`（六温度中心温度对照）、
`make_of_vs_exp_all.py`（失重四格 + 温度误差带）、`make_figs.py`（六温度总览）。
