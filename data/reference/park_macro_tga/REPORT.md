<!--
本目录 = park_macroTGA_benchmark/（63 MB，未入库）的**提炼子集**，入库用于求解器对标：
  · experiment/ 与 mass_yields.csv / meta.json：逐字节原样拷贝
  · temperature_probes_1s.csv：由源的自适应细时间步（10 Hz 量级、每档 3-9 MB）线性
    插值到均匀 1 s 网格（1200 s 档 → 1201 行）；比产率序列的 5 s 原生间隔细，因为
    688K 中心温度过冲的整个升落只 ~15 s 宽，5 s 网格会丢峰形；
    峰值/时刻类锚点取自全分辨率源数据，故重采样不影响 anchors.csv 的任何数字
  · anchors.csv：按 scripts/cases/of_macro_tga_anchors.py 的判据（线性插值首穿越）
    从原样产率序列 + 全分辨率探针重算，LBM 侧分析脚本可直接对表
  · 三张 PNG 未入库（源目录仍在，REPORT.md §4 有内容索引）
重新生成 / 校验：python scripts/cases/import_park_macro_tga_benchmark.py [--check]

对源 README/REPORT 的一处勘误：其记载「633K 实验温度曲线仅末点一行」不成立，
源文件 633K/experiment/temperature_park.csv 是 20 s 间隔的完整序列（0→1200 s）。
-->

# Park macro-TGA 生物质热解全温度对标数据集与汇总报告

**日期**:
**用途**: 求解器开发对标(benchmark)数据集——实验 + OpenFOAM 3D + OpenFOAM 轴对称三方数据

---

## 1. 数据集概述

木质生物质球(半径 12.7 mm,初始温度 305 K,孔隙率 0.4)在管式炉中程序升温热解的
宏观热重(macro-TGA)实验与 `porousGasificationFoam` 求解器仿真对比数据集。
炉温覆盖 **633 / 688 / 736 / 783 / 831 / 879 K** 六个水平,每个水平提供三类数据:

- **experiment** — Park 等人实验数据(随 porousGasificationFoam 上游教程分发)
- **of3d** — porousGasificationFoam 全 3D 仿真(360° 圆柱 O-Grid,18132 单元,4 核并行)
- **ofax** — porousGasificationFoam 轴对称 wedge 仿真(±1.5° 扇区,4180 单元,串行)

两套仿真使用同一求解器(OpenFOAM 8 版 porousGasificationFoam)与**未优化数值设置**
(PBiCG/DILU,nNonOrthogonalCorrectors 1,CrankNicolson 0.3,maxCo 0.2,maxDeltaT 0.01),
物理模型:非均相热解 volPyrolysis(wood→char1→char 两步)+ heterogeneousP1 辐射 +
constCONV 气固换热,层流,零重力。

## 2. 温度级别与运行配置

| 级别 | 实验失重列(整定温度) | 实验温度曲线 | 仿真壁温 | endTime | 3D 耗时 | ax 耗时 |
|---|---|---|---|---|---|---|
| 633K | 633 | 638K 文件(标称) | 633 K | 1500 s | 8.3 h | 8.1 h |
| 688K | 683 | 688K 文件 | 688 K | 1200 s | 8.3 h | 2.9 h* |
| 736K | 736 | — | 736 K | 800 s | 4.8 h | 4.5 h |
| 783K | 783 | — | 783 K | 600 s | 3.7 h | 3.2 h |
| 831K | 831 | — | 831 K | 600 s | 3.0 h | 3.3 h |
| 879K | 879 | 879K 文件 | 879 K | 500 s | 2.7 h | 2.9 h |

*688K 的 ax 与 3D 为此前完成的 wedge-fine / full3D 基准算例(机器独占/共享导致耗时不完全可比)。
注:实验失重列名(整定温度)与温度曲线文件标称相差 ≤5 K(633/638、683/688),
为热电偶读数与整定温度之差;688K 级别沿用教程 macroTGA_688K 的 688 K 壁温约定。

## 3. 实验与仿真结果汇总

### 3.1 终点残余质量与失重 50% 特征时刻

| 温度 | 实验终点 m/m0 | of3d | of-ax | 实验 t50 | of3d t50 | of-ax t50 |
|---|---|---|---|---|---|---|
| 633 K | 0.321 @1000 s | 0.312 @1500 s | 0.307 @1500 s | 570 s | 603 s | 583 s |
| 688 K | 0.242 @1000 s | 0.230 @1200 s | 0.230 @1200 s | 366 s | 320 s | 311 s |
| 736 K | 0.211 @600 s | 0.212 @800 s | 0.213 @800 s | 265 s | 221 s | 221 s |
| 783 K | 0.226 @320 s | 0.200 @600 s | 0.201 @600 s | 202 s | 168 s | 171 s |
| 831 K | 0.191 @320 s | 0.190 @600 s | 0.191 @600 s | 172 s | 133 s | 138 s |
| 879 K | 0.171 @360 s | 0.182 @500 s | 0.184 @500 s | 140 s | 107 s | 114 s |

**要点**:
- 终点残余质量(即终焦产率)在全部六个温度上仿真与实验偏差 ≤ 2%(除 633K 为 −3~−4%);
- 失重 50% 时刻:仿真普遍比实验快 10–25%(低温端偏差更大),即模型升温/反应速率略偏快;
- 783/879K 实验数据记录较短(截止时失重曲线尚未完全走平),其实验终点值为记录末点而非平台值;
- **of3d 与 of-ax 终点产率差 ≤ 1.7%(全温度)**,轴对称简化在全部工况成立。

### 3.2 终点产率-温度关系(图:fig_final_yield_vs_T.png)

残余固相随炉温升高从 0.31(633K)单调降至 ~0.18–0.19(831–879K)并趋于平台,
仿真完整复现了该趋势与量级。

## 4. 图表索引

| 文件 | 内容 |
|---|---|
| fig_massdrop_all_temps.png | 六温度失重曲线:实验(黑圈)vs of3d(蓝)vs of-ax(红) |
| fig_temperature_panels.png | 633/688/879K 固相中心温度:实验 vs 仿真(633K 实验仅末点) |
| fig_final_yield_vs_T.png | 终点残余质量随炉温变化三方对比 |

## 5. 数据文件说明

```
<T>K/
  experiment/
    massdrop_<T>K_column.csv      # time_s, m_over_m0(40 s 间隔)
    temperature_park.csv          # time_s, T_surface_K, T_center_K(仅 633/688/879K;
                                  #  633K 源文件仅有末点 1200 s 一行)
    *.dat(仅 688/879K)          # Park 误差文件按原样归档;massdrop_errors.txt
                                  # 中数值与主数据不一致(疑为其他工况),对标慎用
  of3d/ , ofax/
    temperature_probes.csv        # time_s, T_gas_1..3, Ts_solid_1..3 (K)
                                  # 位置: 中心/中间(6.25mm)/近表面(12.2mm)
    mass_yields.csv               # time_s, m_total_kg, m_wood_kg, m_char1_kg,
                                  # m_char_kg, m_total_m0, m_wood_m0, m_char1_m0,
                                  # m_char_m0, m_gas_plus_tar_m0, Ts_avg_K
    meta.json                     # 求解器/网格/单元数/m0/耗时/探针坐标
summary_yields.csv                # 全温度 × 全来源 终点产率汇总
README.md                         # 数据列与约定详述
REPORT.md                         # 本报告
```

组分语义:**wood**(原料木)→ **char1**(中间焦)→ **char**(终焦),
m_total = m_wood + m_char1 + m_char;**m_gas_plus_tar_m0 = 1 − m_total/m0**
为已释放热解气+焦油产率。ofax 的广延量已乘 360/3° = 120 还原完整轴对称体,
m0(ax)= 5.3414e-3 kg,m0(3D)= 5.4261e-3 kg(差异源于样品球阶梯采样,±5%/−1.6%)。

## 6. 对标注意事项

1. **中心温度过冲**:模型在热解段出现远超炉温的中心温度峰(688K:~1000 K @ 450 s),
   为该求解器成焦放热 + P1 辐射耦合的固有行为,两套网格一致;Park 实验同样观测到
   中心超炉温(688K:722 K)但幅度小得多。以温度场对标时注意此系统性偏差。
2. **t50 系统偏快**:仿真失重速率整体偏快 10–25%,如新求解器对标,建议先复现该偏差
   基线再评估改进。
3. **633K 与 783K 级别**:633K 实验温度曲线仅一个末点;783K 实验失重记录短,
   对标时以曲线形状为主、终点值为辅。
4. 轴对称件(ofax)与 3D 的瞬态相位差:内部 ≤10 s、表面 ~15 s(688K 加密收敛研究结论,
   受 3D 自身离散误差限制),终态温度差 ≤0.1 K。

## 7. 复现信息

- 求解器:`porousGasificationFoam` @ OpenFOAM 8(Foundation 官方 deb + 用户编译求解器,
  `~/OpenFOAM/yzs-8/platforms/linux64GccDPInt32Opt/bin/`)
- 源码:`~/dev/porousGasificationFoam-openFoam8/`(H2 缓存优化与基线逐位一致)
- 算例:`~/dev/benchmarks/of8/macroTGA_<T>K-{ax,3D}/`(含全部日志与结果)
- 批处理与打包脚本:`~/dev/setup/{run_temp_case,run_temp_batch,run_packaging,
  compute_yields,make_benchmark_package,make_report_figures}.sh/.py`
- 求解器手册:`porousGasificationFoam_manual.pdf`
