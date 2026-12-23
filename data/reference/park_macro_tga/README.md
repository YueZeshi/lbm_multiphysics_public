<!--
========================= ⚠️ 数据替换横幅（必读） =========================

本目录的 ofax（轴对称）数据已由上游原版重跑替换：
  求解器：pjzuk/porousGasificationFoam @ a9da3e5 (origin/main)，OpenFOAM-v2606
  实跑  ： 03:53–07:27（六个炉温 633/688/736/783/831/879，均 0→800 s）
  生成器：docs/audit/tools/regen_refdata.py + regen_anchors.py + regen_manifest.py

被替换的旧 ofax 数据来自 的一次运行，求解器
（YueZeshi/porousGasificationFoam-openFoam8 @ 0b267ee）带两个移植回归：
  R1  SrhoCachedValid_ 自赋值 ⇒ 产气源项冻结在 3.59e-11 kg/(m3 s)
  R2  RRg(i) 应为 RRg(j)      ⇒ gas / targas 组分源项互换
旧备份：/home/yzs/dev/refdata_backup/（18 文件，逐字节校验）
缺陷详情：docs/audit/porousGasificationFoam_original_defects.md
替换报告：docs/audit/porousGasificationFoam_v2606_six_temperature.md

⚠️ of3d 仍是 旧构建，本轮未重跑。
   ⇒ 下文「3D 与 ax 的差异：晚期温度 ≤0.1 K、终产率 0.0%」等一致性结论
     在新树上不再成立；of3d 与 ofax 不得同表比较。

⚠️ m0 口径已变：旧 ofax m0 = 5.341410e-03 kg（楔形量，未乘 360/3）；
   新 ofax m0 = 4.451175e-05 kg（几何初始固相质量，与温度无关）。
   归一量 m/m0 可直接比较，绝对量 kg 不可。

⚠️ endTime 已统一：旧数据各档 500–1500 s，新数据全部 800 s。
   因此 anchors.csv 中 te_* 列若在原窗口内未穿越，会显示为空。
==================================================================================
-->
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

# Park macro-TGA 全温度对标数据集

生物质球(半径 12.7 mm)在管式炉中的宏观热重实验与多孔介质气化求解器
`porousGasificationFoam` 仿真的对标数据集,用于新求解器开发对标。

## 数据来源

- **实验**: Park 等人 macro-TGA 实验,随 `porousGasificationFoam` 上游教程分发
  (`tutorials/macroTGA_experimentalData/`)。
- **of3d**: `porousGasificationFoam` 全 3D 仿真(360° 圆柱 O-Grid,18132 单元,
  4 核并行)。
- **ofax**: `porousGasificationFoam` 轴对称 wedge 仿真(±1.5° 扇区,4180 单元,
  串行;与 3D 的对比验证见 `benchmarks/of8/macroTGA_688K-wedge-fine-comparison/`)。

两者求解器相同:OpenFOAM 8 (Foundation) 版 `porousGasificationFoam`,
未优化数值设置(PBiCG/DILU, nNonOrthogonalCorrectors 1, CrankNicolson 0.3,
maxCo 0.2, maxDeltaT 0.01),物理模型:非均相热解(volPyrolysis,
wood→char1→char)+ heterogeneousP1 辐射 + constCONV 气固换热,层流,无重力。

## 温度级别与命名约定

仿真壁温/样品初温:炉温 T_wall(气相),样品初始 305 K。

| 级别 | 实验失重列(整定温度) | 实验温度曲线文件 | 仿真壁温 | endTime |
|---|---|---|---|---|
| 633K | 633 | 638K_temperature_park.dat(标称 638 K,同一炉次) | 633 K | 1500 s |
| 688K | 683 | 688K_temperature_park.dat | 688 K | 1200 s |
| 736K | 736 | 无 | 736 K | 800 s |
| 783K | 783 | 无 | 783 K | 600 s |
| 831K | 831 | 无 | 831 K | 600 s |
| 879K | 879 | 879K_temperature_park.dat | 879 K | 500 s |

注:Park 数据中失重列名(整定温度)与温度曲线文件标称相差最多 5 K
(633/638、683/688),系热电偶读数与整定值之差;688K 级别沿用教程
macroTGA_688K 的 688 K 壁温约定。

## 目录结构

```
<T>K/
  experiment/                 实验数据(见下)
  of3d/                       3D 仿真数据
  ofax/                       轴对称仿真数据
```

### experiment/
- `massdrop_<T>K_column.csv` — 失重曲线: `time_s, m_over_m0`(源
  massdrop_park.dat 对应温度列,40 s 间隔)
- `temperature_park.csv`(仅 633/688/879K)— `time_s, T_surface_K, T_center_K`
- 误差文件按原样归档(688K_temperature_errors.dat、879K_temperatura_errors.dat,
  根目录 massdrop_errors.txt)。**注意**:massdrop_errors.txt 中的质量值与
  massdrop_park.dat 同温度列不一致(疑为 Park 论文中其他工况),对标时慎用。

### of3d/ 与 ofax/
- `temperature_probes.csv` —
  `time_s, T_gas_center, T_gas_mid, T_gas_surface, Ts_solid_center, Ts_solid_mid, Ts_solid_surface`(K)
  探针位置见各 `meta.json`(3D 沿 +y 轴;ax 沿楔形中面 +x 轴,
  近轴探针在 r=0.4 mm 以避开坍缩轴)
- `mass_yields.csv` — 固相各组分质量与归一化产率:
  `time_s, m_total_kg, m_wood_kg, m_char1_kg, m_char_kg, m_total_m0, m_wood_m0,
  m_char1_m0, m_char_m0, m_gas_plus_tar_m0, Ts_avg_K`
  - m0 为初始固相总质量(见文件头与 meta.json)
  - 组分:wood(原料木)→ char1(中间焦)→ char(终焦),质量守恒 m_total = m_wood + m_char1 + m_char
  - m_gas_plus_tar_m0 = 1 − m_total/m0,即已释放热解气+焦油产率
  - 产率积分:对全场 ∫ρs·(1−porosityF)·Yi dV,体积由 polyMesh 精确计算
    (与 checkMesh 逐位一致);**ax 数据的广延量已乘 360/3° = 120 还原完整轴对称体**
- `meta.json` — 求解器/网格/初末时间/m0/耗时等元信息

### summary_yields.csv(根目录)
各温度级别 × 数据源(experiment/of3d/ofax)的终点产率汇总。

## 已知特征(对标时注意)

1. 模型中心温度在热解段出现过冲(688K: ~1000 K @ 450 s,超过炉温),
   为该求解器成焦放热 + P1 辐射耦合的固有行为;Park 实验同样观测到中心
   超过炉温(688K 级别实验 center 峰值 722 K),但模型过冲更大。
2. 终态残余固相 ~0.23 m/m0(688K),与实验终点 0.242 接近。
3. 3D 与 ax 的差异:晚期温度 ≤0.1 K,终产率 0.0%,瞬态相位差内部 ≤10 s
   /表面 ~15 s(受 3D 自身离散误差限制,见对比报告)。
