# docs/audit/tools — porousGasificationFoam 对标工具链

本目录是 [`porousGasificationFoam_v2606_six_temperature.md`](../porousGasificationFoam_v2606_six_temperature.md)
与 [`porousGasificationFoam_upstream_v2606_validation.md`](../porousGasificationFoam_upstream_v2606_validation.md)
两份报告的可复算脚本。全部只用 Python 3 标准库（WSL 侧无 numpy）；作图脚本需要 matplotlib，
通过 Windows 侧 `.venv/Scripts/python.exe` 运行。

## 读 OpenFOAM 结果

| 脚本 | 用途 |
|---|---|
| `ofstat.py` | OpenFOAM ascii 读取 + 网格几何 + 场统计。`geom <case>` / `stat <case> <t...>` / `series <case>` |
| `logscan.py` | 求解器日志 → CSV（time, produced, lost, rate, Qrel, rhoMax, rhoMin, cumContErr, Tgmin, Tgmax） |
| `src_series.py` | 逐时刻积分 `Srho` 场：`∫SρdV` 与 `∫Sρ(1−ε)dV` |
| `case_summary.py` | 单算例单行汇总（产气/失重/速率峰/p2p/速度/守恒残差/RMSE） |

**注意**：`ofstat.py` 的体积/坐标一律由 `constant/polyMesh` 现算（散度定理）。
本算例的网格经过 `renumberMesh`，**结构化索引 `i = ir*76 + k` 不成立**——
早期用它分配体积曾得出错误的守恒账。

## 温度扫描

| 脚本 | 用途 |
|---|---|
| `center_t.py` | 球心格与球面 52 格的气相/固相温度 → `center_T_<case>.csv` |
| `tables.py` | 六温度总表（产气/速率峰/m/m0/实验/RMSE/p2p/速度/出口通量） |
| `rmse.py` | 与 Park 实验在**共同窗口**内逐点算 RMSE（旧/新两版对照） |
| `worst.py` | 各温度最差偏差及时刻 |
| `bal.py` | 各温度 `∫moutG dt` 与末态 `ΔM` |
| `peaksum.py` | 各温度峰值汇总 |

## 数据集替换（data/reference/park_macro_tga）

| 脚本 | 用途 |
|---|---|
| `regen_refdata.py` | 用新跑结果重写 `<T>K/ofax/{mass_yields.csv, temperature_probes_1s.csv, meta.json}` |
| `regen_anchors.py` | 按仓库 `scripts/cases/of_macro_tga_anchors.py` 的**同一判据**重算 `anchors.csv` / `summary_yields.csv` |
| `regen_manifest.py` | 更新 `manifest.json`（ofax 块 + caveat） |
| `schema_check.sh` | 校验新旧文件列数/行数兼容 |
| `selfcheck2.py` | 校验 `wood+char1+char == m_total` 与 `m_total_m0 + gas_tar == 1`（容差 1e-6，等于打印精度） |

**m0 口径**：必须取几何初始固相质量 `1050·Σ(1−ε0)·V`（与温度无关）。
早期版本误用 `t=5 s` 的固相质量，高温档已有失重，导致 m0 随温度漂移（4.451→4.283e-5 kg）。

## 作图

| 脚本 | 输出 |
|---|---|
| `make_figs.py` | `fig_massdrop` / `fig_rate` / `fig_pressure` / `fig_velocity` |
| `make_center_fig.py` | `fig_center_T`（六温度球心温度，左气相右固相） |
| `make_center_vs_exp.py` | `fig_center_T_vs_exp`（叠加 Park 实验 638/688/879 K） |

运行方式（Windows 侧 matplotlib，经 stdin 传入避免路径翻译）：

```bash
cd /mnt/d/YZS/lbm_multiphysics/docs/audit/tools
/mnt/d/YZS/lbm_multiphysics/.venv/Scripts/python.exe - < make_figs.py
```

## 审计与校验

| 脚本 | 用途 |
|---|---|
| `status.sh` | 六算例进度（`t` / `^End` / 时间目录数） |
| `stamp_audit.sh` | 时间戳审计：确认所有读数都来自目标那次运行，不是更早的产物 |
| `freshness.sh` | 派生 CSV 是否晚于其源 log |
| `thin_logs.sh` | 抽稀 `*_log.csv`（每 50 行留 1）到可入库体量；端点保持无损 |
| `final_lf.sh` | 提交前 LF/UTF-8 检查（R08） |
| `run_gates.sh` | `make doc-links` 等价检查 |

## 环境注意

- 编译与运行必须 `source /home/yzs/OpenFOAM/OpenFOAM-v2606/etc/bashrc`；
  `Allwmake` 是 `#!/bin/sh`，须用 `bash ./Allwmake`（直接执行会在 dash 下 `source` 失败）。
- 运行脚本**不要**加 `set -e`：bashrc 的 `pop_var_context` 会报错并提前退出。
- `controlDict` 的 `#includeFunc` 是 OpenFOAM.org 语法，ESI v2606 不支持，须改写成显式 function object。
- `constant/radiationProperties` 的 `scatterModel constant` 在 v2606 应写 `constantScatter`。
