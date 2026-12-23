# ax 反应类改用共享基类 + `elementary` 上 ax（）

分支 `feat/ax-reaction-base`（从 `develop@c12e4faa` 拉出）。
上一轮《生物质气化可行性调查报告》的结论是「气固反应在 ax 上跑不了」，本轮把那条限制拆掉。

---

## 0. 结论

> **ax 的 `Reaction` / `ReactionsAxial` 现在继承 `common/_reaction_base` 的同名基类**，
> `kinetics: elementary`（气固多反应物动力学）在 ax 上可用，
> `configs/studies/biomass_gasifier_ax.yaml` 实测跑通：
> **wood −23.0 %，ash/wood消耗 = 0.5000（摩尔化学计量精确）**。
> 代价读数：**6 条位级腿 SHA256 全部逐位不变**（两棵树已核验指向不同 `LBM.__file__`）。

---

## 1. 改了什么

| 文件 | 改动 |
|---|---|
| `src/LBM/LBM_ax/_chemical.py` | `Reaction(_SharedReaction)`、`ReactionsAxial(_SharedReactions)`；删掉本地公式解析器与本地 `has_solid_reactant`；新增 elementary 折叠与摩尔入账；`S_first` 扫描钉死在配方第一反应物；抽出模块级 `_ax_conc_fix` / `_ax_conc_nonfix` |
| `src/LBM/LBM_ax/_io.py` | 删掉 `add_reaction` 里那条 `NotImplementedError`；`elementary` 透传给 `ReactionsAxial` |

继承换来的东西（ax 之前**全部没有**）：

* **一个公式解析器**而不是两个 —— 旧 ax 副本认 `=>`/`=` 但不认 `<=>`，而且按 list 累加（同一物种写两次时与基类 last-wins 行为不同）；
* `active_species` / `has_solid_reactant` / `first_reactant_idx`（下标最小者） / `n_reactants`；
* **多反应物 RuntimeWarning**；
* `elementary`。

### 为什么继承 `@ti.data_oriented` 基类的普通子类可行

先做了探针（`_tmp/probe_do.py`）：派生类**不继承** Taichi 的 data-oriented 标记
（`hasattr(Derived, "__ti_data_oriented__")` 为 False），所以 `@ti.func` 的成员访问
仍走 ax 一直在用的普通类路径，Python 层继承照常拿到基类实现。**实测后才动的手。**

---

## 2. 位级惰性证据

`scripts/experiments/ax_bitwise_ab.py`（仓库既有仪器），6 腿 × 200 步，
两棵树：基线 = `git archive HEAD src`（重构前提交 `c12e4faa`），新 = 工作树。

```
LBM.__file__ (baseline) = D:\YZS\lbm\_tmp\ab_base\src\LBM\__init_.py
LBM.__file__ (refactor) = D:\YZS\lbm\src\LBM\__init_.py

leg                       baseline           refactor           verdict
thermal only              62a94539fd9b664f   62a94539fd9b664f   IDENTICAL
chem, zero rate           85be66819903a9e9   85be66819903a9e9   IDENTICAL
chem, burning             163636accc4190d8   163636accc4190d8   IDENTICAL
poro darcy                7c3e1dc4c813502e   7c3e1dc4c813502e   IDENTICAL
poro+chem burning         93598ef17d5d24da   93598ef17d5d24da   IDENTICAL
AA thermal                6da310d5694c15fd   6da310d5694c15fd   IDENTICAL
```

**按构造就应当惰性**：全仓每一条 ax 方程的反应物都只有一个（`configs/` 里所有 `+`
都在产物侧，测试夹具 `A => 1 B` / `wood => tar` 同）。但"应当"不是证据，所以跑了门。

⚠ **两次门**：elementary 的化学计量修好后又跑了一遍（见 §4），仍是 6/6 全等。

---

## 3. 中途被探针抓到的两个真缺陷

改完能编译能跑，但**质量账不平**：wood 逐位不变、ash 却出现。第一版 elementary
分支写完后我没有靠推理收尾，而是写了个单格探针
`scripts/experiments/ax_gasifier_dS_probe.py`（跑 1 步、打印 `sp_FIX_dS` / `sp_dS`），
它一次抓到两个错：

### 缺陷 A：消耗物种没有钉死在配方第一反应物

旧扫描是「保留最后一个浓度为正的��应物」，所以**当固体耗尽时，气体会被顶替成被消耗
的物种**。探针读数：`char` 的库存是 0，`char dS` 却是 **−8.5e-7** —— 没有任何碳
可烧，氧化剂却在被抽干。

修：扫描只看 `_is_first_reactant`（与共享 2D/3D 的 `j_react = first_reactant_idx`
一致：第一反应物为 0 ⇒ 无反应）。**单反应物路径逐位不变**。

### 缺陷 B：elementary 分支漏乘化学计量系数 ν

第一版写成 `ds_j = consumed · M_j/(M_first·coefR_first)`，**丢了 ν_j**，
于是 `0.5 ash` 少算一半。共享规则是
`ds_j = (−νR_j + νP_j)·(M_j/M_first)·consumed/coefR_first`。

### 修完后的单格读数（探针，`wood + 1.25 O2 => 0.5 ash + 1.75 CO`）

| 物种 | 理论 | 实测 | 比值 |
|---|---|---|---|
| wood | −1.0645749e-06 | −1.0645749e-06 | 1.0000 |
| ash | +0.5·(100/100)·consumed = +5.3229e-07 | +5.3228746e-07 | 1.0000 |
| O2 | −1.25·(32/100)·consumed = −4.2583e-07 | −4.2582997e-07 | 1.0000 |
| CO | +1.75·(28/100)·consumed = +5.2164e-07 | +5.2164171e-07 | 1.0000 |

**四个物种同时精确**，且 char 不再被抽干。

---

## 4. ax 气化算例实测

`configs/studies/biomass_gasifier_ax.yaml`，60 K/min → 改为 **900 K 等温起跑**
（从 300 K 加热 22 mm 生物质床按 h·S/V=3744 W/m³K 约需 300 s，超出可行性窗口），
`nr=17, nz=96`，`dr=dz=0.5 mm`，200 000 步，**墙钟 675.1 s，exit 0**。

| 物种 | t=0 | t=100 s |
|---|---|---|
| wood | 1.7605e-03 kg | **1.3561e-03 kg（−23.0 %）** |
| ash | 0 | **2.0221e-04 kg** |
| O2 | 2.5385e-06 kg | 1.4216e-06 kg |
| CO | 0 | 1.1342e-06 kg |
| char / CO2 / H2 / H2O | 0 | 0 |

**ash / wood消耗 = 0.5000**（用 checkpoint 里的场求和算的，避开采样器的环加权口径）。
char/CO2/H2 全程为 0 是对的：本网络没有 wood→char 通道，也没有蒸汽或 CO₂ 进料。

稳定：`vmax 0.114 LU`、`Tmax 907.5 K`、无 NaN、`LBM finished`。

### 速率需要按格式重标定（实测，不是猜）

同一个 A=440 在 2D 上 60 s 烧掉 37 %，在 ax 上 100 s 只烧 0.05 % —— 差 ~750×。
原因是两格式对**流体物种浓度**的归一化不同：ax 读 `Σ sp_g_comp / r_field`（输运的绝对
浓度），2D 读 `S·rho`。四条反应的 A 同乘 7.5e2，网络的内部标定关系保持不变
（偏移出在它们共同折叠的气相浓度里）。**已写进配置注释。**

---

## 5. 道次

| 门 | 读数 |
|---|---|
| `compileall src/LBM` | EXIT 0 |
| 全仓 ruff `--select F821`（`LBM_ax` + `common`） | All checks passed |
| `tests/misc/test_no_shadowed_definitions.py` | 2 passed |
| `_gbk_print_scan.py`（4 个新/改脚本） | 0 命中 |
| `ax_bitwise_ab.py` A/B | **6/6 逐位相同**（两棵树路径已核验） |
| ax 快道 `scripts/run_tests_serialized.py tests\axisym` | **PASS 39 / SKIP 55 / FAIL 3（total 97）**，2719 s |

**3 条失败全部在基线树上原样复现 ⇒ 既有失败，与本轮无关**（基线树单跑实测）：

```
FAILED tests/axisym/test_ax_ibm_guard.py::TestAxIbmGates::test_plain_rejects
FAILED tests/axisym/test_ax_pyro_volume_projection.py::test_projection_rejects_tcalib_armed_together
FAILED tests/axisym/test_ax_pyro_volume_projection.py::test_projection_allowed_when_tcalib_is_zero
ERROR  tests/misc/test_merge_orphan_call_scan.py::test_call_sites_find_usages_but_not_definitions_or_comments
```

（最后那条 AGENTS 已登记为两条 ax 开发线的既有接缝；`test_plain_rejects` 与 plain-f
Zhou2008 内核 移除同族。）

---

## 6. 登记未做 / 已知限制

1. **`Reaction.reaction_with_kr_analytical`（共享那份）仍不能在 ax 上直接调用** ——
   它取 `self.LBM.get_TS(i)` 这种一维下标，而 ax 是二维场。elementary 的**算术**已经
   对齐（§3 的四个比值 1.0000），但**代码是两份**：`common/_reaction_base.py:343-356`
   与 `_chemical.py` 的 elementary 分支。要真正单一实现，得把温度取值参数化。
2. **速率常数的跨格式可移植性仍未解决**：ax 与 2D 的流体浓度归一化不同，同一个 A
   给出差 ~750 倍的速率。这不是本轮引入的，但本轮把它**量化**了。
3. **点火薄层仍做不到**：热初值只有每相一个标量（`app.py::_load_thermal_ic`），
   本算例用 900 K 预热进气替代。**未做。**
4. **生物质固相热扩散率仍撞 D2Q5 地板**：α_s=8.05e-8 ⇒ 格子扩散率比地板低 26.5×，
   被抬高（有响亮告警）。**未做。**
5. `ReactionsAxial` 现在调基类的 `__init__`，会分配一个标量 `_lut_ready` 场；
   ax 不用 LUT（`batch_arrhenius` 覆盖为直接求值），这是可忽略的空开销。

---

## 7. 复算清单

```powershell
$env:PYTHONPATH='src'
# 0) 基线树（重构前）
git archive --format=tar -o _tmp/ab_base.tar HEAD src
tar -xf _tmp/ab_base.tar -C _tmp/ab_base
# 1) 位级门，两棵树各一次
$env:PYTHONPATH='_tmp/ab_base\src'
.venv/Scripts/python.exe scripts/experiments/ax_bitwise_ab.py > _tmp/bitwise_base.txt
$env:PYTHONPATH='src'
.venv/Scripts/python.exe scripts/experiments/ax_bitwise_ab.py > _tmp/bitwise_new.txt
# 2) ax 气化
$env:OMP_NUM_THREADS='1'; $env:TI_CPU_MULTI_THREAD='0'
.venv/Scripts/python.exe -m cli -c configs/studies/biomass_gasifier_ax.yaml
# 3) 单格 dS 探针（缺陷 A/B 就是它抓到的）
.venv/Scripts/python.exe scripts/experiments/ax_gasifier_dS_probe.py \
    --config configs/studies/biomass_gasifier_ax.yaml
# 4) 场图
.venv/Scripts/python.exe scripts/experiments/plot_ax_pyro_fields.py \
    --ckpt-dir ckpt_ax_gasifier --config configs/studies/biomass_gasifier_ax.yaml \
    --out-dir _tmp/gasifier_ax_viz --frames 5 \
    --species "wood:specie_wood_S:magma,ash:specie_ash_S:magma,O2:specie_O2_S:viridis,CO:specie_CO_S:inferno"
# 5) 测试道次（Windows 上必须 -X utf8，否则 runner 的子进程捕获撞 GBK）
.venv/Scripts/python.exe -X utf8 scripts/run_tests_serialized.py tests\axisym
```