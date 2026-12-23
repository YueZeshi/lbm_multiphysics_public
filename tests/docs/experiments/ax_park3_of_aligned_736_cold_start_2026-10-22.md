# ax Park3 736 K OF 对齐腿冷启动：新 rho/p 格式 vs OF 对照（）

**问题**（用户）：用 Park3 反应动力学 + benchmark 里与 OF 同一套的热学参数，冷启动跑 736 K
工况，看新格式能不能和 OF 对上。

**树**：`D:\yzs\lbm_multiphysics`（Windows，本机），分支 `develop`。本报告与
`scripts/experiments/park3_of_aligned_compare.py` 均已入库（自 `c893a625` 起的 `develop` 链上）。

**读数绑哪棵树（逐节，R72）**：
- §1–§2：对**归档运行**（ 树、pre-λ 化学口径）重算，分析器只读归档 CSV。
- §3 的发散读数：**修复前**的工作树，当时记录的 HEAD 是 `d8fcdf9c`
  （“experiment(ax): darcy-high 6e10 on the thick-particle leg”）。该提交**只存在于本地备份分支
  `backup/develop-pre-sync-20261022`**：`git merge-base --is-ancestor d8fcdf9c HEAD` 与
  `… origin/develop` 都退 1 ⇒ 它不在 `develop` / `origin/develop` 的祖先链上，按它 checkout 复现不了，
  这一节只作历史记录。
- §6/§7 的读数：**修复后**的工作树 = 后来提交为 **`31a02eaf`**
  （“fix(ax): 736 K OF 对齐腿 t≈78 s NaN——生焓伴随项改用混合增量 + 收成唯一密度簿”，**可达自 `develop`**）
  的那棵树：800 s 的腿跑于 03:11（`runs/ofaligned_fix2_736` 的落盘时间），该提交于 03:33。
- 图 `docs/figures/ax_ofaligned_736_peak_temperature.png` 随 `aed51a38` 入库。

**腿**：`benchmarks/park3_ax/tscan_oflatt/ax_T736_park3_oflatt.yaml`
（臂 A：OF 常数 Sutherland + NASA7 + κ(T) 多项式 + derived 扩散率；54×300=15900 格，
DX=1e-3、DT=5e-3、endTime 800 s、IC 305 K、入口 0.01 m/s、外壁/入口 736 K、darcy 2.5e6、
Park model-3、`pyroMassSourceEnthalpy: true`、`gasState.referencePressure: 101325`）。
臂 B：`benchmarks/park3_ax/tscan_ofeucken/ax_T736_park3_ofeucken.yaml`。
参考值：`tests/docs/experiments/ax_macro_tga_3way_reference.md` §2
（OF ax：te 221.1 s、X 78.72 %、char 0.212768、Tc 958.9 K @326 s、Ts 738.8 K @326 s）。

## 1 分析器验证（先证读数不是仪器问题）

`park3_of_aligned_compare.py analyze` 对归档运行
`runs/benchmarks/park3_ax/tscan_oflatt/T736_park3_oflatt` 重算：

| 量 | 本工具重算 | 那份报告 §6 |
|---|---|---|
| te (s) | 145.2948 | 145.3 |
| X_end (%) | 80.9510 | 80.95 |
| char_frac_end | 0.19049 | 0.1905 |
| Tc 峰 (K) | 904.72 @185 s | 904.7 |
| Ts 峰 (K) | 742.20 @195 s | 742.2 |

⇒ 五项逐项复现。`y_solid = (m_wood + m_intermediate + m_char)/m0`，**char1 即 intermediate，
必须计入**（漏掉时 te 读成 128.4 s，与报告不符）。

## 2 归档臂 A vs OF（ 树，pre-λ 化学口径）

| 量 | 本格式 | OF ax | 差 |
|---|---|---|---|
| te (s) | 145.3 | 221.1 | **−75.8（−34.3 %）** |
| X_end (%) | 80.95 | 78.72 | +2.23 pt（+2.8 %） |
| char_frac_end | 0.1905 | 0.2128 | −0.0223（−10.5 %） |
| Tc 峰 (K) | 904.7 @185 s | 958.9 @326 s | −54.2（−5.7 %） |
| Ts 峰 (K) | 742.2 @195 s | 738.8 @326 s | +3.4（+0.5 %） |

即：**终点转化率/残留炭与表面温度对得很好（2.8 % / 10.5 % / 0.5 %），时间尺度快 34 %、
中心峰值低 5.7 %**，且所有事件的时刻都提前约 35 %。

## 3 当前树跑同一条腿：发散（阻断对照）

| 臂 | 结局 | 签名 |
|---|---|---|
| A（`gasState` 在，λ 化学生效） | NaN，step≈16000–30800（t≈80–154 s） | sampling 自 t≥80 s 已 NaN；wood 只转化 7.8 % |
| B（ofeucken） | NaN，step 700（t≈3.5 s） | `[NANCHECK step=700] V @(0,0)` |
| A 去掉整段 `flowProperties.gasState`（λ≡1，旧化学口径） | step 10000（t=50 s）健康（T=[316.1,736]、u_max 0.0932、drho 6.5e-3），step 20000（t=100 s）NaN | `[NANCHECK] V(0,0)`、`TF(0,1)`、`TS(0,137)` |

**λ 对照是决定性的**：去掉 `gasState` 后 λ≡1（回到 的化学口径），同配置同 DT
同采样仍在 t≈50–100 s 之间发散 ⇒ **不是本轮「化学按真实密度记账」导致的**。
（λ 的符号方向也是稳定化：Park 三条反应均一级，`sp_dS` 不变；`drho = λ·drho_old ≈ 0.46×`；
生焓 `dH ∝ consumed` 同样 0.46×。）

**归因线索**：该签名与设计文档 `docs/design/compressible_lbm_feasibility.md`
§8.4 已登记的开缺陷同族——「首个非有限量总是 TF，位置在轴线 i=0、床下游，
出现步数随 DT 减小而减少（∝1/DT 的热项），根因未定」；并发会话的提交 `2a54d9c7` 自述
「床腿仍死（step 7100 @ (0,258)，TF 先坏），那是另一个缺陷（见设计文档 8.4）」。
归档 800 s 跑通的是 早于当前子步/BC 状态的树。

### 3.1 二分：首个坏提交 `b340dc07`（干净提交 `13ea646b`）

**方法**：同一脚本、同一 flag，在四个隔离树上各跑一次同一条腿；隔离树按 R69 的
`git archive <ref> src` 做法建（用法段见 `scripts/experiments/ax_bitwise_ab.py`）。

**读数**：`13ea646b`（“feat(ax+2d): 压力台账抽成 common/_pressure_ledger.py 并接上平面 2D”）
干净；`b340dc07`（“feat(ax): 压力台账改仿射映射 p=P0+k(rho-1) 并把化学按真实 ρ 记账；
TDW 按裁定删档”）第一次出现；当时 HEAD 与 `b340dc07` 同源。两个提交都**可达自 `develop`**
（`git merge-base --is-ancestor <sha> HEAD` 退 0）。

**原始记录在哪**（本次未重跑二分，以下是引用而非新测量）：
- 同日开发日志条目 `docs/devlog//.md#e--5`；
- 门侧 docstring：`tests/axisym/test_ax_fluid_capacity_volumetric.py` 记着
  “bisect: first failing commit ``b340dc07``”；
- 机制与台账：设计文档 `docs/design/ax_pressure_evolution.md` §12.1。

**怎么复现**（每棵树解到独立目录，再用 `PYTHONPATH=<tree>/src` 跑同一条腿、同脚本同 flag）：

```
git archive 13ea646b src     # 干净提交
git archive b340dc07 src     # 首个坏提交
# 每棵树解包后分别设 PYTHONPATH=<tree>/src，跑
#   scripts/experiments/park3_of_aligned_compare.py run \
#       benchmarks/park3_ax/tscan_oflatt/ax_T736_park3_oflatt.yaml \
#       --out-dir <tree_run> --end-time 800 --sampling 5
# 判据：哪棵树先出现 NaN
```

## 4 结论

1. **本格式在 736 K OF 对齐腿上目前跑不到 800 s**，发散发生在 t≈80 s（臂 A）与 t≈3.5 s（臂 B），
   且与本轮 λ 化学改动无关（λ≡1 对照同样发散）。因此**还不能给出新 rho/p 格式与 OF 的新对照**。
2. 可引用的是归档（pre-λ）臂 A 的对照：终点量 2–10 % 内、时间尺度快 34 %。
3. 下一步的正确顺序：先修 §8.4 族（TF 首坏、轴线、∝1/DT）——这是热通道问题，不是平衡态/
   密度口径问题；修好后再跑本对照，才有资格谈「新格式 vs OF」。

## 5 复现

```
# 分析归档（自动复现 §1 表）
.venv\Scripts\python.exe scripts\experiments\park3_of_aligned_compare.py analyze ^
    runs\benchmarks\park3_ax\tscan_oflatt\T736_park3_oflatt

# 当前树重跑（预期 NaN，见 §3）
.venv\Scripts\python.exe scripts\experiments\park3_of_aligned_compare.py run ^
    benchmarks\park3_ax\tscan_oflatt\ax_T736_park3_oflatt.yaml ^
    --out-dir runs\park3_ofaligned_736 --end-time 800 --sampling 5
```

### 5.1 λ 对照的日志（**入库摘录**，原始日志在 `_tmp/` 里会被清掉）

λ 对照 = 复制该 yaml、删掉 `flowProperties.gasState` 两行后同上；本报告用
`scripts/experiments/ax_projection_off_gas_mass_balance.py` 跑 40000 步（t=200 s）。复现命令：

```
# 1) 复制腿配置
Copy-Item benchmarks\park3_ax\tscan_oflatt\ax_T736_park3_oflatt.yaml _tmp\oflatt736_nogas.yaml
# 2) 删掉 _tmp\oflatt736_nogas.yaml 里 flowProperties 下的 gasState 两行
#    （:70 "  gasState:" 与 :71 "    referencePressure: 101325.0"）⇒ λ≡1 的旧化学口径
# 3) 跑质量账探针
.venv\Scripts\python.exe scripts\experiments\ax_projection_off_gas_mass_balance.py run ^
    _tmp\oflatt736_nogas.yaml 40000 --pressure-evolution off --projection off ^
    --out _tmp\oflatt736_nogas.json
```

日志关键行（ 02:11 的那次跑；长行按控制台折行接回，字段未改）：

```
drag lane (effective after arming): porousModel=darcy poro_model=1 seedCompensation=False exactExponential=False darcy=2500000.0
books: p0=101325.0 Pa R_mix=296.8023 T_ref=305.0 K dx=0.0010 dt=0.0050 s u_ref=0.2000 m/s k(T_ref)=1.492410e-02 Pa per lattice rho (slope is local-T)
step  10000 t=   50.00 s prod_lat=6.9512e-06 out_lat=4.662e-03 bal_lat=1.234e-04 bal_phys=-1.709e-03 u_max=0.0932 T=[316.1,736.0] drho=6.52e-03
step  20000 t=  100.00 s prod_lat=2.7955e-04 out_lat=nan bal_lat=nan bal_phys=nan u_max=nan T=[nan,nan] drho=0.00e+00
step  30000 t=  150.00 s prod_lat=2.7955e-04 out_lat=nan bal_lat=nan bal_phys=nan u_max=nan T=[nan,nan] drho=0.00e+00
step  39999 t=  200.00 s prod_lat=2.7955e-04 out_lat=nan bal_lat=nan bal_phys=nan u_max=nan T=[nan,nan] drho=0.00e+00
FINAL steps=40000 prod_lat=2.795474e-04 out_lat=nan bal_lat=nan (nan%) bal_phys=nan kg  stored_phys=nan kg
[mbal] pressure_evolution=off projection=off hot_ic=0 steps=40000 prod_lat=2.795474e-04 out_lat=nan bal_lat=nan bal_phys=nan kg stored_phys=nan kg -> _tmp\oflatt736_nogas.json
```

⇒ λ≡1 这一臂**在 step 10000（t=50 s）还健康**（T=[316.1,736.0]、u_max 0.0932、drho 6.52e-03），
**step 20000（t=100 s）起全 NaN** ⇒ 发散与 λ 无关（§3 的结论），这段日志就是那个结论的原始证据。

## 6 修复后重跑（可对照的口径终于成立）

前面 §3 的“当前树发散”已由 §6 的修复解决；同一条腿、同一分析器重跑 800 s：

```
.venv\Scripts\python.exe scripts\experiments\park3_of_aligned_compare.py run \
    benchmarks\park3_ax\tscan_oflatt\ax_T736_park3_oflatt.yaml \
    --out-dir runs\ofaligned_fix2_736 --end-time 800 --sampling 5
.venv\Scripts\python.exe scripts\experiments\park3_of_aligned_compare.py analyze runs\ofaligned_fix2_736
```

| 指标 | LBM（修复后） | OF ax | 差 | 归档臂 A（pre-λ，§2） |
|---|---|---|---|---|
| `te_Ys_050` [s] | 208.59 | 221.1 | −5.7 % | 145.29（−34 %） |
| `X_end` [%] | 78.18 | 78.72 | −0.7 % | 80.95（+2.8 %） |
| `char_frac_end` | 0.2182 | 0.2128 | +2.6 % | 0.1905（−10.5 %） |
| `Tc_peak` [K] | 736.25 | 958.9 | −23.2 % | 904.7（−5.7 %） |
| `Ts_peak` [K] | 734.30 | 738.8 | −0.6 % | 742.2（+0.5 %） |

**判读**：转化**时间尺度**（−5.7 %）、终点转化率（−0.7 %）、残炭（+2.6 %）、表面温度
（−0.6 %）都已与 OF 对齐；**堆芯气相温度**仍低 23 %，那是格点能量方程仍按格子密度
记气体热容（容量高估 5.39×，本台账 §12.4 登记）——不是转化率问题。

§6 的修复内容：生焓伴随项由 `T_s·drho/rho`（分母被 `b340dc07` 换成 `rho_real`
而分子仍是格子温度）改为混合增量 `(T_s−T_f)·drho_real/rho_real`；`_rho_phys` 收成
唯一一本账；显式 `unit: mole-based` 的 `deltaH` 改为 load-time raise。


## 7 峰值温度的可视化与「对不准是正常的」这一判断

图：`docs/figures/ax_ofaligned_736_peak_temperature.png`
（脚本 `scripts/experiments/plot_ofaligned_736_peak_temperature.py`，读
`runs/ofaligned_fix2_736/sampling/*.csv` 与 `tests/docs/experiments/data/park_macro_tga_reference.csv`；
脚本的默认输出就是这张已入库的图，重跑逐像素一致）。输入 `runs/ofaligned_fix2_736/sampling`
是**本地运行目录**（`runs/` 被 gitignore）⇒ 干净 clone 上没有它，脚本会**响亮失败**并点名缺哪个路径，
而不是画一张空图。图里的每个读数都由脚本从采样序列算出（不是手写常量）。

四条曲线是 LBM 的 `T_c`/`T_s`/固相表面，标记点是 OF 中心/表面在 250/300/400/600 s 的
读数，星号是峰值。读数层面的两个事实：

1. **OF 自己的峰值有两份读数，相差 165 K**：扫描表（`ofax`，`T_center_peak_K`）
   958.9 K @326 s；论文图 3 数字化（`fig3_center`）794.4 K @435 s。同一算例的峰值
   取决于取数口径（中心点取在哪、是否取气相 vs 固相等效温度），因此**峰值温度本身
   不是 5 % 级可比量**；LBM 现在给 736.25 K（= 壁温，不再有峰）正好落在两份 OF
   读数之下。
2. **判别力在转化账，不在峰值**：`te` −5.7 %、`X_end` −0.7 %、`char` +2.6 %、
   `Ts 峰` −0.6 %；只有 `Tc 峰` −23.2 %，对应的是「格点气体热容仍按格子密度记、
   ε=0.4 处高估 5.39×」的容量簿（设计文档 §12.4 登记），与转化率无关。

修复前的同一条腿中心峰是 1245 K（`b340dc07` 的 dT 放大器）——所以这个量在修复前
是**报警器**（远超壁温即失稳），修复后它只是「堆芯没被烤热」的度量，不应拿来判格式。

