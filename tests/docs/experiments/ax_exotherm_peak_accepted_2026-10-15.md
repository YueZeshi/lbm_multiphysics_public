# 736 K 放热峰缺口：已接受状态 + 证据包（）

**状态：ACCEPTED —— 本轮不再追峰。** 本文件是引用入口：它固定「能写什么、不能写什么」、
已排除项的判据口径、仍开放项清单、全部资料路径与复跑命令。

> ** 更新（park6 campaign）—— 引用本文件前先读这一段。** 这里登记的
> 「736 K 缺口」是 **model-3（Table 9）/ model-1（Table 3）这两套参数集**下的结论。
> 同一工况换上 Park 2010 **Table 10「proposed」六反应（已发表参数集）**后，736 K
> **出现了升-峰-降**：`+2.033 K @ 460 s`（`fallback 1.471 K`，窗口 45.3 % 高于炉温）；
> 同一套六反应在参考模型（COMSOL）参数估计初值下的姊妹族给出 **`+12.258 K @ 395 s`**，
> 即实验 `+58.57 K` 的 **21 %**。**更强的一条在 688 K**：已发表的 Table 10 参数集在该
> 炉温给出 **`+12.758 K @ 670 s`**（`fallback 12.093 K`，窗口 51.5 % 高于炉温，分类
> `RISES, PEAKS, DECAYS`），是实验 `+34.00 K` 的 **37.5 %**，且**同时是本轮全部算例里
> 质量账最好的一条**（`rmseX` 0.047、`biasX` +0.029，优于 model-3 的 0.051/+0.033 与
> park5 的 0.062/+0.045）——峰幅与质量账第一次在同一条腿上同时变好。
> **Table 10 的六条腿现已全部跑完（6/6）**，它在**三个**炉温出峰：633 K `+4.175 K`
> （`fallback` 仅 **0.076 K**，是全战役最贴判据阈值的一条，且 1500 s 末轴上中间体仍
> 剩 102 kg/m³ 未排空）、688 K `+12.758 K`、736 K `+2.033 K`；783/831/879 K 不出峰。
> ⇒ §1 那句「翻越点火幅度需要改动力学 / 耦合结构」已由假设变为 **已演示**：**换一套
> 已发表的动力学就足以产生这个峰形，并在 688 K 给出超过三分之一实验幅值的峰**，不需要
> 改耦合结构；剩下的 **≈2.7–4.8 倍**幅度差指向 **热耦合与物性**（`cp(T)`、冻结 `rhos`
> 除数、辐射交换形式），不是反应网络本身。
> 两条必须同时记的**反向读数**，不得只引前半句：(a) 633 K 上 Table 10 是三个方案里
> **质量账最差**的一条（`rmseX` 0.037 / `biasX` −0.023，且 `char/m0` 只留 **0.127**，
> 实验是 0.321）；(b) 参考参数姊妹族拿到 19.6 % 幅度的代价是 736 K 残炭 **1.98 倍**
> 于实验。⇒ **这个六反应拓扑的任何已测参数化都无法同时复现峰幅与残炭。**
> 能量账还给出一个反直觉读数：出峰的 park6 腿**全程净反应热仍是吸热**
> （736 K：`∫Q_rxn dt` = −98.5 J；688 K：−60.5 J；633 K：−228.0 J），即峰是**放热时刻**
> 撞上尚未闭合的显热亏空，不是能量盈余。
> 证据、六条腿的账、Q1–Q5 预登记对账与判决见
> `ax_park6_tscan.md` §5.1 / §5.2 / §7。**本文件 §1 的「已接受」结论在
> 其原有范围内继续成立（它确实约束 m3 / park5），但不得再被引用为「这个求解器
> 复现不出放热峰」。**

细节推导不在这里，见：
- `ax_exotherm_missing_peak.md` —— 机理、能量账 / 热容判据（Semenov 一列**已撤回**）、688 K 交换阶梯；
- `ax_tscan_overlay.md` —— T-scan 主链（6 个炉温）、§10 离散化阶梯、§13 网格无关性、§14.3 实验对照表。

---

## 1. 一句话结论

736 K 罐式热解：**实验中心峰值 794.57 K（+58.57 K @ 433.7 s），模型 736.44 K（+0.44 K @ 800 s）**，
缺口 58.1 K。本轮曾把缺口定位到**点火裕度**（Semenov 比 $Q_{rxn}/G \approx 0.85\times$ 阈值 ⇒ 次临界），
并逐条排除了网格分辨率、温度钳位、水分、拟合动力学、气固交换强度这几类候选。
⚠ ** 22:51 撤回该定位**：那个比值是用**含反应热**的净值反解出来的电导算的，比值自身循环；
改用不含反应热的 $G_{ht} = (Q_{exch}+Q_{rad})/\Delta T$ 重算 12 条腿后**同样不可用**（model-3 六档读
nan / 19.45× / 1.54× / 1.11× / 0.67× / 0.44×，且换帧即换数）⇒ 判据台已停止输出临界/点火结论，
缺口**尚未定位到机理**（见 §4 第 3 条与 `stale_conclusion_audit.md` §1）。**17:05 修正（该读数后来整条撤回，见上）**：
即使按旧口径，该裕度也只是 **736 K 局部**读数，不是跨温度的选择律——六条 model-3 腿的裕度按旧口径
读作 0.16×@633、0.65×@688、0.85×@736、0.71×@783、0.54×@831、0.37×@879，而实验过冲恰好在 736 K
最大（+58.6 K，633 K 只有 +4.0 K）⇒ 该比值不挑选「实验过冲最大」的那一级（原记 P5 证伪； 22:51 改判为 **P5 无法按原样评估**，见 `ax_park5_tscan.md` §3/§4.2）。同一 campaign 还**换掉整套动力学方案**（Park 2010
Table 3 / model-1 五反应）重扫六个炉温：park5 在**每一级**都比 model-3 更冷（冷移 0.16 K @736 K
到 7.68 K @688 K，冷端最大），而它的可放热池只有 model-3 的 **1–2 %**（3.9–7.0 J 对 328–405 J）
⇒ 58 K 缺口不是 model-3 这套动力学参数的属性（§3 第 9 条）。翻越点火裕度需要
动动力学 / 耦合结构（研究级改动），故按**已接受的已知局限**登记，不阻塞 T-scan 主结论。

## 2. 事实底盘

同一把尺子：`hot spot = max(TS_center_point) − T_bath`，窗口显式声明，重启腿按「相等 t 保留第一行」
去重（`tscan_data.py` / `sweep_leg_guard.py` 的既有约定）。仪器 =
`scripts/experiments/ax_centre_hotspot_table.py`（零 JIT；打印每目录头部 run 名）。

### 2.1 736 K（实验参考 +58.57 K @ 433.7 s）

| leg | 与 canonical 的差别 | centre hot spot | t_peak | 窗口 | 状态 |
|---|---|---|---|---|---|
| `ofcp_T736_paperprop` | canonical（run `ax_ofcp_T736_paperprop_radfix`） | **+0.443 K** | 800 s | 0–800 s | 完成 |
| `ofcp_T736_park6` | **动力学 SCHEME 判别腿**（Park 图 10 产物分布 0.240/0.490/0.270） | **+12.258 K** | 395 s | 0–800 s | 完成 |
| `ofcp_T736_exo_h0` | `exchangeCoef 2.0 → 0.0`（切掉气固体积交换，2e5 → 0 W/m³K） | +0.514 K | 800 s | 0–800 s | 完成 |
| `ofcp_T736_exo_h1e5` | `exchangeCoef 2.0 → 1.0`（2e5 → 1e5 W/m³K） | +0.406 K | 800 s | 0–800 s | 完成 |
| `ofcp_T736_exo_rhosfix` | `DSH_AX_REFRESH_RHOS=1`——该键**默认即 1**，且 refresh **到不了这条腿**（§4.1）⇒ canonical 的 **no-op 重放，不是 A/B** | +0.443 K | 800 s | 0–800 s | 完成（逐位等于 canonical） |
| `ofcp_T736_refine_dx2` | dx 1e-3 → 5e-4（网格加密，nr 54→108 / nz 300→600） | **+3.046 K**（同窗 0–500 s：−2.264 K） | 800 s | 0–800 s | 完成（父腿 +0.443 K；同窗 +1.06 K） |

判据台读数（`ax_exotherm_criteria.py`，逐帧 checkpoint）。⚠ **前两列（$Q_{rxn}/G$ 与「余量」）属
已撤回口径**——$G$ 由**含反应热**的净值反解 ⇒ 比值循环（ 22:51 撤回，见 §4 第 3 条）：

| leg | $Q_{rxn}/G$（**已撤回**） | 余量（**已撤回**） | $\int Q_{rxn}\,dt$（全程） | $C_{model}/C_{true}$ |
|---|---|---|---|---|
| paperprop | 21.5 K vs 25.4 K | 0.85× | +3.2 J | 3.47× |
| park6 | 24.4 K vs 24.0 K | 1.01× | **+228.0 J** | 1.86× |
| exo_h0 | 12.3 K vs 25.3 K | 0.49× | **−32.3 J** | 2.01× |
| exo_h1e5 | 21.3 K vs 25.4 K | 0.84× | −25.3 J | 2.34× |
| exo_rhosfix（= canonical，见 §4.1） | 21.5 K vs 25.4 K | 0.85× | −23.8 J（该次判据在 625 s 取的窗口） | 1.57×（t=200 s 帧；同表 t=300 s 帧即 3.47×） |

可用能量（代表性帧）：paperprop $E_3^{rem}/deficit = 155.8/101.0 = 1.54$、$\Delta T_{ad} = 64.5$ K；
park6 $533.7/298.7 = 1.79$、$\Delta T_{ad} = 107.7$ K ⇒ **能量是够的，却只出来 0.4–12 K 而不是 58 K**
⇒ 瓶颈是**释放速率与耗散**，不是燃料总量。

### 2.2 688 K 对照（同一仪器；实验参考 +34 K，decline 46 K）

| leg | hot spot | t_peak | 窗口 |
|---|---|---|---|
| `ofcp_T688_paperprop` | +8.031 K | 590 s | 0–1200 s |
| `ofcp_T688_noLTNE`（h = 0） | **+28.966 K** | 420 s | 0–1200 s |
| `ofcp_T688_h1e5` | +12.258 K | 430 s | 0–1200 s |
| `ofcp_T688_h5e4` | +12.729 K | 430 s | 0–1200 s |
| `ofcp_T688_rhosfix` | +12.016 K | 425 s | 0–1200 s |
| `ofcp_T688_strictgeom` | +12.103 K | 355 s | 0–1200 s |
| `ofcp_T688_capvol` | +6.056 K | 560 s | 0–1200 s |

**温度趋势反号（本轮最值钱的一条读数）**：

- 实验：688 K → +34 K，736 K → +58.6 K（**炉温越高过冲越大**）。
- 模型切掉气固交换（h = 0）：688 K → +29.0 K（拿回实验的 85 %），736 K → +0.5 K（≈ 0）。

⇒ 缺口不是「整体偏小一个常数」，而是**模型侧过冲随炉温下降、实验侧随炉温上升**。
这正是接受它的理由：翻这个趋势要动动力学 / 耦合结构，不是参数层面的收口。

## 3. 已排除（每条带判据）

1. **网格间距**（dx 1e-3 → 5e-4）：**同窗** 0–500 s 差 **+1.06 K**；**全窗**（两腿各自的
   0–800 s 规范端点）加密腿 +3.046 K vs 父腿 +0.443 K = **+2.60 K**（模型自身过冲的 6.9×，
   但只有实验 +58.57 K 的 **5.2 %**）；0–500 s 转化率差 0.11 pp、$t_{50}$ 差 0.5 s
   （`ax_refine_dx2_grid_check.py`；主文档 §13）⇒ 58 K 缺口不是网格分辨率造成的。
   逐时差**非单调**（350 s 处加密腿反而冷 9.75 K，800 s 处热 2.60 K）⇒ dx 不是单调旋钮。
2. **T-range 钳位**：ax 宏观恢复存未钳制和，`[0,1]` 硬钳位只存在于 2D/3D（主文档 §12）。
3. **干燥 / 水分**：`moisture 0.0`（D0 干燥通道无对象）。
4. **拟合动力学**：用的是 OF 自己的 scheme（M1/M2/M3/D0 四步，参数见 `ax_exotherm_missing_peak.md` §1），
   不是「拿一个放热峰去拟合」。
5. **气固交换强度**：736 K 下 h = 2e5 / 1e5 / 0 → +0.443 / +0.406 / +0.514 K（**不敏感**），
   与 688 K 的 h = 0 → +28.966 K 形成直接对照。
6. **固相热物性**：已按 Zuk T6 重定标（solidCp 2400/1500/1500、solidCond 0.25/0.20/0.20、
   thermalDiff 常数 1.6534e-7）；thermalDiff 为常数时 solidCond 不被读取（主文档 §11）。
7. **对流恒温器**：$G_{conv} = hA = 0.0101$ W/K 远小于 $G_{eff}$（0.164 W/K，其中辐射 88 %）
   ⇒ 调小 h_conv 造不出峰值（`ax_exotherm_missing_peak.md` §2）。
8. **AA/AB 流送模式**：主链结论不依赖流送模式（主文档）。
9. **动力学方案（不是参数，是整张反应表）**：把四步 scheme（M1/M2/M3/D0）整体换成 Park 2010
   **Table 3 / model-1 五反应**（`park5` 家族；同网格、同初值、同 h/辐射配置，只改 reactions 块），
   六个炉温全扫（879→633 K，报告 `ax_park5_tscan.md`，6/6 腿均 `rc=0` 且过 ACTIVE canary）。
   判据 = 同温同窗的中心 `peak−wall` 差（park5 − model-3）：
   **−0.16 / −0.67 / −0.21 / −0.47 K**（736/783/831/879 K）与 **−6.01 / −7.68 K**（633/688 K）
   ⇒ 六个温度**无一级**更热，且冷端（实验过冲最大的 688/736 K 所在区间）冷移最大。
   同期能量账：park5 全程净反应热 −335…−364 J、可放热池 3.9–7.0 J，model-3 为 −161…+22 J、
   328–405 J ⇒ 换方案后**放热预算降两个数量级**，过冲反而更小。这条同时是 §4 第 3 条
   「裕度是 736 K 局部读数」的独立支持：一个在每级都更冷的方案不可能补上 736 K 的 58 K。
10. **过热点不在轴上 / 轴心零梯度抹平**（ 20:10 提出，两条均已实测排除）：
    ① **轴上就是物理热点**。赤道三个半径探针（r/R = 0.04/0.49/0.96）的过冲**单调向外递减**
    （688 K model-3：+8.031 / +5.739 / +1.075 K）；但 dx=1 mm 的**全场**最大点落在上肩部
    (r≈5.5, z=161.5) mm 的**重割格**（solid 0.542；再外一格 solid 只剩 0.239 ⇒ +0.66…+0.91 K），
    且该值在两个方案上几乎相同（736–879 K：park5 +0.470/+0.332/+0.505/+0.437 K 对 model-3
    +0.483/+0.415/+0.531/+0.478 K），而两者放热池相差 ~70× ⇒ **方案无关 ⇒ 不是反应热点**。
    ② **加密判决**：736 K、dx=1 mm 的全场满格最大 = +0.470 K @肩部；同一物理的 dx=0.5 mm 腿
    (`refine_dx2`) 全局满格最大回到**轴上** **+3.046 K @(0.25, 149.8) mm**（dx 减半后最大值
    回轴并放大 6×）⇒ 肩部凸起是 dx=1 mm 阶梯球面的割格数值特征，**物理热点在轴上**。
    ③ **轴心 BC 不抹平**：轴面 TF/TS/物种的 `zeroGradient` 分支刻意**不**复制邻格值，而是保留
    由输运分布反推的宏观量（`src/LBM/LBM_ax/_step_sources.py:2288-2311`，注释明确写「轴是对称面
    不是界面」）；实测轴格是**满固格**（solid=0.600），其值与 `TS_center_point.csv` 逐位一致
    （差 0.0000 K），剖面顶部是平的（688 K：前 1 mm +7.95/+7.94 K ⇒ ∂T/∂r≈0），而 model-3 最大
    过冲**就在轴上** ⇒ 轴心没有被压平。另：对称 BC 无法隐藏亚格子热点（它保留格均值），且轴格
    环体积最小，若有局部源应当被**放大**而非压平。
    **对结论无影响**：按同口径（满格最大）比较，park5 六级仍全面更冷；736 K 全场最大值
    （+0.75 K 含割格 / +0.47 K 满格）对实验 +58.57 K 仍小 ~78×，缺口不是估计量造成的。
    **登记未做**：割格能量账审计（部分覆盖格的表面对流/辐射权重是否与其体积加权热容一致），
    以判定 sliver 格超出量是否纯属热容效应；在此之前只登记为 dx=1 mm 表面层的数值特征，
    **不判为代码缺陷**。

仍未关断的两条恒温通道（**不算已排除**）：辐射恒温器（`exo_rad0` 腿登记未跑）、以及
`solidCond`/`thermalDiff` 上调路径（未做灵敏度）。

## 4. 仍开放（登记，本轮不追）

1. **ρs 冻结除数缺陷**（真缺陷，不是物理未知；**本轮的隔离腿是 no-op，见 §4.1**）：
   $C_{model}/C_{true}$ 是**时间函数**而不是腿属性——canonical 自己那张表 t=200 s 行给 1.57×、
   t=300 s 行给 3.47×；早先写成「3.47× → 1.57×」的**跨腿**对照实为同一张表的两个帧（口径错误，已更正）。
   该缺陷**仍活在所有战役腿上**（refresh 到不了它们，理由是代码自己写明的 reach limit）。
2. **736 K 没有离散化阶梯**：688 K 的 11 条腿给出 **35.4 K 跨度**（最宽松的 `strictgeom` +12.10 K，
   最抑制的 `asphere_dry` −23.27 K），而 **736 K 上没有对应阶梯** ⇒「把抑制因子放到最宽松能拿回多少」
   在 736 K 未测（主文档 §10）。
3. **点火裕度（ 22:51 整条撤回，勿再引用 0.85×）**：原读数 paperprop 0.85×、park6 1.01×
   建立在循环口径上（`G = Q_net/ΔT`，分子含反应热本身）⇒ 不是裕度。改用
   `G_ht = (Q_exch+Q_rad)/ΔT` 重算 12 条腿后**仍不可用**：model-3 六档（取各腿峰值反应热帧）读
   **nan / 19.45× / 1.54× / 1.11× / 0.67× / 0.44×**——两档被守卫判无定义、一档因近抵消虚高一个
   数量级；且同一 736 K 腿换帧即从 1.75×（t=300 s）变 1.54×（t=350 s）⇒ **判据台已停止输出
   临界/点火结论**，缺口尚未定位到机理，越过它的杠杆方向也因此**不再有任何裕度读数支撑**。
   历史读数（0.16/0.65/0.85/0.71/0.54/0.37×，六温度）保留供追溯，但均属已撤回口径。
   附带读数：模型自身的**粒子均值**过冲
   随温度**反号**（+3.08 K@633、+3.25 K@688 为正；736 K 及以上 −0.25…−1.00 K 为负）⇒ 模型过冲最小处
   恰是实验过冲最大处，「缺口被一个常数乘掉」的图景不成立。
4. **登记未跑的腿**：`exo_rad0`（辐射关断）、`exo_scheme_h0`（M2 放热置零）。
5. **实验侧输入不确定性**：T_furnace 736 K / T_gas 670 K / h_conv 5 W/m²K；实验曲线的**下降段**
   （688 K decline 46 K）尚无模型对应物。

### 4.1 `exo_rhosfix` 为什么是 no-op（ 修正）

实测：`sampling_ofcp_T736_exo_rhosfix/TS_center_point.csv` 与 canonical
`sampling_ofcp_T736_paperprop/TS_center_point.csv` **161 行逐行相同（max|d| = 0.000E+000 K）**；
同一把尺子下对照组有牙——`exo_h0` 160/161 行不同（max|d| 54.71 K）、`exo_h1e5` 1.361 K
⇒「这一臂什么都没有改变」是读数，不是猜的。

机理两条，都在源码里写着自己：

1. **该键默认就是 ON**：`src/LBM/LBM_ax/_core.py:542-543`
   `self._ab_refresh_rhos = os.environ.get("DSH_AX_REFRESH_RHOS", "1") == "1"`
   ⇒ canonical 腿自 起**本来就带着它跑**，命令行再加 `=1` 等于没加。
2. **REACH LIMIT**（`src/LBM/LBM_ax/_core.py:521-543` 注释 + `src/LBM/LBM_ax/_evolution.py:443-452`）：
   刷新写点在 `if env:` 里，`env = self._evo_mask[i, j] > 0`，而 `_evo_mask` **只由
   `set_porosity_evolution` / `set_darcy_udf` 写** ⇒ 凡 config 既不声明 `porosityEvolution`
   也不声明 `darcyUdf` 者（`configs/ax_ofcp_T736_paperprop.yaml:270-271` 只有
   `porousModel: darcy` + `darcy: 2.5e6`；`configs/ax_ofcp_T688_rhosfix.yaml` 同样两条都不设）
   得到 `_evo_mask > 0` = **0 格** ⇒ refresh 每步都跑但**什么都不写**。

已存档的直接实测（，`_tmp/probe_rhosfix_reach.py` + `configs/ax_ofcp_T688_rhosfix.yaml`）：
`_evo_mask > 0` 0 格 vs `solid > 0` 281 格；把一个固相 FIX 物种砍掉 30 % 再走两步 ⇒
`rhos moved: False, max|drhos| = 0`，而 $\sum(\text{solid FIX})$ 掉了 1.43×
⇒ 除数在这些腿上**冻结**：t=1201 s 的 $\rho_s/\sum(\text{solid FIX})$ = 4.048（`ckpt_ofcp_T688`）
vs 4.418（`ckpt_ofcp_T688_rhosfix`），15 条归档腿跨 4.01…4.56。

**要真正 A/B 这个缺陷**：先给「没有演化区的 config」一个 mask 源，再跑归档腿 A/B；
`DSH_AX_REFRESH_RHOS=0` 只能回到 之前的默认，在**这些**腿上也不会改变任何东西。

**连带更正**：`configs/ax_ofcp_T688_rhosfix.yaml`（）头注释写它「isolates the divisor」
（假设除数刷新不受 `poro_evo`/`darcy_udf_on` 门控），而 的探针证明它同样被门控
⇒ 688 K 的 `ofcp_T688_rhosfix`（+12.016 K）相对 `ofcp_T688_paperprop`（+8.031 K）的 **+4 K 不可归因于 ρs**；
那份 config 同时捆绑了 OF 物性块（10 处替换：solidCp 1800/1054/1054、solidCond 0.341/0.156/0.156、
thermalDiff 3.0070546737213404e-07、Ea/R→Ea 口径、表面探针移到 z=0.1373 m）⇒ 该腿**不是单变量臂**，
差额的真正归因**未做**（登记）。**外部文档**：
`docs/design/ax_idealgas_density_pressure_ledger.md:371` 也有一条把该臂当 A/B 的读数行
（并行会话的文档 ⇒ 只登记、不改）。

## 5. 引用口径（必须遵守）

- hot spot 定义与窗口必须同时写清；736 K 的 500 s 读数**不是峰值**（温度仍在升）。
- **未跑完的腿不得引用**：仪器会打印 `PARTIAL: <leg> stops at <t> s`。
- 引用任何目录前核对 run 名（`sweep_leg_guard.header_run` / 仪器的 run 列）。
- **跨温度不得借尺子**：688 K 的实验参考是 +34 K，736 K 是 +58.57 K。
- 可以写（照抄）：
  > 模型在 736 K 下不产生实验观测到的放热过冲（模型 +0.44 K vs 实验 +58.6 K）；缺口**尚未定位到
  > 机理**——早先按点火裕度解释（Semenov 比 0.85 vs 阈值 1.0），该口径 已**撤回**
  > （反解电导的分子含反应热 ⇒ 比值循环；改用不含反应热的 $G_{ht}=(Q_{exch}+Q_{rad})/\Delta T$ 重算
  > 后，六档读 nan / 19.45× / 1.54× / 1.11× / 0.67× / 0.44×，且换帧即换数，判据台已停止输出
  > 临界结论）；**已排除**的是网格分辨率、温度钳位、水分、气固交换系数。
- **不要写**：模型复现了放热峰 / 放热动力学与实验一致 / 缺口是离散化造成的。
- **English paragraph (paste-ready, for a limitations section)**:

  > The 736 K furnace case is reported with a known limitation: the model's centre
  > temperature does not overshoot the bath as the experiment does (model +0.44 K vs
  > experiment +58.6 K at 433.7 s). **The gap is not yet attributed to a mechanism.**
  > An earlier reading attributed it to the ignition margin (Semenov ratio
  > Q_rxn/G = 0.85 of critical, a 736 K-local value); that reading was withdrawn on
  > because the conductance was reverse-solved from a flux that contains the
  > reaction heat itself. Recomputing all twelve legs with a reaction-free conductance
  > G_ht = (Q_exch+Q_rad)/dT gives nan / 19.45 / 1.54 / 1.11 / 0.67 / 0.44 across the six
  > model-3 furnace levels and changes with the frame choice, so the bench no longer
  > issues a criticality verdict. What remains excluded is mesh
  > resolution (halving dx changes the overshoot by +1.06 K on the common 0-500 s window
  > and by +2.60 K over the full 0-800 s window, still 5 % of +58.6 K), temperature
  > clamping, moisture, and the gas-solid exchange coefficient (2e5 -> 0 W/m3K moves
  > it by less than 0.1 K at 736 K, while the same lever recovers 85 % of the
  > experimental overshoot at 688 K). Reaction heat is available in the solid
  > (E3rem/deficit = 1.5-1.8 at the representative frame) but is released too slowly
  > to beat the losses (loss conductance about 0.16 W/K, 88 % radiative -- from the
  > same withdrawn reverse-solved conductance, quoted as an order of magnitude only).

## 6. 资料（路径 + 命令）

### 6.1 仪器（全部零 JIT、纯 Python 读采样/检查点）

| 用途 | 路径 | 命令 |
|---|---|---|
| 中心 hot spot 表（§2） | `scripts/experiments/ax_centre_hotspot_table.py` | `.venv/Scripts/python.exe scripts/experiments/ax_centre_hotspot_table.py --fig` |
| 688 K 版 | 同上 | `... --t-bath 688 --t-end 1200 --ref-dt 34 --ref-t 0 --ref-note "688 K overlay" --legs ofcp_T688_paperprop ofcp_T688_noLTNE ofcp_T688_h1e5 ofcp_T688_h5e4 ofcp_T688_rhosfix ofcp_T688_strictgeom ofcp_T688_capvol --fig` |
| 判据台（能量账 / 热容；Semenov 两列**已撤回**，只作诊断） | `scripts/experiments/ax_exotherm_criteria.py` | `... --leg ofcp_T736_exo_h0` |
| 网格无关性对照 | `scripts/experiments/ax_refine_dx2_grid_check.py` | `... --leg ofcp_T736_refine_dx2` |
| 腿身份门（目录头 run 名） | `scripts/experiments/sweep_leg_guard.py` | 被上面两个 import |
| T-scan 数据表 | `scripts/experiments/tscan_data.py` | — |
| 图版 | `plot_tscan_overlay.py` / `plot_tscan_family.py` / `plot_ax_exotherm_window.py` | — |

### 6.2 数据

| 内容 | 路径 |
|---|---|
| 736 K 各腿采样 CSV | `sampling_ofcp_T736_{paperprop,park6,exo_h0,exo_h1e5,exo_rhosfix,refine_dx2}/TS_center_point.csv` |
| 736 K 检查点 / VTK | `ckpt_ofcp_T736_*`、`vtk_ofcp_T736_*` |
| 688 K 阶梯（14 腿） | `sampling_ofcp_T688_*` |
| 实验中心温度记录 | `docs/comsol/pyrolysis_wood_experimental_data_T_center.txt` |
| 6 炉温 T-scan 主链 | `sampling_ofcp_T{633,688,736,783,831,879}_paperprop` |

### 6.3 图

| 图 | 路径 |
|---|---|
| 736 K 中心过冲按腿 | `_viz_flow_attribution/sweep/ax_hotspot_736_by_leg.png` |
| 688 K 同款 | `_viz_flow_attribution/sweep/ax_hotspot_688_by_leg.png` |
| 判据台每腿 | `.../exotherm_criteria_ofcp_T736_{paperprop,park6,exo_h0,exo_h1e5,exo_rhosfix}.png` |
| 736 K 放热窗 | `.../exotherm_window.png` |
| T-scan 家族曲线 | `.../tscan_family_temperature.png`、`tscan_temperature.png`、`tscan_conversion.png`、`tscan_summary.png` |
| 688 K 阶梯搜索 | `.../centre_temperature_all_T_exotherm_search.png` |
| 判据台原始输出快照（§2.1 两张表的来源） | `.../hotspot_criteria_report.txt` |

### 6.4 复跑一条腿

```powershell
.venv/Scripts/python.exe -m cli -c configs/ax_ofcp_T736_exo_h0.yaml --verify
# 续跑：加 --restart auto（configs/ax_ofcp_T736_refine_dx2.yaml 头部有 RUN HISTORY，写明三段跑法）
```

## 7. 提交面与复现性（ 工作树）

**分支** `feat/ax-idealgas-expansion-source`。

- **本包新增（未提交）**：本文件、`scripts/experiments/ax_centre_hotspot_table.py`、
  `scripts/experiments/ax_refine_dx2_grid_check.py`、两张 `ax_hotspot_*_by_leg.png`。
- **同批 untracked**（T-scan 工作，更早/并行批次）：`configs/ax_ofcp_T736_refine_dx2.yaml`、
  `configs/ax_ofcp_T736_exo_{h0,h1e5,rhosfix}.yaml`、`configs/ax_ofcp_T736_park6.yaml`、
  六个炉温的 `configs/ax_ofcp_T*_paperprop.yaml`、`scripts/experiments/{tscan_data,ax_exotherm_criteria}.py`、
  `plot_*`、`ax_exotherm_missing_peak.md`、`ax_tscan_overlay.md`、
  `radfix_leg_verdict.md`。
- **已跟踪但有未提交修改（§2 全部读数都建立在它们之上）**：
  `src/LBM/run/runner.py`（+42/−13：MLUPS 首步成本口径修正 + `__LBM_PROGRESS__` 进度协议）、
  `src/LBM/app.py`（+20：`_guard_clear_output_dir`、`load_time_and_control`）、
  `src/LBM/LBM_ax/_io.py`（+48/−12：`ReactionsAxial.add_reaction` 路由）、
  `src/LBM/LBM_ax/_step_sources.py`（+27/−4：`AxialScalarSolver`）、
  `scripts/experiments/sweep_leg_guard.py`（+107：目录身份门与 `solid_state`）。
  ⇒ **这些读数的码树 ≠ 任何 commit**：引用数字时绑工作树状态，不写「某 commit 逐位可复现」。
- **仍在 `_tmp/`、未提升进版本控制**：`build_exo_arms.py`、`exo_all_arms.py`、`fig3_extract.py`、
  `build_tscan.py`、`jit_cost_probe.py`、`reaction_routing_probe.py`、`derived_ab_canary.py`、
  `refine_dx2_compare.py`、`exo_logs/*.log` ⇒ 引用它们的文档暂时**不可从版本控制复现**，登记为待提升。

## 8. 未做（登记）

1. 736 K 离散化阶梯（§4.2）。
2. `exo_rad0` / `exo_scheme_h0`（§4.4）。
3. ρs 除数缺陷的源码修复：需要一个能到达「无演化区 config」的 mask 源，再跑归档腿 A/B
   （§4.1；`exo_rhosfix` **不是**那条腿）。
4. 实验曲线**下降段**的模型对标。
5. `_tmp/` 仪器的提升 + 整批 T-scan / exotherm 工作的提交。

## 9. 环境事故（复现性，非物理）

本机 pwsh 对 `_tmp/`、`scripts/`、`docs/`、`tests/`、`src/`、`configs/`、`logs/`、`data/`、
`.ruff_cache` 的**写入**被 DSH 文件沙箱拒绝（这些目录的 ACL 与可写目录逐位相同 ⇒ 不是普通 ACL 问题；
根目录、`sampling_*`/`vtk_*`/`ckpt_*`/`_viz_*` 可写）。write/edit 工具不受影响。
⇒ 文档与脚本用工具写；**运行日志写在工作区根目录**（例：`_refine_dx2_to800.log`）。
判决台 print 保持 ASCII（原生控制台为 GBK）。
