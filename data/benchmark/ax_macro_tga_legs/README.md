# ax macro-TGA ↔ porousGasificationFoam — LBM 侧腿数据集

本目录是 **LBM 侧**的输出（OF 侧参考数据在 `data/reference/park_macro_tga/`）：
Park 25.4 mm 木球、炉温 688 K 的 ax 算例族逐点时间序列，判据与
`scripts/cases/of_macro_tga_anchors.py` 同源，因此下表读数与 OF 锚点**可直接同列比较**。

报告（每个数字的出处与判读）：
`tests/docs/experiments/ax_macro_tga_of_benchmark.md`

## 生成口径

| 项 | 值 |
|---|---|
| 代码 | 分支 `feat/of-macro-tga-ax-bench`（基线 `develop` @ `1bf622d5`） |
| 求解器 | `LBM2DAxialSolver`，**legacy** 流格式 + AB 流送 + BGK 碰撞（例外：`ax688_diag_surf_strictzh` 与 `ax688_diag_strictzh_ofvel` = `flowFormat: strict` + Zou-He 定向面，代码在 `feat/ax-zh-on-develop`） |
| 标量闭合 | 逐链接交换闭合（mode 动物园已删；`scalarStreamMode: 20` = no-op） |
| 网格 / 时步 | DX = 5e-4 m（41×69 ax 单元），DT = 1e-3 s（**除 `ax688_diag_surf_finedt`/`_dtr5e4`：DT = 5e-4 s、`_dtr2p5e4`：DT = 2.5e-4 s**；`dtr*` 两腿同时把入口 LU 同折以保持 5 mm/s 物理入流）。⚠️ **除 `finedt`/`dtr5e4`/`dtr2p5e4` 外全部腿（含所有 `long_*`）都是 DT=1e-3** ⇒ te/char/TS_c/ΔT/α_best 读数带时间截断标签，见报告 §10.b |
| 生成器 | `scripts/experiments/_make_ax_diag_configs.py`（从 `configs/park_macro_ax_m3_688_zukrad_sep.yaml` 派生） |
| 运行 | `.venv/Scripts/python.exe -m cli -c configs/<leg>.yaml`（CPU，串行，`OMP_NUM_THREADS=1`） |
| 采样 | runner 的 `sampling:` 段 → `sampling_<leg>/*.csv`，本目录原样收录（仅去注释头之外无改动） |

CSV 格式：第 1 行是 runner 写的元数据注释（`t (s)` 之前的 `#,` 行），第 2 行是列名，
其后每行一个采样时刻。点探针名 `Ts_*` = 固相温度、`TF_*`/`Tg_*` = 孔隙气温度，
`*_S_global_integral` = 物种全局积分（kg；固/气相物种都有，t=0 复现 m0 到 7 位、
逐时刻闭合到 0.1 % ⇒ **出流请用这一列的差，不要用下面那组**）。

> **`*_outlet_flux` 两列（kg/s + 累计）单位正确，但是**单边**读数——不要当净出流用。**
> 出口列 = 宏量环加权对流通量 `Σ tar·u_z·2πr dx`（已从同次运行 VTK 重算，与采样器末行
> 4.552e-4 kg/s 逐位相同、全域 tar 质量比 0.9994）。累计 0.1836 kg = 35×m0 而五物种全局
> 积分之和 600 s 仍为 1.0011×m0（净出流 ≤5e-6 kg），**两者同时成立**：入口面对反应物种
> 是 zeroGradient（本家族所有 `chemical: fixedValue` 块只列出 `N2`），5.073e-4 kg/s 带着
> 本域浓度**从入口流回**，与出口在积分上相消。⇒ 净出流一律用**全局积分差**；出流有效性
> 要用清洁入口腿（`CLEAN_INLET`）另测。见报告 §13.a。
>
> **（ 根因结案，报告 §17）本目录每一条腿的 `*_outlet_flux` 都不是排出率，
> 与入口 BC 和流格式都无关**：`LBM_ax/_flow.py::_reseed_scalar_face` 在
> `fixedValue`/`zeroGradient` 面上把该格 **5 个 D2Q5 种群全部**重播成
> `r·w5[q]·S`（u=0 平衡态 = 零对流通量），而 `sync_scalar_g_at_boundary` 对
> **出口面 `j==nz−1` 同样调用** ⇒ 出口每步销毁已到达的净通量（保库存、不保通量）。
> 清洁入口腿 `ax688_long_cleangas` 已证明：入口修好后 600 s 的热/化学锚点**一字不变**
> （α_best 与全部 RMS 两位小数全同），而 §14.g 的「域内气相 = 固相损失的 100 %」不变
> ⇒ 排不走的唯一原因在这条出口路径上（单向化 BC 待实现）。

> **`char/m0 终值` 与 `char→90 %` 两条判据是「本方记录末帧」口径——600 s 腿读它们 = 截断读数。**
> 两步固相化学（`wood → intermediate → char`，OF 侧同名 `wood → char1 → char`）的中间体在
> 600 s **没有烧完**：`long_oftransport` 末帧 inter = 0.01248×m0、`long_analyticSphere`
> = 0.04006×m0，而 OF 锚点跑 1200 s、inter 在 ~900 s 精确归零。同时**步 2 的增量产率本身
> 随时间单调下降**（OF 0.848 → 0.650 → 0.500），所以短窗口会把仍在上坡的 char 当平台、
> 又把高产率段当全程 ⇒ 「char 0.88× OF」里只有 30…35 % 是真缺口，其余是窗口。
> ⇒ 跨窗口引用 char 判据前先核对两边**物种轨迹终点**是否都被覆盖；报告 §15 给出
> 只读判据工具 `scripts/experiments/ax_char_vs_conversion.py`（Y_solid ↔ char 曲线，
> 换掉时间轴）与 `ax_step_yields.py`（逐步产率）。

> **1200 s 复验判定（，`ax688_long1200_oftransport`，报告 §15.d 结案）**：
> 上面那句外推**方向对、幅度偏高**——窗口截断只占缺口的 **25.1 %**（0.20963−0.20276
> = 0.00687 对 §15.b 的缺口 0.027417；不是 30…35 %），
> 且实测平台在预注册区间 [0.21059, 0.21153] **下沿之外**：char/m0 0.2028@600 s →
> **0.20963@1200 s**（末段 +1.0e-4/75 s、比 ≈0.75 的几何尾巴 ⇒ 渐近 ≈0.2099；
> `ax_step_yields.py` 的产率加权外推 = **0.21026**，全转化上界 `Y_solid` = 0.21049）。
> 剩余 **−8.9 %**（0.20963 vs OF ofax 0.23009）不是窗口，而是**步 2 本身产率偏低**：
> LBM 全程 d(char)/d(−inter) = **0.7366** 对 ofax **0.8090**（−9 %），分段 0.7397 /
> 0.6428 / 0.4697 / 0.4451 对 OF 0.8073 / 0.6494 / 0.6724 / 0.3333 ⇒ 后两个窗口
> LBM 掉到 OF 之下。该 −8.9 % 与 §18.b 分解到一次分支比的 **−8.4 %** 同量级同符号
> ⇒ char 缺口归因从「窗口/调度」正式移到**化学计量+固相导热折中**（候选①），
> 而验证它的 `ax688_long_derivedk` / `ax688_long_solidK` 两条腿随其工作树一起丢了，
> 已在同树重跑并归档（450 s 双腿见 §18.b 结案，1200 s 双腿见 §21）。同腿自检：α_best t≤150 **2.123e-7** / t≤600 **2.030e-7**
> 与 600 s 归档腿 4 位一致（同一轨迹延伸 ⇒ 无重跑漂移）；末帧 Σ=1.00182（0.18 % 超）；
> gas/m0 0.7859@600 → **0.7913@1200** —— 再确认 §19.7 的出口不排质量。
>
> **（ §21 更正：本框最后三行的归因不成立）** 1200 s 三腿跑满后平台已锁
> （char 末 300 s 增量 +0.32…+0.36 %、余 inter 0.0005…0.0009×m0）⇒ 剩余缺口是**终值**
> −8.9…−11.0 %，但**不在步 2 产率上**：三腿 y2 0.7201/0.7318/0.7366 与 ofax 0.8090
> **都大于**化学计量 γ=0.65 ⇒ `d(char)/d(−inter)` 在窗口内混进了仍在烧的 wood 走
> char 分支的增量，不是产率读数（§3.a 原猜的偏差方向相反）。§18.a 乘法分解给
> `X_M3 = 0.9974/0.9983/0.9979` ⇒ 缺口 **100 % 落在一次分支比 b**，而 b 对三个传输
> 口径几乎不动（0.3168/0.3199/0.3234）⇒ **候选①（化学计量+固相导热折中）在平台层面
> 排除**；反之 te 对同一批旋钮高度敏感（0.90…0.98×）⇒ 时间轴与分支比是两条独立线。

## 收录的腿

`ax688_diag_*` = 150 s 诊断腿（只判**径向剖面形状**）；`ax688_long_*` = 600 s 长腿
（判 te / 尾段 / char 全判据）。基线 = `ax688_diag_analyticSphere`（只把辐射沉积
从 volumetricSV 换成表面解析球）；其余每条只改列出的旋钮。

| 腿 | 相对基线的改动 | 判什么 | 报告节 |
|---|---|---|---|
| `ax688_diag_volumetricSV` | 辐射体沉积（S/V=100 乘全部多孔格） | 剖面过平的根因 | §5(b) |
| `ax688_diag_analyticSphere` | 基线：表面辐射 4πR² | α_eff 反演 4.784e-7 = OF 的 2.11× | §5(e) |
| `ax688_diag_surf_slowflow` | 入口 0.01→0.0001 LU（5→0.05 mm/s） | 强迫贯穿流可忽略（与基线**逐点相同**） | §5(c) |
| `ax688_diag_surf_ofgas` | α_g 1e-4→4.4e-5（= OF κ_g=0.044） | 孔隙气导热口径：α_eff→2.543e-7（1.12×） | §5(e)(f) |
| `ax688_diag_surf_ofgaseps` | α_g→1.76e-5（=ε·κ_g，比 OF 更低，括号腿） | 响应曲线低段锚点：2.324e-7（1.023×） | §5(e)(g) |
| `ax688_diag_surf_ofgasderived` | **实际执行**：`thermalDiff: {type: derived}` + κ→**默认 0.0258** ⇒ α_g=2.58e-5（配置写 κ=0.044/α=4.4e-5，见下方 provenance 警告） | 配置口径定案（2.377e-7） | §5(h)、§11 |
| `ax688_diag_surf_ofhx` | hΣ 1e5→2e5（OF 真值），α_g 不动 | 非 LTE 判别：α_eff 只降 2.2 % ⇒ 排除 | §10 |
| `ax688_diag_surf_oftransport` | cp 1800 + hΣ 2e5 + α_g 4.4e-5（传输口径全对齐） | **传输结案**：α_eff=2.123e-7 = 0.934× OF | §12 |
| `ax688_diag_surf_finedt` | **DT 1e-3→5e-4**（α_g 仍 1e-4 ⇒ TF 子步 m=2→1，子步 dt 两腿同为 5e-4） | §10 判据：α_eff→3.047e-7（1.341×，吃掉 69 %）；dT 69.4→111.7 K。**混叠：入口按 LU 盖章 ⇒ 本腿物理入流 5→10 mm/s、ν_lu 0.06→0.03，不是干净的 DT 点** | §10.a |
| `ax688_diag_surf_darcy` | Darcy 1e8（β=0.6）+ 原入口速度 | 失败证据：~3100 步 ρ→1e12（泵压封闭腔） | §6 |
| `ax688_diag_surf_dtr5e4` | **同物理**细时间步：DT 1e-3→5e-4 **且**入口 LU 0.01→0.005（保持 5 mm/s、ν_lu 同折） | §10.a 去混叠点：α_eff→**2.979e-7**（1.31× OF，基线 4.784e-7 的 69 % 超额随 DT 消失）、dT(表−心) 69.4→**111.9 K**（OF 116.0）。与 `finedt`（入口未折，3.047e-7）互证 ⇒ 超额属 DT 截断而非入流量 | §10.a、§14 |
| `ax688_diag_surf_dtr2p5e4` | **同物理再减半**：DT 1e-3→2.5e-4 **且**入口 LU 0.01→0.0025（TF d_lu 0.20→0.10、子步 m 保持 1） | §10.b 三点序列的收敛点：α_best=**3.047e-7**（与 dtr5e4 的 2.979e-7 差 +2.3 % = 拟合自身带宽 ⇒ **DT 已收敛**）、ΔT(表−心) 111.9→**109.4 K**、TS_c@150s 528.8→**531.2 K**、心/表 531.2/640.6 K。目录内 `flux_ledger_t150s.txt`（u_in=0.0025 口径：Q_in/Q_nom **1.0007**、轴心/u_in 1.0000、Q_out/Q_nom **1.0937**@40k → **1.7315**@600k、水平性 7.04 %→28.99 %、ρ_max 1.0037、出口回流 0.00 %）⇒ legacy 的造流量随时间单调长大，见 §16 | §10.b、§14.a、§16 |
| `ax688_diag_cleangas` | 基线 + 入口显式列 `tar: 0.0`/`syngas: 0.0`（清洁物种入口） | §13.b 缺陷判别：入口面 tar 从**精确镜像**（`T[:,0]==T[:,1]`）变为逐格 0 ⇒ `fixedValue` 对反应物种生效；**热/化学账逐位不变**（wood/char/探针/outlet 台账全同，域内 tar 积分 −1.74 %）⇒ 该缺陷只污染气相排出账，150 s 判据不受影响 | §13.a、§13.b |
| `ax688_long_cleangas` | = `ax688_long_oftransport` **唯一改动 = 清洁入口两行**，endTime 600 s | §17.2 入口 A/B 在 600 s 上同样成立：te **363.4 s = 0.98× OF**、Y_solid 各档 1.00/0.99/0.98/1.08×、char/m0 **0.203 = 0.88×**、char→90 % 517.6 s = 1.14×、TS_c@600 s **714.1 K**、ΔT(表−心) −22.2 K（OF −13.6）、α_best **2.030e-07 = 与基线 4 位相同且 RMS 三项全同** ⇒ 失重验收对入口物种 BC 不敏感，而气相预算仍不闭合（原因在出口面，§17.1）。目录内 `alpha_inversion.txt` + `bench_vs_OF.txt` | §17.2 |
| `ax688_long_analyticSphere` | 基线，endTime 600 s | te 0.71× OF、char/m0 0.178、TS_c@600 s 682.2 K | §9 |
| `ax688_long_oftransport` | 表面辐射 + cp 1800 + hΣ 2e5 + α_g 4.4e-5（合并 α≡OF；入口留 0.01 LU），endTime 600 s | **主验收腿**：七条失重时间判据 0.98…1.08×（te 363.4 s = 0.98×）、char/m0 0.88× 与 char→90 % 1.14× 仍在带外、TS_c@600 s **714.1 K（+11.7 K，欠温反号成过热）**。α_g/α_s 都走 `thermalDiff: constant` ⇒ §11.a 的属性桥缺陷不在本腿路径上 | §13 |
| `ax688_long_offull__RHO-BLOWUP_t194s_KILLED` | OF_SOLID + OF_HX + **OF_VEL（入口 0.02 LU）** | §8 引爆证据：**t≈194.8 s ρ→2.1e10**，数据仅 t≤189 s 可用 | §8 |
| `ax688_diag_surf_strictzh` | **换代码树 + 换流格式**：`feat/ax-zh-on-develop`（= develop ⊕ Zou-He 开口 BC）上、基线唯一差 = `flowFormat: strict`。本表其余腿全是 legacy | §14 严格格式 + Zou-He 单旋钮 A/B：通量账 Q_out/Q_in **0.997**、开截面带水平性 **0.019 %**（legacy 三条 14.6–16.4 % 且 Q_out/Q_in 1.26–1.32 = 沿程造流）、尾流回流存在而 legacy 出口负通量**精确 0**；**α_best 4.784e-7 与基线 4 位不变** ⇒ 剖面缺陷不在流格式。目录内 `flux_ledger_t150s.txt`（末帧）+ `flux_ledger_perframe.txt`（逐帧）。⚠ 逐帧显示**轴线峰 0.0301@j9(t=10s) → 0.0161@j25(t=150s) 单调衰减** ⇒ 「发育比 1.612× 对 2×」不是 BC 缺陷证据，是热解产气+加热的慢瞬态（§14.d 第 4 条） | §14 |
| `ax688_diag_strictzh_ofvel` | = `ax688_diag_surf_strictzh` **唯一差 = 入口 0.01→0.02 LU**（OF 真值；家族此前把 `bc_v` 按 LU 直接用 = OF 的一半）。strict + Zou-He，150 s | §14.d 入口口径判别：**热与化学对入流量不敏感**（α_best 4.894e-7 = +2.3 %、落在拟合自身 ±2.3 % 带内；ΔT 68.1→67.3 K；Y_solid 0.893→0.879）；**BC 在线性区**（Q_in/Q_nom 1.0046、Q_out/Q_in 0.997、水平性 0.026 %、出口回流 0.00 %）；**流态换 regime**（流量 ×2.005 而轴峰只 ×1.36 ⇒ 中心/平均 1.612→1.095）；入口壁角 ρ 残点 1.0122→**1.0246**（随盖章速度增长，仍 <1.05 门）。目录内 `flux_ledger_t150s.txt` = **逐帧**台账 | §14.d |
| `ax688_long_strictzh` | **单旋钮格式腿（跑满 600 k 步）**：= `ax688_long_analyticSphere` 唯一物理差 = `flowFormat: legacy→strict` + 定向 z 面 Zou-He；代码树 `feat/ax-zh-on-develop` | §18 结案：**通量账机器级平坦**（Q_out/Q_in 21 帧 0.9969–0.9972、开截面水平性 0.017→0.027 %、出口回流 step≥180000 恒 0.00 %、ρ_max 1.0117 入口壁角），而 legacy 同腿 **1.1054→1.3034→0.8853** 随化学摆动 ⇒ legacy 账两向不可用；**验收判据近中性**（te 263.9→257.1 s = 0.70× OF、Y_solid 各档 −1.9…−7.1 %、char/m0 0.178→0.183、TS_c@600 682.0 K、α_best t≤150 **4.784e-7 一字不动**（t≤600 反演 4.471e-7→**4.678e-7 = +4.6 %**，两腿都仍 ~2.1× of3d））⇒ 带外判据不在动量 BC 手上；**净出流与格式正交**（两面 mirror gap 精确 0、进口带入 = 出口带出的 96.7 %）；600 s 实得净失去 **−4.13e-6 kg = −0.078 % m0**（库存反被补了一点）。证据在 `face_net_export_legacy_vs_strict/` 与本腿目录 | §19 |
| `ax688_long1200_oftransport` | = `ax688_long_oftransport` **唯一物理差 = `endTime 600→1200`**（代码与物性口径全沿用），1.2M 步跑满 | §15.d char 平台判据腿（预注册外推 0.211±0.002 / 区间 [0.21059, 0.21153]）：**外推偏高**——char/m0 **0.20963@1200 s**（几何尾巴渐近 ≈0.2099，`step_yields` 产率加权外推 0.21026、全转化上界 0.21049，前两个在区间下沿之外），窗口截断只解释缺口的 **25.1 %**（不是 30…35 %）；剩余 **−8.9 % vs ofax 0.23009 = 步 2 产率**（LBM 0.7366 对 OF 0.8090，分段 0.74/0.64/0.47/0.45 对 0.81/0.65/0.67/0.33）⇒ 与 §18.b 一次分支比 −8.4 % 同号同量级 ⇒ 归因移到化学计量+固相 k 折中（**该步 2 产率归因与「固相 k 折中」已由 §21 更正/排除：y2 两侧都 > γ=0.65 ⇒ 非产率读数；`X_M3 = 0.9974` ⇒ 缺口全在 b**）。te/Y_solid/α 判据与 600 s 腿一字不变（te 363.4 s = 0.98×、α_best t≤150 2.123e-7、t≤600 2.030e-7 四位数复现归档腿）；末帧 inter 0.00085、Σ=1.00182；gas/m0 0.7913 ⇒ 出口 1200 s 仍不排质量（§19.7）。目录内 `bench_vs_OF.txt` + `step_yields.txt` + `char_vs_OF_conversion.txt` + `alpha_inversion.txt` + `char_branch_diag.txt`（**§21 同把尺补记**：累计 b 0.3234 = 0.9132× ofax、X_M3 0.9974、Δ(表−心)@420 +48.8 K = 三腿唯一与 OF 同号者）| §15.d、§21 |
| `ax688_long_offullzh` | = `ax688_long_strictzh` **唯一差 = 入口 0.01→0.02 LU**（OF 真值，§9 口径）；600 s 跑满，代码树 `feat/ax-zh-on-develop` | §19.5 / #17 结案：**legacy 在 t≈194.8 s 的 ρ→2.1e10 引爆是格式病**——同一载荷搬到 strict+ZH 上跑满 600 s（末帧 vmax 0.031531、tmax 703.670 K、零 NaN）、21 帧 Q_out/Q_in ∈[0.9969,0.9970] 与 strictzh 逐位同结构。**入口载荷的独立收益**：te 257.1→**284.9 s（0.70×→0.77× OF）**、char/m0 0.183→**0.195（0.79×→0.85×）**、Y_solid≤0.50 +12.5 %、TS_c@600 682.0→686.0 K ⇒ 抬入口让两条带外判据同时朝 OF 靠拢（对流失热推后加热），但不改符号、不改归属 | §19.5 |
| `ax688_long_derivedk` | §18.b **对照腿**：= `ax688_long_oftransport` 口径下 `thermalDiff: constant→derived`（气相 α 由组分/物性给出），450 s 窗口 | §18.b 结案：**一次分支比 b = 0.3167 = 0.8947× ofax 0.3540**（线性化 ≙ +10.16 K；比值形式 +16.16 K，两口径差 1/(1−b)≈3.1× 勿混用）；步 1 化学计量 y1 **0.2990 对 ofax 0.2948 = +1.4 %（正确）**；步 2 y2 0.7982 对 0.8090；`char/m0 = γ·b·X_M3` 分解 **0.1541 = 0.65×0.3167×0.7487**（ofax 0.2205，X_M3 0.9581）⇒ 缺口两半：**b −10.5 % + X_M3 −21.9 %**；te(wood≤10 %) 333.3 s = 0.90×、Y_solid 四档 1.00/0.98/0.93/0.95×；α_best(t≤150) **2.123e-7**（与 oftransport 归档腿四位数相同）；**末帧剖面倒挂 = 最强残余缺陷**：t=420 s Δ(表−心) = **−24.2 K**（心 721.2 vs 表 697.1）对 ofax **+51.9 K**，心 +80.4 K 过热 | §18.b、§29 |
| `ax688_long_solidK` | = `ax688_long_derivedk` **唯一差 = 再叠 `solidK` {wood 0.2046 / inter·char 0.0936 W/mK}**（固相导热从合并值改为 OF 分组值），450 s 窗口 | §18.b **候选①（固相单一 k 折中）判决 = 排除**：b 只从 0.3167→**0.3207 = 0.9060× ofax**（+1.3 %，缺口的 ~13 %），即固相 k 折中**不是** b 缺口的机理；换来的是**剖面与时间判据变好**：Δ(表−心)@420 **−24.2→+24.7 K**（符号转正、幅度仍只有 ofax 51.9 K 的一半）、心过热 +80.4→+26.4 K、te 333.3→**347.1 s = 0.94×**、Y_solid≤0.75/0.50 0.98/0.93→**0.99/0.95×**、α_best **2.123e-7 一字不动**；代价 = **转化推迟**（末帧 inter 0.13126 对 derivedk 0.07957，X_M3 0.7487→**0.5906**，char/m0 0.1541→0.1231，wood≤1 % 380.2→406.6 s）；`step_yields` 外推 char 平台 0.24299 **越过 ofax 0.23009**（外推取早窗 y2=0.9132，不可信 ⇒ 平台判据必须等 1200 s 腿）| §18.b、§29 |
| `ax688_long1200_derivedk` | = `ax688_long1200_oftransport` **唯一物理差 = `thermalDiff: constant→derived`**（气相 α 由组分/物性给出），1.2M 步跑满 | §21 平台判据腿：**平台已锁**（char/m0 0.20467@1200，末 300 s **+0.355 %**、余 inter 0.00053）⇒ §15.d 的窗口问题出局，缺口是**终值 −11.0 %**（vs ofax 0.23009）；`X_M3 = 0.9983` ⇒ 缺口 **100 % 在 b**（累计 0.3168 = 0.8947× ofax）；te 333.3 s = **0.90×**（三腿最差）、wood≤1 % 380.2 s = 0.88×；**剖面倒挂 = derived 单独引入**：Δ(表−心)@420 **−24.2 K**、心 721.2 K = of3d **+85.5 K**；α_best t≤150 2.123e-7（三腿一字不变）、t≤600 **2.172e-7** 且 RMS 24.13（对基线 41.51 = 后期更贴 Dirichlet 传导解，但 §21.2(4) 判不换默认）；末帧 Σ=1.00191 | §21 |
| `ax688_long1200_solidK` | = `ax688_long1200_derivedk` **唯一差 = 再叠 `solidK` {wood 0.2046 / inter·char 0.0936 W/mK}**（固相导热从合并值改为 OF 分组值），1.2M 步跑满 | §21 **候选①判决（平台版）= 排除**：char/m0 0.20718@1200（末 300 s +0.337 %、inter 0.00067）= 0.897×，`X_M3 = 0.9979`，累计 b 0.3199 = 0.9033×（对 derivedk 只 **+1.0 %**，即固相 k 折中最多解释缺口的 ~1/8）；**倒拉拉回一半**：Δ(表−心)@420 −24.2→**+24.7 K**（符号转正、幅度仍只有 ofax 51.9 K 的一半）、心过热 +85.5→**+31.4 K**；te 333.3→**347.1 s = 0.94×**、Y_solid≤0.25 0.95→**1.01×**、α_best t≤150 2.123e-7 / t≤600 2.123e-7；450 s 腿的「外推平台 0.24299」被实测打穿（1200 s 真值 0.20718，外推高 +17.3 %）⇒ **`step_yields` 外推在早窗上禁用**已定案；末帧 Σ=1.00180 | §21 |
| `ax688_long1200_ofEa` | = `ax688_long1200_derivedk` **唯一物理差 = 三个 Ea 搬 OF 字典 Ta·R**（M1 148000→147997.0 / M2 117000→116402.2 / M3 161000→157974.4 J/mol；Ta=1.78e4/1.4e4/1.9e4 只有 2 位有效数字 ⇒ 688 K 处 k2 ×1.111、k3 ×1.697），1.2M 步跑满，代码树 `253647f1` | §23 **§3.a 裁决 = 分支①命中**：OF 字典 Ea 舍入是 b/char 缺口的**主体 57 %** ⇒ §18.a/§18.b 的账面缺口不再作为本实现缺陷挂账；累计 b 0.3382 = **0.9550×** of3d（derivedk 0.8947）、char/m0 **0.2195**（末 300 s 增量 0.000 % ⇒ 平台锁死）、`X_M3 = 1.0000`；代价 = **时间判据整体变快**（te 333.3→**318.8 s = 0.86×**、wood≤1 % 358.0 = 0.82×、Y_solid≤0.25 378.2 = 0.84×）且**剖面仍倒挂**（Δ(表−心)@420 **−23.1 K**，与 derivedk 同符号 ⇒ 倒挂与 Ea 正交、责任在**固相** α 的 `derived` 分母——§23.4 末勘误）；matched-3 alpha −0.023、T_rate 634.6 K = of3d +5.3 K | §23 |
| `ax688_long1200_ofEa_solidconst` | **§24 预注册复合腿** = `ax688_long1200_ofEa` **唯一物理差 = 固相 α `derived`→`constant 1.807e-7`**（= OF wood 口径 0.6·0.341/(630·1800)，与 oftransport 同值；气相 α 三腿皆 `constant 4.4e-5`），1.2M 步跑满，代码树 `253647f1` | §25 **§24.3 三条预注册线全过**（① `b ≥ 0.3418` → **0.3486**、② `Δ(表−心)@420 ≥ +30 K` → **+33.9 K**（倒挂消失）、③ `te ∈ [340,381]` → **356.1 s = 0.963×**）⇒ 三种证伪读法均不触发；**缺口成分分解定案**：of3d 差的 −10.53 % = Ea 转录 **57 %** + 固相 α 口径 **28 %** + 剩余 **15 %**（`b/b_of3d` 0.8947→0.9550→**0.9843**）；char/m0 **0.22649**（外推 0.22656、末 300 s +0.04 %）= 0.984×、`X_M3 = 0.9997` ⇒ 缺口 100 % 在 b **第五次确认**；**七条时间判据全进 ±4 %、五条进 ±2 %**（Y_solid 四档 1.01/1.00/0.98/0.98×，家族首次）；α_best t≤150 2.123e-7 且 RMS **1.25**（家族最好，早窗纯传导段已钉住）；⚠ **剖面次可加**（正交复合预测 +49.9 K vs 实测 +33.9 K；同一 α 旋钮的边际效应在 OF Ea 场上从 +73.0 缩到 +57.1 K = −22 %）⇒ 账面量可按乘法叠加、剖面幅度必须实测；⚠ `dT_rate` +7.9 K 与 b 的等效 +1.5…+2.4 K 不吻合 ⇒ 3 探针求积分辨不了 2 K 级，`T_rate` 不得升格为第四判据；末帧 Σ=1.00180、gas/m0 0.77522（OF 0.76982）⇒ 出口不排质量仍开（§19.7）| §24、§25 |
| `ax688_long_strictzh_ofcal` | §22 家族 **control（质量源 OFF）**：`flowFormat: strict` + Zou-He 定向 z 面 + **OF 输运口径**（α_g 4.4e-5 / α_s 1.807e-7 / cp_s 1800），入口 0.01 LU，600 k 步跑满；代码树 `feat/ax-drho-mass-source @07eee7ff` | §22.3 基线自证：对**同口径 legacy 归档腿** `ax688_long_oftransport` 在 t=30/60/90 s 差 +0.010/+0.032/**+0.154 K（+0.04 %）** ⇒ 换流格式 + 换动量 BC 后化学启动前的热轨迹一致；锚点读数 te **359.1 s = 0.97× OF**、char/m0 **0.201 = 0.87×**、TS_c@600 **709.1 K**、Δ(表−心)@600 **−18.8 K**。⚠️ **与上表 `ax688_long_strictzh`（§19）同名不同物**，见下面的口径碰撞警告 | §22.0、§22.3 |
| `ax688_long_strictzh_drho_ofcal` | = 上一条 **唯一差 = `pyroMassSource: true`（cap 0.05）**，即热解气体质量源真正入账（#24 证明 AB/strict 此前从不消费 `drho`、#25 改 post-stream 注入） | 判据 22.1-1 **PASS**（23/23 序列全部发散，`TS_center` 最大差 **176.4 K**、`TF_center` 176.0 K）⇒ 源确实入账。**机制已知缺陷腿（§26）**：质量源在气相能量通道无伴生项 ⇒ 等效抽走 `C_g⟨Tf⟩ṁ/ρ` = 2.8–6.2 W，包络内两相同幅下跌 25–47 K；读数 te **485.7 s = 1.31×**、char/m0 **0.085 = 0.37×**、TS_c@600 618.1 K、Δ(表−心)@600 **+65.7 K** ⇒ **只可用作缺陷证据，不作对标读数** | §22.3、§22.5、§26 |
| `ax688_long_strictzh_drho_out_ofcal` | = `_drho` **唯一差 = `scalarOutflowIncomingOnly: true`**（#20 单向/透明出流标量面） | 判据结果 = **热与化学轨迹逐位不动**：19/23 序列 IDENTICAL（含**全部 16 条温度探针** + `wood`/`intermediate`/`char` 三相积分），只有 4 条气相序列动（`tar_S` 11.6 ％、`syngas_S` 8.9 ％、两条 `*_outlet_flux` 3.1–3.2×）⇒ 物种在本构型是**被动标量**（无回流浓度反馈路径），该 BC 的收益只在面通量读数上：real/claim 由 control 4.38 → `_drho` 2.37 → 本腿 **0.936**（面通量口径从欠报 2.4× 收敛到多报 6.9 %） | §22.4 |
| `ax688_long_strictzh_drho_cap50_ofcal` | = `_drho` **唯一差 = `pyroMassSourceCap: 0.05→0.5`**（#27 预登记的 falsifier） | **cap 钳位从未生效**：23/23 序列与 `_drho` **逐位相同** ⇒ 生产窗口内源强低于钳位，§22 家族任何「抬 cap」的解释都作废（3D 侧 F05 的 ~500× 钳位是另一码事，#22 未决） | §22.3 |
| `ax688_long_strictzh_drho_ent_ofcal` | = `_drho` **唯一差 = 伴生焓项 ON**（`pyroMassSourceEnthalpy`，§27 推导：质量源进连续方程时按 `dT = T_s·drho/ρ` 在 TF 通道补记出生焓，镜像 OF `EEqn.H:22` + `volPyrolysis.C:1419` 之和 = `Cp·T_s·ṁ`），600 k 步跑满；伴生 OFF 腿（`_drho`）经 23/23 序列**逐位**核验等于伴生项存在前的归档腿（§27.4） | §27.5 四判据：**④ PASS**（OFF 逐位不变 ⇒ 源码级构造保护）；**① PASS（爆发放电分辨率）**——booked 源焓 19.135 W 对包络面净焓外流增量 19.953 W（1.04×）、43.857 W 对 40.327 W（0.92×），连续闭合 1.023/0.982 ⇒ 「`Cp·T_g·ṁ` 那一半由保守对流 `T·div(u)` 付掉」的前提在产气峰内成立（粗窗读数 1.400/0.052/0.004 W 是端点帧平均伪影，见 `enthalpy_ledger_burst15s.txt` 头注）；**② FAIL 但不判别**——ΔTs(B−A) +25.9/+110.7/+103.5/+12.2/−13.1 K，两相指纹比 ≈1.0–1.26，整条轨迹已前移 ~130 s 故不可归因；**③ 混合**：char/m0 0.37×→**0.75× OF**（回归 control 的 0.87×）但 te 0.97×→**0.68×**（越过 control 的欠时），TS_center 791.7 K@300 s > 688 K 炉温、Δ(表−心) −93.2 K。**残余缺陷 = `drho → div(u)` 的密度口径**（`rho_cfg = 1` 不可压 vs OF 孔隙气 ~0.5 kg/m³）：`absu|max` 0.016→**0.216 LU**（13×）、Darcy 中位比 0.36→0.024 ⇒ 与 #22 同源。**在密度口径落地前，本腿不得对外声称「比 control 更接近 OF」** | §27、`strictzh_drho_family_audit/enthalpy_ledger_*.txt` |
| `strictzh_drho_family_audit/` | 跨腿审计证据（非采样腿） | `leg_bitwise_diff.txt` = `ax_leg_bitwise_diff.py` 三条配对判据；`gas_export_budget.txt` = `ax_gas_export_budget.py` 气相排出账（real/claim）；
`overdrive_audit.txt` = §26 的 `ax_source_overdrive_audit.py` 全量输出（连续闭合 0.736/1.027/1.074、Darcy 倍率 0.079–0.132、焓账 4.942/6.158/3.025 W vs 预测 6.656/5.818/2.789 W、两相指纹比 1.087/1.028/1.011）；`enthalpy_ledger_coarse600s.txt` = §27.5 ①② 的 control(A) vs `_ent`(B) 焓账（30/150/300/420/600 s 粗窗；**面通量列是端点帧平均，只可作 B−A 差值**）；`enthalpy_ledger_burst15s.txt` = §27.6 判据① 的爆发放电分辨率重读（180→210→240 s，PASS 的那份读数；日志在 240→255 s 因 control 腿缺 255000 步帧而截断）；`a19_recheck_parity_100s.txt` = §28.2 A19 合并树上两条归档 strict 腿的 100 s 短窗逐位复验（23/23 序列 bit-identical ×2，exit=0）；`pin_probe_off_vs_default_t20s/` = §28.3 决策支持探针（`thick_particle_ax_dt5e4` 显式钉 OFF vs 纯吃新默认，t=20 s/40 k 步；`off/`、`on/` 各 7 条采样序列 + `readout.txt` + 两份探针 yaml 快照）⇒ conv +0.0043 pp（相对 +0.88 %）、TS_c +0.35 K，化学启动前逐位相同；**§28.4 裁决 = 四夹具钉 OFF 保归档**，`pinned/`（钉后配置就地重跑）+ `pin_parity_readout.txt` = 承重复验（pinned vs off **7/7 bit-identical**、pinned vs on **7/7 DRIFTED**，worst rel `char` 1.254e-02 / TF_c 1.641e-03）；`merge_parity_100s.txt` = §30 的 gitee/develop `ce5ea4ee`→`b8ed0a6d` 合并复验（同 §28.2 尺子；两条 strict 腿 **23/23 DRIFTED**、`_drho` 腿 `wood_S` 仍逐位，量级 ulp：最大绝对温差 1.3e-03 K、库存差 5e-15 kg ⇒ 归因 `ab_step_fluid` 语句序列（develop `cf6de46a` 的 `solid>=1` 门控在本夹具不可达），**非行为变化**） | §22、§26、§27、§28、§30 |
| `ax688_long_cleanout` | §29.6 的 **§17.3 出流验收腿**：cleangas 口径 + wrap 回绕修复 + `scalarOutflowIncomingOnly: true`，600 s 跑满零异常（代码树 develop @ 29e11cd1） | 出流账三层修复全部兑现：tar 库存 @600 s 0.775→**0.0003×m0**、G/P 0.987→**0.0004**、实排 E_real/m0 0.010→**0.777**、real/claim 0.0003→**0.916** ⇒ `*_outlet_flux` 采样自此可信；主失重判据不动（te **372.6 s = 1.01× of3d**、Y_solid 四档 1.00…1.15×、TS_c@600 716.8 K）；**char/m0 0.203→0.193 = 0.84× of3d** ⇒ 本目录的 char 基线自本腿起 = **0.193**，此后 derivedK/solidK/β 修复腿一律对它读；遗留 ΔT(表−心) −25.6 K vs OF −13.6 K | §29.6、§29.7 |
| `ax688_long_cleanout_derivedK` | = 上一条 **唯一物理差 = 固相 `thermalDiff: constant 1.807e-7` → `derived + derivedK: solidFraction`**（§29.2 的 OF composedK 离散形式），600 s 跑满零异常（代码树 `feat/ax-drho-mass-source @b8ed0a6d`） | §29.8 结案：**两条预注册判据都落在「中性」，且这个中性是推导要求的**——`porosityEvolution` 下 `solid/solid0 ≡ rhos/rhos0` 精确 ⇒ `α = k0/(cp·rhos0)` 恒等于 t=0 值，两腿只差每步一次乘除的浮点路径。读数逐条对齐基线（te **372.6 s = 1.01× of3d**、char/m0 **0.1931**、b/X_M3 0.3266/0.9098、ΔT_equiv +11.84/+7.51 K、TS_c@600 716.8 K、Δ(表−心) −25.6 K、α_best(t≤150) **2.123e-07** 四位不变、t≤600 1.984e-07 一字不动）⇒ **§29.2 的「固相 α 口径」解释被排除**，中半径 +7.5 K 残差留在气侧/边界换热。**口径迁移代价 = 0**（今后 solidK/β/密度腿任选其一作对照），但要**表达** composedK 语义必须写 `derived+solidFraction`——`constant` 只是靠 `porosityEvolution` 的巧合同值。⚠️ **§18.b 的「+37.5→+20.2 K」基线是气侧修复前那一代**（cleanout 中半径 Δ 峰值只 +4.3 K、无过冲可砍），不可与本腿的「中性」并列为矛盾。目录内 `same_tree_100s_decomposition.txt` = 同树三支 100 s 复本对，把代码树地板与口径效应分开：**(a) 地板 = 23/23 bit-identical**（legacy 不经 `ab_step_fluid` ⇒ §30 的 ulp 地板只属 strict 路径）、**(b) 口径效应 = 23/23 DRIFTED 但 ulp 级**（温度最坏 abs 1.492e-02 K、存量 2.794e-09；成长谱首帧 = 0、探针中位数 1.15–1.20、表面探针差在收缩）⇒ 600 s 那次 DRIFTED 全归旋钮自己的浮点路径。另 `alpha_inversion_both_windows.txt` = 两窗口×两口径反演全文 | §29.7、§29.8 |

**⚠️ 口径碰撞警告（，§22.0 跑前发现；入库时二次确认）**：
`configs/ax688_long_strictzh.yaml` 这个**文件名**在两个提交上指两套物理——
`6e460e84`（§19 归档的 `ax688_long_strictzh`，analyticSphere 口径：α_g 1e-4、
α_s 2.17e-7、cp_s 1500 ⇒ TS_c@600 **682.0 K**、te 257.1 s）与
`781f6d5c`（本家族 control，OF 输运口径 ⇒ TS_c@600 **709.1 K**、te 359.1 s）。
两族早期加热速率差约 2 倍（t=90 s 中心固温 450.50 K 对 354.70 K，−95.8 K），
认错基线会把「control 慢一倍」读成回归。后果两条：
①本家族四条腿用 `_ofcal` 后缀目录，**不覆盖** §19 那份数据集；
②**树内配置已不再能复现 §19 的归档腿**——引用 §18/§19 的 strictzh/offullzh 数字时
必须注明其口径来自 `6e460e84`（或从 §19 腿目录的 CSV 读数）。

§18.b 结案（450 s 双腿 `ax688_long_derivedk` / `ax688_long_solidK` 已于
跑满并归档进上表与本目录；采样 CSV 副本 23 个/腿 + 五份判据读数
`bench_vs_OF.txt` / `step_yields.txt` / `alpha_inversion.txt` /
`char_vs_OF_conversion.txt` / `char_branch_diag.txt`）。**结论三条**：
①**候选①（固相单一 k 折中）排除**——把固相导热从合并值改成 OF 分组值
（`solidK` wood 0.2046 / inter·char 0.0936）只让一次分支比
b 从 0.3167 走到 **0.3207 = 0.9060× ofax 0.3540**，即缺口 −10.5 % 只补掉
**~13 %**；b 的机理不在固相 k 手上。
②**char 缺口在 §18.a 乘法分解下分成两半**（t=450 s，γ≡0.65）：
derivedk `char/m0 0.1541 = 0.65 × 0.3167 × 0.7487`，对 ofax 0.2205
= 0.65 × 0.3540 × 0.9581 ⇒ **b −10.5 % 与 X_M3（到 t=450 s 的转化进度）
−21.9 % 同号叠加**；步 1 化学计量 y1 0.2990/0.2995 对 ofax 0.2948 = **+1.4 %
（正确，不在嫌疑名单上）**。
③**`solidK` 是剖面/时间判据的单旋钮改进、代价是转化推迟**：Δ(表−心)@420 s
从 **−24.2 K（倒挂）→ +24.7 K**（符号转正，幅度仍只有 ofax +51.9 K 的一半）、
心过热 +80.4→+26.4 K、te 0.90×→**0.94×**、α_best(t≤150) **2.123e-7 两腿一字
不动**；而末帧 inter 0.07957→0.13126、X_M3 0.7487→0.5906、wood≤1 %
380.2→406.6 s。⇒ **late-time 中心过热的倒挂与 b 缺口是两条独立线**：前者对
固相导热敏感（属热输运口径），后者不敏感（属化学/动力学口径）。
**外推 char 平台在 450 s 窗口上不可用**：solidK 的 `step_yields` 外推给
0.24299（越过 ofax 0.23009），因为它取了早窗 y2=0.9132（t≥345 s 仅 22 帧、
inter 尚有 0.131 未转化）⇒ 平台判据必须等 1200 s 腿。

1200 s 平台判据版本 `ax688_long1200_derivedk` / `ax688_long1200_solidK`
**已跑满 1.2M 步并归档**（，本树 @`052f274c`；结案 = 报告 **§21**，
两行读数见下表）。**要点三条**：①**平台已锁**（char 末 300 s 增量 +0.355 % /
+0.337 %，判据线 1 %；余 inter 0.00053 / 0.00067×m0）⇒ §15.d 的「窗口 vs 终值」
判为**终值缺口** −11.0 % / −9.9 %（char/m0 0.20467 / 0.20718 对 ofax 0.23009）；
②**缺口 100 % 在 b**（`X_M3 = char/(γ·b)` = 0.9983 / 0.9979，余量 <0.3 %）
⇒ 同批**撤回 §15.d 的 y2 归因**（三腿 y2 0.72/0.73/0.74 与 ofax 0.8090 **都大于**
γ=0.65 ⇒ 该斜率含仍在烧的 wood，不是产率读数）；③**b 对传输旋钮近中性**
（0.3168 / 0.3199 / 基线 0.3234，最好腿只吃掉缺口 ~21 %）而 **te 高度敏感**
（0.90× / 0.94× / 基线 0.98×）⇒ **候选①（固相单一 k 折中）在平台层面正式排除**，
且倒挂根因改判为 `thermalDiff: derived` 本身（derivedk 420 s 心 +85.5 K、
Δ(表−心) −24.2 K 倒挂；solidK 拉回 +31.4 K / +24.7 K；基线 +4.9 K / +48.8 K
唯一与 OF 同号）⇒ **#11 判定 = 气相默认口径不切 derived**。
§3.a 的预注册通过线 ①`b≥0.336` 与 ②`char≥0.220` 在两条非-Ea 腿上**双双不通过**
（①实测 0.3167/0.3211，②幅度不达标），裁决权交给在跑的 `ax688_long1200_ofEa`。
**同日新增第三条在跑腿（不要丢）**：`ax688_long1200_ofEa` —— = `ax688_long1200_derivedk`
唯一物理差 = 三个 `Ea` 照搬 OF 字典的 `Ea/R`（2 位有效数字）× R = 8.314441
⇒ 147997.0 / 116402.2 / 157974.4；动机与**预注册通过线**见报告 **§3.a**
（b −10.5 % 与 char 平台 −9 % 的主体可由 OF 侧字典舍入解释：688 K 处
k2 低 9.9 %、k3 低 41.1 %）。产出 `sampling_ax688_long1200_ofEa` /
`vtk_ax688_long1200_ofEa`，日志 `_tmp/rerun_1200_ofEa.log`（ 07:43 启动）。
四腿 = `python -m cli -c configs/<leg>.yaml`（产出 `sampling_<leg>` / `vtk_<leg>`，
日志 `_tmp/rerun_{derivedk,solidK}.log`、`_tmp/rerun_1200_{derivedk,solidK}.log`；
启动即打印 §11.a 的 DERIVED-α 无子步覆盖警告，属预期）；判据读法 =
`bench_lbm_vs_of_macro_tga.py sampling_<leg> --level 688` + `ax_step_yields.py`
+ `ax_ts_alpha_inversion.py` + `ax_char_vs_conversion.py`（⚠ 该工具只认
`--lbm/--of` 具名参数，位置参数会被静默忽略并产出 0 字节文件），
**§18.a 的一次分支比 + 三点温度历史** = `ax_char_branch_diag.py <腿目录> [of3d|ofax]`
（该工具原在 `_tmp/`、随旧工作树一起丢失， 重建入库；在 oftransport
归档腿上复现 §18.a 两张表逐位一致）。所有后处理在 Windows 原生下需
`PYTHONIOENCODING=utf-8` + `-X utf8`（报表含 U+2212 减号，gbk 直接崩）。

### 附：§19 复验腿预登记（ 合并后补，跑前写死）

**⚠️ 这两条腿 09-23 22:5x 被丢过两次**：第一次 sampling 目录被清理，第二次随
`feat/ax-directed-z-bc` 的 `d170a574`（被 `revert/ax-directed-z-bc` 撤销、不在任何
存活分支上）连同配置与归档一起消失。当时 §15.c 记的「预计明晨 06:00 前完成」因此
从未兑现。**本轮腿已在 `feat/of-macro-tga-ax-bench @052f274c` 重启（09-24 03:4x 启动，
1.2M 步）**，产出落在 `sampling_ax688_long{1200_,}{derivedk,solidK}`，**跑满后必须**
填 §18.b 的通过线并把 CSV + 判据副本归档进本目录（工具 =
`scripts/experiments/ax_char_branch_diag.py <腿目录> [of3d|ofax]`）。

**预登记的通过线**（§18.b）：候选① = 「把 α_s 抬到全颗粒、k_eff 降回 0.341 折中」
能把一次分支比从 b ≈ 0.312…0.324 推向 **ofax 的 0.3541**（缺口 +9…+13 %）。
**判据只写在 b 上**：char/m0 单独变高不构成通过——§18.a 的分解 `char/m0 = γ·b·X_M3`
说明调度（X_M3）与化学（b）是两个可分离因子，混在一个数里会给出假阳性。

**中途实况（ 快照，四腿都在跑）**：固相化学链路在本树**没有失效**——
`5b5e9049` 记录的 3D 复验失败（wood 消耗 ~500× 偏慢、char 恰零）**不适用于这四条
ax 腿**，不必为它们另开化学 A/B 专项。各腿归一化到 m0 的实时库存：

| 腿 | 窗口进度 | wood/m0 | inter/m0 | char/m0 | tar/m0 | syngas/m0 |
|---|---|---|---|---|---|---|
| `ax688_long_derivedk` | 300 / 450 s | 0.2443 | 0.2242 | 0.0159 | 0.5074 | 0.0085 |
| `ax688_long_solidK` | 300 / 450 s | 0.2800 | 0.2170 | 0.0147 | 0.4807 | 0.0079 |
| `ax688_long1200_derivedk` | 295 / 1200 s | 0.2714 | 0.2189 | 0.0141 | 0.4883 | 0.0076 |
| `ax688_long1200_solidK` | 295 / 1200 s | 0.3049 | 0.2118 | 0.0132 | 0.4633 | 0.0071 |

三点读法：①**四条全部点火并按 OF 时间尺度耗木**（300 s 时 wood 只剩 24…30 %，
char 已离开 0 并单调上升），所以 §18.b 的候选①（固相单一 k 折中）是可判的；
②**派生 α 腿比对照腿快**（同窗 wood 0.2443 对 0.2800；叠 solidK 再慢一档
0.3049），方向与 §18.b 预期一致，但幅度要等窗口跑满再用
`ax_char_branch_diag.py` 的乘法分解判；③**口径警告**：本批跑在
`feat/of-macro-tga-ax-bench @3b483dbd`，**不含** `bbf40e6e` 起并入 develop 的定向
z 面 Zou-He 入口修复（入口流量 78.1 %→99.5 %）⇒ 四腿与同为 legacy 的归档腿
（`ax688_long_oftransport` / `_long1200_oftransport`）同码可比，但与 strict 两腿
（`_long_strictzh` / `_long_offullzh`）之间差一个流格式 + BC 口径，判据对照时
不要跨这两组混列。
但**归因方向已由 §14.d 钉住**：strict + Zou-He 单旋钮 A/B 的 α_best 4.784e-7 与
legacy 基线 4 位不变、入口 0.01→0.02 LU（入流量 ×2）也只动 +2.3 %（落在拟合自身
误差带内）⇒ 入口流量口径对化学/热判据是**二阶**的，legacy 组共有的 ~22 % 入口
缺口不会污染本轮 derivedk/solidK 的一次分支比对比。
**快照失效说明（ 07:5x）**：上表 450 s 双腿已跑满并归档，判据见本节末
「§18.b 结案」= **候选① 排除**（b 只 +1.3 %，距通过线 +9…+13 % 差 ~8×）。剩余在跑
= `ax688_long1200_derivedk` / `_solidK`（≈872k/1.2M 步，ETA ≈1.4 h）与
`ax688_long1200_ofEa`（07:43 启动，§3.a 预登记的单变量 Ea 腿）。
**（历史记载：第一次产出全丢，原因如下；450 s 双腿已在本树重跑并归档，见上节结案，
1200 s 双腿亦已跑满归档 = 报告 §21）** 配置已入库
（`configs/ax688_long{,1200}_{derivedk,solidK}.yaml`）：
这两条 00:25 跑在 `feat/ax-scalar-mode-simplify` 工作树里，该工作树已被移除，而
`gitee/feat/ax-scalar-mode-simplify` 尖端仍是合并 develop 的 `6e21b347`（无 sampling
提交）——磁盘上任何位置都没有 `sampling_ax688_long_derivedk*` / `_solidK*` 目录（已
核查 4 个工作树 + 主树）。1200 s 平台判据腿 `ax688_long1200_oftransport` 已于 03:36 跑满 1.2M 步并归档进上表与本目录（§15.d 结案）。
两条 strict 长腿（`ax688_long_strictzh` /
`ax688_long_offullzh`）已跑满 600 s 并归档进上表与本目录，采样 CSV 副本在各自腿目录；
产出目录一律落在 `sampling_<leg>` 与 `vtk_<leg>` 下。

### 附：`face_net_export_legacy_vs_strict/`（净出流判别证据，VTK + 采样器只读）

由 `scripts/experiments/ax_face_net_export.py` 与 `ax_qz_growth_location.py` 生成
（复现命令在每个文件头部；口径 = 报告 §13.a/§13.b，`flux = Σ_i c_i (n̂·u_z) 2π r_i dx`）：

| 文件 | 内容 |
|---|---|
| `frames.txt` | 逐时刻两面物种净出流（legacy / strict+ZH / strict+ZH+OF 入口 / cleangas 清洁入口），含 mirror gap 与闭账行 |
| `qz_flatness_600s.txt` | 600 s 腿沿程体积流量增益三分段：strict+ZH 21 帧 0.9969–0.9972 平坦（block_dQ ≡ 0），legacy 同腿 1.1054→1.3034→0.8853 随化学摆动 ⇒ §16 机理在生产窗口上复现 |
| `inlet_mirror_signature.txt` | 逐列证明 strict+ZH 两轴向面的物种列**逐格等于**邻列（mirror gap 精确 0）、tar 环加权沿程平坦（83.4→76.6）、进口带入 = 出口带出的 96.7 % ⇒ 回流与流格式正交 |
| `export_integral.txt` | **出流账结案**（§19.7）：四腿采样器 `cumulative` 累计出流 = 3 752…9 248 % m0，而固相全转化最多给 1 m0；同 c 数组、同环权重的域内积分 `M_arr(t)` 与面 NET 差 ~1e3 且**符号相反**（NET +1.85e-5 kg/s vs dM_arr/dt +1.9e-8）⇒ 宏观面通量不是净出流，#18 的验收必须改用库存预算 |


### 附：`qz_growth_legacy_vs_strict/`（VTK 只读判别证据，非采样腿）

§16 的结案材料，由 `scripts/experiments/ax_qz_growth_location.py` 生成（复现命令在每个
文件头部；Q = 环积分**质量**通量 [kg/s]，ρ≈1.00 时与体积通量差 <0.1 %）：

| 文件 | 内容 |
|---|---|
| `legacy_dtr2p5e4_series.txt` | 逐帧三段（上游/阻塞段内/下游）通量增益 + 与 `−dm_wood/dt` 的叠加：t=10/20 s **零产气**而阻塞段已 **+10.97 %** 且剖面逐位不动；150 s 到 +75.94 %；表观 vs 本征通量 +0.1118 / +0.1097（口径不是原因） |
| `cold_flow_four_legs.txt` | 四条腿的逐列剖面 + `dQ` 对 `S = Σ_i 2π dx² ρ u_r` 的回归：legacy 两点 **0.9877·S（R² 0.9995）** / **0.9806·S（R² 0.9992）**，strict+ZH 对照 **0.0003 / 0.0004**（Q_out/Q_in 平直 0.9971）⇒ 造流是 legacy r-ratio 链重标，不是算例物理；两 DT 增益差 1.46× ⇒ 它也不具时间尺度不变性 |

**`ax688_diag_surf_finedt2` 作废不入库**：DT=2.5e-4 而入口文本未动（=20 mm/s 物理入流、
β_lu 减半），step≈900（t≈0.2 s）ρ→6.7e10 炸掉；证据只在 `_tmp/diag_finedt2.log`。

### provenance 警告：`ofgasderived` 腿跑的不是它声明的 κ

本目录所有腿在跑之前，`LBM_ax` 的 `ScalarField` 属性桥 `_MODEL_ATTRS` 缺 `"cond"`
键：`_shared_io.set_fluid_conductivity` 写 `TF.cond`，而桥只映射 `"conductivity"`
（那是 2D/3D 里的**方法名**，从不会被赋值）⇒ 常数导热率在 ax 上**静默丢失**，
`TF_conductivity` 停在构造默认 0.0258 W/mK。

因此 `ax688_diag_surf_ofgasderived`（配置 κ=0.044 + `thermalDiff: type: derived`）
实际执行的是 **κ=0.0258 ⇒ α_g = κ/(cp·ρ) = 2.58e-5**，介于 ofgaseps（1.76e-5）与
ofgas（4.4e-5）之间——它的 α_eff=2.377e-7 正落在两者（2.324/2.543e-7）之间，
自洽。桥已修复（`_core.py::_MODEL_ATTRS` 加 `"cond"`），该腿若要按声明口径读数须重跑；
其余腿全部 `thermalDiff: type: constant`（κ 不参与），**不受此缺陷影响**，
仓库内也没有别的 ax 配置用 derived 流体扩散率。修复与两个回归见
`tests/axisym/test_ax_fluid_diffusivity_parity.py`。

## 复算本目录里的每个数字

```bash
# 1) α_eff 反演（把 r=12.2 mm 探针当 Dirichlet 边界，纯球坐标导热，单 α 拟合心/中场）
python scripts/experiments/ax_ts_alpha_inversion.py --tmax 150 <sampling_目录...>
python scripts/experiments/ax_ts_alpha_inversion.py --selfcheck     # 仪器恢复自检（±1 %）

# 2) 中截面径向剖面读数（dT = Ts(r=12.2 mm) − Ts(轴心)，与 OF 探针同位）
python scripts/experiments/ax_diag_profile_readout.py <sampling_目录>

# 3) 同判据对标主表（te / Y_solid 各档 / char 终值；只与 OF 锚点同列比较）
python scripts/experiments/bench_lbm_vs_of_macro_tga.py <sampling_目录> --level 688

# 4) 两步化学计量的「每步产率」+ 外推 char 平台（判 char 缺口 = 截断 or 调度）
python scripts/experiments/ax_step_yields.py <sampling_目录...>

# 5) char/m0 随转化率 X 的曲线（LBM 腿 vs OF mass_yields.csv，逐 X 给 Δ）
python scripts/experiments/ax_char_vs_conversion.py --lbm <sampling_目录> \
    --of data/reference/park_macro_tga/688K/of3d/mass_yields.csv

# 6) 开口面通量账（Q/Q_nom、开截面水平性、轴线发育比、ρ 读数）——吃 VTK 帧不是采样
python scripts/experiments/ax_inlet_flux_ledger.py --u-in 0.01 [--dt 2.5e-4] <vtk_目录>
```

**不要在本目录的腿上跑 `scripts/audit_ax_cases.py`**：`sampling:` 段不受
`outputControl` 钳制，历史上 audit 一条腿名与归档目录相同的配置会**覆写已验收的
采样 CSV**（`clear: true` 还先清空）。该缺陷已修（audit 把 sampling 重定向到
`_tmp/audit_scratch/`，实测归档 23 个 CSV md5 全 OK），但审计产出的场读数本身
不可入本表——它只跑 ≤2000 步窗口。

## 读数纪律（避免口径错配，报告里踩过）

1. **温度判据不看 OF 的中心峰值**（948/994 K = 刚性化学过冲，§4），看 550 s 后的
   渐近值（of3d 702.4 K）与 ΔT(表−心)。
2. te 一律 **wood≤10 %·m0**；论文「首个 Y_char=1」的 591 s 是图读数，与本判据口径
   错配，不可同列。
3. char 缺口先换算「char1 全转化」的渐近收率再比较（§2）。
4. `long_offull` 腿的 tmax 读数会被钳回 702.9 K 而 ρ 已炸三个量级 ⇒ 健康检查必须
   **ρ/vmax/tmax 一起看**（§8）。
5. **legacy 腿的任何「沿程通量增益」先要减掉 §16 的冷流本底**：零产气时阻塞段内已
   +10.97 %（DT=2.5e-4）/ +16.05 %（DT=5e-4），且该增益随 DT 变 1.46× ⇒ 不是物理量。
   跨格式比较 `Q_out/Q_in`、轴线发育比、尾流回流时，legacy 侧只能当「已知会造流」的
   定性腿；定量对标一律走 strict（§14、§16）。
6. **DT=1e-3 是本目录的默认时步，而它在 α_best/ΔT 上不是收敛点**（§10.b：
   1e-3→5e-4 掉 37.7 %，5e-4→2.5e-4 只动 +2.3 %）⇒ 引用 ΔT 或 α_best 做物理归因前
   先核对腿的 DT；只有 `dtr5e4`/`dtr2p5e4` 两点可当「DT 已收敛」读。
7. **「逐位」这个措辞必须绑定 commit（§30 之后生效）**：本目录里声明 bit-identical 的核验
   （§22.3 cap50、§27.4 伴生 OFF、§28.2 A19 复验、§28.4 钉位复验）各自的基线是**当时那棵码树**。
   `b8ed0a6d`（并入 develop `ce5ea4ee`，`cf6de46a` 给 `ab_step_fluid` 加了 `solid>=1` 门控）之后
   重跑 strict 腿，会得到同一条轨迹的 **ulp 抖动版本**（23/23 DRIFTED、最大绝对温差 1.3e-03 K、
   库存差 5e-15 kg；本夹具 `solid ≤ 0.6` ⇒ 新分支不可达，属语句序列 / LLVM fp-contraction）
   ⇒ 需要**逐位**时从 `b8ed0a6d^1` 或 `git archive` 隔离树跑；只要物理读数则在当前树即可。
   **该地板只属 strict 路径**：`cf6de46a` 改的是 `ab_step_fluid`，而 cleanout/park 宏 TGA
   家族跑 **legacy** 体积格式、不经该内核 ⇒ §29.8 的同树探针实测
   `constant` 复本（tree `b8ed0a6d`）vs 归档 cleanout（tree `develop@29e11cd1`）
   = **23/23 bit-identical**，即本目录的 legacy 腿仍在各自 commit 上逐位可复现。
8. **DRIFTED ≠ 有效应：两件事必须分开量（§29.8 的标准处置）**。一条腿对归档基线红，
   可能来自**代码树地板**（语句序列 / LLVM fp-contraction）也可能来自**旋钮本身**。
   处方 = 同树同窗口的**三支 100 s 复本**（母腿配置逐字照抄、只改 `endTime`）：
   (a)「同口径复本 vs 归档」= 地板，(b)「新口径复本 vs 同口径复本」= 旋钮效应。
   再看 `scripts/experiments/ax_leg_drift_profile.py` 的成长谱：**首帧 = 0 + 量级 ulp +
   表面探针差在收缩** = 舍入再分配（随化学点火而生、物理未变）；
   **首帧即非零、成长中位数 ≈ 1.00** = 分支结构换了（旧结论不可与新腿逐位对比）。
   §29.8 的 cleanout/derivedK 分解即此流程的第一个实例：地板 = 0、
   旋钮效应 ≤1.49e-02 K（100 s）/ ≤4.56e-02 K（600 s）⇒ 判据级中性。

## 重锚定告示：`drho_cap` 已随 feat/ax-remove-drho-cap 移除

`basic.pyroMassSourceCap`（±对称钳位，历史 1e-4 kg/m³/步）已从代码整体删除
（§20.1 实测它只放行烧失质量的 ~3.7 % 给流场，属隐藏节流；`set_drho_cap` 与
config 键一并退役，键现在被 loader 命名拒绝）。后果：

- 本目录 `ax688_long_strictzh_drho*` 家族（含 `_cap50`/`_ent`）与任何依赖
  cap=1e-4 默认的 strict 腿**不再逐位可复现**——归档 CSV 是它们的最终数字，
  configs 里对应配置已摘键并加出处注释。
- 无钳位后的 688 K 基线（strict + 源全额 + 焓伴生 ON）锚点读数见
  `_tmp/axgrid/REPORT.md`（cap 1e-4 基线 te50≈304 s / char 0.203 →
  无钳位 ≈233 s / 0.173；OF 310.7 / 0.230）——时刻类判据对「源是否全额」
  高度敏感，跨该边界引用本目录数字时必须注明腿跑在哪个 cap 语义上。
