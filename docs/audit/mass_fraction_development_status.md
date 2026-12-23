# 组成梯度扩散开发交接状态

## 本轮：porous 3D fixedValue 面闭合——移植 2D 的 porous_R/porous_u 派发（，feat/3d-mass-fraction-diffusion，基 43fc172e）

上一棒清单第 1 条（判据已就绪）执行完毕：**3D porous 形式的 fixedValue 面从「静默 39 % 容量错」改为按自身容量尺度 R=eps·rho_g 交付声明组成**。

### 改动面（四处，全为 `ti.static` 分派/Python 门，concentration 与 plain 轨迹零语句变化）

1. `LBM3D/_boundary.py::_apply_mass_fraction_boundary` 的 fixedValue 分支按形式分派（2D 同构）：porous 传 `porous_R/porous_u`，plain 传 `rho/v`；**inlet 来向槽分支**同构分派（porous 在 `porous_R·Y`、`porous_u` 上取平衡态；无中间局部变量，按 AGENTS static-if 赋值陷阱每支自写表达式）。
2. `LBM3D/_core.py::_refresh_species_mode_flags`：`_species_fixed_face_reconstruction` 扩到 porous（带 `ready` 合取——三条 init 路径都会 auto-build porous 场，步时恒真，纯防御）。
3. `LBM3D/_core.py::_species_fixed_face_present`：compiled-form 门从 `!= "mass_fraction"` 改为「mass_fraction 或 (porous 且 ready)」，仍读 **compiled** 形式（属性说谎防护保持）。
4. `LBM3D/_scalarField.py::boundary_condition_scalar`：步内 NEE 盖章豁免从仅 plain 扩到两种 mass_fraction 形式（2D 同款）——**不豁免则步尾盖章（在宏量之后）会用 rho 口径覆盖步中的 porous_R 口径重建**，这是移植生效的必要条件而非顺手项。

### 实测（逐项标道次，串行 CPU）

- **验收腿转正**（slow 道，`-m "slow or not slow"`）：`test_porous_3d_fixed_value_face_delivers_the_declared_composition` 自 xfail 转正，读数 **面 Y=0.5（声明值）/ Σg=0.36000002=R·Y / 闭合 2.07e-8 / flags=0**（修前：Σg=0.5000=rho·Y、比值 1.3889=rho/R 精确、闭合 3.889e-1、软对比静默）。模块全量 **13 passed / 0 failed / 0 xfailed**（10:15；前读 12 passed / 1 xfailed）。
- **探针三跑**（`lbm3d_porous_face_closure_probe.py` 五腿，判据不改口只追加）：⚠ 第一、二次「post-port」跑其实是**仪器假读数**——裸脚本从工作树运行时 `import LBM` 走 venv 的 editable 安装解析到**主 checkout 的 src**（不含本移植），输出的是旧树行为（sum_g=0.5000/3.889e-1 逐字复现）；它沉默地通过了是因为探针没打树标记。**仪器门（已加）**：探针 main 现在像位级 A/B 工具一样先打 `LBM.__file__`；**规矩：工作树里跑任何判决台必须显式 `PYTHONPATH=<worktree>/src`，或核对它打的树标记**。顺带核查：本轮 tube300 温度梯尺的 `_tmp_probe_level.py` 同样解析到主 checkout src——`git diff 0d74370c 0c8b517b -- src/LBM/LBM_ax` 证实两树步进物理**注释级相同**（差异仅载荷期化学 T 域守卫一处 + `common/_ibm.py`，梯尺腿不消费），读数对 develop 语义有效，无需重跑。
- **探针正确树读数（PYTHONPATH=工作树 src，三跑）**：porous3d_sharp **closure 3.104e-8、flags=0、40 步无异常**（修前 step 4 即崩）；porous3d_soft **closure 2.070e-8、flags=0**；**3D plain 与 porous 的 interior_Y 演化逐位一致**（sharp 0.219501 / soft 0.359751，两形式各自容量尺度上同一条 Y 场 PDE 的交叉印证）；porous2d 两腿与二跑逐字相同（soft 1.035e-8 净、sharp step 3 仍崩）。**「锐对比正性两格式共有」的登记被证伪**：3D 的那份症状是容量错标的伴生（1.3889× 过标振幅喂进碰撞），修后即净；2D 的 sharp fail-stop 是它自己的独立缺陷（其容量口径本来就对），登记收窄为 2D-only（先决条件不变：碰撞层 flags=32 留 last-bad 槽号/位置）。plain3d 控制腿逐字不变。
- **位级 A/B 三腿双树**（基线 `git archive 43fc172e`，每腿一进程，活性自检全过）：`conc_chem`（6 场）、`mf_closed`（12 场）、`mf_fixedface`（12 场，重建核真跑的那条腿）——**全部 SHA256 逐位相同**。`ti.static` 形式分派对 plain 是死代码由实测证实而非推断。
- **配置面（无 JIT）**：`tests/core/test_species_diffusion_config.py` 与 `tests/core/test_config_validator.py` 复跑全绿（见提交前道次汇总）。

### 契约面（不变与变化）

- **porous 开放出口仍按名字拒绝**——本轮只闭合 fixedValue 面；开放面 zeroGradient 重建分支（反对称 NEE）保持 plain-only（F01 drop 后来向槽无写入者的问题与容量口径正交）。拒绝理由文案从「porous 面走步内 NEE」改为「开放面重建分支只对 plain 武装」（旧文案随本轮失真）。
- **行为变化面**：porous + 非周期面（fixedValue 或 zeroGradient/noSlip 墙）的轨迹改变——此前全仓**零条腿**步进过该组合（两个 porous 模块只测周期面），归档数字零影响；porous 周期腿的步内物种盖章调用在流 NEE 面帮助器里、周期面整段跳过，逐位不变（位级 A/B porous 周期腿亦在同族夹具上验证过门层死代码）。

### 未做 / 登记

- 锐对比正性（1b）：**登记改判为 2D-only**（3D 修容量后锐对比即净，见探针正确树读数）；先决条件仍是碰撞层 flags=32 留 last-bad 槽号/位置。
- TF 侧透明闭合、3D rho vintage、2D 开放通道 flags=32 定位、命名统一批次——顺位不变。


## 本轮：开放出口重建终裁「反对称 NEE」（本格出向槽镜像）+ 冲排验收腿转正（，feat/3d-mass-fraction-diffusion，基 0bfc759d）

用户命题「出口不能用 NEE 吗」的正面回答：**能——错的不是 NEE 本身，是 fneq 的取材**。三个变体谱系：

1. **NEE-邻居 fneq（第一版，废弃）**：`geq(face) + (G_nb[miss] − geq(phi_nb))`——邻居 miss 槽携带**上游组成**，把上游再导入出口列：示踪剂在出口聚集（I/I0=0.735@0.83 停留时间 vs 纯对流 ~0.43，front[-1]=0.62>0.4）。
2. **内部迎风（中间版）**：纯平衡态 `geq(q_miss, capacity, v_face)`——零上游导入、静止精确，但**放弃出口面的纯扩散出流**。
3. **反对称 NEE（终裁）**：`G[miss] = geq(q_m,C,v) + geq(q_o,C,v) − G[q_out]`——fneq 取自**本格自身出向槽的镜像**（标量 fneq 反对称：fneq[−x]=−fneq[+x]）。逐项可验证：静止不动点（均匀场 g_out=w·C → 重建 w·C）；对流 export 精确（dropped−rebuilt = u·C 一阶）；**扩散出流保留**（净通量 = 2·fneq[q_out] = 内部梯度通量 = 外推 ghost 的扩散 BC）且无上游导入。本轮把中间版推进到终裁版。

- **改判**：`_apply_mass_fraction_boundary` 的出口缺失槽重建从「估计容量上的 NEE 外推」改为**内部迎风**（纯平衡态 `equilibrium_cs4(q_miss, capacity, v_face)`，无邻居 fneq 项）。机理：NEE 的 fneq 项把上游组成再导入出口列，示踪剂在出口**聚集**（I/I0=0.735 @0.83 停留时间 vs 纯对流 ~0.43，front[-1]=0.62>0.4）；迎风版 = 零梯度延拓，静止不动点不变（到达 7/8 + 重建 1/8）。**代价（明示）**：出口面的纯扩散出流被放弃——验收夹具 Pe=u·dx/D≈1，契约是对流速率；若未来要扩散出流，正确做法是方向分裂的通量形式而非 fneq 导入。
- **判据改判（上一棒「纯对流 ~0.43」 guesses 作废）**：验收参照是**测试内联的 2D (x,y) 对流-扩散 oracle**，用**运行中按行采样的实测速度**驱动（`v[2:-2,:,: ,0]` 分量索引——第一版采到 z=0 壁行得全零速度，oracle 失真）。机理：4×4 截面只有内部 2×2 行带快流（发展段核行均值 ~0.02），无滑移壁行 ~0，行间混合时标 H²/D=320 步 ≫ 199 步窗口 ⇒ 慢车道合法保留自己的示踪剂——1D/塞流参照系统性低估保持率 ~4×（0.145 vs 实测 0.641），差点把正确的出口再判成缺陷。
- **实测（slow 道）**：反对称 NEE ratio **0.6405 vs oracle 0.5526**（|Δ|=0.088<0.15；与迎风版差 0.0005——本夹具出口柱梯度小，扩散出流贡献可忽略，但两者已同入「外推 ghost」验收族——oracle 出流同步为有限体积外推 ghost 形式）。上一版读数：ratio 0.641 vs oracle 0.548（|Δ|=0.093）+ front[-1]≤0.45 + sum(Y)=1（进口列豁免逐格 g↔S 恒等式——0bfc759d 的特征线盖章在宏量之后，属已登记次序）；`test_mass_fraction_3d` 全模块 **17 passed / 0 xfail**（冷缓存 35:01）；**位级 A/B 双腿九场 SHA256 全等**（`git archive 0bfc759d` 基线 vs upwind 工作树，活性自检过）。
- 夹具教训（写死）：①贯通流夹具的 v 初值播种必须在 `init_kernel` **之后**覆写（否则被平衡态种子冲掉）；②「无贯通流」有两种独立成因——壁摩擦杀初始流（H²/ν≈20 步）与截面快核+慢壁车道（H²/D=320 步混合时标），判据必须按实测行速度建 oracle 而不是按名义进口速度。


## 本轮：WP5 位级门收口 + 开放入口自引用缺陷结案（WP6）+ 冲排判据改判（，feat/3d-mass-fraction-diffusion）

## 本轮：合并树稳定 + porous 面契约收口 + 两条新登记（ 晚，refactor/solver-format-unification）

**交接快照（给下一棒）**：develop 已并入本支（`99cc256f`，32 提交，零文本冲突；一处语义伤害
= `LBM_ax/_io.py` 的 `BC` 导入被误删已结，门 = 全仓 ruff F821 + 合并后腿复跑）。
合并树 wave 2 慢道**全部跑完**（`test_lbm3d_vv_ladder` = 24 passed / 71 分 47 秒）。
本轮新增两条判决：
① **契约收口**——`zeroGradient × flow outlet` 的放宽只对 plain `mass_fraction` 保留，
porous 形式改回按名字拒绝（它的重建核从来没对该形式装载）；
② **新登记（已量级、已分轴）**——porous + fixedValue 面此前全仓零覆盖：3D 把面库存记在流动 rho
而非 R=eps·rho_g 上（闭合差 3.889e-1 = rho/R−1 精确，**软对比下静默不崩**）；2D 口径正确
（1.035e-8）但锐对比第 3 步 flags=32（碰撞瞬态，见下第 3 条）。

### 已交付与实测（逐项标道次）

1. **合并树 wave 2 慢道（串行 CPU，每模块一进程，`-m "slow or not slow"`）**：
   `test_cross_format_alignment` 4 ✓ / `test_lbm3d` 19 ✓ / `test_slbm3d` 10 ✓ /
   `test_lbm2d_nebb_aa` 18 ✓ / `test_lbm2d_bouzidi_aa` 28 ✓ /
   `test_lbm2d_regularized_aa` 5 ✓ / `test_aa_single_buffer_memory` 8 ✓ 2 xfail /
   `test_mrt_chemistry_regression` 4 ✓ / `test_lbm3d_scalar_bc_branches` 12 ✓ /
   `test_ab_bgk_porous_3d` 11 ✓ **1 failed**（本轮收口的那条陈旧腿）/
   `test_porous_darcy_moments` 13 ✓ 1 skip / `test_lbm3d_conservation_gates` 9 ✓ 3 xfail /
   `test_r4_kernel_merge_bitwise` 5 ✓ **1 failed**（`aa_bgk_mixed`，**既有**：
   develop 干净树 `18882bbc` 同读数 1 failed / 5 passed）/
   `test_mrt_full` 首跑进程中途访问违例（本机 Taichi 环境级），原样重跑 **12 ✓ 4 xfail** /
   `test_lbm3d_vv_ladder` **24 ✓**（72 分钟，合并树理论解阶梯全绿）。
   ⚠ 本轮两次自己踩的道次坑（写死）：归因跑忘带 `-m "slow or not slow"` ⇒
   输出「N deselected」= 那条归因**无效**，必须重跑；「未跑」不能当「已绿」。
2. **陈旧腿归因（不需要跑 develop 树，代码 + provenance 双证）**：
   `test_porous_3d_open_zero_gradient_face_rejected` 写于 `22a34ccd`（当时 3D 契约对两种形式
   都严）；放宽来自 `d3dd3a86`（WP5），它加了 porous 的「静止均匀场不动点」接受腿却**没改这条
   拒绝腿** ⇒ 断的是已退役的契约。放宽本身没有实现支撑：
   `_core._species_fixed_face_present` 第 447 行 `compiled_species_diffusion_form !=
   "mass_fraction" → return False`，专用重建核（含出口缺失槽重建）对 porous 形式**从不启动**，
   porous 面继续走步内 NEE（`_scalarField.boundary_condition_scalar`），
   且该设计决定由 `test_ab_bgk_porous_3d.py:122` 的 pin 腿钉住 ⇒ 开放出口下 F01 drop 删掉出向
   种群后来向槽**没有写入者**。那条接受腿过，只是因为静止均匀场下陈旧槽恰好等于重建会给的值。
   修法 = 放宽按形式收窄（`_validate_species_boundary_contract` 现在分 plain/porous 给点名
   消息），拒绝腿改写为 porous×outlet + noSlip×开放面 两条，接受腿改为**同夹具 plain 形式对照**
   （并断言 `_species_fixed_face_reconstruction` 在 plain  armed / porous 未 armed）。
   退役的 120 步 porous 静止腿在 docstring 里写明「为什么它当时过但不构成证据」。
3. **新登记 = porous + fixedValue 面：3D 静默容量口径错，2D 口径对但有对比度上限**
   （判决探针已入库：`scripts/experiments/lbm3d_porous_face_closure_probe.py`，
   五腿 plain3d / porous3d{sharp,soft} / porous2d{sharp,soft}，预注册 P1–P4 + 二跑 P5，
   跑后不改口只追加裁决）：
   - plain 3D 控制腿：面 Y = 0.500000（声明值）、闭合 `|rho·Y−Σg|` = **7.451e-9**、flags 0 ✓ P1。
   - porous 3D：面 `Σg` = **0.5000** 而 `R·Y` = **0.3600** ⇒ 比值 **1.3889 = rho/R**（eps 0.6、
     rho_g 1.2、rho 1.0）精确命中 ⇒ 库存被记在流动 rho 而非 R 上（闭合差 3.889e-1），
     **两种对比度都一样**；软对比 0.3→0.5 跑 40 步 **flags=0 不崩** ⇒ **静默 39 % 容量错**；
     锐对比 0.1→0.5 额外第 **4** 步 flags=32，负种群在**内部角格** sp=A / q=2 / **−4.375e-3 @ (3,0,0)**。P3 成立。
   - porous 2D：面 `Σg` = **0.3600**、闭合 **1.035e-8** ⇒ 容量口径**是对的**
     （`LBM2D/_boundary` 对本形式派发 `porous_R/porous_u`），软对比 40 步 flags=0 ⇒
     **2D 是移植源**；锐对比仍第 **3** 步 flags=32，且 flag 由碰撞内瞬态检查打出
     （`_step_sources.py:288` 读的是碰撞后临时种群，事后 `g_comp`/`G_comp` 读不到负值）。
   - ⚠ **一次自我撤回（写死）**：第一版探针只跑一种对比度就判「P2 被证伪 ⇒ 2D 也不是可用参考实现」。
     **是一条新增 2D 测试腿 XPASS 把它逼回来的**（0.3→0.5 干净）。教训：判「某形式不可用」前先跑
     对比度/幅度轴，单腿读数不足以定性；「容量口径」与「正性上限」是两件事，必须分开量。
   - 立腿：2D **绿腿** `test_porous_2d_fixed_value_face_delivers_the_declared_composition`
     （口径基准 = 3D 移植的靶子）、2D 锐对比 xfail
     `test_porous_2d_fixed_value_face_survives_a_sharp_contrast`、3D 正向契约 xfail
     `test_porous_3d_fixed_value_face_delivers_the_declared_composition`（软对比，钉 3.889e-1）。
     全仓 0 个 config 使用 porous 形式、此前 0 条腿配过 porous fixedValue ⇒ 归档数字零影响。
   - 附带记账：**flags=32 的证据可以不在任何存储场里**（2D 那枚打在碰撞瞬态）——这种 fail-stop
     从外部无法定位，本身是要收的账（碰撞层检查应留一份 last-bad 槽号/位置）。
4. **位级不变性论证（本轮契约改动的性质）**：只动 Python 期契约检查（`_core.py`）与测试，
   内核语句序列零改动 ⇒ concentration / plain mass_fraction 轨迹逐位不变。porous 形式的**核为**
   也没动：开放出口那条组合原先是「被接受 ⇒ 静止均匀场看起来没事、贯通流下无写入者」，
   现在改为加载期点名拒绝；fixedValue 面保持原状（静默口径错），因为它的正确修法是做 2D 移植
   （下一条），不是加拒绝。
5. **提交门里那条长期红腿结案 = 夹具不可达，不是 AB+BGK 回归**（`scripts/validate_physics.py`
   第 3 步非 fatal，长期报 `[FAIL] AB+BGK thermal RMSE=0.5007, monotonic=False`）：
   同脚本同夹具在 `0bfc759d`（A1 改名前）与 develop `18882bbc` 上**逐字相同** ⇒ 与本支无关；
   探针 `scripts/experiments/lbm2d_thermal_slab_floor_probe.py` 给出机理读数：夹具从不设 α ⇒
   `D_lu=3e-05` 落在扩散地板 `0.0042735` 之下 ⇒ ω 钳到 ~1.95，此时 20×20 Dirichlet 板的
   TF 列成**精确 0/1 交替**（alt-mode 幅度 0.160）；声明 `D=0.05` ⇒ **RMSE 0.0000 / 单调 /
   alt 0.0316**；再把气固换热 `exchangeCoef=0` 与 D=0.05 组合 ⇒ 与 A 完全相同 ⇒ 换热不参与，
   驱动量只有「ω 钳位 × Dirichlet 对」；AA+BGK 同钳位只到 0.0449 单调 ⇒ 周期-2 属
   AB 单缓冲 + 过松弛的组合特性（与 AGENTS「2D 标量 ω 钳位保留」同族）。
   门的处置 = **两条腿并报**：历史腿 `thermal` 数值语义一字未动（AB+MRT 伪电流验收
   0.0492/mono 承重在它上面）+ 新腿 `thermal@D0.05`（可达扩散率）。
6. **二次合并 `gitee/develop@e637c620`（对方会话当天新推的 ax 产气源 T 标定 #22 + ofalign 腿）
   并推远端**（合并提交 `4920c275`）。同日第三次同步：对方又把 `4920c275` 并回他们的 develop
   并追加一条腿配置（`7bd071c4` κ(T)/α(T) 腿 + `eed6aee6` 合并）⇒ 本支对 `gitee/develop` 做
   `--ff-only`，现在 HEAD = 本地 develop = `gitee/develop` = `gitee/refactor/solver-format-unification`
   = **`eed6aee6`**，工作树干净。**引用「develop 现已等于本支头」时必须重新核对 ref**——
   这一天里 develop 动了三次，本条读数绑定 `eed6aee6`。
   第三次同步的合并门照跑（改动是单文件新增 yaml）：compileall(src/tests/scripts) 0 错、
   `ruff --select F821` 全仓 clean、无孤立冲突标记、新腿配置
   `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml` 过 `--check-config`
   （EXIT=0，PASSED no errors or warnings）。
   冲突只有一处且是**注释**：两支在同一天各自把 `units` 补进 `_BASIC_KEYS`（同一缺陷、同一代码行、
   两段不同说明）⇒ 取注释并集；`pyroMassSourceTCalib` 是加进同一集合的另一枚键 ⇒ 合并后两键都在
   （逐行核对过）。同批被合并门抓出两处「git 不报冲突但文件已经坏」：
   ① `scripts/experiments/verify_guo_shift_fix.py` + `scripts/theory/direct_balance_check.py`
   自 `0406e244`（legacy 机械迁移）起**语法坏**——`if not comp:` 的函数体被删、只留下 if；两支测的
   都是已删除的 `_visc_compensation` 旋钮，修回 if 体 = 造两条恒等腿 ⇒ 按「随格式退役的仪器」删除
   （唯一引用是 dated 历史表格行 `ax_dev_summary.md:61`，历史记录不改写）；
   ② `scripts/probe/analyze_peak_comparison.py` 的 F821 `pt`（斜率分母在循环末尾才绑定；
   运行时其实可用，但静态门看不见这个推理）⇒ 补 `pt = t0`。
   合并树复验（逐项标道次）：配置面 **115 passed**；对方新门 `test_ax_pyro_mass_tcalib` +
   本支 `test_ax_format_hygiene` 合跑 **34 passed**（`-m "slow or not slow"`，1 分 53 秒）；
   compileall(src/tests/scripts) 0 错；`ruff --select F821` 全仓 clean；无孤立冲突标记。

### 下一棒工作清单（按优先级）

1. **porous 3D fixedValue 面 = 移植 2D 的派发**（新，判据已就绪）：把
   `_apply_mass_fraction_fixed_AB` 按形式改传 `porous_R/porous_u`、`_species_fixed_face_present`
   与 `_species_fixed_face_reconstruction` 对该形式放行、`_scalarField.boundary_condition_scalar`
   的形式豁免扩到 porous（否则两处双写同一面）。靶子 = 2D 实测：软对比面闭合 **1.035e-8**、
   flags 0 ⇒ 摘掉 3D 那枚 xfail。
   随带收口：porous 开放出口届时才真有能力谈（现在按名字拒绝）。
1b. **锐对比正性（两格式共有，独立案）**：0.1→0.5 的 porous Dirichlet 面在碰撞层打出负/瞬态负
   种群（2D step 3、3D step 4）。先决条件 = 让 flags=32 可定位（碰撞层检查留一份 last-bad
   槽号+位置+步号，否则「fail-stop 的证据不在任何存储场里」这条账永远收不了）。
2. 出口来向槽改上风格（upwind）重建 → 解冲排 xfail（上一棒第 1 条，仍未接）。
3. 2D 开放通道 flags=32 定位（上一棒第 2 条，零反差腿已有归属）。
4. 3D 标量宏量恢复的 rho vintage 收口（量级已在上一棒登记）。
5. TF 侧透明闭合（与物种同构），随后 porous+temperature 解禁。
6. 三格式命名统一 A2/C1（本支未完成批次，见 `docs/design/solver_naming_unification.md` §5）。

### 本轮运行读数（道次台账）

- wave 2 合并树慢道 = 见上第 1 条，全部跑完；两条红已归因（`r4_kernel_merge_bitwise[aa_bgk_mixed]`
  = develop 干净树同读数，既有；`test_ab_bgk_porous_3d` 那条陈旧腿 = 本轮收口对象）。
- 收口后复跑（`-m "slow or not slow"`，串行 CPU）：
  `tests/scalar/test_ab_bgk_porous_3d.py` = **12 passed / 1 xfailed**（90 s，
  wave2 的 1 failed 转绿；xfail = porous 3D fixedValue 新登记腿）；
  `tests/scalar/test_ab_bgk_porous_default.py` = **17 passed / 1 xfailed**（4 分 06 秒，
  新绿腿 = 2D porous fixedValue 面闭合 1.035e-8，新 xfail = 锐对比正性）。
  ⚠ 第一次跑 3D porous 模块时我的接受腿自己红了：`_porous_contract_cfg("...")` 忘传
  `form="mass_fraction"` ⇒ 拿到的是 porous 求解器，`assert lb.species_diffusion_form ==
  "mass_fraction"` 抓住它——**配对腿的形式参数本身就是活性自检**。
- 契约改动对 plain 形式的影响面：只有异常消息 wording 变了，
  `test_mass_fraction_3d.py::test_open_outlet_contract_no_slip_still_rejected` 匹配的子串
  `"closed wall"` 保留；`test_species_periodic_must_match_flow_periodic` 匹配的另一句一字未动。
  整模块复跑（与 vv_ladder 尾部并发，18 分 44 秒）= **16 passed / 1 xfailed**，
  与改动前同一读数（xfail = 冲排腿，非本轮引入）。
- 配置面（无 JIT，本轮实测）：`tests/core/test_species_diffusion_config.py` = **81 passed**（5.2 s）、
  `tests/core/test_config_validator.py` + `tests/misc/test_case_factory.py` = **34 passed**（1.5 s）。
  ⚠ 上一棒写的「132 passed」里那条 `test_check_config_validation` **文件名不存在**（真名
  `test_config_validator.py`），当时那次合并跑显然有一项没收集到——本轮按模块分别计数、可复现。
- ruff（本轮改动文件）= All checks passed（`LBM3D/_core.py` + 两个 porous 模块 + 新探针）。
- 探针三腿道次 = `_tmp/porous_face_probe4.log`（plain3d flags 0 / porous3d step 4 /
  porous2d step 3）。⚠ 探针日志在 `_tmp/`（被 gitignore），可复现的是脚本本体。

## 上一轮：WP5 位级门收口 + 开放入口自引用缺陷结案（WP6）+ 冲排判据改判（，feat/3d-mass-fraction-diffusion）

**交接快照（给下一棒）**：上一棒清单第 1、2 条已结（WP5 位级 A/B 四腿全等；
inlet+fixedValue 缺陷已修并双树验证门有牙）。冲排验收腿**仍 xfail，但阻塞原因换了**——
不再是「夹具没有贯通流」也不是「入口缺陷 fail-stop」，而是量了级的**出口一阶透明度不足**
（数字见下）。新增两条未修登记：2D 开放通道 flags=32（归属已判，与本轮闭合无关）、
3D 驱动通道下的「NEE 前 rho/v」读数差（已量化，门按 vintage 拆开）。顺带修掉一条配置面
静默错报：`basic.units` 被消费却不在未知键白名单里。

### 已交付与实测（逐项标道次，全部 slow 道串行 CPU）

1. **WP5 位级 A/B（上一棒第一优先）= 四腿全等**。基线树 = `git archive 513fe2a9`
   （WP5 前一提交）解到 `_tmp/ab_wp5pre`，与工作树逐腿比 SHA256：
   `conc_chem` 6 场、`conc_thermal_poro` 9 场、**`mf_closed` 12 场**、**`mf_fixedface` 12 场**
   （含物种 A 的全部 7 个种群）全部相同；活性自检 rho_delta=1.100063e-03 /
   wood_delta=1.200199e-03 / S_A_delta=2.139518e-02 与 2.000000e-01 全过。
   `mf_fixedface` 才是「源变了」那道真门（重建核里 fixedValue 循环被 hoist 成
   `has_fixed`）；`mf_closed` 把的是 Python 级门控那一层。
   工具 = `scripts/experiments/lbm3d_species_form_bitwise_ab.py`（本轮新增两条腿）。
   ⚠ 第一版夹具把 ramp IC 写成 `(n,1,1)` ⇒ `from_numpy` 形状错，两棵树**同点同错**
   （这是好事：说明差异不来自代码），修好后重跑才拿到证据。
2. **WP6 = 开放入口 fixedValue 的自引用缺陷（结案 + 修复 + 双树门）**。机理、读数、
   修法见 AGENTS 同名节。要点：面值远低于内部值时整面 NEE 外推塌成 `−w·phi_nb`；
   3D 第 2 步打出 −4.68e-2、第 3 步开场 fail-stop（旧登记「step 1」不准）；
   2D 第 1 步就炸（−1.58e-4）。正解 = 只重写来向槽 `D3Q7_SCALAR_INFLOW[face]` /
   `D2Q5_INFLOW[face][0]`，取声明组成上的平衡态，到达槽保持流送值。
   判决探针（**已入库**，不再是 `_tmp/` 欠账）=
   `scripts/experiments/lbm3d_inlet_fixed_face_probe.py`，六条腿 `zeroA|posA|slow|conc|wall|mf2d[_flat]`
   + `flush` 测量；修复前五红一绿，修复后六腿全清。
   预注册判据的裁决：P1 半对（写者确实是重建核，但污染在**上一步末尾**打出、
   下一步开场才响）；P2 位置对、量级错（不是 `w·phi·4u`≈1e-2 而是 `w·(phi_nb−phi_face)`
   ≈4.7e-2）；P3 对（反差最大的物种）；**P4 被证伪**（把面值抬到 0.15、把 |u| 降到
   0.005 都照样炸——阈值不是对流式的，而是「面值 < 邻居值」这条自引用反馈的不动点
   `2·geq(C_face) − geq(C_nb) < 0` ⇒ `C_face ≲ C_nb/2`）；P5 对（封闭墙、concentration 两支控制腿干净）。
3. **修复的位级门 = 3D 四腿 + 2D 两腿全等**（基线树 `39be68de`）。2D 新建工具
   `scripts/experiments/lbm2d_species_inlet_bitwise_ab.py`；LBM2D 没有 Python 级门控，
   所以连 `mf2d_closed`（没有任何 fixedValue 面）也跑过了改源的核 = 更严的死代码检验。
4. **新门（都有双树「咬人」证据）**：
   `tests/scalar/test_mass_fraction_3d.py::test_open_inlet_fixed_value_uses_the_prescribed_characteristic`
   与 `tests/scalar/test_ab_bgk_mass_fraction.py::test_inlet_face_fixed_value_prescribes_the_incoming_characteristic`
   ——在 `39be68de` 隔离树上各 **1 failed**（3D 第 3 步 RuntimeError、2D 第 1 步），
   在工作树各绿。整模块：3D = **16 passed / 1 xfailed**（155 s，缓存热）；
   2D 质量分数模块与 2D porous 模块、纯 Python 配置面 132 passed（见下节状态）。
5. **冲排验收腿改判（仍 xfail，理由重写；并撤回本会话一个过度解读）**：夹具换成驱动
   通道（入口 flow inlet u=0.05 + chemical fixedValue 清洁载气；出口 outlet + zeroGradient），
   判据从面读数 `u·rho·Y` 改为**跨越两开口面的种群**。实测：**F1 成立** u 全程
   0.05000(入)/0.05132(出)；**F4 成立** 400 步 flags=0；**F5 成立且是关键证据**
   剖面单调但方向是**堆积**——Y_A 从 x=0 的 0.0216 升到出口的 **0.6205**（200 步；
   400 步 = 0.0118 → **0.6985**），两端都高于初值 0.4；
   **F2 不成立** I/I0 = **0.735**@200 步 / **0.658**@400 步 = 0.83 / 1.67 个停留时间
   （L/u=240），平流预期分别是 ~0.43 / ≲0.35。
   ⚠ **撤回**：本会话第一版据此写了「出口每步净回灌 −0.188·I0 = 出口在做源」。
   该净通量**不可分辨**：两个面通量分别 ~1.07 与 ~1.26/步，而真实下降只有 0.066/步，
   且融合 collide+stream 核只把边界格的**碰撞前**种群暴露给外部（本步真正越界的那一份
   采不到），~5 % 相位误差即可翻转这个两大量之差；换成 step 前读「将出」/step 后读
   「刚进」的相位修正版仍给同一量级 ⇒ 是仪器分辨率问题而非符号问题。
   站得住的两个直接量 = **库存速率 + 出口侧堆积**。判据因此改为「库存 vs 停留时间」，
   不再用净通量恒等式（F3 撤销）。**下一棒正解 = 出口来向槽按内部上风格重建**；
   静止均匀场那条腿仍精确通过 ⇒ 一阶透明度不足，不是不变量破。

### 新登记（未修）

- **2D 开放通道 flags=32（归属已判）**：inlet+outlet 通道配 fixedValue 面在 ~15–36 步内
  炸；零反差夹具（入口声明=内部值）下基线树第 **34** 步、修复树第 **36** 步 ⇒ 与本轮
  闭合无关的既有问题，机理未定位。⚠ 顺带记一条夹具纪律：**入口接封闭盒**（无出口）
  本身病态——质量只进不出，压力堆积会把首次失败从第 1 步推到第 15 步，别拿它判缺陷。
- **3D「NEE 前 rho/v」读数差在驱动通道下的量级**：开放入口 200 步后
  `|rho·Y − Σg|/(rho·Y)` = 内部 **2.51e-3** / 两个开口面 **4.99e-2**（封闭、静止夹具下
  该差在 f32 地板之下，所以既有门 rtol 3e-5 一直通过）。门已按 vintage 拆开
  （内部 5e-3、开口面 0.10，打印读数），真正的收口 = 把标量宏量恢复挪到步尾
  `sync_macro_from_f` 之后，或让面盖章读 NEE 后的 rho/v——需专项验收（会动融合核时序）。
- `basic.units` 不在 `_config_loader._BASIC_KEYS` 里却被 `yaml_units` 消费
  ⇒ 153 个声明单位的配置每次跑都收到「It has NO effect」的假警告。**已修 + 已立门**
  （`test_basic_section_units_key_stays_silent`：si/lattice 两个 accept 值 + `yaml_units`
  读数 + 缺省 lattice）。
- 上一棒清单里仍未接的：TF 侧透明闭合（消 WP4 登记的出口暖偏 quirk）、
  热+mass_fraction 组合 3D 立门、porous+temperature 解禁、`update_porous_eps` 配置路径。

### 下一棒工作清单（按优先级）

1. 出口来向槽改上风格（upwind）重建 → 解冲排 xfail。判据用**库存 vs 停留时间**
   与剖面方向（不要用面通量之差，见上面撤回记录），并保留静止均匀场不动点那条腿
   （它现在过，改完必须还过）。
2. 2D 开放通道 flags=32 定位（先写干净探针到 `scripts/experiments/`，零反差腿已有归属）。
3. 3D 标量宏量恢复的 rho vintage 收口（上面登记的量级是给这件事用的验收基线）。
4. TF 侧透明闭合（与物种同构，出口缺失槽重建），随后 porous+temperature 解禁。

### 本轮运行读数（道次台账）

- 纯 Python 配置面（`test_species_diffusion_config` + `test_check_config_validation` +
  `test_case_factory`）= **132 passed**（6.4 s）。
- hygiene units 门 = **3 passed**（含既有 typo 拒绝腿与 known-keys 静默腿）。
- 3D `test_mass_fraction_3d.py`（`-m slow`）= **16 passed / 1 xfailed**（155 s）。
- 3D/2D 新门在 `39be68de` 隔离树 = **各 1 failed**（门有牙的证据）。
- 位级 A/B：3D 四腿 + 2D 两腿 = **全等**。
- 2D `test_ab_bgk_mass_fraction.py`（`-m slow`，34 项含新腿）= **34 passed**（591 s）。
- 2D `test_ab_bgk_porous_default.py`（`-m slow`，共用被改的标量边界核）=
  **16 passed**（210 s）。
- ax hygiene 全套（`-m slow`）= **29 passed**（48 s）。
- 冲排腿单跑（`-k flushes_tracer`）= **1 xfailed**（13 s，缓存热）。

## 上一轮：3D 严格扩散格式 + 标量场边界条件专项（/30，feat/3d-mass-fraction-diffusion @513fe2a9 + 工作树）

**交接快照（给下一棒）**：六个工作包全部落库（WP5=开放对流出口，本提交）；WP5 主体已绿（`test_mass_fraction_3d` 全模块 15 passed + 1 xfailed @缓存道 1:49；porous 开放出口静止腿 passed @2:36），一条验收腿挂 xfail（原因与解堵路径见下）。此外**新发现一个长程既有缺陷**（mass_fraction 的 fixedValue 化学边界配 flow-inlet 面必炸），已登记但未修。**位级 A/B（WP5 重建分支）尚未跑——提交前最后一道门，见下一棒清单第 1 条。

### 已交付（逐项标道次，全部 slow 道串行 CPU 实测）

1. **WP0 `a9b63a57` 容量梯度模板收口**：`_capacity_gradient` 周期性改为边界事实（修闭合通道面格幻周期回卷，pre-fix 面格梯度误差 ~amp/2=5e-2）+ 壁面二阶三点单侧模板（对二次精确）。探针 5 腿预注册判据全绿（wall_quadratic 1.8e-7）；`test_mass_fraction_3d` 新增 3 腿。顺带类默认 `species_diffusion_form="concentration"` 修纯流重启 AttributeError。
2. **WP1 `3e94e751` host 门 compiled_species_diffusion_form**：3D 对齐 2D——init_python/init_kernel 两处 latch，setter 锁从 tLattice 换成 compiled 锁（重启安全），步门三处读 property。**夹具迁移连带**：porous 形态声明必须走配置路径（diffusionForm + porous 块），run_case 后脚本声明会被锁正确拒绝；porous_3d 夹具已迁移（见 WP2 提交）。
3. **WP2 `22a34ccd` porous 面契约补齐**：`_validate_species_boundary_contract` 扩到 porous（2D 一直查两者）；周期一致 + 开放面规则生效，porous 步内盖章语义不动。
4. **WP3 `5ee436a8` 标量 BC 分支补齐**：noSlip = S 镜像 + 流送保留 + 反射 + own_raw（D3Q7_SCALAR_INFLOW/OUTFLOW 表）；convective 核内折叠 zeroGradient（set_BC 警告首次成真）；TS 绝热面 own_raw+dS 保源——**参照量是处理器内逐步重算的 pre-BC Σg，不是 raw_S 字段（3D 的 TS/TF 从不写 raw_S，踩过）**。TF/TS 构造点补 is_solid_temperature。位级 A/B 双腿九场 SHA256 全等。
5. **WP4 `513fe2a9` F01 出口 drop 扩到 TF**：flow outlet 越界的 TF population 删除（真出流焓外排），flow f 与 TS 仍反弹。**测试夹具教训写死：热-only 墙盒不带 thermalProperties{Fluid,Solid}.normalize.Trange 时 TF.S 停在物理开尔文而宏量钳 [0,1]，场崩（WP2 隔离树逐位同崩=既有夹具病态）**。**已登记 quirk**：drop 后出口面格的域外来向槽无写入者 → 盖章前宏量被陈旧槽暖偏 ≤w=1/8 面格振幅（WP5 的重建是它的正解，TF 侧透明闭合留作后续）。位级 A/B 复验全等。

### WP5（工作树未提交）：mass_fraction 开放对流出口

- **生产代码（已就位）**：①契约放宽——zeroGradient 配 flow **outlet** 面（plain+porous 两形态）不再 raise，noSlip 仍限封闭墙；②`_core._species_fixed_face_present` 触发面扩展（fixedValue 或开放出口面）；③`_boundary._apply_mass_fraction_boundary` 新增**透明闭合重建**：出口面格的缺失来向槽（D3Q7 每面一个，F01 drop 后无写入者）按**估计容量上的 NEE 外推**重建——`capacity = Σ_arrived/(1−Σw_miss)`（排除缺失槽后重算，防 own-φ=陈旧值 no-op 陷阱）+ 邻居非平衡项（**保扩散通量**；第一版纯平衡态重建把扩散出口通量杀掉，实测库存只降 0.5%，已改）。静止均匀场=精确不动点（到达 7/8 + 重建 1/8）。
- **已绿**：静止不动点腿（200 步库存/组成漂移 <2e-4）+ 契约改判腿（outlet+zeroGradient accept、outlet+noSlip 仍拒）。
- **xfail 腿（下一棒接手）**：`test_open_outlet_flushes_tracer_at_the_claimed_advective_rate`——贯通冲排验收。现状：初始动量驱动在五面墙小盒里被壁面摩擦 ~h²/ν≈20 步杀光（实测出口 u~1e-3、I/I0=0.997、闭包 8e-4 自洽=没有贯通流可排）；而驱动通道变体（flow inlet + chemical fixedValue）撞下述既有缺陷。**解堵二选一**：给夹具换持续驱动机制（体力+周期流向需另推导出口组合；或加大域/减小 ν 拉长衰减时标），或先修 inlet 缺陷再回 flow-inlet 驱动。
- **WP5 已完成的验证**：`test_mass_fraction_3d` 全模块 15 passed + 1 xfailed；porous 开放出口静止腿 passed；位级 A/B（重建分支对封闭腿必须死代码化，但源变了需实测哈希）**未跑，是提交后第一优先**；usage 文档边界支持矩阵更新未做。

### ⚠ 新登记缺陷（未修，复现命令齐备）

**mass_fraction + chemical fixedValue 配 flow-inlet 面 ⇒ step 1 开场校验 flags=32 fail-stop**。二分定位：concentration 同配置跑通、WP2 隔离树（`_tmp/ab_head`）与 abe36ea6 隔离树（`_tmp/ab_abe3`）同样炸 ⇒ 长程既有，与本轮全部工作无关；阻断 mass_fraction 的驱动通道用例。探针：`_tmp_probe_wp5.py`（未跟踪）。疑点：fixedValue 重建核在进口面的振幅/速度参照（「NEE 前 rho/v」家族？），机制诊断未完成——manual `_prepare` 在 init 后跑=0 而 step 内炸的观测矛盾未解释（探针补丁堆积，建议重写干净探针再查）。

### 下一棒工作清单（按优先级）

1. 收口 WP5：跑 porous 静止腿 + 全模块 + 位级 A/B → 提交 → 解 xfail（冲排夹具驱动机制或 inlet 缺陷二选一）→ usage 文档支持矩阵。
2. 修或专项化 inlet-fixedValue 缺陷（登记如上）。
3. TF 侧透明闭合（出口面格缺失槽重建，消 WP4 登记的暖偏 quirk）。
4. 本轮未接的登记项：热+mass_fraction 组合 3D 立门、porous+temperature 解禁、update_porous_eps 配置路径、面盖章吃 NEE 前 rho/v 的顺序差。
5. 无关未跟踪杂物（勿提交）：`_tmp_probe_wp4.py`/`_tmp_probe_wp5.py`/`_tmp_probe_thermal_box.py`（诊断探针）、`_tmp_aot_ax/`、`_tmp/ab_head*`/`_tmp/ab_abe3*`（位级隔离树）。（`_tmp_bessel.yaml` 已归位为 `configs/studies/bessel_transport_probe.yaml`，不再属于本清单。）

### 运行纪律（继承）

`.venv/Scripts/python.exe` + 串行 CPU + `OMP/MKL/OPENBLAS=1` + `TI_CPU_MULTI_THREAD=0`；JIT 运行期间不编辑源码；测试全在 slow 道（`-m slow` 显式），默认道次会静默 deselect；每腿一进程；位级 A/B 用 `git archive <rev> -o zip` 文件式（管道在本环境损坏）+ zip 解压 + 核验 `LBM.__file__`。

## 上一轮：3D 容量梯度模板收口——幻周期缺陷修复 + 二阶单侧壁面模板（，feat/3d-mass-fraction-diffusion）

上一节「已知限制」里登记的未跟踪探针 `scripts/experiments/lbm3d_capacity_gradient_stencil.py`（并行会话的模板评审探针）本轮消费完毕，`_capacity_gradient`（`LBM3D/_core.py`）的半截改造收口入库。

- **缺陷（pre-fix）**：3D 模板对越界索引**无条件回卷**，闭合通道（flow wall）的面格把对面格当梯度伙伴读—— declaring walls 的算例里被静默假设了周期性，二次 rho 上面格梯度误差 ~amp/2（n=16、amp=0.1 时 5e-2），内部格在 f32 地板。2D 同族模板自 3217ff66 起就是「周期只在两面 flow BC 都 periodic 时回卷」。
- **修复**：①周期性改为**边界事实**——按该轴两面 flow BC 是否 periodic 决定回卷（`_validate_species_boundary_contract` 保证物种面与流面一致）；②侧不可用（非周期面或 solid 格）时退化到 2D 同款**二阶三点单侧** `(-3f_i+4f_nb-f_far)/2`，仅当远点越界/solid/（极小周期域）本格时再退两点一阶。两者对二次都精确 ⇒ 边界层无 O(dx) 截断项。远点同样过周期回卷、不许跨 solid。
- **顺带**：类默认 `species_diffusion_form: str = "concentration"`（setter 只在 chemistry 下可达，而 init 期 porous 就绪门在每个 solver 上读该属性——纯流 checkpoint 重启曾在 init_simulation 内 AttributeError；2D 免疫仅因其 `__init__` 总是设置）。
- **验证**（探针 5 腿全绿，预注册判据）：periodic-interior 4.5e-8 / wall_quadratic **1.8e-7 全域精确**（pre-fix 预测 5e-2 面格缺陷）/ linear_ramp 6.6e-8 / blocked_far：i=0 退两点前向（4.445e-4，不跨 solid）、i=3 三点前向 = 解析 2.667e-3 / contrast：面格匹配解析与三点参考、距幻周期参考 5e-2。
- **pytest**：`test_mass_fraction_3d.py` 新增 3 腿（闭合通道全格精确 + 显式幻周期参考失配断言 / blocked-far 退化 / 周期盒内部基线），全部 slow 道，带活性自检（防预计算核死掉产生平凡全零「通过」）。

## 上一轮：3D mass_fraction_porous 配置侧接入 + develop 合并收口（，feat/3d-mass-fraction-diffusion @abe36ea6）

分支 = merge gitee/develop（ax mass_fraction 支持 + A8 水库，merge commit 23da7506）+ 本轮特性提交 abe36ea6。上一会话的 3D porous 配置路径缺口（`_auto_build_porous_fields` 未移植）本轮接完。全部实测 Windows 原生 uv、串行 CPU、OMP/MKL/OPENBLAS=1、TI_CPU_MULTI_THREAD=0、每腿一进程；DSH 沙箱下 pytest 需 `-p dsh_sandbox_plugin`（`_tmp/dsh_sandbox_plugin.py`：mkdir 0o700 会把目录锁成本进程不可列，WinError 5）+ `--basetemp` 指到工作区。

### 交付（3D porous 配置侧）

- **配置契约**：`_mass_fraction_supported` 的 porous 分支放开 `dimension in (2,3)`（非轴对称 + AB + BGK 不变式原样）；能力外请求报错文案改 "2D/3D AB BGK"（ax 侧无 porous 形态、依然拒绝——ax 的 setter 只认 concentration/mass_fraction）。与 develop 的 ax mass_fraction 支持并集共存：plain 形态 = 2D/3D/ax，porous 形态 = 2D/3D。
- **`LBM3DBase._auto_build_porous_fields`**（2D 同构移植）：从 `_porous_config_request`（loader 暂存；类默认 `{}`，脚本声明形态也能 auto-build 缺省 rho_g=1/q=0/pore）调 `set_porous_transport_fields`。**三处就绪门**：`init_simulation` 步首（solid IC 已载 ⇒ eps=1−solid 反映配置孔隙率）、`init_python`（boundary contract 与任何传输核 JIT 之前）、`init_kernel`（直接调 init_kernel 的脚本/夹具）。init_kernel 为此拆成 Python 方法 + `_init_distribution_kernel`（@ti.kernel 内调 Python 会 SyntaxWarning，2D 同构）。
- **checkpoint `porous_R`**：导出仅当 `_porous_field_ready`；导入侧 **NOT gated on `self.poro`**（porous 物种模式不需要 Darcy 模块，首版误放进 `_ckpt_load_poro` ⇒ 非 poro 求解器永不消费）——独立 `_ckpt_load_porous_species_capacity` 挂 chemistry 节。导入先于 init_python，故暂存 numpy、init_python 门后 `_consume_porous_R_checkpoint` 原地校正（形状/有限性/正性校验）。无键旧档照旧载入，但 porous 会话显式警告「Route-A 增长史未恢复」（audit S1/S2 同族规矩：警告必须有测试钉住）。
- **测试矩阵**：`test_species_diffusion_config.py` 两条 3D 拒绝腿转为接受腿（accept + staging + 拒绝矩阵三腿，`porous_case_3d` 夹具）；`test_ab_bgk_porous_3d.py` +2 配置路径数值腿（零手动注入端到端：auto-build R=eps·rho_g、uniform 周期守恒、Route-A R 增长——**`_porous_dynamic_density` 是编译期静态，必须在首步 JIT 前启用**，首版腿在 10 步后开被静态分支吞掉）；`test_checkpoint_restart.py` +1 porous R round-trip 腿（含 legacy 档警告 accept 腿）。夹具纪律：poro 型 solid IC 必须带 `porousModel` 键（审计 S4 家族响亮报错），geometry zone 必须真实存在（`zone: ALL` 无 geometry 节 = 空掩码 = eps 恒 1，断言必须读回 eps 而不是假设）。

### 实际验证（逐项标道次）

- 配置面（无 JIT）：`test_species_diffusion_config`（81，含 develop ax 腿 + 3D 接受腿）+ `test_check_config_validation` + `test_case_factory` = **132 passed**。
- `tests/scalar/test_ab_bgk_porous_3d.py`（slow，8 项）= **8 passed**（14.4 min，含 2 条新配置路径腿）。
- `tests/core/test_checkpoint_restart.py`（含新 porous R 腿）= **15 passed**（16.9 min）。
- `tests/scalar/test_ab_bgk_species_conservation.py`（slow 道显式）= **3 passed**（8.9 min）。
- 2D 回归：`test_ab_bgk_porous_default.py`（slow）= **16 passed**。
- **位级 A/B**（concentration 路径逐位不变，隔离树 = merge 第一父 via `git archive -o` 文件式——`git archive | tar` 管道在本环境损坏）：`conc_chem` 与 `conc_thermal_poro` 双腿 × 双树全部 6+9 场 SHA256 全等，活性自检过（rho_delta 1.1e-3 / wood_delta 1.2e-3）。⚠ bitwise 夹具补 `porousModel: ergun`（conc_thermal_poro 腿曾被 S4 强制键挡在 seed 之外，双腿修复后首轮即绿）。
- `test_mass_fraction_3d.py` 既有 7 数值腿 passed；两条契约拒绝腿（periodic-mismatch / open-zeroGradient）在**工作树**上单独重跑 **2 passed**（首轮链上失败系与并行会话的 merge 冲突态混跑，最终态复验已绿）。

### 已知限制 / 未接

3D mass_fraction_porous 的 eps/q 仍是场级输入（配置块只声明 rho_g/diffusionBasis）；U DF/演化的 porous eps（`update_porous_eps` 配置路径）未接；3D host 门 compiled-form 对齐 2D（`compiled_species_diffusion_form`）已登记未修；热+mass_fraction 组合 3D 未单独立门；temperature 仍与 porous 互斥（首版 species-only）。未跟踪的 `scripts/experiments/lbm3d_capacity_gradient_stencil.py` 是并行会话的模板评审探针，本会话未消费。

## 上一轮：3D (D3Q7) plain mass_fraction 移植收口（，feat/3d-mass-fraction-diffusion）

分支尖端 = develop @42fae096，上一会话留下**未提交**的半截移植（内核与门已写，step/init/配置/测试全未接）。本轮把它接成可运行、可判、可复现的整体。全部实测在 Windows 原生 uv 环境、串行 CPU、OMP/MKL/OPENBLAS=1、TI_CPU_MULTI_THREAD=0，每腿一进程。

### 交付

- **step 布线**：AB 分支按 2D 同位接入——步首一枚融合核 `_prepare_species_transport_step`（梯度预计算 + 校验网同核、输出互不相交 ⇒ 无竞态，省一次 kernel launch）→ `_check_species_transport_error`；`step_kernel`（流宏量已定）之后、`macro_scalar_dense`（G→g→S）之前 `_snapshot_mass_fraction_boundary` + `_apply_mass_fraction_boundary`。全部走 Python 级门（`_species_transport_net_active` / 面重建另用 `_species_fixed_face_reconstruction`，只有 plain 形态拿到专用重建，porous 保留它在步内 NEE 盖章的历史语义，否则同一面被盖两次）。
- **init_simulation 布线**：声明形态时清 sticky 错误旗标 + `_reset_pending_species_sources`（**稀疏安全**：drho/sp.dS 挂 `_cell_root`，`.fill` 会物化整棵树，故用逐格核），init_kernel 之后按最终分布再校验一次。
- **容量梯度改为分步预计算**（本轮主要性能/确定性改造）：两支 `@ti.func` 合并为 `_capacity_gradient(i, capacity)`，每步一格一次写 `_species_capacity_grad`，碰撞只读。理由见 AGENTS 同节：融合流核内 `rho[i] += drho` 与邻居梯度读同段执行 = 调度序依赖；且原写法每格每步重复 Ns×7 次。派生量不入 checkpoint。
- **配置侧**：`_mass_fraction_supported`（能力：2D/3D AB BGK）与 `_mass_fraction_default`（缺省：仍仅 2D）拆成两个谓词；porous 形态在配置路径保持 2D-only 并给出可操作报错。139 处 `diffusionForm` 全为 concentration ⇒ 零既有配置变化。
- **checkpoint 新增 `species_form` 标签**，跨形式续算 ValueError（同名数组不同语义），无键老档照旧接受。
- 文档：`mass_fraction_diffusion_usage.md` 增「3D 移植」节（含两条口径纪律与 NEE 顺序差登记）。

### 抓出并修掉的两条缺陷

1. **半截移植造成的 3D porous 门半应用**（in-flight 引入，HEAD 不存在该门）：碰撞与宏恢复改读新门 `_mass_fraction_species_active`，而 `set_porous_transport_fields` 只刷新 `_porous_species_mode_active` ⇒ 「先声明后注入」顺序下播种/平流走 porous、碰撞/宏恢复走 concentration。正解 = 三枚编译期门集中由 `_refresh_species_mode_flags` 计算，两写点共用；并补一枚「三门一致」门。
2. **既有红测试结案**：`test_porous_3d_gas_production_grows_R_and_redistributes_y` 在 HEAD 隔离树复跑给出**同一**读数 0.7200000286102295（期望 0.725）⇒ 非本轮引入。根因 = 三条 porous 腿只调 `lb.step_kernel`，从不进入 `macro_scalar_dense`，所以 S=phi/R 与 Route-A 的 R 增长从未发生；同模块另两条腿在从未移动的场上恒真（空转门）。修法 = 改走公开 `lb.step` 并按 ledger 契约成对登记 `drho == ΣdS`。**两条修复都是必要的**：只修夹具则宏恢复仍走 concentration，只修门则宏恢复从未被调用。

### 实际验证（逐项标道次）

- `tests/scalar/test_mass_fraction_3d.py`（新建 9 项，全 slow）首轮 `-m slow` = 8 passed / 1 failed（失败的是判别腿的对照口径，见下），修正后同链复跑（含 porous_3d + 2D mass_fraction 串行）= **48 passed / 0 failed**（263.8 s）。已入账读数：均匀 Y + 非均匀 rho（冻结场，n=24，t=1/4，D 有差值）mass_fraction **2.183e-4** 对 concentration **7.06e-3**（32×）；二阶收敛 L2 n=16 **3.267e-4** → n=32 **8.188e-5**（比 3.99，与 2D 参考 4.566e-4→1.140e-4 同量级）；正弦衰减 D 比 +0.32%（0.05）/+0.40%（cap 腿，D_floor=0.013889）；恒 rho 两格式一致 ≤7.6e-7；封闭墙库存漂移 1.5e-8/3.2e-7；fixedValue 面交付 6e-8、闭合 |rho·Y−Σg| ≤2e-8；两条契约拒绝腿红→绿正常。
- `tests/scalar/test_ab_bgk_porous_3d.py` = **6 passed**（135 s，含新门）。同模块在 HEAD 隔离树 = 1 failed / 4 passed（读数与修前工作树逐位相同 ⇒ 既有缺陷归因成立）。
- 配置面 `tests/core/test_species_diffusion_config.py` + `tests/misc/test_check_config_validation.py` + `tests/misc/test_case_factory.py` = **127 passed**（6.5 s，无 JIT）。
- **concentration 路径位级不变**：`scripts/experiments/lbm3d_species_form_bitwise_ab.py` 双树（HEAD 隔离树 vs 工作树）12 步化学腿，rho/v/S_tar/S_N2/drho/wood_S 六个场 SHA256 全等，且活性自检通过（rho 移动 1.100063e-3、wood 消耗 1.200199e-3）。⚠ 第一版夹具没写 `initialCondition.chemical`，组分全零 ⇒ 场近乎静止，哈希「平凡相同」不算证据；这条纪律与 AGENTS「每条 (b) 门必须配活性自检」同族。
- 2D 回归：`tests/scalar/test_ab_bgk_mass_fraction.py`（slow 道）= **33 passed**；`tests/scalar/test_ab_bgk_species_conservation.py`（3D concentration 物种账，slow 道）= **3 passed**。`tests/core/test_checkpoint_restart.py` 的既有 13 项全在缺省道（`-m slow` 下 13 deselected，非 13 项 slow），补上门后缺省道实跑 **14 passed**（598 s，一次通过）。

### 判别腿的两条口径教训（写死）

1. **冻结流场**：3D 没有 2D 那样的标量专步，「均匀 Y + 非均匀 rho」在自由演化流场里量的是 D3Q7 与 D3Q19 的平流格匹配，不是本构律（实测两种格式都被压到 1e-8…1e-3 之间，方向还会反）。正解 = 每步开始重写 prescribed rho/v。
2. **对照必须有扩散率差**：concentration 存 C、`Y=C/ΣC`。若各组分同 D，`C_k=Y_k·rho` 被同率平滑，公共因子在归一化里**精确相消** ⇒ 对照读数（1.52e-7）比被验对象（2.18e-4）还好，是个零判别力的门；把 IC 写成平场更糟（2.98e-9，那个 IC 在旧格式里根本没有梯度）。只有 D 有差值时共模相消失效。规矩：**加对照腿之前先问「对照在该格式下会不会恰好不动」**，并把它的第一版假读数留在文档里。

### 2D 侧顺带收口（同一条本构律）

两条 2D 红腿归因到 HEAD 隔离树（`2 failed / 31 passed`，两条都是 `DID NOT RAISE`）⇒ 陈旧测试，不是回归。改写为钉住真实契约：①开放 zeroGradient 面的拒绝发生在**播种入口**（`init_kernel`），且在任何种群被改动之前；②直接写 `species_diffusion_form` 的旧断言（step 报错）不成立，但它摸到一条真口子——host 侧门读可变属性、内核按编译期形式 `ti.static` 烤死 ⇒ 直接写属性会静默关掉校验网与固定值面重建而内核仍按 mass_fraction 输运。修法 = 新增 `LBM2DBase.compiled_species_diffusion_form`（读 `init_python` 落的 `_compiled_species_diffusion_form`），step 路径三处门改读它；门腿改成「属性说谎时 ledger 仍 raise」。两条腿改写后 `-m slow` 整模块 **33 passed**（修前 HEAD 与工作树同为 2 failed / 31 passed）。3D 同族口子（门读 setter 算出的旗标，API 路径被 `tLattice>0` 锁住）登记未修，等带 accept 腿的专项。

### 已知限制 / 未接

3D AA、MRT、SLBM、轴对称仍只走 concentration（setter 显式 ValueError）。温度可与 plain 形态并存（2D 亦然），但 3D 的热+mass_fraction 组合本轮未单独立门。面盖章吃「NEE 前」的 rho/v（格式顺序差，已登记）。开放出口的 zeroGradient/noSlip 仍显式拒绝。checkpoint 的 `species_form` 标签两半都已立门（见上）。3D 的同族 host 门口子（直接写
  `species_diffusion_form` 后再调 `init_python`/注入 porous 场会重算门，2D 已用
  `compiled_species_diffusion_form` 堵住）登记未修。3D 融合核在 `TI_ADV_OPT=0` 下 wall 变体编译期硬崩、缺省 adv_opt=ON 同腿 EXIT=0（环境级 LLVM 段布局家族，非逻辑失败）。mass_fraction_porous 的 3D 配置侧接入（`_auto_build_porous_fields`）仍未做——这是下一个明确的移植缺口。


## 本轮P1集成交付

分支fix/2d-ab-bgk-species-conservation，保留原dirty，未commit。以下证据为本轮真实执行，不引用旧31通过作为交付。

- app fixedValue现设置全部active与inert的Y并检查有限性/非负/总和。
- 新模式独立边界内核读取本步G的不可变快照；固定面采用rhoY平衡态，rest-only修正零阶矩；每格单写者覆盖角点，旧温度/legacy边界未替换。封闭墙noSlip/zeroGradient保留流送的保守弹回。
- 未实现开放zeroGradient/noSlip显式ValueError，未知chemical BC提前ValueError；周期物种/流场必须一致。
- 正规init_simulation清错误锁与待消费源，最终分布完成后检查；普通step保持sticky失败。重复初始化复用reaction dS字段避免缓存内核引用旧字段。
- setter与纯配置检查inert净反应系数；净0允许但不扩展多反应物动力学。
- public init_specie/init_g_from_S新模式rhoY并同步AB双缓冲；init_kernel和step均双向检查静态模式锁。
- 源容差按sum(abs(component dS))缩放；tiny mismatch与sticky旧测试保留。

### 实际验证

全部uv、CPU2D、OMP/MKL/OPENBLAS=1、TI_CPU_MULTI_THREAD=0、严格串行；运行中未编辑生产/测试。

- mass_fraction_integration.log：新增8集成，8 passed，116.92s。
- mass_fraction_baseline.log：既有32数值，32 passed，143.78s。
- mass_fraction_final_numerical.log：最终生产版本完整40数值，40 passed，168.43s。
- mass_fraction_bc_gate.log：随后仅补public开放出口失败测试，连同封闭墙再次验证2 passed，13.93s；共41个不同数值用例通过（不是声称单次41项矩阵）。
- mass_fraction_config_baseline.log：既有88纯配置+新增8，96 passed，5.15s。
- mass_fraction_config.log：附加工厂相关集合91 passed，5.10s。
- mass_fraction_ruff.log：受影响生产和测试全部ruff通过；git diff --check通过。
- pwsh-35首命令被仓库默认not slow筛掉，无JIT，随后显式覆盖addopts。所有pwsh-35至39后台作业已收集，当前无运行JIT。

### Remaining

开放对流出口尚未实现，已显式阻止。纯固格只要reaction list非空就报错，包括反应系统中的被动障碍。CUDA、3D、AA、MRT、热耦合长时产率、一般非定常CE残差未扩展验证。相交固定面按face0到3优先，建议角点组成相同。支持矩阵和操作说明见mass_fraction_diffusion_usage.md。

## 历史交接记录（下列未决项已由上节覆盖）

分支fix/2d-ab-bgk-species-conservation，未提交。该文件是当前状态，不是完成声明。

## 已有真实证据

- 前阶段pending修复旧8回归通过。
- 纯配置87项通过（无JIT）。
- 新模型第一批17项通过270.54s。
- 追加动态/guard6项通过84.46s。
- 静止均匀Y非均匀rho N16/32/64 L2=4.566175e-4/1.139808e-4/2.879039e-5，阶2.002/1.985。
- 正弦D误差约0.125%至0.293%，阈值已安排收紧1%。
- 剪切参考相对L2约0.5645%；非定常约0.534%-0.584%；对角约0.312%-0.432%。
- 最新31项冻结组合回归由实施代理运行，job为该子代理pwsh-32；父代理不能将已报告分批结果替代该job最终结果。

## 仍需落实的已确认问题

1. 真实step非周期NEE从旧g/Y重建后覆盖本步G，抹掉新通量且一阶矩缺rho；不能以直scalar墙面守恒测试证明端到端正确。
2. app._load_chemical_bc fixedValue只设置inert，active转zeroGradient；边界又跳过inert，入口组成被忽略。
3. error flag需在明确重新初始化时清理，不能每步静默清，不能依赖测试写私有flag。
4. 反应依赖惰性净计量应入口早检查；当前新源到下一active才被检查存在延迟。
5. 公开init_specie应保持rhoY并同步AB缓冲；直接init_kernel的模式锁/绕过setter切属性问题需保护。
6. source闭合容差要按sum(abs(component source))缩放，避免大源相消导致误报。
7. 二阶单侧梯度在模板可用时实现，并用二次rho解析导数验收，而非用一阶收敛替代原计划。
8. 新模式纯固限制当前是所有含reaction list的纯固格均报错；如果不细化，文档必须说明反应系统含被动障碍也受限制。

## 执行约束

唯一实施/JIT子代理37b00a19-6154-41ff-89a9-dfca186e7d38继续工作，所有其他代理已结束。任何Taichi运行期间禁止编辑生产或测试源码。测试必须uv串行CPU小网格，不增加大型仿真或3D范围。已授权实现，不需再次询问许可。

最终应收集所有相关jobs、审查最终diff、重跑受影响集成路径及旧基线、补可运行配置/中文使用文档后再判完成。自动目标轮数耗尽不是工程完成，也不是技术阻塞，不应误标complete/blocked。
