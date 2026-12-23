# ax + AB + BGK 的本地压力载体格式（eqSplit: pressure）

- 日期：。分支 `develop`，工作树 HEAD `9b054896`（`git diff --stat fb0f7674 HEAD -- src tests` 为空，
  本文引用的 `src/` 行号在 `fb0f7674` 与 `9b054896` 上相同）。改动**未提交**，等 lead 复核。
- 任务：给 ax + AB + BGK 一条完全本地（最近邻、显式、**无全局 Poisson/无迭代**）的压力载体，
  让孔隙压差 10²–10³ Pa 量级（OF 实测 47–139 Pa 跨 13 格）能被承载，而不是像人工可压缩性那样
  把 `p` 锁在 Ma² 量级。
- 相关文档：`docs/audit/ax_reaudit/lowmach_pressure_formats.md`（文献）、
  `docs/audit/ax_reaudit/flow.md`（旧臂审计与 D7 必改点）。

## 0 状态一览（先看这张表）

| 阶段 | 内容 | 状态 |
|---|---|---|
| S0 | 恢复压力臂 + 无量纲化分析 | **部分完成**：臂已按审计公式重写并落地；`p = c_s²Θ` 的换算已钉死；**`eqRefDensity`(n) 的物理语义尚未钉死**，见 §2.4 与 §8-H1 |
| S1 | 一套账：六个站点走同一个动量载流子 + 门 | **完成**：27 passed，含源码扫描牙与 4 条内存种回验证；默认臂逐位不变（§3.3） |
| S2 | 带质量源时的可解性（不靠钳位） | **完成（推导 + 代码）**：`ΣG = n·drho_lat`，定常 `∇·u = σ/ρ_phys`，`p` 不线性漂移（§4） |
| S3 | 200 步冒烟（879 K 纠正簿派生腿） | **失败，但失败形态已钉死**：两个根因，其一（z 面 Zou-He 闭合）已定位并修好；其二（轴行曲率 seed × n）未解（§5） |

一句话：**这是第一条把「平衡态 / 源项 / 动量注入 / 边界闭合」四处载流子统一的压力臂**；旧臂
（ 被墓碑化）的 `ΣS = 3(a·u)(n−Θ) ≠ 0` 那类缺陷在本实现里已被门挡住（§3.2 的种回证据）。
冒烟仍不稳，根因不在「源项不一致」这个旧故事里，而在**轴行几何 seed 与 n** 以及**启动启动幅度**上。

### 0.1 格式契约：面闭合的两本账（ 定，写在这里而不是脚注）

零阶矩装 `Θ`（质量载体），一阶矩装 `n·u`（对流动量载体）。给定面格 `Θ_bc` 与质量连续性 `u_z = ±C1/(r·Θ_bc)`
（`C1 = r·Θ_bc − Σ_{e_z=0}H − 2Σ_{e_z≠0}H` 由**质量**导出）时，出口 trio 的修正量必须写成

```
X      = C1 · n / Θ_bc                              # trio 载的 n 账对流动量 r·n·u_z
C1 - X = C1 · (Θ_bc - n) / Θ_bc                     # 剩下的质量残差，写进 e_z = 0 的 q0
```

等价地，`e_z = 0` 的未知分量必须满足 **`A = r · u_z · (Θ_bc - n)`**。旧闭合（§5.3 的 z 面 Zou–He）隐含
`A = 0`，那正是把出口速度分母错成 `Θ` 的来源（§8.19 17)(b)：`u = C1/(r·n)` 错 `Θ/n` 倍、实测 16.04 vs 3.33e-3）。

两条锚点，也是门的判据（§8.19 18) 的 G6 腿）：

- **`Θ_bc = n` 时 `A = 0`、`X = C1` ⇒ split 臂的闭合表达式与密度臂逐位相同（1 ulp 内）**——两支闭合在这个
  点上必须不可区分，否则就是「反像变成了第二个可调系数」（Lead m01357 第 3 条）。
- `Θ_bc = n(1+δ)` 均匀时，目标量必须**恰好按 `Θ/n` 线性平移**，偏差 < 1e-9 相对、且无二次项。

**零阶矩装的是 gauge 压力，不是绝对压力**（ 追加，Lead 裁定）：

```
Θ   = n + p'/cs²          # n = eqRefDensity = 环境压力对应的零阶量 Θ_abs
Θ'/Θ_abs = Δp/p_abs = 9.87e-4      # 1 atm 下 100 Pa
```

`eqSplit: pressure` 初始化后若 `Θ/n > 1e3` ⇒ `init_simulation` **响亮失败**
（`AxialEvolution._check_pressure_arm_gauge`，`src/LBM/LBM_ax/_evolution.py`；阈值是参考态判据、不是旋钮：
gauge 为 `1 + O(1e-3)`、1 atm 环境载体为 `O(1)`、绝对压力泄漏为 `≥ 1e3`）。理由见 §8.19 19)(f)：绝对压力装进
零阶矩后，每个闭合都把残留 `Θ−n` 当成 `0.5·at_static·(Θ−n)/n` 的假速度（4811 档 = 1603，物理只有 6.3e-3）。

夹具参数**由物理反推**的可复现算法（`scripts/experiments/ax_pressure_h1_darcy.py` 的 `GAUGE` 段，
脚本里有一行注释与此同步；数字只是这台机器的夹具，算法才是契约）：

```
u_ref = dx/dt                            # LU 参考速度（不是物理入口速度）
rho_u2 = rho_phys * u_ref**2             # 压力尺度 [Pa]
dp_lu = dp_phys / rho_u2                 # 物理压差 → LU 压力
n = dp_lu / cs2                          # 载体：把压差装进零阶矩的 Θ 当量
theta_out = n                            # 出口 gauge：Θ/n = 1
dtheta_per_cell = (dp_lu / L_LU) / cs2   # 每格 Θ 落差（gauge 下与 n 无关）
vz = dp_lu / (beta * L_LU)               # Darcy 反推的面速度
```

本机夹具：`dp_phys = 100 Pa` ⇒ `dp_lu = 1610.3`、`n = 4829.98`、`dtheta_per_cell = 120.75`、
`vz = 6.2751e-3`。真实工况的 `Θ_abs = p_abs/(cs²·rho_u2)` 比它大 `p_abs/Δp ≈ 1013` 倍，所以 100 Pa 的
gauge 落幅是 `Θ'/Θ_abs = 9.87e-4`；两条路给同一个物理点，差别只在参照系（§8.19 19)(b) 的齐次性论证）。

## 1 前提更正：`032820ea^` 不是恢复起点

任务书要求「从 `git show 032820ea^:src/LBM/LBM_ax/_flow.py` 等恢复」。**这条前提是错的**，实测：

```
git log -S "_geq_split"   --oneline   # 只命中 032820ea
git log -S "eqRefDensity" --oneline   # 只命中 032820ea
git log -S "_mom_divisor" --oneline   # 只命中 032820ea
git show 032820ea^:src/LBM/LBM_ax/_flow.py   | grep -c eq_split   # 0
git show 032820ea^:src/LBM/LBM_ax/_core.py   | grep -c _p_eq_rho0 # 0
git show 032820ea^:src/LBM/config/_config_loader.py | grep -c eqSplit # 0
```

`032820ea` 里这些符号只出现在文档（`docs/audit/ax_reaudit/{README,flow,energy}.md`、
`docs/devlog//.md`、`tools/consumers.txt`）与**测试**中；`git stash list` 的两个 stash
（`preserve-main-worktree-before-pyrolysis-fastforward`、`before-develop-sync-20261023`）也不含 `eqSplit`。
⇒ 压力臂**从未被提交**，它是审计前工作树里的一份未提交 feature，被审计时删除。
本次实现是**按审计文档记录的公式重写**，并沿用旧字段名 `_p_eq_split_pressure` / `_p_eq_rho0`
（`docs/audit/ax_reaudit/deadformats.md:64`、`energy.md:46` 记的正是这两个名字）。

## 2 S0 无量纲化

### 2.1 格子与物理尺（母腿 `benchmarks/park3_ax/corr_u01/ax_T879_corr_u01.yaml`）

| 量 | 值 | 说明 |
|---|---|---|
| `dx` | 1.0e-3 m | `spaceControl.DX` |
| `dt` | 2.5e-3 s | `timeControl.DT`（5e-3 时 tau=2.10 曾 NaN@261） |
| `u_ref = dx/dt` | 0.4 m/s | 格子速度单位 |
| `ρ_phys` | 0.388 kg/m³ | 101325 Pa、879 K、M=28 g/mol |
| `ρ_phys u_ref²` | 0.0621 Pa | **压力单位**（不是 1 atm） |
| `c_s`（格子） | 0.5774 | `= u_ref/√3`（以 `u_ref` 为单位） |
| `μ`（879 K） | ≈ 4.2e-5 Pa·s | Sutherland |
| `U`（入口） | 0.010 m/s ⇒ `u_LU = 0.025` | |
| `L` | 0.0127–0.0254 m（球半径/直径） | |
| `K`（darcy-high） | 1/6e10 m² | `darcy: 6.0e10` |

### 2.2 压力量级与 `p_scale`

`p_scale = μ U L / K = 4.2e-5 · 0.01 · 0.0127 · 6e10 ≈ 3.2e2 Pa`（与任务书给的 ≈3e2 Pa 一致；
L 取直径 0.0254 m 时 6.4e2 Pa）。OF 的 47–139 Pa 落在同一量级 ⇒ 需要的压差是「物理压差 / ρ_phys u_ref²」：

```
p_LU = p_phys /(ρ_phys u_ref²)      140 Pa ⇒ 2.25e3
```

对照两种载体的读数：

- **密度臂**：`p_lat = c_s² ρ_lat` ⇒ 要 140 Pa 得 `ρ_lat ≈ 6.8e3`（旁证：仓库旧调查给 2.7e4，
  差 4 倍来自 ρ_ref 取法）。这就是「Ma² 锁」：`ρ_lat` 同时是质量，`Δρ/ρ ~ Ma²` 把压差压死。
- **压力臂**：0 阶矩 `Σf = rΘ`、一阶矩 `Σe f = r·n·u`，`p_LU = c_s² Θ ⇒ Θ = 3 p_LU ≈ 6.8e3`
  ——**注意 Θ 的幅值与密度臂的 ρ_lat 同量级**。压力臂改变的不是「Θ 有多大」，而是
  **「谁跟谁耦合」**：0 阶矩（压力）与一阶矩（动量 `n·u`）解耦，所以质量源不再顶起密度、
  定常解是严格的 `∇·u = 0`（见 §4）。这一点必须写清楚，否则会误以为压力臂能改善 f32 条件数。

### 2.3 换算链（已钉死的部分）

```
Θ = p_LU / c_s² = 3 p_LU                    （格子；与 n 无关）
p_phys = c_s² · ρ_phys · u_ref² · Θ         （= 0.0207 · Θ Pa）
动量读数 = n·u（P1 门逐值验证 Σe f/r = n u）
```

### 2.4 未钉死：`eqRefDensity`(n) 的物理语义（**S0 的唯一缺口**）

代码里的矩是 Lei & Luo (2021) eq. 21 的 m/n split：`Σf = rΘ`、`Σe f = r n u`、
`Σee f = r[Θ c_s² δ + n uu]`。由此写出的方程是

```
∂_tΘ + n∇·u = 0,        ∂_t u = −(c_s²/n)∇Θ + ν∇²u + a
```

两条读法都能自洽，但**对 n 的作用给相反结论**：

- 读法 A（0 阶矩即密度、n 只是速度系数）：`p_phys ∝ Θ/n` ⇒ 定常 Θ ∝ n，f32 噪声
  `ulp(Θ)/(n u)` 与 n 无关 ⇒ **n 不改善条件数**。
- 读法 B（m = p/c_s²、n = 常数参考密度）：`p_phys = c_s²ρ_phys u_ref²Θ` ⇒ Θ 与 n 无关，
  f32 噪声 ∝ 1/n ⇒ 大 n 改善条件数，但同一时刻压力梯度项被 1/n 削弱 ⇒ n 不是自由旋钮。

冒烟实测的启动幅度 `Θ_max(step 1) = 13.98 @ n=519` 与 `1.75 @ n=30`（同向 ∝ n，且
`n u/c_s = 22.5` / `1.30`）**支持 `n·u/c_s` 这一项存在**，但不足以在两读法之间判决。
判决实验写进 §8-H1（一条已知 Δp 的定常 Darcy 腿，量 `Θ`/`u`/`Δp` 三点闭合）。

> **撤回**：本任务早期的报告草稿里写过「挑 `eqRefDensity ≈ sqrt(3p_LU/u) ≈ 519` 能把 f32 动量噪声
> 降 ~100×、f 的两半可比」。该说法建立在 `Θ = 3p_LU/n` 的错误换算上，**已撤回**；
> 现在的门（`test_p3_the_two_books_and_the_open_n_question`）只断言算术事实并把 n 的问题标成 open。

## 3 S1 一套账：站点清单与门

### 3.1 六个站点（行号绑 HEAD `9b054896`，`src/` 内容与 `fb0f7674` 相同）

| # | 站点 | 位置 | 改动 | 依据 |
|---|---|---|---|---|
| 1 | 源项动量半边 | `src/LBM/LBM_ax/_flow.py:746`（`_source`，split 分支 `:753`） | split 臂改用 Guo(2002) 形状 `S_k = r w_k[3(e−u)·F + 9(e·u)(e·F)]`，`F = n·at` ⇒ `ΣS = 0`、`Σe S = r n at` | 审计 D7(a) |
| 2 | 多孔拖曳 / seed 分支 | `_flow.py:380-560`（`_acceleration`）、`:607-700`（`_acceleration_at_velocity`） | **审计后无改动**：拖曳 `β = ε ν dc` 是单位质量量（`nu_lu` 已是运动学粘度），seed 重构 `_radial_recon` 只作用在速度上，两处都没有 `/ρ` | 读码 + `_porous_momentum_seepage` 分支 |
| 3 | IBM 反力 | `_flow.py:403`、`_flow.py:674` | `f_ibm/ti.max(rho, EPS)` → `f_ibm/ti.max(self._mom_rho(rho), EPS)` | 审计 D7(b) |
| 4 | 速度限幅判据 | `src/LBM/LBM_ax/_collision.py:28-55`（`limit_velocity_axial`），调用 `_flow.py:2222` 附近 `ab_macro_from_G` | **无改动**：限幅吃的是已重构出的物理 `u`，没有 `/ρ` | 审计 §2.4 |
| 5 | 外力 | `_flow.py:589`（`_ext_acc`）；热压 `_flow.py:619`（`_thermal_pressure_acc`） | `_ext_acc` 纯加速度无 `/ρ` ⇒ 无改动；`_thermal_pressure_acc` 曾把 `rho` 当质量密度，改签名收 `rho` 并用 `_mom_rho` 取载流子（ax 里 `thermalPressure` 已被 loader 拒，属死路径但保留一致性） | 审计 D7(b) |
| 6 | **z 面 Zou-He 闭合（审计清单外的第六站点）** | `_flow.py:2397/2399/2405`（j=0 入口）、`:2427`/`:2440`（j=0 出口）、`:2466/2468/2474`（j=nz−1 入口）、`:2485`/`:2498`（j=nz−1 出口） | 一阶矩改用 `mrho = self._mom_divisor(r, rho_bc)`：`D = mrho·u0r_bc − (H1−H3)`、`u_face = ±C1/mrho`；速度入口保留 `mz = mrho·u0z_bc` 并把质量解改为 `rrho = (已知和) ∓ mrho·u0z_bc`（不再除 `1∓u0z`） | §5 冒烟发现 |
| + | 均衡 / 除数 / 宏恢复 / 注入 / 质量密度 | `_flow.py:119-152`（`_geq`，split 分支 `:139`）、`:156`（`_mom_rho`）、`:179`（`_mom_divisor`）、`:712-745`（`_macro_local`，`:721`）、`:1245-1259`（`ab_inject_pyro_mass`，`drho_local *= n`）、`src/LBM/LBM_ax/_core.py:364`/`:377`（字段）、`:1221`+`:1315`（`_rho_phys` 压力臂返回 `P0/(R T)`：Θ 不是质量） | — | 旧臂字段名沿用 |

loader：`src/LBM/config/_config_loader.py:974` 的 `_load_eq_split` 由墓碑改为活实现（调用点 `:825`）。
契约（每条都有门）：

- 两键都缺 ⇒ no-op（**默认臂逐位不变的前提**）；
- `eqSplit` 必须是字符串且取 `density` / `pressure`（忽略大小写、去空白），否则 raise 并点名两个合法值；
- `density` 臂里给 `eqRefDensity` ⇒ raise（会被静默忽略，R16）；
- 非 ax（`lb` 没有 `_p_eq_split_pressure`）⇒ raise 点名是 LBM_ax 的旋钮；
- `pressure` 臂：`eqRefDensity` 缺省 1.0，必须是有限正数（`nan`/`inf`/≤0/>1e12 全 raise）；
- `pressure` 臂 + `collision: mrt` ⇒ raise（`_mrt_source_moments` 仍用本地 `ρ` 建闭式）；
- `pressure` 臂 + `streaming: aa` ⇒ raise；
- `pressure` 臂 + `pyroVolumeProjection` ⇒ raise（那是全局椭圆求解，用户已否决）；
- 装载成功时 log 一行物理读数口径（Θ 的含义、`p` 的换算、`rho_Bc 1.0 = Θ_out` 的 Dirichlet 压力语义）。

### 3.2 门与读数

`tests/axisym/test_ax_pressure_format.py`（新增，11 腿，纯 CPU）+
`tests/axisym/test_ax_eqsplit_tombstone.py`（**改写**：R86 翻极性但保留文件名，因为
`docs/devlog//.md:93`、`docs/design/ax_benchmark_lessons.md:30,165`、
`docs/audit/ax_reaudit/README.md:89` 都按这个名字链接它；16 腿）：

```
.venv\Scripts\python.exe -m pytest tests/axisym/test_ax_pressure_format.py \
    tests/axisym/test_ax_eqsplit_tombstone.py -q
27 passed, 1 warning in 12.24s        #，CPU 道，HEAD 9b054896 + 工作树改动
```

门的内容（每条都在真 kernel 上取矩，不是复写公式）：

- P1 矩恒等式：密度臂 `Σf=rρ`、`Σe f=rρu`；压力臂 `Σf=rΘ`、`Σe f=r n u`、
  `Π = r[Θ c_s² δ + n uu]`；反例腿证明「错用 `rΘ` 作除数」会读到 `u·n/Θ` 倍（本算例 ≈40×）；
  多孔 `scale` 只放大 `n uu` 一项。
- P2 源项矩：密度臂 `ΣS = 0`（atol 2e-6）、`Σe S = rρ·at`；压力臂 `|ΣS|/(r n|at|) < 5e-6`、
  `Σe S = r n at`（rtol 3e-5）；**反例腿**把源项写回密度形状，断言读出 `ΣS = 3r(at·u)(n−Θ)` 的
  解析值（rtol 1e-7）且幅值 >5e-2 ⇒ 判据有牙。
- P3 一套账：`_mom_rho`/`_mom_divisor` 唯一入口；源码扫描器 `_site_faults` 钉住 6 个站点的
  特征串（含第六站点：`mrho = self._mom_divisor(r, rho_bc)` 必须出现 2 次、
  `D = mrho * u0r_bc - (H1 - H3)` 2 次、两个 `u_face` 串、`mz = mrho * u0z_bc` 2 次、
  两个入口质量解串），并有「0 读数 = 故障」的牙（`len(flow)>50_000 and len(core)>50_000`，
  实测 `_flow.py` 144733 字符、`_core.py` 89172）。
- P3 种回（R62）：先在内存里把 4 个站点逐个改回旧形状（除数→`r * rho`、Guo 项→`0.0`、
  注入的 `n` 因子→`pass`、`u_face` 的 `C1/mrho`→`C1/rrho`），每条都必须让扫描器报红；
  **活性先说**：未改的原文必须零故障。
- P3 两本账算术（含明确标注的 open 问题）：`p_LU = c_s²Θ` ⇒ 140 Pa 要 Θ≈6.8e3（与 n 无关）；
  `f32` 噪声 `ulp(Θ)/(n u)` 与启动幅度 `n u/c_s ≈ 22.5 @519` 的算术。

**真源码种回（比内存版更硬，已还原）**：把 `src/LBM/LBM_ax/_flow.py` 的
`return r * ti.cast(self.LBM._p_eq_rho0, ti.f32)` 改成 `return r * rho`，
`pytest -k "p3_the_four_sites or p3_mutation"` ⇒ **2 failed, 9 deselected**；还原后
`sha256 = 3776EF97993D56D710A263D84C46636896A91C0B0D60793ED1C605016A9A7CA8`（改前=改后）。

### 3.3 默认臂（`eqSplit` 缺省 / `density`）逐位不变 —— R69 证据

母腿 `benchmarks/park3_ax/epsfit/ax_T879_epsfit_e0.54.yaml`（DX 1e-3、DT 5e-3、
53×300=15900 格、arch cuda、化学+辐射+pyro 全开、`pressureEvolution: true`）。
派生 200 步配置用文本手术（`_tmp/derive_verify_cfgs.py`：`endTime 500→1.0`、
`checkpoint.interval 50.0→1.0`、`sampling.interval 5.0→0.5`、四个输出目录改到
`runs/pfverify_{work,head}_*`）。基线树 = `git archive -o _tmp\head.tar HEAD src` +
`tar -xf ... -C _tmp\ab_head`（119 个 .py）。

| 对象 | 工作树 | 基线树 |
|---|---|---|
| 进程退出码 / 墙钟 | 0 / 20.5 s | 0 / 20.4 s |
| progress 行 | `{"step": 200, "t": 1.0050000000000001, "vmax": 0.05972255766391754, "tmax": 879.0000110864639}` | **同左** |
| `step_0000000.npz` | `ca6faac53ff1962ece2cda61eb2162f5e84cec2ec707f815a2d54b48c52ec9a7` | **同左** |
| `step_0000200.npz` | `a4306c27f85f04e92be9c1eee95d0b1c5233d4c13450240bdf845be1b94f08a7`（1779347 B） | **同左** |
| 14 个 sampling CSV | 全部相同 | **同左** |

14 个 CSV 的哈希（工作树 = 基线树，逐个 `Get-FileHash`）：

```
char_center_point          be3b6557b28c62fb614cd2fd7c6682940fcbb3344ab4ceba5095bdd37b20acaa
char_S_global_integral     2935a1b602decc0eb9570d47b2fe9d5c8e36d3645463b7b7e99da32e93bcdc9c
inter_center_point         3d4ae35adad01ac9c90c4ff4753e379ab113285036c3e6bf58f09c6275894cf2
intermediate_S_global_intg de1853eb3151006ba2cbb1230fa9f2eadff9e6610ca3d4d7a34af88f0a137bb3
syngas_outlet_outlet_flux  a71c50397c329636f33e3aedd6066dc09883e1955955338551b04163812616ba
syngas_S_global_integral   2331e4b911140bb0d3b29a583c4c5647bce7f21cbd9538e3fa7d09fdad681958
tar_outlet_outlet_flux     2cce33f134e4bcb56e8ad19a3939e2c0b9fe1d758223b6bc4d0ff31d7fde5802
tar_S_global_integral      435d542b3a023fe573fa96d52c83009fc1b5d67df5c4ac00e630123c1ef5adf3
TF_center_point            c800f198183bcde8f0c7a12a69b38240669392bd626f5d850481a45703edceee
TF_surface_point           301de00e3a21a334f5a2cd4207e38628ed1b9b625042722607062593a4e2f033
TS_center_point            b2a10cfd0c2a88d3cbcbf9e5280e6e12dc0b0bfcdbc6421a00cf413765cbdc68
TS_surface_point           51467f97feac54c96c276a33df7affa27b40d9076c82bed661397becbc7f49e7
wood_center_point          2bb79acfc187c4e41fecac4ca4259213acd6b571313f68861b40996020d5f108
wood_S_global_integral     fa5c7dcbf89e4bfda7303fc6c589ddef4c0df9c8faadec088584654ce52efa58
```

补充：`scripts/experiments/ax_bitwise_ab.py` 的 8 条 inert 腿（CPU 小夹具、200 步、按场
`rho/v/TF_S/TS_S` 取 sha256 前 16 位）里 7 条两树相同 —— thermal only `8015800e5a6b78a6`、
chem zero rate `eaab193ce72a3fd5`、chem burning `e1edd1cb7703ac37`、poro darcy `5d0f26ff1318ae1b`、
poro+chem burning `00086f7e4de5fa5b`、openz thermal `e6ed41444e502ee7`、
openz+chem burning `8a268675c2037fc5`；第 8 条 `AA thermal` 在**两棵树**上都以 0xC0000005 崩
（同一进程里 ~9 个 Taichi solver 的机器上限，R60）⇒ **AA 腿的逐位性未验证（SKIP ≠ 绿）**。

## 4 S2 带质量源时的可解性（Yuan et al. 2019 的「modified pressure」）

压力臂的 0 阶矩平衡（`ab_inject_pyro_mass` 往 `G_buffer` 加 `r·drho_local·w_k`，故
`ΣG = r·drho_local`）：

```
∂_tΘ + n∇·u = n·σ_lat,        σ_lat ≡ drho_local = σ_phys·dt/ρ_phys
```

定常（`∂_tΘ = 0`）⇒ `∇·u = σ_phys/ρ_phys`，**正是 OF 的 `div u = ṁ/ρ_g`**；同时
`Θ` 的定常值由出口的 Dirichlet 压力（`outlet_pressure` 的 `rho: 1.0` ⇒ `Θ_out = 1`，
压力臂里这是**按压力**规定的 BC，不是密度）锚定，因此 **`p` 不线性漂移**。

这正是纯压力基单分布 LB 的缺陷（文献 #4：`p` 以 `−c_s²σ` 速率漂移）被 Yuan/Chai/Wang/Shi 2019
那条源项修掉的内容：**源项必须同时进 0 阶与 1 阶矩，且用同一个载流子 n**。本实现里：

- 注入的形状 `ΣG = r·drho`（各向同性、`Σe G = 0`）⇒ 只进 0 阶矩 ⇒ 恰好就是「质量源」；
- `drho_local` 乘 `n`（`_flow.py:1259`）⇒ `ΣG = n·drho_lat` ⇒ 定常 `∇·u = σ/ρ_phys` 而不是 `σ/(nρ_phys)`；
- **没有任何钳位**（不靠 `max(Θ, ·)` 或限幅救场）。

推导细节：`drho_lat = σ dt/ρ_phys`（`pyro_lattice_increment` 的三条分支：`local` / `reference` /
`fixed`），于是 `n·drho_lat = n σ dt/ρ_phys`；而格子散度 `∇_LU·u_LU = dx σ/(u_ref ρ_phys)`，
两者相差 `n` 倍 ⇒ 必须乘 n，否则定常散度差 n 倍（旧臂正是漏了这一处之一）。

## 5 S3 200 步冒烟：失败形态与两个根因

### 5.1 设置

`_tmp/derive_smoke_cfg.py` 从 `benchmarks/park3_ax/corr_u01/ax_T879_corr_u01.yaml`
派生（**只加** `eqSplit: pressure` + `eqRefDensity: <n>` 两行，插在 `  eos: compressible` 之后；
`endTime 500→0.5` = 200 步；checkpoint 0.5 / sampling 0.25；目录 `runs/pfsmoke_*`）。
配置落在 `_tmp/pressfmt_smoke.yaml`（**不进 `configs/`**，那份 scratch 已移走）。
CLI：`$env:PYTHONPATH=(Resolve-Path 'src').Path; .venv\Scripts\lbm.exe -c <cfg> --skip-preflight`
（venv 的 `lbm.exe` 指向另一个 checkout `D:\yzs\lbm\src`，不设 `PYTHONPATH` 会跑错树）。
`-k` 预检 PASSED；200 步墙钟 19.7–43.8 s（RTX 4060 Laptop，Taichi 1.7.4，py3.12.13）。

loader 读数（`_tmp/pfsmoke.log` 实测）：

```
Carrier split: PRESSURE arm -- zeroth moment = Theta = p/cs^2, momentum carrier = eqRefDensity = 519.
Physical readout: p = cs^2 * rho_phys(T) * u_ref^2 * Theta / rho0 (+ gauge);
a rho_Bc of 1.0 on outlet_pressure is Theta_out = 1, i.e. a Dirichlet pressure.
darcy = 6e+10 m^-2 gives an upper-bound drag rate beta = nu_lu*dc_lu ~= 1.0e4
  (nu_lu = 0.1667, dx = 1e-3, DT = 2.5e-3, dc_lu = 6e4)
```

### 5.2 读数（n=519）

| 量 | 200 步 |
|---|---|
| 退出码 | 0 |
| progress | `{"step": 200, ..., "vmax": -1e10, "tmax": 879.00001}`（`-1e10` 是 NaN 哨兵） |
| `G_0..G_8` / `G_buffer` | 全 NaN（16200/16200） |
| `rho`（Θ）场 | 全 EPS=1e-12（地板） |
| `v` | 32400/48600 非有限（3 个分量里 2 个） |
| `TF_S` | 15847/16200 非有限 |

逐步骤诊断（`_tmp/pfsmoke_diag.yaml`：10 步、`log interval 1`、每步 checkpoint）：

| step | vmax | Θ_max（位置） | 首个非有限 |
|---|---|---|---|
| 1 | 0.300（= `VELOCITY_LIMIT`，限幅已经进场） | 13.98 @ (i=1, j=0) | — |
| 2 | — | — | `i=0..2, j=298..299`（**出口近轴列**） |
| 3 | — | Θ 在轴行被地板到 1e-12 | T 也开始坏 |

### 5.3 根因 1（已修）：z 面 Zou-He 闭合是审计清单外的第六个「动量 = ρu」站点

四个 z 面 Zou-He 闭合（`open_z_missing_pop_bc`）用**同一个尺度** `rrho = r·rho_bc` 同时当
0 阶矩（质量）与 1 阶矩（动量）。压力臂里 `Σf/r = Θ` 而 `Σe f/r = n·u` ⇒
出口回读 `u_z = −C1/rrho` 被放大 `n/Θ` 倍（n=519、Θ≈1 ⇒ 519×），速度入口的质量解
把整个动量通量 `mrho·u0z` 直接加进 Θ。**修法**见 §3.1 第 6 行；修完 n=519 的首个坏格仍在出口近轴列，
但 `vmax` 首步不再来自 519× 放大（见根因 2）。

### 5.4 根因 2（未解）：轴行曲率 seed × n，与「Θ 的启动电平」

修完后 n=519 仍发散；把 n 降到 30（`_tmp/derive_diag_cfg.py` 重派生 diag 配置）后逐格 dump
（`_tmp/dump_cell.py runs/pfsmoke2_ckpt/step_0000001.npz ...`）：

| 格 | Σf | r | Θ=Σf/r | 备注 |
|---|---|---|---|---|
| (i=2, j=0) | 4.375e-3 | 2.5e-3 | 1.75 | ✓ 与入口闭合自洽 |
| (i=0, j=0) | **−3.958e-3** | 5.0e-4 | **−7.9** → 地板 1e-12 | 两个径向 pop 同时为负（`f[1]=−1.611e-3`、`f[3]=−1.500e-3`） |

原因：轴对称作格式的**原始**径向速度在轴行不是 0，而是 `−1/(6 r_lu)`（i=0: −0.333，i=1: −0.111）——
这是格子几何 seed。密度臂里它乘 `ρ≈1` 所以无害（`runs/pfverify_work_ckpt/step_0000200.npz` 实测：
轴行 `v_r ∈ [−1.15e-4, 1.67e-4]`，物理 `u_r≈0` ✓）；压力臂里它乘 **n**（`n/3 = 173 @519、10 @30`），
而 Θ 在启动时只有 ~1（出口 BC 钉 `Θ_out=1`）⇒ 轴行 pop 被 seed 支配 ⇒ Σf 变负 ⇒ 地板 ⇒ NaN。

也就是说：**当 Θ_启动 < n/(6 r_lu) 时轴行必然坏**。要跑 140 Pa 的腿，Θ 的定常值应到 6.8e3
（§2.2），远大于 seed；但**启动电平**只有 1，所以第一步就坏。三个候选修法（§8-H2/H3/H4）。

### 5.5 失败/成功判据（写死，下次冒烟按这个判）

成功（S3 通过）：
1. 200 步全有限：`v`、`Θ`、`TF_S` 无 NaN/Inf；
2. `|v|max ≤ 2·u_in = 0.05`（物理入口 0.01 m/s，允许 2× 过冲），`Θ ∈ (1e-3, 1e6)`；
3. 轴行 `Θ(0,j)` 与 `Θ(1,j)` 相对差 < 5%（轴行不再被 seed 支配）；
4. `Σf/r` 与 `Θ` 场逐格闭合（同一 kernel 内两边都算，误差 < 1e-5 相对）；
5. 出口流量与入口流量差 < 1%（`Σ_massflux` 口径见 R30，环体积加权）。

失败：报**首个非有限步 + 首个坏格坐标 + 各量级**（本次已按此格式报：step 2、`(0,0)`、(i=0..2, j=298..299)）。

## 6 复现命令

```powershell
# 门（CPU 道，~12 s）
.venv\Scripts\python.exe -m pytest tests/axisym/test_ax_pressure_format.py `
    tests/axisym/test_ax_eqsplit_tombstone.py -q

# 默认臂 200 步逐位 verify（工作树 vs 基线树；基线树用 git archive 展开）
$env:PYTHONPATH = (Resolve-Path 'src').Path
.venv\Scripts\lbm.exe -c configs\my_case.yaml --skip-preflight            # runs/pfverify_work_*
$env:PYTHONPATH = (Resolve-Path '_tmp\ab_head\src').Path
.venv\Scripts\lbm.exe -c _tmp\pfverify_head.yaml --skip-preflight         # runs/pfverify_head_*

# 压力臂 200 步冒烟（≤2 min GPU）
$env:PYTHONPATH = (Resolve-Path 'src').Path
.venv\Scripts\lbm.exe -c _tmp\pressfmt_smoke.yaml --skip-preflight
```

> 运行纪律：`lbm.exe` 的 `LBM` 来自 editable install（`D:\yzs\lbm\src`），**必须**显式设
> `PYTHONPATH`；`make verify` 是依赖自检不是算例 runner；`vtk/checkpoint/sampling` 的 `interval`
> 单位是**物理秒**。

**本次实际跑过的验证集（R59 口径：道次 + 通过数 + 树）**

| 命令 | 读数 |
|---|---|
| `pytest tests/axisym/test_ax_pressure_format.py tests/axisym/test_ax_eqsplit_tombstone.py -q` | **27 passed**, 12.2–12.5 s（快道，CPU，工作树 = HEAD `9b054896` + 未提交改动） |
| `pytest tests/axisym/test_ax_porous_momentum_book.py test_ax_format_hygiene.py test_ax_tf_outlet_q4_closure.py -q` | 10 passed, 47 deselected（快道；deselect 的是 slow/sweep 腿，**未跑**） |
| `pytest tests/misc/test_no_shadowed_definitions.py -q` | 2 passed（R12） |
| R17 直接扫描四个改动文件 | 无 `from __future__ import annotations` + ti 装饰器共存 ⇒ 合规 |
| `scripts/check_syntax.py` / `ruff check <改动文件>` / `scripts/check_doc_links.py` | Syntax OK 0 error；ruff All checks passed；doc-links 202 files、589 unique，无新增缺失 |
| 默认臂 200 步 verify（§3.3） | npz×2 + 14 CSV 全同 |
| **`pytest tests/axisym -q`（整目录快道）** | **跑到 20 min 未收敛，已终止（SKIP ≠ 绿）**——整目录里有真实的多 solver 夹具，建议 lead 用 `scripts/run_tests_serialized.py` 分模块跑 |

## 7 改动清单（未提交）

```
git status --porcelain
 M docs/INDEX.md
 M src/LBM/LBM_ax/_core.py
 M src/LBM/LBM_ax/_flow.py
 M src/LBM/config/_config_loader.py
 M tests/axisym/test_ax_eqsplit_tombstone.py
?? docs/audit/ax_reaudit/pressure_format_arm.md
?? tests/axisym/test_ax_pressure_format.py
（另有本任务开始前就存在的未跟踪文件：_tmp_cellvol_census.txt、_tmp_commit_msg.txt、
  benchmarks/park3_ax/{eps_nofit,leak_test,proj_879}/、
  scripts/experiments/ax_{eps_nofit,leak_test,proj_879}_leg_maker.py、
  scripts/experiments/ax_vs_of_channels.py、docs/audit/.../lowmach_pressure_formats.md）

git diff --stat
 docs/INDEX.md                             |   3 +-
 src/LBM/LBM_ax/_core.py                   |  40 ++++++++
 src/LBM/LBM_ax/_flow.py                   | 156 ++++++++++++++++++++++++++----
 src/LBM/config/_config_loader.py          | 136 ++++++++++++++++++++------
 tests/axisym/test_ax_eqsplit_tombstone.py | 122 ++++++++++++++++++-----
 5 files changed, 387 insertions(+), 70 deletions(-)
（未跟踪的两个新文件：报告本身 + tests/axisym/test_ax_pressure_format.py）
```

## 8 下一步（按优先级；给 lead 排期用）

**H1（已做，判决落在 §8.1）：一条已知 Δp 的定常 Darcy 腿判决 n 的物理语义。**
夹具与靶值见 §8.1。判决结果：**语义按读法 A 钉死（解析约束 `P_p·n = ρ_phys u_ref² cs²`），
但数值腿被轴行缺陷卡住**（密度臂同夹具干净、压力臂第 1 步就出限幅器）⇒ H1 的数值部分并入 H2。
**判决后不要再基于 `eqRefDensity` 做参数建议**：§8.1 证明它不改善 f32 条件数。

### 8.1 H1 判决读数（ 实测，读法 A 成立）

**夹具**（`scripts/experiments/ax_pressure_h1_darcy.py`）：ax 管道 `NR=6`、`NZ=41`（L = 40 mm），
`DX=1e-3`、`DT=2.5e-3`、879 K N₂（`ρ_phys=0.3882`、`μ=4.15e-5` ⇒ `ν_LU=0.2673`）、`ε=0.4`、
`darcy-high 6e10`、入口 `u_z = 1 mm/s`（`u_LU=2.5e-3`）、出口 `Θ` Dirichlet；IC 用解析定常线性
`Θ` 剖面 + 均匀 `u_z`。解析靶：`β = ε·ν_LU·dc_LU = 6414`、`ΔΘ = n·β·u_LU·L/cs² = n·1924.27`、
物理 `Δp = ε μ dc U L = 39.84 Pa`（与 n、DT 无关）。

| 读数 | 结果 |
|---|---|
| IC 自洽（n=1，生产 DT） | `Σf/r = Θ` 闭合 `1.8e-7`；`Θ` = 1→1925 线性；`axis_vr = 0`；**`Δp_A = 39.84000055 Pa` = 解析靶** |
| 压力臂第 1 步 | `axis_vr = 0.2996`（≈`VELOCITY_LIMIT=0.3`）、face `u_z ∈ [−0.30, +0.30]`（入口规定 +2.5e-3）、`ΔΘ` 从 1924 掉到 1267 |
| 压力臂第 3 步 | `Θ` 全地板 `1e-12`；**NaN 在 step 3–10 之间** |
| **密度臂对照**（同夹具同 IC） | `axis_vr = 1.1e-4`（干净）；`ΔΘ` 同样掉到 1267、face `u_z` 同样 −0.3 |
| 压力臂 DT/10（`u_ref=4`） | IC 仍精确（`Δp_A=39.84`），`β=641.4`、`ΔΘ=19.24`，**第 1 步 `axis_vr=0.3`**、step 10 NaN |
| 自动 gauge（`Θ_out = 100·ΔΘ/cell`） | 生产 DT 取 `Θ_out=4811`、DT/10 取 `48.1`：**仍第 1 步 `axis_vr=0.3`**（且生产 DT 下 `Θ_max` 一步从 6735 跳到 8915、step 2 到 `9.35e5`）|

**语义判决（读法 A）**。设 `f_eq = r w (Θ + n(3eu + …))`（`Θ` 为 0 阶=压力载体，`n` 为动量载体），
矩给出 `∂_tΘ + n∇·u = 0` 与 `∂_t u = −(cs²/n)∇Θ + ν∇²u − βu`；定常 Darcy 平衡
`(cs²/n)∇Θ = βu` ⇒ `ΔΘ = n β u L_LU/cs²`（∝ n，代码如此）。要求它与物理 `Δp = ε μ dc U L` 一致，
令 `p_phys = P_p·Θ`、`u_phys = u_ref·u`，得到**唯一**约束

> `P_p · n = ρ_phys · u_ref² · cs²`  ⇒  **`p_phys = cs² ρ_phys u_ref² Θ / n`（读法 A，n 在分母）**，
> `Θ_steady = 3 n p_LU`（`p_LU = Δp/(ρ_phys u_ref²)`）。

读法 B（`p = cs² ρ u_ref² Θ`）会给出 `Δp ∝ n`（n=519 时差 519 倍）⇒ 物理不可能，作废。
上述 IC 读数 `Δp_A = 39.84 Pa` 与解析靶逐位一致，是读法 A 的第一个数值确认。

**随之的硬结论（H4 必须正面做，别再调 n）**。f32 条件数比
`Θ/(n u) = 3 p_LU / u_LU = 3Δp/(ρ_phys·u_ref·U)` **与 n、gauge 都无关**：

| 工况 | `u_ref = dx/dt` | `Θ/(n u)` | f32 相对噪声（`1.2e-7·比`） |
|---|---|---|---|
| 生产 `DT=2.5e-3`（Δp=100 Pa、U=1 mm/s） | 0.4 m/s | `1.9e6` | **~23 %**（不可用） |
| `DT=2.5e-4`（同物理工况） | 4 m/s | `1.9e5` | ~2.3 %（勉强） |
| 现冒烟工况（Δp≈24 Pa、`u_LU=0.025`） | 0.4 m/s | `2.9e3` | ~0.03 %（OK） |

所以「挑一个 eqRefDensity 把噪声降下去」**彻底作废**（此前 §2.4 的 519 说法据此撤回）；
唯一的旋钮是 **`u_ref = dx/dt`**（物理 `dt` 由化学/CFL 给死）⇒ H4 的三条路：`f64` 分布场、
压力变量换单位（存 `p/p_scale`）、或承认该工况在 f32 + 该 `dt` 下不可分辨。

**H1 的数值阻塞点（交给 H2）**：IC 精确而压力臂第 1 步即爆炸、密度臂同夹具干净 ⇒ 差异不在闭合
gauge、不在 `dt`、不在 Θ 幅值，而在**轴行**：轴对称格式的曲率 seed（raw `u_r = −1/(6 r_lu)`；
密度臂靠 `_drag_seed_compensation` 的 `a_r → −s` 精确抵消，实测 `axis_vr=1.1e-4`）在 split 臂下
不再自洽，第 1 步就把轴行推到限幅器，再经 z 面 Zou-He 闭合扩散到全域（`Θ` 一步 +4100）。

**复现**：`PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/ax_pressure_h1_darcy.py 1 20 pressure`
（`H1_DT` 换 DT，`arm` 传 `density` 得对照）。端到端门是
`tests/axisym/test_ax_pressure_format.py::test_g1_h1_steady_darcy_duct_reports_the_known_drop`，
当前 `xfail`（H2 修复后应转 `xpass` 并摘标记）。

### 8.2 Lead 验收指标 G1–G3 的门（ 指令）

Lead 给的三条物理指标已落成门（`tests/axisym/test_ax_pressure_format.py` 的 P4 段，纯算术核 +
一条端到端 xfail 腿，共 15 passed / 1 xfailed / 38 s）：

| 门 | 断言 | 现状 |
|---|---|---|
| **G1 压差能力** | 读法 A 下 `Δp=100 Pa` 对 `n ∈ {1,3,519}`、`DT ∈ {2.5e-3, 5e-3, 2.5e-4}` **不变**（rtol 1e-12）；读法 B 随 n 线性漂移 | ✅ 算术绿；端到端 **xfail** |
| **G1 gauge/条件数** | 生产 DT 逐格压降 193（`Θ_out ≳ 1.9e4` 才把闭合误差压到 1%，但噪声 ~90%）；DT/10 逐格 1.93 | ✅ 绿（把张力写死） |
| **G2 阻力能力** | `dc=6e10` ⇒ `β_LU = 6414`（生产 DT）/`641`（DT/10），显式 `1−β` 必炸、代码用 `1/(1+β/2)`；源码扫描断言隐式分母与 Guo 阻力行存在 | ✅ 绿；200 步不 NaN **未通过**（端到端 xfail） |
| **G3 速度量级** | Darcy 律：25 mm 上 100 Pa ⇒ `u = 1.6 mm/s`（**>1 mm/s**）；要 `<1 mm/s` 需 `L ≥ 40.2 mm` | ✅ 绿（写成断言，并写明"在 L≥40 mm 下成立"） |

**给 Lead 的一句话**：G1 的**读法**已判死（A），G2/G3 的**算术**已成立，但**三条都还跑不通端到端**
——不是量级问题，而是 H2 的轴行缺陷 + H4 的 f32 条件数；生产 DT 下压力臂 step 2–3 即 NaN。

**H2：Θ 的启动电平（最可能让冒烟过的一步）。** 轴行要 `Θ ≳ n/(6 r_lu)`。两个选项：
(a) arm-gated 让 `set_rho_unity` 播 `Θ_ref = max(1, n)`、并把 `set_rho_BC_value` 的配置值解释成
相对 `Θ_ref` 的倍数（`rho: 1.0` ⇒ `Θ_out = Θ_ref`，压力差骑在上面）；
(b) 把轴曲率 seed 放进质量账（`_geq` 的 split 分支给 seed 项用 Θ 而不是 n）——更正确但要重推
轴对称号均衡，且必须证明它不改压力方程。

**H3：初始 raw 速度一致性。** `init_flow_strict` 播的是 `v_raw = 0`（物理速度 0），而轴对称作格式的
静止 raw 状态是 `−1/(6 r_lu)`；密度臂靠 `ρ=1` 混过去（轴格物理解回 `u_r=+0.25` LU，已在文档里记着），
压力臂会把它乘 n。arm-gated 用 `strict_raw_velocity` 的逆映射播 IC，并在门里加「轴行 raw 一致性」腿。

**H4：f32 载体的前景。** 由 §2.2，Θ = 3p_LU ≈ 6.8e3 对 140 Pa 是**必须**的，而动量 `n u ~ 0.025`
意味着 ~2% 的 f32 相对噪声（ulップ(6.8e3)=5e-4）**在 m/n split 里无法靠调 n 消掉**（两读法都如此：
要么 Θ ∝ n 一起变大、要么 1/n 削弱压力项）。真要跑 10²–10³ Pa 的长腿，需要正面对待这一点：
(1) 抬 `u_ref`（缩 `dt`/`dx` 组合，但要重核 τ 与 R20 的 `dt` 纪律）；(2) 压力变量换单位
（Θ 存 `p/p_scale` 而不是 `p/(ρ u_ref²)`）；(3) `f64` 分布场（显存 ×2，RTX 4060 上 15900 格没问题）。
**建议 lead 在 H1 之后先做 (2) 的纸面评估**——它不改 kernel 结构，只改 `_geq`/源项的乘数。

**H5：文档与收尾（lead 复核后）。** ①`docs/audit/ax_reaudit/README.md` 的 B4/C 段与
`deadformats.md` 里「压力臂 = 死格式」的结论需要加指路横幅（本报告是复活尝试，未决）；
②`CONTRIBUTING.md` §5 R46 提到 ax 无「温度→压强→流场」载体，若本臂转正需同步；
③`tests/axisym/test_ax_eqsplit_tombstone.py` 名字里的 `tombstone` 已名不副实（R86 只翻极性、
没改名是为了 doc-links），建议下一次改名时同步改三处 doc 链接；
④`_tmp/` 下的派生脚本（`derive_verify_cfgs.py`、`derive_smoke_cfg.py`、`derive_diag_cfg.py`、
`dump_cell.py`、`axis_row.py`）若要入库，按 R68 移进 `scripts/experiments/`。

### 8.3 H2(b) 诊断：轴行的零阶矩账每步多收 1/3（Lead 的「seed 进 Θ 账」已定位到具体账目）

Lead 的 H2(b) 方向（把 seed 写成 split 均衡形式、用 Θ 而不是 n 表达）**是对的**，本轮把
「哪一本账、差多少」量到了逐格级。两个新探针（都在 `scripts/experiments/ax_pressure_h1_darcy.py`，
`H1_UNIFORM=1` 杀掉压差、只留载流子）：

**探针 1：均匀 Θ 的管道（无压差、几乎无流动）也炸 ⇒ 缺陷与压差无关，纯轴行账。**

| 臂 | Θ 轨迹（4800 步 20 步，`Θ_out=4811`） | `axis_vr` | 20 步后 |
|---|---|---|---|
| **密度** | `[4811, 4811]` 恒定 | `9.7e-9` | `fin=True`，`u_z→8.7e-9` |
| **压力** | 4811 → **6414** → 3.9e5 → 3.2e10 → 2.3e20 → NaN | 第 1 步即 `0.3`（限幅器） | `fin=False`（step 10） |

**探针 2：第 1 步轴格（i=0，r=0.5dx）的分布账**（`_tmp/h1_dump.py`，两臂 IC 相同）：

| 量 | 密度臂 | 压力臂 |
|---|---|---|
| `ΣG`（= 走格后的 0 阶矩） | `2.4055` = **r·Θ**（守恒 ✓） | `3.2072` = **4/3·rΘ**（每步 +33 %） |
| pops k1/k5/k8（反射 trio） | `−1.6e-7 / −3.5e-4 / +3.5e-4` ≈ **0** | `0.2672 / 0.0668 / 0.0668` = **1× eq** |
| pops k3/k6/k7（其伙伴） | `0.5346 / 0.1333 / 0.1340` = **2× eq** | `0.8018 / 0.2004 / 0.2004` = **3× eq** |
| `u`（重建） | `(−9.7e-9, −2.9e-4)` | `(−0.300, −1.7e-7)` ← 限幅器夹住，未钳值 `−0.667` |

两个读数互相印证：轴行的几何源 `(1/3)/r_lu = 0.667`（r_lu=0.5）在压力臂里**没有被抵消**——它注入的
动量 `r·n·at_r = 3.3e-4` 除以 `r·n = 5e-4` 正好给出 `u0_r = 0.667`；同一份几何项在密度臂里被
`_drag_seed_compensation` 的 `a_r → −s`（`s = dx/(6 r_field)`）与 `_macro_local` 的
`+1/(6 r_lu)` 精确配平（实测 `u_r = 1e-8`）。反射本身（`_flow.py:1045-1064`）是**纯 index copy、
不动 r 权重**，所以缺陷不在反射，而在**几何项进入两本账时的载流子**：split 臂用 `n` 写进了动量账，
零阶矩（Θ）那一边没有对应的几何项 ⇒ 轴格每步多出 1/3 的 Θ ⇒ +33 %/步 ⇒ ~10 步发散。

**实现规格（H2(b)，两条，b1 最小、b2 彻底）**：
- **b1（最小）**：在 split 臂给轴行 `_source` 补几何零阶项，使轴行满足 `ΣG = rΘ`（残差 <1e-6 相对）；
  即把 `at_r` 的几何部 `(1/3)/r_lu·(1 − 2sf u_r/r_lu)` 的 **Θ 分量**单独以 `ΣS = −r·(…)` 形式写回
  （几何连续性项配平），而不是全部塞进 `Σe S`。判据门：`test_axis_row_theta_book`（新腿）——
  均匀 Θ、u=0、单步后 `|ΣG/r − Θ| < 1e-6·Θ`。
- **b2（彻底）**：把轴行 raw seed 写进 split 均衡本身（`f_k += r·w_k·Θ·[3 e_r·u_raw_seed]`），
  等价于密度臂 `_geq` 的 ρ 版 seed；改后必须重推轴对称号均衡并证明压力方程不变（否则就是 的「四站点各说各话」重演）。
- **验收探针（5 分钟判）**：`H1_UNIFORM=1` + 20 步，两臂：压力臂 `th=[Θ_out,Θ_out]`、
  `axis_vr < 1e-6`、`fin=True`；通过后再跑有压差的 200 步端到端腿（`xfail` 转 `xpass`）。

**本轮没有改内核**：缺陷是"账目配平"而不是一个乘数，未验证的改动会直接污染 §3.3 的逐位证据
（R69/R70）；我按 R62 先给门（判据可执行）再动 kernel。**H2(b) 的下一步是 b1 + 那条单步轴行门。**

### 8.4 H4'（压力用自己的单位）判决：**压力读数成立、动量条件数不成立**

Lead 方案：令分布载 `Θ̂ = p_phys/p_ref`，`p_ref = μUL/K ≈ 3.2e2 Pa`。先把量纲算清：

- 定义 `Θ̂ = Θ·K_p/p_ref`，其中 `K_p = cs² ρ_phys u_ref²/n` 是读法 A 的 Pa/Θ 系数
  ⇒ `Θ̂ = p_phys/p_ref`；`Δp=100 Pa ⇒ ΔΘ̂ = 0.3125`（O(1) ✓）。
- 均衡变 `f = r w (Θ̂ + C(3eu + …))`，**`C = cs² ρ_phys u_ref²/p_ref`**
  （= `(1/3)·0.3882·0.16/320 = 6.47e-5` 于 879 K 烟囱标尺）；力矩 ⇒
  `∂_t u = −(cs²/C)∇Θ̂ = −(p_ref/(ρ_phys u_ref²))∇Θ̂`，与物理 `∂_t u = −(1/(ρ u_ref²))∇p_phys`
  在 `p_phys = p_ref Θ̂` 下逐项一致 ⇒ **与读法 A 自洽（✅）**，且反演式简化成 `p = p_ref·Θ̂`。
- **压力分辨率**：`ulp(0.3125) ≈ 3.7e-8` ⇒ `3.7e-8·320 Pa ≈ 1.2e-5 Pa`（Lead 的判断 ✅）。
- **但动量分辨率不变**：两个矩的比值
  `Θ̂/(C·u) = (p/p_ref)/(cs²ρ u_ref² u/p_ref) = p/(cs² ρ_phys u_ref² u) = 3p_LU/u_LU`
  —— **`p_ref` 在比值里完全约掉**。生产工况仍是 `1.9e6`，f32 仍给 ~23 % 的动量噪声。
  ⇒ 单位归一化**解决 G1 的"报出 Δp"与溢出风险（Θ 1.9e4 → Θ̂ 0.31），但不解决 G3 的速度精度**。

**结论/建议**：H4' 值得做（G1 的读数质量、溢出、反演式都受益），但要**和以下之一同时做**才能拿到
亚 % 速度：①`f64` 分布场；②"压力本账 + 动量偏差本账"两分布；③承认该 `dt` 下不可分辨（抬 `u_ref`
= 减 `dt` 与化学/CFL 冲突）。我建议 Lead 排 **H4' + ①** 组合（f64 在 15900 格 ×9 上显存 ×2 可控），
而不是只做 H4'。文档口径也要同步：G1 判「与 DT/n 无关」仍成立，**附加条件**是「压力矩必须以
`p_ref` 归一化，否则 f32 条件数 ~1e6 不可用」。

**撤回（Lead 第二封裁定，覆盖本节结论）**：H4'（改 `p_ref` / 压力用自己的单位）**不需要做**。
`p_ref` 只是规范自由度（等价于重标 `n`），不改变任何规范无关量；"能不能读到 100 Pa" 本质是**浮点位数**问题
（f64 下 `ulp_rel = 1.9e-16`，`Δp/Θ` 相对量 4.8e-4 ⇒ 信噪比 1e12），**不是格式容量问题**。
原先「压力臂软 2e4 倍」的说法只适用于**密度臂**（`k` 定死在 `u_ref²/3` 的小尺度上）。仍需正面解决的只有
「速度能不能算准」——`Θ/(n u) = 3p_LU/u_LU` 与 `p_ref` 约掉、f32 下 ~23 % 动量噪声，只能靠 f64 + 两本账一致，
这条并入 b2 后继，不再单列 H4'。

### 8.5 b1 实验（轴行零阶几何项）：轴行账修好了，发散搬到 i=1 ⇒ 已回滚

按 Lead 裁定走 b1（先加门再动内核）。**两版都试了，两版都在 20 步探针上失败，已回滚**
（`git diff --stat` 回到 b1 前：`_flow.py` +156 行；密度臂位级证据于 10:11 重跑通过）。

**实现（均 arm-gated，密度臂乘 1.0 / 走 else 分支，逐位不变）**
- **v1 记账单位换算**：`i=1` 的径向 trio 流进轴行时按 `r_0/r_1 = 1/3` 改写
  （有限体积的口径换算；轴行 cell 的 `r_0 = dx/2`，`r_1 = 3dx/2`）。
- **v2 镜像闭合**：轴行改为「本格 `post` 镜像写两侧 + 吸收 `i=1` 的径向 trio」
  （轴线是几何对称面，径向 trio 不该从邻行带 3× 权重进来）。

**读数（uniform-Θ 探针，L=40 mm、DT=2.5e-3、Θ_IC=4811、NR=6/NZ=41；`H1_UNIFORM=1`）**

| 版本 | step1 轴行 `ΣG/r` | 相对 Θ 的误差 | `axis_vr` | 第 2 步爆的位置 | 20 步 |
|---|---|---|---|---|---|
| 原样（b1 前） | 6413.89 = **4/3·4811** | **+33.3 %**（与 4/3 预测逐位一致） | 0.30（限幅器） | 轴行 `i=0`：3.94e5（×61） | NaN |
| **b1-v1** | 4810.998 | **1.0e-7**（`closure_max_rel`） | 0.072 | **`i=1`：2.36e5** | NaN |
| **b1-v2** | 4810.998 | ~0 | 0.11 | **`i=1`：2.36e5** | NaN |

**判决**：b1 **确实修好了轴行的 0 阶账**（`ΣG/r = Θ`，误差从 33 % → 1e-7，单步门可过；轴行
`v_r` 从 0.30 → 0.072，也说明几何项在动量账里同样被部分配平），但**发散只是从 `i=0` 搬到 `i=1`**：
`i=1` 的几何项 `(1/3)/r_lu = 0.222` 仍是 O(0.1)，同一套 r-权记账错位在下一行重演。密度臂在
`i=1` 处同样有这个几何项却不炸，因为它的源项载流子就是 ρ（与 0 阶矩同量级，账自洽）。

⇒ **b1 的验收探针（20 步：Θ 恒定、`axis_vr<1e-6`、`finite`）不通过，按裁定回滚**。
⇒ 结构性结论（替代 §8.3 的 b1 推荐）：split 臂的几何项必须**同时**进两本账——Θ 尺度进 0 阶、
n 尺度进动量；任何单侧权重改写只能把误差推到相邻行。**建议直接排 b2 / H4 两本账**，并把现成的
`H1_UNIFORM=1` + 20 步探针（Θ 恒定 + `axis_vr<1e-6` + finite）作为 b2 的验收门。

### 8.6 H4' 成本代理：f32→f64 单步墙钟比（Lead 要求的先量一次）

真分支要把 `G_comp/G_buffer` 改成 `ti.f64`（需要给每个 kernel 局部量补 cast，未做）。本轮先用
同访问模式的代理内核量比值（53×300×9 = 15900 格 ×9 pop，200 步 ×3 次取最小，脚本 `_tmp/h4_cost_proxy.py`）：

| arch | f32 | f64 | 比值 |
|---|---|---|---|
| **cuda（RTX 4060 Laptop）** | 0.1058 ms/step | 0.0919 ms/step | **0.87×** |
| x64（CPU） | 0.1243 ms/step | 0.1683 ms/step | 1.35× |

**结论：远低于 Lead 设的 2× 阈值**，不需要回来讨论。GPU 上比值 <1 是因为该规模下内核是
发射/带宽受限（9 读 + 9 写/格），f64 的算术代价被摊掉；消费级 Ada 的 FP64 是 1/64 速率，但每格
碰撞只有 ~30 flop，仍远小于发射与内存开销，故**真步的现实上限估计 ~1.5×**。生产步墙钟基线：
200 步 ≈ 20.5 s（≈0.10 s/step，含碰撞/边界/采样），f64 只改两个场 ⇒ 预计总开销 **<2×**。
正式数字等 b2 落地时改字段类型后实测（届时报告本节换成真实读数）。

### 8.7 G4（静止精确不动点）诊断 + b2 推导落点

按 Lead 裁定先只做 G4（uniform Θ 静止不动点），**未改内核**。新增探针
`_tmp/g4_static.py`：无压差（`theta_out = 4811` 均匀）、**无过流**（入口 `bc_v = 0`、IC 速度 0）、
均匀 Θ、879 K N2、ε=0.4、`dc = 6e10`（`beta = 6414`）、NR=6/NZ=41、DT=2.5e-3；逐步打印
`Θ` 漂移、`|ΣG/r − Θ|/Θ`、一阶矩残差 `|Σe G − r·carrier·u|/(r·carrier)`、`axis_vr` 与有限性。

| 臂 | step1 Θ 漂移 | 后续轨迹 | `axis_vr` | 一阶矩残差 | 有限 |
|---|---|---|---|---|---|
| **密度** | `1.015e-07` | 恒定 `1.015e-07`（4 步） | `1.9e-8 → 4.9e-8` | `0.333`（= raw seed `−1/(6r_lu)`，**按设计**） | ✓ |
| **压力**（n=1） | `3.333e-01` | step2 `8.10e+01`、step3 `6.60e+06`、step4 `4.79e+16` | `0.30`（限幅器） | `3.3e-1 → 1.6e+03 → 3.9e+05` | ✓（未到 NaN，但已爆） |

**判决 1（阻止 G4 以当前形式成立的前提问题）**：Lead 的 G4 阈值「Θ 相对漂移 < **1e-10**」在 f32 里
**不可达**——密度臂自己的静止不变性就是 `1.015e-07`，而 `ulp(4811)/4811 = 4.8828e-4/4811 = 1.0149e-07`，
即**恰好 1 ulp**。也就是说这个量在 f32 下的地板是 1e-7，任何实现都不可能到 1e-10。⇒ **f64 是 G4 的
前置条件，不是"顺带"**。而压力臂的 `0.333` 是 1/3（结构性，比 f32 噪声高 12 个数量级）——两者在
读数上完全可分，所以 G4 仍是一个好的判据，只是必须**在 f64 下读**。

**判决 2（本轮把 b2 的"差在哪一本账"钉到了公式级）**：密度臂的几何项形状是 `K · geq`，
`geq = r w ρ(...)` ⇒ 几何项**天然带 ρ**，所以在 0 阶与 1 阶两本账里载流子一致（这是它能守恒的
原因）；split 臂的 `_source` 把几何项整体塞进 **动量那一半**（Guo 形式、载流子 `n`），**0 阶（Θ）
那一半没有任何几何项** ⇒ 轴行每步多收 1/3 的 Θ（实测 `4/3·rΘ`，§8.5）。这正是 Lead 说的
「几何项各自用各自的载流子」。

**b2 的完整式子（报告落点，下一轮实现 + 单步门）**：设
`at_geom = (1/3)/r_lu · (1 − 2·sf·u_r/r_lu)`（`sf = τ + 1/2`，纯几何部；纯力 `a` 不进这一项），
`K_k = 3[(e_{k,r} − u_r)·at_geom + (e_{k,z} − u_z)·0]`，则在 split 分支

```
S_k =  K_k · r · w_k · Θ · (1 + 3 e_k·u + (4.5 (e_k·u)^2 − 1.5 u^2))     # 几何半项: Θ 载流子
     + r · w_k · [ 3 (e_k − u)·(n·a) + 9 (e_k·u)(e_k·(n·a)) ]           # 力半项:   n 载流子
```

- 0 阶矩：`Σ S_k = r·Θ·[Σ w K (1+3eu)] + 0`，而 `Σ w K (1+3eu) = −3 u·at + 9 u·at/3 = 0`（与载流子
  无关的代数恒等式）⇒ **`ΣS = 0` 保持**；
- 1 阶矩：`Σe S = r·n·a + r·Θ·at_geom` ⇒ 动量账要闭合，几何半项的一阶矩必须与 `n` 账对齐
  （把 `at_geom` 的注入按 `n/Θ` 重标定，或把几何半项的一阶部分单独记进 Θ 账）。**这一步需要一次
  代数核对 + 一条单步门**（`|ΣeG/r − n·u| < 1e-6·n|u|`），是本轮**没有**盲改的原因；
- 站点映射（行号绑 HEAD 9b054896）：`_flow.py:139` `_geq` split 分支（0 阶 Θ、1 阶 n）→
  `_source`（上式两半）→ `_macro_local:721` 除数（`_mom_divisor`）→ `ab_step_fluid` 的 `post`
  组装 → 轴反射 `_flow.py:1045-1064`（纯 index copy，**不动权重**，不动它）→ z 面 Zou-He
  （已按 `mrho` 修好，§3 第六站点）。报告里逐项对应行号，避免"各站点各说各话"重演。

**给后人的一句话（Lead 要求写死）**：密度臂不守恒的根源**不是反射、也不是 seed 本身**，而是 split 臂把几何项**整块塞进动量半项、零阶半项缺失**——这是本次排 b2 的全部理由。

### 8.8 f64 落地范围核查：「只升两本账的场」在现架构下不成立

Lead 要求「只把 split 臂涉及的两本账的场升 f64，密度臂不动」。核查后**这个切法做不到**：

- 两本账的场是 `G_comp / G_buffer / G_buffer2 = ti.Vector.field(9, float)`（`_core.py:793/799/800`，
  `float` 在 `default_fp=f32` 下即 f32）；
- 但 `ab_step_fluid` 里的 `post / Geq / source_vec / out` 全是 Python 字面量构造的**局部向量**
  （如 `_flow.py:966 out = ti.Vector([0.0] * 9)`），在 `default_fp=f32` 下是 f32 ⇒ 升了字段，
  在 `post = (1−ω)G + ω Geq + (1−ω/2)S` 处仍被截回 f32，**等于没升**；
- ax 里没有 `ti.init(default_fp=...)`（`_core.py`/`_flow.py` 均无），所以 default_fp 由外层
  （CLI/求解器/测试）决定，不由这两个文件决定。

可行路径只有两条，**请 Lead 裁定**：
1. **全局 `default_fp=ti.f64`**：所有格式、所有场一起变，与"范围只限 ax + AB + BGK"冲突，且会动
   2D/3D 位级证据；
2. **ax AB 步内复制一条 f64 分支**（推荐受限版）：新增 `G_comp64 / G_buffer64` 两个字段，只给
   压力臂用；`ab_step_fluid` 里用 `ti.static(self.LBM._p_eq_split_pressure)` 分派整套局部量类型，
   density 分支**逐字不动**（R69 位级证据照旧）。代价：AB 步约 200 行 kernel 需要双份局部量，
   且 `_geq/_source/_macro_local` 要按 `f64` 模板化（`ti.cast(..., ti.f64)`）。这是我建议的方案。

**本轮结论（给 Lead）**：G4 阈值必须改到「< 1 ulp 或改 f64」；b2 的公式已落到 §8.7（几何半项 Θ
载流子 + 力半项 n 载流子），下一步是"先 f64（方案 2）→ 再落 b2 几何半项 → 用 `_tmp/g4_static.py`
读 Θ 漂移/`axis_vr`"。**内核本轮未改**，`git diff --stat` 与 §7 一致。

### 8.9 f64 落地：**不需要改内核**（仓库已有 `basic.precision`），G4 双精度读数与阈值修订

> **口径（Lead 裁定）**：压力读数精度由浮点位数决定，`p_ref` 是规范自由度、不影响 Δp 反演；压力臂**不存在**「装不下 100 Pa」的容量问题（那句话只对密度臂成立）。

**（a）落地方式（比 §8.8 的 (ii) 更简单——属于"退让那一处"的反向发现）**：`src/LBM/config/_config_loader.py:242-247`
已有 `basic.precision: "f32"|"f64"`（`util.flag.normalize_precision`，未知值响亮拒绝），`:256-288` 用它调
`ti.init(..., default_fp=default_fp, ...)`。因此**只要配置里写 `precision: f64`**，整个 ax 分布场与局部量
一起升级：字段声明用 Python `float`（= `default_fp`），局部量用字面量构造（同样 = `default_fp`）。
探针实测 `ulp_rel = 1.890e-16`（f64 ulp）⇒ **整条 AB 路径确实在 f64 上跑**。⇒ **既不需要 `ti.template`
模板化，也不需要 `G_comp64` 新字段、更不需要复制 kernel**（Lead 的 (b)(ii) 可撤销）；密度臂默认仍是 f32，
R69 位级证据不受任何影响。
**唯一毛刺**：split 臂代码里我写死的 5 处 `ti.cast(self.LBM._p_eq_rho0, ti.f32)`
（`_flow.py:150/175/188/752/1259`）把 ρ0 钉在 f32；`519.0` 在 f32 中精确可表示，故不影响读数，但 b2 落地时
应改成精度无关的 `self.LBM._p_eq_rho0`（同步 `_site_faults` 的扫描字符串）。

**（b）G4 读数**（`scripts/experiments/ax_pressure_g4_static.py`，无压差、无过流、Θ=4811 均匀、4 步，
`drift_ulp = drift / (ulp(Θ)/Θ)`）：

| 臂 | 精度 | Θ 漂移（step1 → step4） | 折合 ulp | `axis_vr` | 0 阶矩残差 | 有限 |
|---|---|---|---|---|---|---|
| 密度 | f32 | `1.015e-07` 恒定 | **1.00 ulp** | 4.9e-8 | 1.2e-7 | ✓ |
| 密度 | f64 | `1.33e-08 → 2.49e-08`（线性增长） | 7.0e7 → 1.3e8 ulp | 5.0e-10 | **1.9e-16** | ✓ |
| 压力 n=1 | f32 | `3.333e-01` → 80.96 → 6.6e6 | — | 0.30（限幅） | 1.6e3 | ✓（未到 NaN） |
| 压力 n=1 | f64 | `3.333e-01` → 80.96 → 6.6e6 | **1.8e15 ulp** | 0.30（限幅） | 1.6e3 | ✓ |

**（c）阈值必须再改一次（这次有双精度证据）**：f64 下**密度臂自己**也漂 `1.3e-8`/步、且随步数**线性增长**，
而 0 阶矩残差是机器精度 `1.9e-16` ⇒ 这是一个**真实的 O(1e-8)/步系统性源**（不是舍入），当前轴对称格式
本身就不具备"精确静止不动点"。因此 Lead 给的「f64 压力臂漂移 < 1e-13」在结构上不可能被任何 split 臂满足
（除非先修掉那个系统性源）。**G4 改为相对判据**（已写进门的 P5 段）：
- 密度臂 f32：漂移 **< 4 ulp**（实测 1.00 ulp）、`axis_vr < 1e-6`；
- 压力臂 f64：漂移 **≤ 4 × 密度臂 f64 漂移（同夹具同步数）** 且 `< 1e-13` 作为理想目标（xfail 挂着，
  b2 落地后必须同一断言变绿）、`axis_vr < 1e-8`；
- 门里**打印** `ulp_rel`（`ulp(Θ)/Θ`）与 `drift_ulp`（实测/ulp 比值），下一个人能直接核对阈值来源。
- 判别力仍在：压力臂 step1 漂移 `0.333` 是密度臂 f64 漂移的 `2.5e7` 倍（12 个数量级之上）⇒ 门分得清。

**（d）门的实现**：`tests/axisym/test_ax_pressure_format.py` 新增 P5 段（5 腿 + 一个 module 级 `g4`
fixture，fixture 只跑 3 次探针，腿共享读数）：`test_g4_reference_density_arm_is_static_at_one_ulp_in_f32`
（绿）、`test_g4_the_f64_reference_drift_is_not_machine_zero_and_sets_the_scale`（绿，校准腿）、
`test_g4_pressure_arm_reaches_the_reference_static_drift_in_f64`（`xfail(strict=False)`，b2 落地后应转绿）、
以及两条**单步门**（Lead 要的"两个单步矩门"）：`test_g4b_the_density_arm_axis_row_holds_theta_to_one_ulp_in_one_step`
（绿：1 步内均匀场只允许动 ≤4 ulp，轴行 `vr < 1e-6`）与
`test_g4b_the_pressure_arm_gains_one_third_theta_on_the_first_step`（**绿，但它是"缺陷定量快照"**：断言
`0.32 < drift < 0.35`、`vr ≥ 0.29`、`errMr > 1e2`；docstring 写明 **b2 必须把这三条翻成 `< 1e-6`**，R86）。
读数：`-k g4` ⇒ **4 passed + 1 xfailed，112.8 s**（3 次子进程各编译一次 ax 求解器，~2 min；若默认道
变慢，这一段整体挪 slow 道即可，腿本身不依赖 GPU）。

**（e）f64 不是"更准所以更好"的免费升级（结论保留，读数订正）**：f64 下参考臂**不会爆**，但也不再是
精确不动点——直接复测（ 10:49，`ax_pressure_g4_static.py density 4`，f64）得到
`1.328e-08 → 1.908e-08 → 2.488e-08 → 3.067e-08`，**线性增长 ~6e-9/步**，而 f32 是 `1.015e-07` **恒定**
（1 ulp；f32 舍入起耗散作用，掩盖了这个 O(1e-8)/步的系统性源）。⇒ ① G4 判据必须写成**相对**（≤4×
同夹具密度臂漂移）而不是「< 1e-13」；② **升 f64 必须与轴行修法一起落地**，否则长跑会把 6e-9/步 累积成
可见漂移（1000 步 ≈ 6e-6）；③ 更正：本报告早前记的「f64 第 4 步爆 4.79e16」是**误归因**（那条来自压力臂
在探针按臂拆 env 之前的一行），已撤回；`tests/axisym/test_ax_pressure_format.py::test_g4c_…` 现以绿腿
钉住「f64 密度臂 4 步仍 `drift < 1e-6`」。

**（f）给 b2 的验收口径（已写进腿）**：b2 落地后必须同时满足三件事，且都是"同一夹具、同上步数"下的读数：
① 均匀 Θ 无过流 20 步 `Θ` 守恒（`|drift| < 1e-6`、`vr < 1e-6`）；② 一阶矩 `|ΣeG/r − n u| < 1e-6·n|u|`；
③ 有压差 H1 端到端 200 步 `Δp` 反演落在 ±2 %、`vmax` 不撞 `VELOCITY_LIMIT`、无 NaN。三者缺一不算通过。

### 8.10 轴行 +33.3 % 的机制（numpy 单步复刻钉死的闭式）

Lead 的路线（先把密度臂的抵消结构逐笔打出来，再平移）在 `scripts/experiments/ax_pressure_axis_replica.py`
（纯 numpy、不 import `src`、Role/Callers 自述）里执行完。复刻先以真实解算器校准，再给判据读数。

**校准（两臂逐位吻合，故复刻可信）**

| 臂 | 复刻 3 步 `max_rel` | 复刻 step1 轴格 pops | 真实解算器 |
|---|---|---|---|
| density | `3.78e-16`（精确不动点） | `[1.069111, 0, 0.267278, 0.534556, 0.267278, 0, 0.133639, 0.133639, 0]` | 逐位相同（`_tmp/capture_axis.py` dump） |
| pressure | `3.333e-01`（= +1/3 每步） | `[1.069111, 0.267222, 0.267278, 0.801778, 0.267278, 0.066806, 0.200444, 0.200444, 0.066806]` | 同（G4 首步 +33.3 %、`ΣG/r_0 = 6414.333 = 4811·4/3`） |

**机制闭式（这就是 Lead 要的「+1/3 与 −1/3 在哪互相抵消」）**

轴格（`i=0`, `r_0 = dx/2`）最终收到的分布 = 本格 `{0,2,4}` + 镜像到 `{1,5,8}` 的本格 `e_r=−1` 三兄弟
+ 从 `i=1` 流送进来的 `e_r=−1` 三兄弟（后者体积因子 `r_1 = 3 r_0`）。对均匀 `p_k = r w_k C`：

```
ΣG/r_0 = C(w0+w2+w4) + C(w3+w6+w7) + (r_1/r_0)·C(w3+w6+w7)
       = C(2/3) + C(1/6) + C·(1/2) = (4/3)·C          ← 每步多收 1/3
```

密度臂恰好读到 `C`：它的几何极化使 `post[3,6,7]@i=0 = 0`（镜像项贡献 0）、
`post[3,6,7]@i=1 = (2/3)·eq(r_1)`（流送项 = `C/3`）⇒ `2/3 + 0 + 1/3 = 1`。
压力臂的极化幅度是 `n·at_geom ≈ 0.667`，而它的零阶载体是 `Θ = 4811`（相对 `1.4e-4`）⇒ 等价于「无极化」
⇒ 读到 `4/3`。**所以 +33.3 % 是轴镜像的体积记账缺陷（inward trio 按 `r_1` 计一次、又按 `r_0` 镜像一次），
与源项无关。**

**对照实验（决定性）**：`--geom none`（几何源整块删掉）⇒ 密度臂 step1 `max_rel = 7.437e-01`（**炸 +74 %**）、
压力臂仍 `3.334e-01`。⇒ ① 密度臂的静止守恒**完全依赖**那个 `u` 无关的几何极化（即 seed，不是源）；
② 压力臂的 +33.3 % **与源项无关**。这一条同时证伪了「把几何项写成 ∝u_r 的源就能修好」的直觉（见 §8.12 的 C1/C3）。

**抵消的对手找到了（这就是 Lead 要的「+1/3 与 −1/3 在哪两个站点互相抵消」）**

`_source` 的 `at_r = a_r + at_geom`，静止时两部分是**反向**的：

| 行 `i` | `at_geom = (1/3)/r_lu` | `a_r`（`_drag_seed_compensation` 给出的加速度） | `at_r` 残差 | `sumES` |
|---|---|---|---|---|
| 0 | `+6.666667e-01` | `−6.663478e-01` | `+3.188300e-04` | `+1.594e-07` |
| 1 | `+2.222222e-01` | `−2.221406e-01` | `+8.160620e-05` | `+1.224e-07` |
| 2 | `+1.333333e-01` | `−1.332873e-01` | `+4.600286e-05` | `+1.150e-07` |
| 5 | `+6.060606e-02` | `−6.058625e-02` | `+1.980920e-05` | `+1.090e-07` |

⇒ **密度臂的静止守恒 = `_acceleration` 里 seed 补偿的 `a_r ≈ −(1/3)/r_lu` 与 `_source` 里 `at_geom = +(1/3)/r_lu`
的逐行近精确抵消**（`i=0` 残留 480 ppm，`sumES` 从 `3.3e-04` 掉到 `1.6e-07`）。`at_geom` 在密度臂里
因此**从不是源**——它是被 `a_r` 抵消的那一半。压力臂把这个结构照搬时，动量载体从 `ρ` 换成 `n`，
零阶载体却是 `Θ`，两个尺度不再相等 ⇒ 抵消比例失配（`Θ/n = 4811`）⇒ 每步多收 `Θ/3`。

**三判据读数（Lead 要求的三条，`--criteria` 项， 实测）**

| 判据 | `geom=full`（现状） | `geom=ur`（文献 ∝u_r 形） |
|---|---|---|
| C1 静止零源 | **FAIL**：`ΣS ≡ 0`；`at_r` 残差 3.19e-4 / 8.16e-5 / 4.60e-5…（480 ppm 级），`ΣeS` 每行 `≈1.1e-7…1.6e-7` | **FAIL**（更差）：`at_geom(i,0)=0` ⇒ 抵消的一半被删掉，`at_r = a_r = −6.663e-01 / −2.221e-01 / …`，`ΣeS` 回到 `−3.332e-04` 满量级 |
| C2 i=0 零几何 | **FAIL**（`at_geom(0,0)=6.666667e-01`） | **PASS**（`−0.0`） |
| C3 一阶矩单步 | **FAIL**：零阶 `sumG/r_0 = +6414.333` vs `Θ=4811`（rel `3.333e-01`）；一阶 `mr/r_0 = −1.603667e+03` vs `n·u_r = −0.4997` | **FAIL**：`+6415.077`（rel `3.334e-01`），一阶同上 |

⇒ **几何源改成 ∝u_r、`i=0` 归零都不改变 +33.3 %**：那两件事修的是「源」，而缺陷在「轴镜像的记账 + 零阶
载体与动量载体的尺度差」。这也是为什么 b2 v1（把几何项写进 Θ 载荷源）会爆 11 个数量级（§8.11）。

### 8.11 b2 v1 实测失败与新的定位（本轮，**内核已回滚**，只保留 ρ0 精度清理）

**（a）b2 v1 的实现与实测**（按 §8.7 公式，arm-gated）：把几何项 `at_geom=(1/3)/r_lu·(1−2 sf u_r/r_lu)`
从力半项里拿出来，改写为 Θ 载荷的均衡形状项
`S_k^geom = 3(e_{k,r}−u_r)·at_geom · r·w_k·Θ·(1+3e·u+4.5(e·u)²−1.5u²)`，力半项只留 `F = n·a`。
均匀 Θ（`scripts/experiments/ax_pressure_g4_static.py pressure 6 1.0`，f64）实测：

| 步 | Θ 漂移 | 相对上一版（b2 前） |
|---|---|---|
| 1 | **7.786e+10**（=4.1e26 ulp） | 0.333 |
| 2 | 5.797e+67 | 80.96 |
| 3 | `inf` / NaN | 6.6e6 |

⇒ **比 b2 前坏 11 个数量级**，立即回滚（`src/LBM/LBM_ax/_flow.py` 只留 "REJECTED" 注释说明
为什么不能照抄）。

**（b）代数错在哪（订正 §8.10 的红旗推导）**：零阶矩确实为 0（`Σ w K(1+3eu) = u_r−u_r = 0`），但
**一阶矩不为 0**：`Σ_k w e_{k,i}(1+3e·u)` 在 `i=r` 上留下 `Σ_k w e_{k,r} e_{k,j} = δ_{rj}/3` 的贡献，于是
`Σ_k e_k S_k^geom = r·Θ·at_geom·ê_r`（u→0 极限）。动量书载流子是 `n` ⇒ 注入速度 `Θ·at_geom/n`：
G4 夹具（Θ=4811、n=1、`at_geom=0.667`）⇒ **3208**，正是实测的爆量级。
**结论：几何项不能载荷 Θ——任何"Θ 载荷 + 均衡形状"的写法都会经由 `δ_ij/3` 向一阶矩漏 Θ·at_geom。**
（§8.10 里我一度写"一阶矩 O(u²)"，是把 `Σ e_k K_k` 的因子 3 漏算了；此处为订正版。）

**（c）新定位（本轮唯一实质性进展）**：G4 夹具的 Θ gauge 是**自洽的**（探针 `set_rho_BC_value(2, THETA)`、
`(3, THETA)`，进出口 Θ_bc 都等于场内 4811，且无过流）⇒ 0.333/步 的轴行增益**不是** BC/gauge 失配造成的，
而是轴行自身的一阶矩账：`errMr = |ΣeG/r − n u|` 在第 1 步就是 **1.603e+03**（密度臂同夹具恒为 0.333，
且那 0.333 是 `—1/(6 r_lu)` raw seed 的设计值）。也就是说：**轴行上"动量账 ÷ n"这个改法（§3 第五站点）在
轴行不成立**——密度臂那里 `Σe f/(rρ)` 之所以自洽，是因为它的源项一阶矩恰好等于 `ρ·at_r`（含几何项），
而 split 臂把几何项从一阶矩里拿走后，轴行缺的正是这笔 `n·at_geom` 的动量注入。
⇒ b2 的正确形态应当是**双账配对**：几何项在轴行同时给「Θ 账一个零阶补偿」和「n 账一个一阶项」，
且两项系数由 `at_geom`、`r_lu` 唯一确定（`rΘ at_geom r_lu` 与 `r n at_geom`），**不能只给一边**。
这就是 Lead 说的"两本账"路线的必然结果，也是本轮不再盲改内核的理由（R62/R70）。

**（d）本轮保留的改动**：5 处 `ti.cast(self.LBM._p_eq_rho0, ti.f32)` → 精度无关的
`self.LBM._p_eq_rho0`（`_flow.py` 的 `_source` / `_mom_rho` / `_mom_divisor` / `ab_inject_pyro_mass`），
门里的扫描字符串同步更新；f32 默认臂位级哈希重跑确认未变（见 §3.3）。

**（e）L13 撤回（按 Lead 的判定条件复核后不成立）**：Lead 说的条件是「b2 之后密度臂在 f64 仍第 4 步爆」。
实测**密度臂在 f64 第 4 步只有 3.067e-08、不爆**（那条 4.79e16 是我的误归因，见 §8.9(e)）⇒ **不立 Lxx 限制**，
改为一条绿腿 `test_g4c_the_f64_density_arm_stays_static_past_three_steps`（>3 步仍 `drift < 1e-6`）。
仍然成立的处置是：`basic.precision: f64` 保持 opt-in、生产默认 f32；f64 的 6e-9/步 漂移要记住，长跑会累积。
**不得**为任何 f64 读数去改密度臂语句序列（R69 位级证据会破）。

### 8.12 双账原型（numpy）：+33.3 % → 5e-5，稳定不增长；**b2 实现契约**

**原型**：两半都用**同一个静态几何幅度** `_at_static(i) = (1/3)/r_lu`（`r` 由格子半径给，不含 `u`）：

```
源侧（Θ 尺度 seed）：  S_k += 3·e_{k,r}·at_static(i)·(r·w_k·Θ)
读侧（动量双账）：      m_r  += 0.5·r·Θ·at_static(i)          ← 把这笔的一阶矩取回来
```

**读数（压力臂静止、`Θ=4811`、`n=1`、`NR=6/NZ=41`、`dc=6e10`、`DT=2.5e-3`）**

| 变体 | step1 `max_rel` | 10 步行为 |
|---|---|---|
| 现状（无 seed） | `3.333e-01` | step10 前 NaN |
| 读权重修正点用 `at_geom(u_r)` 定常迭代 3 次 | `7.679e+01` | step4 NaN（条件数：修正量除 `div=r·n=5e-4`，`u0` 跳 O(1600)） |
| 单次在 `u=0` 取值、源用 `at_geom(u)` | `6.929e-05` | 第 1 步残差 −1/3（两半幅度不一致） |
| **静态幅度对（上面那两行）** | **`6.929e-05`** | **`3e-5…7e-5` 振荡、不增长** |
| 密度臂 + 同一 seedp 代码路径 | — | `3.781e-16` **逐位不变** ✓ |

step1 轴格 pops（静态对）：`i=0 [1.069111, −5.556e-05, 0.267278, 0.5345, 0.267278, −1.389e-05, 0.133625,
0.133625, −1.389e-05]`、`i=1 [3.207333, 0.534611, 0.801833, 1.069056, 0.801833, 0.133653, 0.267264,
0.267264, 0.133653]`；反射/伙伴比已被压回密度臂的 `0 : 2eq` 形态（无 seed 时 `i=0` 的反射 trio 是
`[0.267222, 0.066806, 0.066806]` 的大值）。

**剩余 3–7e-5 的来源（已定位到量级）**：`≈ 0.4 × n·at_geom/Θ = 0.4 × 0.667/4811 = 1.2e-4` —— 是**力半项**
（∝ 重建后的 `u_r`；该 `u_r` 在静止时含 seed 重建伪迹 `≈0.217`，而物理 `u_r = 0`）的 O(`n·at/Θ`) 泄漏。
清零路径：力半项的几何源改用**物理 `u_r`**（而非重建 `u_r`），这正是 Lead 第 1 条「两笔都 ∝u_r ⇒ 静止恒零」
在 split 臂上的落地方式。

**b2 实现契约（Lead 1–3 条，写死，实现时逐条对）**

1. **几何项双账、且力半项 ∝ u_r**：零阶 `−n·u_r/r`、一阶 `−n·u_r²/r` 两笔都含 `u_r` ⇒ 静止恒零；
   现有 `at_geom = (1/3)/r_lu·(1 − 2·sf·u_r/r_lu)` 的**常数部分不是源**（它在密度臂里被 seed 精确抵消），
   split 臂必须写成「静态 seed（Θ 尺度）+ 读侧取回」这一对，不能当源注进去。
2. **`i=0` 的几何项贡献为零**：`(1/3)/r_lu|_{0.5} = 2/3` 是「什么都没离散」的量（`_flow.py:791-828` 自述）；
   b2 只在 `i≥1` 加源项几何补偿，`i=0` 只允许走「静态 seed + 读侧取回」这一对（它是轴镜像记账的
   体积修正，不是曲率源项）。门的判据分开写：`i=0` 行源项几何贡献 ≡ 0 且零阶账闭合；`i≥1` 行两矩恒等式成立。
3. **σ 不进 `_source`**：`_source` 两臂恒 `ΣS=0`（`:786-789`），故体积质量源 σ 要**单独**以 `w_q·σ·dt`
   加进零阶矩；定常约束变成 `∇·u = σ/ρ0`，**出口必须给 Dirichlet p**（否则零阶载体线性漂移）。
   这与 §4 的推导一致，并说明「σ≠0 无定常」的说法是错的。

**两条必须能种回（mutation）的门**（写在 `tests/axisym/test_ax_pressure_format.py`，随 b2 一起落）：
- `test_axis_row_static_geometric_source_is_zero`：静止（`u=0`）⇒ 几何源对 `ΣS`、`ΣeS` 的贡献 ≡ 0（逐位），
  种回方式 = 把静态幅度换成当前的 `at_geom` 常数部分 ⇒ 必红；
- `test_axis_row_i0_has_no_curvature_source`：`i=0` 行源项几何贡献 ≡ 0，`i≥1` 行 `|ΣeG/r − n u| < 1e-6·n|u|`，
  种回方式 = 在 `i=0` 注入任何几何源 ⇒ 必红。

**方法论（v1 的教训，写在这里以免重演）**：任何「看起来推导对了」的几何项，都必须先在 numpy 单步复刻里
钉住两条矩恒等式（`ΣG/r ≡ Θ`、`ΣeG/r ≡ n·u`）与「静止是精确不动点」，**然后**才允许动 `_flow.py`。
b2 v1 就是跳过了这一步：它的零阶矩确实是 0（`Σ w K(1+3eu) = u_r − u_r`），但一阶矩留了
`r·Θ·at_geom·ê_r`，注入速度 `Θ·at_geom/n = 3208`，与实测爆量级逐位吻合（§8.11）。

### 8.13 双账原型的 200 步包络 + Lead 三条确认的实测答复（）

Lead 点名的三件事在复刻里逐条落，读数如下（`scripts/experiments/ax_pressure_axis_replica.py`，纯 numpy，
`Θ=4811`、`n=1`、`NR=6/NZ=41`、`dc=6e10`、`DT=2.5e-3`，`--fix seedp` 静态双账对）。

**① 物理 `u_r` 是什么、换掉后 `ΣS`/`ΣeS` 降多少 —— 实测：换掉是 no-op（这正是要先打印出来的原因）**

| `i` | `u0_r` | 重建 `u_r`（`_macro_local` 输出） | 物理 `u_r`（`_acceleration` 返回） | `at_geom` 两者 |
|---|---|---|---|---|
| 0 | `−1.111111e-01` | `+6.925736e-05` | `+6.925736e-05` | `+6.664262e-01` 同 |
| 1 | `+1.111111e-01` | `+6.926505e-05` | `+6.926505e-05` | `+2.221955e-01` 同 |
| 2 | `+6.666667e-02` | `+4.155995e-05` | `+4.155995e-05` | `+1.333276e-01` 同 |
| 5 | `+9.182736e-04` | `+9.731846e-06` | `+9.731846e-06` | `+6.060578e-02` 同 |

**双账对本身就把「重建 u_r」与「物理 u_r」拉平了**（逐位到打印精度）：seed 进 `_source`、其零阶/一阶矩在读侧取回，
两条路径给出同一个 `u_r`。⇒ 「把力半项换成物理 `u_r`」在静止态**没有可换的东西**（我上一轮把重建 ur 的
`0.217` 伪迹当成原因，实测证伪：那是**没有**双账对时的量，双账对之后 ur 已是物理值）。换前/换后源矩读数：

| 用哪个 `u_r` | `max|ΣS|` | `max|ΣeS_r|` | `max|ΣeS_z|` |
|---|---|---|
| 重建 `u_r` | `8.327e-17` | `1.604e+00` | `2.220e-16` |
| 物理 `u_r` | `1.665e-16` | `1.604e+00` | `2.220e-16` |

⇒ `ΣS ≡ 0`（机器零）两条路径都成立；`ΣeS_r` 完全不动（`1.604` 是 `n·at_r` 那笔的应有量级，与 `u_r` 用哪个无关）。

**② 200 步包络（Lead 要求"有界"而不是"10 步不增长"）**

| 量 | 压力臂（双账对） | 密度臂（同代码路径，作对照） |
|---|---|---|
| C1 = `max_i ΣG_i/r_i − Θ` /Θ | **max `6.929e-05` / final `4.659e-05`，有界** | `3.781e-16` 恒定（逐位静止） |
| C2 = 轴行零阶差（绝对 Θ 单位） | max `3.333e-01` / final `−2.241e-01`（振荡、有界） | **`0.000e+00` 恒零** |
| C3raw = 原始一阶矩 vs `n·u` | max `1.604e+03` | `1.604e+03`（= `ρ·s`，密度臂的 raw seed 是设计值，不是缺陷） |
| C3abs = **双账后**一阶矩 vs `n·u` | **max `2.763e-01` / final `1.886e-01`**（1604 → 0.28，5800×） | 同上（密度臂不做双账） |
| C3rel（`u≠0` 才有意义的分母） | 静止时分母 ≈ 0 ⇒ 无量纲 `1e6…1e10`，**不作为判据** | — |

`u≠0` 复核（`--uz 0.01` 均匀轴向流 200 步）：C1 max 仍 `6.929e-05`、C3abs 仍 `2.763e-01` ⇒ **双账对的两条恒等式在
有对流时不退化**（这一条满足 Lead ③ 的要求）。

**判决**：C1 包络 `6.9e-05` 距 Lead 的 `1e-6` 判据还差 70×，**所以还有第三个错位，暂不改内核**。下一个
定位对象已经明确：C2 的**第 1 步恰好是 `−1/3`（绝对单位）= 密度臂 raw seed `s = 1/(6r_lu)|_0` 的同一个量**，
说明轴镜像把 inward trio 记进来的**体积因子**与 seed 补的因子差一个 `r_1/r_0 = 3` 的记账项；复刻里下一个
实验就是「镜像写回时是否要带 `r_1/r_0` 体积因子」，以及「seed 幅度是否应取 `at_static/2`」两件事的二维扫描
（各 ~30 行、秒级），**扫描出 `≤1e-6` 那组再动内核**。

**②-b 二维扫描（seed 幅度 `a` × 轴镜像体积因子 `v`，各 3 步；这两个量是本轮唯一还有自由度的两个系数）**

| `a` \ `v` | 1.0 | 3.0 | 1/3 |
|---|---|---|---|
| **1.0** | `6.929e-05` / 轴 −`3.333e-01` | `1.386e-04` / −`6.667e-01` | **`4.619e-05`** / −`2.222e-01` |
| 0.5 | `1.666e-01` / +`8.015e+02` | `3.332e-01` | `1.111e-01` |
| 1.5 | `1.667e-01` / −`8.022e+02` | `3.335e-01` | `1.112e-01` |
| 2.0 | `3.334e-01` / −`1.604e+03` | `6.668e-01` | `2.223e-01` |

⇒ ① `a = 1.0` 是**尖锐最优**（0.5/1.5 就差 4 个数量级，轴行残差随 `1−a` 线性变号）⇒ **seed 幅度被唯一钉死**
（`Δf_k = −1.5 e_r at_static·(r w_k Θ)`，即 `3·e_r·at_static`）；② `v = 1/3` 再好一档（`4.62e-05`，最终
`2.96e-05`），说明**轴镜像的体积因子确实偏向 `r_0/r_1`**，但仍到不了 `1e-6`。
⇒ 二维这两系数**无法**把残差打到 `1e-6`：第三个错位不在「seed 幅度」也不在「镜像体积」，而更可能在
**离开轴行的那trio的流送记账**（seed 只碰 `post` 的零阶/一阶，不碰流出侧）。这是一个干净的下一个实验
（流出侧按 `r_0` 还是 `r_1` 计），仍属复刻阶段，动内核前必须钉死。

**②-c 流出侧实验（Lead 点名，`r_0` vs `r_1` 计流出 trio）+ 轴镜像因子扫描 + 残差是否与 Δp 有关**

流出的那张 trio 是「`i=0` 的 `e_r=+1` 三兄弟写进 `i=1`」。加权方式三种，各 20 步（`--fix seedp`，静态幅度对）：

| `OUT_FAC`（流出计权） | `MIRROR_FAC`（镜像计权） | 20 步 max_rel | final_rel | 判决 |
|---|---|---|---|---|
| **1.0 = `r_0`** | 1.0 | `6.929e-05` | `3.726e-05` | 稳定 |
| `1/3 = r_0/r_1` | 1.0 | `3.369e-01` | `3.281e-01` | **坏 4 个数量级** |
| `3 = r_1/r_0` | 1.0 | `3.825e+158` | NaN@15 | **发散** |
| 1.0 | `1/3` | `4.619e-05` | `6.670e-06` | 最好 |
| `1/3` | `1/3` | `6.506e-01` | `6.506e-01` | 坏 |

⇒ **流出侧结论：按 `r_0` 计是对的，`r_0/r_1` 和 `r_1/r_0` 分别坏 4 个数量级与发散** ⇒ 残差**不是**流出记账。
轴镜像因子 `MIRROR_FAC` 细扫（50 步）：`mir=1.0 → final 4.34e-05`；`0.5/0.4/1/3/0.3/0.25/0.2/0.1 → final`
全落在 `3.97e-6…3.97e-6`（平台），`max` 从 `6.9e-5` 降到 `3.8e-5`。200 步（`mir=1/3`）：`max_rel 4.619e-05`
→ `final 4.409e-06`，`C3abs`（双账后一阶矩）从 `3.7e-2` 衰到 `6.3e-5`，但 50 步后 residual 仍以 ~1e-8/步缓慢**回升**
（`3.97e-6 → 4.41e-6`）⇒ 是**慢模态**而非单调收敛。
⇒ **压不到 `1e-6`**：两个系数联合的最好结果是稳态 `4e-6`、瞬态 `4.6e-5`，都不满足判据。

**残差与 Δp 的关系（差分读数路线的依据）**

同一静态夹具、只改零阶载体水平 `Θ`（`4811 / 5000 / 10000`），50 步后的**轴行绝对偏移**：

| `Θ` | max_rel | final_rel | 轴行绝对偏移 |
|---|---|---|---|
| 4811 | `4.619e-05` | `3.974e-06` | **`+3.0453e-03`** |
| 5000 | `4.444e-05` | `3.824e-06` | **`+3.0453e-03`** |
| 10000 | `2.222e-05` | `1.912e-06` | **`+3.0453e-03`** |

⇒ 轴行偏移是**绝对量恒定**（`3.0453e-03`，与 `Θ` 无关）的几何固定偏移，因此**与 Δp 无关**。
把它折成伪压差：`Δp=100 Pa ⇒ ΔΘ/Θ = 4.8e-4 ⇒ ΔΘ = 2.31`（Θ=4811 时），于是
`伪 Δp = 100 Pa × 3.0453e-03 / 2.31 ≈ 0.13 Pa`（= 0.13 % 信号）。**这满足 Lead 的 `<1 Pa` 判据**
⇒ 端到端按 Lead ③ 的第二条路走**差分读数**：同一几何跑 `Δp=0` 的 null run，端到端只读 `Θ − Θ_null`，
判据写成「null run 反演出的伪 Δp < 1 Pa」。

**③ 内核护栏（已写进本轮契约，实现时逐条执行）**
- 新逻辑**只能**出现在 `ti.static(self.LBM._p_eq_split_pressure)` 分支里；密度臂语句序列一行不动；
  落完必跑 `configs/my_case.yaml` 200 步步位（`step_0000200.npz a4306c27…` + 14 个 CSV）。
- 新增门：`test_density_arm_seed_cancellation_residual_stays_under_1e_3` —— 读 `at_r` 残差数值（`i=0` 实测
  `3.19e-4`、`i=1` `8.16e-5`）断言 `<1e-3`，防止以后有人调 `at_geom`/`_radial_recon` 静默破坏这个 480 ppm 抵消。

**④ 教训：把伪迹归因给"双账对之后已不存在的量"，是同一类错误的第三次**

「力半项换物理 `u_r`」这条曾被写成根因（重建 `u_r` 的 `0.217` 伪迹），**但双账对一落地，重建 `u_r` 与物理
`u_r` 就逐位相同**（§8.13 ①），换与不换 `ΣeS_r` 都是 `1.604`。⇒ 排查残差时，**先在当前模型上把候选量打印出来**，
再决定它是不是原因；不要让"上一版模型里的伪迹"继续当解释。

**⑤ 教训：`有界偏移` 与 `增长模态` 必须分开判 —— 这两天两次栽在互相混淆**

- 把**增长模态**当有界偏移：轴行每步 `+⅓Θ` 被当成"源项缺补偿"，实际是体积记账错位（`--geom none` 仍是
  `3.334e-01` 已证）。
- 把**有界偏移**当增长模态：f64 密度臂"第 4 步爆"其实是误读了压力臂那一行（§8.11 已撤回 L13）。
判据写法：**先判有界性（200 步包络 `max/final`），再判量级是否落在目标信号的容差内**；只有包络单调上扬才是
增长模态，只有量级超标才需要改内核。

### 8.15 ② 验收读数的判决：**不是有界偏移，是慢增长模态 ⇒ 暂不进内核**

Lead 的 ② 判据是「200 步包络 `max ≤ 5e-5` 且**无单调上扬**；若线性增长则视为增长模态，不许进内核」。
把双账原型（`--fix seedp`）在复刻里跑到 2000 步，两种镜像计权都测：

| `MIRROR_FAC` | `rel_max`@200 | `rel_max`@500 | `rel_max`@2000 | 轴行绝对偏移@2000 | 500 步增量 | 判据 |
|---|---|---|---|---|---|---|
| `1.0`（`G` 原样） | `4.659e-05` | `5.039e-05` | `6.764e-05` | `-3.254e-01` | `-3.08e-02 → -2.62e-02`（衰减仅 15 %） | **超 5e-5 且单调上扬** |
| `r_0/r_1 = 1/3` | `4.409e-06` | `6.048e-06` | `2.158e-05` | `-1.038e-01` | `-2.86e-02 → -2.32e-02`（衰减 19 %） | **单调上扬** |

- 每 500 步的增量只衰减 15–19 %（若是指数弛豫，`τ ≈ 2500` 步、渐近值 ≈ 2000 步读数的 4 倍），
  **不是封顶**。折成伪压差：`r_0/r_1` 时 `0.53 Pa`（200 步）→ `4.5 Pa`（2000 步）；`MIRROR_FAC=1` 时
  `9.7 Pa` → `14.1 Pa`。⇒ 20 万步的生产腿会把偏移放大到不可接受，**按 ② 判据这是增长模态**。
- **读数系数不可调**：把读侧修正系数 `c`（当前 `0.5`）扫 `0.60 / 0.6159 = 1-ω/2 / 0.65 / 0.70 / 0.75 / 1.0`，
  **全部在第 1–2 步就 NaN**（修正量除以动量载流子 `r·n = 5e-4`，正反馈增益 ≈ 1）；`c = 0.5` 是**唯一稳定值**。
- **漂移斜率与镜像计权几乎无关**（两种计权的 500 步增量 `-2.86e-2` vs `-3.08e-2`，差 7 %），而两者的初始偏移
  相差 20 倍 ⇒ 漂移**不是**流送/镜像记账缺陷，而是**seed 双账自身**的每步 Θ 缺陷
  （`≈ -6e-5 Θ 单位/步`，相对 `1.25e-8/步`）。⇒ 下一步诊断对象是「轴格 3 变量映射（`Θ_0, Θ_1, u_r`）的线性化
  特征值」，不是流送面。

**判决**：几何项**本轮不进内核**（Lead ② 的规则）；差分读数路线的先决条件（存在与 Δp 无关的**有界**固定偏移）
在 2000 步尺度上不成立 —— 200 步窗口内它看起来满足（`0.53 Pa < 1 Pa`），但那只是慢模态还没长大。

### 8.16 目标阈值的修订（Lead ③）

正式判据改为「**有界 + 差分后 < 1 Pa**」；`1e-6` 从判据撤下，仅作为"理想值"保留在 §8.12 的实现契约里。
理由：`Δp = 100 Pa ⇒ ΔΘ = 2.31`，而几何固定偏移 `+3.0453e-3`（Θ 单位）比信号小 750 倍且与 Δp 无关，差分即消。
**但 §8.15 的 2000 步读数表明当前原型的偏移并不固定**，所以这条判据暂时无法被满足。

### 8.17 教训第 4 条：系数能不能进内核，看它能不能从存储量的定义推导出来

`MIRROR_FAC = r_0/r_1` 能推：存储量是 `G = r·f`，物理镜像守恒说的是 `f_mirror = f_incident`，
换成存储量就是 `G_target = (r_target/r_source)·G_source`，于是镜像写回带的是**环面积比**而不是 1。
照抄 `G`（即 factor 1）等于把 `f` 乘 `r_1/r_0 = 3` —— 这正是 `OUT_FAC = 3` 那条 NaN 的同族错误。
反过来，b2 v1 的「Θ 载荷几何系数」**推不出来**（它没有对应的守恒陈述），所以它爆了 11 个数量级。
⇒ 以后任何要进内核的系数，先在报告里写出「它对应哪条守恒/哪条定义」，写不出就不进。

### 8.18 特征值诊断（Lead 裁决 (a)）：中性谱 + 非均匀不动点 + `Θ/n` 尺度分离

> **勘误（，按 R72 只加横幅、不回写正文）**：本节的「轴行叙事」（把轴行当成梯度 H1 红灯的根因）
> **已否证**，见 §8.19 15)–18)。梯度 H1 的失稳位置实测在 z 面闭合与出口行（`(i=0, j=NZ−1)` 及其面邻行），
> 轴行的**物理** `v_r` 全程只有 `1e-4 … 4.5e-3` 量级；另外 15) 的面行读数是「闭合根本没执行」的夹具上取的
> （17)(a)），已作废。引用本节任何结论前，先读 §8.19 17)–18) 与 18)(c) 的重跑读数。

**1) 三自由度雅可比与谱**。在双账原型（`--fix seedp`、`MIRROR_FAC = r_0/r_1`、κ = 0.5）的准稳态
（第 100 步）上数值求 54×54 一步映射的谱（`h = 1e-7·max|G|`）：

| 序号 | `|λ|` | `δ = |λ|−1` | 主行 | 解释 |
|---|---|---|---|---|
| 1 | `0.9999999986` | `−1.4e-09` | 5 | **数值上 = 1**（有限差分噪声地板），中性模 |
| 2 | `0.9999768415` | `−2.3e-05` | 5 | `τ ≈ 4.3e4` 步 |
| 3 | `0.9999147914` | `−8.5e-05` | 3 | `τ ≈ 1.2e4` 步 |
| 4 | `0.9997964564` | `−2.0e-04` | 4 | `τ ≈ 5e3` 步 |
| 5 | `0.9996070607` | `−3.9e-04` | 4 | `τ ≈ 2.5e3` 步 ← 与「每 500 步增量衰减 15–19 %」对得上（`0.81 ≈ e^{-500/2500}`） |
| 6 | `0.9994074224` | `−5.9e-04` | 5 | `τ ≈ 1.7e3` 步 |

⇒ **没有任何 `|λ| > 1`**：`|λ|max = 1` 是中性模（质量守恒方向），其余全部 `|λ| < 1`。
所以每天看到的"偏移增长"**不是增长模态，而是弛豫到另一个不动点的瞬态**（Lead 判据的第 3 支：
`|λ| = 1−δ` ⇒ 弛豫到封顶）。但**封顶值不等于 0**，这才是问题（见 2）。

**2) 长跑定标：不动点不是均匀 Θ**。同一夹具跑到 40000 步：

| 步数 | 轴行偏移（Θ 单位） | 伪 Δp | 每 5000 步增量 |
|---|---|---|---|
| 200 | `−1.21e-02` | `0.53 Pa` | — |
| 2000 | `−1.04e-01` | `4.49 Pa` | `−2.9e-02` |
| 10000 | `−3.50e-01` | `15.1 Pa` | `−9.5e-02` |
| 40000 | `−7.19e-01` | `31.1 Pa` | `−4.6e-02`（衰减比 ≈ 0.75/5000 步 ⇒ `τ ≈ 2e4`）|

40000 步的 Θ 剖面：`[4810.281, 4810.587, 4810.856, 4811.000, 4811.113, 4811.243]` —— **一条持久的径向梯度**
（轴亏、外升），`Σ r Θ` 与初值差 `5.8e-6`（质量基本守恒，是重分布）。渐近轴亏按 `τ ≈ 2e4` 外推 ≈ `−1.5…−2 Θ 单位`
（`65–87 Pa` 伪压差），而它恰好与 `−n·at_static(0) = −0.667`（n=1，Θ=4811）同量级。

**3) 缺口项的解析定位：`Θ/n` 尺度分离没有被双账消掉**。读侧修正是 `0.5·r·Θ·at_static`，其量级
`O(Θ·at)`；而动量书是 `mr = r·n·u`，量级 `O(n·u)`。本夹具 `n = 1`、`u ~ 1e-5`、`Θ = 4811`、`at_static(0) = 0.667`：

- `mr/r = −Θ·at_static/2 = −1.604e+03`（复刻 IC 打印的 `u0_axis = −1.604e+03` 逐位对上）；
- 物理 `u_r ~ 1e-5` ⇒ **读侧修正比真实动量大约 8 个数量级**，`u0 = mr/(r n)` 根本不是一个物理速度，
  它被拖曳反馈（`β = 6414`、隐式 `1/(1+0.5β)`）按回有界 —— 这就是 κ 有一个**很窄的稳定窗**、
  且窗内仍留下慢记忆的原因，也是 `Θ/(n u) = 3p_LU/u_LU = 1.9e6` 条件数在轴行的具体化身。
⇒ 双账在**代数量级上**是"平衡"的（`ΣS = 0`、`ΣeS = r n a + r Θ at` 分部成立），但**在动量账里它注入的是一个 Θ 尺度的
量**；`n = 1` 恰好让这两条账的数值尺度混在一起，所以 200 步窗口看起来能过、长跑就露出来。

**4) κ 的稳定窗（Lead 第 3 项）**：细扫（600 步上限）：

| κ | 首个非有限步 | | κ | 首个非有限步 |
|---|---|---|---|---|
| `0.470` | 182 | | `0.500` | 未出现 |
| `0.480` | 261 | | `0.505` | 未出现 |
| `0.490` | 504 | | `0.510` | 未出现 |
| `0.495` | 未出现 | | `0.520` | 未出现 |
| | | | `0.550` | 56 |

⇒ 稳定窗约 `[0.492, 0.54]`，**`κ = 0.5` 靠近下边界**（不是窗中心）。转置论证在**体相稳态**下给出
`κ = (1−ω/2)/ω = 0.802`（`G* = G^eq + ((1−ω/2)/ω)·S` 的种子一阶矩系数），**落在窗外** ⇒ 轴行书里的种子含量
**不是**体相稳态公式能描述的（轴镜像/流送混入），所以 κ 目前只能用"稳定窗"约束、给不出解析值。

**5) 是否为 `O(1/r²)` 曲率缺项（Lead 第 4 项）**：**否**。逐行每步 Θ 变化（相对）：
`i=0 −1.75e-07`、`i=1 −4.20e-08`、`i=2 −7.27e-09`、`i=3 +6.52e-09`、`i=4 +1.36e-08`、`i=5 +1.71e-08`；
`Σ r·dΘ = +4.6e-08`。这是**径向重分布**（轴亏、外升、总质量基本不变），不是任何 `1/r_lu²` 量级的**局部源**
（若缺项 ∝ `1/r²`，轴行的相对量级应是 `0.444` 而不是 `1.75e-07`）。⇒ 缺项在**输运/轴镜像**里，不在源里。

**6) 顺带否决的两个变体**：
- **均衡载种**（把 seed 加进 `_geq` 而不是 `_source`）：第 20 步 NaN ⇒ 否决。
- **均衡 + 源双载**（both）：第 61 步 NaN ⇒ 否决。
- 读侧系数下探 `0.45 / 0.40 / 1/3 / 0.25 / 0.2 / 0.1 / 0.0 / −0.5`：**全部发散**（第 121/72/51/40/36/31/28/15 步）⇒ `κ = 0.5` 是"能跑的那一端"，不是可自由优化的参数。

**结论（按 Lead 的二选一）**：走**第 ② 支**并加一条更硬的陈述——`|λ| = 1` 且其余 `|λ| < 1` ⇒
**没有增长模态**；但**不动点是均匀 Θ 之外的一个非均匀剖面**（轴亏 `≈ −n·at_static`），
因此轴行确实需要一个**额外的设计约束**。三个候选（需 Lead 裁）：
(i) **把种子换成 n 尺度**（`S_k = 3 e_r·s·(r·w·n)`，`s = 1/(6 r_lu)`，即密度臂那个 `−1/(6 r_lu)` 的动量版），
让读侧修正回到 `O(n·u)` 而不再注入 Θ 尺度量 —— 但会改变上一档已测的 `SEED_AMP = 1` 结果，需重跑 5000 步验证；
(ii) 轴行显式 **r 加权质量守恒投影**（一个局部 3 点约束，不是全局椭圆求解）；
(iii) 接受"轴行 Θ 有 `O(1)` 静态偏差"、把轴向读数改从**内 2 行起**取（读数口径改，不改内核）。

### 8.19 n 尺度一阶账（Lead 裁定 (i)，）：字面式否决 / 载流子差式精确 / κ 闭环重判

> 本节是**新增节**（date），不改写 §8.7–§8.18 的正文；与它们冲突处以本节为准。
> 夹具与 §8.18 完全同一条：`nr=6`、`Θ=4811`、`n=1`、`τ=0.801777`、`ω=0.768180`、
> `MIRROR_FAC=r_0/r_1=1/3`、`PSEUDO_DP=100/2.31=43.290 Pa`。全部读数来自
> `scripts/experiments/ax_pressure_axis_replica.py`（复刻，纯 numpy）与验收台
> `scripts/experiments/ax_pressure_seedn_accept.py`；**`src/` 未改动**。

**1) 字面 (i)（把种子改成 `S_k = 3·e_r·s·(r·w·n)`，`s=1/(6 r_lu)`）实测：否决。**
零阶 Θ 账保留原式、读侧 κ=0.5 不变，只加一阶 n 载流子源项：

| `NSEED_AMP` | 轴行偏移@1 | @2 | @3 | max_rel@3 |
|---|---|---|---|---|
| `1.0`（brief 字面） | `−7.052e-01` | — | `−9.168e-01` | `1.906e-04` |
| `−0.90`（step1 归零点） | `≈0` | `+1.85e-01` | `+2.33e-01` | — |
| 0（= 8.18 原型） | `−3.333e-01` | `−8.56e-02` | `−3.115e-01` | `6.475e-05` |

幅度 `[−3,3]` 扫描：**不存在**任何给出不动点的幅度（step1 归零点不是任何推导值，且 step2/3 立即
走开）。机制：一阶矩不是可以单独加的自由量 —— 源项进入 `post = (1−ω)G+ωG^eq+(1−ω/2)S` 时，
`ΣeS` 的形状同时改写轴格的**一阶矩账**，于是它与零阶 Θ 账的 seed 必然互相打架（`ΣS` 不变、
`ΣeS` 变了）。⇒ §8.18 结论里 (i) 的字面写法（line 1097–1098）**不成立**。

**2) 缺口来源的归因（`--force-amp` 关/开力半）**：关 ⇒ step1 `−7.981e-05`；开 ⇒ `−3.333e-01`，
`dG` 从 `1.33e-08` 到 `1.11e-04`。⇒ 轴行 `−1/3` 缺口的**直接来源**是 split 力半把 `at_static`
（`(1/3)/r_lu`，未离散的几何常数）当源注入（载流子 n），与 `_flow.py:791-828` 的自述
（"几何半在轴行没有有限极限，不是任何东西的离散"）逐字吻合。

**3) 改对的形式：载流子差的两个"账"，缺一不可**（`--fix seedn`）：
- (a) **力半只看 u_r 项**：`at_r = a_r + at_static·(−2 s_f u_r/r_lu)`（即 §8.12 契约 b2-1/2 的落地；
  静态常量不进 split 力半，改由 seed 对记账）；
- (b) **读侧取回写成载流子差**：`m_r += 0.5·r·at_static·(Θ − n)` —— 前一截 `0.5 r at_static Θ`
  是零阶账自己的种子一阶矩，后一截 `0.5 r at_static n` 是一阶账**按它自己的载流子 n** 记的同一笔；
- 源侧 seed `3 e_r at_static (r w Θ)` **一个字符不改**（零阶书保持 Θ 载）。
系数不是新的：`0.5` 来自 `at_static = 2s`（`s = 1/(6 r_lu)`），`n` 是 `_mom_divisor` 里的 `rho0`。

**4) 四项验收原始读数**（`ax_pressure_seedn_accept.py`，MIRROR_FAC=1/3）：

| 项 | 读数 | 判据 | 判决 |
|---|---|---|---|
| A 固定点 5000 步 | `axis_off=+0.000000e+00`、`dP=+0.000e+00`、`max|dΘ|=1.819e-12` | `≤1e-6` / `<1 Pa` | PASS |
| A 固定点 40000 步 | `axis_off=+0.000000e+00`、`dP=+0.000e+00`、`max|dΘ|=1.819e-12` | 同上 | PASS |
| A 剖面 dΘ | `[0, 0, 0, −9.095e-13, −1.819e-12, 0]` | 无轴亏外升（`<1e-6`） | PASS |
| B `ΣrΘ` | ic `8.6598e+01` → 末态 `8.6598e+01`，漂移 `−1.421e-14`（相对 `−1.641e-16`） | 仍守恒 | PASS |
| C κ 窗（600 步） | 稳定到 1e-6 的窗 = **`{0.5000}` 单点**（0.4995→`−3.201`、0.5005→`+2.395`；0.48 blow@261、0.49 blow@504、0.54 blow@368） | 0.802 是否在窗内 | **不在**（0.8018 blow@14） |
| C' κ_n 窗（600 步） | `−0.5` → 精确 0；`±0.05` → 600 步 `±5.8e-02`（线性） | 推导值是否唯一 | `−1/2` 唯一 |
| D 特征值（40000 步末态） | `|λ|max=0.9999999996`；前 6 = `0.9999999996 / 0.9999768424 / 0.9999147920 / 0.9997964565 / 0.9996070638 / 0.9994074281` | `≤1+1e-12` | PASS |

对照（同夹具、同日）：改前 `seedp` 臂 40000 步 = 轴行 `−7.192657e-01`、`dP 31.14 Pa`、`ΣrΘ`
相对 `+5.820e-06`、剖面 `[4810.2807, …, 4811.2428]` —— **与 §8.18 的 `−7.19e-01` / `31.1 Pa` /
`5.8e-6` / `[4810.281 … 4811.243]` 逐位复现**，所以两节可直接对比。density 臂 40000 步仍
`max_rel=3.781e-16`、`axis_off=0`（未受影响）。

**5) κ 闭环的重判（回应 §8.18 第 4 条）**：§8.18.3 的诊断（读侧注入 Θ 尺度、动量账是 `n·u` 尺度）
成立，但由它推出的"解析 `κ=(1−ω/2)/ω=0.802` 应落进稳定窗"**被否决**：把 n 尺度那一笔按载流子差写进
**账**（而不是源）之后，轴格成为**机器精度不动点**（`3.781e-16`，与 density 臂逐位同值），
`κ` 由 seed 自身的一阶矩系数**推导为 `1/2`**、`κ_n` 由 `_mom_divisor` 的 `rho0` 推导为 `−1/2`，
不再存在"窗内可调参数"，也就不需要 0.802 来收口。⇒ 正确的闭环陈述是：
**尺度混同（Θ 载的读侧修正被当作 1 阶动量）⇒ 窗窄 + 慢记忆**（§8.18 实测）；
**按各账的载流子写 ⇒ 不动点精确、κ 变推导量**；体相转置仍只描述体相，不能移植到轴行。

**6) 镜像计权敏感性**：`--fix seedn` 在 `MIRROR_FAC=1.0` 与 `1/3` 下同为 `axis_off=+0.000e+00`
（密度臂 IC 的轴行 inward trio 为空，镜像因子不动它）；`MIRROR_FAC=3.0`（把 f 乘 3 的反例）⇒
blow@92。⇒ §8.17 的推导值 `r_0/r_1` 仍是唯一可用值。

**7) 状态精度 f32（预备件 E，Lead m00332 第 1 条）**：`--f32` 把复刻的状态换成 `np.float32`
（每格每步一次舍入 + f32 值块；真 Taichi f32 内核舍入更多，所以这是 f32 误差的**下界**）。

| 臂 / fix | dtype | `axis_off` | 伪 Δp | `max|dΘ|` | `dSig` |
|---|---|---|---|---|---|
| pressure seedn | f32 | `+3.471375e-04` | `+1.503e-02 Pa` | `1.604e-03`（第 5 行，`6.9e-02 Pa`） | `+0.0` |
| pressure seedn | f64 | `+0.000000e+00` | `+0.000e+00 Pa` | `1.819e-12` | `−1.421e-14` |
| density none | f32 | `+3.471375e-04` | `+1.503e-02 Pa` | `1.604e-03` | `+0.0` |

`ulp(Θ=4811)`：f32 `4.883e-04`、f64 `9.095e-13`。⇒ 判定：f32 残差是**状态量化地板**
（偏移 `< 1 ulp`，且与 density 臂剖面**逐值相同** ⇒ 不是 seed 偏置），f32 伪 Δp `0.015 Pa ≪ 1 Pa`
⇒ **f32 可接受**；但 100 Pa 信号只占 Θ 的 `~1/1000`（`~10^3 ulp`），④ 档仍按 f64 跑。

**8) r 通用性（预备件 F，Lead m00332 第 2 条）**：`at_static=(1/3)/r_lu`、`s=1/(6 r_lu)` 里的 `r_lu`
逐行变（`r_lu = i+0.5`），所以验收必须在两张网格、每一行上都成立。5000 步 f64：

| 网格 | `axis_off` | 逐行 `dΘ` |
|---|---|---|
| `NR=6` | `+0.000e+00` | `[+0, +0, +0, −9.09e-13, −1.82e-12, +0]` |
| `NR=12` | `+9.095e-13` | `i0..i11` 全部 `≤3.638e-12`（最大在 `i7`），其余 `0/±9.09e-13` |

两网格最大值都在 `ulp(Θ=4811)=9.095e-13` 量级 ⇒ 恒等式与 `r_lu` 无关，**系数里没有 `r_0=0.5` 这个夹具数**。

**9) κ 的代数身份与 ω 无关性（预备件 G，Lead m00332 第 3 条）**。不含任何数字的等式链：

```text
s          ≡ 1/(6 r_lu) = cs²/(2 r_lu)        (密度臂 -s seed 的系数)
at_static  ≡ (1/3)/r_lu = cs²/r_lu = 2 s      (未离散的静态几何极化)
κ          ≡ s / at_static = 1/2              (取回系数；r_lu、ω、n、Θ 全部消掉)
κ_n        ≡ −κ                               (同一笔几何量按一阶账自己的载流子 n 写)
```

⇒「稳定窗只有一个点」不是拟合出来的窄窗，而是**推导值恰好落在边界上**的形态：偏离 `1/2` 就是偏离推导值。
ω 扫描（500 步，`τ` 由 `ω=1/(τ+0.5)` 反推）：

| ω | `τ` | 体相 `(1−ω/2)/ω` | κ=0.49 | **κ=0.50** | κ=0.51 | 体相值 |
|---|---|---|---|---|---|---|
| 1.2 | 0.33333 | 0.333333 | `−1.286e+02` | `−1.819e-12` | `+4.971e+00` | blow@105 |
| 1.5 | 0.16667 | 0.166667 | `−5.251e+01` | `+0.000e+00` | `+8.239e+00` | blow@118 |
| 1.8 | 0.05556 | 0.055556 | `−1.316e+01` | `+0.000e+00` | `+6.552e+00` | blow@366 |

（表内是 `off@500`。）三个 ω 上 `κ=1/2` 都精确、`κ±0.01` 立刻偏、体相转置值全部 blow ⇒ κ 是推导量，不是窗内参数。

**10) 内核翻译：内核 == 复刻 `--fix none`；最小改动集是**三处**，不是两处（Lead m00604 已放行 (a)+(b)+(c)）**。

(a) 力半只留 `∝u_r` 项；(b) 源侧 Θ 载 seed `S_k += 3·e_r·at_static·(r·w_k·Θ)`；(c) 读侧
`m_r += 0.5·r·at_static·(Θ−n)`。三者的档位读数（`MIRROR_FAC` 见各行；@1 为第 1 步轴行偏移）：

| 档 | (a) | (b) | (c) | `off@1` | 后继 |
|---|---|---|---|---|---|
| `none`（= 改前内核） | ✘ | ✘ | ✘ | `+1.603e+03`（`axis_rel=3.333e-01`） | 40000 步发散 |
| `seedp`（§8.12 原型） | ✘ | ✔ | ✔（Θ/2，无 n 半） | `−3.333e-01` | 40000 步 `−7.193e-01`（§8.18） |
| `seedk`（Lead 原两处版：(a)+(c)） | ✔ | ✘ | ✔ | `+4.237e+03` | step4 `dΘ=−4.75e+04`，`dmass 1.3e-2` |
| (a)+(b) 无 (c) | ✔ | ✔ | ✘ | `−1.316e+03` | step3 `+2.741e+03`；**`dmass=0`（ΣS=0 的实测）** |
| **`seedn`（= 目标档）** | ✔ | ✔ | ✔ | `+0.000e+00` | 5000/40000 步全过（见 4) 表） |

- **内核 == `none` 的证明（读数级，不是假定）**：G4 静态探针 `ax_pressure_g4_static.py pressure 20`
  的 IC/step1 = `errMr=3.333e-01`（IC）/ `th_drift=3.333e-01`、`errMr=1.603e+03`（step1）；复刻
  `--fix none` step1 = `axis_off=+1.60333e+03`、`axis_rel=3.333e-01`、`u0_axis=−1.604e+03`。逐位对上。
  所以内核 split `_source` **当前没有**显式 Θ 载 seed 项 —— 改前内核的几何 seed 只来自力半的静态项
  （载流子 n）+ IC（`G=geq−0.5·src`，`a=0` 路径）。
- **配对代数（为什么 (b)、(c) 只能成对）**：(b) 的形状给
  `Σ_k S_k = 3·at_static·r·Θ·Σ_k w_k e_{k,r} = 0`（`Σ_k w_k e_{k,r} = 0`，速度表不变量 R35）⇒ **不注入质量**；
  而 `Σ_k e_{k,x} S_k = 3·at_static·r·Θ·Σ_k w_k e_{k,x}² = r·Θ·at_static`（`Σ w e_x² = 1/3`）⇒ 一阶矩账多出
  `r·Θ·at_static`。(c) 取回同一笔的**零阶载流子那半**（`0.5 r at_static Θ`）并按一阶账自己的载流子记
  `0.5 r at_static n = r·s·n`。⇒ (b) 单独：一阶矩账净增 `r·Θ·at_static` 而读侧按 `r·n` 除，`u` 直接是
  `Θ·at_static/n` 量级（`_flow.py:772-777` 记录的 `u=3208` 同族）；(c) 单独（`seedk`）：读侧取回了源侧
  从未注入的量，表内 step1 `+4.237e+03`。只有成对才既 `ΣS=0`（上表 (a)+(b) 无 (c) 的 `dmass=0` 证实）
  又把一阶矩账对齐到 `mr = r·n·u_r + 0.5·r·at_static·(Θ−n)`。
- **`seedn` 到底含哪几项（回答 Lead m00604 第 1 条）**：`seedn` = **复刻里既有的 Θ 载 seed**（`(b)`，与
  `seedp` 同一行代码、一个字符未改，幅度 `3·e_r·at_static`）+ `(a)` + `(c)`。**目标档就是 `seedn` 本身**
  （同系数、同幅度），所以内核照抄的是四项验收全过的这一档读数（0 / 0 / 1.819e-12 / ΣrΘ `−1.421e-14`）。
  与 §8.18 line 1097–1098 字面 (i) 的差异点名：字面的 `3·e_r·s·(r·w·n)` 把 n 账那一笔写进**源**且幅度是
  `s`；精确形式把 n 账那一笔写进**读侧**（`0.5·at_static = s`，幅度恰好相同，但位置在账不在源），而源侧
  那半是 Θ 载的 `at_static = 2s`。⇒ 「幅度 s 没错，位置错了」；字面式已被 1) 的表否决。
- `_flow.py:772-777` 的 `REJECTED` 注释针对的是**均衡形状**的 Θ 源（无读侧取回、注入 `u=3208`），
  与本节的 source 形状 `(b)` + 取回 `(c)` 不是同一个代数对象；本节 (b) 不能单独存在，注释的结论依然成立。

**11) 结论**：Lead 的 (i) **目标达成**（<1 Pa、40000 步无轴亏、ΣrΘ 守恒、谱不增长），但**实现位置必须
从源挪到账**：源侧只保留 Θ 载 seed，一阶账那一笔写进读侧取回（载流子差），并同时把 split 力半的
几何驱动限定为 `∝u_r`。落到内核是**三处**改动（(a) 力半、(b) 源侧 Θ seed、(c) 读侧取回），全部在
`ti.static(self.LBM._p_eq_split_pressure)` 分支内/内层调用里完成；`at_r` 那一行不许动，密度臂位级不受影响
（对照读数见 4) 与 8)）。内核四档：**① 已落地**（diff/位级哈希/门读数见 **12)**）、**② 已过**（`H1_UNIFORM`
20 步，见 **13)**）、**③ 已过**（G4 三条并列判据 + 计算式牙 + 两处种回 + 480 ppm 保留门，见 **14)**）、
**④ 未过/未跑**（带压差的 200 步尚未执行；同一脚本的梯度 H1 仍发散，见 13) 末条 —— 这是 ④ 的前置红灯）。
（本节为 追加；8.7–8.18 的正文与结论一字未改。）

**12) 内核落地读数（① 档，）**

**(a) 三处编辑**（`src/LBM/LBM_ax/_flow.py`，全部在 `ti.static(self.LBM._p_eq_split_pressure)` 分支/内层；
`at_r`、`at_z` 公共行一行未动）：

| 处 | 位置 | 代码 |
|---|---|---|
| (a) 力半 | `_source` split 分支 | `at_r_split = acceleration[0] - 2.0*sf*(1.0/3.0)*u[0]/(r_lu*r_lu)`；`force_r = rho0*at_r_split` |
| (b) 源侧 Θ seed | 同一 `return` 前 | `seed = 3.0*e9[k][0]*((1.0/3.0)/r_lu)*(r*w9[k]*rho)`；`return (...) + seed` |
| (c) 读侧取回 | `_macro_local`（`rho` 之后、`_mom_divisor` 之前） | `mr += 0.5*r*((1.0/3.0)/(r/dx))*(rho - _p_eq_rho0)` |

**(b) G4 静态探针（`ax_pressure_g4_static.py`，改前 → 改后）**

| 档 | 步 1 `th_drift` | 步 N | `vr` | 备注 |
|---|---|---|---|---|
| 改前 f64 `pressure` | `3.333e-01` | step2 起 NaN 家族 | `3.000e-01` | 报告 8.10 的 +⅓Θ |
| 改后 f32 `pressure` | `1.015e-07`（1 ulp） | step5 `3.045e-07`（3 ulp） | `8.557e-05`→`1.045e-04` | 有限、无 NaN 家族 |
| 改后 f64 `pressure` | `1.328e-08` | step20 `1.230e-07` | `7.837e-07`→`8.137e-06` | `errTh=1.890e-16`（1 ulp） |
| 改后 f64 `density`（对照） | `1.328e-08` | step20 `1.230e-07` | `1.629e-10`→`1.796e-09` | `errTh=1.890e-16` |

⇒ 两条臂的 `th_drift` **逐值相同**：该线性漂移（~5.8e-9/步）是 G4 夹具/IC 的共同产物
（`init_flow_strict` 的 IC 里 `ΣG/r` 与 Θ 差 `7.45e-9` + 拖曳瞬态），不是 split 臂的残漏。
⇒ `vr` 差 ~4800× = `Θ/n`：两条臂的**绝对径向动量**相同（`7.837e-07·n=1` vs `1.629e-10·Θ=4811`，
比值 1.0003），只是读它时用的载流子不同。⇒ ③ 的「f64 压力臂 <1e-13」只能按 `errTh`（1 ulp）或
**与密度臂平价**判；按 `th_drift` 的绝对门槛连密度臂都过不了（本报告 8.19 7) 与 G4 夹具腿都记了这条）。
`errMr` 同理：改后它等于**预期的**双账偏移（第 0 行），不再是误差。实测口径（③ 档探针
`_tmp/probe_g4_mom.py`，f64/`pressure`/n=1/Θ=4811，三步不变、相对误差 ~1e-16）：

    u_raw(i) = mr/(r·n) = −0.5·at_static(i)·Θ/n      （i=0: −1603.6667，i=1: −534.5556）

即动量书里存的是**Θ 的那一半**；`n` 的那一半由读侧取回 `0.5·r·at_static·(Θ−n)` 实现，所以偏移是
`0.5·at_static·Θ/n` 而**不是** `0.5·at_static·(Θ−n)/n`（两者差 `0.5·at_static = 1/3`，实测 1603.6667
vs 1603.3333）。写门时按实测口径算 expected（见 14)。

**(c) 密度臂位级三件套（关分支即等价的证据）**：在 `configs/` 下临时派生 `my_case_post.yaml`
（不进库）由母腿
`benchmarks/park3_ax/epsfit/ax_T879_epsfit_e0.54.yaml` 文本手术得到（`endTime 1.0`、
`checkpoint.interval 1.0`、`sampling.interval 0.5`，输出目录 `runs/pfverify_post_*`；生成脚本
`_tmp/derive_post_cfg.py`，不进库），跑 `.venv\Scripts\lbm.exe -c configs/my_case_post.yaml` 200 步：

| 产物 | 改后 sha256 | 与改前基线（`runs/pfverify_work_*`） |
|---|---|---|
| `step_0000000.npz` | `ca6faac53ff1962ece2cda61eb2162f5e84cec2ec707f815a2d54b48c52ec9a7` | **相同** |
| `step_0000200.npz` | `a4306c27f85f04e92be9c1eee95d0b1c5233d4c13450240bdf845be1b94f08a7` | **相同** |
| 14 个 sampling CSV | 逐文件哈希见 §3.3 表 | **14/14 相同** |

**(d) 门（R86：翻极性不删腿）**：三条腿编码的是改前契约，按「断言新契约 + 保留牙」改写，没有删：

| 腿 | 改动 |
|---|---|
| `test_p2_pressure_arm_source_is_pressure_neutral_and_carries_rho0_a` | 一阶矩解析式改成 `r·ρ0·a_t^split + r·Θ·at_static·e_r`；`ΣS=0` 判据保留 |
| `test_p2_source_moments_are_exact_for_a_sweep_of_states` | 同上（三组 (Θ,u,a) 扫描腿保留） |
| `test_g4b_the_pressure_arm_gains_one_third_theta_on_the_first_step` → `..._holds_theta_to_the_representation_floor` | `0.32<drift<0.35` / `vr>=0.29` 翻成 `drift<1e-6` / `vr<1e-6`；**牙**改成断言 `1.5e3<errMr<1.7e3`（双账偏移在场且不漏进 Θ） |
| `test_g4_pressure_arm_reaches_the_reference_static_drift_in_f64` | 去掉 `xfail`（reason 是「b2 未落地」）与不可达的绝对 `drift<1e-13`；改成 ①`drift ≤ 4×参考臂` ②**绝对径向动量** `n·vr ≤ 4×Θ·vr_ref` ③`errTh<1e-12`；读数印比值 |

读数：`pytest tests/axisym/test_ax_pressure_format.py tests/axisym/test_ax_eqsplit_tombstone.py -q`
= **37 passed / 1 xfailed**（173 s；xfailed 是 H1 端到端腿，属 ② 档）；`ruff check` 两文件 + `_flow.py`
= All checks passed。

**(e) 一处与 brief 不符的现场事实**：brief 点名的保留门
`test_density_arm_seed_cancellation_residual_stays_under_1e3` **在当前树里不存在**（全仓 `grep` 零命中；
报告 8.14 的「③ 内核护栏」把它写成「新增门」，但从未落盘 —— 前两次 `git stash -u` 事故后也没人补）。
它属 ③ 档（读 `at_r` 残差 `i=0` `3.19e-4` / `i=1` `8.16e-5`，断言 `<1e-3`），③ 时补写并自证有牙。

**13) ② 档：`H1_UNIFORM=1`（Θ 恒定、杀掉梯度）20 步，两臂同夹具**

跑法：`PYTHONPATH=src H1_UNIFORM=1 python scripts/experiments/ax_pressure_h1_darcy.py 2 20 {pressure,density}`
（`H1GAUGE {"dtheta_per_cell": 96.21329211746523, "theta_out": 9621.329211746523}`；两臂 IC 均为
`th=[9621,9621]`、`uz=2.5e-3`；Θ 单位，`θ=n·p/p_ref`）。

| 臂 | `θ_max − θ_out` | Θ 范围 min..max | `closure_max_rel` | `axis_vr_absmax` | `vmax` | `dp_reading_A` | 有限性 |
|---|---|---|---|---|---|---|---|
| `pressure` n=2 | `+8.66e-4`（rel `9.0e-8`） | `9621.327148..9621.330078` | `1.014998e-07` | `8.557020e-05` | `8.515e-06` | `0.0` | `finite_G/v/rho` 全 true |
| `density`（对照） | `+8.66e-4`（同值） | `9621.325195..9621.330078` | `1.014998e-07` | `9.710645e-09` | `8.673e-09` | `0.0` | 全 true |

- `dtheta_meas=0.0`、`dp_reading_A=dp_reading_B=0.0` ⇒ **伪 Δp = 0**；Θ 只动 f32 量化地板
  （`ulp(9621.33)=4.883e-3`，实测跨度 `2.93e-3` < 1 ulp）。
- 20 步后 `uz` 从 `2.5e-3` 衰减到 ~`8.5e-6`：均匀 Θ 无梯度 ⇒ Darcy 无平衡流动，拖曳把入口速度吃掉，
  这是该诊断的**预期**（`H1_UNIFORM=1` 只查载体账，不查压差反演）。
- 平价（f32 地板附近，仅作记录）：`n·vr_p = 2×8.557e-05 = 1.711e-04` vs
  `Θ·vr_d = 9621.33×9.711e-09 = 9.343e-05` ⇒ 比值 **1.83**（Lead (a) 的带 `[0.5, 2]` 内）。
- ⇒ **② PASS**（Θ 恒定、`axis_off=0`、伪 Δp=0、两臂平价、全有限）。
- **给后来人的判据（Lead 追加）**：压力臂的速度读数永远比密度臂小 `Θ/n` 倍；比较时必须换成
  动量 `ρ·v` 或乘回 `Θ/n`，否则会把「载流子不同」误判成阻尼（本表 `vr` 差 8800× ≈ `Θ/n/2`，只看 `vr`
  就会得出「压力臂阻尼大」的错误结论）。
- **同一脚本的梯度版仍红（现场事实，影响 ④）**：非 `H1_UNIFORM` 的 `1 20 pressure`
  （`theta_out≈4810.66`、`dtheta_per_cell=48.107`）在 step10 `θ_max=1.296e+06`、step20 全 NaN
  （`finite_G/v = false`，`dp_reading_A=0`）⇒ ② 只覆盖「Θ 恒定」；带压差的 H1 尚未通过，
  见 15) 的交接结论。

**14) ③ 档：G4 静态门三条并列判据 + 计算式牙 + 两处种回 + 补写 480 ppm 保留门**

**(a) `test_g4_pressure_arm_reaches_the_reference_static_drift_in_f64`** 改成三条**并列**判据
（Lead (a)：绝对 `th_drift` 不作验收，因为它是 IC 的 `ΣG/r − Θ = 7.45e-9` 加拖曳瞬态的产物）：实测
`errTh = 1.890e-16`（`<1e-12` ✓）、平价 `|n·vr_p|/(|Θ·vr_d|) = 2.199e-06/2.395e-06 = 0.9182`
（带 `[0.5,2]` ✓；另一探针路径读数 `1.0003`，两者同在带内）、`th_drift` 比 = `1.000`
（`≤4×` ✓；改前该腿是 `xfail`）。

**(b) `test_g4b_the_pressure_arm_holds_theta_to_the_representation_floor`** 的牙从硬编码
`1.5e3<errMr<1.7e3` 改成**计算式** `expected = 0.5·at_static·Θ/n`（`at_static=(1/3)/r_lu`、`r_lu=0.5`、
Θ、n 从 `G4_SUMMARY` 读），加残差断言 `|errMr − expected| < 1e-4`（「没有别的漏项」）。实测
`errMr = 1.603666706e+03` vs `expected = 1.603666707e+03`（rel `1.7e-9`，残差 `1e-6`）。
注：每步控制台行只有 3 位有效数字（`errMr=1.604e+03`）⇒ 门读 `G4_SUMMARY` JSON 的全精度值
（首轮就是被 3 位有效数字坑成 `1604.0` vs `1603.6667`）。

**(c) 种回验证（R62，两处都做；做完内核按快照复原）**：正常内核
`sha256=22CD42FAC5255272DB64EDE3DE40DA4F1A23FF3606F5F58661DFC3C248D1D60E`。

| 变体 | IC 读数 | step1 | step3 | 判决 |
|---|---|---|---|---|
| (b) 源侧 `seed` 乘 0（去掉 Θ 载种子） | `u_raw = 0` | Θ `7.327923e+05` | Θ `8.855e+19` | **RED** |
| (c) 读侧 `mr +=` 乘 0（去掉取回） | `u_raw = −1603.667`（不变） | Θ `7.285574e+05` | Θ `5.565e+21` | **RED** |

⇒ 两半**成对**才有不动点：任一半单独存在都会发散（这也是 8.19 10) 配对代数段的数值证据）。

**(d) 补写 480 ppm 保留门**：新文件 `tests/axisym/test_ax_drag_seed_cancellation_480ppm.py`
（名字按 Lead (c) 建议，可 grep；原 brief 里的
`test_density_arm_seed_cancellation_residual_stays_under_1e3` 从未落盘）。夹具 = G4/H1 工作点
（`NU_LU=0.267258`、`β=6414.219`、`Dc_lu=6e4`、`eps=0.4`），读数**从求解器回读**（R64：两条整合器
显式钉位，不靠默认）：

| 腿（钉住的 lane） | `a_r` | `at_r` | `at_r/at_static` | 解析 expected | 判据 |
|---|---|---|---|---|---|
| 代数闭合（`seed=True, expint=False`） | `−6.663478e-01` | `+3.188849e-04` | `4.783273e-04` | `1/(1+β·f_rec/2) = 4.782451e-04` | `<1e-3` 且 rel `1.7e-4` |
| 精确交换（`seed=True, expint=True`，`set_poro_Darcy_high` 默认带） | `−3.333333e-01` | `+3.333334e-01` | `5.000001e-01` | `−(1−e^{−β f})·s = −3.333333e-01` | rel `1e-6`、比值 `0.5±1e-6` |
| 关 lane（`seed=False, expint=False`） | `0.0` | `+6.666667e-01` | `1.000000e+00` | `= at_static` | `a_r<1e-6` 且比值 `>0.99` |

- 工作点回读值：`r_lu=0.500`、`tau_paper=0.801777`（=`3ν`，**不是** `τ+1/2`；`_macro_local` 传的是
  `3·_mu_lu`）、`f_rec=0.651670`、`s=3.3333e-01`、`β=6414.219`。三腿合计 **6.15 s**。
- **lane 现场事实（写门时才暴露）**：`set_poro_Darcy_high` 会**同时**打开
  `_drag_seed_compensation` 与 `_drag_exact_expint`（`arm_darcy_high_lane`），所以「高阻力道」的
  `a_r` 是 `−(1−e^{−β f})·s = −s`，只剩 `at_static/2`、**没有** 480 ppm 抵消；480 ppm 属于**代数**闭合
  （生产默认 `τ=3ν` 道）。两个 lane 都写进门是 R64 的要求：默认整合器一翻，单 lane 的门会静默变成
  在测另一条道。
- 8.9 的旧读数 `i=0` 残差 `3.19e-4` 与本次代数道的 `3.188849e-04` 一致（同一 lane），未失效。

**(e) 门集合读数**（`pytest tests/axisym/test_ax_pressure_format.py
tests/axisym/test_ax_eqsplit_tombstone.py tests/axisym/test_ax_drag_seed_cancellation_480ppm.py -q`）
= **40 passed / 1 xfailed**（192.86 s；xfailed 仍是梯度 H1 端到端腿，见 13) 末条）。

**15) 梯度 H1 阶梯定位（Lead 指派；(a)(b)(c) 三步，不碰 `src/`，）**

> **勘误（，按 R72 只加横幅、不回写正文）**：本条的阶梯读数是**作废**的——它们取在
> 「`solid` 守卫把 z 面闭合整体关掉」的夹具上（见 17)(a)），面行读数是周期 wrap 伪影而非闭合误差。
> 夹具修好后（H1/G4 两行面格 `solid = 0` + G5 活性腿）的重跑读数见 18)(c)。仍然成立的部分是**定位**：
> 失稳在出口行与面邻行、不在轴行。

仪器：`_tmp/h1_ladder.py`（临时探针，**不入库**；同一 H1 夹具 + 四个诊断旋钮 `LAD_GRAD`（∇Θ 开/关）、
`LAD_VZ`（入口/初始 uz，LU）、`LAD_GRAD_SCALE`（∇Θ 缩放）、`LAD_IN_TH=up`），每步打 `|v|max` 与其
`(i,j)` 位置、逐行 `Θ/v_r/v_z/raw 一阶矩`、以及 j=0/1/2/mid/NZ−2/NZ−1 的 Θ/v。

**(a) ∇Θ 有、入口 uz = 0**：`step2` 先坏（`θ_max` 从 `6.74e3` 跳到 `1.52e4`，`θ_min` 撞 `EPS=1e-12`），
`step3` `θ_max=5.72e6` ⇒ 这不是有效判别项：∇Θ 在场而 uz=0 时**解析动量平衡被破坏**（每步体力
`cs²·ΔΘ/n = (1/3)·48.1 = 16.0` LU，是 `VELOCITY_LIMIT=0.3` 的 53 倍），任何显式格式都必然先撞限幅。

**(b) 入口 uz 照旧（`U_LU=2.5e-3`）、∇Θ = 0**：20 步**不坏**。`|v|max` `2.5e-3 → 3.48e-5 → 8.6e-6`
（这就是 ② 的 `axis_vr_absmax=8.557e-05` 那条），Θ 跨度 `2.93e-3 < 1 ulp(4811)=4.883e-3`。

**(c) 两者都有 = 原红灯**：`step1` 就把 `|v|` 顶到 `3.000e-01`（= `VELOCITY_LIMIT`），位置
`(i=0, j=0)` 入口轴角；`step2` Θ 被摧毁（`θ_min=1e-12`、`θ_max=1.52e4`），`step3` `5.72e6`。
同一步的 `j=0` 行 Θ 掉 `−329`、`j=NZ−1` 行涨 `+328`，而**中间各 j 一点没动**。

**(i) 坏在哪一行：不是轴行。** 三步里 `|v|max` 的位置依次是 `(i=0,j=0)`→`(i=0,j=1)`→`(i=0,j=26)`，
但 `argmax(|vr|+|vz|)` 一直落在 `(i=5,j=0)` / `(i=5,j=40)` 的**壁角**，即**轴向两条面行**
（`j=0` 入口行、`j=NZ−1` 出口行）；轴行的**物理** `v_r` 全程只有 `1e-4…4.5e-3` 量级，从来不是最大项。
本夹具的 ∇Θ 是**轴向**的（`theta = theta_out + dθ·(L_LU−j)`），沿 r 完全均匀 ⇒ **`∂rΘ` 这个机制在本
夹具里根本没被激发**，阶梯读数不能用来支持或否证「种子按 Θ 加权 ⇒ 环向求和误差 ∝ `∂rΘ`」。

**(ii) 坏之前的残差是否 ∝ ∇Θ：不是。** 把 ∇Θ 按 `s` 缩小、同时把平衡速度也按 `s` 缩小（自相似族）：

| `LAD_GRAD_SCALE` | 入口 uz | `step1` |v|max | 位置 | 后续 |
|---|---|---|---|---|
| 1 | 2.5e-3 | `3.000e-01`（限幅） | (0,0) | step2 崩 |
| 1e-2 | 2.5e-5 | `3.000e-01`（限幅） | (0,0) | `vr_ax` 2.8e-2，Θ 只动 1e-3 |
| 1e-3 | 2.5e-6 | `1.563e-01` | (4,0) 壁角 | 单调衰减 0.156→0.064（10 步），不崩 |

若残差 ∝ ∇Θ，`1e-3` 档应比 `1` 档小 1000 倍；实测只小 2 倍（且仍 ≫ 物理速度 `2.5e-6`）。同时该档的
**内部** `v_z` 从 IC 的 `2.5e-6` 跳到 `8.0e-3`（3200 倍）而对各 i 相同 ⇒ 是一笔**加在整条面行上的
台阶式扰动**，与 ∇Θ 的大小无关、只与「∇Θ 是否为零」有关。

**(iii) 判别项：同一 IC/BC 下密度臂能活。** `arm=density`、`∇Θ` 原样（×1）、`uz=U_LU`：
`step1` `|v|max=3.074e-02`（不是 0.3），逐步衰减 `2.2e-2 → 1.6e-2`（step5），Θ 缓慢松弛
（`4810.7..6735` → `4950.8..6593`），**全有限**。⇒ 夹具 + 进出口 BC 本身活得下来；崩的是
**压力臂的轴向面闭合**。

**(iv) 现场定位（代码层，未改）**：压力臂的一阶矩账面在 `_source`（8.19 (b)）之后是
**Θ 尺度**的 `−0.5·(1/3)/r_lu·Θ/n`（本夹具 `Θ=4811` ⇒ `≈1603`），而轴向面的 Zou–He 闭合
`open_z_missing_pop_bc`（`_flow.py:2432-2540`）给一阶矩的目标是
`mr = mrho·u0r_bc`，其中 `u0r_bc = strict_raw_velocity(...)`（`_flow.py:2339-2354`）仍是**密度臂的反像**
`u_phys·(r+τ/3)/r − 1/(6 r_lu)`——只有 ±`s` 那一笔，没有 Θ 尺度那一笔。于是
`∇Θ ≠ 0` 时该面行**每步**被压回 O(1) 的账面、与内部 O(Θ/n) 的账面差一笔；`∇Θ = 0` 时该差值恒定、且
面行的宏观量是被 BC 直接盖章的（`v[i,j]=u_phys`），所以 ② 看不出来。这一处**不是 8.19 引入的**
（`seedp` 时代内部账面已是 Θ 加权），但 8.19 把内部账面固定成 Θ 尺度后，失配的量级变成 `Θ/n`。

**(v) 对 ④ 的直接含义**：④ 的夹具同是 `[axis, wall, inlet, outlet_pressure]`，且它的 gauge 被 Zou–He
闭合逼成 `theta_out = 100·dθ_cell` ⇒ **`ΔΘ_total/Θ = 0.4`**，正是 (c) 这一档 ⇒ 在 (iv) 修掉之前，
④ 大概率以同一条面闭合红灯失败，而不是以「Δp 反演超 2 %」失败。见 16) 的交接状态。

**16) 交接状态（ 本轮结束时，供下一次接手）**

- **已完成**：8.19 的三处内核改动（12) 读数，密度臂位级 16/16 不变）；②（13)）；③（14)：G4 三条并列判据、
  计算式牙 + 两处种回、480 ppm 保留门 `tests/axisym/test_ax_drag_seed_cancellation_480ppm.py`）。
  门集合 `pytest tests/axisym/test_ax_pressure_format.py tests/axisym/test_ax_eqsplit_tombstone.py
  tests/axisym/test_ax_drag_seed_cancellation_480ppm.py -q` = **40 passed / 1 xfailed**。
- **未完成/红灯**：④（200 步有压差）**未跑**；它的前置红灯已在 13) 与 15) 定位到**轴向面闭合的
  一阶矩反像**（`strict_raw_velocity` / `open_z_missing_pop_bc`），**不是** 8.19 的轴行种子。
- **工作树**（**未提交**，按用户要求留给复核）：`M docs/audit/ax_reaudit/pressure_format_arm.md`、
  `M scripts/experiments/ax_pressure_axis_replica.py`、`M src/LBM/LBM_ax/_flow.py`、
  `M tests/axisym/test_ax_pressure_format.py`、`?? tests/axisym/test_ax_drag_seed_cancellation_480ppm.py`、
  `?? scripts/experiments/ax_pressure_seedn_accept.py`、`?? configs/my_case_post.yaml`。
  内核 `src/LBM/LBM_ax/_flow.py` 的 `sha256 = 22CD42FAC5255272DB64EDE3DE40DA4F1A23FF3606F5F58661DFC3C248D1D60E`
  （种回实验后按快照复原过，位级校验）。
- **复刻档位**（`scripts/experiments/ax_pressure_axis_replica.py`，与内核同构的 numpy 版）：
  `--fix seedp|nseed|seedn|seedk|none`、`--kappa/--kappa-n/--nseed-amp/--force-amp/--mirror-fac/--out-fac/
  --f32/--omega/--profile/--jacobian`；验收台 `scripts/experiments/ax_pressure_seedn_accept.py`
  （段 A–G，`ALL PASS` 落 `_tmp/accept_seedn_full.txt`）。
- **下一步（待 Lead 裁定）**：修 15)(iv) 那条面闭合（把 split 臂的 `u0r_bc` 反像补上 `Θ` 尺度那一笔），
  再跑 ④；**不要**先动 8.19 的三处（②③ 的门已经把它们钉住了）。

**17) 面闭合二次阻塞（ 深夜，待 Lead 裁定）：这两个夹具里闭合根本没跑 + 分账在 z 面退化**

> **后续（）**：Lead 裁定**夹具修、守卫不动**（必须补活性腿）且 **A2/A3 都不采用**，改「两本账一起解
> trio」。落地代码、活性腿与重跑读数见 **18)**；(a) 的夹具结论已采纳（H1/G4 面行 `solid = 0` + `test_g5_*`），
> (c) 的两个候选修法作废。

(a) **夹具/守卫**：`apply_flow_BC`（`_flow.py:2676-2684`）的守卫是 `if self.LBM.solid[i, j] <= 0:`，而 `solid`
是**体积分数**（`_acceleration` 里 `eps = 1 - solid`），H1/G4 夹具写 `solid.fill(1 - POROSITY) = 0.6` ⇒ 守卫对
每个面格都为假 ⇒ **inlet/outlet 的 z 面闭合从未执行**，夹具退化成 z 向周期 wrap。证据（`_tmp/probe_bc.py`，
顺序 `ab_step_fluid → apply_flow_BC → ab_macro_from_G`）：`apply_flow_BC` 前后 9 分量场逐位相同
（`th(j0/j1/jmid/j40) = [6406.20, 6686.82, 5772.80, 5139.39]` 两次打印一致），`v` 的 `0.300` 是
`ab_macro_from_G` 读 BC 前垃圾得到的 ⇒ 15) 里「j=0 Θ −329 / j=NZ−1 +328」是 wrap 伪影、不是闭合误差。
把两行面格 `solid` 置 0（`LAD_FACE_FREE=1`）后闭合立刻生效：j=0 行 `mz/(r n) = +2.42889e-03`（≈ `u0z = 2.5e-3` ✓）、
`mr/(r n) = −2239.63`（(A) 的 Θ 尺度反像生效；解析 `−0.5·at_static·(Θ−n)/n = −2239.30`）、Θ = 6718.90。
生产母腿的 `solid` 只来自球区（z ∈ [0.1373, 0.1627]）⇒ 它的 j=0/nz−1 行 `solid = 0`，闭合在生产里**跑**，
只有这两个均匀孔隙率夹具把它关掉了。

(b) **分账在 z 面退化**（真缺陷，split 臂独有）：j=NZ−1 的未知 trio {2,5,6} 的 `e_z` 全为 +1（j=0 的 {4,7,8}
全为 −1）⇒ 质量方程与轴向动量方程**共用同一个自由度**：`trio_sum = B + C1` 同时决定 `ΣH = rΘ` 与 `Σe_z H = C1`。
密度臂两账同载流子 ⇒ `C1 = ρu` 自洽；split 臂 `Σe_z H` 应等于 `r·n·u`，于是闭合给出 `u = C1/(r·n)` ——
分母错 `Θ/n` 倍。实测（i=0, j=NZ−1, `LAD_FACE_FREE=1`）：`A = 1.60355`、`B = 0.404898`、`rrho = r·Θ_bc = 2.40533`、
`C1 = −8.02e-03` ⇒ `mz/(r n) = +16.0356`，而物理值 `C1/(r·Θ_bc) = −3.33e-03` ⇒ `v_z` 撞 `VELOCITY_LIMIT`，
下一步出口行被毁（`dth(j=NZ−1) = +4.096e+06` @step5，`LAD BLOW at step 6`，即使 inlet 行已经正确）。

(c) **归因改写**：(A) 的径向一阶矩反像是**必要但不充分**；梯度 H1 红灯的主因是 outlet 行的分母（质量残差 ÷
动量载流子）。两个候选修法（待裁定）：**A2** 出口用质量载流子求速度（`u0z = C1/(r·Θ_bc)`）并按
`Σe_z = r·n·u0z` 重写 trio ⇒ 出口行 Θ 会浮 `(B + C1)/r ≈ 794`（一行）；**A3** 把流送后的面行整行按
`Θ_bc/Θ_streamed` 缩放（质量精确、动量同比缩放 ⇒ u 保持），代价是面行的 seed 读回也要同比缩放。
两者的共同前提是 (a)：夹具必须让闭合真正跑起来（H1/G4 给两行面格 `solid = 0`，或把守卫改成 `solid < 1.0`
——后者会动密度臂位级判据，须先跑三件套）。

**18) 面闭合两本账（Lead 裁定第 2 条）：落地、活性腿、(b)(c) 重跑，**

(a) **夹具 + 守卫（R70 活性腿）**。`apply_flow_BC` 的 `solid <= 0` 守卫**未改**（生产语义：母腿 j=0/nz−1 行
`solid = 0`，闭合在生产里一直在跑）。改的是两个**均匀孔隙率夹具**：`scripts/experiments/ax_pressure_h1_darcy.py`
在 `solid.fill(1 - POROSITY)` 之后把 j=0 与 j=NZ−1 两整行写 0，`scripts/experiments/ax_pressure_g4_static.py`
同样四行（用 `H1.NZ`）。活性腿 `test_g5_the_face_closure_is_live_and_the_guard_is_what_silences_it`
（`@parametrize free_face_rows=[False, True]`，数 `ab_step_fluid → apply_flow_BC` 前后逐位不同的元素）：

| `free_face_rows` | `solid[0,0]` | changed pops | changed rho | changed v | 判决 |
|---|---|---|---|---|---|
| `False`（旧夹具，周期 wrap） | 0.60 | 0 | 0 | 0 | 断言「闭合没跑」= 有牙 |
| `True`（新夹具） | 0.00 | 30 | 5 | 5 | 断言 `n_g+n_rho+n_v > 0` 且 `n_rho > 0` |

没有这条腿，15)/17) 的「面行读数」会以 wrap 伪影的形式看着完全正常——这正是它要求存在的理由。

(b) **两本账 trio（出口两个面）**。`_flow.py` 新增两个 `@ti.func`（`:2402`、`:2435`，密度臂分支逐字等于旧式）：

```
_outlet_trio_scale(C1, rho_bc):    split → C1 * (n / Theta_bc)          else → C1
_outlet_speed_divisor(mrho, rrho): split → rrho = r * Theta_bc          else → mrho
```

两个 outlet 分支（j=0 `:2575-2584`、j=NZ−1 `:2638-2648`）改成

```
D = _raw_moment_r(mrho, u0r_bc, rho_bc, r, i, j) - (H1 - H3)
X = _outlet_trio_scale(C1, rho_bc)
G[2] = G[4] + (2/3)X ; G[5] = G[7] + X/6 + 0.5D ; G[6] = G[8] + X/6 - 0.5D
if split:  G[0] += (C1 - X)                # 质量残差 = dtheta = C1*(Theta_bc - n)/Theta_bc
u_face = (u_phys[0], +-C1 / _outlet_speed_divisor(mrho, rrho), 0)
```

Lead 的验收式（旧代码隐含 `A = 0` 才把分母错成 `Θ/n`）：`A = r·u_z·(Θ_bc − n)`，等价地
`dtheta = C1·(Θ_bc − n)/Θ_bc`。实测（i=0, j=NZ−1, `Theta_bc = 4810.66`, `n = 1`, `rrho = 2.40533`,
`C1 = −8.02e-3`）：`A = C1·(Θ_bc−n)/Θ_bc = −8.0183e-3`，而旧闭合里同位置携带的是 `1.60355` ⇒ **差 200 倍**，
与 Lead 的预估一致。修后出口行实测 `mz/(r n) = +3.34531e-03`（≈ 物理 `3.333e-3`，旧值 `+16.0356`），
入口行 `mr/(r n) = −2239.63`（解析 `−0.5·at_static·(Θ−n)/n = −2239.30`）。

(c) **硬约束（Θ_bc = n 逐位等价）**。新测试 `test_g6_the_outlet_two_book_scale_reduces_to_the_density_arm_at_theta_equal_n`
（经 kernel 直接调两个 helper，f32）：`Theta_bc = n = 13` 时 split `X = −8.019999601e-03` **与密度臂逐位相同**、
`split divisor = rrho = 3.250000000e+01`、`density divisor = mrho = 5.000000237e-04`；
均匀 `Theta = n(1+delta)`、`delta = 1e-3` 时 `X = −8.011987433e-03` 与解析 `C1·n/Θ_bc` **逐位相同**，
`dtheta = −8.012168109e-06`（≈ `C1·delta = −8.02e-6`）。种回腿
`test_g6_seed_back_dropping_the_mass_residual_is_off_by_theta_over_n`：丢掉质量残差时出口回读
`u_naive = 1.604002e+01`、质量载流子口径 `u_mass = 3.334262e-03`，比值 `4810.7 = Θ_bc/n`——即 17)(b) 的实测症状
被写成一条可判据的腿。源码扫描器（`_site_faults`）的第 18 站点同步改成新契约，并加 3 条种回：
去掉 `(C1 - X)`、把 `_outlet_trio_scale` 退回 `C1`、把出口回读换回 `mrho` 都必须报红（P3 四条腿全绿）。
门集合（`test_ax_pressure_format.py` + `test_ax_eqsplit_tombstone.py` + `test_ax_drag_seed_cancellation_480ppm.py`）：
**44 passed / 1 xfailed / 265.72 s**（xfailed = 梯度 H1 端到端腿，见 (d)）；`check_syntax.py` exit 0、
`check_doc_links.py` exit 0（204 files / 1624 tokens / known 69）、`ruff check` 六个改动文件 All checks passed。

(d) **(b)(c) 重跑**（夹具修好、闭合真正执行；`_tmp/h1_ladder.py`，n=1、`theta_out = 4810.664606`、
`dθ_cell = 48.106646`）：

| 夹具 | 精度 | 结果 |
|---|---|---|
| (c) ∇Θ + 入口 uz | f32 | step1 `vmax = 3.000e-01`（撞限幅）、step6 NaN（闭合修前是 step2 崩） |
| (c) ∇Θ + 入口 uz | **f64** | **step10** NaN；`MAXV` 在 `(i=0, j=NZ−1)`，面邻行 `vz = −2.837e-01/+2.460e-01/+3.000e-01` |
| (b) ∇Θ = 0、入口 uz | f64 | **稳定 20 步**：Θ `[4810.665, 4810.680]`、`vmax = 1.250e-3` 恒定、`fin = True` |
| 对照 density + ∇Θ | f64 | **稳定 20 步**：Θ `[4810.665, 6707.212]`、`vmax 1.526e-2 → 1.216e-2` 衰减、`fin = True` |

⇒ **(b) 通过；(c) 仍红**，且红的不是面闭合：闭合关掉时更早崩（step2），闭合修好后推迟到 step6(f32)/step10(f64)，
而同一夹具下 density 臂与「压力臂 + 均匀 Θ」都稳定。**f32 在 Θ/n = 4811 下根本无法分辨这个夹具的速度**：
`ulp(|mz/r|) = ulp(1603.67) = 1.22e-4`，除以 `r = 5e-4` 得速度分辨率 `≈ 0.24`，与 `VELOCITY_LIMIT = 0.3` 同量级；
f64 只把崩推后 4 步 ⇒ 剩余不稳是**离散/格式层面**的，不是舍入。候选机制（待验证、不为它改夹具）：压力臂零阶账的
守恒式是 `∂_t Θ + ∇·(n u) = 0`（Θ 被 `n u` 平流），而动量方程由 `−(c_s²/n)∇Θ` 驱动；`Θ/n = 4811` 时两账时间尺度
差 `Θ/n`，有梯度时出现显式格式撑不住的快模态。这与 H1 夹具的刚度 `beta·u/c_s² = 48/格`（40 格上 Θ 相对变化
40%）一致，**不是夹具随手设错的数值**。

(e) **密度臂位级三件套（闭合改动后重跑）**：`runs/pfverify_post_ckpt` 的 `step_0000000.npz` =
`CA6FAAC53FF1962ECE2CDA61EB2162F5E84CEC2EC707F815A2D54B48C52EC9A7`、`step_0000200.npz` =
`A4306C27F85F04E92BE9C1EEE95D0B1C5233D4C13450240BDF845BE1B94F08A7`、14 个 sampling CSV 与改前
`runs/pfverify_work_sampling` 逐文件相同（`csv=14 diff=0`）⇒ **密度臂位级不变**（新 helper 的密度分支返回原值，
`_outlet_speed_divisor` 返回 `mrho` 即旧表达式；`G[0] += (C1-X)` 只在 split 分支）。

(f) **结论**：面闭合的两本账是**真缺陷并且已修**（(A) 的径向反像必要但不充分，Lead 判断正确）；④ 的前置红灯
仍未消，按 Lead 指令**保留红灯**、不调夹具/κ。④ 之前需要先确认 (d) 的候选机制——若确认是零阶账平流速度与压力
驱动的时间尺度分离，则「H1 这种 40 格 40% 压力变化的夹具」本身就不是该格式的合法工作点，④ 应该换一个
`Θ/n = O(1…10)` 的压差夹具（这属于夹具语义，需 Lead 裁定，不在本轮权限内）。

**19) 档位验证（Lead 裁定 (b)，）：`Θ/n = 4811` 的红灯是「档位」造成的，格式未被证伪；
f32 在该档根本不具备测这个夹具的分辨率**

(a) **物理来源与 gauge 目标值**。`Θ = 4811` 是把 1 atm 的**绝对**压力塞进 `m = p/cs²`：

```
p_abs /(ρ_ref·u_ref²) = 101325 / 0.0621   = 1.632e6     # LU 压力量级
Θ_abs = p_LU / cs²_LU = 3 · 1.632e6       = 4.896e6     # 绝对压力对应的零阶矩
ΔΘ(100 Pa) = 3 · (100 / 0.0621)           = 4830        # 只有 100 Pa 的那部分
ΔΘ/Θ_abs = 100/101325                     = 9.87e-4     # = Lead 的 Θ/n = 9.9e-4（复算一致）
```

即：`Θ/n = p'/(cs²·ρ_0)` 只有在 `ρ_0 = Θ_abs`（环境压力载体）时才等于 `9.87e-4`；本夹具取 `n = 1` 而
`Θ = 4811`，于是 `Θ/n = 4811`——**零阶矩与一阶矩差 3 个半数量级**。压力基格式要求 `Σf = Θ` 与一阶矩的
`n·u` 载流子同量级，所以零阶矩在物理上该装的是**相对量 `p' = p − p0`**（gauge），不是绝对压。

(b) **gauge 夹具（由物理反推，不手调）**。`_tmp/h1_ladder.py` 的 `LAD_GAUGE=1` 分支：

```
dp_lu = 100.0 / (RHO_PHYS * U_REF**2)      # 100 Pa / 0.0621 Pa      = 1610.3      [LU]
n     = dp_lu / CS2                        # CS2 = 1/3               = 4829.98     (= Θ0，出口 Θ0/n = 1)
dθ    = (dp_lu / L_LU) / CS2               # 40 格总变 100 %、2.5 %/格  = 120.7496
vz    = dp_lu / (BETA * L_LU)              # Darcy 反推               = 6.2751e-3    [LU] = 2.51 mm/s
```

**为什么这组数等价于忠实工况**：LU 方程对 `(Θ, n) → (λΘ, λn)` 是**齐次一次**的——三处编辑（力半
`rho0·at_r`、源侧 seed `3·e_r·at_static·r·w·Θ`、读侧 `0.5·r·at_static·(Θ−n)`）、equilibrium
`w·(Θ + n·(3eu + …))`、面闭合 `X = C1·n/Θ_bc`、`_raw_moment_r` 全部是 `Θ`/`n` 的一次齐次式（在 `EPS` 地板与
`VELOCITY_LIMIT` 未触发时）。取 `λ = Θ_abs/n ≈ 1014` 就是 1 atm 的忠实工况，**递推逐位同构、只差 λ 因子**，
`Θ/n` 与 `Θ'/Θ0` 两个比值完全相同。所以上面这组 λ=1 的代表元足以判定格式，同时省掉 4.9e6 的绝对量级。

(c) **读数**（`PYTHONPATH=src LAD_FACE_FREE=1 LAD_GAUGE=1 _tmp/h1_ladder.py 1 40 1 0.0025 pressure`；
日志 `_tmp/gauge_f32.log` / `_tmp/gauge_f64.log`；z 面闭合已活、`Θ/n` 出口 1.0 / 入口 2.0）：

| step | `\|v\|max` f32 | `\|v\|max` f64 | Θ range（f64） |
|---|---|---|---|
| ic | 6.275e-03 | 6.275e-03 | 4.829984e3 … 9.659969e3 |
| 1 | 6.652e-02 | 6.652e-02 | 4.829985e3 … 9.650280e3 |
| 2 | 5.426e-02 | 5.426e-02 | 4.829985e3 … 9.645076e3 |
| 5 | 4.516e-02 | 4.516e-02 | 4.829985e3 … 9.627717e3 |
| 10 | 3.941e-02 | 3.941e-02 | 4.829985e3 … 9.586516e3 |
| 20 | 3.548e-02 | 3.548e-02 | 4.829985e3 … 9.499384e3 |
| 40 | 3.232e-02 | 3.232e-02 | 4.829985e3 … 9.300435e3 |

40 步全有限、无 clamp 事件、`|v|max` 单调松弛、f32 与 f64 四位一致（`vr_ax` 1.4e-3、`ur_ax` 0.6667→0.6413）。

(d) **对照（同一脚本、同一闭合状态）**：

| 档位 | f32 | f64 |
|---|---|---|
| gauge（`Θ/n` = 1…2，本表 (c)） | 40 步稳定 | 40 步稳定 |
| 非 gauge（`Θ/n` = 4811，§8.19 15)/18) 的 (c) 档） | **blow@6** | **blow@10** |
| `(b)` 均匀载体（∇Θ=0，非 gauge） | 20 步稳定 | 20 步稳定 |

⇒ **判据 (b) 成立**：gauge 形式下「40 格、总变 100 %」的 Θ 变化跑 40 步稳定，说明**格式没有被证伪**；
红灯来自「`Θ/n = 4811`」这个档位。非 gauge 档只剩 (c) 有梯度时崩，且崩点在 f32/f64 不同——这正是
下一小节 (f) 的量化地板性质。

(e) **`λ_max(Θ/n)` 七档谱表**（复刻 `scripts/experiments/ax_pressure_axis_replica.py pressure 1 --fix seedn
--jacobian --theta T --rho0 1`；54×54 一步映射 FD 谱）：

| `Θ/n` | `\|λ\|max` | `\|λ\|max − 1` | 第 2–6 个 `\|λ\|`（七档到 10 位相同） | `λmax·(Θ/n)` |
|---|---|---|---|---|
| 1 | 0.9999999994 | −5.9e-10 | 0.9999786336 / 0.9999373738 / 0.9998845763 / 0.9997691123 / 0.9995848602 | 1.000 |
| 3 | 1.0000000000 | +2.5e-11 | ″ | 3.000 |
| 10 | 1.0000000004 | +3.9e-10 | ″ | 10.000 |
| 30 | 1.0000000007 | +6.7e-10 | ″ | 30.000 |
| 100 | 1.0000000003 | +3.2e-10 | ″ | 100.000 |
| 500 | 1.0000000008 | +8.4e-10 | ″ | 500.000 |
| 4811 | 0.9999999998 | −2.4e-10 | ″ | 4811.0 |

判读：`|λ|max − 1` 在 **±1e-9 的 FD/舍入地板**内徘徊、**不随 `Θ/n` 单调、也不按 `1/(Θ/n)` 标度**（第 2–6
特征值七档到 10 位相同）；`λ_max·(Θ/n)` 就只是 `Θ/n` 本身，没有「乘上后被压成常数」的现象。⇒ Lead 的
「`λ_max ∝ −A/(Θ/n)` ⇒ 4811 档红灯是档位造成」的**假设形式在轴行夹具上无法体现**——那个夹具里没有梯度、
`seedn` 是精确不动点（`axis_off = ±1e-13`、7 档全同），线性谱对所有档位中性。档位结论只能由 (b) 的
gauge 阶梯（4811 红 / gauge 绿）给出，谱表在这里的作用是**排除「线性增长模态」这个解释**。

(f) **f32 分辨率地板（这一条请先读）**。`Θ/n = 4811` 档、`DX = 1e-3`（`r_0 = 5e-4`）：

```
m_r ≈ r · 0.5 · at_static · Θ/n = 5e-4 · 1603.67 = 8.02e-1     # 一阶矩账面的量级
ulp(m_r)_{f32} = 5.96e-8                                        # 账面可分辨的最小增量
速度分辨率 = ulp(m_r)/(r·n) = 5.96e-8 / 5e-4 = 1.19e-4
Lead 口径  ulp(m_r/r)/r = ulp(1603.67)/5e-4 = 1.22e-4/5e-4 = 0.24
同档物理速度 u ≈ 6.3e-3 ⇒ 物理信号只占 ~53 ulp
```

求 `u` 还要做「Θ 与 n 相减 + 除以 r」，等效有效位数再掉 `Θ/n` 倍 ⇒ **f32 在 `Θ/n = 4811` 档连「有没有速度」
都测不出**。因此本报告 §8.19 15)/17) 里凡**未注明 f64** 的 H1 面行读数（`v` 撞 `VELOCITY_LIMIT = 0.3`、`Θ` 撞
`EPS`）一律按**量化噪声**作废；gauge 档里 f32 与 f64 四位一致（(c) 表），证明地板只在 4811 档咬人。

(g) **结论与对 ④ 的含义**。三处编辑（(a) 力半只留 `∝u_r`、(b) 源侧 Θ 载 seed、(c) 读侧 `(Θ−n)` 取回）+
面闭合两本账（§8.19 18)）在 gauge 档可用；`Θ/n = 4811` 的夹具是「把 1 atm 塞进零阶矩」的产物，不是该格式
的合法工作点。④ 仍按 Lead 指令**保留红灯、语义一个字不改**；若要把 ④ 变绿，唯一允许的路径是把 ④ 的 `Θ`
改成 gauge 表达（`Θ = Θ_abs + Θ'`、`Θ'/Θ_abs = p'/p_abs ≈ 9.87e-4`，f64 跑），这属于夹具语义，需 Lead 裁定。



20) **④ 改 gauge 表达后的实测（Lead 裁定，f64，200 步）**：判据四条**三条红**，失败模式已定位到夹具的入口 BC。

(a) **夹具**：`Θ = Θ_abs + Θ'`，`Θ_abs = 4.893982e+06 = p_abs/(cs²·ρ_ref·u_ref²)`（`u_ref = dx/dt = 0.4 m/s`），
`Θ'/Θ_abs = 100/101325 = 9.87e-4`，`n = Θ_abs`，f64，面行 freed（§8.19 17)(a)）。入口仍是**速度 BC**
（`u_z = 2.5e-3` LU），出口 `outlet_pressure`。命令：`H1_FP64=1 PYTHONPATH=src
scripts/experiments/ax_pressure_h1_darcy.py <n> 200 pressure`（脚本 `GAUGE` 默认 ON）。

| 判据 | 读数（DT = 2.5e-3，200 步，pressure） | 判决 |
|---|---|---|
| 1 Δp 反演 ±2 % | `dp_reading_gauge = 3195.83 Pa` vs Darcy `39.84 Pa` ⇒ **80.2×** | **RED** |
| 2 `vmax` 不撞限幅 | `vmax = 1.250e-03 < 0.3` ✓（但 `uz_min = −9.76e-04`，出口回流） | PASS |
| 3 DT 5e-3 vs 2.5e-3 差 <2 % | DT 5e-3：`step150` 起 NaN（`theta_max` 在 step150 冲到 `2.05e+08` 后落 `1e-12`，`vr = NaN`） | **RED** |
| 4 伪 Δp < 1 Pa | `theta_over_n_max = 1.0356`（+3.56 % 电平漂）⇒ 伪 Δp ≈ `3.6e+03 Pa` | **RED** |

其余：`closure_max_rel = 3.805e-16`（f64 双账恒等式精确）、DT 2.5e-3 的 200 步全有限、`axis_vr_absmax = 1.337e-04`。

(b) **归因（同夹具、同步数、`arm=density` 对照）**：`dp_reading = 3288.70 Pa`、`theta_max = 5.0775e+06`
（pressure `5.0681e+06`）、`uz_min = −9.94e-04`、`dtheta_meas = 158844`（pressure `154358`）⇒ **同一漂移、
同一量级**。⇒ 漂移不是压力账缺陷：入口行盖章 `u_z = 2.5e-3`，而 Darcy 阻尼后的内部只有
`uz_prof_mid = [1.25e-3, 1.11e-05, 2.12e-04]`（中段比入口小两个量级）⇒ 质量注入远快于内部输运，`Θ` 只能累积。
要回答「压力格式能否反演 100 Pa」需要 **pressure–pressure 面**（或质量守恒入口），那是夹具语义变更，
**本次未做**（Lead 明令不许改夹具幅度/κ/限幅）。

(c) **参考态守卫（Lead ④ 第 3 条）**：`AxialEvolution._check_pressure_arm_gauge`
（`src/LBM/LBM_ax/_evolution.py`，`init_simulation` 里 `init_python` 之后调用；只对
`_p_eq_split_pressure` 生效，密度臂提前 return ⇒ 位级不变）。阈值 `_PRESSURE_GAUGE_RATIO_MAX = 1e3`
（参考态判据，不是旋钮：gauge 为 `1 + O(1e-3)`、1 atm 环境载体为 `O(1)`、绝对压力泄漏为 `≥1e3`）；
点名文案含 `the pressure arm's zeroth moment carries GAUGE pressure p' = p - p0; Theta/n ~ 1e3 means the
absolute pressure leaked in`。**G7 四条腿**（`tests/axisym/test_ax_pressure_format.py` G7 段，4 passed / 74 s）：
accept = gauge 簿 `Θ/n = 1.000987` 初始化通过；reject = `Θ = 4811, n = 1` ⇒ `pytest.raises(ValueError,
match="absolute pressure leaked in")`；**种回** = 把阈值 monkeypatch 到 `1e9` ⇒ 同一本账合法初始化
（`Theta_max = 4811`），证明 raise 来自这条检查而不是别的初始化失败；隔离腿 = 同一绝对压力场在
**密度臂**合法（`rho_max = 4811`），守住位级规则。

(d) **结论**：§8.19 的三处编辑 + 面闭合两本账在 gauge 档可用（闭式 3.8e-16、200 步有限）；④ 的四条判据
**保留红灯**，按 Lead 指令未调 κ / 未放宽限幅 / 未改夹具幅度。红灯的失败模式是**夹具入口 BC 与 Darcy
内部的速度失配**（密度臂同夹具同量级复现），不是压力载体本身；端到端对照（879 K baseline 500 s）须在
pressure–pressure 夹具落地后再排。

(e) **守卫生效后的密度臂位级复核（ 14:23 重跑）**：`.venv` 的 `lbm.exe` 入口**指向另一棵树**
（`D:\yzs\lbm`，其 `_step_sources.py` 还留着未解冲突标记 `<<<<<<< Updated upstream`，直接跑会
`SyntaxError`）——这是本报告 §3.3 位级腿的一个可复现性陷阱：**必须**用
`PYTHONPATH=src .venv\Scripts\python.exe src\cli.py -c configs/my_case_post.yaml`（`sys.path[0]` 是
`src/`，导入的是本树的 `LBM`）。按此方式重跑 200 步：`step_0000000.npz =
CA6FAAC53FF1962ECE2CDA61EB2162F5E84CEC2EC707F815A2D54B48C52EC9A7`、`step_0000200.npz =
A4306C27F85F04E92BE9C1EEE95D0B1C5233D4C13450240BDF845BE1B94F08A7`、14 个 sampling CSV 逐文件
**14/14 相同**（时间戳 14:23:30/14:23:40，证明是新产物）⇒ 新增 `import numpy`、参考态守卫（密度臂提前
return）、面闭合两本账（密度臂分支逐字返回旧表达式）合起来对密度臂**位级无害**。

(f) **门集合（守卫生效后）**：`pytest tests/axisym/test_ax_pressure_format.py
tests/axisym/test_ax_eqsplit_tombstone.py tests/axisym/test_ax_drag_seed_cancellation_480ppm.py -q`
= **48 passed / 1 xfailed / 315.22 s**（xfailed 仍是梯度 H1 端到端腿）；G7 段单跑 = 4 passed / 74.29 s。
G4 腿在 gauge 簿下的读数：f32 参考臂 `drift=1.349e-07 = 1.32 ulp`、`vr=2.69e-08`；f64 参考臂
`drift=2.488e-08`、`vr=7.88e-10`；压力臂 `drift=2.488e-08`（比值 1.000）、绝对径向动量 `3.933e-03` vs
参考 `3.860e-03`（平价 **1.0188**）；G5 活性腿 `freed=False changed=0`、`freed=True changed pops=35
rho=5 v=5`。

(g) **下一步建议（给 Lead 排期；交接用）**：按价值排序——
1. **pressure–pressure 面夹具**（或质量守恒入口）：④ 的四条判据全被入口速度 BC 与 Darcy 内部的速度失配
   污染（`uz_prof_mid = [1.25e-3, 1.11e-05, 2.12e-04]`，入口盖章 `2.5e-3`），密度臂同夹具复现同一漂移
   （`dp_reading 3288.70` vs 压力臂 `3195.83 Pa`）⇒ 在换成压差驱动面之前，「压力格式能否反演 100 Pa」**没有
   被判据覆盖**。这是 ④ 变绿的唯一前置。
2. **879 K baseline 500 s 端到端**（`benchmarks/park3_ax/baseline_u01/ax_T879_baseline_u01.yaml`
   + `eqSplit: pressure` + gauge 参考）：对照 `p2p` 47.9/62.4/121.2/139.3 Pa @50/100/150/200 s、te50、X_end、
   中心峰。**未排上**——Lead 的条件是 ④ 绿。
3. §0.1 契约两条（`A = r·u_z·(Θ_bc−n)` 与「零阶矩装 gauge」）与 §8.19 19)(f) 的 f32 地板条款，建议在
   `docs/dev/validation_guide.md` 或格式文档里各留一行指针（本报告是 dated 审计，不适合长期当规范读）。
4. 位级腿的入口陷阱（`lbm.exe` 指向 `D:\yzs\lbm`）建议写进 `scripts/experiments/ax_bitwise_ab.py` 的
   docstring 或 `docs/dev/checkpoint_restart_guide.md`，否则下一个人会以为「跑通了」。
5. 未做（Lead 未放行，不要顺手碰）：κ 复核、限幅放宽、夹具幅度调整、2D/3D/SLBM/AA/MRT 任何改动。

**21) 动压书判别（Lead m02152，）：`p_LU = cs²Θ/n` 的后果、可用条件、以及"第 4 种组合"实测**

> **勘误（对 19)(b) 与 20)(b)）**：19)(b) 写的「LU 方程对 `(Θ,n)→(λΘ,λn)` 齐次一次，所以 `λ=Θ_abs/n`
> 的代表元等价于 1 atm 工况」**不成立**：那一步同时缩了 `n` 与 `Θ` 的**基准**、却把 `ΔΘ` 钉死，
> 于是真实驱动 `Δp_LU = cs²·ΔΘ/n` 被 `/n` 削弱。20)(b) 的四判据是按那个被削弱的驱动读的。本条取代它们
> 的判读；19)(a)(c)–(g)、20)(a)(c)–(g) 的读数本身有效（是"零驱动/弱驱动下的稳定性"），但**不能当 100 Pa 证据**。

**(21a) 压力单位是 `p_LU = cs²·Θ/n`，不是 `cs²·Θ`**。内核 split 动量式 `D_t u = −(cs²/n)∇Θ`，
与 `∂_t u_LU = −∇p_LU` 对照即得；loader docstring 的读数式 `p = cs²·ρ_phys·u_ref²·Θ/n` 与此一致。
推论：`Θ/n ≡ p_LU/cs²` **与书的选择无关**——100 Pa ⇒ `p_LU = 100/0.0621 = 1610` ⇒ `Θ/n = 4830`，
无论 `n` 取 1 还是 `Θ_abs`。所以「gauge 绿」当时对应的驱动只有 `cs²·(9.87e-4)` ≈ **2e-5 Pa**。

**(21b) 可用条件（单位的更正）**。Lead 写的是「(相对残差地板)×Θ/n ≪ 1」，量级对但**单位不对**：
480 ppm 的 seed 残差乘的是**几何驱动** `at_static·(Θ−n)`，落到一阶账里变成**伪速度**

```
u_fake/u_LU  ≈  5e-4 · at_static(r_0) · (Θ−n)/n            [at_static = (1/3)/r_lu, r_0 → r_lu = 0.5]
             =  5e-4 · (2/3) · (Θ/n − 1)
```

100 Pa（`Θ/n = 4830`）⇒ `u_fake/u_LU ≈ 1.6`，而 `u_LU = 2.5e-3` ⇒ **伪速度是真速度的 640 倍**；
0.1 Pa（`Θ/n = 4.83`）⇒ ≈ 1.3e-3，仍是 `u_LU = 2.5e-6` 的 500 倍。**正确判据是
`5e-4·at_static·(Θ/n−1) ≪ u_LU`，不是 `×Θ/n ≪ 1`**——用 100 Pa 的 `u_LU = 2.5e-3` 代进去，
要 `Θ/n − 1 ≲ 7.5e-3`，即这套夹具根本装不进 100 Pa。

**(21c) "第 4 种组合"实测（`ax_pressure_pp_darcy.py`，f64，`n=1`，`Θ_out=0`，`Θ_in=ΔΘ`）**：

| `Δp` | `Θ/n` | step1 | 首崩 | `Θ_max` 增长 |
|---|---|---|---|---|
| 0.1 Pa | 4.83 | `vmax = 0.300`（撞 `VELOCITY_LIMIT`）、`u_ring = 1.90e-2` | step1 | 9.4e19 @2、1.7e64 @3 |
| 1 Pa | 48.3 | `vmax = 0.300`、`u_ring = 3.0e-1` | step1 | —（同族） |
| 10 Pa | 483 | `vmax = 0.300`、`u_ring = 3.0e-1` | step1 | — |
| 100 Pa | 4830 | `vmax = 0.300`、`u_ring = 3.0e-1`、`q = 5.4` | step1 | — |

- **阶梯与 `Δp` 无关：每一档都在 step1 撞限幅**（0.1 Pa 也一样）⇒ 不是「`Θ` 越大越先崩」的
  Θ-比例律在起作用，而是**初值一致性**本身坏了：`u_ring` 在 step1 直接是 `VELOCITY_LIMIT` 的整数倍。
- 另测 `Θ_out = 1`（Lead 说的「多加一个 1」）：同 step1 撞限幅、`Θ_max` 6.5e4 @2、4.4e8 @10、step20 NaN。
- **`Θ_out = 0` 本身不可实现**：`f_eq = w·(Θ + n·3eu)` 在 `Θ→0`、`eu<0` 时为负 ⇒ 零阶矩不能为 0 或负。
  纯动压书（`Θ = p'` 无基准）在这个实现里是非物理的；任何可用书都必须有正基准 `Θ_base ≥ O(n)`。

**(21d) 四项摘除（100 Pa、f64、200 步；每项单独跑）——**没有任何一项一关就不炸**：

| 摘除 | step1 | 结果 |
|---|---|---|
| (b) 关 seed 补偿（`set_drag_seed_compensation(False)`） | `vmax = 0.300`、`u_ring = 3.0e-1` | step100 仍 NaN |
| (c) 关拖曳（`Dc_lu = 1`） | 同上（数值逐位同） | 仍 NaN |
| (d) z 面改周期（关面闭合） | 同上（数值逐位同） | 仍 NaN |

- 三项 step1 读数**逐位相同** ⇒ 崩点在这些项的上游：`Θ/n ≫ 1` 时**一步之内的账面抵消就失败**。
- 另做一次种子载流子实验（把 `seed` 的载流子从 `rho` 改成 `rho − rho0`，改完已复原、内核 `sha256`
  与快照逐位相同）：step1 仍 `vmax = 0.300`、`u_ring = 3.0e-1` ⇒ **不是载流子写错**。

**(21e) 结论（给下一步）**。`Θ/n = 4830` 时内核在**第 1 步**就把账面偏移读成 1/3 级伪速度
（`−0.5·at_static·(Θ−n)/n = −1603` 量级），而 numpy 复刻在**同一 `Θ/n`** 下是 3.78e-16 的
机器精度不动点 ⇒ 差额不在「书」的选择，而在**内核里 seed 对与读侧取回还没有做成逐位互逆**这一处
（复刻已证明这是可达的）。所以：
1. 不要继续换书（绝对书 `Θ_abs` / 动压书 `Θ=p'` / 加基准 1 三种都已实测，全部 step1 撞限幅或 `Θ→0` 不可实现）。
2. 要把内核的轴行 seed 对做成复刻那种**代数互逆**（`_macro_local` 的取回式与 `_source` 的 seed 式用同一个
   表达式、同一个 `r_lu`、同一个 `rho0` 强转，禁止任何一侧多乘一次 `(1−ω/2)` 或 `rho`/`(rho−rho0)` 的差别），
   并用 G4/G6 的"逐位等价 + 种回"把它钉住；`Θ/n = 4830` 的 H1/PP 夹具当验收，`u_fake ≪ u_LU` 当判据。
3. 守卫已改成两级（`Θ/n > 1e4` 硬 raise；`1e3 < Θ/n ≤ 1e4` WARNING + 估伪压），G7 腿同步为
   accept / **warn** / reject / seed-back 四条（旧 `MIN=0.5` 已删，因为它会挡掉动压书）。


## 附 A 本报告用到的关键读数出处

- 门读数： 三条门文件合计 44 passed / 1 xfailed（G7 参考态守卫 4 腿另计 4 passed；xfailed 是
  梯度 H1 端到端腿，见 §8.19 20)(b)）；H1 读数走 `scripts/experiments/ax_pressure_h1_darcy.py` 的
  `H1_COMPACT`/`H1_SUMMARY` 行（§8.1 表）。
- H1 读数：`scripts/experiments/ax_pressure_h1_darcy.py`（`H1_COMPACT`/`H1_SUMMARY` 行，
  §8.1 表）；语义判决的解析约束见 §8.1 的 `P_p·n = ρ_phys u_ref² cs²`。
- 位级哈希：`Get-FileHash`（npz + 14 CSV，见 §3.3）；`scripts/experiments/ax_bitwise_ab.py` 的
  8 条腿 JSON 在 `_tmp/ab_*.json`。
- 冒烟：`_tmp/pfsmoke.log`、`runs/pfsmoke_ckpt/`、`runs/pfsmoke2_ckpt/`（逐步骤 diag）、
  `_tmp/pfsmoke_diag.yaml`、`_tmp/pfsmoke_trace.yaml`。
- 轴行对照：`runs/pfverify_work_ckpt/step_0000200.npz`（密度臂，`_tmp/axis_row.py`）。

## 8.21 Pressure-driven Darcy leg: the book holds 40 Pa exactly, the velocity is 1724x low

Fixture (new script `scripts/experiments/ax_pressure_dp_darcy.py`, report 8.20 ruling):
BOTH z-faces are Theta Dirichlet (`outlet_pressure`), no velocity BC anywhere, fluid
at rest, `darcy-high 6e10`, gauge book (`Theta = THETA_ABS + p'/cs^2`, carrier
`n = THETA_ABS = 4.8939818e6`), f64, 879 K N2, DT 2.5e-3.

Imposed total Theta drop dP_DTHETA -> p' = cs^2 rho_ref u_ref^2 dP_DTHETA.

| dP_DTHETA | dp measured [Pa] | u_bulk [LU] | u_bulk [mm/s] | u/u_pred |
|---|---|---|---|---|
| 962 | 19.917 | 7.211e-07 | 0.000288 | 2824 |
| 1925 | 39.855 | 1.448e-06 | 0.000579 | 2833 |
| 3850 | 79.710 | 2.886e-06 | 0.001154 | 2824 |

Readings (all at step 1000-2000, steady from step 750):

1. **The pressure field is exact and drift-free.** `dtheta_meas` reproduces the
   imposed drop to 1e-12, `closure_max_rel = 3.8e-16`, `axis_vr_absmax <= 7e-7`,
   all fields finite for 2000 steps. The +2.3 % drift of the uniform probe was a
   VELOCITY-INLET artifact, not a book defect: at a j = 0 velocity inlet the trio
   {2,5,6} all carry e_z = +1, so their sum and their z momentum are the same
   functional and prescribing n*u necessarily injects n*u of Theta at the face.
2. **u responds linearly to the imposed drop** (coefficient 7.50e-10 LU per Theta
   unit, three points within 0.5 %): the response is well defined, no threshold.
3. **But u is independent of the drag above beta ~ 6e3.** beta = 6414 / 16035 /
   25657 give the SAME u = 1.44e-06 (three digits), while beta ~ 1e-3 (D_c = 1e4)
   gives 9.4e-05 and beta = 0 gives 9.9e-05. So there is a velocity FLOOR
   ~1.5e-06 that the drag cannot suppress: the steady momentum balance
   `cs^2 dTheta/dz + n beta u = 0` leaves a residual of 2.35x the pressure force.
4. **The floor is not the axis seed pair.** Making `axis_geom_seed_readback`
   remove the full seed moment (`r*at*(n - Theta)`, was `0.5*r*at*(Theta - n)`)
   moved Theta by 1.3e-04 and the floor not at all; reverted (G8/G4 verify the
   0.5 form, and an unverified change must not stay).
5. **Consequence for the acceptance target**: at 39.86 Pa and D_c = 6e10 the
   format yields 5.8e-07 m/s where Darcy gives 1.0e-03 m/s => 1724x low. The
   failure is now a single clean spurious source (2.35x the pressure force,
   beta-independent), not a blow-up, so it is localisable.

Next (localisation plan, cheapest first): compute the per-cell residual
`r(z) = cs^2 dTheta/dz + n beta u(z)` from a steady checkpoint and see whether it
is uniform in z (distributed source) or concentrated at the faces / the axis row;
then instrument the three candidate sites that can produce a beta-independent
momentum source -- `_source`'s Guo half with the rho0 carrier, `_acceleration`'s
split branch (`at_r_split`/`force_r`), and the sum-preserving `G[0] += (C1 - X)`
correction at the Theta-Dirichlet faces (`_flow.py:2614-2615`, mirrored at the
j = nz-1 face).

## 8.22 Where the pressure arm's missing velocity lives: the Theta-Dirichlet face rows

Profile dump of the 8.21 pressure-driven leg (`DP_PROFILE=1`, dP_DTHETA = 1925,
D_c = 6e10, 1200 steps).  The steady axial momentum balance in the split book is
`cs^2 dTheta/dz + n*beta*u = 0`, so the residual is normalised by the pressure
force `cs^2 |dTheta/dz|`:

| j | 0 | 1 | 2 | 5 | 10 | 20 | 30 | 38 | 39 | 40 |
|---|---|---|---|---|---|---|---|---|---|---|
| u_z [LU] | 9.98e-6 | 9.13e-6 | 6.24e-6 | 4.61e-6 | 2.78e-6 | 3.80e-7 | -1.92e-7 | 4.15e-7 | 2.65e-6 | 3.34e-6 |
| residual / pressure force | 2.1e4 | 1.9e4 | 1.3e4 | 9.7e3 | 5.9e3 | 8.0e2 | -4.1e2 | 8.8e2 | 5.6e3 | 7.1e3 |

Readings:

1. **The spurious source is the face rows, not the bulk.**  The residual is
   2.1e4 / 7.1e3 x the pressure force at `j = 0 / j = nz-1` and decays by an order
   of magnitude within ~10 cells; the `Theta` Dirichlet rows are the only place
   the closure touches the distributions.  The interior is not clean either
   (8e2 in the middle), but it is the face rows that set the scale.
2. **The velocity field is not uniform**, which an incompressible 1D duct
   requires: `u_z` is +9.98e-6 at `j = 0`, +3.34e-6 at `j = nz-1` and crosses zero
   around `j = 30`.  So the closure is *not* conserving axial momentum across the
   face row: whatever it stamps is re-read as a velocity by the next collision.
3. Both closure helpers are internally consistent with the interior read-back by
   construction (`_raw_moment_r` returns `r*(n*u0r - 0.5*at_static*(Theta-n))` and
   `_macro_local` adds exactly `+0.5*r*at_static*(rho - n)`; `_outlet_trio_scale`
   returns `X = C1*n/Theta_bc` with the remaining mass `C1 - X` pushed into the
   `e_z = 0` population).  So the defect is NOT the algebra of one helper: it is
   in the *stamping sequence* of the face block (which population gets what, and
   in which order relative to `solid`/`porosity`/seed compensation), which is why
   the static G4 probe (uniform Theta, no grad) never saw it.

Next step (in-kernel, ~1 h): dump, for one step at steady state, the three
moments of the stamped row (`Sigma G`, `Sigma e_r G`, `Sigma e_z G`) and the values
`_macro_local` reads back on the same row, then compare with the analytic targets
`r*Theta_bc`, `r*(n*u0r - 0.5*at*(Theta_bc-n))`, `r*n*u_z`.  Any mismatch names the
population that is off by construction, and the fix is a two-line change in the
face block.  Do not re-tune `kappa`, `nseed-amp` or `mirror-fac`: G8/G4 pin those.

## 8.23  n = O(1) 书不可用的定量判据：级次线性伪速度 `3.4e-8 * Theta/n`

§8.21/8.22 的“速度低 1724x”在本节被追到一个与阻力无关、与零阶级次成正比的伪速度；它决定了
`eqSplit: pressure` 能不能用物理载体（n = rho_LU = O(1)）而不仅是 gauge 载体（n = Theta_abs）。

### 8.23.1 新仪器（scripts/experiments/）

- `ax_pressure_dp_book.py`：把同一条压差驱动腿按“四本书”跑起来。
  `rel` = (n=1, Theta=1..1+dTh)、`abs` = (n=1, Theta=Theta_abs..)、`gauge` = (n=Theta_abs, Theta=Theta_abs..)、
  `cond` = (n=N_COND, Theta=1..)。报告行 `BOOKSUMMARY` 含 `mr_raw_over_rn_mid`（裸一阶矩/(r n)）、
  `readback_over_rn_mid`、`u_bulk_lu`、`u_darcy_lu=2.5e-3`、`uz_prof`。
  环境开关：`BOOK_IGNORE_GUARD=1`（仅在探针里 monkeypatch `_check_pressure_arm_gauge`，用于跑守卫
  当前禁掉的 abs 书；生产路径不改）、`BOOK_LINEAR_IC=1`（Theta 线性斜坡 IC）、
  `BOOK_THETA0`（abs 书的级次，用于级次扫描）、`BOOK_DC`（物理 Darcy 系数）。
- `ax_pressure_dp_book_diag.py`：逐 step 打印 `(i,j)` 的 `raw/(r n)`、`read/(r n)`、`vr/uz` 的 argmin/argmax。
- `ax_pressure_dp_pops.py`：打印面行 (j=0,1,2) 与体内 (j=NZ/2) 的 9 个存储 population 及 `DIFF`
  （面行减体内行），用来点名“闭合盖的章与体内书差在哪一 pop”。

### 8.23.2 四书 200 步（f64, dTh=1925, darcy-high 6e10, beta=6414, 目标 u=2.5e-3 LU）

| 书 | n | Theta | 结果 |
|---|---|---|---|
| rel | 1 | 1..1926 | 死：Theta 数步内塌到 `1e-12`，v=NaN（线性斜坡 IC 也一样） |
| cond | 500 | 1..1926 | 死，同上 |
| abs | 1 | 4.894e6..+1925 | 死：step2 面邻行 uz 撞 `VELOCITY_LIMIT=0.3`，step3 Theta 失真到 ±1e4，NaN@~5 |
| gauge | 4.894e6 | 4.894e6..+1925 | 活：`dtheta_meas=1925` 精确，`u_bulk=1.33e-6`（2000 步 1.448e-6） |

abs 的失败点在 step2/step3 的 **外壁行 ∩ 上游出口面角格 (i=NR-1, j=0)**：那里 `read/(r n)` 一步内
从 0 跳到 163，随后 (j=1) +284.8、(j=2) -279.1。

### 8.23.3 无梯度（dTh=0）abs：活着，但落到一个错误不动点

`abs, n=1, Theta=Theta_abs, 双面 Theta_bc=Theta_abs, 100 步`：Theta 精确（`dth=-9.3e-10`），
但长出持续伪流——`uz(j)=+/-0.1085`（j=1/39，反对称，j=20 处 ~1e-10）、`vr` 体内 -0.0108、
`vr_max=0.0347`，200 步升到 0.168。**没有梯度、没有速度 BC，精确解是 u=0。**

级次扫描（dTh=0, n=1, 200 步；`BOOK_THETA0`）：

```
Theta0      1        1e2       1e4       1e6       4.894e6
vmax      4.30e-8   3.44e-6   3.44e-4   3.44e-2   1.68e-1
vmax/Theta  4.3e-8   3.44e-8   3.44e-8   3.44e-8   3.43e-8
```

即 **`u_spurious = 3.43e-8 * Theta / n`**（线性，跨 6.7 个量级）。Theta=1 时它就等于 f64 下这条
腿的底噪（4e-8），所以 3.43e-8 不是舍入，而是**闭合/源账里一个与级次成正比、相对量 3.4e-8 的残差**。
把 Dc 从 6e10 降到几乎无拖曳（`BOOK_DC` 6e3..6e5 => Dc_LU 0.006..0.6）后 vmax ≈ 1.0e-1（不随 beta
变）⇒ 这是**运动学模式**（速度尺度由级次书直接给出），不是力/beta 平衡的残余。

### 8.23.4 3.4e-8 的落点：面行盖章行与体内书

step1 后（dTh=0）`pops` 转储：

- (i=5 外壁, j=0) 与体内行**逐 pop 相同**（闭合的 `C1-X ≈ 0`，没有可盖的量）；
- (i=0, j=0) 差 `[pop0 -2.9e-5, pop2 -4e-12, pop5 +5.4e-6, pop6 -5.4e-6]`；
- (i=3, j=0) 差 `[pop0 -2.3e-4, pop2 -3e-11, pop5 +4.0e-6, pop6 -4.0e-6]`。

相对级次书 `r*Theta`（i=0: 1088；i=3: 7613）即 **2.7e-8 / 3.0e-8**，与级次扫描的 3.43e-8 同源。
同时 step1 的三矩账是**自洽**的：`raw/(r n) = -0.5*at_static*Theta/(r n)`、`readback = +0.5*r*at*(Theta-n)`
相消后 `u0r = -s`，重建后 `ur = 0`（`s = 1/(6 r_lu)`）。所以残差不在“面行静态三矩”，而在
**面行盖章后的书与体内书的 3e-8 相对差被慢模式放大**。

### 8.23.5 判据与下一步

伪速度 `3.4e-8*Theta/n` 必须远小于信号 `2.5e-3 LU`：

- gauge 书（Theta/n = 1）⇒ 3.4e-8，安全（这也是为什么 G4/G8 全绿）；
- 物理书 n = 1/eps = 2.5、Theta = `dp/cs2` ≈ 1925 ⇒ `3.4e-8*770 = 2.6e-5`，已占信号 1%；
- abs/rel 书（Theta/n = 1925 / 4.9e6）⇒ 6.6e-5 / 0.17，直接死。

⇒ 要让 `eqSplit: pressure` 在**物理载体**下可用，必须二选一：(A) 把 3.4e-8 相对残差压到 `<=1e-10`
（f64 有 6 个量级余量），或 (B) 让**存储书与级次解耦**（级次不进一阶矩的抵扣项）。下一步先用
`ax_pressure_dp_pops.py` 逐步追 (i=5, j=0..2) 与 (i=0, j=0) 的 9 pop，找 3.4e-8 落在哪一 pop / 哪一项
（候选：闭合只做 A/B 质量账、不做几何账；trio `X` 与 seed `at_static` 不同源；外壁行被
`apply_flow_BC` 第二次盖章）。**不要**用容差把它盖过去——要求是账面残差，不是门限。

## 8.24  压力臂的“窗口”是单位问题：`Lambda = 3*p'/(rho_ref*u_ref^2)`

上一节的 3.4e-8 是**地板**，本节说明压差驱动腿真正的死因是**量纲窗口**，并给出可检验判据。

### 8.24.1 排除项（都做了对照）

- **不是外壁角格**：把 face 1 从 `wall` 换成 `outlet_pressure`（`BOOK_BC1=outlet_pressure`），
  dTh=0/Theta0=1e6/200 步的 `vmax` 与带壁时**逐位相同**（3.436e-2）⇒ 伪模由 z 面闭合/体内书驱动，
  与径向壁无关（§8.23.2 的 (i=NR-1,j=0) 只是 argmax 落点）。
- **不是Theta/n 单独决定**：`cond` 书（n > Theta，Theta/n = 1/10 … 1/3000）在 dTh=1925 下**全部死**
  （Theta 塌到 1e-12、NaN），而 gauge 书（Theta/n = 1）活。cond 与 gauge 的差别不是 Theta/n，
  而是**相对压力幅值** `dTh/Theta`（cond/rel = O(1)，DP/gauge = 4e-4）。
- **不是阻尼**：`BOOK_DC` 扫 6e3…6e5（几乎无拖曳）时 vmax ≈ 1.0e-1 不随 beta 变（§8.23.3）。

### 8.24.2 量纲：`Theta = 3*p'/(rho_ref u_ref^2)`，u_ref = dx/dt

split 臂的零阶矩是 LU 压力电位 `Theta = p_LU/cs^2`，一阶矩是 `n u`；`n = rho_LU = 1` 时
动量式 `d_t u = -cs^2 grad(Theta)/n` 与物理 `d_t u = -grad(p)/rho` 一致（DP 腿：n=1、dTh=1925
⇒ `u = cs^2*grad(Theta)/beta = 2.5e-3 LU = 1.0e-3 m/s` = 物理 Darcy，与 §8.21 的验收点吻合）。
把 p 换成 LU 压力（`P_ref = rho_ref*u_ref^2`、`u_ref = dx/dt`）后

```
Theta = p_LU / cs^2 = 3 * p' / (rho_ref * u_ref^2)          (n = 1)
```

- DP 腿：`p' = 39.86 Pa`、`rho = 0.388`、`u_ref = dx/dt = 0.4 m/s` ⇒ `Theta = 1925`（= dTh，因为整条腿的
  压降就是一个 Theta）。这就是 rel 书；它落在“相对幅值 O(1)”区，**死**。
- gauge 书：`n = Theta_abs = 4.894e6`、`Theta = 4.894e6..+1925` ⇒ 物理压力只有 `1925*cs^2*P_ref/n = 8e-6 Pa`
  ⇒ 力被压小 4.9e6 倍（这就是 §8.21 的 1724x 的来源之一），但它**相对幅值 4e-4** 所以在窗口内。

⇒ 结论：`eqSplit: pressure` 的可解性由**无量纲相对幅值** `Lambda = 3 p' /(rho_ref u_ref^2) = Theta/n`
（n=1 时）决定，而不是由绝对压力或 Theta/n 的代数比决定。窗口上界在 `Lambda ~ 1e3`
（守卫的 warn 阈值恰好是这个数，但守卫把它用在了 Theta/n 上）。

### 8.24.3 可检验预测与下一步实验

预测：把 **dt 缩小**（u_ref = dx/dt 变大）可以让同一条物理腿进入窗口，而物理答案不变：

```
dt = 2.5e-5 s  => u_ref = 40 m/s, P_ref = 621 Pa
   Theta = 3*39.86/(0.388*1600) = 0.193        (n=1, Lambda=0.19)
   mu_LU = nu*dt/dx^2 = 2.7e-3, beta = eps*mu_LU*Dc_LU = 64
   u = cs^2*grad(Theta)/beta = 2.5e-5 LU = 1.0e-3 m/s   (同一物理速度)
```

要用同一条腿验证，需要把探针的 dt、dTh、`U_REF`、`U_LU`、`beta` 一起按 dt 重算（`BOOK_DT` 开关，
下一轮实现）。若该预测成立，本格式的“完全可用”= ①给出 `Lambda` 窗口与自动执法（守卫从
“Theta/n”改成 “Lambda 与 3.4e-8 地板”）、②按窗口重标定压差腿/热解腿的 dt、③把 3.4e-8 残差写成门。
若预测不成立（缩 dt 仍死），则 3.4e-8 之外还有第二个结构缺陷，需回到 §8.23.4 的 pop 追踪。

## 8.25  窗口预测被证伪：缩 dt 不产生稳定正确解

§8.24.3 的预测（缩 dt 即可进入窗口）用同一条物理腿做了判决实验：脚本
`scripts/experiments/ax_pressure_dp_window.py`（dt 参数化；`u_ref=dx/dt`、`P_ref=0.3882*u_ref^2`、
`nu_LU=nu*dt/dx^2`、`Dc_LU=Dc*dx^2`、`beta=eps*nu_LU*Dc_LU`、`dtheta = p'/(P_ref*cs2)`、n=1、
物理压降 39.86 Pa / 40 格 / darcy-high 6e10 / 879 K / f64 / 400 步）。原始控制台在 `_tmp/window_<DT>.txt`。

| dt [s] | u_ref [m/s] | Lambda | dtheta_imp | dtheta_meas | 结论 |
|---|---|---|---|---|---|
| 2.5e-3 | 0.4 | 1.925e3 | 1925.23 | step1 1925.23 | step100 死（Theta=1e-12、NaN） |
| 2.5e-4 | 4.0 | 1.925e1 | 19.252 | step1 19.252 | step100 死 |
| 2.5e-5 | 40 | 0.1925 | 0.19252 | 0.19252（rel 1.15e-15） | **活到 400 步**，但 u_bulk=6.63e-3 LU=0.265 m/s = **目标的 265x**；且 th_mid 由 1.192 漂到 0.970、vmax 由 0.081 涨到 0.205（慢发散，非定态） |
| 2.5e-6 | 400 | 1.925e-3 | 0.0019252 | step300 0.0019252 | **step400 死**（vmax 9.6e-4 -> 8.5e-2、u_bulk 反向到 -3.4e-3 后 NaN） |

判决：
1. **Lambda 不是可解性判据**——Lambda 缩 1e6 倍仍不稳定，只是生长率变慢；所以 3.4e-8 之外还有
   **第二个与 dt 无关的结构缺陷**（§8.24.3 的“若预测不成立”分支）。
2. 窗口内（dt=2.5e-5）的动量平衡也差 265x：按 `u = cs2*grad(Theta)/(n*beta)` 应为 2.5e-5 LU，
   实测 6.63e-3 LU；等价于**有效 beta 只有 O(1)（0.24）而不是编码的 64**。
3. 与 §8.21 的读数合起来看：DP 腿在 beta=6414/16035/25657 三档给同一 u=1.44e-6（beta 无关），
   即存在约 `a_spur = beta*u = 9.2e-3` LU/step 的**beta 无关伪加速度**，是编码压力力
   (`cs2*grad(Theta)/n = 3.3e-6`) 的 2800 倍。**下一刀：轴向动量预算**（轴向没有几何 seed，适合做
   闭账）——在体相单列上逐步量 `Delta sum(e_z G)`、`sum(e_z S)`（源）、面通量与拖曳项，看 9.2e-3
   落在源（内核力簿）还是通量/面闭合；拖曳用 `beta*u` 与 `sum(e_z S)` 的比值反演。
4. 因此本格式的“完全可用”不能靠重标定 dt 达成；要么修掉这个 beta 无关伪源（若在闭包/通量侧，
   属于可修的面块缺陷），要么改用与动量解耦的压力方程（`LBM_ax/_pressure.py` 文档已点名的
   pressure-based low-Mach / g-distribution 路线，或高阻力极限的 Darcy 压力格式）。

## 8.26  根因二：压力面闭合把“压力簿赤字”当成“质量通量”（两条可修的账）

本轮两个新仪器给出决定性读数：

**(1) 拖曳簿是精确的**（`scripts/experiments/ax_pressure_dp_decay.py`，gauge 书、dθ=0、均匀初速
U0=1e-3、10 步）：`BOOK_DC=6e3`（β=6.4e-4）⇒ `u(1)=0.000999359 = U0*exp(-β)`（6 位吻合）；
`BOOK_DC=6e2`（β=6.4e-5）⇒ `u(1)=0.000999936 = U0*exp(-β)`；β≥641 时 u(1)=1.3e-12。⇒ darcy-high
的 expint 积分器逐个精确，**死因不在这里**。同时刻出一个非拖曳动量汇：β≈0 时 u 仍以 0.052/步衰减
（40 格、两个 z 面 ⇒ 每面每步约 2.5%），是面闭合对轴向动量的吸收，量级上不解释 DP 腿的伪速度。

**(2) 面速度由“相对压力梯度”给出**（`ax_pressure_dp_face.py`，gauge 书、dθ=1925）：
- step1（均匀 IC、双面 Θ Dirichlet）：`u_face(j=0) = 1.9659e-4`，而质量簿恒等式给
  `C1/(rΘ_bc) = (Θ_hi-Θ_lo)/Θ_hi = 3.932e-4` ⇒ **恰好 0.5 倍**。
- step200：`u_face(j=0)=1.07e-5`，而 `(Θ_bc-Θ_j1)/Θ_bc = 4.97e-5`（0.215 倍）；
  `u_face(j=nz-1)=3.24e-6`，同式 = −7.46e-6（−0.435 倍）。⇒ 两个面的速度都随**每格相对压力梯度
  ∇Θ/Θ** 走，而不是随物理动量平衡 `cs²∇Θ/(nβ)` 走（后者 5.1e-10）。

机理（读码 `src/LBM/LBM_ax/_flow.py:2587-2620` 等四个 (face,BC) 分支确认）：出口分支用密度臂的
Zou-He 恒等式
```
C1 = r*rho_bc - A - 2B,  u_face = C1 / (r*rho_bc),  X = C1*n/rho_bc,  G0 += (C1 - X)
```
在**密度臂**里正确：`ΣG = r*rho` 是质量簿，入流 trio 的质量里含 u 的信息，C1 就是质量通量。但在
**split 臂**里 `ΣG = r*Theta` 是**压力簿**（零阶矩不含 u！），于是 `A+2B = r*Theta_interior` 精确、
`C1 = r*(Theta_bc - Theta_interior)`，闭合把**压力赤字当成质量通量**转成面速度
`u_face = (Theta_bc - Theta_interior)/Theta_bc`——量纲上是个速度，物理上无意义。这解释了
§8.25 的窗口表：窗口腿 `∇Θ/Θ = 0.0048/1.19 = 4.0e-3` vs 实测 u=6.6e-3（同量级）；rel 书
`48/1926 = 2.5e-2` 直接撞限幅；gauge 书只给 1e-5（但物理答案 5.1e-10），即 DP 腿的 1724x。

**修法（下一轮实现，两行级）**：split 臂的压力面必须同时给两件事——零阶矩装 Θ_bc、**一阶矩由内点
速度外推**（零法向梯度，或 Thompson 特征关系）。代码结构已支持：入口/出口分支的最后一步本就是
`G_buffer[0] += (C1 - X)`，所以只需把 split 分支的 `X` 从 `C1*n/rho_bc` 改成 `X = mrho * u_extrap`
（`mrho = r*n`，`u_extrap = v_raw[i, j∓1][1]`），并把写出的 `u_face[1]` 换成 `u_extrap`；密度臂
走 `ti.static` 老路，逐位不变。验收：DP 腿 n=1 应给出 `u = cs²∇Θ/(nβ) = 2.5e-3 LU`（物理 1.0e-3 m/s），
gauge 书应给同一条腿的 8e-6 Pa 对应的 5.1e-10；再跑 `tests/axisym/test_ax_pressure_format.py` 与
`test_ax_drag_seed_cancellation_480ppm.py`。

**仍未解的第二层**：均匀 Θ（无梯度）时 abs 书（n=1、Θ=4.9e6）仍长出 vmax=3.43e-8*Θ/n 的伪流
（§8.23），与面闭合无关，属 axis-row seed/readback 的 3.4e-8 相对残差；只有 n=O(1) 且 Θ=O(1)
（物理书）时才在容差内。⇒ 修完面闭合后，物理书（n=1, Θ=1925）的残差为 3.4e-8*1925 = 6.5e-5
（信号 2.5e-3 的 2.6%），需再决定是否压到 ≤1e-10。


## 8.27  面闭合修法落地：压力臂 z 面出口改「Θ 定值 + 内点速度外推」

按 §8.26 的机理，`src/LBM/LBM_ax/_flow.py::open_z_missing_pop_bc` 的两条出口分支（j=0 / j=nz-1）
在 `ti.static(lbm._p_eq_split_pressure)` 下改为：

```
u_face_z = u0z_bc            # = u_phys[1] = v[i, nj]，_z_flow_bc_point 里的零法向梯度内点速度
X = mrho * u_face_z          # j=0 分支；j=nz-1 分支为 X = -mrho*u_face_z（那里 Sum(e_z H) = -X）
```

密度臂保持逐位不变：`u_face_z` 先按旧式 `C1 / _outlet_speed_divisor(mrho, rrho)` 求值（j=nz-1 带负号），
split 分支再覆盖；`G[0] += (C1 - X)` 与三 pop stamp 文本不变 ⇒ 质量簿 `Sum(H) = A + 2B + C1 = r*Theta_bc`
仍精确闭合，一阶矩 `Sum(e_z H) = ±X = mrho*u_face_z`。

**门**（`tests/axisym/test_ax_pressure_format.py`）：`_site_faults` 增设第二十站点——`u_face_z = u0z_bc`
必须出现 2 次、`X = ±mrho*u_face_z` 各 1 次，否则报 "pressure pump back" / "momentum target is back on
the pressure deficit"；种回腿 (4) 的变异文本随代码更新（`u_face_z = C1 / mrho` 会打掉 divisor 计数）。
读数：`pytest tests/axisym/test_ax_pressure_format.py` = **33 passed, 1 xfailed**（3m14s，含 f32 单 ulp
与 f64 漂移腿）；`test_ax_drag_seed_cancellation_480ppm.py` = PASS（串行 runner，6s）；`check_syntax` OK、
ruff clean。

**行为读数**（`ax_pressure_dp_book.py`）：
- gauge 书（n=4.891e6, dθ=1925）：step1 **u 全场为 0**（修前 1.9659e-4 的泵），dth 仍 =1925 精确；
  step2~9 长出贴面薄层速度（j=1..2 约 2.5e-5，体内 0；物理预言 5.1e-10）⇒ 面泵消除，但贴面两层仍有
  非物理动量（新的、更小的二次缺陷）。
- 物理书（rel/abs，n=1、Θ=1925）：仍在 step3–10 爆，但**首爆点从面行移到轴行**（i=0 的 vr:
  0.0093→0.149→0.297，轴行 Θ: 18014→1.38e7→1.23e13→…；uz 在 j=1/2 撞 ±0.3 限幅）。
  ⇒ 面闭合已不是首爆点；剩下的是 **axis-row seed 对没有尺度不变性**（§8.19 的 seedn 只在 Θ/n≈1 标定）：
  `_source` 的 Θ 载 seed 与 `_macro_local`/`axis_geom_seed_readback` 的 0.5·r·at·(Θ−n) 在 Θ/n=1925 时
  不再配对（比例 2τ vs 2(1−n/Θ)，差 60% 的巨量项）。

**下一处必改**：axis seed 对（`src/LBM/LBM_ax/_flow.py` 的 `axis_geom_at_static` /
`axis_geom_seed_readback` / `_source` 的 Θ seed / `_raw_moment_r`），使其在 Θ/n 任意取值下都是
「零阶压力簿 ↔ 一阶动量簿」的精确配对；随后 H1/DP 腿验收（物理目标 u_LU=2.5e-3、momentum 1.0e-3 m/s），
最后跑热解算例（`benchmarks/park3_ax/leak_low/ax_T879_leak_dc1e5.yaml`）。


## 8.28 压力出口整行重建（）：泵没了，剩下「每步压力力增量」与贴面污染

### 8.28.1 改动

`src/LBM/LBM_ax/_flow.py::open_z_missing_pop_bc` 的两条出口分支，split 路不再「只盖 trio
+ 把 (C1-X) 塞进 G[0]」，而是整行重建为 (Theta_bc, u_face) 的**补偿平衡态**：

    u_face_z = u0z_bc                      # 零法向梯度内点速度（压力簿不含速度）
    u_face = [u_phys[0], u_face_z, 0]
    for k: G_buffer[i,j][k] = _geq(k, rho_bc, u_face, r, eps) - 0.5*_source(k, rho_bc, u_face, r, tau, acc)

理由（实测）：C1 - X = r*(Theta_bc - Theta_in) 在压力比 O(1) 时是 O(1)（Theta_in=1 对
Theta_bc=1926），塞进 G[0] 使整行 99.9% 的质量落在静止手上；下一步流送把这一坨压力赤字
变成轴向动量（j=1 的 Theta 一步 1 -> 346）。密度臂三元组文本一字未动（`ti.static` 分派）。

门：`tests/axisym/test_ax_pressure_format.py` 的 `_site_faults` 第 20 站点改成「两条出口都
带 `u_face_z = u0z_bc` + 都重建 `geq_f - 0.5*src_f` + 全文不再出现 `+ (C1 - X)`」；种回验证
(5) 改成把 `- 0.5*src_f` 去掉必须报红。跑：33 passed, 1 xfailed（3m25s）。

### 8.28.2 结果与新的判据

- 压差腿 step1：u 全场 0（修前 1.9659e-4 的泵消失），Theta 精确。gauge 书依旧稳定。
- 物理书（n=1, Theta 1..1926, DT=2.5e-3）仍炸，但爆点变了：step2 j=1 的 Theta 从 1 跳到 346
  ⇒ 残余缺陷是**每步压力力增量** (1/3)*dTheta/n（每格 dTheta = 1925/40 = 48 时 = 16，远大于 1）。
  这给出比 Lambda 更硬的窗口判据：**(1/3)*(Theta/N_z)/n << 1**，等价于 dp 每格折算的 LU 速度
  增量必须远小于 1；Theta = 3 p'/(rho_ref u_ref^2) 且 u_ref = dx/dt ⇒ DT 要满足
  DT << dx*sqrt(rho_ref/(3 p'))。
- DT 窗口重跑（修后，`ax_pressure_dp_window.py`，N_CARRIER=1）：
  * DT=2.5e-4（Lambda=19.25）：仍炸（NaN@step100）。
  * DT=2.5e-5（Lambda=0.193）：**有限 400 步**，dth_meas=0.192523 对 7.5e-9；但 u_bulk=5.887e-4 LU
    = 2.355e-2 m/s，是 Darcy 目标 1.0e-3 m/s 的 **23.5 倍**（修前同点是 265 倍）；vmax=8.4e-3。
  * 剖面（DT=2.5e-5, step400, uz 单位 LU）：j=0..3 = 2.68e-3/3.57e-3/3.32e-3/3.01e-3，
    j=10 = 1.25e-3，j=20 = 3.5e-4，j=31..34 = -4.8e-4/-5.5e-4/-4.1e-4/-1.6e-4，j=37..40 = 1.33e-3/1.40e-3/1.45e-3/1.09e-3。
    物理应均匀 2.5e-5 ⇒ 缺陷是**贴面污染**（两端各 ~3 格超 100 倍）+ 中段仍有 ~16 倍，且 j=31..34
    出现反向流；Theta 最小值 0.993993 < 下边界 Theta_bc=1（过冲），u_bal 符号为负。

### 8.28.3 下一步（按代价排序）

1. 逐行比对「局部动量平衡」：对 step400 每行算 cs^2*dTheta/dz/(n*beta) 与回读 u，看偏差是
   面行专属还是体内也有（脚本 `ax_pressure_dp_face.py` 加 book/dt 参数即可）。
2. 面行重建的候选污染源：`_acceleration_at_velocity` 在面行给出的拖曳（u_face 已知）与
   `_source` 里 Theta 载的 seed（Theta/n=0.19 时 seed 幅值 ~0.2，与信号同量级）；试验：面行
   改用 `geq` 的纯平衡（不减 0.5 source）或把 seed 从面行移除，看剖面是否变平。
3. omega 上限：DT=2.5e-5 时 tau=0.508 ⇒ omega=1.968 被 `OMEGA_BGK_MAX=1.8` 截断，tau_eff=0.556、
   nu_eff 是设定值的 7 倍；要么抬上限、要么在窗口判据里显式登记。
4. 只有 1..3 都收敛后，才把 DT 窗口判据写进 config 层（`timeControl.DT` 已有加载器入口）。


## 8.29 残余驱动力 26x：面重建源项、初值、拖曳簿都被排除（ 第四轮）

修完 §8.28 的出口整行重建后，物理书（`n=1`，`DT=2.5e-5`，`Lambda=0.19`）仍给 Darcy 的
23.5 倍。本轮在同一棵树上做三组 A/B，把可疑项逐个消掉。

### 8.29.1 面重建的源项：无影响

临时在内核出口重建里加 `_P_EQ_FACE_SRC`（环境变量 `LBM_P_EQ_FACE_SRC=0` 时只盖 `geq`，不盖
`geq - 0.5*src`），同一夹具 400 步：

| 腿 | u_bulk (LU) | u_bulk (m/s) | 对 Darcy |
|---|---|---|---|
| `full`（`geq - 0.5*src`） | 5.887e-4 | 2.355e-2 | 23.5x |
| `geq only` | 5.882e-4 | 2.353e-2 | 23.5x |

⇒ 面行上的每步源项不是残余驱动力的来源（差异 <0.1%）。AB 旋钮测完即删除，树回到 §8.28 通过门的
状态（`scripts/check_syntax.py` OK）。

### 8.29.2 初值：无影响

把均匀 IC 换成水力线性斜坡（`Theta = Theta_hi + (Theta_lo-Theta_hi)*j/(N_z-1)`，再
`init_flow_strict`）：400 步 `u_bulk=6.151e-4 LU = 2.460e-2 m/s`（24.6x），中段 5.5e-4（26x），
贴面 2.2e-3。⇒ 整条压降落在面行不是原因，梯度铺开也一样。

### 8.29.3 拖曳簿本身是精确的，且处在饱和区

`DT=2.5e-5` 时 `beta = 64.14`（`tau=0.508`）。在 window 夹具里给均匀 `u_z=1e-3` 起步：
step1 `u_mid=5.4e-12`（`e^-64 << 1` 与实测一致），`DC=6e10` 与 `DC=6e11` 两腿逐位相同
（都饱和在 `e^-beta ~ 0`）。⇒ 拖曳簿没问题，但这也意味着**稳态判据 u=F/beta 里 F 必须由别的
机制提供**：实测 `u_mid=5.5e-4` 对应 `F_eff = beta*u = 3.8e-2` LU/step，而压力梯度力只有
`cs^2*|grad Theta|/n = 1.34e-3` ⇒ **F_eff/F_p 约 28x**。

### 8.29.4 剩余嫌疑（按量级排序）

1. 几何 seed 的径向力簿被转成轴向动量：seed 的径向力 `Theta*at_static ~ 0.095`（`r_lu=3.5`）
   与 `F_eff` 同量级（约 2.5 倍）；一旦 `u_r != 0`（实测 `vr_max = 8.5e-3`），`_source` 的
   `9*eu*ef` 与 `at_r_split` 里的 `u_r` 项就会把径向力漏进轴向一阶矩。
2. 源项动量的实现权重：`post = (1-omega)G + omega*Geq + (1-0.5*omega)*S`，`omega=0.992` 时
   权重 0.504；而拖曳簿（`a = -beta u`）按权重 1 推导 ⇒ 若拖曳的实现权重是 0.5，稳态 u 会翻倍，
   不是 26x，但符号与量级都提示这条通道要单独钉住。
3. 面邻行的声学印记：`Theta` 阶跃 19% 会在面邻行留下驻留的密度/速度印记，第四轮 `geq only`
   腿的 `vr(0,0)=0.198` 说明轴行面格还有独立的径向污染。

### 8.29.5 下一步（本轮结尾）

- 仪器：逐行轴向动量预算（压力力 + 拖曳 + 通量散度 + 源项）在同一稳态上做残差分解；
- A/B：`nseed_amp 0`（去掉 seed 的径向力）、`OMEGA_BGK_MAX` 单独放开（去掉 1.8 截断）、
  仅轴行面格跳过重建；
- 判据：先让中段 `u/u_bal` 进入 [0.9, 1.1]，再谈窗口与热解算例。

## 8.30 S5 root cause and fix: the pressure arm needs an IMPLICIT axial drag 

### 1. What was wrong (measured, not guessed)

`_acceleration`'s drag lanes (algebraic Pade, exponential and the exact integrator)
all read

    a = w * (F - beta * u0),   w = (1 - exp(-beta)) / beta,

i.e. they damp only the velocity that ALREADY EXISTS at the start of the step.  The
pressure arm's drive, however, is not such an F: the LBM delivers it inside the step
through the zeroth moment, pi_zz = Theta/3, so the one-step impulse

    c = -(cs^2) * grad(Theta) / n

never passes through the drag at all.  A steady state therefore needs

    beta * u = c*(1 - exp(-beta))/beta-ish ... -> u saturates at ~0.32 c,

which is why report 8.21 saw u INDEPENDENT of the drag coefficient (u = 1.44e-6 for
beta = 6414-25657) and a 1724x low velocity at the acceptance point.

Evidence: linear-ramp IC, dt = 2.5e-5, 400 steps, beta scaled by hand.

| beta | u_mid (LU) | c (LU) | u/c | Darcy c/beta |
|---|---|---|---|---|
| 0.5 | 1.62e-3 | 1.31e-3 | 1.24 | 2.6e-3 |
| 1 | 9.06e-4 | 1.40e-3 | 0.65 | 1.4e-3 |
| 2 | 5.02e-4 | 1.49e-3 | 0.34 | 7.4e-4 |
| 10 | 1.14e-4 | 1.58e-3 | 0.072 | 1.6e-4 |
| 64.14 | 1.83e-5 | 1.59e-3 | 0.0115 | 2.5e-5 |

(u/c is 0.319 for every beta >= 10 BEFORE the fix; after the fix it is c/beta to
0.63-0.74, i.e. the velocity finally falls like 1/beta.)

### 2. The fix (in the darcy-high lane, split arm only)

Inside the seed + exact-expint block (`src/LBM/LBM_ax/_flow.py`, the branch that the
darcy-high lane actually takes) the axial component keeps the calibrated radial book
and integrates the axial drag implicitly against the pressure impulse:

    n_ref = max(_p_eq_rho0, EPS)
    c_z = -(1/18) * (Theta[i,j+1] - Theta[i,j-1]) / n_ref     (0 < j < nz-1)
    a_z = (F_z - beta * (u0_z + c_z)) / (1 + beta)
    a = (a_r, a_z, 0)
    u = (f_rec*(u0_r + s + 0.5*a_r), u0_z + c_z + a_z, 0)

Fixed point: beta*u = F + c (Darcy) for EVERY beta, unconditionally stable; the
radial half is untouched (a radial Theta difference is a face artifact: the z-face
rows are pinned to Theta_bc while the wall row is not stamped, feeding it in gave
vr = -53.6 and the -0.3 clamp at the outlet x wall cell).  The density arm is
bit-identical: the block is behind `ti.static(_p_eq_split_pressure)`, `_flow.py`
diff = two outlet branches of `open_z_missing_pop_bc` plus this block.

Note: the radial half of an earlier variant used the full book (`ur = u_forced[0]`
in `_macro_local`) and LOWERED the physical-book velocity error to 1.32x, but it moved
the pressure arm's static radial momentum 4 orders of magnitude away from the density
arm and broke the G4 parity leg (7.59e-7 vs 3.86e-3, parity 2e-4 vs the [0.5,2] band).
That trade was rejected; the parity contract stays.

### 3. Validation after the fix

- `pytest tests/axisym/test_ax_pressure_format.py` -> **33 passed, 1 xfailed** (323.55 s)
- `pytest tests/axisym/test_ax_drag_seed_cancellation_480ppm.py` -> **3 passed** (4.93 s)
- `check_syntax.py` -> OK 0 errors; `check_doc_links.py` -> OK (205 files / 1648 tokens / 69 known)
- DP leg inside the window (dt = 2.5e-5, Lambda = 0.1925, 400 steps):
  dth_meas = 0.1925232 (rel 7.5e-9), u_bulk = 1.358e-5 LU = 5.43e-4 m/s
  (0.54x of the 1.0e-3 m/s Darcy target; the same leg read 23.5x BEFORE the fix and
  265x before report 8.28).  The field is not converged (400 steps = 0.01 s, Theta
  ranges [0.9887, 1.193] with an overshoot, radial velocities ~1e-3 at the same order
  as u_z), so 0.54x is a transient reading, not the fixed point.
- DP leg OUTSIDE the window (dt = 2.5e-3, Lambda = 1925, n = 1): still dies at
  step 10 (Theta_max 4.36e126 -> NaN).  The zero-order book cannot absorb a one-step
  impulse c ~ 16; the Lambda window is a property of the FORMAT, independent of the
  drag fix.
- The real pyrolysis family is INSIDE the window: with darcy 1.0e5, DT 2.5e-3,
  U ~ 0.01 m/s, L ~ 50 cells: beta = 0.0107, u_LU = 0.025, p_LU = 0.0134,
  Theta = 0.040 -> Lambda = 0.04.

### 4. Remaining work

1. converge the in-window DP leg (steady state needs O(1e5) steps or a better IC) and
   confirm a UNIFORM axial profile at the Darcy value;
2. run the T879 pyrolysis config (`benchmarks/park3_ax/leak_low/
   ax_T879_leak_dc1e5.yaml`) with `eqSplit: pressure` for a short leg;
3. hand the `Lambda` window criterion to the config layer (a preflight/loading check).
## 8.31 S6 usability at the pyrolysis parameters 

The drag fix (8.30) is validated against TWO references: the analytic Darcy balance
on the high-resistance leg, and the DENSITY arm on the leg whose coefficients the
pyrolysis family actually uses.

### 1. Reaching a fixed point from the Darcy state (leg: DT 2.5e-5, DC 6e10)

IC = exact Darcy state (linear Theta ramp + u = cs^2 grad(Theta)/beta = 2.5e-5):

| steps | u_bulk (LU) | ratio to 2.5e-5 | Theta range | odd-even amplitude |
|---|---|---|---|---|
| 0 | 2.50e-5 | 1.00 | [1, 1.1925] | 0 |
| 200 | 1.92e-5 | 0.77 | [0.9988, 1.1937] | - |
| 1000 | 1.894e-5 | 0.76 | [0.9992, 1.1934] | 2.06e-5 (uz), 2.4e-7 (Theta) |

The state does NOT stay uniform: the axial velocity develops a stationary odd-even
pattern (even rows 3.0e-5, odd rows 9.4e-6, mirrored about j = 20) while Theta stays
smooth and monotone.  So at beta = 64 / Lambda = 0.19 the format has a lattice-scale
velocity mode that moves the bulk to 0.76x the Darcy value.  (The density arm cannot
serve as a reference on THIS leg: the same IC drives it to u_bulk = 5.5e-3 = 220x the
Darcy value with Theta drifting to [0.966, 1.28] - the known "6e10 unusable on the
density arm" limit.)

### 2. At the pyrolysis coefficients (leg: DT 2.5e-3, DC 1.0e5, dTheta 0.04, n = 1)

This is the regime the T879 family occupies (Lambda = 0.04).  IC = the Darcy state
u = 3.12e-2 LU; the run settles into a STATIONARY, smooth profile by step 500 and is
unchanged at step 2000 (u_bulk 6.56e-3, vmax 5.4e-2, Theta [0.996, 1.04]):

| i (r / dx) | u_z pressure arm | u_z density arm | ratio |
|---|---|---|---|
| 0 (0.5) | 4.598e-2 | 7.868e-3 | 5.84 |
| 1 (1.5) | 1.596e-2 | 7.693e-3 | 2.07 |
| 2 (2.5) | 9.717e-3 | 6.963e-3 | 1.40 |
| 3 (3.5) | 6.510e-3 | 5.739e-3 | 1.13 |
| 4 (4.5) | 4.016e-3 | 4.005e-3 | 1.00 |
| 5 (5.5) | 1.569e-3 | 1.717e-3 | 0.91 |
| bulk (j = 5..35, mid row) | 6.50e-3 | 5.76e-3 | 1.13 |

Reading: away from the axis the two arms agree to 1-13 %; the wall-near rows match to
1 %; the axis row differs by 5.8x, i.e. the known axis book (8.19 G4 parity n*vr_p/
Theta*vr_d = 1.83), not the momentum book.  The bulk difference from the pure-Darcy
estimate (6.5e-3 vs 3.1e-2 = 0.21x) is the FIXTURE geometry: NR = 6 means a 5 mm
radial slab in which the no-slip wall layer (Brinkman screening sqrt(nu/beta) = 5
cells) fills the whole domain, so the mean is not the Darcy value in either arm.

Verdict: at the pyrolysis coefficients the split pressure arm produces a steady,
smooth Brinkman profile that matches the density arm to 13 % in the bulk.  The
remaining gaps are (i) the axis-row book (independent of the drag fix), (ii) the
lattice odd-even velocity mode at beta ~ 60 / Lambda ~ 0.2 (outside the pyrolysis
regime).

### 3. Next

1. an area-weighted (2 pi r) comparison against the density arm on a 40-cell radial
   fixture (the real geometry), not the 6-row slab;
2. the axis-row book: the 5.8x at i = 0 is 8.19's G4 parity, a separate fix;
3. only then convert the T879 config to `eqSplit: pressure` (needs a gauge IC and a
   Theta-outlet BC, neither of which the config layer has yet).
## 8.32 S7 40-cell radial A/B: off-axis the two arms agree to 1 %, the axis row is 6.4x 

Fixture: DT 2.5e-3, DX 1e-3, NR = NZ = 41 (radial extent 40 mm, the T879 fluid gap),
DC 1.0e5, theta 1.00 -> 1.04, IC = linear Theta ramp + Darcy velocity
(u = 3.12e-2 LU), 800 steps.  Same BCs for both arms, the only difference is
`eqSplit: pressure` / `eqRefDensity: 1` versus the density arm.

| i (r/dx) | pressure u_z | density u_z | ratio |
|---|---|---|---|
| 0 (0.5) | 1.878e-1 | 2.929e-2 | 6.41 |
| 5 (5.5) | 3.052e-2 | 2.947e-2 | 1.04 |
| 10 (10.5) | 2.705e-2 | 2.942e-2 | 0.92 |
| 15 (15.5) | 2.650e-2 | 2.925e-2 | 0.91 |
| 20 (20.5) | 2.617e-2 | 2.884e-2 | 0.91 |
| 25 (25.5) | 2.546e-2 | 2.785e-2 | 0.91 |
| 30 (30.5) | 2.351e-2 | 2.536e-2 | 0.93 |
| 35 (35.5) | 1.814e-2 | 1.903e-2 | 0.95 |
| 40 (40.5, wall) | 3.050e-3 | 2.974e-3 | 1.03 |
| bulk (rows 5..39, j = 5..35) mean | 2.63e-2 | 2.63e-2 | 1.00 |
| area-weighted (2 pi r, rows 0..39) | 2.246e-2 | 2.388e-2 | 0.94 |

Reading:
1. OFF-AXIS (rows 5..40) the pressure arm reproduces the density arm to 1-9 %, the
   wall row to 3 %, the area-weighted bulk to 6 % - the format is usable at the
   pyrolysis coefficients.
2. The AXIS ROW (i = 0, r = dx/2) is 6.4x too fast in the pressure arm (1.88e-1 vs
   2.93e-2).  Its area weight is 2 pi r / sum = 1.2 %, which is why the area-weighted
   numbers still agree; the row itself is the known axis book (8.19 G4 parity 1.83,
   the (1/6 r) reconstruction at r = dx/2, s = 1/3, f_rec = 0.535).
3. The Theta field in the pressure arm dips to 0.850 (below the imposed theta_lo = 1)
   while the density arm stays at 0.996 - a pressure overshoot localised near the
   axis/face corner; it does not disturb the bulk (row means 1.017 at mid-height).

So the remaining defect is ONE row class (the axis), not the momentum book.  Next:
read the axis-row radial book (`_macro_local` reconstruction, the s = 1/(6 r) term,
the readback seed pair) against the density arm row by row, in the same way the axial
drag was isolated.
## 8.33 载体 n 的物理语义、Lambda 窗口与轴行（ 第七轮收尾）

### 8.33.1 n 是密度比，不是压力级次

split 臂的 m/n 书：零阶矩 `m = r*Theta` 是**压力**（`Theta = p_LU/cs^2`），一阶矩
`Sigma e f = r*n*u` 的 n 是**动量载体 = 密度比** `rho_LU = rho_phys/rho_ref`。于是
压力梯度项 `-cs^2*grad(Theta)/n = -grad(p_LU)/n`，稳态 `beta*u = grad(p_LU)/n`。

* 物理 Darcy 的格子形式是 `u_LU = grad(p'_LU)/(nu_LU*Dc_LU)`，而 darcy-high 的拖曳系数
  `beta = eps*nu_LU*Dc_LU` 带孔隙率 ⇒ 两者对上要求 **n = 1/eps**（eps=0.4 时 2.5）；
  若把 eps 从拖曳书里拿掉则 n = 1。总之 **n 是 O(1)**。
* 的 gauge 书取 `n = Theta_abs = 4.890e6`（把 1 atm 的环境压力当成动量载体），
  结果是压力力被削 `1/n` 倍 ⇒ 这正是 §8.21 读数"格式给 5.8e-7 m/s、Darcy 1.0e-3"（1724x）
  的来源。gauge 书只是把缺陷缩放到看不见，不是可用的物理书。
* 1 atm 的**绝对**压力不能装进 Theta：`p_abs_LU = 101325/(rho_ref*u_ref^2) = 1.63e6`，
  `Theta_abs = p_abs_LU/cs^2 = 4.89e6` ⇒ Lambda~5e6、每步冲量 c=cs^2*grad(Theta)/n ~ 10^5，
  任何簿都撑不住。1 atm 是**参考态**（密度/物性里的常数），流动只看到 p'。

### 8.33.2 Lambda 窗口（本次修法后仍然成立的那道门）

每步压力冲量 `c = cs^2*grad(Theta)/n`，格子间差 `grad(Theta) = 3*dp_cell/(rho_ref*u_ref^2)`，
`u_ref = dx/dt` ⇒ `Lambda = 3*p'/(rho_ref*u_ref^2)`，`c = Lambda/N_z`（N_z 格）。
c<<1 才能让一阶矩不被冲量主导。本轮实测：Lambda=0.19（DT=2.5e-5）DP 腿 400 步有限、
u=0.54x Darcy；Lambda=1925（DT=2.5e-3）即使拖曳修好也必死（step2 Theta 簿塌到地板）。
⇒ 压力臂的使用条件必须写成 Lambda 判据（报告本节 + `flowProperties.eqSplit` 校验），
而不是"Theta/n <= 1e3"（后者是 gauge 书的产物，§8.19 19) 的 guard 需按本节重写）。

### 8.33.3 高阻力真算例的可用域

T879 族（darcy-high 1.0e5、DT=2.5e-3、u_ref=0.4）在 Lambda 判据下需要 `3*p'/(0.0621)` << 1
即 p' << 0.02 Pa —— 真实热解流场的 p' 在 Pa~1e2 Pa 量级 ⇒ **DT=2.5e-3 的压力臂跑不了 1 atm 热解算例**；
要跑必须 DT <= 1e-5 s（Lambda 按 dt^2 缩）或改压力尺度（`u_ref`/`rho_ref` 的选取）。这是格式本身
（弱可压、以 rho_ref*u_ref^2 为压力尺度）的属性，不是实现缺陷。生产口径上 1 atm 热解仍应走密度臂，
压力臂用于"以 p' 为驱动、Lambda 在窗内"的工况。

### 8.33.4 验收状态与剩余缺陷

* 已修：①隐式轴向拖曳（§8.30）⇒ u ∝ 1/beta（0.63–0.74），压力格式门 33 passed/1 xfailed、
  480 ppm 门 3 passed；②压力出口整行重建（§8.27/8.28）⇒ 面行不再把 C1-X（O(1) 质量）塞进 G0。
* 40 格径向 A/B（NR=41、DT=2.5e-3、DC=1e5、Theta 1.0->1.04，§8.32）：离轴逐行比 0.91–1.04，
  离轴均值 2.63e-2 vs 2.63e-2 = **1.00**，面积加权 0.94；**轴行 i=0 为 6.41x**（1.88e-1 vs 2.93e-2），
  800 步与 3000 步逐位相同 ⇒ 驻定簿误差、不是失稳；轴行簿诊断显示径向一阶矩在所有行都是
  `-s*r*n`（几何簿），抬高发生在**轴向一阶矩 mz** ⇒ 剩余缺陷是轴行的 mz 簿（不是 8.19 的 seed 对）。
* 下一步：轴行 mz 簿定位（`_flow.py` 轴行专用路径：`_mrt_axis_source_moments` :898 仅 MRT、
  BGK 走同一 collision；需对 i=0 行做 source 分解 dump）；guard 按 8.33.2 重写；T879 压力臂 config
  需先定 dt/Lambda 再跑。

## 8.34 把 Lambda 窗口做成 init 门 + 轴行 mz 簿现状（ 第八轮）

### 8.34.1 init 期的每步冲量门（已实现，G7b）

`AxialEvolution._check_pressure_arm_gauge` 在原有的"Theta/n 两级"之后新增第三段：
读 `Theta` 的**跨列跨度**而不是绝对级次

    span     = Theta_max - Theta_min        # 列方向（nz 格）上的落差
    impulse  = span / (3 * nz * n)          # = (1/3)*dTheta_cell/n，每步压力冲量
    raise    if impulse > _PRESSURE_IMPULSE_MAX (= 0.25)

报错文案点名：span、nz、n、impulse、上限，以及物理口径
`~dp Pa @ rho_ref, u_ref = dx/dt`、`Lambda = 3p'/(rho_ref u_ref^2) = span/n`、
`c = Lambda/nz`，并给出三条出路（缩 dt——Lambda ~ dt^2；提 u_ref；留在密度臂），
指路报告 8.33。

* 为什么读跨度而不是级次：均匀 gauge 书（Theta/n = 1+1e-3）与动态压力书
  （Theta/n = 4830、Theta = 1..4.9e6 四个级次实测）都能跑，级次不是问题；
  病的是**梯度**。dp/darcy 腿在 DT = 2.5e-3 时 `span = 1925, nz = 40, n = 1`
  ⇒ impulse = 16 ⇒ 现在 init 期就响亮失败（以前是 step 2 把 Theta 打到地板 + NaN）。
  同一腿 DT = 2.5e-5 时 `span = 0.1925` ⇒ impulse = 1.6e-3，放行并给出 0.54x Darcy。
* 门：`tests/axisym/test_ax_pressure_format.py` 新增三条
  （`test_g7b_the_window_refuses_a_large_imposed_pressure_drop`、
  `..._admits_the_dp_leg_inside_it`、`..._the_window_threshold_is_what_fires`，最后一条是
  R62 的种回牙：把上限 monkeypatch 到 1e9 后同一个梯度书必须能 init）。
* 全套读数：`pytest tests/axisym/test_ax_pressure_format.py` = **36 passed, 1 xfailed**
  （261.56 s；G7b 三条之前单独跑 8 passed/29 deselected 129.58 s）；
  `test_ax_drag_seed_cancellation_480ppm.py` = 3 passed（4.50 s）。密度臂零改动（守卫只进
  `_p_eq_split_pressure` 分支）。

### 8.34.2 轴行 mz 簿（仍未修，定位更窄了）

轴行超速（i=0 为 6.41x，面积权重 1.2%；§8.32）本轮做了两件事：

1. **seed 半量单独关掉的 A/B 不成立**：把 `_source` 的 seed 置 0（读取侧的回读仍留）后，
   同一条 40 格径向腿在 800 步内直接 NaN、`Theta -> 0`。这正是报告 8.19 item 10 的
   "without the source half the read side removes momentum no source ever added" ——
   两半是耦合的，不能拿单半量做诊断（临时改动已 `git checkout` 还原）。
2. **簿的形状**：轴行/近轴行的**轴向**一阶矩不是 `∝ r`。同一 40 格腿
   （DT=2.5e-3、DC=1e5、Theta 1.0->1.04）800 步稳态：

   | i | r_lu | mz | mz/r | mz/(r n) = u_z |
   |---|---|---|---|---|
   | 0 | 0.5 | 9.485e-5 | 1.897e-1 | 1.8776e-1 |
   | 1 | 1.5 | 1.031e-4 | 6.875e-2 | 6.8745e-2 |
   | 3 | 3.5 | 1.308e-4 | 3.738e-2 | 3.7384e-2 |
   | 20 | 20.5 | 5.401e-4 | 2.635e-2 | 2.6346e-2 |

   横跨 41 倍的半径，`mz` 只涨 5.7 倍（~r^0.47）⇒ **mz 里有一份与 r 无关的加性分量**
   （≈9e-5），它在 r -> 0 时把 `u_z = mz/(r n)` 顶起来。物理稳态（均匀拖曳 + 均匀压力梯度）
   要求 mz ∝ r，所以这是簿误差而不是流动结构。
3. 径向一阶矩在所有行都是几何簿 `-s*r*n`（i=0/1/3/20 比值 1.024/1.025/1.036/1.084），
   即 8.19 的 seed 对在径向仍然成立；轴向的加性分量是**另一条通道**，候选：
   轴行镜面反射把 `post[3,6,7]` 抄成 `G[1,5,8]`（`ab_step_fluid` :1157-1176，k 与 e_z 的
   配对是对的）、以及 `_source` 的 `9*eu*ef` 交叉项在 u_r != 0 时的二阶矩重塑。
   下一步：对 i=0 行做"碰撞输入/输出 + 流送输入/输出"的逐步分解（把 mz 的 9e-5 定位到
   collision 还是 streaming）。

### 8.35 轴行超速不是簿偏移；压力臂的“质量簿消费者”契约（）

8.34.2 留下的问题是“轴行的 ~9e-5 加性 mz 从哪里来”。这一节先把它从“存储簿偏移”里排除，
再把本轮真正的收获——压力臂与质量簿的边界——写成契约和门。

#### 8.35.1 静态簿精确，梯度腿的残差只在宏观速度

两条 40 格夹具（NR=NZ=41，DT=2.5e-3，DC=1e5，pressure 臂 n=1，f64）：

| 夹具 | 行 | mr = sum e_r G | mr/(r n) | u_r | u_z | mz |
|---|---|---|---|---|---|---|
| 均匀 Theta=1，300 步 | i=0 | -1.666667e-4 | -0.3333334 | -5.9e-8 | +5.2e-9 | ~1e-12 |
| 均匀 Theta=1，300 步 | i=20 | -1.666667e-4 | -8.130e-3 | -2.4e-9 | ~1e-11 | ~1e-12 |
| 梯度 Theta 1->1.04，800 步 | i=0 | (见文) | -0.3414942 | -3.77e-3 | +1.8776e-1 | +9.485e-5 |
| 梯度 Theta 1->1.04，800 步 | i=20 | — | -8.812e-3 | — | +2.617e-2 | +5.401e-4 |

- 静态：mr = -dx/6 = -1.666667e-4 在**每一行**都精确（= -s r n，s = 1/(6 r_lu)），
  u_r ~ 1e-8、mz ~ 1e-12 ⇒ 几何簿（8.19 的 seed 对）静态精确，G4 的 2.7e-8 由此而来。
- 梯度：把存储一阶矩分成 mz_eq = r n u_z（numpy 复算的 split 平衡态）与
  mz_res = sum e_z (G - Geq)：i=0 时 mz = 9.4851e-5、mz_eq = 9.3882e-5、
  mz_res = +9.70e-7（1.0%）；i=20 时 mz_res = 3.59e-6（0.7%）。⇒ **轴行超速不能用“存储簿
  偏移”解释**：99% 的 mz 就是 
 n u_z，缺陷在**宏观速度解**本身（u_z 在 r->0 被抬高），
  不是一阶矩的账。
- 轴行 pop 形状（梯度腿 i=0,j=20）：g[1] = -6.78e-6、g[8] = -5.04e-6（+r 槽被镜面 + seed
  压成负），g[3] = 1.106e-4（-r 槽拿邻居 post，约 2x 平衡态）。静态腿同结构但 +r 槽恰好为 0
  （t_static = 2/3 在 
_lu = 0.5 处把 post[1] 抵消）⇒ 静态精确、有 u_r 时才露出。
- 不能做的简化：把轴行 seed 与 read-back **同时**切掉（_source 里 
_lu > 0.5 才加 seed、
  _macro_local 里 i > 0 才回读）会让同一条腿 NaN、Theta=0 ⇒ 这一对是承重的，没有“只在轴行
  删一半”的空间（8.19 item 10）。改动已回滚。

#### 8.35.2 压力臂与“质量簿”的边界（本轮新增契约）

_p_eq_split_pressure 全仓计数（本轮普查）：_flow.py 14 处、_config_loader.py 3 处、
_core.py 2 处、_evolution.py 1 处。**标量/化学/热解源文件一处都没有**：它们一律把
LBM.rho 当质量密度，而压力臂的 
ho 是 Theta = p/cs^2。按 R16，读这个字段的键必须响亮拒绝：

- asic.pressureEvolution：把 p = P0 + k(T)(rho-1)、
ho_g = p/(R T) 建在 rho 上；
- asic.chemistry：速率与输运按 rho 加权；
- asic.pyroMassSource：把固相失重换算成气相密度。

实现：_config_loader._PRESSURE_ARM_MASS_CONSUMERS + _refuse_pressure_arm_mass_consumers(lb, basic)，
在 load_axis_closures 的 pressureEvolution 段之后调用（此时 _p_eq_split_pressure 已由
_load_eq_split 置位）。文案点名每个键与它建的那本账，并给出三条出路（丢键 / 用密度臂 / 等密度桥）。

门（	ests/axisym/test_ax_pressure_format.py G7c 四条腿）：每个键单独 raise 且文案点名（R16）、
无这些键的压力臂通过（R57 accept 腿）、密度臂全部通过（不误伤已标定的路）、以及 R62 的 wiring 牙
（load_axis_closures 源码必须含调用、键表必须含三键，删任一即红）。

读数：pytest tests/axisym/test_ax_pressure_format.py -q = **40 passed, 1 xfailed**（208.56 s；
G7c 4 passed 1.24 s）；check_syntax.py OK。

#### 8.35.3 这对热解验收意味着什么

T879 泄漏腿（enchmarks/park3_ax/leak_low/ax_T879_leak_dc1e5.yaml：darcy-high 1e5、
DT=2.5e-3、chemistry/pyroMassSource 全开）的量级核算：u~0.01 m/s、K=1e-5 m^2、mu~4e-5
=> grad p ~ 0.04 Pa/m，0.1 m 上 p'~4e-3 Pa；p_ref = rho_ref u_ref^2 = 0.0621 Pa
=> Theta = 3 p'/p_ref ~ 0.19、Lambda = Theta/n ~ 0.19 << nz=300 ⇒ **该腿在压力臂窗口内**
（此前“需 DT<=1e-5”只针对 6e10 病态腿）。挡住它的不是窗口，而是 8.35.2 的三个键。

=> “完全可用并使用热解算例检验”的下一块拼图是**密度桥**：

ho_mass = (p_amb + cs^2 Theta p_ref)/(R T rho_ref)，把 Theta 与温度场换成质量密度，再让
chemistry / pyroMassSource / pressureEvolution 读它而不是读 rho，然后才解除 8.35.2 的拒绝。
在此之前，拒绝是从“静默错”到“响亮失败”的净改进。

## 8.36 第十轮：拒绝面收窄 + T879 热解腿首次跑上压力臂 + 轴行 mz 簿是最后阻塞

### 8.36.1 拒绝面收窄（R16 纠偏）

8.35.2 把 `basic.chemistry` / `basic.pyroMassSource` 也拒绝了。本轮读 S1 站点表（3.1）与
`ab_inject_pyro_mass`（`src/LBM/LBM_ax/_flow.py:1330-1383`：split 分支 `drho_local *= n`，Yuan et al.
2019 的 modified pressure，稳态 `div u = sigma/rho_phys`）、`_core.py` 的 `_rho_phys`（压力臂返回
`P0/(R T)`）、`pyro_lattice_increment`（单一入口、gasState OFF 时恒等）后确认：**产气链与密度桥本来
就是载体感知的**，过宽拒绝会挡掉这个格式本来要服务的 T879 产气腿。

现行契约：`_PRESSURE_ARM_MASS_CONSUMERS = (("pressureEvolution", "publishes p = P0 + k(T)(rho-1) and
rho_g = p/(R T)"),)`——只拒绝平 p_abs 台账，因为该仿射映射的增益 `k/P0 ~ 6e-8`，在压力臂上只会发布
钉在 P0 的压力（看不见 Theta）与恒等于 `P0/(R T)` 的 rho_g。文案点名这条增益、`p = cs^2 Theta p_ref`
与 `rho_g = P0/(R T)` 两条正确读法，并注明 chemistry/pyroMassSource 保持放行。

G7c 四条腿改为：拒绝 pressureEvolution（两条断言，含点名键）、放行产气链（含 T879 腿的绑定集合）、
密度臂全放行、表与 `load_axis_closures` 电话牙 `table_keys == _G7C_REFUSED`（重加 chemistry 或删
pressureEvolution 两个方向都红）。`pytest tests/axisym/test_ax_pressure_format.py -q -k g7c` = 4 passed。

### 8.36.2 T879 热解腿首次跑上压力臂

夹具：`benchmarks/park3_ax/leak_low/ax_T879_leak_dc1e5.yaml` 的文本外科变体（未入库，
`_tmp/`）：+ `flowProperties.eqSplit: pressure` / `eqRefDensity: 1.0`，`pressureEvolution: false`，
`arch: cpu`，DT 2.5e-3，`chemistry: true` / `pyroMassSource: true` 原样保留。

- 20 步（endTime 0.05）CLI：exit 0，`tmax = 879.00001 K`。
- 200 步探针：Theta in [0.9701, 1.0583]（mean 1.0160），`Lambda_meas = max|Theta - n| = 5.83e-2 << 1`
  （窗口内），`p' = cs^2 (Theta - n) p_ref` in [-6.2e-4, +1.2e-3] Pa，vmax 0.166，T_gas 304.4..319.1 K，
  `sum drho = 5.7e-13`（305 K 起步，尚未产气）。
- **600 步与密度臂逐量对照**（同一 config 只换载体）：
  - 产气 `sum drho*dV` = 2.874e-19 vs 2.871e-19 kg（差 0.1%）；
  - T_gas max 342.062 vs 342.049 K，mean 305.098 vs 305.098 K（差 0.004%）；
  - 气体质量 3.074e-3 vs 3.205e-3 kg（4%，= 密度臂 rho_lat 均值 1.042 的归一化差）；
  - **但 vmax = 0.300（撞 VELOCITY_LIMIT）vs 0.0408**。
- 结论：产气链与温度书在压力臂上成立（这是本格式第一次在热解腿上跑通注入），失稳只出现在速度上。

### 8.36.3 轴行 mz 簿是最后阻塞（决定性排除）

压力臂同一腿跑 3000 步（7.5 s）：
- 有 chemistry + 注入：step 700 起 NaN（V/TF 先在轴列 i=0 的 j=132，TS 先 j=137）；
- 关注入（`pyroMassSource: false`）：step 700 NaN（j=129）；
- 再关 chemistry：step 700 NaN；
- 再关加热（壁/入口 T 305 K）：step 800 NaN（j=70）。
⇒ 与热解注入、化学反应、传热都无关。等温无化学无注入的压力臂 600 步已 `vmax = 0.2999998`（钳位），
`Theta in [0.9775, 1.0744]`。密度臂同设置 3000 步通过（vmax 0.0512，tmax 412.5 K）。

这与 8.31/8.32/8.35 的轴行结论是同一条：i=0 的 `mz = sum e_z G` 含一份与 r 无关的加性分量
（≈9e-5，`mz ~ r^0.47`），r = dx/2 时把 `u_z = mz/(r n)` 放大到 6.4x，并随时间增长到钳位。
⇒ **格式完全可用的唯一阻塞 = 轴行（i=0）mz 簿**；修好它 + 60 步 / 600 步 / 3000 步三段验收是
下一轮的工作。密度桥 / 产气注入 / 温度书不再需要新代码。

### 8.36.4 状态

`4f95179f` 是 8.35 的宽拒绝版本；本轮把它收窄（见 8.36.1）并补本节，待提交。探针全部在 `_tmp/`：
`make_pressure_variant.py`（配置外科）、`t879_arm_ab.py`（两臂对照探针）、`t879_hot/warm/nochem/nohot`
变体与日志。

## 8.37 第十一轮：轴行 mz 簿的根因与修法（热解腿 3000 步 0 NaN）

### 8.37.1 根因：轴行体权混算（r0 与 r1）

静止簿实测（§8.35.1 / b31）：`mr = sum(e_r G) = -dx/6` 每行精确（8.19 的种子对只管径向一阶矩），
但 `mz = sum(e_z G)` 在轴行带一份与 r 无关的加性超额（`mz ~ r^0.47`：r 跨 41 倍而 mz 只涨 5.7 倍）。
直接原因：`_geq` 用 `r_field[i]` 做体权，而轴行 r0 = dx/2 的四个对角 pop 里，两只来自 i=1 的流送
（体权 r1 = 3dx/2），两只来自自身 post 的镜像（体权 r0）；节点按 r0 相除，于是 `mz` 里多出
O(r1/r0) x (平衡轴向通量) 的一份。这份量不在 8.19 的 seed/readback 对里，读侧 `u0_z = mz/(r0 n)`
把它当成真实速度 —— 而且写/读自洽，于是形成不动点：推导 ~3 倍，40 格夹具实测 6.41 倍（多出的部分
来自源项与 `_radial_recon`），并随时间增长到钳位（T879 等温腿 600 步 vmax 已 0.2999998）。

### 8.37.2 修法：轴上的对称条件 du_z/dr = 0

轴对称轴上精确条件是 `du_z/dr = 0`（且 u_r(r=0) = 0）。轴行的一阶轴矩没有可用的二阶精度局部书，
取上一步行 1 的轴向速度作为轴行的平衡速度（`src/LBM/LBM_ax/_flow.py` `_macro_local`）：

```python
u0 = ti.Vector([mr / div, mz / div, 0.0])
if ti.static(self.LBM._p_eq_split_pressure):
    if i == 0:
        u0 = ti.Vector([u0[0], self.LBM.v_raw[1, j][1], 0.0])
```

密度臂走 `ti.static` 老路（逐位不变）。用 `v_raw` 而不是 `v`：`v_raw` 是上一轮的稠密动量速度，
而 `v` 在面行已被 BC 改写。

### 8.37.3 读数（修法前 -> 修法后）

- 40 格径向梯度 A/B：轴行 `u_z` 3.222e-2 vs 密度臂 2.929e-2 = **1.10 倍**（修前 6.41 倍）；
  `bulk_mid` 3.020e-2 -> 2.434e-2；近轴 Theta 过冲 0.8505 -> **0.9996**。
- T879 等温腿（无化学/无注入/305 K 起步）3000 步：修前 NaN@800 -> **0 NaN、vmax 4.72e-2**
  （密度臂对照 5.12e-2）。
- T879 完整热解腿（chemistry + pyroMassSource + 加热，305 K 起步）3000 步：修前 NaN@700 ->
  **0 NaN、vmax 7.22e-2、T_gas max 883.9688 K**。
- 3000 步两臂对照：产气 9.433e-15 vs 8.935e-15 kg（5.6%）、T_gas max 431.358 vs 430.885 K（0.1%）、
  均值 305.517 / 305.515 K、气体质量 3.0735e-3 vs 3.1304e-3 kg（1.8%）、vmax 7.22e-2 vs 5.69e-2、
  Theta 范围 [0.9842, 1.0424]（Lambda = 4.2e-2，在 0.25 冲量门内）。
- 门：`tests/axisym/test_ax_pressure_format.py` 40 passed / 1 xfailed（365.10 s）；
  `tests/axisym/test_ax_drag_seed_cancellation_480ppm.py` 3 passed（4.50 s）。
- 窗口回归（`scripts/experiments/ax_pressure_dp_window.py --dt 2.5e-5`）：400 步 0.542 倍 Darcy、
  2000 步 0.670 倍（仍在缓慢上升，步 1700->2000 每百步 +0.4%），dth 误差 7.45e-9。

### 8.37.4 剩余（下一轮）

1. 两臂中段 ~7-10% 差（压力臂 bulk_mid 2.434e-2 vs 密度臂 2.626e-2）与窗口腿的系统性 0.63-0.74 倍
   （betascan 与窗口腿同一个因子）——指向径向几何簿/半步偏移的共同来源（G4 parity 1.83）。
2. 完整 500 s（160k 步）TGA 腿尚未跑（CPU 需长跑），轴行修法应在 60/600/3000/... 各段留读数表。

### 8.37.5 10 000 步（25 s 物理时间）两臂验收表

同一 T879 leak 腿（305 K 起步、chem+注入+加热、`pressureEvolution: false`、`arch: cpu`、DT 2.5e-3）：

| 量 | 压力臂 | 密度臂 | 差 |
|---|---|---|---|
| 步数 / 物理时间 | 10000 / 25.0025 s | 10000 / 25.0025 s | — |
| NaN 检查 | 0 行 | 0 行 | — |
| vmax | 6.268e-2 | 5.234e-2 | 1.20x |
| T_gas min / mean / max [K] | 305.000 / 306.834 / 598.954 | 305.000 / 306.828 / 596.839 | max 0.35% |
| 产气 `sum drho dV` [kg] | 8.4585e-10 | 7.8931e-10 | **7.2%** |
| 气体质量 [kg] | 3.0716e-3 | 3.0993e-3 | 0.9% |
| 载流子范围 | Theta [0.9831, 1.0410]（Lambda 4.1e-2） | rho [0.9990, 1.0441] | — |

2000 步窗口回归（`ax_pressure_dp_window.py --dt 2.5e-5`）：0.670 倍 Darcy（400 步 0.542 倍），
dth 误差 7.45e-9，无回退。剩余两处见 8.37.4。

### 8.37.6 修法后的窗口腿：dt = 2.5e-4（Lambda = 1.9）4000 步 = 0.786 倍 Darcy，检查项首次转绿

轴行修法同时消掉了此前 `dt = 2.5e-4` 腿的早期 NaN（修前 NaN@100）：

```
scripts/experiments/ax_pressure_dp_window.py --dt 2.5e-4 --steps 4000
  1.0 s 物理, Lambda = 1.925, 每步冲量 1.925/41 = 0.047 (门 0.25 内)
  dth_meas = 19.2523 (rel 7.45e-9)
  u_bulk   = 1.965e-4 LU = 7.86e-4 m/s vs 目标 1.0e-3  =>  0.786 倍
  WINDOWCHECK u_within_30pct = True   (首次转绿)
```

- 4000 步仍在缓升（每 100 步 +0.1%）；dt = 2.5e-5 腿 2000 步 0.670 倍只走了 0.05 s 物理。
- 结论修订：此前记的 0.63-0.74 "系统力因子" 主要是 **瞬态 + Brinkman 端效应**，不是力簿缺陷：
  40 格径向 A/B 里密度臂本身只有解析 Darcy 的 0.84（同长度、Brinkman 屏蔽长 sqrt(nu/beta) = 5 格），
  压力臂 0.786/0.84 = **0.94 倍密度臂**，与 3000 步产气 5.6%、10000 步 7.2% 的差一致。
- 单步冲量直测（`_tmp/ceff.py`，DC = 0、线性 Theta 斜坡 IC、u = 0）：读侧速度每步增 2.6e-3，
  而读侧显式加进平衡速度的 c = (1/3)dTheta/dz = 1.6e-3 ⇒ **读侧 c 是平衡速度的一部分，
  不是"净冲量"**；净驱动由碰撞不动点决定，所以不能把 2.6e-3 当力簿的实测值。这条留给下一轮
  （若要进一步提高到 1.00 倍，需要的是收敛步长/端效应，而不是再改力系数）。

### 8.37.7 轴行读取去竞态 + G7d 门 + 50 s 两臂 CLI 腿

修法第一版从 `v_raw[1, j][1]` 取行 1 的速度，但 `ab_macro_from_G` 是**单个并行 kernel**，
它同时写 `v_raw`，跨格读它是调度竞态（还会读到行 1 的钳位前值）。改为从 `G_buffer[1, j]`
直接算行 1 的轴向一阶矩：

```python
                _mz1 = 0.0
                for _k in ti.static(range(9)):
                    _mz1 += self.LBM.e9[_k][1] * self.LBM.G_buffer[1, j][_k]
                u0 = ti.Vector([u0[0],
                                _mz1 / (self.LBM.r_field[1] * self.LBM._p_eq_rho0),
                                0.0])
```

（`G_buffer` 由流送整遍写完再进 `ab_macro_from_G`，所以这是确定性读；Taichi 禁止 `@ti.func`
自我递归，所以不能直接递归调 `_macro_local(..., 1, j)`——试过，`RecursionError`。）

新增 **G7d** 两条门腿（`tests/axisym/test_ax_pressure_format.py`）：
1. `test_g7d_the_axis_row_axial_velocity_is_the_row_one_symmetry_value`：低拖曳夹具
   （`H1_DC = 1.0` ⇒ beta ~ 6e-5，一步内拖曳不动书），一步后断言轴行 `u_z` 与行 1 的
   `mz/(r1 n)` 差 ≤ 5%，且**朴素轴簿** `mz/(r0 n)` 至少大 15%（牙：退回旧式必红）。
2. `test_g7d_the_axis_read_does_not_race_on_v_raw`：源码牙（R62）——必须出现
   `_mz1 / (self.LBM.r_field[1] * self.LBM._p_eq_rho0)`，且不得再出现 `self.LBM.v_raw[1, j][1]`。

种回验证（R62）：把表达式乘 1.3 后 `pytest -k g7d` = **1 failed / 1 passed**；还原后
**2 passed**（4.29 s）。

去竞态后的行为与前一版一致（40 格 A/B：轴行 3.2535e-2 vs 密度臂 2.929e-2 = **1.11 倍**，
`bulk_mid` 2.4355e-2、`bulk_area` 2.2036e-2、Theta [0.9996, 1.04]），因此 25 s 的两臂产气表
（8.37.5，7.2%）继续有效。

50 s（20000 步）两臂 CLI 腿（`endTime: 50`、`arch: cpu`、`pressureEvolution: false`）：

| 量 | 压力臂 | 密度臂 |
|---|---|---|
| NaN 检查 | 0 行 | 0 行 |
| vmax | 0.1405 | 0.1156 |
| T_gas max [K] | 885.176 | 879.644 |

（两臂的 vmax 都从 25 s 的 ~0.06/0.05 涨到 ~0.14/0.12，是升温产气加速的物理趋势，不是发散；
比值 1.22 与 25 s 的 1.20 一致。）

## 8.38 第十三轮：精度窗口进 init 门 + 全时程 500 s 验收

### 8.38.1 两臂一致性随压力跨度的变化（实测，等温两臂腿）

压力臂（`eqSplit: pressure`）只有 Θ 一个簿，**没有密度臂自带的那个质量约束**（密度臂的 ρ 簿同时
是质量与状态方程）。因此即使每步冲量在稳定窗内，两臂的速度比也会随相对压力跨度
`Lambda = Theta_max - Theta_min` 变差。T879 方盒、等温、两臂同初值下的实测：

| Lambda = span/n | 场景 | 压力臂 / 密度臂 速度 |
|---|---|---|
| 0.019 | DT 2.5e-5，4000 步 | 1.00 |
| 0.19 | DT 2.5e-4，4000 步 | 1.03 |
| 1.925 | DT 2.5e-3，300 步 | **5.5** |

⇒ 旧的 `_PRESSURE_IMPULSE_MAX = 0.25`（8.33.2）只把**稳定性**写进契约；`Lambda ~ 1.9` 的腿
稳定但答错 5 倍。8.37.1/8.37.2 的轴行修法与 8.30 的隐式拖曳都不能消除这一项——它不是簿偏移，
而是动量方程里缺质量约束的后果。

### 8.38.2 精度窗口（新契约，R16）

`src/LBM/LBM_ax/_evolution.py` 新增类属性 `_PRESSURE_SPAN_MAX = 0.5`，在稳定冲量窗之后对
**同一 `span = Theta_max - Theta_min`** 再判一次：`span > 0.5` ⇒ `ValueError`
（文案点名 `Lambda = span/n`、等效 `dp`、`p'/P_ref = span/3`，并给三条出路：提高
`timeControl.DT`（`Lambda ~ dt^2`）、减小压降、留在密度臂）。物理读法：`P_ref = rho_ref*u_ref^2`，
`u_ref = dx/dt`，所以 `span = 3*p'/P_ref`。
- 只作用于 `eqSplit: pressure`；密度臂零改动（逐位不变）。
- 释放面（已测）：均匀簿永远过（span = 0，1.0/1e2/1e4/4.9e6 四档都跑）；T879 产气腿
  `Lambda ~ 0.19` 在窗内。

### 8.38.3 全时程验收：500 s / 200 000 步（压力臂 + 完整热解链）

夹具由 `scripts/experiments/ax_t879_pressure_arm_variant.py` 生成（文本外科，R50）：

```
python scripts/experiments/ax_t879_pressure_arm_variant.py \
    --end-time 500.0 --no-outputs --out _tmp/t879_leak_pressure_500.yaml
```

（T879 leak 族 + `eqSplit: pressure` / `eqRefDensity: 1.0`、`pressureEvolution: false`、
DT 2.5e-3、vtk/checkpoint/snapshot 间隔推出 endTime、`arch: cpu`）。脚本重生成的配置与本次
运行的配置语义一致（仅注释与输出路径不同），`load_config` 读出 `eqSplit=pressure`、
`eqRefDensity=1.0`、`endTime=500.0`。运行日志 `_tmp/run500u.log`（`python -u`，exit 0）。

| step | t (s) | total | vmax (LU) | Tmax (K) | NaN | finished |
|---|---|---|---|---|---|---|
| 200000 | 500.0025 | 200000 | 0.0638393 | 885.0183 | 0 | yes |

- 全程 **0** 个 NaN 标记、`LBM finished.` 存在；末帧 `vmax = 0.0638393`（0.3 限幅内）、
  `T_max = 885.018 K`（源项 879 K 的床层过冲，0.7%）。
- vmax 趋势：100 s 0.1133 → 150 s 0.1057 → 200 s 0.0916 → **250 s 0.0638 后平坦到 500 s**
  （0.06382–0.06384）。逐 100 步的记录里 `vmax >= 0.299` 只出现 1 次（step 97687，孤立采样尖峰）；
  但短腿实测（8.36/8.37）起步瞬态会撞 0.3 限幅，长跑日志从 100 s 起可查，所以"起步不撞限幅"
  不能从这份日志断言 —— 起步粗糙是已知点（下一轮：起动 ramp 或气体缓释）。
- 对照（同设置密度臂，50 s）：vmax 0.1156、Tmax 879.64 K；压力臂 0.1405 / 885.18 K ⇒ 速度 1.22 倍、
  温度 0.6%（该段热解产气量差 5.6–7.2%）。

### 8.38.4 状态

- 格式"完全可用"的判据已在**窗口内**成立：①全时程 200 000 步有限；②产气/温度与密度臂一致到
  0.6%/5.6%；③两臂速度比在 `Lambda <= 0.19` 处 <= 1.03；④越窗腿由 init 门响亮拒绝。
- 仍未覆盖（下一轮）：①窗口内中段 7–10% 的两臂速度差（指向径向几何簿）；②实验 TGA 曲线比对
  （实验数据尚未入户，`tests/docs/experiments/` 只有 benchmark 读数）。
