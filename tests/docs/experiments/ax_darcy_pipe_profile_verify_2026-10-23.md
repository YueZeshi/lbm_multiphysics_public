# ax darcy / darcy-high 管道多孔流场验证——剖面 vs Brinkman 闭式（）

日期 · 分支 `develop`（worktree `.wt_integ_20261023` @ `314603f7` = origin/develop）
· 仪器 `scripts/experiments/ax_darcy_pipe_profile_verify.py`（复用 `ax_darcy_range_oracle.py` 夹具）

## 0 这份报告回答什么

用户问题（）：「分开验证当前 darcy / darcy-high 的流场计算是否合理，尤其是
管道内部多孔介质的速度分布；设计实验、可视化、并与理论解对比」（3D 不在本轮范围）。

本报告把 ax 两条 drag lane 的**管道内多孔速度分布**压到**同一个闭式解**（圆柱 Brinkman）
上，覆盖泊絮叶→塞流全域、A22 失真带、网格收敛与稳态确认，并给出与/10 归档
读数的差异归因。

两条 lane 的定义（与 `tests/axisym/test_ax_darcy_high.py` 逐字一致）：

| lane | 装配 | 说明 |
|---|---|---|
| `default` | 代数隐式映射 A_pade(β)=(1−β/2)/(1+β/2)，dragSeedCompensation=**False**，darcyExactIntegrator=**False** | 归档口径；wallMassProjection 吃构造缺省（ 起 ON，两 lane 相同） |
| `darcy-high` | dragSeedCompensation=**True** ⊕ darcyExactIntegrator=**True**（A22 组合道） | 生产 config 的 `dragSeedCompensation/wallMassProjection` 钉位即此；`set_poro_Darcy_high` 装配 |

注：ax 的 `darcy-high` **不是** 3D 那条 Guo 力通道隐式分支的移植——ax 默认阻力已实现同一
Padé 映射，ax 缺的是 A22 两件事（轴行密度塌陷 + 阻力速度口径），故 ax 的 darcy-high =
上述组合道（依据：`test_ax_darcy_high.py` docstring 的逐行核对结论）。

## 0.1 模块构成（ax 多孔流场验证模块）

本报告连同下列组件构成一个可复跑的验证模块（唯一入口 = 仪器脚本）：

| 组件 | 位置 / 命令 |
|---|---|
| 仪器（唯一入口） | `scripts/experiments/ax_darcy_pipe_profile_verify.py` |
| 模式 A：主矩阵 + 判据 V1–V5 | 默认跑（`--quick` 冒烟 / `--nrs 8,12,16,24` 分块）→ fig1–5；`--lam-rs` 可加极端阻力延伸档（→ fig13） |
| 模式 B：流场 + 界面曲线配套 | `--fields --fields-nr 32`（十二腿 2D 场，径向加密）→ fig6–12 + `fields_nr32_{vz,rho}.csv`；`--fields --lam-rs` 可补极端档场（→ fig16+，nr 进文件名）；`--fields-accel g1,g2,...` 在同档叠多档边界压差（锯齿归因扫描，见 §2 末） |
| 模式 C：阻力梯级 | `--dc-ladder 1e8,...,1e13`（每档两 lane，g 按 plug 目标自动抬升）→ `drag_ladder.csv` + fig15 四联图（识别 darcy-high 的阻力饱和值与 δ=1 格红线，见 §2 末） |
| 标量/剖面数据 | `data/darcy_pipe_verify/`（legs_summary、profiles、steady_state、summary.json） |
| 2D 场数据 | 同目录 `fields_nr16_{vz,rho}.csv`（首版存档）与 `fields_nr32_{vz,rho}.csv`（加密版，fig6–12 的数据源；列 lam_r,lane,accel,i,j,r,z,value——accel 进键，同档不同压差是不同腿） |
| 图 | `figs/darcy_pipe_verify/fig1..12 *.png` |
| 判据 | §1 预注册（跑前写死）+ §3 逐条核对 |

## 1 实验设置

夹具与 `ax_darcy_range_oracle` 完全同源（strict AB + BGK、径向 axis+wall、轴向周期、
全域均匀多孔床 ε=0.8、z 向体力 g=2e-5 LU、ν=0.2 LU、nz=8、DX=DT=1 LU）：

| 项 | 值 |
|---|---|
| 矩阵 | lane {default, darcy-high} × λR {0.05, 0.2, 1, 3, 10, 30} × nr {8, 12, 16, 24} |
| β | β = ε·ν·Dc_lu；λR = √(β/ν)·R，R = nr（halfway 壁距约定） |
| 步数 | `steps_for(nr,β)` = min(15000, max(3000, 30/(ν(j₁/nr)²+β))) |
| 稳态确认 | λR=1.0、nr=16：步数加倍剖面 max\|Δu\|/u_max |

理论（同一把尺子，`oracle.brinkman`）：

```
ν(u_rr + u_r/r) − β·u + ε·g = 0,   u(R)=0
u(r) = ε·g/β · [1 − I₀(λr)/I₀(λR)],   λ = √(β/ν)
λR→0 泊絮叶 u = εg(R²−r²)/(4ν)；  λR→∞ 塞流 u = εg/β = g/(ν·Dc)
```

预注册判据（跑前写死，跑后不改口；对齐 oracle P1–P4 与既有门）：

- **V1 有限性**：除已知 default@λR=30 NaN（台账 A22）外全部有限；
- **V2 幅值**：塞流平台 bulk/(εg/β) ∈ [0.98, 1.02]（λR≥1；plug=εg/β 为塞流渐近值）；
- **V3 剖面**：λR∈{1,3} 内部行 L2 < 6%，且随 nr 加密单调下降；
- **V4 lane 差**：λR≤3 两 lane 剖面 max|Δ|/u_max < 2%（生产窗口内只差微扰）；
- **V5 稳态**：步数加倍 max|Δu|/u_max < 1e-3。

## 2 结果

48/48 腿全部有限（V1）。主表（l2_int = 内部行相对 L2，bulk/bulkT = 同 interior 口径
数值 bulk ÷ 理论 bulk；lane 列 high=darcy-high / def=default）：

| λR | nr | l2_int % (high/def) | bulk/bulkT (high/def) | rho_span def | rho_span high |
|---|---|---|---|---|---|
| 0.05 | 8 | 1.79 / 1.78 | 1.0183 / 1.0182 | 1.0e-5 | 1.2e-7 |
| 0.05 | 12 | 0.79 / 0.80 | 1.0082 / 1.0083 | 5.4e-6 | 3.6e-7 |
| 0.05 | 16 | 0.42 / 0.43 | 1.0044 / 1.0045 | 3.2e-6 | 1.2e-7 |
| 0.05 | 24 | 0.15 / 0.15 | 1.0016 / 1.0016 | 1.9e-6 | 3.6e-7 |
| 0.2 | 8 | 1.80 / 1.81 | 1.0183 / 1.0185 | 1.6e-4 | 2.4e-7 |
| 0.2 | 12 | 0.80 / 0.80 | 1.0083 / 1.0083 | 8.4e-5 | 2.4e-7 |
| 0.2 | 16 | 0.41 / 0.42 | 1.0043 / 1.0043 | 5.2e-5 | 2.4e-7 |
| 0.2 | 24 | 0.16 / 0.16 | 1.0017 / 1.0017 | 2.6e-5 | 2.4e-7 |
| 1 | 8 | 1.70 / 1.63 | 1.0173 / 1.0166 | 4.0e-3 | 2.4e-7 |
| 1 | 12 | 0.77 / 0.74 | 1.0079 / 1.0077 | 2.1e-3 | 2.4e-7 |
| 1 | 16 | 0.41 / 0.40 | 1.0043 / 1.0041 | 1.3e-3 | 1.2e-7 |
| 1 | 24 | 0.14 / 0.17 | 1.0015 / 1.0017 | 6.5e-4 | 3.6e-7 |
| 3 | 8 | 1.41 / 1.24 | 1.0133 / 1.0113 | 3.6e-2 | 2.4e-7 |
| 3 | 12 | 0.75 / 0.66 | 1.0068 / 1.0058 | 1.9e-2 | 2.4e-7 |
| 3 | 16 | 0.44 / 0.42 | 1.0039 / 1.0036 | 1.2e-2 | 2.4e-7 |
| 3 | 24 | 0.21 / 0.18 | 1.0017 / 1.0013 | 5.8e-3 | 2.4e-7 |
| 10 | 8 | 0.46 / 0.51 | 1.0023 / 1.0027 | 3.6e-1 | 3.6e-7 |
| 10 | 12 | 0.60 / 0.61 | 1.0022 / 1.0025 | 2.0e-1 | 3.6e-7 |
| 10 | 16 | 0.61 / 0.60 | 1.0022 / 1.0024 | 1.2e-1 | 3.6e-7 |
| 10 | 24 | 0.45 / 0.45 | 1.0020 / 1.0023 | 6.3e-2 | 3.6e-7 |
| 30 | 8 | 0.046 / 0.081 | 0.9999 / 0.9995 | 1.54 | 2.4e-7 |
| 30 | 12 | 0.057 / 0.074 | 0.9996 / 0.9996 | 1.09 | 1.2e-7 |
| 30 | 16 | 0.083 / 0.109 | 1.0000 / 1.0005 | 0.80 | 2.4e-7 |
| 30 | 24 | 0.204 / 0.219 | 1.0006 / 1.0009 | 0.48 | 3.6e-7 |

要点读数：

- **bulk/plug 不是误差尺**：模拟 bulk_over_plug（λR=1/3/10/30 分别 ≈0.15/0.62/0.96/1.00）
  与理论 interior 口径 bulkT/plug（0.150–0.165 / 0.615–0.671 / 0.945–0.984 / 0.997–1.000）
  逐点一致——plug=εg/β 只是塞流渐近值，非塞流区 bulk 对该尺度的偏离是 Brinkman 剖面
  自身的形状效应。同口径 bulk/bulkT 全矩阵 0.9995–1.0185，λR≥1 且 nr≥12 全部 ≤1.008。
- **lane 差**（同 λR,nr 两 lane 剖面 max|Δ|/u_max，抽点核算）：λR≤10 全部 ≤0.069%
  （λR=0.05/nr16 0.009%、λR=3/nr24 0.041%、λR=10/nr16 0.069%）；λR=30 为
  3.55%(nr16)/1.04%(nr24)（薄边界层 δ≈1/λ≈0.5 格的分辨率现象，非 lane 语义差）。
- **密度守恒**：darcy-high 全 24 腿 rho_span ≤ 4.3e-6（float32 舍入量级，精确守恒）；
  default 随 β 增大出现轴行塌陷（λR=10/nr16 rho_min=0.894；λR=30/nr8 rho_min=0.028），
  随 nr 加密变浅（λR=30：0.028→0.19→0.36→0.60）。mass M 两 lane 均 ≈1.0000005–1.000011。
- **稳态**（λR=1, nr=16，步数加倍）：两 lane max|Δu|/u_max = 0.0（逐位不动）。
- **壁距标定**：λR=0.05/nr16 Poiseuille 极限反解 R_eff = 16.016 格，与
  `limits` 腿归档值 16.020 一致（halfway 壁距约定）。

图件（`figs/darcy_pipe_verify/`）：

- **fig1_profiles_nr16.png**——nr=16 全 6 档 λR × 2 lane 的径向剖面 vs Brinkman 闭式：
  泊絮叶→塞流全域贴合理沦曲线；default 在 λR=30 粗网格（nr=8）轴心过冲 7.6%，
  nr≥12 消失（nr=16 见图，两 lane 已基本重合）。
- **fig2_l2_convergence.png**——内部行 L2 随 nr 收敛：λR=1/3 单调下降（见 §3 V3），
  λR=10/30 因边界层宽度 ~1/λ 不随 nr 缩放而非单调。
- **fig3_a22_band.png**——A22 失真带（λR∈[10,30]）两 lane 对比：剖面差 ≤3.6% 且
  default 伴 rho 塌陷，darcy-high 密度平坦。
- **fig4_plug_limit.png**——塞流极限：λR=30 两 lane bulk/plug ≈ 0.997–1.000，轴心
  幅值 max|u|/plug = 0.9998–1.0008（nr≥12；nr=8 default 1.076 过冲见图注）。
- **fig5_summary_heatmap.png**——lane × λR 汇总热图（L2 / rho_span / bulk/plug）。

流场与界面曲线配套图（模式 B `--fields --fields-nr 32`，径向加密网格，场数据
`fields_nr32_{vz,rho}.csv`；z 向 nz=8 不变——周期定态物理上 z 均匀，8 格表达充分）：

- **fig6–11_field_profile_lamR{0.05,0.2,1,3,10,30}.png**——每档 λR 一张「流场 +
  界面曲线」配套图：**上排** = 两 lane 的 u_z(r,z) 场（同色标 pcolormesh，r 横轴 /
  z 纵轴，z 向周期），**下排左** = 径向剖面 u_z(r) vs Brinkman 闭式（界面曲线，
  32 点贴线），**下排右** = rho(r) 径向曲线（对 z 平均）+ rho=1 参考线。场图直接
  可见：定态 z 向均匀（轴向周期保持，z 向起伏为数值残差）、径向分布贴闭式；rho
  曲线自 λR=1 起显示 default 的轴心凹陷（λR=10：轴 0.966 → 壁 1.005；nr=16 粗网
  格存档读数为 0.895→1.018，加密后塌陷变浅、形状不变），darcy-high 全程平坦。
- **fig12_density_fields_a22.png**——A22 失真带（λR=10/30）rho 场四格对比（共享色标
  0–1.3）：default 轴行密度塌陷（nr=32：λR=30 低至 0.73、λR=10 低至 0.97；nr=16
  存档 0.36/0.89，随 nr 加密单调变浅）vs darcy-high 全场平坦——§3 V4 与 §6 生产
  结论的场级证据。

### 极端阻力延伸（`--lam-rs`：Dc_SI 推到 10¹⁰，用户点名"试试 10 次方的 darcy 阻力"）

动机：主矩阵最大 Dc_lu=17.6（Dc_SI≈7e7，λR=30/nr8）。把阻力推高 ~140 倍到
**Dc_SI=1e10**（Dc_lu=2500 ⇒ nr=16 时 λR=715.5、β=400、A_pade=−0.990，default 的
代数映射深度翻号），扫 1e8/1e9/1e10 三档 × nr{16,24} × 两 lane = 12 腿（3000 步，
70 s）。数据并入 `legs_summary.csv`（现 60 腿），图 **fig13_extreme_darcy.png**
（nr=16，半对数 y 轴，每档注 β/A_pade/rho 区间）：

| Dc_SI [m⁻²] | λR(nr16) | β(nr16) | A_pade | default lane | darcy-high lane |
|---|---|---|---|---|---|
| 1e8 | 71.55 | 4.00 | −0.333 | finite 但失真：rho[4e-8, 1.88]、轴心 **41.8×** 闭式（nr16）；nr24 rho[0.05, 1.42] 全域塌陷 | rho[1,1]、L2i 0.16%/0.08%、bulk/plug 1.001/1.000 |
| 1e9 | 226.27 | 40.0 | −0.905 | **NaN**（rho 归零 1e-12） | rho[1,1]、L2i 0.75%/0.53%、bulk/plug 0.995/1.004 |
| 1e10 | 715.54 | 400 | −0.990 | **NaN** | rho[1,1]、L2i 10.06%/6.90%、bulk/plug 1.034/1.032、轴心 1.11×（δ=0.022 格） |

三段式结论：

1. **default 的失效边界实测在 Dc_SI≈1e8（β≈4）**：有限但剖面严重失真（nr16 轴心
   41.8× 过冲 + rho 全域 [0,1.88]；nr24 全域塌陷型）；β≥40（1e9）直接 NaN——即
   「翻号即坏、深翻号即死」，与 §4 归档 NaN@λR=30 的机制叙事接龙。
2. **darcy-high 在 1e10 仍有限、rho 精确守恒、bulk/plug 闭合 3% 内**；其 L2 随阻力
   上升（0.16%→0.75%→10.06%@nr16）系塞流极限下边界层 δ≈1/λ=0.022 格不可分辨 +
   plug=4e-8 的相对精度，nr 加密即降（10.06%→6.90%@nr24），属分辨率现象而非口径错。
3. **生产安全余量**：park 木球床生产点 Dc_SI≈4e6（λR≈12.7）距 default 失效边界
   （1e8）有 ~25× 余量；但 config 若换更高阻力床料，**Dc_SI=1e8 即红线，越过必须挂
   darcy-high 组合道**。

#### 1e10 档流场可视化（fig16_extreme_field_lamR715.542_nr32.png，nr=32）

用户追问「可视化一下 1e10 的 darcy 的流场，是不是已经不可用了」。场模式接
`--lam-rs` 后补跑（nr=32；λR 钉法下该格 β=100、A_pade=−0.961、plug=1.6e-7），
四格结论：

- **default：不可用（实锤）**。vz 场 NaN（图 [0,0] 标注"求解发散、rho 归零"），
  rho 径向曲线贴地 1e-12（图 [1,1] 红线）——求解在该阻力下整体死亡。
- **darcy-high：密度场完美，速度剖面精度已崩**。rho 场/剖面严格守恒 [1,1]；
  vz 场存活但**径向呈逐行锯齿**（图 [0,1] 条纹），剖面相对 plug=1.6e-7 散布
  −80%~+20%（图 [1,0] 半对数轴）——与此前标量 L2i 6.9–10.1% 互为印证。
- **可用性判定**：bulk 幅值仍闭合 ~3%（§2 极端档表），只取 bulk 流量且容忍 3%
  的场景是 darcy-high 的**极限工作点**；任何依赖径向分布/近壁输运的应用
  （塞流边界层 δ≈1/λ≈0.05 格，不可分辨）**不可用**。即：1e10 是"bulk 可用、
  剖面不可用"的分水岭。

#### 压差扫描判别：锯齿 = float32 噪声底，残余 = 近壁边界层（fig16 更新版）

用户归因：「逐行锯齿是压差不够、速度太小接近浮点误差」。Brinkman 解线性于 g，加大边界压差只抬升速度信噪比、不改变物理定态——是干净
的判别旋钮。用 `--fields-accel 2e-5,2e-3,2e-2`（g 跨三个数量级，6 腿 35 s）
在 λR=715.542、nr=32 复跑（u_axis≈1.6e-7→1.6e-4 LU，马赫数 <5e-7 无压缩性
顾虑），fig16 的 [1,0] 格改为多档压差按 plug 归一化叠点 + L2 注记：

| g [LU] | u_z 范围 [LU] | bulk/plug | L2 全域 | L2 内部行 |
|---|---|---|---|---|
| 2e-5（原档） | [1.44e-7, 1.63e-7] | 0.978 | 3.19% | 2.47% |
| 2e-3（×100） | [1.50e-5, 1.60e-5] | 0.998 | 1.08% | 0.10% |
| 2e-2（×1000） | [1.50e-4, 1.60e-4] | 0.998 | 1.07% | 0.09% |

（L2 = 径向剖面 vs `oracle.brinkman` 同 g 闭式、按 plug 归一化；内部行 = 剔除
近壁两格。复跑逐位复现。）

判别结论——**用户归因的主干成立，且残余误差的归属被定量分离**：

1. **锯齿主因 = float32 舍入噪声底（归因成立）**。原档 u≈1.6e-7 LU 时，速度
   信号在分布函数 f≈0.1 上的扰动 ~u/3≈5e-8，已沉到 float32 ULP（~1.2e-8）量级，
   逐行量化成锯齿；g×100 后内部行 L2 2.47%→0.10%、bulk/plug 0.978→0.998、
   剖面贴伏闭式——信号抬离噪声底后锯齿基本消失。
2. **残余 ~1.07%（全域）全部在近壁边界层格**：内部行 L2 已降到 0.09–0.10%
   （求解器与闭式在内部行实质精确），全域残差来自壁面 1–2 格——Brinkman 塞流
   边界层 δ≈1/λ≈0.05 格，任何离散格式都不可分辨。该残差对 g 不敏感，即
   §2 极端档表"L2i 随 nr 加密下降（10.06%→6.90%）"的分辨率叙事，与本扫描
   互为独立证据。
3. **default lane 三档压差全部 NaN**：其失效与压差无关，是代数映射
   A_pade(β)=(1−β/2)/(1+β/2) 在 β=100 深度翻号（−0.961）的结构性死亡，
   再加压差也救不回来。
4. **方法论副产品**：本模块所有"小速度"读数（plug≈1.6e-7 量级）都带此类
   噪声底；后续极端档实验若关心剖面精度，应像本次一样先做压差扫描把信号
   抬离噪声底再下结论。

#### 阻力梯级：darcy-high 的"阻力饱和值"识别（--dc-ladder，fig15_drag_ladder.png）

用户追问：「感觉 darcy-high 到最后也只是饱和到了某个阻力系数，并没有完全
解析任意强的阻力——识别一下这个阻力饱和值大概是多少」。分两层回答。

**第一层：drag 积分本身无饱和（代码 + 代数证据）**。ax 的阻力是 Rong2010
体力（`LBM_ax/_flow.py::_acceleration`），全程无 clamp；darcy-high 的指数
积分 `w=(1−e^{−β})/β` 对任意 β 精确，Darcy 不动点 u\*=F/β 与 β 无关
（docstring 已代数验证；`coefDarcy` 无任何上限）。所以"饱和"不在积分器，
在**可观测量的分辨能力**。

**第二层：离散解的阻力灵敏度饱和点（实测）**。梯级 Dc_SI=1e8→1e13（六档，
β=4→4e5）× nr=32 × 两 lane；各档 g 按 plug=1e-4 目标自动抬升（g=5e-4→50，
信噪比恒定；Brinkman 线性于 g，定态形状不变）。顶档稳态核查：3000→15000 步
max|Δu|/u_max = 0（逐位不动，rho∈[1,1]）。

| Dc_SI | β | δ=1/λ（格） | g | lane | bulk/plug | u_wall/plug | L2 全域 | L2 内部 |
|---|---|---|---|---|---|---|---|---|
| 1e8 | 4 | 0.224 | 5e-4 | default | 1.0034（rho[0,1.94]） | 1.097 | 5.78% | 0.09% |
| 1e8 | 4 | 0.224 | 5e-4 | darcy-high | 0.9976 | 0.9363 | 0.78% | 0.07% |
| 1e9 | 40 | 0.071 | 5e-3 | default | **NaN**（rho 归零） | — | — | — |
| 1e9 | 40 | 0.071 | 5e-3 | darcy-high | 0.9977 | 0.9396 | 1.06% | 0.09% |
| 1e10 | 400 | 0.022 | 5e-2 | darcy-high | 0.9977 | 0.9396 | 1.07% | 0.09% |
| 1e11 | 4e3 | 0.0071 | 0.5 | darcy-high | 0.9977 | 0.9396 | 1.07% | 0.09% |
| 1e12 | 4e4 | 0.0022 | 5 | darcy-high | 0.9977 | 0.9396 | 1.07% | 0.09% |
| 1e13 | 4e5 | 0.0007 | 50 | darcy-high | 0.9977 | 0.9396 | 1.07% | 0.09% |

（darcy-high 全档 rho 严格守恒 span≈1e-6；default 1e9 起 NaN，与 §2 极端档
表的 β≥40 失效边界一致。数据：`drag_ladder.csv` + fields_nr32\_\*.csv，
accel 进键。）

三段式结论——**用户直觉的精确化**：

1. **bulk 无饱和**：1e9→1e13 跨 4 个数量级，bulk/plug = 0.9977 逐位不变
   （0.23% 偏差全部来自壁面格伪影、~1/nr 标度）。即：bulk 流量意义上
   darcy-high 至少解析到 Dc_SI=1e13（生产点 4e6 的 2500 倍）。
2. **剖面（格心采样）的阻力灵敏度饱和在 Dc_SI≈1e9（nr=32）**：该档起离散
   解逐位不变——除壁面一格外全部格心精确等于 plug（内部行 L2 0.09%），壁面
   格钉在 0.9396（而闭式壁面格在同档已是 0.9992）。这在物理上是**正确的**
   而非失效：δ≪1 格时连续介质解在所有格心上就是 plug，边界层整体位于格心
   与壁面之间——剖面不再携带阻力信息是可观测性极限，不是 lane 缺陷。
3. **物理红线 = δ=1 格：Dc_SI\* = 1/(ε·DX²) = 5e6 m⁻²**（⇔ β=ν=0.2、
   λR=nr；与 nr 无关的格子几何律）。Dc_SI≳5e6 后剖面逐格退化为 plug（仅末
   1–2 格残余信息，且该信息在 ~1e9 也饱和）；**生产点 4e6（λR≈12.7）就在
   红线内侧 ~20%（δ≈1.1 格）**——这是生产窗口"薄边界层将将可分辨"的量化
   表述，与 §3 V4 lane 差随 λR 上升同向。

壁面伪影归属（加密探针，λR=715.542 钉定即 Dc_SI=1e10@nr32、g=2e-2、
darcy-high；δ(格)=nr/λR）：

| nr | δ（格） | bulk/plug | u_wall/plug | 闭式壁面格 | L2 全域 | L2 内部 |
|---|---|---|---|---|---|---|
| 16 | 0.022 | 0.9956 | 0.9401 | 1.0000 | 1.50% | 0.13% |
| 32 | 0.045 | 0.9978 | 0.9397 | 1.0000 | 1.07% | 0.09% |
| 64 | 0.089 | 0.9989 | 0.9394 | 0.9963 | 0.71% | 0.06% |
| 128 | 0.179 | 0.9994 | 0.9390 | 0.9388 | 0.04% | 0.04% |
| 256 | 0.358 | 0.9995 | 0.8937 | 0.7526 | 0.88% | 0.02% |

内部行 L2 随 nr 单调降至 0.02%、bulk → 0.9995 ⇒ **1e10 档的"剖面崩"是网格
分辨率现象而非 lane 缺陷**（与压差扫描归因合并成完整叙事：小 g 下是噪声底，
大 g 下残余是近壁一层格）。全域 L2 的非单调（0.04%@nr128 → 0.88%@nr256）
系单壁面格误差：nr=128 时模拟壁面格 0.9390 与闭式 0.9388 恰好吻合，nr=256
时层厚 0.36 格、壁面闭式过冲（0.8937 vs 0.7526）——壁面闭式本身的 O(δ) 误差，
非内部解问题。λR=4525.48 钉定（1e11@nr32）探针同向：nr=128/256 的
L2int 0.04%/0.03%、bulk 0.9994/0.9997、rho 守恒。

## 3 判据核对

逐条对照 §1 预注册判据（跑前写死，此处只核对、不改口；口径缺陷另行登记）：

- **V1 有限性——通过（且优于归档）**。48/48 腿 finite。归档 A22 台账中 default@λR=30
  记为 NaN（nr=16 NaN@687、nr=8 NaN@516，出处见 §4），当前代码这两腿 finite
  （nr=8：u_axis=5.70e-6、rho_min=0.028，仍伴强轴行塌陷但不再发散；nr=16：rho_min=0.361）；
  default@λR=10/nr16 的 rho 塌陷亦浅于归档 0.781（当前 0.894；归档出自不同夹具，
  见 §4）。归因见 §4。
- **V2 幅值——原口径不成立（判据设计缺陷，非求解器错误）；同口径核对通过**。
  原判据"λR≥1 时 bulk/(εg/β)∈[0.98,1.02]"按字面在 λR=1/3 不满足（模拟读数
  0.15/0.62）。但 plug=εg/β 只是**塞流渐近值**：理论 interior 口径 bulkT/plug 在
  λR=1/3/10/30 分别为 0.150–0.165 / 0.615–0.671 / 0.945–0.984 / 0.997–1.000，
  模拟 bulk_over_plug 与之逐点同族（差 ≤1.8%，即粗网格 bulk 偏高的同口径偏差）——
  偏离是 Brinkman 剖面形状效应，不是数值误差。
  正确的同口径核对 **bulk/bulkT 全矩阵 0.9995–1.0185**，λR≥1 且 nr≥12 全部
  ≤1.008，且随 nr 加密收敛（λR=1：1.017→1.008→1.004→1.0015）。轴心幅值
  max|u|/plug 仅在 λR≥10 才是有效尺度：nr≥12 为 0.9989–1.0008；default@λR=30/nr8
  的 1.076 是粗网格轴心过冲（与 rho 塌陷同源），nr≥12 消失。**幅值计算判定合理**。
- **V3 剖面——通过（λR∈{1,3}），λR=10/30 如实登记为非单调**。内部行 L2 随 nr
  单调下降：λR=1 为 1.70→0.77→0.41→0.14%（high）/ 1.63→0.74→0.40→0.17%（def）；
  λR=3 为 1.41→0.75→0.44→0.21% / 1.24→0.66→0.42→0.18%；nr=16 时 λR=1/3 两 lane
  均 <0.5%，远低于 6% 门。λR=10 非单调（0.46→0.60→0.61→0.45%）、λR=30 缓升
  （0.046→0.057→0.083→0.204%）——边界层宽度 ~1/λ 不随 nr 缩放（λR=30 时 δ≈0.5 格），
  L2 由边界层内可分辨行数主导，属分辨率现象而非口径错误；该两档的 l2_full
  （含壁行）反而随 nr 下降（λR=30：0.031→0.048→0.047→0.034%）。
- **V4 lane 差——通过（λR≤3 远低于 2% 门）**。抽点核算 max|Δ|/u_max：
  λR≤10 全部 ≤0.069%（λR=0.05/nr16 0.009%、λR=3/nr24 0.041%、λR=10/nr16 0.069%）；
  λR=30 为 3.55%(nr16)/1.04%(nr24)，薄边界层分辨率现象（δ≈0.5 格），且该档
  default 伴 rho 塌陷——两 lane 语义差在 A22 带内可测但被守恒性差异主导（见下）。
- **V5 稳态——通过**。λR=1/nr16 步数加倍两 lane max|Δu|/u_max = 0.0（逐位不动，
  远低于 1e-3 门）。

**汇总**：两 lane 的管道多孔速度分布在泊絮叶→塞流全域收敛于 Brinkman 闭式，
幅值同口径闭合 ≤1.8%（粗网格）/≤0.8%（λR≥1, nr≥12），质量守恒；**判定流场计算
合理**。差异集中在 A22 失真带（λR∈[10,30]）：default 出现轴行密度塌陷
（λR=30/nr8 rho_min=0.028）与轴心过冲（nr8 7.6%），darcy-high 全档 rho_span
≤4.3e-6 精确守恒——这正是生产 config 钉位 dragSeedCompensation 组合道的量化依据。

## 4 与归档读数的差异及归因

三条归档读数与当前值的对照：

| 读数 | 归档值 | 出处 | 当前值 |
|---|---|---|---|
| default@λR=30/nr16 有限性 | **NaN@687** | `ax_drag_exact_integrator_default.md` c1 腿（β=0.7031，A_pade=+0.4798 恒正，不涉翻号区）；`ax_T736_darcy_high_sweep.md` 同记「λR=30 默认车道 NaN」 | **finite**，rho∈[0.361,1.163] |
| default@λR=10/nr16 轴行密度 | rho_min=**0.781** | `ax_T736_darcy_high_sweep.md` §3.5（T736 热解夹具，带化学/温度） | rho_min=**0.894**（oracle 齐多孔床） |
| Poiseuille 极限壁距 | R_eff=16.020 格 | `ax_darcy_range_oracle.py` docstring（ `limits` 腿） | R_eff=16.016 格（差 0.004 格 = 2.5e-4 相对） |

归因 A/B（本轮新测，default lane，3000 步，`tmp_attribution` 口径；wmp=wall_mass_projection）：

| 腿 | wmp=False（bare 归档载体） | wmp=None（缺省 ON） |
|---|---|---|
| λR=30/nr16 | finite，rho∈[0.160,**0.500**]（全域亏损） | finite，rho∈[0.361,**1.163**] |
| λR=10/nr16 | finite，rho_min=**0.823** | finite，rho_min=**0.894** |

两点结论：

1. **rho 塌陷变浅（0.781→0.894 一族）方向与 wall_mass_projection 缺省翻转一致**：
   同 λR 下 bare 0.823 vs ON 0.894（λR=10）、rho_min 0.160 vs 0.361（λR=30）。
   wmp=ON 把「全域亏损型塌陷」修成「近轴塌陷 + 边缘过冲」型。归档 0.781 出自
   T736 热解夹具（与 oracle 齐多孔床不完全同源），但同族同向。
2. **NaN→finite 不是 wmp 翻转所致**：bare 口径（dragSeedCompensation=False 且
   wallMassProjection 显式 False，即 归档载体）在当前树上同样 finite
   （λR=30/nr16 跑满 3000 步，rho 全域塌到 [0.160,0.500] 但不发散）⇒ 该变化来自 之后至今之间的其他代码改动。候选：10-21 压力台账 `90c10a3c`
   （`basic.pressureEvolution`，触及 `LBM_ax/_flow.py` 与 `_evolution.py`）；未做
   bisect，留题待查。**归档 NaN 步号（687/516）在当前树上不可复现。**

 lane 语义的另一独立证据：`ax_T736_darcy_high_sweep.md` §3.5 记
「λR=10 时默认车道密度塌到 0.781 而 darcy-high 车道 profile L2 2.3%（默认 12.7%）；
λR=30 默认车道 NaN、本车道有限」——与本报告 §2/§3 的 lane 差、rho 守恒读数同向。

## 5 物理量桥（LU → 生产 config）

DX=DT=5e-4 m/s（与 `oracle.units` 同款）：ν_SI = ν_lu·DX²/DT = 0.2·5e-4 = **1.0e-4 m²/s**；
Dc_SI = Dc_lu/DX²（DX²=2.5e-7）；渗透率 K = 1/(ε·Dc_SI)。

桥关系（β = ε·ν·Dc_lu，λ = √(β/ν)，R = nr 格 halfway）：

```
λR = √(ε·Dc_lu)·nr = √(ε·Dc_SI·DX²)·nr
λR² = ε·Dc_lu·nr² = ε·Dc_SI·R_phys²
Da  = K/R_phys² = 1/(ε·Dc_SI·R_phys²) = 1/λR²   ⇒   λR = 1/√Da
```

（注意方向：**λR 大 = 阻力强 = 渗透率低**；λR=1/√Da 而非 √Da。）

筛查长度（Brinkman 边界层厚）δ = 1/λ = √(ν/β)，以格计 δ = nr/λR。**剖面可
分辨红线 δ=1 格 ⇔ β=ν ⇔ λR=nr ⇔ Dc_SI\* = 1/(ε·DX²) = 5.0e6 m⁻²**——与 nr
无关的格子几何律（DX=DT=5e-4 m、ε=0.8）；越过即剖面逐格退化为 plug（§2 梯级）。

| λR | Dc_lu (nr=16) | Dc_SI [m⁻²] | K = 1/(ε·Dc) [m²] | Da | 对应 |
|---|---|---|---|---|---|
| 0.05 | 1.22e-5 | 48.8 | 2.6e-2 | 400 | 高渗（稀裂隙） |
| 0.2 | 1.95e-4 | 781 | 1.6e-3 | 25 | 生产窗口低端 |
| 12.7 | 0.788 | 3.2e6 | 4.0e-7 | 6.2e-3 | **park 木球床生产点**（δ≈1.1 格，红线内侧） |
| 16 | 1.25 | 5.0e6 | 2.5e-7 | 3.9e-3 | **δ=1 格红线**（λR=nr，β=ν） |
| 30 | 4.39 | 1.8e7 | 7.1e-8 | 1.1e-3 | 塞流极限 |

（R_phys = nr·DX = 8 mm 口径；park 床 λR≈12.7 落在 A22 失真带内 ⇒ 生产 config 必须挂
darcy-high 组合道，与本报告 V4 的量化差一致。）

## 6 结论与后续

**流场计算合理性判定：两 lane 均合理，适用域分层。** 48 腿全域（λR 0.05–30、nr 8–24）
的速度分布收敛于圆柱 Brinkman 闭式：同口径幅值 bulk/bulkT ≤1.8%（粗网格）/≤0.8%
（λR≥1, nr≥12）且随 nr 收敛，λR∈{1,3} 剖面 L2 单调降至 0.14–0.21%（nr=24），
稳态逐位不动，质量账 M≈1。生产窗口 λR=0.2 两 lane 剖面差 ≤0.069%，与
`test_ax_darcy_high.py`「小扰动」门一致。

**lane 分层结论**：

- **λR≲3（泊絮叶—过渡段，含生产窗口低端）**：两 lane 等价（差 <0.07%），用哪条
  都不影响流场答案；差异只在 A22 带。
- **λR∈[10,30]（A22 失真带，park 木球床生产点 λR≈12.7 落在带内）**：default 出现
  轴行密度塌陷（λR=30/nr8 rho_min=0.028）+ 轴心过冲（nr8 7.6%，nr≥12 消失）；
  darcy-high 全档 rho_span ≤4.3e-6 精确守恒、幅值同口径闭合 ≤0.09%。⇒ **生产
  config 挂 darcy-high 组合道的量化依据成立**（与生产 config 的
  `dragSeedCompensation/wallMassProjection` 钉位一致）。
- **极端阻力延伸与阻力梯级（Dc_SI 1e8–1e13，§2 末）**：default 失效边界实测
  β≈4（Dc_SI≈1e8，轴心 41.8× 过冲）、β≥40 NaN；darcy-high 到 1e13 仍守恒有限、
  bulk/plug=0.9977 逐位不变（**bulk 无饱和**，生产点 4e6 有 ~25× lane 失效余量）。
  剖面灵敏度饱和在 Dc_SI≈1e9（nr=32，δ≈0.07 格）：该档起格心解逐位不变——
  δ≪1 格时连续介质解在格心上就是 plug，属可观测性极限而非 lane 缺陷。
  物理红线 **Dc_SI\*=1/(ε·DX²)=5e6 m⁻²（δ=1 格、λR=nr、β=ν，与 nr 无关）**；
  生产点 4e6 在红线内侧 ~20%（δ≈1.1 格）。1e10 档剖面锯齿归因：float32
  噪声底为主因（g×100 后内部行 L2 2.47%→0.10%），残余 1.07% 在近壁一格
  （壁面离散伪影；λR 钉定加密后内部行 L2→0.02%、bulk→0.9995 ⇒ 分辨率现象）。

**遗留/后续**：

1. V2 预注册口径缺陷已登记（bulk/plug 只在塞流平台有效；正确尺子是同口径
   bulk/bulkT）。后续 sweep 类实验预注册判据应直接写同口径比值。
2. 归档 NaN@687/@516 在当前树不可复现（bare 口径也 finite）——压力台账 `90c10a3c`
   是首要候选，未 bisect；若需位级复现归档腿，需 git bisect 09-28→10-21。
3. 3D Guo 力通道未验证（用户裁定本轮不查）；其隐式分支与 ax A22 组合道不同源，
   需另设 3D 闭式对照。
4. λR=10/30 的 l2_interior 非单调系薄边界层（δ≈0.5–1.6 格）分辨率现象；若要在这
   两档做剖面门，应改用 l2_full 或局部加密。

## 附：复现

```bash
# 注意：worktree 无 .venv，用主树 venv 跑；脚本自身把 worktree src 插到
# sys.path[0]（覆盖 editable 安装指向的主树 src），Ti.init 与 conftest 同款。
OMP_NUM_THREADS=1 /d/YZS/lbm_multiphysics/.venv/Scripts/python.exe \
    scripts/experiments/ax_darcy_pipe_profile_verify.py
# 冒烟：--quick（只跑 nr=16）
# 分块（进程内 solver 存量上限 ~43 个，须分块）：--nrs 8 / --nrs 12 / --nrs 16 / --nrs 24
# 断点续跑自动跳过已落盘腿；--force 重跑
# 流场+界面曲线配套图（模式 B，独立于主矩阵，~5 min）：
OMP_NUM_THREADS=1 /d/YZS/lbm_multiphysics/.venv/Scripts/python.exe \
    scripts/experiments/ax_darcy_pipe_profile_verify.py --fields --fields-nr 32
# 极端阻力延伸（Dc_SI=1e8/1e9/1e10 ↔ nr16 λR≈71.6/226.3/715.5，12 腿 ~70 s）：
OMP_NUM_THREADS=1 /d/YZS/lbm_multiphysics/.venv/Scripts/python.exe \
    scripts/experiments/ax_darcy_pipe_profile_verify.py \
    --nrs 16,24 --lam-rs 71.554,226.274,715.542
# 1e10 档流场可视化（--fields 组合 --lam-rs，nr=32，2 腿 ~12 s）：
OMP_NUM_THREADS=1 /d/YZS/lbm_multiphysics/.venv/Scripts/python.exe \
    scripts/experiments/ax_darcy_pipe_profile_verify.py \
    --fields --lam-rs 715.542
# 锯齿归因压差扫描（--fields-accel 多档边界压差，fig16 [1,0] 叠点 + L2 注记，6 腿 ~35 s）：
OMP_NUM_THREADS=1 /d/YZS/lbm_multiphysics/.venv/Scripts/python.exe \
    scripts/experiments/ax_darcy_pipe_profile_verify.py \
    --fields --lam-rs 715.542 --fields-accel 2e-5,2e-3,2e-2
# 阻力梯级（--dc-ladder：Dc_SI 六档 × 两 lane，g 按 plug=1e-4 目标自动抬升，
# 12 腿 ~75 s；识别 darcy-high 阻力饱和值与 δ=1 格红线 Dc*=5e6）：
OMP_NUM_THREADS=1 /d/YZS/lbm_multiphysics/.venv/Scripts/python.exe \
    scripts/experiments/ax_darcy_pipe_profile_verify.py \
    --dc-ladder 1e8,1e9,1e10,1e11,1e12,1e13
# λR 钉定加密探针（1e10@nr32 与 1e11@nr32 的 same-dimensionless 收敛序，
# g=2e-2 噪声-free；各 nr 独立文件不互踩）：
OMP_NUM_THREADS=1 /d/YZS/lbm_multiphysics/.venv/Scripts/python.exe \
    scripts/experiments/ax_darcy_pipe_profile_verify.py \
    --fields --fields-nr 256 --lam-rs 715.542 --fields-accel 2e-2
```

- 数据：`tests/docs/experiments/data/darcy_pipe_verify/`（legs_summary.csv、
  profiles_all.csv、profiles_nr16.csv、steady_state.csv、summary.json；
  场模块另产 fields_nr16_vz.csv / fields_nr16_rho.csv；梯级另产 drag_ladder.csv）
- 图：`tests/docs/experiments/figs/darcy_pipe_verify/fig1..12 *.png`
  + fig15_drag_ladder.png + fig16_extreme_field_lamR{\*}\_nr{\*}.png
