# TDW / 理想气体 EOS 诊断 + Stefan-flow 外流实现与对比

Date:.  Branch `develop` @ e215f939.
触发（用户原话）："好像目前 lbm ax 的 TDW 完全没生效。我们的 ax 一直是 incompressible
ideal_gas 没有实现，会不会影响温度和化学反应变化的热解仿真行为仿真不准？你看看怎样的
配置是最正确的 进行实现。并和之前的结果进行对比。看看是不是更接近 of/exp 的结果。"

## 0. 一句话

**TDW"没生效"的根因不是配置漏写，而是它在生产算例里不稳**：全 `configs/` 目录
`variableSoundSpeed` 命中数为 **0**（opt-in 开关从未被打开），且一旦打开，在生产配置本体
上 **step 200 即 NaN**。`eos: ideal_gas` 在 AB-strict 上**全链路惰性**（无核读它），
而工作区里那个未提交的"实现"分支是**坏的**（引用未定义的 `TF_physical`，令生产配置
**编译失败**）——已移除，生产配置恢复编译。
真正该做的是**产气外流（Stefan flow / blowing）**：本轮已实现（`basic.stefanFlow`），
10 000 步短腿实测到预期签名（`dwood +2.39`、`dtar −2.46` = 反应变慢、挥发分被带出），
600 s 生产腿双臂对比正在跑。

## 1. 诊断一：TDW 为什么"完全没生效"

| 检查 | 读数 |
|---|---|
| `grep variableSoundSpeed configs/` | **0 命中** ⇒ 没有任何配置打开它 |
| 打开后（生产配置本体，TRef=500 K） | **step 200 NaN**（见 §2） |
| 均匀 θ 契约（status 文档） | 通过（f64 地板 5.9e-8 / 1.48e-7） |
| 生产组合（darcy-high + 化学 + 开放 BC） | **NaN @200**（本轮） / @2500（status 文档 §3） |

⇒ "没生效"= **开关从未打开 + 打开了也不稳**。两条都与"配置写错"无关。

## 2. 诊断二：`ideal_gas` 为什么"没有实现"

1. **声明是惰性的**：`_config_loader.py:641-656` 把 `eos` 映射到 `lb.eos`，
   但 AB-strict 链路上**没有任何核读它**（只 SLBM 流送消费）。生产配置注释自述
   "400 步 A/B（INCOMPRESSIBLE vs IDEAL_GAS）rho/vmax/TF 逐位一致"。
2. **工作区里的未提交分支是坏的**（`git diff HEAD` 见到）：
   ```python
   elif ti.static(self.LBM.eos_is_ideal_gas()):
       T_phys = TF_physical(i, j) if self.temperature else 300.0   # <-- 未定义
       theta_rel = T_phys / self.T_ref                             # <-- AxialFlowSolver 无此属性
       rho_eq = self.rho[None] / ti.max(theta_rel, EPS)            # <-- 同上
   ```
   实测：`run_case(生产配置, steps=0)` → **`TaichiCompilationError` at `_flow.py:111`**。
   即**生产配置在那个分支上根本跑不起来**。
3. **且方法本身是已知地雷**：`ρ_eq = ρ_ref/θ` 属文献里 Filippova–Hänel 型
   "∂ρ/∂t 注入静止布居"，论文自述"density variation 不小时触发数值不稳定"，
   而本算例密度比 2.26（305→688 K）正落在该区间；它还违反质量守恒
   （`Σ feq = ρ_eq ≠ ρ`）并需要把标量归一化整体重基到 EOS
   （实测放宽 `_rho_phys` 作用域 ⇒ 核心高出炉温 78 K、te10 0.596×OF、char 0.783×OF）。
   ⇒ **已移除该分支**（`_flow.py` / `_core.py` 回归 HEAD 态），生产配置恢复编译并可步进
   （`u_max = 0.05`）。

## 3. 短腿 A/B：TDW / thermalPressure 在生产算例上不可用

仪器 `scripts/experiments/ab_tdw_idealgas_shortleg.py`（GBK-safe，新）。
基配置 = 生产配置本体；三变体 baseline / tdw / thermalP；每 200 步读
`T_c`、`TF_c`、`u_max`、`wood`、有限性；全输出通道关闭。

| 变体 | step 200 | 400 | 600 | 800 | 1000 | 结局 |
|---|---|---|---|---|---|---|
| baseline | 311 K / u 0.060 | 0.063 | 0.097 | 0.111 | 0.128 | **稳定** |
| **tdw** | **NaN** | — | — | — | — | **NaN @200** |
| **thermalP** | **NaN** | — | — | — | — | **NaN @200** |

⇒ 两条"温度→压强→流场"机制在生产组合里**都不可用**。这回答用户的第二问：
它们对精度的影响是"不可用"，不是"可忽略"——但既然不可用，也就无从"更接近 OF/exp"。
（与量级账本"热膨胀半边只有产气半边 0.108 %"同向 ⇒ **不是 EOS 问题**。）

## 4. Stefan-flow 外流实现（本轮新增）

**改了什么**（4 个文件，全部 opt-in，默认 `_stefan_on = False` ⇒ 归档腿逐位不变）：

| 文件 | 改动 |
|---|---|
| `LBM_ax/_core.py` | `self._stefan_on = False`、`self._stefan_vmax = 0.1`（lu，速度钳位） |
| `LBM_ax/_io.py` | `set_stefan_flow(enabled)` / `set_stefan_velocity(v)`（strict-AB 守卫 + 正值守卫） |
| `LBM_ax/_evolution.py` | `pyro_inject_and_reset_scalar_G` 注入核增 `ti.static(self._stefan_on)` 分支 |
| `config/_config_loader.py` | `basic.stefanFlow` / `basic.stefanFlowVelocity` 进 `_BASIC_KEYS` + 装载 |

**注入核新增的算术**（在既有的 `G_buffer += r*drho*w9` 之外）：
```
gr = (solid[i+1,j]-solid[i-1,j])*0.5 ; gz = (solid[i,j+1]-solid[i,j-1])*0.5
gm = sqrt(gr^2+gz^2)
u  = min(drho/max(gm,1e-3), vmax)                 # 局部质量守恒 drho*V=rho*u*A_exit
dir = -grad(solid)/|grad(solid)|                   # 多孔 -> 自由流体（sgn=0 时退回各向同性）
G_buffer += r*drho*w9[k]*(1 + 3*(e9[k].dir)*u)     # 一阶动量项
```
- **质量守恒**：`3*(e.u)` 对 `e` 是奇函数 ⇒ 新增项对质量矩贡献恰为 0，
  连续性账不动；动量账每格增加 `drho*u*dir`（新生气的出流速度）。
- **无梯度处安全**：`gm <= 1e-6` 时 `sgn=0` ⇒ 退化为原各向同性注入；
  钳位 `_stefan_vmax` 防止尖锐反应前沿（小分母）产出不稳定速度。

**物理对应**：OF 侧的 Stefan flow / blowing。量级账本
（`ax_idealgas_eos_literature.md` §4）：产气外流 = 强制流量的
0.13–0.38×且**逆流**，把颗粒对流 h 打到 19–32 %；缺了它 ⇒ 偏快 15–30 %。
解析对照门：`h_c = m''c_p/(exp(m''c_p/h_c0)-1)`。

## 5. 短腿 A/B：Stefan flow 确实生效

`scripts/experiments/ab_stefan_flow_shortleg.py`（10 000 步 = 50 s，每 2000 步一报）：

| step | dT_c | du_max | drho_max | **dwood** | **dtar** |
|---|---|---|---|---|---|
| 2000 | 0 | 0 | 0 | +3.7e-05 | −3.3e-05 |
| 4000 | 0 | 0 | 0 | +4.1e-03 | −1.4e-02 |
| 6000 | 0 | 0 | 0 | +7.9e-02 | −1.9e-01 |
| 8000 | 0 | 0 | 0 | +5.7e-01 | −9.2e-01 |
| **10000** | 0 | 0 | 0 | **+2.39** | **−2.46** |

**签名正确**：`dwood > 0`（木料消耗变少 ⇒ 反应变慢）+ `dtar < 0`（焦油被带出）
—— 正是 Stefan flow 的物理预期。`u_max`/`rho_max` 不动说明它没有破坏流场稳定性。

**一条仪器教训（已记）**：1000 步（5 s）窗口两臂**逐位相同**。诊断
（`scripts/experiments/diag_stefan_flow.py`）证明：`_stefan_on` 确实置 True、
`drho` 确实非零，但 311 K 下 Arrhenius `k1 ~ 3e-15` ⇒ 反应没启动 ⇒ 无气可输运。
**"两臂相同"的结论必须先证明被测机制有东西可作用**（仓规同族）。

## 6. 600 s 生产腿 A/B（进行中）

`scripts/experiments/ab_stefan_flow_fullleg.py {baseline|stefan} 600`，一臂一进程
（仓规：Taichi 场预算不允许同进程多求解器）。OF/exp 锚点（配置头 + Zuk 2022 §5.5）：

| 量 | 归档 baseline | OF full3D | Zuk 目标(688 K) |
|---|---|---|---|
| te10 | **352.8 s** | 369.7 s | 591 s |
| te50 | 261.1 s | — | — |
| char | 0.2135 | — | 0.27 |
| TS_c 峰 | 695 K | — | — |

读数落盘后回填本节（te10 / te50 / char / T_c(t) / wood-center）。

## 7. 登记 / 未做

1. **`_mrt_source_moments`（MRT 路径）与 `_thermal_pressure_acc` 未参与 Stefan flow**
   （本轮只改 BGK strict AB 注入路径；本算例 `collision: bgk`）。
2. **Stefan flow 未配守恒门**："注入的物种质量 = 表面排出的质量"未做逐项核算
   （已量 gas_pore / gas_free 存量差，见短腿脚本输出，但未做成门）。
3. **速度钳位 `_stefan_vmax = 0.1` 未标定**：量级账本的峰值表面速度 ~0.17 lu，
   钳位可能在该峰处介入；需标定（做法 = 打 `u` 场直方图 vs 钳位）。
4. `basic.stefanFlow` **未加常驻测试门**（本轮只做了探针级验证）。
5. 600 s 生产腿双臂**结果未回填**（在跑）。
