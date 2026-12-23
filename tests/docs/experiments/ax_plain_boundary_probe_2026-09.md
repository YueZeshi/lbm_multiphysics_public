# plain（Zhou2008）格式边界探针：实测边界图（）

问题："按推导 plain 可以正确计算——多测测，看它的格式边界在哪里。"
方法：四组探针（`_tmp/plain_boundary_probe.py` / `plain_boundary_probe2.py`），
plain 与 strict 同夹具对照。网格 nr=40/nz=20、ν=0.2、dx=dt=1（验收配置）。

## 边界图（实测）

| 维度 | 边界 | 性质 | 证据 |
|---|---|---|---|
| streaming | 仅 AB；AA 直接 ValueError | **硬守卫**（构造期拒绝） | set_plain_flow 守卫 + 既有测试 |
| 碰撞 | 仅 BGK；MRT ValueError | **硬守卫** | 同上 |
| 多孔 | 不支持；poro ValueError | **硬守卫**——耦合热解算例（poro）因此**构造都不过** | 同上 |
| 温度/化学 | **无守卫**，可构造但零验证 | 未标定区域 | T1' |
| 马赫数 | 干净到 **VELOCITY_LIMIT=0.3 钳制**（Ma≈0.52）；两格式同 | 共享边界，优雅退化 | T3/T3b：F 扫到 1.5e-4，umax=0.3000 处 R² 仍 1.000000，umax 误差 plain +2e-4 / strict +6e-4 |
| 轴向 wall | **未复现为 plain 特有缺陷**：闭盒+体力下两格式行为逐位同（速度同速率积累；不可压 eos 无法形成静水梯度 ∂zρ=3a/c_s²，实测 0） | 共享 eos/BC 边界 | T2 |
| **瞬态径向质量再分配** | **plain 棘轮 +6.6e-4 圆柱质量/次弛豫**；strict 精确到 1e-5 | **格式性**（Φ 源的时间积分效应） | T4/T4b |

## T4/T4b：判别性实验（密度团闭盒弛豫，A=0.03 集中在轴附近）

精确动力学守恒圆柱质量 M_cyl = Σr·ρ ⟹ 终态均匀密度
ρ* = Σ(r·ρ₀)/Σr = **1.000408**；盒式守恒给出的对照值 1.003173。

| 格式 | 终态 ρ* | ρ* − 精确 | M_cyl 轨迹 |
|---|---|---|---|
| strict | 1.000419 | **+1.0e-5**（f32 噪声） | 平坦 1.000010 |
| plain | 1.001064 | **+6.6e-4**（永久偏置） | 爬升后停在 1.000656 |

机制（探针后定位）：`set_strict_flow` 与 `set_plain_flow` 都置
`_symmetric_flow_stream=True`——**两者都流送 pure-shift**（r-ratio 只是
legacy）。于是：

- strict 的 G=r·f 纯位移 ⟹ **ΣG = 圆柱物理质量逐位守恒**（构造性）；
- plain 的纯 f 纯位移精确守恒盒式 Σρ，Φ=−u_r/r 源负责把动力学转换向
  圆柱量——但该转换是**逐逐步注资**：瞬态期 u_r 振荡集中在轴附近
  （1/r 权重放大），Φ 的时间积分不为零 ⟹ 棘轮。终态停在与精确值差
  +6.6e-4 处（修复了盒-柱差距 2.8e-3 的 76%，残留 24%）。

稳态/周期流动（Poiseuille u_r≡0、时间周期且均值为零的 u_r）不触发棘轮
——这就是 Poiseuille 验收从未暴露它的原因。

## 对既有文档的两处修正

1. 格式理论文档 §0 曾写"strict 流送 r-ratio、三格式 f 层面等价"——
   **错**。`set_strict_flow` 置 `_symmetric_flow_stream=True`（`_io.py:232`），
   strict 流送 G 纯位移；r-ratio 仅 legacy。守恒不变量一节相应改写：
   三者**不**共享盒式伤口——strict 精确圆柱质量，最准；plain 盒式 + 瞬态
   棘轮；legacy 盒式 + r-ratio 泄漏。
2. AGENTS/文档的"轴向 wall 时 plain 退化（宏观速度撞限幅器）"：T2 未复现
   为 plain 特有缺陷——闭盒+体力下两格式同速率积累速度（不可压 eos 下
   静水梯度不可能形成，限幅器最终对两者生效）。该声明的失效构型可能在
   ax 尚不存在的入口/出口 BC 下，待考。

## 对"plain 可以正确计算"的最终回答

**在稳态、周期轴向、无多孔、Ma ≤ 0.5 的工况内：是**（验收 + 本轮扫描）。
**边界**：瞬态径向质量再分配（含吹拂起始段）有 Φ-棘轮的一阶质量偏置；
多孔/AA/MRT/轴向 wall 出支持域（守卫或共享退化）。strict 在全部探针维度
不劣于 plain，且在瞬态径向质量维度严格更准（构造性守恒）。

## 复现

```powershell
.venv\Scripts\python.exe _tmp\plain_boundary_probe.py    # T1'/T2/T3/T4
.venv\Scripts\python.exe _tmp\plain_boundary_probe2.py   # T4b(周期z)/T3b(限幅器)
```
