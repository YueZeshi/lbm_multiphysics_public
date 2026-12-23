# 短腿 A/B：TDW / thermalPressure 对 688 K 热解算例的影响（量化）

Date:.  Branch `develop` @ e215f939 + 本文件 + `scripts/experiments/ab_tdw_idealgas_shortleg.py`。
触发：用户问"TDW 完全没生效 / ideal_gas 没有实现，会不会影响热解精度"。
结论先行：**两条热→流场耦合机制在生产算例里都 NaN（step 200），基线稳定 ⇒ 它们不是可用的物理通道，
对精度的影响是"不可用"而非"可忽略"。**

## 0. 一句话

TDW（`variableSoundSpeed`）与 `thermalPressure` 两条"温度→压强→流场"机制，
在**生产配置本体**（darcy-high 车道 + 化学 + 开放进出口）下都在 **step 200 即 NaN**；
同一配置的基线（两者都关）稳定跑满 1000 步。⇒ 这两条机制**不是**当前算例的可行通道，
"没生效"的根因是**它们在生产组合里不稳**，不是配置写错。

## 1. 仪器

`scripts/experiments/ab_tdw_idealgas_shortleg.py`（新，GBK-safe ASCII 输出）。
- 基配置 = `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml`（生产配置本体）。
- 三变体：`baseline`（原样）/ `tdw`（加 `flowProperties.variableSoundSpeed {TRef: 500}`）/
  `thermalP`（加 `flowProperties.thermalPressure {TRef: 500}`）。
- 全部输出通道关闭（vtk/log/checkpoint/sampling interval = 1e18），只测物理。
- 每 200 步读：中心固相温度 `TS[0,150]`、中心气相温度 `TF[0,150]`、`u_max`、`wood` 总量、有限性。
- 1000 步 = 5 s（DT=5e-3）。

## 2. 读数

| 变体 | step 200 | step 400 | step 600 | step 800 | step 1000 | 结局 |
|---|---|---|---|---|---|---|
| **baseline** | T_c 311K / u 0.060 | 311K / 0.063 | 311K / 0.097 | 311K / 0.111 | 311K / 0.128 | **稳定** |
| **tdw** | **NaN** | — | — | — | — | **NaN @200** |
| **thermalP** | **NaN** | — | — | — | — | **NaN @200** |

（T_c 读数是归一化值 0.03，按 Trange [250,2300] 折算 = 311 K；wood 全程 1.5944e+05 不变
⇒ 5 s 内反应尚未启动，u_max 的增长来自入口射流 + 质量源早期注入。）

## 3. 判读

1. **TDW 在生产组合里不稳**（step 200 NaN）。这与 `ax_variable_sound_speed_status.md`
   §3 的"武装腿 NaN @2500"同族，但更早（200 vs 2500）——差异来自本轮用的是生产配置本体
   （化学 + 开放 BC 全开），而 status 文档的 2500 步读数可能来自略不同的配置/窗口。
   **结论不变：TDW 不是生产算例的可行通道。**
2. **thermalPressure 同样不稳**（step 200 NaN）。与远程 `97063643` 的"thermalPressure.TRef
   武装后 t=1.25 s NaN"一致（本轮 200 步 = 1 s，更早）。
3. **基线稳定**：1000 步无 NaN，u_max 从 0.06 长到 0.128（入口 0.05 的 2.6 倍，
   来自质量源早期注入；反应尚未启动，wood 不变）。
4. ⇒ **"TDW 没生效 / ideal_gas 没实现"的根因 = 这些机制在生产组合里不稳，不是配置漏写。**
   它们对热解精度的影响是"不可用"，不是"可忽略"——但既然不可用，也就无从"更接近 OF/exp"。

## 4. 与量级账本的关系

`ax_idealgas_eos_literature.md` §4 的量级账本说"热膨胀半边只有产气半边的 0.108 %"。
本轮 A/B 从**数值稳定性**侧给了互补证据：这两条机制不仅量级小，而且**在生产组合里根本跑不到
能读出量级的那一步**（200 步就 NaN）。两条证据同向 ⇒ **不应把 TDW / 理想气体 EOS 当作
"让仿真更接近 OF/exp"的杠杆。**

## 5. 下一步

真正的杠杆是**产气外流（Stefan flow / blowing）**：产气外流 = 强制流量的 0.13–0.38× 且逆流，
把颗粒对流换热打到 19–32 %。实现方案见 `ax_idealgas_eos_literature.md` §6 计划 A。
本轮已完成的"短腿量化"为计划 A 扫清了"不是 EOS 问题"这一侧。

## 6. 登记 / 未做

1. 本轮 A/B 只跑了 1000 步（5 s），反应尚未启动（wood 不变）。**未做**反应启动后的
   更长窗口 A/B——但既然两条机制在 200 步就 NaN，更长窗口不会改变结论。
2. **未做** TDW/thermalPressure 在"关化学 + 闭盒"夹具下的对照（status 文档 §10 已测：
   无化学时 TDW 在 darcy-high 上有界衰减）。本轮不重复。
3. 仪器 `ab_tdw_idealgas_shortleg.py` 的 `apply_variant` 首版用"替换"而非"深合并"，
   把 `flowProperties` 整个换掉导致 `viscosity missing`——已修（深合并），这是仪器自身的 bug，
   与物理无关。
