# qz350 锥内 TF 镜像顺序修复（2026-11-15）

## 1. 问题

`configs/ax_qz350_ifc.yaml` 的锥形收口在建模里是 `solid=1`（5897 格，`porosity: 0.0`）。
`flowProperties.solidInterfaceBC` 三臂（wall / flux:auto / solidTemperature:wallBC）同时开时，
锥内气相温度 `TF_S` 由 `step_ab_macro_scalar` 里的镜像写成「锥固相温度」。

实测 `runs/qz350_cone_Afull/full_snap_final.npz`（t = 50 s）发现：出口面 `j=nz-1` 上 **39 个
`solid=1` 格** 的 `TF_S = 0.41667`（716.7 K），而 `TS_S = 0.5`（800 K），差 **83 K**。
其余 5858 个锥格两者严格相等。

## 2. 根因：镜像早于 TS 定型，且没有人回写

单步顺序（`_evolution._step_ab`）：

1. `step_ab_macro_scalar`：先 `ΣH/r` 恢复 Tf/Ts，**随后**对 `solid>=1` 格写镜像
   `TF_S = (TS_v_ref + Ts·TS_v_scale − TF_v_ref)/TF_v_scale`；
2. `apply_scalar_BC`；
3. `swap_flow_and_scalar_G`；
4. `apply_solid_zone_temperature`（`solidTemperature: wallBC`）：把 `TS_S` 钉成 r=R 壁温并重播种
   `TS_g_comp` —— **只写 TS，不写 TF**；
5. `apply_solid_interface_flux`。

问题在第 1 步读的 `Ts`：它是第 3 步之前的 TS 串流恢复值。出口是开边界
（`_ab_scalar_stream` 里 `open_zmax` 直接 `H_collided=0`），**TS 的出流槽被丢掉**，
恢复值系统性偏低；第 4 步再把 `TS_S` 钉回 800 K，但 TF 已经用旧值镜像过了，无人回写。

所以偏差只出现在 `j=nz-1`（出口面）的固相格：内部锥格的 TS 上一步就被钉成壁温，
镜像读到的是同一个值，正好一致。

## 3. 影响面（为什么之前没炸）

| 通道 | 是否受影响 | 原因 |
|---|---|---|
| 流场 | 否 | 该处 `solid=1`，`ab_step_fluid` 走 half-way 反弹 |
| 物种 | 否 | `sp_iface_block` 已把这些格的分布清零 |
| 体积换热 | 否 | `fluid_capacity = cp·ρ·max(1−solid,0) = 0` ⇒ `dH ∝ cap_g ⇒ 0` |
| 界面热流 | 否 | 该格只作为「固侧」参与，`Tg` 取气格值 |
| 化学 | 否 | `react_zone=0`，床外不反应 |
| **账面 TF 读数** | **是** | 716.7 K vs 800 K；将来若有物性/化学从这里读 TF 会读错 |

即：**不是数值稳定性问题，是口径一致性问题**。这也是它没在 300k 步 flow 腿与 50 s full 腿里
暴露成 NaN 的原因。

## 4. 修复

`src/LBM/LBM_ax/_step_sources.py::apply_solid_zone_temperature`：在同一个
`ti.static(self.LBM._solid_gas_ts_from_wall)` 门内，用同一条镜像表达式算出 `S_tf`，
对 `solid>=1` 格**在盖章之后**补写一次 `TF_S`（外层再套 `ti.static(self.LBM._solid_gas_wall)`）。

- 只写 `solid>=1` 格 ⇒ 对任何 `φ<1` 的格逐位无效；
- 不写 `TF_g_comp`：该格 TF 分布每步在 `_ab_scalar_stream` 里被清零，宏观恢复得 0 后仍由镜像
  覆盖；播种它反而会造出「固相里有气相等价」的假象。

## 5. 验证

### 5.1 常驻门

`tests/axisym/test_ax_solid_interface_bc.py`：**8 passed**（231 s，一模块一进程，`TI_CPU_MULTI_THREAD=0`）。

### 5.2 生产 A 臂同参数复算（100k 步 / t=50 s）

`runs/qz350_cone_Afix`（新）vs `runs/qz350_cone_Afull`（旧），逐场 `max|d|`：

| 场 | 全域 | **气体格** | 锥格 |
|---|---:|---:|---:|
| TF | 8.333e-02 | **0** | 8.333e-02 |
| TS | 0 | 0 | 0 |
| rho | 0 | 0 | 0 |
| vmag | 0 | 0 | 0 |
| sp_N2 / sp_tar / sp_syngas / sp_wood / sp_char | 0 | 0 | 0 |

- 锥内 `|TF−TS|`：修复前 **39 格 > 1e-3**，修复后 **0 格**，两者恒等 0.5（800 K）；
- 全域 NaN/Inf：TF 0、TS 0、rho 0。

即：修复**只**改了那 39 个格的 TF 账面值，气体侧与固相温度场逐位不变。

交叉验证：长腿 `runs/qz350_cone_Afix250/full_snap_0100000.npz`（独立的第二次运行，t=50 s）
与旧腿 `qz350_cone_Afull` 比，TF / rho / vmag / sp_wood / sp_tar 的**气体格** `max|d|` 全部为 0，
锥内 TF 差值只取 `−2.4e-7 … +8.33e-2`（即那 39 格被抬高 83 K）。

### 5.3 完整仿真

`runs/qz350_cone_Afix250`：`ifc.yaml`（含锥、壁 800 K 等温、darcy-high、react_zone），
500k 步 = t = 250 s，SNAP=50000。读数见 §6。

## 6. 完整仿真读数（t = 250 s）

`runs/qz350_cone_Afix250`：500k 步 / t = 250 s，153 step/s，墙钟 3275 s（54.6 min），`EXIT=0`
（HEAD `99edf51d` + 本次修复）。

### 6.1 稳定性

| t (s) | 25 | 50 | 100 | 150 | 200 | 250 |
|---|---:|---:|---:|---:|---:|---:|
| rho 上界 | 1.01042 | 1.01044 | 1.01088 | 1.01234 | 1.01598 | **1.02138** |
| NaN/Inf（TF/TS/rho/vmag） | 0 | 0 | 0 | 0 | 0 | **0** |

11 帧累计 0 个非有限值 ⇒ **修复后的锥形收口不再有 NaN**。

⚠ rho 上界仍单调爬升（25→250 s 涨 1.1e-2），与 `qz350_cone_thickness_stability_2026-11-08.md`
登记的「不发散 ≠ 已稳态」同一条：本腿用的是 `outlet_pressure`（有密度锚），爬升来自强 Darcy
通道 + 升温下的弱可压累积，不是出口缺锚。长腿用途若要做稳态判据，必须把 rho 上界纳入进度日志。

### 6.2 温度与锥内一致性

| 量 | 读数 |
|---|---|
| 锥内 `|TF−TS|` max | **0.0**（修复前 39 格最大 0.0833 = 83.3 K） |
| 床段 TS 范围 | 335.4 – 800.0 K |
| 床段 TF 范围 | 335.5 – 800.0 K |
| 全域 TS 上限 | 800.0 K（= 壁温，`solidTemperature: wallBC` 盖章） |

### 6.3 热解账本（t = 250 s）

| 量 | 读数 | 判读 |
|---|---:|---|
| wood 总量 | 3.1348e-3 kg | 初值 3.2572e-3 ⇒ 已转化 **3.8%** |
| char 总量 | 6.97e-7 kg | 刚起量 |
| tar 局部峰值 | 0.476（质量分数） | 床外层裂解产物 |
| syngas 局部峰值 | 5.21e-3 | 同上 |
| 床段最高温 | 800 K | 紧贴壁面的外层已达壁温，床核仍低 |

t = 250 s 处热解**刚开始起量**（wood 外层消耗 3.8%）。按床段 20 K/min 基线的量级
（wood 全转化在 t≈2100–2500 s），本几何跑到全转化约需 **5M 步 / 9–10 h**，不是单轮可完成。


## 7. 复现

```bash
cd D:/YZS/lbm_multiphysics
PYTHONPATH=. TI_CPU_MAX_NUM_THREADS=8 \
  LBM_QZ_CFG=configs/ax_qz350_ifc.yaml LBM_QZ_RUN=qz350_cone_Afix \
  LBM_QZ_SNAP=25000 .venv/Scripts/python.exe -u scripts/experiments/run_qz350_full.py full 100000
PYTHONPATH=. TI_CPU_MAX_NUM_THREADS=8 \
  LBM_QZ_CFG=configs/ax_qz350_ifc.yaml LBM_QZ_RUN=qz350_cone_Afix250 \
  LBM_QZ_SNAP=50000 .venv/Scripts/python.exe -u scripts/experiments/run_qz350_full.py full 500000
```
