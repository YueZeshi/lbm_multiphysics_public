# 长腿的墙钟预算与热闸（R92 详情：为什么预算不能搬运）

> 单次连续能跑多少物理时间，是**这台机器、这一天**的读数，不是仓库常量。
> 本文件给判据（怎么现场测）+ 一台机器的样本读数（2026-11-22，commit `9838a380`）｜维护者：LBM 组

## 0 一句话

`R92` 的热闸把「跑多长」变成了外部约束：GPU ≥83 °C 就停腿，而这个阈值**没有配置逃生口**。
所以长腿的可行方案只有两条——**现场测预算**，或**分段跑**。把某天量到的「6 s」写进配置、
判据或脚本默认值都是错的：同一台机器在 2026-11-14 / 11-16 / 11-22 三次读数差 5 倍（§2）。

## 1 闸本身（为什么没有旋钮）

| 部件 | 行为 | 位置 |
|---|---|---|
| `Limits` | `gpu_block_c = 83.0`、`cpu_block_c = 90.0`（warn 75/80）常量集中一处 | `src/LBM/run/thermal_guard.py` |
| `preflight` | 启动前读一次：超线 BLOCK、GPU 已被占用 WARN；**唯一逃生口** `--skip-preflight` | `src/LBM/run/preflight.py` |
| `ThermalWatchdog` | 运行中每 `WATCH_INTERVAL_S = 30 s` 读一次，超线让 runner 正常收尾（采样已落盘、退出码非 0） | `src/LBM/run/runner.py`（`ThermalWatchdog()` 无参数构造） |

`Runner` 里 `ThermalWatchdog()` 是**无参数构造**，配置树里**没有**对应的键（`grep thermalGuard`
在 `src/LBM/config/` 零命中）⇒ 运行期阈值改不了。这是 R92 的设计意图：显存够 ≠ 可以跑，
「热了就停」不该被配置文件绕过。降频/降功率是另一条路，但也不一定可用（§4）。

## 2 预算为什么与设备强相关

同一台机器、同一类腿（3D 热解、~1.6 M 格）的三次读数：

| 日期 | 参考腿 | 结果 | 隐含的单次预算 |
|---|---|---|---|
| 2026-11-14 | 满负载压测 | ~30 min 顶到 83 °C | 取决于散热与室温 |
| 2026-11-16 | T736 3D 150 s | 起跑 54 °C，19 min 后到 83 °C，t=29.69 s 被停 | ~30 s 物理时间 |
| 2026-11-22 | T879 3D 1 mm 150 s（`run_config_to_end.py`） | 空闲 61–64 °C；t=6.3475 s / step 2539 被停（`GPU reached 84°C`） | **~6 s 物理时间（~2500 步 / ~5 min 墙钟）** |

差 5 倍的三条自变量，没有一条能写进仓库：**室温/机箱散热**（11-22 空闲温度已经从 54 °C 涨到
61–64 °C）、**GPU 型号与功耗上限**、**是否与别的腿共享机器**（R92 禁止并发）。换机器、换季节、
甚至同一台机器上开个游戏，读数就作废。

## 3 怎么现场测（三步，全用现成工具）

1. **先看空闲温度**。`nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm
   --format=csv,noheader`。空闲 ≥68 °C 基本不用指望一次跑完长腿（预算 ≈ 15 °C 的温升余量）。
2. **跑 5 s 孪生腿，量步速与温升**。`.venv/Scripts/python.exe scripts/experiments/run_config_to_end.py
   configs/<case>_probe5s.yaml`：一条 2000 步的腿约 5 min（含 ~90 s 建场 + JIT 编译），
   跑完能同时拿到 `steps/s` 和「5 s 物理时间涨了多少度」。预算 ≈ `(83 − T_idle) / 温升斜率`。
3. **正式腿一律分段**。`scripts/experiments/run_segmented.py --config <case>.yaml --samples
   runs/<leg> --ckpt runs/<leg>/ckpt --log <log> --max-segments 40 --cool-temp 62
   --cool-timeout 1200`，配置里 `checkpoint.interval` 取 5 s（物理秒，不是 lattice 步）。
   跑完先过接缝：`scripts/experiments/segmented_seam_check.py runs/<leg> --skip-head 9`
   （`--skip-head 9` 是给「起步 5 s 还在点火脉冲里」的腿用的，默认 5 会把真实升温判成接缝）。

## 4 降频/降功率这条路：先测，别假设

2026-11-22 在事故现场试过，两条都不可用：`nvidia-smi --query-gpu=power.limit` 读作 `[N/A]`，
`nvidia-smi -lgc 1200,1200` 返回 `The current user does not have permission to change clocks`。
换驱动/换卡/以管理员跑可能可行，但这属于**每次现场重试**的动作，不是可以写进文档的默认路径。

## 5 用这条经验的三个出口

- **不写死**：不要把「6 s」「2500 步」写成配置默认、判据阈值或脚本常量。脚本里只允许放
  闸值本身（83 °C）与检查点粒度（5 s），不放预算。
- **分段要标**：分段腿的读数必须在表里注明「分段」。3D 的 `restart` 忠实性已有门
  （`tests/core/test_restart_continuity_3d.py`：BC profile 重建 + `rhos_ref` 入档），但
  **faceFlux（`solidConduction: faceFlux`）的接缝逐位忠实性还没有单独验过**——FV 内部的 T 是从
  写回的 `TS.S` 重播种的。若分段腿与归档整腿差 >0.5 pp，先证接缝无害再引用读数。
- **换机先测**：换机器/换房间先做 §3 第 1、2 步，再决定「一次跑完」还是分段；`R02` 的
  「墙钟读数不可跨机搬运」同样适用于预算。

## 6 相关

- 规则：`CONTRIBUTING.md` **R92**（热了就 BLOCK）、**R02**（换机器现场探硬件）、**R07**（长跑串行化）。
- 工具：`scripts/experiments/run_segmented.py`（分段驱动）、`run_config_to_end.py`（薄封装，出步速）、
  `segmented_seam_check.py`（接缝判据）。
- 事故记录：`docs/devlog/2026-11/2026-11-22.md` e-2026-11-22-71、
  `docs/devlog/2026-11/2026-11-21.md` e-2026-11-21-07、e-2026-11-16-* 的热闸停机条。
