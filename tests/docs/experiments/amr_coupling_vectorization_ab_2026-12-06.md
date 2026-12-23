# AMR 接口向量化 A/B（2026-12-06）

树：`develop` 合并 `origin/develop=ff0d6eb80` 后的 merge commit `0f583ac85`；
优化为工作区未提交的 `src/LBM/amr/_fixed_2d.py` 改动。环境：Python 3.12.12 /
Taichi 1.7.4，CPU 单线程（`cpu_max_num_threads=1`，8 个线程环境变量置 1/0）。
探针：`scripts/experiments/amr_coupling_bench.py`，128×64 粗格 + patch(40,80,15,49)，
r=2、halo=1、周期 BC，warmup 5 粗步 + timed 20 粗步，输出 ms/粗步。

## 改动

远程合并带来的背景：`docs/dev/gpu-optimization-iteration-guide.md` §4.6–4.9 记
CUDA 单次 launch ≈193 µs、小网格 94 % host-bound、AB ping-pong 周期盒 GPU +7.5 %。
AMR 驱动在求解器步之外还有自己的 host 侧开销：每个粗步对 patch 内
`(40×34)` 个粗格逐个 Python 循环做 r² 子格平均，以及 fine halo 逐格覆盖 + rho/v
逐格重算（每子步一次，r=2 即两次）。本次把两处改成 NumPy 分段 reduction /
布尔掩码覆盖：

- `_fine_to_coarse`：`f_fine[:, h:h+r*nc_i, h:h+r*nc_j].reshape(9,nc_i,r,nc_j,r).mean(axis=(2,4))`
  一次算出整块限制算子，rho/v 用 `tensordot` 向量化。
- `_coarse_to_fine_halo`：用 halo 掩码 + 广播 coarse 索引一次覆盖，
  `sum(axis=0)` / `tensordot` 一次重算全格 rho/v。
  保留「active fine 不被覆盖」与「全格重算 rho/v」两条不变量。

## 读数（同窗口交替 3 组，无其它 Taichi 作业并行）

| 重复 | BEFORE（未向量化，旧树）ms/粗步 | AFTER（向量化）ms/粗步 |
|---|---:|---:|
| 1 | 1362.43 | 44.53 |
| 2 | 1387.33 | 91.58 |
| 3 | 1462.93 | 76.29 |
| 中位 | **1387.33** | **76.29** |

⇒ 约 **18×**（中位比），质量漂移 BEFORE `5.96e-8`、AFTER `4.47e-8`
（浮点求和顺序不同，非位级一致；两者逐格有限）。

## 作废读数与教训

1. 首次 BEFORE `1195.79 ms/粗步`（`amr_coupling_bench_before_2026-12-06.json`）
   是在后台串行测试套件仍运行时打的，违反 R07「长跑串行化」——**已作废**，
   同窗交替复测才作数（R59/R67）。
2. 第一次「同窗 A/B」两臂读数同为 40–70 ms/粗步，查 `LBM.__file__` 发现
   旧树臂其实被 editable install 导到了工作区代码（R64「对照腿显式钉位」）；
   把旧树探针的 `sys.path.insert(0, ROOT)` 改为 `ROOT/src` 后才得到真实基线。
3. 本机无可用 GPU，未做 CUDA A/B；远程的 AB ping-pong（+7.5 %）与本改动正交，
   若以后在 GPU 上跑 AMR，可把 `LBM_AB_PINGPONG=1` 作为两级共享开关再测。

门禁：见 `tests/docs/experiments/fixed_grid_amr_2d_acceptance_2026-12-05.md`
与合并门记录；`tests/amr/test_fixed_amr_2d.py` 9 项在优化后重跑。
