# CPU 侧优化点（现场记录，2026-12-05）

本记录回答「CPU 上有什么优化点」。只写当前代码树里读得到的事实与本机实测；本机无 NVIDIA GPU，
所有读数都是 `arch=Arch.x64` 的 CPU 读数，**不是 GPU 加速比**，也不跨机器搬运（CONTRIBUTING.md G1/R59）。

## 1 事实底账（Taichi 1.7.4 + 当前代码）

- `ti.loop_config(*, block_dim, serialize, parallelize, block_dim_adaptive, bit_vectorize)`
  在 `.venv/Lib/site-packages/taichi/lang/misc.py:612-619`：文档明确 `parallelize` 是「CPU 用的线程数」，
  `serialize=True` 等价 `parallelize=1`（同文件 :624-627），`block_dim` 是「每个 GPU block 的线程数」
  （:623），`bit_vectorize` 只对 quant_array 的 struct-for 有效（:607-609）。⇒ 已落地的
  `LBM_GPU_BLOCK_DIM` 是 **GPU 旋钮**，在 CPU 上不应期待收益；CPU 若要旋钮，需要单独的
  `parallelize` opt-in，不能复用 GPU 开关。
- `cpu_max_num_threads` 是 CPU 线程池大小（`.venv/Lib/site-packages/taichi/lang/misc.py:323-331,348`），
  配置类会把键自动映射成 `TI_<KEY>` 环境变量（:239-247,423-429）。仓库在
  `src/LBM/config/_config_loader.py:232-238` 读了 `TI_CPU_MAX_NUM_THREADS`；本机默认线程数 16。
  `TI_CPU_MULTI_THREAD=0` 在 1.7.4 的 Python 源码与 pyd/dll 字符串里都找不到，**不能当作有效开关**；
  `tests/conftest.py` 里那处是历史保险带。
- `ti.sync()` 的契约是「阻塞到之前所有 kernel 完成」（`taichi/lang/runtime_ops.py:4-8`，
  `taichi/lang/impl.py:497-499`）。`src/LBM/LBM2D/_evolution.py:225-229` 已把它做成
  `LBM_STEP_SYNC_INTERVAL`（默认 1 保留历史行为）；CPU 上是否真省时间必须实测，不能从 GPU 推断。
- `src/LBM/LBM2D/_evolution.py:206-215`：只有温度/化学/时变 BC 才读 `t[None]`；纯流动步不走
  这个设备标量读。注释里给出 x64 上一次设备标量读约 40 us 的旧读数。
- `src/LBM/LBM2D/_flow.py:118-137`：力链 7 个通道全在 `ti.func` 里内联；未启用的通道由 `ti.static`
  编译期裁掉，关着的力通道不是 CPU 热点。AB 每步另有 F→f 交换遍（`_flow.py:561` 起），
  AA/ET 单数组原位、SLBM 无分布函数，这三条在 CPU 上同样少读一次全场。
- `src/LBM/LBM2D/_core.py` 的 `f_comp[9]` 是 9 个独立标量 `ti.field`（SoA），逐方向访问是单位步长；
  2D 的 `v` / `u_slbm` 是 3 分量向量场，z 恒 0 ⇒ 这些场约 1/3 带宽空转。
- `src/LBM/common/_snode.py`：dense 走 `ti.root.dense(ti.ij,(nx,ny))`，sparse 走
  `pointer(...).dense(blk,blk)` 且已知 pointer 子进程数 (3,6,7) 会静默漏格。CPU 上优先 dense。

## 2 本轮 CPU 现场读数（噪声很大，只作定位，不作结论）

命令：`scripts/bench/lbm_step_perf_probe.py --arch cpu --nx 128 --ny 64 --streaming ab
--steps 60 --warmup 20 --repeats 3`，`TI_CPU_MULTI_THREAD=0`，只改 `TI_CPU_MAX_NUM_THREADS`。
所有 8 份 JSON 在 `tests/docs/experiments/lbm2d_cpu_threads{,_seed}_*{default,1,2,4}_2026-12-05.json`，
热状态 `thermal=WARN`。

| 设置 | A：无速度种子 MLUPS 中位 [min..max] | B：`--seed-gradient` MLUPS 中位 [min..max] |
|---|---|---|
| default（16 线程） | 2.35 [2.04..2.49] | 3.76 [3.30..4.85] |
| 1 | 3.49 [2.72..3.53] | 2.03 [1.36..2.33] |
| 2 | 2.40 [1.94..2.52] | 1.58 [0.80..1.61] |
| 4 | 0.42 [0.35..0.47] | 1.76 [1.23..2.23] |

A 组 `peak_u=0`（无梯度，活性不足，只作噪音对照）；B 组 `peak_u=0.03103587`、`rho_dev=0.02845377`
且有界。两组的线程数排序**互相翻转**，区间大面积重叠 ⇒ 本机处于负载/温度噪声区，不能据此宣布
「单线程最快」或「默认最快」。任何后续线程数结论必须先查 `thermal`/机器负载，再做多轮交错重复。

## 3 建议的优先级（尚未落地，等实测再改）

1. **先把计时口径钉住**：固定 `--seed-gradient`、warmup≥50、repeats≥5、交错跑各线程数并看
   `thermal` 与区间重叠；只有判据活、区间分开才比中位数。否则会把机器噪声读成优化收益。
2. **CPU 专属 `parallelize`  opt-in**（env → `ti.loop_config(parallelize=N)`）：`block_dim` 已证实是
   GPU 旋钮；CPU 上小网格常被线程池调度开销吃掉，值得试 1/2/4/8 与默认交错对比。与位级门
   `lbm2d_block_dim_bitwise_ab.py` 同构即可（R69/R70）。
3. **格式选择就是 CPU 优化**：流场优先 ET/SLBM（少一遍 F→f 全场拷贝），其次 AA；AB 是带宽最贵的
   默认。已有 CPU 探针可直接复核，不必改内核。
4. **host 侧开销**：纯流动步不读 `t[None]` 已做；下一步量 `update_bc` / `maybe_refresh_evolution`
   的 Python 循环与每步 `ti.sync()`（`LBM_STEP_SYNC_INTERVAL>1`）在长跑里的占比；不要在诊断里改内核
   语句序列（R34）。
5. **窄优化（低收益、低风险）**：2D 速度场 3→2 分量、e9/w9/e5/w5 折成编译期常量（CPU 命中缓存，
   收益预计远小于 GPU，但位级风险也小）。跨格式改字段须按 R13 三格式一起登记。
6. **别做的**：盲目换 AoS（会毁掉逐方向单位步长访存）、把 `TI_CPU_MULTI_THREAD=0` 当开关、
   把 sparse 当 CPU 性能默认值、把 `f64` 当默认（带宽翻倍，除非精度门要求）。

## 4 与已落地优化的关系

本轮只测量与分析，**没有改求解器源码**。已落地的 `LBM_GPU_BLOCK_DIM` 与
`LBM_STEP_SYNC_INTERVAL` 可在 CPU 上跑，但前者按 Taichi 文档只对 GPU 生效；后者的收益仍需按
§3.1 的口径现场判定。提交时只新增本报告与 8 份证据 JSON，不触碰其它会话的未提交文件。
