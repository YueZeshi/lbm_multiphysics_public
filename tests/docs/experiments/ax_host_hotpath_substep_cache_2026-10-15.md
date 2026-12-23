# ax _host-hotpath 性能轮第一批：子步计数记忆化（）

分支 `perf/2d3d-host-hotpath`（tip = `f73fd7e9`，即 的 rhos-reach
修复）。用户指令（m00438）：「你优化一下性能，尤其注意 kernel / runtime
variable / cpu gpu / 重复代码 / 并行等等」；参数对标已在 m00437 由用户关闭。

**本批结论先行**：做了一项**代码正确性收益优先、性能收益不可测**的改动。
诚实记账：在把宿主侧每步重算改成记忆化之后，staged 仪器三次交替重复给出的
差是 **+0.0023 ms/step（2.8 %）**，而同一臂自身的极差是 **0.069…0.086 ms
（±21 %）** => **本机分辨不出这个量级的收益**。改动仍然有价值，但价值在
「把一条已经被 10-15 修复推翻的假设从注释里搬到会执行的代码里」，不在速度。
下面把测量值、判据、以及它守住的缺陷逐条写清楚。

---

## 1. 为什么先动这一项

`scripts/experiments/ax_perf_profile.py --mode staged` 在
`configs/ax688_diag_surf_ofgas.yaml`（nr=41、nz=600、**24,600 格**，
temperature+chemistry+radiation 全开，2 个非 FIX + 3 个 FIX 物种）上的读数
（baseline，`_tmp/perf/staged_baseline.json`）：

| stage | ms/step | 占 lb.step |
|---|---|---|
| `lb.step` | 5.6187 | 100 %（嵌套层） |
| `lb._step_ab` | 5.1441 | 91.6 % |
| `scalar.step_ab_scalar_sources` | 1.7087 | 30.4 % |
| `scalar.step_ab_macro_scalar` | 0.6968 | 12.4 % |
| `flow.ab_step_fluid` | 0.6488 | 11.5 % |
| `lb.swap_flow_and_scalar_G` | 0.4034 | 7.2 % |
| **`lb._prepare_scalar_substeps`** | **0.0572** | **1.0 %** |
| **`lb._scalar_substep_counts`** | **0.0475** | **0.85 %** |

后两行是**纯 Python**：`_scalar_substep_counts()`（`_io.py`）每步从
`_scalar_dlu_table()` + `_reference_runtime_dlu()` 重建同一个 dict，
输入全是装库期常量（`TF_thermal_diff` / `sp__D` / `dt` / `dx` / 参考态
k、cp）。`_prepare_scalar_substeps()` 已经会因为「counts 没变」而跳过
**设备写**，却仍然每步付**重算**的钱。

用户点名的五件事里，这一项落在 **runtime variable**（宿主侧每步重算一个
不变的数）与 **重复代码**（同一 dict 每步重建三份：counts、prepare、radial
substeps 各自取用）的交集上。

---

## 2. 消融先答「大头在哪」（不是猜的）

新仪器 `scripts/experiments/_perf_probe_ablation.py`（一个变体一个子进程，
15 warmup + 120 timed，OMP=16 / TI_CPU_MULTI_THREAD=0）：

```
[full    ] step median =    4.204 ms (min  4.011)  species=6  cells=24600
[nochem  ] step median =    2.722 ms (min  2.593)  species=0  cells=24600
species transport cost  = 1.482 ms (35.2% of full)
[notemp  ] not runnable: AttributeError: 'LBM2DAxialSolver' object has no attribute 'TF_S'
[fluid   ] not runnable: AttributeError: 'LBM2DAxialSolver' object has no attribute 'TF_S'
```

=> **物种输运是单块最大的可测成本**（1.482 ms/step），而宿主侧重算只有
0.10 ms/step。所以本批**不是**「先抓最大的」，而是「先抓那笔已经付了但
能顺手收回、且正在掩盖一条真缺陷的钱」——动机见 §3。

[!] **仪器自己的坑（两条，都已改进仪器本身）**：`notemp` / `fluid` 两条腿在
这棵树上**跑不了**：`module.temperature=false` 会让 ax 的标量场不分配，
config loader 在 `_config_loader.py:1504 -> :1302` ->
`common/_shared_io.py:945` -> `LBM_ax/_core.py:1187`（`tf` property）抛
`AttributeError`。仪器把这两条打成 `not runnable: <原因>` 而不是静默丢弃，
并明确写出「thermal+chem+rad total 在本机不可测」。**教训：一台机器的
「不可测」必须写在读数里，不能从表里消失。**

---

## 3. 它守住的真缺陷：缓存失效契约

`_min_solid_density()`（`_io.py:2127`）的 docstring 一直写着：
「``rhos`` is written at init (``add_rho_solid``) and afterwards only by the
porosity-evolution refresh, whose configs are excluded by the caller.」

**这条假设在 被同一天的 rhos-reach 修复推翻了**：
`seed_rhos_refresh_envelope()` 给**没有声明任何演化区**的配置（整个
`ax_ofcp_T688_*` 家族）武装 `_ab_refresh_rhos`，那些配置的 `rhos` **每步**
被刷新写一次。而它们恰恰是通过**非** `poro_evo` 路径到达
`_scalar_substep_counts` 的那一类（`_reference_runtime_dlu` 的 TS 分支只
排除 `poro_evo`）。于是：

- 若不记忆化：每步重算 => 假设过期但**无害**（每步都在重新读数）。
- 若记忆化而不处理失效：**静默**停止跟踪 TS 的 `d_lu` 上界，
  而该上界由**最薄的固相格**决定（cut cell `solid=0.02` 的扩散率是整格的
  50x）。这是把一条已知的过期假设从「注释里的谎话」变成「会执行的谎话」。

=> 本批的真正产出是 `invalidate_scalar_substep_cache()`：**能改变答案的
调用者负责丢缓存**，而不是靠注释。

---

## 4. 改动本体（三个文件，零语句序列改动）

| 文件 | 改动 |
|---|---|
| `src/LBM/LBM_ax/_io.py` | `_scalar_substep_counts()` 改为读 memo（`_scalar_substep_counts_cache`），重算逻辑原样搬进 `_scalar_substep_counts_recompute()`；新增 `invalidate_scalar_substep_cache()` 同时清 memo 与 `_min_solid_density_cache`；`seed_rhos_refresh_envelope()` 成功播种时置宿主旗 `_seeded_rhos_envelope = True` |
| `src/LBM/LBM_ax/_core.py` | 构造期读 `DSH_AX_SUBSTEPS_CACHE`（默认 `"1"`）存 `_ab_substeps_cache`，A/B 逃生舱 |
| `src/LBM/LBM_ax/_evolution.py` | 演化刷新派发处：刷新跑完后，**按宿主旗**（`_seeded_rhos_envelope` 或 `poro_evo`）调 `invalidate_scalar_substep_cache()` |

`--mode kernels` 读数与该改动无关（纯宿主侧）：kernel self 2.385 ms/step、
host+launch 2.324 ms/step、step 4.710 ms（对照 m00406 的 3.566 / 2.163 /
5.729 => **本机噪声带覆盖了这个差**，不引用为收益）。

### [!] 第一次实现错在读设备（被既有门当场抓住）

第一版派发处写的是

```python
if bool((self._evo_mask.to_numpy() > 0).any()):
    self.invalidate_scalar_substep_cache()
```

`tests/axisym/test_ax_evo_refresh_device.py::
test_steady_state_step_makes_no_host_array_transfer` 直接打红：
`AssertionError: steady-state step made 5 to_numpy calls`。那正是「device-only 刷新」删掉的往返（它当年值 5.21 ms/step = 55.8 %
的 step）。=> **一条为了省 0.05 ms 的改动差点把 5.21 ms 加回来，而拦住它的
不是我读码，是那道常驻门。** 这是本批最值得记的一条。修法 = 改用
`seed_rhos_refresh_envelope` 落盘时留下的宿主旗，派发处变成纯 Python 判断。

---

## 5. 判据（先于/伴随修复存在）

新门 `tests/axisym/test_ax_substep_count_cache.py`（4 腿，默认道
`-m "slow or not slow"`，**4 passed / 527.59 s**）：

1. **位级中性腿（slow）**：`DSH_AX_SUBSTEPS_CACHE=0` 与默认臂在同一算例
   上步进 20 步后，`rho` / `TF_S` / `TS_S` / 全部 `sp_S` / 三个计数字段
   的 SHA 逐位相同。**并且先断言 `m_TF > 1`**——夹具把
   `thermalPropertiesFluid.thermalDiff` 放大 5 倍（`d_lu` 0.176 -> 0.88 =>
   `m_TF = 4`），否则「相同」只说明子步循环根本没跑（**空转绿**）。
2. **活性腿（slow）**：`DSH_AX_SUBSTEPS_CACHE=0` 必须真的到达求解器
   （`lb._ab_substeps_cache is False`），且 `invalidate_scalar_substep_cache()`
   真的清掉 memo，清后重建值与原 memo 相等 => 「两档相同」不是两档都没算。
3. **派发契约腿（零 JIT）**：`inspect.getsource(type(lb).step)` 里必须
   搜得到「`_seeded_rhos_envelope` -> `invalidate_scalar_substep_cache()`」，
   且**不得**出现 `_evo_mask.to_numpy()`（§4 那条红的法律形式化）。
4. **配置类腿（slow）**：`ax_ofcp_T688_rhosfix`（不声明任何演化区）上
   `_seeded_rhos_envelope` 必须为 True，且它的 `m_TF` 实测 **13**（该配置
   真的跑出窗口）=> 「被武装的配置类**确实需要**子步」不是理论风险。

门自己的两次红灯都记在文件 docstring 里：①第一版断言
`counts == {"TF": 1, ...}`，实测 `m_TF = 13`（ fixture 漂移假设错误）；
②第一版断言 `ax688_diag_surf_ofgas` 不声明演化区，实测
`porosityEvolution: true` + `darcyUdf`（`:159` / `:163`）=> 该夹具走
`poro_evo` 触发器， seeded-envelope 分支由 `ax_ofcp_T688_rhosfix` 覆盖。
**两盏灯都是判据缺陷，不是代码缺陷。**

---

## 6. 道次（全部在本树上复跑）

| 判据 | 读数 |
|---|---|
| `compileall -q src tests scripts` | EXIT=0 |
| `ruff check --isolated --select F821,F811,E9 src tests scripts` | All checks passed |
| `_gbk_print_scan.py`（显式传新门文件） | OK |
| `tests/axisym/test_ax_substep_count_cache.py -m "slow or not slow"` | **4 passed / 527.59 s** |
| `tests/axisym/test_ax_evo_refresh_device.py -m "slow or not slow"` | **8 passed / 746.87 s** |
| `tests/axisym/test_ax_rhos_refresh_reach.py` + `test_no_shadowed_definitions.py` | **7 passed / 474.11 s** |
| 位级 A/B（子进程，两配置 x 两臂） | m1 与 m4 **均逐位相同** |
| staged A/B（3 次交替重复） | 见 §7 |

---

## 7. 性能读数：诚实的「没有 measurable 收益」

`tmp_ab_staged_reps.py` 三次交替重复（off/on/off/on，让漂移同时打两臂）：

```
recompute  lb._scalar_substep_counts   min 0.0692  med 0.0814  max 0.0863
memoised   lb._scalar_substep_counts   min 0.0791  med 0.0791  max 0.0832
  -> median delta +0.0023 ms (+2.8%)
recompute  lb._prepare_scalar_substeps min 0.0815  med 0.0955  max 0.1027
memoised   lb._prepare_scalar_substeps min 0.0922  med 0.0951  max 0.0978
  -> median delta +0.0004 ms (+0.4%)
recompute  lb.step                     min 5.7219  med 6.1313  max 7.2635
memoised   lb.step                     min 5.6252  med 6.0390  max 6.2527
```

**结论：0.0475 ms/step 的标称收益低于本机的运行间噪声（同一臂 ±21 %，
整步 ±43 %）=> 不可测。** 引用本批时不得写「提升了 X %」。

这项改动的价值排序（如实）：①把过期假设变成会执行的失效契约；②每步少建
三份同样的 dict（重复代码，用户点名项）；③GPU 上每步少一次宿主侧 Python
重算（launch-bound 场景的方向性收益，**本机 CPU-only 无法验证**——
`ti.init(arch=ti.cuda)` 打 `nvcuda.dll lib not found` 后回落 x64）。

---

## 8. 登记未做

1. **物种输运（1.482 ms/step，35 %）本身没动**。读码发现的可疑点已定位
   但**未改**：`_step_sources.py:1171-1174` 每个物种每条链接都重算
   `phi_here20 = ΣH_local / r`，而 `S_local` 在 `:1085` 已经读过
   （`_ab_scalar_collide:273-276` 也算过同一个和）。这是 5 项加法和一次
   除法，在 CPU 上大概几十 ns，**动它需要位级 A/B 且收益同样可能不可测**，
   故本批只登记不实施——与 §7 同一条理由：不把不可测的改动说成优化。
2. `swap_flow_and_scalar_G`（0.4034 ms/step）与 `pyro_inject_and_reset_scalar_G`
   （0.2357 ms/step）在 staged 里变大（0.53 / 0.31），同机噪声覆盖，未归因。
3. `notemp` / `fluid` 消融腿在本树不可跑（§2），「热+化学+辐射合计多少」
   仍无读数。
4. 上一轮 roadmap 记的 A1（`swap_G` 改指针交换会改 f32 轨迹，需独立会话 +
   位级 A/B + 重归档）本批**未碰**。
5. 本批未跑 ax 快道全量（`scripts/run_tests_serialized.py`，约 2 h53 m，
   其中 `test_ax_temperature_mapping` 一条占 2 h13 m）。
