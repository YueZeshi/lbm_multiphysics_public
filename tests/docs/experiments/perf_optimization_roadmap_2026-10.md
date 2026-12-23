# LBM 性能优化：现状读数与潜在方案清单

日期 · 基线 `develop@34eed519` + `perf/ax-host-hotpath` · 仪器
`scripts/experiments/ax_perf_profile.py`（raw / staged / kernels 三 mode）

本文是**方案登记**，不是完成报告。每条都标注：现状读数 → 方案 → 预期收益的
**量级与口径** → 风险 → 退役/触发条件。凡是没实测过的收益，一律标「未测」，
不得当成读数引用。

---

## 0. 基线（当前 develop， 重测）

算例 `configs/ax688_diag_surf_ofgas.yaml`（strict Guo2009 / AB / BGK / f32，
temperature + chemistry + porous + radiation 全开），**41×600 = 24 600 格**，
本机 CPU（Arch.x64，无 CUDA）。

| 口径 | 读数 |
|---|---|
| 步时（raw，150 步中位） | **4.52 ms**（优化后 4.398 ms） |
| **MLUPS** | **5.44**（优化后 5.59） |
| `lb.step` / `lb._step_ab` | 4.5155 / 3.9482 ms ⇒ **宿主簿记 0.567 ms（12.6 %）** |
| `to_numpy` / `from_numpy` | **0 / 0 次/步**（device-only 刷新已落地，旧报告的 14 次归零） |
| `ti.sync` | 10 次/步（0.12 ms） |
| ti fields / RSS | 159 个 / 8.66 MiB / 277 MiB |

**逐 kernel self time 排序**（staged，ms/步）：`step_ab_scalar_sources` 0.796 ·
`ab_step_fluid` 0.409 · `step_ab_macro_scalar` 0.375 · `swap_scalar_G` 0.297 ·
`sync_scalar_g_at_boundary` 0.239 · `ab_macro_from_G` 0.220 · `reset_scalar_G` 0.204 ·
`apply_scalar_BC` 0.175 · `swap_G` 0.168 · `refresh_evolution_fields` 0.162。

> **与 旧报告的关系**：那份的头号瓶颈是宿主 numpy 刷新往返（14 次/步、
> 3.9 ms），已由 device-only 刷新消灭（`refresh_evolution_fields` 5.21 → 0.16 ms）。
> 现在 kernel 本身占主导，**旧报告里大半建议已过时**，本文件取代其 §7。

---

## 1. 已落地（位级中性，`perf/ax-host-hotpath`）

| 方案 | 内容 | 收益 | 口径 |
|---|---|---|---|
| 死代码 | `step()` 里 `_chem_domain_checked` 一次性守卫**重复两遍**，第二遍不可达 | −13 行 | 行为不变 |
| 循环不变量 | `_sync_mrt_shear_rates` 每步重算两个设备标量 `s_mrt[7]/[8]`，改为按 `visco` 记忆 | 省 2 次设备写/步 | CPU 微小，GPU 减 2 launch |
| 循环不变量 | `_step_ab/_step_aa` 每步读 `int(bc[2]/[3])` 两个**设备标量**判断加载期定死的条件 → 缓存布尔 `_z_face_directed()` | 省 2 次设备读/步 | 同上 |

**验证**：60 步后 9 场逐场 SHA-256，改动前后 GRAND 哈希与每场哈希、每场 sum
**全部逐位相同**；ax `tests/axisym -m "not slow"` = **138 passed / 0 failed**
（2 个 error 是 `%TEMP%` 挡 `tmp_path` 的环境问题，基线同样复现）。
**实测 CPU 收益 +2.9 %**（4.520 → 4.398 ms）。**诚实口径**：这三条在 CPU 上本就便宜，
真正价值在 GPU（每个 `field[None]`/设备标量都是一次 launch+sync）。

---

## 2. 潜在方案（未做，按「实测收益/风险」排序）

### A. 减少 launch 数（**最大剩余空间**，需位级 A/B 独立会话）

本机每 launch 固定地板 ~47 µs（三个工作量差 10× 的核 self time 相同，见旧报告
§3.1）。生产尺寸 ~29 launch/步 ⇒ 光地板就 ~1.4 ms。

- **A1 `swap_G` / `swap_scalar_G` 现在是全量拷贝核，不是指针交换**
  （`_flow.py::swap_G` 9 分量/格、`_step_sources.py::swap_scalar_G` 5 分量/格）。
  实测 **0.168 + 0.297 = 0.465 ms/步（10 %）**，17 万格上 5.77 ms/步（11 %）。
  改双缓冲指针互换能整块删掉，**但它动步进语句序列 ⇒ f32 轨迹会变**，必须走
  「独立会话 + 位级 A/B + 重归档」，不能夹带在清理提交里。
- **A2 融合小标量事务核**：把 10 次 `ti.sync` 周边的小核合并，每少一次 launch 省
  ~47 µs 地板 + ~90 µs 宿主开销；上界 16→6 launch ≈ 省 0.6…1.3 ms/步。同样受位级约束。

### B. GPU 路线（本机无 CUDA，全部是代码面推算，**未测**）

- **B1 把 `_evolution.py` 里 ≥12 次 `field[None]` 标量往返挪进 kernel 或宿主镜像**
  （`t`、`_chem_active`、`_chem_step_counter`、`bc_TF_val` 等）。在 CPU 上这些是
  ~0.2 µs 的 `snode_reader`，在 GPU 上每次都是一次 launch+同步。**这是 2c 的正解**。
- **B2 减 10 次 `ti.sync`**：同步把一步切成 ~24 个串行段，GPU 上直接毁并行度。
- **B3 生产网格只有 2 788…24 600 格 ⇒ GPU 严重欠载**；GPU 只在 ≥1e5 格才可能赢
  （与 AGENTS 性能基线「RTX 4060 在 <1e5 格上输 CPU」一致）。**先扩网格再谈 GPU。**

### C. 访存/带宽（旧报告 §5 结论：**不要做**）

生产尺寸整场 1 MiB，强制作业流量只占可用带宽 1.6 %，最粗加密腿 7 %。分块/访存合并/
压缩分布在这个尺寸**没有可测收益**，只会增加语句数（而语句数/launch 才是当前瓶颈）。

### D. 线程池（配置项，非代码）

生产尺寸用 **4 线程**（比 16 线程快 ~9 %，多线程在 2 788 格上甚至倒退）；≥1e5 格
再上 16 线程。属部署决策，不是代码改动。

---

## 3. 初始化精简（用户提出，本轮**未做**，先测后动）

`init_simulation()` 目前 = `init_python()` + 幂等 seeding + 两处 `ti.sync`；ax 本身
在首个 `step()` 也会懒初始化（`tLattice==0` 门）。大头疑似是 **JIT 编译**（每 kernel
首调）而非 Python 逻辑。**下一步应先测启动各段耗时**（JIT vs Python vs seeding），
再决定精简哪一段——不凭猜改初始化。

---

## 4. 与上游的交叉点（ 同步时发现）

- 上游 `develop` 已独立做了 **2D/3D Trange 解钳**（`56edc3ba`），随后因**辐射泄漏**
  **回退了 3D 的 12 处钳位**（`5246eb05`）——与我独立诊断的病灶**同一个**
  （`radiation_surface` 平滑渗漏 + `rhos≈0` 除数 ⇒ `TS.dS=6678`，见
  `tests/docs/experiments/3d_clamp_removal_blocked.md`）。`quartic_exchange`
  防溢出与 2D 解钳已在 develop 上（经我先前合并）。**3D 重解钳 = 下一轮**，修复顺序
  ①`radiation_surface` 归零 ②`q/(cp·rhos)` 改固相判据 ③再解钳。
- 上游新增 `tests/misc/test_dead_solver_calls.py`（死调用面扫描器 + 常驻门），
  与本文件的「死代码」方向一致，可互相补充。

---

## 5. 引用纪律

- 每 launch ~47 µs、MLUPS、逐 kernel self time 都是**本机读数**，换机器要重测。
- B 节全部是**代码面推算**，本机无 CUDA，不得当读数引用。
- 任何「位级中性」声明必须绑定**具体 commit**，并在两棵树上各跑一遍哈希对照。