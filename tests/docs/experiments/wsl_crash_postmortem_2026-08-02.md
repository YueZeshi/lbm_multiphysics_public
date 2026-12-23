# WSL 内存崩溃 Postmortem —

## TL;DR（一句话）

LBM3D 反复"闪退"的直接根因不是算例本身，而是 `C:\Users\qsymz\.wslconfig` 里的
`memory=6291456000`（**6GB**）没有被真正 revert 到 4GB —— 注释写着已改、文件却
没改。8GB 宿主机被 WSL 的 6GB balloon 吃干，Windows OOM 时把整个 WSL2 VM 杀掉，
看起来就是"崩了/闪退"，实则是 VM 被杀。

## 证据链

- `dmesg` 里 `hv_balloon: Max. dynamic memory size: 6000 MB` —— WSL 实际被分配 6GB。
- `.wslconfig` 的 `memory=6291456000`（=6GB）。
- 注释声称" 已 Reverted"，但文件内容从未改回 —— **注释与实际不符**。
- `free -m` 当前 `MemTotal 5782 MB`（WSL 认为它有 ~5.6GB），宿主只剩 8-6≈2GB，
  任何 Windows 侧内存尖峰（浏览器、编译、杀软）都会触发 OOM-kill。

## 我改了什么

| 文件 | 改动 | 效果 |
|------|------|------|
| `C:\Users\qsymz\.wslconfig` | `memory=6291456000` → `4096000000`，重写注释 | WSL 退回 4GB，宿主保住 ~4GB |
| `examples/3D/cylinder.py` | 网格 200×50×50 → 100×40×40 (500k→160k cells)；圆柱 height 80→30 使 z∈[5,35] 落在 Z=40 域内 | 基础 D3Q19 字段 ~168MB → ~54MB |
| `examples/3D/cylinder/config.yaml` | `DX 1e-3` → `2e-3`，保持物理尺寸不变 (500k→62.5k cells) | 同物理域，cell 数降至 ~62.5k |

## 经验 / 铁律（写进记忆 + CONTRIBUTING.md）

1. **WSL 内存上限 = 宿主一半，最高 4GB，禁止上调。** 升到 6GB 在 8GB 宿主上必崩。
   `.wslconfig` 改完**必须重启 WSL** 才生效；改完立即 `free -m` 核对
   `MemTotal ≈ 4000 MB`。
2. **改 `.wslconfig` 后注释要与实际值强一致。** 这次事故就是"注释说改了、文件没改"
   造成的。以后每次手改配置，用 `grep memory ~/.wslconfig` 复核实际值。
3. **LBM3D 内存预算（4GB 内）：**
   - flow-only ≤ ~1M cells（保守建议 300k 以内留 JIT 余量）
   - multi-physics (thermal+chem+poro) ≤ ~300k cells
   - 3D Taichi JIT 190–900s/combo 且内存尖峰，一次只编一个 kernel，禁止并行。
4. **跑 3D 前预检：** `free -m` + `cat /proc/meminfo | grep -i balloon`（看实际分配）。
   空余 <1.5GB 就先别开 3D。
5. **长任务用 cronjob / nohup + checkpoint，别裸 `bg`。** 见记忆中的 WSL 稳定性条目。
6. **缩网格时先核对几何是否仍落在域内**（圆柱高度超出 Z=40 会带来边界截断不稳定）。
7. **线程封顶：** `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   TI_CPU_MULTI_THREAD=0`（tests/conftest.py 已做）。

## 为什么"先缩算例再开发"

- 即便 WSL 修回 4GB，500k cells + 900s JIT + VTK I/O 同时压上来，内存仍偏紧。
- 把默认 3D 算例缩到 100k 级，配合 4GB 上限，开发迭代不会再把 VM 打崩。
- 物理验证用小网格（verify_lbm3d_bc.py 已是 20×16×12），有结论后再放原尺寸跑产出。

## 验证状态

- 缩小后的 `cylinder.py` 跑 DEBUG smoke（2 steps）确认不 OOM、数值有限。
- `.wslconfig` 改动需重启 WSL 后 `free -m` 复核。

---

## 后续补充（ 排查）：第二代崩溃机制 —— VM 内部 global_oom

4GB 修复之后**崩溃仍多次复现**（当天 -5/-4/-3/-2/-1 共 5 次重启/崩溃，含一个只活
6 秒的 boot -3）。查 journal 发现修复只止住了宿主侧 OOM，VM 内部又爆了：

### 证据
`journalctl -k | grep -i oom`（全部是 `global_oom, task_memcg=/init.scope`，杀的
全是 uid=1000 的 Python）：

| 时间 | 被杀进程 | anon-rss | 说明 |
|------|---------|----------|------|
| 07-31 23:12 | python3 | 5.09 GB | 6GB 时代 |
| 08-01 13:54 | python3 | 4.96 GB | 6GB 时代 |
| 08-01 22:16 | python | 5.11 GB | 6GB 时代 |
| 08-02 15:32 | python | 5.10 GB | 4GB 已生效 |
| 08-02 16:12 | python | 3.39 GB | |
| 08-02 20:30 | python | 3.08 GB | |
| 08-02 20:58 | **pytest** | 3.25 GB | **LBM3D Taichi 测试** |
| 08-02 21:35 | python3 | 4.89 GB | |
| 08-02 21:59 | python | 2.75 GB | |

崩溃链：LBM3D JIT + 大网格把 VM 自身 8GB（4GB RAM + 4GB swap）跑满 →
内核 `global_oom` 杀 Python/LBM 进程 → 连 `init.scope` 都被 oom-kill
（`init.scope: Failed with result 'oom-kill'`，峰值 2.7GB RAM + 3.5GB swap）→
用户会话塌掉 = 闪退。

### 结论
- 4GB 上限防的是"宿主被饿死"，防不了"VM 内 LBM3D 超过 VM 自身容量"。
- 主因：LBM3D Taichi JIT 内存尖峰 + 网格过大。叠加因素：local gateway 因
  weixin 配置（`dm_policy/group_policy: open` 但未开 allow-all）陷入每 ~14s 的
  崩溃重启循环，单次 ~700MB 且 "Failed to kill control group" 内存不回收；
  且 shadow/default/pa/dev 多实例并存约 1GB RSS。

### 规避手段（已写入 CONTRIBUTING.md）
1. 3D 网格 flow-only ≤ 100k、multi-physics ≤ 300k；默认 100×40×40=160k；
   跑 3D 测试严格串行、一次只编一个 kernel、小批量。
2. 任何 3D 前预检 `Committed_AS vs CommitLimit`（阈值 ~4.5/6.2GB）。
3. 别同时挂多个 gateway profile；先修 gateway 崩溃重启循环再跑大任务。
4. 需要 JIT 缓冲可上调 `.wslconfig swap=`（页面文件兜底，不饿宿主）或加
   swapfile，但 swap 慢，最后手段。
5. 崩溃后确认：`journalctl -k | grep -i oom` + `*.journal~` 文件数 +
   `init.scope: Failed with result 'oom-kill'`。
