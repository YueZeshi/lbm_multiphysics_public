# LBM2D 历史遗留问题巡检（）

触发 = 用户「LBM2D 好久没开发了，看看有什么历史遗留问题」。分支 `develop`。
范围 = `tests/flow/test_lbm2d*` + `tests/scalar/test_lbm2d*` 共 19 个模块（191 条腿），
13 个纯 2D config，`src/LBM/LBM2D` 15 模块 ~11k 行。

结论：**代码不老**（90 天内 145 次提交，ax 是 353；最近一次 10-11），
**但有一枚真红 + 一枚承重门不进快道 + 一枚僵尸门**，且那枚真红正是
「推导界打开稳定窗」这一族的 2D 首例。

---

## 1. 真红：`test_lbm2d_poiseuille` 的 NaN（已修）

### 现象

`TestPoiseuilleLBM::test_velocity_profile_parabolic` 在 500 步后读到 `wall u=nan`。
模块其余 5 腿通过。这是 2D 最承重的验证基准（Guo 体力驱动 + halfway 壁）。

### 根因链（逐环实测，非读码推断）

1. 夹具（`tests/flow/test_lbm2d_poiseuille.py`）请求 `nu=1e-4`，dx=2e-3，dt=5e-5 ⇒
   `nu_lu = 0.00125`，`tau = 0.50375`，**`omega = 1.9851`**。
2. `_flow.py:365/950` 的 BGK 流动内核一直在 `omega = ti.min(omega, OMEGA_BGK_MAX)`。
3. `OMEGA_BGK_MAX` 原是字面量 **1.8**。 `9b254748`（标题为
   **tenet(ax)**：OMEGA_BGK_MAX 变推导界、违规 REFUSE）把它改成 `1/TAU_MIN = 1.9996`。
4. **这是一个三格式共用常量**——旧注释自证「LBM2D._flow / LBM3D._evolution /
   LBM_ax._flow 三套 BGK 流动内核都在这个值上取 min」，读取点 44 处
   （2D 8 / 3D 15 / ax 17 / common 4）。
5. 于是 (1.8, 1.9996] 这扇窗被打开：1.9851 在窗内 ⇒ 从「被静默钳到 1.8」变成
   「原样放行」⇒ **该通道在此 omega 不稳定** ⇒ NaN @~330 步。
6. 测试自 未再改动，而 2D 快道自 起没人跑 ⇒ 红了一个月没人看见。

### 实测稳定边界（夹具同几何/同体力/同 DT-DX，f32，500 步）

| omega | nu_phys [m²/s] | 结局 |
|---|---|---|
| 1.86 | 1.0036e-03 | 稳定斜坡，umax≈f·t=0.01 |
| 1.93 | 4.8359e-04 | 稳定斜坡 |
| **1.95** | 3.4188e-04 | **爆炸：umax 13.5**（线性斜坡应为 0.01）|
| 1.97 | 2.0305e-04 | NaN @400 步 |
| 1.9851 | 1.0008e-04 | NaN @330 步（旧夹具点）|

f64 侧同一张表（1.97/1.98 时 umax 2.7e5 / 4.9e18 = 已爆但未及溢出，1.9851 才 NaN @470）⇒
**边缘不随精度移动**（与 ax 那条「存在性依赖精度」的失稳不同族——这一条稳健地不稳）。

**推导界不是壁面通道的实际稳定界**：τ>0.5 ⇔ ω<2 是无界均匀格子的线性条件；
本通道实测边缘在 ω≈1.94。老的 1.8 余量恰好坐在稳定区内（所以钳位时代一切正常），
新的推导界 1.9996 坐在窗外。⇒ 「把工程余量换成推导界」在 ax 上是对的，但抬高一个
**共用**常量等于给全部格式开同一扇窗，而 2D/3D 的窗沿在哪从没测过。

⚠ **ax 的 `_check_bgk_omega_floor` 拦不住这类算例**：它拒绝 omega > 1.9996，而窗内的
1.9851 通过了它。若要 2D 也有响亮拒绝，阈值必须是实测边缘而非推导界（**本报告只注册，**
**不实施**——那是一个三格式对齐的求解器级改动）。

### 处置

* 夹具粘度 `1e-4 → 1.481481e-3`（= omega 恰 1.8，即钳位时代它**实际运行**的点，
  粘度换算写在夹具注释里）。6 passed。
* 新门 `tests/flow/test_lbm2d_channel_stability_edge.py`（3 腿，种回验证有齿）钉住上面
  那张实测表：低侧 1.86 必须稳、高侧 1.95 必须爆、旧夹具点 1.9851 必须 NaN。
  双向齿：方案变更稳定（1.95 不爆）会红、变更不稳（1.86 也爆）也会红。

### 快道最终读数（`run_tests_serialized.py tests/... -m 'not slow'`）

`PASS: 12  FLAKY-PASS: 0  SKIP(零收集): 6  FAIL: 1  (total 19)`

唯一红 = poiseuille（上文已修，复验 6 passed）。零收集 6 个 =
`conservation_gates` / `slbm_flow` / `rosseland` / `scalar_bc_audit` / `scalar_fixes` /
`lbm2d_et` —— 全部是模块级 slow 标记（§2），不是故障。

---

## 2. 承重门不进快道：2D 绝对守恒

`tests/flow/test_lbm2d_conservation_gates.py` 是 **模块级 `pytestmark = pytest.mark.slow`**
⇒ 快道收集 0 腿。它记的是 2D 绝对质量守恒（species/thermal blob，AB/AA 双路）——
「2D 漏掉绝对守恒的唯一一层」（模块 docstring 自陈）。slow 道实测 **4 passed / 24.7 min**。

后果：说「2D 快道全绿」时不含守恒内容；2D 守恒只在 slow 道有人看。24.7 min 主要是
两腿的 JIT + f64 blob 跑。**未改**（是否拆进快道属性能预算决策），但引用快道绿时
必须带这个限定。

快道收集面总账（AST 统计）：191 腿中 **57 腿（30 %）slow-only**，快道收集 134。
零收集模块 3 个：`test_lbm2d_et`（4/4 slow）、`test_lbm2d_rosseland`（7/7 slow）、
`test_lbm2d_slbm_flow`（3 slow + 3 xfail）。

---

## 3. 僵尸门：Park 879 K 产率回归（未修，登记）

`tests/scalar/test_lbm2d_chemistry.py::test_park_879k_char_within_range` 挂着
`xfail(strict=True)`，理由写的是「park_validation helper module torn down in 3e04f036
(R7 hygiene) — test needs a rewrite; ModuleNotFoundError on import」。

实测：`park_validation` 模块**全仓已不存在**（`Get-ChildItem -Recurse park_validation*`
零命中）。⇒ 这条腿现在测的是「import 会失败」，不是「879 K 产率 ∈ [0.08, 0.18]」。
一个真正的物理判据（Park 回归）以僵尸形式挂着。**未修**——重写需要重建夹具的物种/
反应/几何链路，是独立任务；登记于此。

---

## 4. 顺带核实（都是「看起来像问题、实际干净」）

* **配置面干净**：13 个纯 2D config 全部 `--check-config` 0 error 0 warning。
  `vv_poiseuille_inout.yaml` 带 `flowFormat: strict` 看似 ax-only 键混入 2D config，
  但该 config 自身 `axisym: true`，属合法（我第一轮的正则 `axisym:\s*true` 因
  大小写漏了 `True` 而误判——**仪器教训：判据自己也要过种回验证**）。
* **A2 职责头 15/15 全覆盖**（`Role:` + `Callers:`）。
* **退役键零命中**：2D config 里无 `thermalPressure` / `stefanFlow` / `pyroMassSourceTCalib`。

---

## 5. 登记未做

1. **2D/3D 的 omega 响亮拒绝**：阈值应为实测边缘（~1.94）而非推导界 1.9996；三格式
   对齐的求解器级改动，未实施。
2. **3D 侧同一扇窗未测**：44 处共用读取点中 3D 占 15 处，其壁面通道的窗沿未测。
3. **守恒门是否拆进快道**：性能预算决策，未做。
4. **Park 879 K 僵尸腿重写**：需重建 park_validation 链路。
5. **本轮未做 slow 道全量**：19 模块只有 3 个 slow-only 模块里的 1 个（守恒门）在本轮
   slow 道跑过；et/rosseland/slbm_flow 的 slow 腿未跑。