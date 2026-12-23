# ax 热解：把 `rhos` 刷新真正接到「没声明演化区」的腿上（登记项 §7.1 结案）

Date:.  Branch `feat/ax-idealgas-expansion-source` @ `edf9db7a` + this change.
Closes `tests/docs/experiments/ax_ofcp_t688_param_benchmark.md` §7.1
（**本轮登记的未决项第 1 条**，也是该文档自评「本批最大的未决项」）与 §1.1
「REACH LIMIT：这条修复够不到它要修的腿」。
Instrument: `scripts/experiments/ax_rhos_refresh_reach_probe.py`（在版本控制里，本轮作为判决台的复现源）
＋ 新门 `tests/axisym/test_ax_rhos_refresh_reach.py`。

## 0. 一句话

`DSH_AX_REFRESH_RHOS` 默认 ON，但它**够不到** `ax_ofcp_T688_*` 家族：`rhos` 的写
在 `if env:` 里，`env = _evo_mask > 0`，而 `_evo_mask` 只由
`set_porosity_evolution` / `set_darcy_udf` 写，这两个 setter 只在配置声明了
`porosityEvolution` / `darcyUdf` 时才被 `app.py:1156` / `:1172` 调用 ⇒ 整个家族
两个键都没有，刷新每步都在跑却**什么都不写**。本轮给它补一个 mask 源，并把这条
判据变成会执行的（门），依据是仓规「补门在前、动代码在后」。

## 1. 缺陷的量化（修复前，本工作树复现）

活体探针，`configs/ax_ofcp_T688_rhosfix.yaml`，敲掉一个 `is_solid` FIX 物种的 30 % 再步进 2 步：

```
poro_evo=False  darcy_udf_on=False  _ab_refresh_rhos=True  evo_refresh_interval=1
_evo_mask>0 cells = 0   solid>0 cells = 281
before: median rhos/Sum = 1
after : median rhos/Sum = 1.42857
rhos moved  : False  max|drhos| = 0
solid moved : False
Sum fell by : 1.42857
VERDICT: the refresh does NOT reach this leg (mask cells = 0); rhos stays frozen
         while the solid burns down -- the stale divisor is still in force
```

（该读数与 归档的 `_tmp/probe_rhosfix_reach.py` 逐项相同 ⇒ 缺陷在树上
稳定复现，不是一次性环境读数。）

**为什么这是错的**：`rhos` 是表观固相密度，代码与 docstring 都断言它等于
`Σ(solid FIX)`。固相烧掉后 `Σ(solid FIX)` 掉到 142 kg/m³ 而 `rhos` 仍是 630，
三本固相侧热账（LTNE 交换 / 反应热 / 出生焓）除 `cp·rhos` ⇒ **除数是初值**，
t = 1201 s 实测偏 4 倍（15 条战役腿 4.01…4.56，定义上应为 1.0）。

## 2. 修复

`LBM_ax/_io.py::seed_rhos_refresh_envelope()`，从 `app._load_poro_solid` 在
**两个 setter 之后**调用：

- **只在 mask 为空时**填充固相包络 ⇒ 声明了演化区的腿，其多区 `mask` 语义
  **逐字保留**（薄生物质层 + 壁 + 填料这类多区病例的 scope 不受影响）。
- **只在 `_ab_refresh_rhos` 为真时**填充 ⇒ 逃生舱
  `DSH_AX_REFRESH_RHOS=0` **行为上完全惰性**（这条 flag 若不再惰性，就成了
  「不改物理」的谎称）。
- **核内零语句变化**：`refresh_evolution_fields` 一个字没动。孔隙/Darcy 两条臂
  由 `ti.static(self.poro_evo)` / `ti.static(self.darcy_udf_on)` 编译期门控，
  在本家族两条都是常量 False ⇒ 补 mask 只可能点亮 `rhos` 写这一条。

`poro_evo` 为假而 `env` 为真时，kernel 里 `s` 仍取 `self.solid[i, j]` 原值，
`solid` 不负写入 ⇒ 探针的 `solid moved: False` 在修复后仍然成立（见 §3）。

## 3. 修复后读数（同一探针，同一夹具）

```
poro_evo=False  darcy_udf_on=False  _ab_refresh_rhos=True  evo_refresh_interval=1
_evo_mask>0 cells = 281   solid>0 cells = 281
before: median rhos/Sum = 1
after : median rhos/Sum = 1
rhos moved  : True  max|drhos| = 189
solid moved : False
Sum fell by : 1.42857
VERDICT: the refresh DOES reach this leg -- rhos followed the solid FIX book
```

四点：
1. **包络恰好等于固相包络**：281 == 281。
2. **`rhos` 跟着 FIX 账本走**：`moved: True`，且 `rhos/Sum` 在转化后**仍是 1.0**
   —— 不是「动了」，是「动到了它声明的定义上」。
3. **`solid moved: False`**：`poro_evo` 为假，固相分数不负写入 ⇒ 本轮只动除数，
   不动固相体积分数。这是刻意的（改固相 = 改几何与热容，属另一决策）。
4. **`max|drhos| = 189`**：写入了真实数值量级，不是 ulp 噪声。

## 4. 门（先于修复存在，README 即「门要有牙」）

`tests/axisym/test_ax_rhos_refresh_reach.py`，三根柱子：

- **活性腿** `test_refresh_reaches_a_config_with_no_evolution_zone`（slow）：
  敲固相 ⇒ `rhos` 必须**跟着动**，且必须**等于**转化后的 FIX 和。判据同时打印
  固相和确实掉了（`fell > 1 + 1e-6`），否则「rhos 没动」是空转绿。
- **scoping 腿** `test_declared_evolution_zone_mask_still_wins`：**零 JIT**。
  声明了区带的 `mask` 仍是权威 —— 用 setter 级受限区带直接钉多区语义。
- **flag 腿** `test_mask_source_follows_the_flag[0/1]`（零 JIT）：`=0` 时
  **不得**凭空长出包络；`=1` 时必须有包络。
- **契约腿** `test_no_solid_specie_means_no_specie_to_sum`（§4.3 的第三道门，
  §4.3.1 说明它今天不咬人、为何仍然保留）。

**门的活性是量出来的**：修复前 = `1 failed, 2 passed, 1 deselected`（红的是
`flag[1]` 与 scoping 腿的两枚早期误判，见 `tests/axisym/test_ax_rhos_refresh_reach.py`
docstring）；修复后 = **4 passed**。

### 4.1 建门期间两次「判据自己的错」（按仓规如实留档）

第一版 scoping 腿断言 `mask != solid` 在**未修复树**上就红，原因与缺陷无关：
该夹具 `zone: None` ⇒ 声明区带**合法地覆盖整个固相包络**（实测
`mask cells 1006` == `solid cells 1006`）。第二版改成二次调用 setter 又红，
仍是判据的错：`_evo_mask` **跨 setter OR-累加**（多区设计），loader 那次的
全包络还在 mask 里（1006 → 1556）。两版都是**判据的错，不是代码的错** —— 这类
误判若不留下，下一次「门红了」就会被误读成「改动引入了回归」。

### 4.2 与既有门的关系（不重叠，结构上覆盖不到）

`tests/axisym/test_ax_evo_refresh_device.py` 的 oracle 腿夹具**显式声明**
`porosityEvolution` + `darcyUdf`，所以 `_evo_mask` 从来非空 ⇒ 它**结构上**
看不到 reach limit。这与 报告 §5 那行「该 oracle 的 `else` 分支按
`poro_evo` 门 rhos」是同一件事，本轮用一条门把它补上。

## 4.3 把 mask 放宽后**可能**制造的一个新缺陷 —— 坐了牢、但如实登记它今天不咬人

把 mask 补到「没声明演化区」的腿上，等于让刷新在这些腿上**第一次**写 `rhos`。
核内是 `self.rhos[i, j] = rho_sol`，`rho_sol` 是对 `sp_fix_is_solid[k]` 求和。
一个**有多孔固相但没有任何 `type: solid` 物种**的算例，其 `rho_sol` 恒为 0
⇒ 包络内 `rhos` 被写成 **0** ⇒

- `_step_sources.py` 的固相体积源以 `rhos > tol` 为门 ⇒ **固相热源被静默摘掉**
  （A4/A9「一个被声明的键静默什么都不做」家族，反过来方向）；
- `_solid_diffusivity` 的 `rhos_matrix = rhos/solid` ⇒ 分母为 0，拿一个天文
  数字的 `D`。

处置 = 在 `seed_rhos_refresh_envelope()` 里加第三道门
（`if not any(self.sp_fix_is_solid): return False`）。

### 4.3.1 **但它的杀伤范围是量出来的，不是我断言的（本轮自己的回撤）**

第一版这一节写的是「11 条可达路径，不是理论风险」，并配了一条断言
「夹具必须带非零种子 `rhos`」的门腿。**那条门腿当场就红了**，逼出实测：

| 检查 | 读数 |
|---|---|
| 11 条无固体物种配置里，`temperature: true` **且 ax** 的 | **0 条** |
| 其余 11 条 | 9 条 ax 但 `temperature: false`；2 条是 3D |
| `add_rho_solid` 在 `temperature: false` 时 | **直接 return**（`common/_shared_io.py:273`）⇒ `rhos` 恒 0 |
| 在 `vv_sphere_flow_solid.yaml` 上**绕过门**手工塞 mask 再步进 | `rhos moved = False`，`max\|d\| = 0`（0 写 0） |

⇒ **今天没有任何出货腿会因为这道门而改变行为**。第三道门的价值是「下一个
thermal + 多孔 + 无固体物种的配置会被响亮拒绝，而不是静默把一个热容分母归零」。
普查工具 `scripts/experiments/ax_rhos_refresh_reach_census.py` 因此把口径拆开报
（`ax+temperature` = 0 / inert = 11），门腿也随之降级为**契约腿**
（`test_no_solid_specie_means_no_specie_to_sum`：断言 `sp_fix_is_solid` 为空时
方法拒绝），并把这段 caveat 写进 docstring 与 `_io.py` 的注释。

**这条要记的教训**：普查给出 11 的时候，我读成了「11 条会被我改动伤害的腿」。
真正的问句是「这 11 条里，`rhos` 在种子上非零的有几条」——那才是伤害的前提。
**分类计数要用伤害前提去切，不能用表面相似性去切。**

## 5. 归档腿影响（登记，未做）

- **战役腿数字会动**：`rhos` 除数从初值变成随燃烧下降的值 ⇒ 三本固相热账的
  幅度改变 ⇒ `te`/`char` 等锚点会移动。**这是本修复的目的**，不是回归。
- **归档 A/B 本轮未做**（`ax_ofcp_T688*` 每条 240 000 步 ≈ 数小时/腿）。按仓规
  「改物理必须有 A/B」，登记为下一步；A/B 的便宜路径 = 用
  `ckpt_ofcp_T688_paperprop/step_0010000.npz`（t = 50 s）做 checkpoint 重启，
  pre-fix 代码 = `7e657951^`（`ax_ofcp_t688_param_benchmark` §7.2 已量出
  `HEAD:` 已是修复后）。
- **`DSH_AX_REFRESH_RHOS=0` 可一键回到 行为**，A/B 的对照臂可直接用它
  而不必切码树。
- **11 条无固体物种的 V&V 腿由 §4.3 的门挡在刷新之外** ⇒ 它们的 `rhos` 保持
  种子值、逐位不动（门腿 `test_a_solid_with_no_solid_specie_keeps_its_seeded_rhos`
  逐步断言）。**（回撤：该门腿已改名/降级为契约腿
  `test_no_solid_specie_means_no_specie_to_sum`，见 §4.3.1——那 11 条腿的
  `rhos` 本来就是 0，逐位不动与这道门无关。）**

## 6. 道次（绑本工作树）

| 项 | 读数 |
|---|---|
| `compileall -q src tests scripts` | **EXIT=0** |
| `ruff check --isolated --select F821,F811,E9 src tests scripts` | **All checks passed** |
| `ax_rhos_refresh_reach_census.py`（零 JIT 静态普查，§4.3） | 255 armed / 11 无固体物种，其中 **ax+temperature = 0** |
| `tests/axisym/test_ax_rhos_refresh_reach.py`（`-m "slow or not slow"`） | **5 passed / 0 failed**（474.48 s，含 §4.3 契约腿） |
| 活体探针 `ax_rhos_refresh_reach_probe.py` | 翻到 DO REACH（§3） |
| `tests/axisym/test_ax_evo_refresh_device.py`（`-m "slow or not slow"`） | **8 passed**（692.89 s） |

`test_ax_rhos_refresh_reach.py` 全模块（含 §4.3 契约腿，`-m "slow or not slow"`）
= **5 passed / 0 failed**（474.48 s）。**加第三道 guard 之前 = 4 passed**
（484.99 s）——那一轮红腿 `flag[1]` 已转绿，是「门有牙」的直接证据。
两次读数都跑在同一条命令形式上，模块内 2 条腿带 `slow` 标记 ⇒ 必须
`-m "slow or not slow"` 才收集全，默认道只收 3 条。

**未做**（登记）：ax 快道全量 / slow 道（成本 3 h 量级，且
`test_ax_temperature_mapping` 一个模块占快道墙钟 77 %）；战役腿 A/B（§5）；
`docs/design/ax_pyrolysis_defect_diagnosis.md` 的 P1/P2/P3 清单。
