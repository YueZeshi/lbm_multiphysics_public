# 2D 配置接口模糊测试与静默失败硬化（）

> 目标：用**随机构造的算例**考验 2D 求解器（及共享配置层）的鲁棒性，挖掘
> 「崩溃 / 静默错误 / NaN / 静默接受非法配置」四类既有缺陷并修复。
> 工具：`scripts/dev/fuzz_lbm2d.py`；回归测试：`tests/misc/test_config_robustness.py`
> （配置层）+ `tests/misc/test_fuzz_catalog.py`（工具自身不变量）。

## 0. 结论摘要

| 项目 | 结果 |
|------|------|
| 首轮（修复前，seed=11，44 例） | **26 例失败**（其中 15 例非法配置、11 例"合法"配置），18 例通过 |
| 首轮失败形态 | 全部是**零诊断崩溃**：裸 `KeyError` / `RuntimeError` / `NameError` / `IndexError` / `ZeroDivisionError`，调用方拿不到"哪一项非法" |
| 更隐蔽的一类 | 1 例非法配置被**静默接受**（`flow.type: "wal"` 拼错 → 被当成 wall 用，零告警） |
| 修复后（seed=11，44 例） | 非法配置全部变为**带诊断信息的 `ValueError`**；合法配置全部跑通且场量有限 |
| 退化网格专项 | 发现 1 格厚非周期轴**静默毁质量**（ρ→0 / NaN），新增 minimum-thickness 守卫拒绝 |
| 新增回归测试 | `tests/misc/test_config_robustness.py`：67 passed / 1 skipped（纯 Python，不触发 Taichi JIT） |
| **二轮（同一战役复跑，44 例）** | 仍剩 **3 例 `FAIL:SILENT_ACCEPT`** —— 判定器把它们和"合法归一化"混为一谈 |
| **二轮归因** | 2 例是**真缺陷**（`basic.precision: f128` 静默降成 f32 ×2、`module.chemistry: true` 缺化学段被无声丢弃 ×1），1 类是**判定口径漏洞**（归一化是否留告警未被检查） |
| 二轮修复后 | 3 例**确定性回放**全部 `PASS:REJECTED`（报错信息直指字段）；另借回归测试又揪出第 3 个真缺陷（非映射型 `chemicalProperties` → 裸 `AttributeError`） |
| **矩阵模式（`--matrix`，37 条变异各一例）** | 首跑 **1 例红**：`thermal_props_missing` 被静默接受 → 第 4 个真缺陷；修复后矩阵 **37/37 ALL PASS** |
| 回归测试（累计） | **114 passed / 1 skipped**（配置鲁棒性）+ **49 passed**（fuzz 工具自身）|
| 判定器硬化 | `expect` 语义细化为三分支，`reject-or-normalize` **必须留下告警**才算通过——静默归一化从此不可能蒙混过关 |
| 复杂度还账 | 我引入的两处越界已还清：`load_chemical_properties` 32→16、`build_case` 41→14（全仓 offender 19→16） |

## 1. 动机与范围

仓库既有验证线（`--verify` 系列、Poiseuille/Couette 对标）走的都是**精心构造的算例**。
它们能验精度，但验不到"配置空间的角落"——而配置层是唯一人机接口，写错一个字段名
不应该表现为 `KeyError: 'flowrate'` 或一段静默的 NaN 历史。

因此本轮把测试目标从「算例对不对」换成「**任意配置输入下行为是否可预期**」：
以模糊测试（fuzzing）方式随机采样配置空间，用**判定口径**区分四类结果。

范围：`src/LBM/app.py`（config→对象装载）、`src/LBM/config/*`（校验/加载/工厂）、
`src/LBM/common/_shared_io.py` 与三个格式的 `_io.py`（粘度）、`src/LBM/util/flag.py`。
2D 是主战场，但**修复全部落在共享路径**，3D/ax 同等受益（见 §7 边界）。

## 2. 方法：模糊测试器设计

### 2.1 采样空间

| 维度 | 取值 |
|------|------|
| 网格 | `1,2,3,4,5,6,8,10,12,16,24,32`（**含退化尺寸**：1/2 格域、3 格周期缝合列） |
| `dx` / `dt` | `1e-3,1e-2,5e-4,1.0` / `1e-5,1e-4,1e-3,1e-6` |
| 流式 / 碰撞 | `ab`\|`aa`\|`slbm` / `bgk`\|`mrt` |
| 粘度 | `1e-5…1e-2`，15% 概率取极端 `1e-8,1e-7,1e3`（ω→2 失稳） |
| 入口速度 | `0…0.2`，15% 概率取 `0.35,0.5,-0.4`（逼近低马赫上界/负值） |
| 模块开关 | 温度 / 化学 / 多孔 / 辐射（化学强制 `ab+bgk`，见 §7） |
| 边界 | 全周期 / 全壁面 / 周期x+壁y / 进出口+壁 / **逐面随机** |
| 几何 | `cylinder`(=`circle`) / `box`(=`rectangle`)，坐标为**物理量**（米） |
| 精度 / MRT | `f32`\|`f64` / `s_magic ∈ {1.0,1.2,1.64}` |

### 2.2 隔离设计（工程要点，踩过坑）

- **每例独立子进程**：Taichi 的段错误会直接打死宿主解释器，同进程跑模糊测试会丢掉
  整轮结果。
- **每例独立 `cwd`**：配置里 `outputControl.clear: true` 会 `rmtree` 输出目录；在共享
  cwd 下跑会误删上一例的输出（甚至更糟）。
- **不走 `runner.run(mode="verify")`**：`_run_verify` 把步进异常 catch 成 `ok=False`
  而不抛出，模糊测试器需要看到**真实异常类型**，因此子进程内手动复刻
  `_load_all → _load_initial → init_simulation → step`。
- 结果以单行 `##FUZZ##<json>` 回传（含 `verdict / exc_type / exc_msg / tb_tail /
  vmax / rho_min / rho_max / log_errors`）。

### 2.3 判定口径（本轮的关键设计）

裸 `verdict` 不足以判定成败，因为"抛异常"既可能是缺陷也可能是正确拒绝。口径：

| 类别 | 判定 |
|------|------|
| `valid` 类 | 跑完且 v/rho/T/物种全部有限 ⇒ PASS，否则 FAIL |
| `invalid` 类 + `ValueError`/`RuntimeError`（带诊断） | **PASS:REJECTED**（这是期望行为） |
| `invalid` 类 + 裸 `KeyError`/`IndexError`/`NameError`/`ZeroDivisionError` | **FAIL:DIAG_LESS** ——零诊断崩溃，调用方只拿到一个字典键名 |
| `invalid` 类 + `verdict=OK`（跑通了） | 取决于该变异的 `expect`，见下表 |
| 其它 verdict（`HARD_CRASH`/`TIMEOUT`/`NAN`） | FAIL ——无诊断信息可用 |

**二轮修正**：初版 `classify` 只认 `expect == "reject-or-normalize"` 一种豁免，于是
"允许归一化"与"必须拒绝"两项混在一起判，`expect: any` 的变异一旦跑通就直接记
`FAIL:SILENT_ACCEPT`，**丢掉了"归一化是否留痕"这个关键信号**。现按 `expect` 三分支：

| `expect` | 跑通（OK） | 显式拒绝 | 其它 |
|----------|-----------|---------|------|
| `reject` | `FAIL:SILENT_ACCEPT` | `PASS:REJECTED` | `FAIL:*` |
| `reject-or-normalize` | `PASS:NORMALIZED` \\* | `PASS:REJECTED` | `FAIL:*` |
| `any` | `PASS:ACCEPTED` | `PASS:REJECTED` | `FAIL:*` |

\\* **归一化必须留下告警**：`log_warnings == 0` 时记 `FAIL:SILENT_ACCEPT`。
`basic.streaming` / `basic.collision` 的未知值在 loader 里是 `logger.warning` + 回落
默认值，所以"跑通且零告警"等价于静默降级——正是靠这条口径把 `precision: f128`
被无声降成 f32 抓了出来（同一形态，前者留痕、后者不留痕）。

### 2.4 定向变异（37 项：`reject` 32 / `reject-or-normalize` 2 / `any` 3）

除随机采样外，对 `build_case()` 产出的配置做**点分路径变异**（绕过工厂自身的前置校验，
考的是加载/运行路径对任意 YAML 的鲁棒性）：未知 `flow.type`、缺 `flow.type`、丢整面、
缺 `flow` 段、`inlet` 无 `velocity`、`inlet_flowrate` 无 `flowrate`、`dt=0`/负、
`dx=0`/负、粘度 0/负/非数、`basic.name` 路径穿越、`clear` 指向 cwd、IC 负/NaN 密度、
几何负长度/字符串/过短、未知 EOS、缺化学段、缺热物性等。

二轮补充（每条都自洽，**不依赖采样器是否恰好生成了对应模块的算例**）：

| 变异 | 手法 | 期望 |
|------|------|------|
| `precision_unknown` | `basic.precision = "f128"` | reject（由 `any` 改判） |
| `chem_not_mapping` | `chemistry=true` + `chemicalProperties = "cantera.yaml"` | reject |
| `chem_section_without_flag` | section 声明 `mass_fraction` 但 `chemistry=false` | reject |
| `streaming_bogus` / `collision_unknown` | 未知枚举值 | reject-or-normalize（**必须告警**） |

### 2.5 变异矩阵模式（`--matrix`，二轮新增）

随机采样有个结构性问题：22 例非法算例只抽到 34 条变异中的一部分，而且**目录一增删，
`rng.choice` 的取数序列就变**——同一 `--seed` 不再复现同一批算例（二轮踩到过，见 §8）。
因此新增 `--matrix`：**每条变异各跑一例**，基准配置固定为全周期 8×4（内核只编译一次、
后续共享 JIT 缓存，整轮秒级），每条变异的 patch 都自洽（自己覆写开关与字段），
不依赖采样器是否恰好生成了对应模块的算例。

```
$ fuzz_lbm2d.py run --matrix --steps 3
[fuzz] matrix mode: 37 mutation(s), one deterministic base case each (steps=3)
```

它比随机采样更适合做**回归**：覆盖完整、结果确定、失败即定位到具体变异。

## 3. 结果

### 3.1 首轮（修复前）

`seed=1`（3 例冒烟）+ `seed=11`（44 例，22 valid / 22 invalid，6 步）：

```
verdicts: CRASH_PY 26, OK 18
```

按异常类型归类（26 例）：

| 异常 | 例数 | 代表 |
|------|------|------|
| `KeyError` | 7 | `inlet_flowrate` 缺 `flowrate` → `KeyError: 'flowrate'`；`basic.name` 穿越 |
| `ValueError` | 8 | IC 负密度、几何负长度 |
| `RuntimeError` | 5 | 丢面/精度未知/缺热物性 —— 消息可读但属"撞击式"失败 |
| `ZeroDivisionError` | 2 | `dt: 0` → `tLattice = int(startTime/dt)` |
| `IndexError` | 2 | 几何 list 过短 |
| `NameError` | 1 | `ic_nan`（NaN 经 YAML 往返后成标识符） |

**最值得记的一例**：`s11_0031_invalid`（`flow.type: "wal"`）在首轮被判 **OK**——
面停在构造函数默认值（wall），求解器一声不响地跑完。这是"非法配置静默接受"，
比崩溃更危险：结果看起来正常，物理含义却与配置意图不符。

### 3.2 根因归类

1. **装载器用 `elif` 链枚举 BC 类型，未知值静默落到末尾**（`app._load_flow_bc`）。
2. **必填项直接下标访问**（`flow["flowrate"]`、`flow["velocity"]`）→ 裸 `KeyError`。
3. **数值契约没有前置校验**：`dx`/`dt`/粘度接受 0、负数、非数。
4. **初场被"就地归一"**：`rho=2` 且零初速时被重置回 1.0（静默）；`rho=-1`/NaN 原样注入。
5. **`basic.name` 直接拼进输出路径**，未拒绝 `..`/分隔符。
6. **`clear: true` 对任意路径 `rmtree`**，未拒绝越界路径。
7. **几何/空间参数无结构校验**（list 长度、元素类型、有限性）。
8. **退化网格（某轴 1 格且两面非周期）静默毁质量**。
9. **既有契约（非缺陷，不改）**：`diffusionForm=mass_fraction` 的面/物种一致性要求；
   化学 + 障碍物 = 纯固相化学（`flags=16`）；化学仅 2D `ab+bgk`。

### 3.3 修复后

非法配置全部转为**带 face/字段名的 `ValueError`**；合法配置全部跑通（含此前失败的
`s11_0012`，见 §5）。

### 3.4 二轮：复跑同一战役后剩下的 3 例

首轮修复落地后按原样复跑（`seed=11`，44 例）：

```
verdicts: {"OK": 25, "CRASH_PY": 19}
outcomes: {"PASS": 22, "PASS:REJECTED": 19, "FAIL:SILENT_ACCEPT": 3}
```

3 例全部落在"**非法配置被静默接受**"这一类——首轮那一类只抓到 1 例，二轮变成 3 例，
说明判定口径变了（`any` 不再被当成豁免），而不是代码退化了。逐例归因：

| 算例 | 变异 | 实际行为 | 定性 |
|------|------|---------|------|
| `s11_0024_invalid` | `basic.precision = "f128"` | loader 走到 `default_fp = ti.f64 if precision in (...) else ti.f32` 的 `else`，**静默按 f32 跑完整轮**，validator/loader 均无告警，`--check-config` 退出 0 | **真缺陷** |
| `s11_0026_invalid` | 同上 | 同上（变异随机重复命中） | **真缺陷** |
| `s11_0043_invalid` | `chemistry=true` + 删掉 `chemicalProperties` | `load_chemical_properties` 在 `chemicalProperties is None` 处**直接 `return`**：无物种、无反应、无告警，`lb.chemistry` 却已是 `True` | **真缺陷** |

为什么 `streaming` / `collision` 的未知值**不算**同一类缺陷：它们在 loader 里是
`logger.warning("basic.streaming=%r unrecognized … falling back to %s")` + 回落默认值
——用户能看到。`precision` 的 `else` 分支连这句 warning 都没有；而精度不是风格问题
（辐射源项在 f32 下损失 80–90% 有效精度，见 `_config_loader` 原注释），因此两者
处理方式不同：**未知枚举值 = 带告警归一化；未知精度 = 报错**。

### 3.5 第三个缺陷：写回归测试时又揪出一个

给 `chemistry` 缺陷写回归测试时，用"非映射型化学段"做对照，结果对照组自己崩了：

```
chemicalProperties: cantera.yaml     # 把路径写在段的位置上
→ AttributeError: 'str' object has no attribute 'get'
   （_species_diffusion.py:179  chem.get("inertSpecie")）
```

这是典型的 `FAIL:DIAG_LESS`——用户拿不到"化学段本身类型就不对"这个信息。**之所以二轮
战役没抓到它，是因为变异目录里没有"把段替换成字符串"这一手法**；已补
`chem_not_mapping` 变异，并把该类型校验收进 `species_diffusion_form`（validator 与
loader 共用的入口），一处报错、两条路径同时生效。

### 3.6 第四个缺陷：矩阵模式首跑就抓到（热物性缺失）

二轮的 3 例修完后，用新加的 `--matrix` 跑全目录（37 条变异各一例），**首跑就红了 1 例**：

```
> [26/37] s1_0025_invalid   OK   FAIL:SILENT_ACCEPT   12.8s
         mutations=['thermal_props_missing']
         log_warnings=1  first_warning='initialCondition.thermal not specified.'
```

`thermal_props_missing`（`module.temperature=true` + 删掉 `thermalPropertiesFluid` 与
`thermalPropertiesSolid`）**跑完了 3 步、场量有限、零 error**。根因与 §3.4 的化学缺陷
一模一样，只是差一个模块：

| 路径 | 行为 |
|------|------|
| validator `_validate_thermal_section` | **已经**报错：`'thermalPropertiesFluid' not found (required when module.temperature=True)` |
| loader `load_thermal_properties_{fluid,solid}` | `if ... is None: return` —— **静默放行** |

于是 `--check-config` 说这份配置不合法，`python -m cli -c ...` 却照跑不误——两者判定
不一致，用户自然信那个"跑起来了"的。为什么二轮的随机战役没抓到它：`--n-invalid 22`
只从 34 条目录里抽了一部分，这条没被抽中；而矩阵模式**保证每条都跑到**。

修复：把守卫做成 `_require_thermal_section()`，两个 loader 共用，`isThermal=True` 且
对应段缺失即 `ValueError`，与 validator 完全对齐。全仓扫描 63 个 `temperature: true`
配置，**无一缺失任一段**，故零误伤。

> 小结：这一轮真正抓到缺陷的**不是**随机采样，而是"把目录跑满"的确定性矩阵。
> 随机采样的价值在于探索未知手法（新变异从哪来），矩阵的价值在于**守住已知手法**。

### 3.7 修复后的终态验证

| 验证 | 结果 |
|------|------|
| 矩阵模式（37 条变异各一例，3 步） | **ALL PASS** —— 32 `PASS:REJECTED` + 2 `PASS:NORMALIZED` + 3 `PASS:ACCEPTED` |
| 随机战役（`seed=23`，24 例 = 18 合法 + 6 变异，4 步） | **ALL PASS** —— 18 `PASS` + 5 `PASS:REJECTED` + 1 `PASS:ACCEPTED` |
| 二轮 3 例失败算例确定性回放 | 3/3 `PASS:REJECTED`（`basic.precision='f128' …` / `module.chemistry=true requires …`） |
| 回归测试 | `test_config_robustness.py` 114 passed / 1 skipped；`test_fuzz_catalog.py` 49 passed；`tests/misc` + 化学配置 267 passed |
| 静态检查 | 改动文件 ruff / mypy 全绿 |

两条 `PASS:ACCEPTED` / `PASS:NORMALIZED` 的说明见 §2.3 的 `expect` 表：前者是
"大小写/空路径这类明确允许归一化"的变异，后者是"回落默认值但**留下了告警**"的
`streaming`/`collision` —— 与升级为报错的 `precision` 正相反，这个对照就是判定口径
收紧后的核心区别。

## 4. 修复清单

| 文件 | 行为变化 |
|------|----------|
| `util/flag.py` | 新增 `FLOW_BC_TYPES`：loader 与 validator 的**单源真相**（leaf 模块，不拉 Taichi） |
| `app.py` `_load_flow_bc` | 未知 `flow.type` → 显式 `ValueError`（列出合法值）；缺 `velocity`/`flowrate` → 报错带 face 名 |
| `app.py` `load_boundary_conditions` | 缺 `boundaryCondition`/缺 face/缺 `flow` → 显式报错；调用新的 minimum-thickness 守卫 |
| `app.py` `_load_flow_ic` | `rho` 必须正有限、`velocity` 必须有限、2D 非零 `uz` 报错；`keep_initial_fields` 改为 `rho!=1.0 or 非零初速` |
| `app.py` `load_time_and_output_control` | `clear: true` 经 `_guard_clear_output_dir`，拒绝含 `..` 或解析为 cwd 的路径 |
| `config/_config_loader.py` | `basic.name` 非空且拒绝路径分隔符/`..`；`DX`/`DT` 必须正有限；geometry 必须为 ≥2 项的正有限数 list |
| `config/_config_validator.py` | 未知 `flow.type` 由 warning 升为 **error**；补 `inlet_flowrate` 缺 `flowrate` 的 error；face/flow 非 dict 报错 |
| `config/_case_factory.py` | `build_case` 支持 `flowrate`/`uconv`；BC 类型前置校验 |
| `common/_shared_io.py` + `LBM2D/LBM3D/LBM_ax/_io.py` | `set_viscosity` 统一经 `_checked_constant_viscosity`：非数/非正/非有限 → `ValueError` |

二轮追加（同为共享路径，3D / ax 一并受益）：

| 文件 | 行为变化 |
|------|----------|
| `util/flag.py` | 新增 `PRECISION_F32/F64/PRECISION_TYPES` + `normalize_precision()`：精度别名的**单源真相**；未知值抛 `ValueError`（不再回落 f32） |
| `config/_config_loader.py` `load_basic_config` | 精度解析改走 `normalize_precision`（`f32/float32/single/f64/double/float64` 之外一律报错） |
| `config/_config_loader.py` `load_chemical_properties` | `chemistry=true` 但缺 `chemicalProperties` → `ValueError`（原为静默 `return`） |
| `config/_config_validator.py` `_validate_basic_section` | 未知 `basic.precision` → error（与 loader 同源判定） |
| `config/_config_validator.py` `_validate_chemical_section` | `chemistry=true` 缺段 → error；非映射段只做防崩守卫（类型错误由 `species_diffusion_form` 统一报，避免一条问题报两次） |
| `config/_species_diffusion.py` `species_diffusion_form` | 非映射型 `chemicalProperties` → `ValueError`（原为裸 `AttributeError`） |
| `run/preflight.py` `_parse_config` | 估算器复用 `normalize_precision`；未知精度取**保守 8 字节**估算（估计器永不阻断，loader 才是裁定者） |
| `scripts/dev/fuzz_lbm2d.py` | 判定器三分支（`reject` / `reject-or-normalize` 需告警 / `any`）；`--skip-existing` 续跑也走同一判定并计入 `outcomes`（原实现会漏统计、把上一轮的 FAIL 洗成 ALL PASS）；新增 `--matrix` 变异矩阵模式 |

**顺手还的复杂度账**（`make check-complexity`，阈值 CC≥30）：

| 函数 | 变化 | 做法 |
|------|------|------|
| `_config_loader.load_chemical_properties` | 32 → **16** | 我的化学守卫（+3）把它推过了阈值，属**新引入的越界**，必须还账：`type: input` 的物种/反应循环抽成 `_load_input_species` / `_load_input_reactions`（＋ `_specie_unit`），逐句搬运、语义不变 |
| `_case_factory.build_case` | 41 → **14** | 上一轮我加的 BC 前置校验与逐面构造（+7）同样还账：参数守卫抽 `_check_build_axes`、整个 `boundaryCondition` 构造抽 `_build_boundary_section` |

`_case_factory.build_case` 在我改动前就已是 34（既有超标），`_build_boundary_section` 抽出后为 20，均在阈值内。全仓 offender 数 19 → **16**（其余 16 个全在未改动的文件里，属既有欠账；`scripts/ci/complexity_baseline.txt` 目前是**空基线**，所以门禁把所有既有 offender 都标成 NEW —— 见 §7）。

设计原则：**非法配置必须在最早能判断的位置显式失败，且消息要能直接定位到字段**
（仓库既有的「不静默降级」约定）。`FLOW_BC_TYPES` / `PRECISION_TYPES` 抽到 leaf 模块
是为了让 validator 与 preflight 不必 import `app`/Taichi。

## 5. 退化网格守卫的物理依据

`_check_minimum_thickness` 拒绝「某轴只有 1 格、且该轴两面不都是 periodic」的配置。
理由：此时两个面作用于**同一个格点**，边界重构没有任何内部邻居可用，实测：

| 退化配置 | 实测后果 |
|----------|----------|
| `ny=1`，上下 `symmetric`/`symmetric` | ρ → **NaN** |
| `ny=1`，上下 `wall`/`wall` | ρ → 0（−100%） |
| `nx=1`，左右 `inlet`/`outlet` | ρ → **NaN** |
| `ny=1`，wall + periodic 混搭 | ρ → 0.08 |

这些都不是"精度差"，而是**质量被静默销毁**（60 步内即可见）。因此升级为硬拒绝，
并在模糊测试器的采样器里同步该约束（退化轴强制两面 periodic）。

## 6. 回归测试

`tests/misc/test_config_robustness.py`（`pytestmark = pytest.mark.config_validation`）
用 `_StubSolver` 记录 BC 调用，纯 Python 覆盖：未知/缺失/映射型 BC 类型拒绝、
`inlet`/`inlet_flowrate`/`outlet_convective` 必填项、`axis` 仅轴对称放行、
validator 与 loader 判定一致、`DX`/`DT`/geometry 数值校验、`basic.name` 穿越、
`clear` 越界、粘度校验、工厂可表达性；另有 minimum-thickness 的成对用例。

二轮追加两组：

- `TestPrecisionGuard`：`normalize_precision` 的别名表与拒绝表（含 `None`/`True`/数字）、
  loader 拒绝未知精度 / 接受全部合法别名 / 缺省回落 f32、validator 与 loader 判定一致、
  preflight 估算器**不抛异常且不下估**（未知 → 8 字节）。
- `TestChemistryRequiresProperties`：工厂确实产出了它所开启的段（守住其余用例的前提）、
  loader 拒绝缺段 / 拒绝非映射段、loader 仍接受完整化学配置（`MagicMock` 吸收 setter
  调用，**证明新守卫没有伤到可用路径**）、`chemistry=false` 时不受影响、
  validator 与 loader 判定一致。

小计 **114 passed / 1 skipped**（1 skip 为 `axis` 仅轴对称的约定用例）。另有
`tests/misc/test_fuzz_catalog.py`（**49 passed**）钉住模糊测试器自身的不变量：变异名唯一、
`expect` 取值合法、**每条变异都能构造出完整配置**（patch 路径写错会在这里就炸）、
判定器三分支语义、以及 `cmd_run` 在随机/矩阵**两种模式下都能起跑**——最后这条是真事：
改 `--matrix` 时把随机分支的 `specs` 初始化删掉了，矩阵照跑、随机模式直接
`UnboundLocalError`，只因为手跑了一次才发现。

## 7. 边界与未处理项（**别当成回归**）

- **既有契约不是缺陷**：`mass_fraction` 的 28 个 config 契约、化学+障碍物（纯固相化学）、
  化学仅 2D `ab+bgk` —— 求解器已显式拒绝，模糊测试器的采样器已避开。
- **本次只硬化了 2D 主路径的共享层**：3D / `LBM_ax` 走同一套 config 与
  `_shared_io`/`_io` 校验（已受益），但 3D 的 `init_field3` 多通道 `concatenate(axis=3)`
  等既有缺陷不在本轮范围。
- **AA 单缓冲边界时序偏差**是已知不可修项（见 CONTRIBUTING.md），模糊测试器不区分 AB/AA 的
  精度差异，只看有限性与异常。
- **仍未升级为报错的静默默认值**（已观测，判定为无害，勿当缺陷）：
  `outputControl.vtk.path: ""` 会被 `exportPath = "output"` 静默替换（路径确实生效，
  且配 `clear: true` 时已被 `_guard_clear_output_dir` 拦下）；`outputControl.log.interval: 0`
  只影响打印节奏。两者都留在 `expect: any` 档。
- **判定口径收紧后的约定**：任何"配置写了却不生效、又不留告警"的字段都会立刻暴露成
  `FAIL:SILENT_ACCEPT`。今后若要引入某个带告警的归一化行为，必须同时把对应变异的
  `expect` 改成 `reject-or-normalize`，否则门禁会（正确地）把它当缺陷报出来。
- **`make check-complexity` 目前是全红状态，且与本次改动无关**：基线文件
  `scripts/ci/complexity_baseline.txt` 只有 3 行注释（**空基线**），而门禁语义是
  「当前 offender 集合 ⊆ 基线」，于是仓内**每个** CC≥30 的函数都被标成 `(NEW)` 并判 FAIL。
  实测：本次把我引入的两处越界还清后，offender 由 19 降到 16，剩余 16 个全部位于未改动的
  文件（`LBM_ax/_flow.step_ab_scalar_sources` CC=105 等）。**推荐后续单独一个提交处理**：
  要么逐个重构，要么跑一次 `--update` 把既有欠账登记进基线（此后门禁才真正能拦住新增）。
  本轮**没有**擅自 `--update`——那会把别人的欠账和我自己的改动一起"合法化"。

## 8. 复现

```bash
# 一轮战役（每例独立子进程；退出码非 0 表示有 FAIL）
.venv/Scripts/python.exe scripts/dev/fuzz_lbm2d.py run \
    --seed 11 --n 44 --n-invalid 22 --steps 6 --timeout 300 --out tmp/fuzz2d
# 结果：tmp/fuzz2d/results.jsonl（含 knobs / exc_type / log_errors 便于分类）
# 单例复现（把 results.jsonl 里的 knobs 还原成可读配置）
.venv/Scripts/python.exe scripts/dev/fuzz_lbm2d.py replay <case.json>
```

**注意（二轮踩到的坑）**：`MUTATIONS` 增删会改变 `rng.choice` 的取数序列，**同一
`--seed` 不再复现同一批算例**。因此二轮验证没有重采样，而是**回放**二轮失败算例的
原始 `case.json`（`tmp/fuzz2d_fixed2/run/<id>/case.json`），并按新目录重新赋 `expect`：

```bash
.venv/Scripts/python.exe tmp/replay_fixed2_failures.py
# s11_0024_invalid  precision_unknown  -> PASS:REJECTED
# s11_0026_invalid  precision_unknown  -> PASS:REJECTED
# s11_0043_invalid  chem_no_section    -> PASS:REJECTED
```

回归门禁：

```bash
.venv/Scripts/python.exe -m pytest tests/misc/test_config_robustness.py \
    tests/misc/test_fuzz_catalog.py tests/misc/test_check_config_validation.py -q
```

二轮回归首选**矩阵模式**（覆盖整个目录、确定、秒级）：

```bash
.venv/Scripts/python.exe scripts/dev/fuzz_lbm2d.py run --matrix --steps 3 --out tmp/fuzz2d_matrix
# [fuzz] ALL PASS          # 37/37：32 PASS:REJECTED + 2 PASS:NORMALIZED + 3 PASS:ACCEPTED
```

用户接口层复核（三条缺陷各给一条明确报错，合法精度仍 PASSED）：

```bash
# 逐条 --check-config：unknown precision / chemistry 缺段 / 化学段非映射 → exit 1
# 合法别名 precision: double  → exit 0（Configuration validation: PASSED）
```
