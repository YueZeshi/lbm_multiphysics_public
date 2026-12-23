# ax 热解：删掉不存在的干燥反应（N2 不再参与任何反应），并把 mass_fraction 真正跑一次

Date:.  Branch `develop` @ `7c5f836a` + this change.
Config under test: `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt_ab1.yaml`
Instrument: `scripts/experiments/ax688_pyro_long_canary.py` (calibrated against the
`cli --verify` anchor) + the new `scripts/experiments/ax_species_form_storage_probe.py`.

## 0. 一句话

按裁定删除了 `moisture => N2`（本算例是干木球 moisture = 0，这条反应**没有底物、从不点火**，
它存在只是把惰性组分 N2 变成了"产物"）。删除对干腿是**逐位惰性**的：`concentration` 腿重跑与
归档锚点**逐位一致** ⇒ 族内归档数字零移动。守卫由此放行 `diffusionForm: mass_fraction`——
**但真正跑起来是剧烈不稳定**：惰性载体场在 2000 步（t = 10 s）内飙到 **1.748e27**、min 已被
钳到 0，到 step 5000/9999 时域和读数塌到初值的 **0.35 %**，而**固相、温度、速度与对照逐位
相同** ⇒ 不稳定完全在标量层。与仓内报告（tar 1.329e18 @400 s）和新立的反捕获门（两通道各自
反向修正）**三方独立一致**：这条路径目前不可用。

## 1. 修复（`configs/..._ofalign_kt_ab1.yaml`）

删除反应表**最后一条** `D0_drying: moisture => N2`（A 13.6、Ea 24100、dH 2260000），保留
`moisture` 组分声明与其 `value: 0.0` 初值（物性表键继续解析）。两条理由都写进了配置注释：

1. **物理**：本腿是干木球（Zuk Table 9，moisture 0），没有水要蒸发；反应本就无底物。
2. **记账**：把干燥产物倒进 N2，使被声明为 `inertSpecie` 的组分带上**非零净反应系数**，
   这正是质量分数守卫拒绝的对象（`config/_species_diffusion.py::_parse_inert_net_coefficient`
   ：`mass_fraction inertSpecie must have zero net reaction coefficient`）。

删**最后**一条不移动 M1/M2/M3 的索引。装载期复验（纯 Python，无 JIT）：

    reactions now: ['M1_wood_to_tar', 'M2_wood_to_intermediate', 'M3_intermediate_to_char_gas']
    N2 in any reaction?  False
    with mass_fraction -> mass_fraction   ACCEPTED        # 修复前是 ValueError

**逐位惰性证据**（同一 canary，10 000 步）：修复后的 `concentration` 腿
`step 5000: u_max=0.08066  T_c=661K  N2=15632.9  wood=159298.2  intermediate=52.1  tar=63.9
syngas=0.1  char=0.2  solid=159350.5 [99.94%]  gas=16143.5 [99.65%]`
—— 与修复前、与 `cli --verify` 锚点、与上一轮归因报告的 C/G 腿**逐位相同**。

## 2. "尝试一下"：`mass_fraction` 在真算例上的读数

同一配置、只把 `diffusionForm` 换成 `mass_fraction`，同一 canary（10 000 步，173–179 s/腿）：

| 量 | `concentration`（对照） | `mass_fraction`（尝试） |
|---|---|---|
| step 5000 `u_max` | 0.08066 | **0.08066**（逐位同） |
| step 5000 `T_c` | 661 K | **661 K**（逐位同） |
| step 5000 solid | 159350.5 [99.94 %] | **159350.5 [99.94 %]**（逐位同） |
| step 5000 N2（域和） | 15 632.9 | **54.0** |
| step 5000 gas 占比 | 99.65 % | **0.35 %** |
| step 9999 tar | 326.4 | **0.0** |

存储层探针（2000 步，`ax_species_form_storage_probe.py`）给出机理：`mass_fraction` 形态下惰性
载体的 `sp_S` 数组

    N2  sum(S)=8.92e27   S min=0.000e+00   S max=1.748e+27

即**场本身在 10 s 内炸到 1e27 量级并伴生 0 值格**（恢复式 `sp_S = max(0, φ/ρ)` 在
`_step_sources.py:2062` 把负值钳成 0）。而固相物种（wood/intermediate/char）在两形态下**逐位
相同**、`T_c`/`u_max` 也逐位相同 ⇒ 反应与流动都没被扰动，**不稳定只存在于流体标量自己的
输运里**（这也解释了为什么没有 NaN：流动不读物种场，且恢复式有 `max(0, ·)` 钳）。

**结论**：`mass_fraction` 从"装载期就被守卫拒绝"变成"能装载但不稳定"，这不改变可用性判断——
它仍然不能用于任何生产腿；而它的**修复前置条件**（flux 形式 + 离散 CE 的专门推导）没有变化。

## 3. 顺带暴露的两条仪器事实（都登记）

1. **`sum_field` 是 f32 平求和**（`common/_shared_io.py:377-382`）：对一个"飙到 1e27 且被钳出
   大量 0"的尖峰场，域和会读成一个小数字（本例 step 2000 的 8.9e27 → step 5000 的 54）。所以
   **单一域和读数不能用来判断物种场健康**；探针里的 `min/max/Σ` 三件套才行。
2. **存储约定没有门钉住，而且现有记载互相冲突**：`_step_sources.py:2062` 的恢复式是
   **无条件** `sp_S = max(0, φ/ρ)`（质量分数），而 `tests/scalar/test_mass_fraction_3d.py:203-207`
   的注释说对照形态"stores the inventory C, so uniform Y means C = rho*Y"。两句话至少有一句
   不适用于 ax。**后果**：`tests/axisym/test_ax_species_anticapture.py`（本轮新立）的
   `_y()` 目前按"mass_fraction 存 Y、concentration 存 ρY"换算；若该假设对 ax 的对照腿不成立，
   那条腿的**对照读数**需要重标（被测量腿——mass_fraction——的约定由审计确认过：
   `S_local = sp_S = φ/ρ`，不受影响）。⇒ 下一步应先立一条**"形态 ↔ 存储约定"门**再谈修物理。

## 4. 未做 / 登记（不顺手做）

1. **同族 ~60 个配置带同一模式**（`moisture => N2`，另有 TGA 族写 `moisture => syngas`）。
   干腿（本例这类）删除后惰性；**湿腿**（如 `..._688_asphere_drymix.yaml`，moisture 0.58）里
   这条反应会真点火，把水汽**变成 N2** —— 那是真实的组分错误，修它需要**新增水汽组分**
   （M=18 流体 + 扩散系数，且混合物 κ/cp 表要不要分相需要定）。**未做，等你定是否横扫。**
2. `mass_fraction` 的推导（flux 形式 + 离散 CE）仍是前置项；默认口径（是否把变密度化学族
   默认翻到质量分数）仍是口径决策。
3. 反捕获门 §3-2 的口径复核（如上）。

## 5. 道次

`compileall src tests scripts` EXIT=0；`ruff --isolated --select F821,E9` All checks passed；
修复后 `concentration` 腿与锚点逐位一致（10 000 步）；`mass_fraction` 腿 10 000 步跑完（有限，
但见 §2）；探针两形态各 2000 步。全部在 `develop` 当前树上、同一仪器版本。
