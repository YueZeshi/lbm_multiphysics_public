# ax 热解：干燥产物改成水汽自己的组分（物理口径修正），66 个配置一次性对齐

Date:.  Branch `develop` @ `5671514d` + this sweep.
Tool: `scripts/experiments/apply_drying_product_fix.py` (the sweep, and its own record).

## 0. 一句话

**干燥步的产物原来被倒进一个已有的气体组分**（59 个配置 `moisture => N2`、7 个
`moisture => syngas`），这既不物理、又让被声明为 `inertSpecie` 的 N2 带上非零净反应系数
（质量分数守卫据此拒绝）。现在改为**水汽自己的流体组分** `H2O`（M = 18，与固相 moisture 同
摩尔质量 ⇒ 质量 1:1；潜热本就由 D0 的 `deltaH = 2 260 000 J/kg` 承担，未动）。扫描覆盖
**66 个配置**，逐文件验证"inertSpecie 不在任何反应里 + 真实 loader 受理 `mass_fraction`"。

实测到的分族结论：**Park 宏族（59 个，IC `moisture = 0.0`）** 的干燥步**从不点火**，补丁只
增加一个恒为 0 的组分 ⇒ 读数不变（在**被改过**的 `drymix` 上验到打印精度）；**micro-TGA 族
（7 个，IC `moisture = 37.8`）** 的干燥步**真点火**，原来把水变成 **syngas**，现在变成 **H2O**。

## 1. 物理模型（为什么改成这样）

- **化学计量**：`moisture => H2O`，两边 M = 18，`unit: mass-based` ⇒ 1 kg 水 → 1 kg 水汽。
  原式的 `deltaH = 2260000 J/kg` 正是水的汽化潜热，**这一项本来就是对的**，错的是产物是谁。
- **扩散系数**：`1.15e-4 m²/s`，由 Fuller–Schettler–Giddings 在族内炉温推得
  （H2O–N2，T = 688 K、p = 1 atm，Σv(H2O) = 12.7、Σv(N2) = 17.9、M_AB = 21.95）：
  `D = 0.00143·T^1.75/(p·√M_AB·(Σv_A^⅓+Σv_B^⅓)²) = 1.15 cm²/s`；另一条独立路径（300 K
  文献值 2.6e-5 按 T^1.75 外推）给 1.1e-4，两者一致。**没有沿用族内 1e-5 的占位值**，因为
  对 M≈100 的 tar/syngas 来说 1e-5 是对的量级，而小分子的水汽快约 11 倍是物理事实。
- **N2**：从此不参与任何反应（`inertSpecie` 名副其实）。
- **登记的简化（不在本次范围）**：本方案**不含**蒸汽重整 / 水煤气变换等消耗水汽的二次反应
  —— 水汽在此只作输运与稀释；族内气相 κ/cp 仍是**单一 N2 拟合**，即水汽被输运但**不贡献自己
  的 cp/κ**（要做需要按组分分相的气相物性表，属独立批次）。

## 2. 工具与安全（第一版被自己的验证拦下）

行级补丁，**保注释**（这些配置是手写中文注释，YAML 往返重写会全部毁掉）：

1. 干燥反应的 `equation:` 行 → `moisture => H2O`；
2. 在 `moisture:` 物种块**之后**插入 H2O 物种块（普查确认：66 个文件里 `moisture:` 都是**最后
   一个**物种条目 ⇒ 插入点统一）；
3. **逐文件验证先于写盘**：重解析补丁后文本，断言（a）干燥产物是 H2O、（b）H2O 组分存在、
   （c）`inertSpecie` 不出现在任何反应方程里；再用**真实 loader**
   （`config._species_diffusion.species_diffusion_form`）在内存副本上探 `diffusionForm:
   mass_fraction` 是否受理（**不写回**）。66/66 报 `inert=N2 OK, mass_fraction accepted`。
4. **第一版的教训（被验证抓住）**：它用文本正则找干燥行，于是**匹配到了注释行** ——
   `configs/studies/biomass_gasifier_2d.yaml`（气化炉化学，已自带 H2O 组分）里有一句
   `moisture => N2` 的**注释**被改，真反应没动 ⇒ 断言红、拒绝写盘。现改为**先 YAML 解析出是
   哪条反应（按 `name` 定位），只改那条反应的文本块**。

## 3. 读数

**(a) micro-TGA（干燥真点火）** `configs/park_micro_tga_ax.yaml`，10 000 步：

| 腿 | moisture | syngas | H2O | solid | u_max | T_c |
|---|---|---|---|---|---|---|
| before | 3756.8 | **1.4** | 不存在 | 47350.8 [99.93 %] | 0.06957 | 301 K |
| after | **3756.8** | **0.0** | **0.9** | **47350.8 [99.93 %]** | **0.06957** | **301 K** |

⇒ 反应**速率**没被动过（`moisture`、`solid`、`T_c`、`u_max` 逐位相同），改的只是**产物身份**：
不再凭空造合成气，而是水汽本身。⚠ 账本里产物读数 1.4 → 0.9 的差**未归因**（两个产物
M = 100 vs 18，怀疑与 molemass 参与的归一化有关）；**不作质量不守恒的断言**，登记待核。

**(b) 被扫描改过的 Park 配置位级惰性** `configs/park_macro_ax_m3_688_asphere_drymix.yaml`：

| 腿 | N2 | gas% | H2O | u_max / T_c / wood / tar / solid |
|---|---|---|---|---|
| before | 24631.4 | 101.14 % | 不存在 | 0.03857 / 325 K / 638283.1 / 0.9 / 638284.1 |
| after | 24631.5 | **101.14 %** | **0.0** | **逐位相同** |

⇒ N2 差 1 个 ulp 属 f32 归约顺序（物种列表多一个场），物理未动。

**⚠ 一处必须自我更正**：本报告初稿曾把 `..._ofalign_kt_ab1.yaml` 的 canary 逐位相同当作
"扫描惰性"的证据 —— **那是空命题**：该配置的 D0 干燥反应已在 `27c49e78` 里被删除，因此扫描
**跳过了它**（它现在连 H2O 组分都没有）。有效的证据是上表 (b)，即在**被改过**的文件上取的。

## 4. 登记（未做 / 需要注意）

1. **checkpoint 兼容性**：物种数变了（多数文件 7 → 8），而 checkpoint 按**名字**存物种
   （`_io.py: data[f"specie_{name}_S"]`）⇒ 打过补丁的配置**不能从旧 checkpoint 重启**，
   要重跑。
2. **气相混合 κ/cp 仍是 N2 单拟合**（见 §1 末）；水汽不贡献自己的 cp/κ。
3. **N2 自身扩散系数 1e-5** 偏低（N2–N2 自扩散在 700 K 约 6e-5）—— 族内占位值，未动。
4. micro-TGA 产物账读数差（§3a 的 ⚠）。
5. 蒸汽重整 / WGS 等消耗水汽的二次反应不在本方案内。

## 5. 道次与文件

`compileall src tests scripts` EXIT=0；`ruff --isolated --select F821,E9` All checks passed。

**端到端补一道真实校验器归因**（`_config_validator.validate_config`，逐文件对 HEAD 同文件比较）：
`both_ok 30 / both_fail 37 / patch_only 0 / head_only 0` ⇒ **本次扫描引入 0 个校验失败**。
那 37 个失败是**既有**的：`timeControl.DT must be a number, got '1e-3'`、
`spaceControl.DX must be a number, got '5e-4'` —— 这些配置把科学计数法写成**字符串**，校验器的
类型检查不认（而 runner 照读，所以 canary 能跑）。**登记**：这是一个独立的配置卫生项，与本
次物理修正无关，未动。

扫描读数：242 个 yaml 中 66 个带干燥步，全部 `inert=N2 OK` 且 `mass_fraction accepted`；
两条 canary 腿（micro 10 000 步 122 s ×2、drymix 10 000 步 ×2）。
改：66 个 `configs/**.yaml`（物种 +H2O、干燥方程 → H2O）；新增
`scripts/experiments/apply_drying_product_fix.py`、本报告。
