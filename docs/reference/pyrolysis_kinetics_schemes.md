# 热解动力学方案记录（Park 2010 四方案 + 本仓实现口径）

> 用途：把「我们一直在用的热解动力学到底是什么」写成一份可查的记录，
> 并给出换方案时的确切改动面。
>
> **本文只记方案本身**：论文的四张参数表、单位口径、本仓的反应块命名、换方案的纪律
> 与对标目标。**哪些配置用了哪个方案、某次扫描跑了哪一档、读数是多少，一律不在这里登记**——
> 算例清单随 `configs/` 演进，一次性读数归 `docs/devlog/` 与 `tests/docs/experiments/`（AGENTS G3）。
>
> 四套方案的分工（按论文编号，不按算例）：**model-1 五反应（Table 3）**、**model-2 多组分
> （Table 4–8，本仓未实现）**、**model-3 三反应（Table 9）**、**proposed 六反应（Table 10）**。
> 一个配置只允许挂一套，因为 `chemicalProperties.reactions` 里各条反应是并行叠加的。

## 1. 参数出处（唯一权威文件）

| 文件 | 内容 | 备注 |
|---|---|---|
| `data/reference/park2010_kinetics.csv` | Park 2010 四方案的 A / Ea / ΔH 表 | **权威**；列序用小写 `pypdf` layout 模式复核过 |
| `data/reference/park2010_yields.csv` | 各方案终态产率对标 | 论文 Fig. 2 / Fig. 12 口径 |
| 论文原文与文本抽取（local-only，不入库） | Park 2010 正文与图表 | PDF 属 `.gitignore` 的 local-only，引用前须落到可复核摘录（AGENTS R77） |
| `data/reference/park_macro_tga/README.md` | 几个 macro-TGA 温度的 **canonical endTime** | OF 的 `endTime` 来源 |

论文 = Park, Atreya & Baum (2010), *Combustion and Flame* **157**:481–494。

## 2. 四个方案（论文自己的编号）

单位：A 1/s，Ea J/mol，ΔH kJ/kg。质量基、一级、无逆反应。

### model-1 —— Table 3，**五个反应**

| 反应 | A | Ea | ΔH |
|---|---|---|---|
| wood → char | 3.27e6 | 111700 | +64 |
| wood → tar | 1.08e10 | 148000 | +64 |
| wood → gas | 4.38e9 | 152700 | +64 |
| tar → char | 1.00e5 | 108000 | −42 |
| tar → gas | 4.28e6 | 108000 | −42 |

**化学计量是读出来的，不是假设的**：Table 2 的 Model-1 列给出
`∂ρ_a/∂t = −(k_t+k_g+k_c)ρ_a`、`∂ρ_c/∂t = k_c ρ_a + k_c2 ρ_t` ⇒ 每条反应单位质量产率
（tar：`k_t ρ_a − (k_c2+k_g2) ρ_t`；gas：`k_g ρ_a + k_g2 ρ_t`）。
`A.c = 3.27e6` 是论文标为「adjusted」的指前因子（proposed 的 `A.is = 3.75e6` 是同一个值的重拟）。

### model-2 —— Table 4–8，多组分（cellulose / hemicellulose / lignin）
本仓**未实现**，本文档不展开；论文用它说明「固定炭产率比」的弊端。

### model-3 —— Table 9，**三个反应**

| 反应 | A | Ea | ΔH |
|---|---|---|---|
| wood → tar | 2.00e10 | 148000 | +110 |
| wood → char1（中间物） | 2.51e7 | 117000 | 0 |
| char1 → 0.65 char + 0.35 gas | 1.38e10 | 161000 | −210 |

本仓 config 里的实际数值 = Zuk 2022 Table 5/9 的舍入版：`147996.9 / 116402.5 / 157975.3`，
ΔH 取整为 `110000 / 0 / -210000`，γ = 0.65。

### proposed —— Table 10，**六个反应**

| 反应 | A | Ea | ΔH |
|---|---|---|---|
| wood → tar | 1.08e10 | 148000 | +80 |
| wood → gas | 4.38e9 | 152700 | +80 |
| wood → intermediate | 3.75e6 | 111700 | +80 |
| intermediate → char | 1.38e10 | 161000 | −300 |
| tar → char | 1.00e5 | 108000 | −42 |
| tar → gas | 4.28e6 | 108000 | −42 |

## 3. 本仓的反应块命名（换方案时的改动面）

`chemicalProperties.reactions` 里每条反应都以一个**有语义的块名**出现，块名与方案一一对应，
所以「这个配置用的是哪套动力学」应当一眼可读：

| 方案 | 反应块命名 | 备注 |
|---|---|---|
| model-3 三反应 | `M1_wood_to_tar` / `M2_wood_to_intermediate` / `M3_intermediate_to_char_gas` | 另有一条 `D0_drying`（见下） |
| model-1 五反应 | `P1_wood_to_char` … `P5_tar_to_gas` | 与同温度 model-3 配置只差这一个块 + 运行名 + 输出路径 |
| proposed 六反应 | `R1_wood_to_tar` … `R6_tar_to_gas` | 另有一条 `D0_drying` |

换方案 = **只替换 `chemicalProperties.reactions` 这一块**，其余（几何、物性、BC、时间控制）保持逐字节
不变，这样「方案」才是单变量。

### 3.1 proposed 的两套参数来源，不可互相顶替

- **Table 10 发表值**：论文自己的 proposed 参数，上表原值。
- **参考模型参数估计的初始猜测**：`docs/comsol/pyrolysis_wood_reaction_parameters.txt` 里每条都标着
  “Initial value for physical parameter”，`*_opt = 0` —— **是初值，不是拟合结果**。
  与发表值只差三个数：wood 三路 `deltaH` 80000 → 50000、`intermediate -> char` −300000 → −200000、
  `A(wood -> intermediate)` `3.75e6` → `1.0e7`。

两者都不能互相顶替：前者是论文口径，后者是「参考软件的起始点」。引用任何读数时必须说清用的是哪一套。

### 3.2 proposed 的 `R6` 标定值

部分粒子标定把 `R6`（tar→gas）从 `4.28e6` 下调到 `2.14e5`（×0.05）。这是**标定量**，不是 Table 10 值；
写读数时若用了它，必须与发表值区分开。

### 3.3 一条勘误（避免后来的人再混）

按参数表，「**Park 的五反应**」在仓库里唯一对应 **Table 3 model-1**。历史报告里有把 proposed
（**六**反应）称作 “five-reaction” 的旧称呼，也有把 COMSOL 参考称作 “SIX reactions” 的头注释
——那是松散的措辞，不要用它反推方案，一律以参数表为准。

### 3.4 干燥反应 `D0_drying`

`moisture → H2O`（A=13.6，Ea=24100，ΔH=+2260000 J/kg）在各方案族里都存在且不改：
Zuk Table 9 的 macro-TGA 初值是干木（porosity 0.40 / **moisture 0** / wood 1.0），
所以它实际是惰性的；保留它是为了让「换方案」保持单变量。

## 4. 论文里与本项目当前悬案相关的一句（可直接引用）

Park 2010 讨论二次焦油分解的一节明确写道：该放热量
「… is not significant to cause the center temperature peak to exceed the surface temperature as
observed in the experiments. Therefore, the center temperature peak in the experiment is not caused
by secondary tar decomposition exothermic reactions.」
—— 即**作者本人否认**中心放热峰来自焦油二次反应。

model-1 恰好**有**那两个 −42 kJ/kg 的焦油反应，所以用 model-1 跑出「中心热斑仍远小于实验」是对该峰
来源的证据，而不是「少了一条放热路径」。

**这句话要和六反应的结果一起读**：proposed 发表值**含** `intermediate -> char` 的 −300 kJ/kg 放热路径，
确实能给出升-峰-降，所以「二次放热路径是否存在」不再是瓶颈；但它的幅度仍远小于实验，而 Park 这句
话说的正是中心超出表面的**幅度**。⇒ 与作者本人的判断一致：
**限幅项在热耦合与物性（cp(T)、冻结 `rhos` 除数、辐射交换格式），不在反应网络**。
把「本求解器复现不出放热峰」当作结论引用已经**不再成立**。

## 5. macro-TGA 对标的通用口径（与挂哪套方案无关）

- 温度级：633 / 688 / 736 / 783 / 831 / 879 K（粒子的**炉温**壁；sample 初值一律 305 K）。
- `endTime`：1500 / 1200 / 800 / 600 / 600 / 500 s —— OF 的 canonical 值（出处见
  `data/reference/park_macro_tga/README.md`），**不随方案改**。
- 实验对标目标（Zuk Fig. 9/10、Park Fig. 2）：`te`（首个 Y_char=1）280 s @879 K / 591 s @688 K；
  char 终态 0.17 @879 K / 0.27 @688 K。

物性、DX/DT、格数等按算例各自声明，不在本记录里复制——它们是 config 的正文。

## 6. 换方案的操作口径

1. 先在一个温度级上手改到位、跑通、过 `--check-config`；
2. 把**生成器**写进 `scripts/experiments/`（不要留在 `_tmp`：判决证据必须落在版本控制里），
   每条替换断言「恰好命中一次」，并打印**去注释 diff** 作为「只改了该改的」的证据；
3. 多条腿用**同一个驱动器**串行跑，逐腿日志落盘，可重入（按 endTime 覆盖率决定跳过），
   但目录里若是**别的**运行名则硬停——`sampling.clear: true` 会抹掉别人的数据；
4. 逐腿跑完读一次**活性 canary**（wood 真的降、产物真的长），否则会得到几张漂亮但空白的图；
5. 出图与报告用同一套 loader/图版，只多一个 `scheme` 维度（`scripts/experiments/tscan_data.py`
   + `plot_tscan_family.py --scheme …`），并额外出一张跨方案同温度对照版。

两道常驻门守着「方案腿」的身份：`scripts/experiments/config_output_collisions.py`（配置面）与
`scripts/experiments/verify_scheme_legs.py`（运行面：腿身份 + 覆盖率 + canary）。

## 7. 产物的登记位置

配置见 `configs/`，生成器与驱动器见 `scripts/experiments/`，报告与图见 `tests/docs/experiments/`。
本文**不**重记清单：具体文件与计数随仓库演进，一步一记会变成易变计数（AGENTS R72）。
