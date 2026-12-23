# ax（AB 流送 / BGK 碰撞）密度账与容量账审计

> 树：`D:\yzs\lbm_multiphysics`，分支 `develop`，HEAD `5ef72147` + 工作树未提交改动（含本报告新增文件）。
> 范围：仅 ax 格式 + AB 流送 + BGK 碰撞（用户口径：其他格式先不着急）。行号 = Python UTF-8 1-based，绑当前树。
> 判据：**只信代码**。本文所有"为什么用这本"都从**量纲**（谁乘了谁、单位能不能对上）和**守恒检验**推出；
> 注释/docstring/devlog 一律不作为依据，只在与代码一致时作为旁证。
> 配套门：`tests/axisym/test_ax_thermal_books.py`（G1 静态 allowlist / G2 运行时 / G3 三处容量），
> 本轮读数见 §4。质量账（与本文独立的第二本账）见同目录 `energy.md`。

> **勘误 2026-11-01（新树 `02dcf562` + 工作树；正文 §1.1 / §4 保持 2026-10-23 读数不变，按 R72）**。
> 站点普查重钉：当时 56 站点（`rho:lattice` 41 / `capacity:instant` 9 / `rho_phys` 2 /
> `rho_phys:definition` 1 / `rhos:instant` 1 / `rhos_ref:frozen` 2）；此后 5c302959 / c78bd802 的注释与
> docstring 精简、`_mom_rho(...)` 包装、`100e9fa7` 的「冻结表观分母」改了站点文本，当前树实测
> **62 站点**：`rho:lattice` 45 / `capacity:instant` 9 / `rho_phys` 3 / `rho_phys:definition` 1 /
> `rhos:instant` 1 / `rhos_ref:frozen` 3。`BOOK_SITES` 与 `test_g1_the_book_census_is_pinned` 已按此重钉。
> 变化明细：`_flow.py` 新增三个乘数站点（`_mom_rho(self.LBM.rho[nb_i, nb_j])` 两处 = 热压邻点改用
> t=0 冻结宏观量、二阶平衡/声速项 `rho + rho0*(3eu + …)`、径向 `rho[i,j+1]-rho[i,j-1]`），
> 删掉被 `_mom_rho` 取代的两处 `self.LBM.rho[nb_i, nb_j]`；`rhos_ref:frozen` 从 2 升到 3 的第三条是
> `common/_thermal_base.py:124` 的**固相导热分母**（`100e9fa7` 定案：体相 k + t=0 表观密度分母），
> 它同时把 §0.5 里「2D/3D 导热用瞬时 `rhos`（`_thermal_base.py:140-146`）」一句作废——共享基类现在两种
> 格式的导热都是冻结分母，只有 `capacityReference` 仍是可选冻结（`_thermal_base.py:147-149`）。
> ax 自身的导热分母（`_step_sources.py` 的 `_solid_diffusivity`，默认 `rhos_ref`、`diffusivityDensity:
> instantaneous` 时用瞬时）与三处热源（瞬时 `rhos`）之间的分裂仍由 G3 的 strict xfail 挂账，未改。

## 0. 结论（可判定答案）

1. **气相同时跑着两本账**：`rho_lat`（PDE 输运用的归一化密度，归档腿 ≈1）与
   `_rho_phys = rho_lat·P0/(R·T)`（kg/m³）。两者之间**只有一个标量因子** `ρ̂(T)=P0/(R·T)`：
   305 K `1.11877`、736 K `0.46362`、879 K `0.38820`（G2 实测，相对误差 0/0/1.1e-7）。
   参考态 `P0/(R·T)=1` 处两者**逐位相等**（G2 实测 0.0e+00）。
2. **站点划分**：用 (b) `_rho_phys` 的是「质量边界上的换算」——质量源降密度换算
   (`_flow.py:55-98`)、出生焓 (`_chemical.py:945-948`)、Eucken/物理基扩散
   (`_step_sources.py:760-762`)、化学稀缺性 (`_chemical.py:556-559`)、浓度 lam (`_chemical.py:113-124`)；
   用 (a) `rho_lat` 的是「能量/动量方程内部的归一化」——气固换热 (`_step_sources.py:2139-2141`)、
   气相反应热 (`_chemical.py:631-632`)、PRANDTL 扩散 (`_step_sources.py:698`)、源项动量半边
   (`_flow.py:1151`)、物种宏观 (`_step_sources.py:2256`)。
3. **(a)(b) 混用导致气相能量账漏一个 `ρ̂`**：换热气相侧与气相反应热的分母是
   `C_f = cp_f(T)·rho_lat`（`_step_sources.py:107`，可选再乘 `1−solid`），而注入量 `dH` 是**物理**
   J/m³（`h_sav=exchangeCoef·exchangeSurface` 单位 W/(m³·K)，`dH=q·dt`）。于是同一份 `dH` 产生的
   ΔT 比物理账大 `1/ρ̂` 倍，反过来说**这两条源只交付了 `ρ̂` 份物理能量**：736 K 只剩 46.4 %
   （879 K 只剩 38.8 %）。出生焓那条反而自洽（分母除 `ρ_phys`，cp 在混合式里抵消，交付的是
   `cp·(T_s−T_f)·ṁ`，与 `ρ̂` 无关）。⇒ 同一张气相 T 方程里，三条源项用了两种归一化。
4. **固相三处体积热源用同一本账**：换热 `_step_sources.py:2136-2138`、辐射 `:2151-2154`、
   反应热 `_chemical.py:607-609` 都是 `cp_s(T_s,Y)·rhos(t)`。G3 实测三处容量**相等**：
   `9.450000e+05 / 9.450000e+05 / 9.450001e+05`（比值 0.999999990 / 1.000000072）。
   ⇒ "三处不一致"这个假设**不成立**；真正的分裂在**第四处**（导热）。
5. **第四处（固相导热）用的是冻结账**：`_step_sources.py:686` `D = k/(cp_s·max(rhos_ref,EPS))`，
   `rhos_ref` 只在 `_io.py:188` 播种一次（t=0，630 kg/m³）。736 K 腿末态 solid 加权 `rhos=129.2`
   ⇒ 同一张固相 T 方程里瞬间存在 `630/129.2 = 4.88` 倍的两套容量（导热 e 账 vs 热源 c 账）。
   注意这不是 ax 的笔误：2D/3D 的 **capacity** 用 `rhos_ref`（`_thermal_base.py:171-173`，且只在
   `capacityReference: true` 时）、**导热**用瞬时 `rhos`（`_thermal_base.py:140-146`）——两格式的
   混账方向正好相反（ax：导热冻结 / 源瞬时；2D3D：导热瞬时 / 容量可冻结）。
6. **`capacityReference: true` 在 ax 是端到端死开关（实测 no-op）**：全仓唯一读者是
   `_thermal_base.py:171`（2D/3D），ax 三处分母从不读 `_p_capacity_ref`。G3 实测
   `C_rxn(off)=C_rxn(on)=9.450000e+05`（逐位相同）。loader 的文案（"only reaction heat"）对 ax
   **不成立**，对 2D/3D 成立。
7. **单一自洽账**：容量 = `cp_s(T_s,Y)·rhos(t)`（固态质量在减少，体积热容跟着减少），
   但必须同时补上质量流失带走的焓项 `−cp_s·T_s·ṁ`（现无承载，量级见 §5.2）；导热分母跟随即时质量。
   气相侧同一原则：`C_f = cp_f(T)·ρ_g(T)·(1−solid)`，`D = k/(ρ_g cp_f)`，让"源项 / 扩散 / 平衡"同基。

## 1. 范围、方法与站点普查

### 1.1 扫描对象

`src/LBM/LBM_ax/*.py`（19）+ `src/LBM/common/_thermal_base.py` = 20 文件。取 `ast.BinOp(ast.Mult)`，
把 4 个 token（`rho` / `rhos` / `rhos_ref` / `_rho_phys`，匹配 `Name.id`、`Attribute.attr`、`Call.func`）
分配到乘数操作数 ⇒ **56 个站点**。门 `G1` 把这 56 条钉成 allowlist（`BOOK_SITES`），新增/删除站点报红。

| 账标签 | 站点数 | 含义 |
|---|---|---|
| `rho:lattice` | 41 | 用归一化密度（含流动/平衡/物种宏观/接口插值，绝大多数是动量账） |
| `capacity:instant` | 9 | `solid_capacity_model·rhos` 形态（三处热源 + 2D/3D 代理） |
| `rho_phys` | 2 | 显式读 `_rho_phys` 的能量/扩散站 |
| `rho_phys:definition` | 1 | `_core.py:1149-1229` 定义本职 |
| `rhos:instant` | 1 | `_io.py:183` 存档写 `rhos·occ` |
| `rhos_ref:frozen` | 2 | 导热（ax `:686`）+ 2D/3D 容量（`_thermal_base.py:172`） |

### 1.2 两本气相账的定义

```
rho_lat   = Σ_q G_comp[q] / r                      # _step_sources.py:45 恢复
_rho_phys = rho_lat · P0 / (R·T)                   # _core.py:1226-1228（gasState 武装时）
             = rho_lat                          # _core.py:1229（无 gasState）
ρ̂(T)      = P0/(R·T)                               # 唯一的换算因子
```

T 由 `T = v_ref + S·v_scale`（`TF_v_ref/TS_v_ref` 在 `_core.py:840,842`，`v_scale` 在 `:843`）。
`rho_lat` 不是"随意归一化"：它被 D2Q5 的 `S=ΣH/r`、`Heq`（`_collision.py:72,158`）、
`feq`（`_flow.py:139`）一致消费，是输运算子的本征密度。`ρ̂` 则是把"每立方米物理气体"折进
"每个格子"的因子（`p=ρRT` 的局部温度版，`ds²=1/3` 冻结）。

### 1.3 量纲判据（为什么 (a)/(b) 不能同时出现在一个能量平衡里）

- 一个标量扩散方程的离散形式是 `δT = Q/(ρ cp)`（Q 为 J/m³、cp 为 J/(kg·K)、ρ 为 kg/m³）。
  若 `ρ` 取 `rho_lat`（单位是"每格子的相对密度"）而 `Q`、`cp` 都是**物理**量，则 `δT` 的量纲是
  `K·kg/m³`，不是 K —— 除非 `rho_lat` 恰好等于物理密度（只有 `ρ̂=1` 时成立）。
- 所以 (a) 站点的合法性前提是：**同一方程内所有通量/源项也都在同一归一化下**。ax 的气相 T 方程里
  这个前提被出生焓（(b)）打破：`TF_dS` 一处除以 `ρ_phys·v_scale`，另两处除以 `cp·rho_lat·v_scale`。
  同一张场方程的两个源项按不同基归一 ⇒ 两者相对权重随 `ρ̂(T)` 漂移，305→879 K 漂移 2.88 倍。
- (b) 站点自身是自洽的：`_rho_phys/rho_lat = ρ̂` 在参考态回到 1（G2 实测 0.0），
  说明它是纯换算而不是额外物理（历史曾用 `p_abs/(R·T)`，会多出 `(rho_lat−1)` 项，
  审计已统一，`_chemical.py:939` 注释为旁证）。

## 2. 气相逐站点表（file:line + 为什么用这本 + 换本后果）

| # | 站点 | file:line | 账 | 证据（量纲/结构） | 换成另一本的后果 |
|---|---|---|---|---|---|
| 1 | 化学质量源 → `LBM.drho`（kg/m³） | `_chemical.py:886-887` | (b) 物理 | 累加的是 `total_gas`（含 inert），由 `dS_n`（lattice φ 增量）与 FIX（kg/m³）混算后写回，消费方要求 kg/m³ | 若改 lattice，`_flow.py:97` 的除法会双重折算 |
| 2 | 质量源 → lattice 增量 | `_flow.py:55-98`（81-87 fixed / 88-96 reference / 97 local） | (b)，用户可选 arm | local 分支除 `ρ_phys` ⇒ 得到 `ρ_lat` 增量；三步可证 Σ 质量闭合 1e-10（见 `energy.md`） | fixed 臂等号另一本书；两臂不可混跑 |
| 3 | 源项注入 | `_flow.py:1140,1151-1152`；AB 融合孪生 `_evolution.py:144,167-168` | 消费 (a) | `G_buffer += r·drho_lat·w`，`Σw=1` 保质量、一阶项给源动量（无 `1−ω/2`，因为直接加在 post-stream） | 若注入物理密度，Σ 质量不闭合 |
| 4 | 源项动量半边 | `_flow.py:1151`；`_evolution.py:167` | (a) | `ledger_source_weight(1.0,eu,1.0)=1+3eu`，权重和 1 ⇒ 零阶保质量 | 与 2/3 同一本书，不能单独换 |
| 5 | FIX 物种 dS 写场 | `_chemical.py:856` | (b) 物理 kg/m³ | FIX 场 `sp_FIX_S` 是绝对浓度（wood=630），`energy.md` §2.1 用 ΣS·V 与固相质量对上 | 若除 lam 会重复换算 |
| 6 | 非 FIX 物种 dS 写场 | `_chemical.py:859-861`（`/lam`） | (a) | 非 FIX 场 `sp_S` 是质量分数 Y，φ=ρ_lat·Y ⇒ 增量必须除 lam | 与 #5 **两本账并存于同一 kernel**（见 §6 疑点 A） |
| 7 | 浓度 lam | `_chemical.py:113-124` | (b) | `lam=ρ_phys/ρ_lat=ρ̂`；无 gasState 时恒 1 | — |
| 8 | 化学稀缺性 | `_chemical.py:556-559` | (b) | `avail=sp_S·ρ_phys`（kg/m³ 才配 FIX 的 kg/m³ 库存） | 改 (a) 会把可用量放大 `1/ρ̂` |
| 9 | 出生焓（混合式） | `_chemical.py:945-948` | (b) | `TF_dS += (T_s−T_f)·ṁ/(ρ_phys·v_scale)`：混合温度方程里 cp 抵消，denom 只该是质量 | 改 (a) 会把气相加热放大 `1/ρ̂`（736 K ×2.157） |
| 10 | 气固换热（气相侧） | `_step_sources.py:2139-2141`；`C_f` = `:64-110`（`:107`） | (a) | `C_f=cp_f(T)·rho_lat[·(1−solid)]`；`dH` 是物理 J/m³（`analytic_exchange_heat`, `_thermal_base.py:70-82`） | 改 (b)：同一 `dH` 的 ΔT 乘 `ρ̂`（736 K ×0.464） |
| 11 | 气相反应热 | `_chemical.py:631-632` | (a) | 同上，`cap_f = fluid_capacity(...)` | 同上 |
| 12 | 辐射 | `_step_sources.py:2144-2155` | 仅固相 | `rad` 只进 `TS_dS`，气相侧无对应项（气相对辐射透明是模型假设，不是账） | 若要气相加辐射必须新建站点并进 allowlist |
| 13 | PRANDTL 扩散 | `_step_sources.py:698` | (a) | `D=ν/(rho_lat·Pr)`，与 #10/#11 同基 | 改 (b) 会把 D 放大 `1/ρ̂` |
| 14 | DERIVED / EUCKEN 扩散 | `_step_sources.py:760` | (b) | `D=k/(cp_f·ρ_phys)`（物理导热/物理体积热容） | 改 (a) 缩小 `ρ̂` 倍（736 K ×0.464） |
| 15 | DERIVED 其它基 | `_step_sources.py:761-762`（physical 臂）/ `:763-776`（默认 lattice 臂） | 择一 | 开关 `_fluid_diff_density_basis_physical`（`_core.py:494`，默认 False） | 两臂差 `1/ρ̂`；注释自承 736 K 差 2.16 倍，与实测因子一致 |
| 16 | 物种宏观恢复 | `_step_sources.py:2256` | (a) | `sp_S=φ/rho_lat` ⇒ Y = 质量分数（`energy.md` 用 ΣY·V≈域体积验证） | 改 (b) 会把 Y 缩小 `ρ̂` |
| 17 | 采样器（消费端） | `sampling.py:440`（`_rho_ref=lb.rho`；`:275,:308` 见 outlet/inlet setup）、`:505-592` | (a) | 气相通量/库存列乘 `rho_lat` 缺 `ρ̂` ⇒ 不是 kg 口径（`energy.md` §3） | 这属于"读数账"，改它会改所有历史 CSV 含义 |

**一句话判据**：`dH`/`rad`/`h_sav`/`ΔH` 进入代码时都是物理量（W/m³、J/m³、J/kg），所以任何除以
`ρ` 或 `ρ·cp` 的站点都必须是 (b)；`G_comp`/`feq`/`Heq`/`sp_S` 内部流动的量必须统一是 (a)。
ax 当前把前者里的 #10/#11/#13 落在 (a)、#9/#14/#15 落在 (b)。**这就是两本账不能互消的根因。**

## 3. 固相三本账（c 瞬时 rhos / d 冻结 rhos_ref / e 容量 = cp_s·rhos）

### 3.1 三处体积热源的容量分母（实现行）

| 热源 | 分母表达式 | file:line |
|---|---|---|
| 气固换热 | `dH/(solid_capacity_model(TS_phys)·rhos·TS_v_scale)` | `_step_sources.py:2136-2138`（局部 `rhos=ti.max(rhos,tol)` `:2124`） |
| 辐射 | `rad·dt/(solid_capacity_model(TS_phys)·rhos·TS_v_scale)` | `_step_sources.py:2151-2154` |
| 反应热 | `-dH_solid/(cp_s·rhos·TS_v_scale)`，`cp_s=_effective_solid_cp(i,j)` | `_chemical.py:607-609`；`_effective_solid_cp` 在 `:570-588`（读 `TS_S` 于 `:587`，再 `solid_capacity_model` 于 `:588`） |
| 导热（第四处） | `D=k/(cp_s·ti.max(rhos_ref,EPS))` | `_step_sources.py:686`（函数 `:544`） |

G3 实测（同一格、`rhos=630`、`TS_capacity=1500`、`T_s≈542.9 K`）：
换热 `9.450000e+05`、反应热 `9.450000e+05`、辐射 `9.450001e+05`（= 1500×630）。
⇒ **三条源的 (e) 账是一致的**，没有"三处不等"。

### 3.2 导热 vs 热源：4.88 倍的混账

- `rhos_ref`：`_core.py:1018` 字段；`_io.py:188` 一次性 `from_numpy(rhos)` ⇒ 冻结 t=0（630）。
- `rhos`：`_evolution.py:505` 每 `evo_refresh_interval` 写回瞬时 `rho_sol`（门 `DSH_AX_REFRESH_RHOS`）。
- 736 K 腿末态（`runs/ckpt_ax_T736_epsfit_e0.54/step_0160000.npz`，solid 281 格）：
  solid 加权 `rhos=129.2` ⇒ `rhos_ref/rhos = 630/129.2 = 4.88`。
- 后果：导热系数被压低到应有的 `129.2/630 = 20.5 %`（末期）。用 `R=12.7 mm`、`k_s=0.2046`、
  `cp_s=1800` 估：`D_ref=1.80e-7 m²/s ⇒ τ_ref=894 s`，`D(t)=8.80e-7 ⇒ τ_inst=183 s`。
  即"同一张 T 方程里内导热比热源慢 4.88 倍"，会让颗粒内部梯度偏大、加热滞后。
- **2D/3D 的混法相反**（供 R13 三格式对照）：`_thermal_base.py:140-146` 导热用瞬时 `rhos`；
  `:171-173` 容量在 `capacityReference: true` 时用 `rhos_ref`。所以 ax 与 2D/3D 在"哪一站点冻结"
  上正好互换 —— 任何"照抄 2D"的迁移都会把混账换成另一种混账。

### 3.3 `capacityReference` 的真实行为

- 唯一读者：`_thermal_base.py:171`（`volumetric_heat_capacity_solid`），
  调用者 `ThermalSolidMixin.volumetric_heat_capacity`（`:449-451`）只服务 2D/3D。
- 写点：`_config_loader.py:1369-1390` 要求 `hasattr(lb,"rhos_ref")` 才允许 true（只有 ax 有该字段）
  ⇒ **配置能通过、但 ax 上没有任何消费者**：G3 实测 armed/off 的 `C_rxn` 逐位相同。
- 契约（loader 文案）是"只改反应热"；ax 实际两者都不改。⇒ 现状是**死开关**，
  可判定的三选：删除（R16 需响亮失败）、接线（只接反应热）、或改成"三源 + 导热统一"的总开关。

## 4. 实测（本树 + 本门）

命令（快道，单文件）：

```
.\.venv\Scripts\python.exe -m pytest tests/axisym/test_ax_thermal_books.py -q -s -m "not slow"
```

读数（ 本机，CPU 单线程；`7 passed, 2 xfailed in 10.67s`，`ruff check` clean）：

```
G2  T[K]   rho_phys/rho_lat = ρ̂        1/ρ̂
    305    1.118770 (rel 1.1e-07)      0.8938
    736    0.463621 (rel 0.0e+00)      2.1569
    879    0.388197 (rel 0.0e+00)      2.5760
G2  参考态（p0=287, R=1, T=287）：max rel |rho_phys−rho_lat| = 0.000e+00
G2  无 gasState：_rho_phys 与 rho_lat 逐位相等（array_equal 通过）
G3  T_s=542.86 K, rhos=630, rhos_ref=1000
    exchange   C = 9.450000e+05
    reaction   C = 9.450000e+05
    radiation  C = 9.450001e+05     (exch/rxn=0.999999990, rad/rxn=1.000000072)
G3  capacityReference: C_rxn(off)=9.450000e+05  C_rxn(on)=9.450000e+05   → no-op 实测
G1  56 站点与 allowlist 逐条相等；账目普查 41/9/2/1/1/2
xfail(1) capacityReference 契约（反应热应改用 rhos_ref）—— 现不成立
xfail(2) 导热分母应与三源同一本账 —— 现不成立（`_step_sources.py:686` 用 rhos_ref）
```

G2 的 `ρ̂` 与 `P0/(R·T)` 独立手算一致（`P0=101325, R=296.945`）：
`305 K→1.11877`、`736 K→0.46362`、`879 K→0.38820`。G2 用非 1 的 `rho_lat=1.2345` 验证
"是比例而非恒等"；参考态腿用 `p0=287, R=1, T=287` 让因子在 f32 里精确为 1，实测差 0。

## 5. 独立守恒推导（与容量账耦合的两个缺口）

### 5.1 气相能量恒等式（代码实际注入）

设每格每步物理热源 `Q`（J/m³）。代码写入的是 `δTF_S = Q/(C_code·v_scale)`，物理温度增量
`δT = Q/C_code`。若 `C_code = cp·rho_lat` 而物理应为 `C_phys = cp·ρ_g`：

```
δT_code / δT_phys = C_phys / C_code = ρ̂
⇒ 换热 + 气相反应热交付的物理能量 Q_eff = ρ̂·Q
  736 K 只交付 46.4 %，879 K 38.8 %，305 K 111.9 %（305 K 反而多交付 11.9 %）
```

出生焓那条：`δT = (T_s−T_f)·ṁ/ρ_phys` ⇒ `C_phys·δT = cp·(T_s−T_f)·ṁ`（`ρ̂` 抵消）⇒ 该条自洽。
**两项的相对权重因此随温度漂移**：以 736 K 计，把出生焓的等效能量权重抬高 `1/ρ̂=2.157` 倍；
305↔879 K 之间权重本身变 2.88 倍。这是"气相 T 无法与固相 T 在同一基上比"的定量原因。

### 5.2 固相能量恒等式（质量流失带走的焓）

守恒形式：`∂(cp_s ρ_s T_s)/∂t = ∇·(k∇T_s) + q_exch + q_rad + q_rxn − cp_s T_s ṁ`。
代码把 `cp_s(T_s,Y)·rhos(t)` 只当**除数**（`δT = Q/C`），于是等价于解
`T += Q/C`，即 `C·δT = Q`，而真实状态量 `C·T` 的增量应为 `Q − cp_s T_s ṁ δt`：

```
缺口 = ∫ cp_s·T_s·ṁ dt        （代码从不写这一项；TS_dS 里三条源都是"外加"，无随质量流出的项）
736 K 腿：∫ṁdt = 4.2609e-3 kg（energy.md 实测），T_s≈735 K，cp_s=1800
      ⇒ 缺口 ≈ 1800·735·4.2609e-3 = 5.64e3 J
末态固相显热（绝对口径）E_s = Σ cp_s·rhos·V·T_s = 1800·(129.2·5.1481e-6)·735 ≈ 880 J
（t=0 时同式 = 1800·(630·5.1481e-6)·305 ≈ 1.78e3 J）
      ⇒ 缺口 / 末态显热 ≈ 6.4×；缺口甚至大于 t=0 的显热库存
```

判断：**这个缺口不能靠"再看一眼采样器"消掉**，它是方程形式问题（温度型 vs 能量型），与
`capacityReference` 是同一件事的两面：一旦允许 `rhos` 随时间变，`C(T)` 的形式就必须补
`−cp T ṁ`，否则"质量流失"在能量账上是免费放热。反过来若把容量冻成 `rhos_ref`（常数），
该缺口形式上消失，但会引入 4.88 倍的导热错配（§3.2）。**两者必须一起改，不能只改一个。**

## 6. 建议的单一自洽账（形态 + 迁移顺序 + 判据）

### 6.1 形态

```
气相（能量）： C_f = cp_f(T)·ρ_g(T)·(1−solid)          # ρ_g = _rho_phys，含局部 T
              D_f = k_f(T)/(cp_f(T)·ρ_g(T))            # PRANDTL / EUCKEN / physical 三臂统一
              源：   TF_dS = Q/(C_f·v_scale)             # Q 是物理 J/m³（现状已如此）
              出生焓： TF_dS = (T_s−T_f)·ṁ/(C_f/cp_f·v_scale) ≈ (T_s−T_f)·ṁ/(ρ_g·v_scale)（不变）
固相（能量）： C_s = cp_s(T_s,Y)·rhos(t)                 # 导热分母同随即时 rhos（删 rhos_ref）
              TS_dS = Q/(C_s·v_scale) − cp_s·T_s·ṁ/(C_s·v_scale)   # 新增"随质量流出的焓"
              （若保留 capacityReference 语义，则只允许把它作为"冻结容量"调试开关，且四站点一起冻结）
```

代价：`ρ_g` 依赖 T ⇒ 与温度场耦合更强（弱可压）；`C_s` 依赖 `rhos(t)` ⇒ 已被现状采用。
风险：气相 `C_f` 变小 `1/ρ̂`（736 K 0.464 倍）⇒ 同一 `dH` 的 ΔT 变大 2.157 倍，必须做 A/B，
不能直接改默认。

### 6.2 迁移顺序（先改哪条 + 配什么 A/B + 每条判据）

| 序 | 改动 | A/B | 判据（可判定） |
|---|---|---|---|
| P0 | `capacityReference` 在 ax 接线（只改反应热，按 loader 契约）或删除（R16 响亮失败） | 736 K 腿 armed/off，800 s | 单步 `ΔT_s(反应热)` 从 `9.45e5` 分母变 `cp·rhos_ref`；非反应热站点的 `TS_dS` 逐位不变；`te50` 移动 <1 % |
| P1 | 导热分母 `rhos_ref → rhos(t)`（`_step_sources.py:686`） | 736 K 腿 + 879 K 腿同配置 | `te50(736)` 从 **306.0 s** 移向 **120–200 s 区间**（`rhos(te50)/630≈0.2–0.4`，`τ∝ρ`）；若移动 <5 % ⇒ 限速不在内导热，本项降级；`X_end` 保持在 **74–83 %**（现状 78.65 % = 100·(1−1.15376e-3/5.40556e-3)），超出即判耦合被改坏 |
| P2 | 气相容量 `C_f → cp_f·ρ_g·(1−solid)`（PRANDTL/EUCKEN 同步） | 736 K + 879 K A/B，`_fluid_capacity_volumetric` 两臂 | 同一 `dH` 的 `TF_dS` 乘 `ρ̂`（736 K ×0.464）；`|T_f−T_s|` 在 te50 时按 `ρ̂` 放大但方向不变；气相能量恒等式 `∫C_f dT = ∫(Q_exch+Q_rxn+Q_birth)dt` 残差 <1 %（现状约 53.6 % = 1−ρ̂ 的量级） |
| P3 | 固相补 `−cp_s T_s ṁ` 项 | 736 K 腿 | §5.2 能量恒等式残差 <1 %（现值 `5.64e3 J / 880 J ≈ 6.4×`）；`te50` 只允许提前（丢失项是冷却项），`X_end` 74–83 % |
| P4 | 物种 dS 两本账（FIX 绝对 kg/m³ vs 非 FIX `/lam`）对齐（见疑点 A） | 736 K 质量账 | `ΣdS_gas/ΣdS_fix = 1.000`（现状已 1e-10 闭合，此项是防回归） |

每步都必须：只改一个站点族 → 跑 G1（allowlist 跟着改）+ G2（`ρ̂` 不变）+ G3（三处 C 仍相等）+
上表判据 → 再进下一步。禁止一步同时动 P1 与 P2（两者对 `te50` 的方向相反，会互相掩盖）。

### 6.3 实测回填（lead， 02:04，736 K 四腿各 ~1890 s）

| 腿 | te50 (s) | X_end (%) | 中心峰 (K) @t | Ts@100 | Ts@200 |
|---|---|---|---|---|---|
| 基线 | 306.0 | 78.66 | 734.91（单调） | 344.0 | 508.8 |
| P1 | 275.5 | 78.76 | 734.94（单调） | 395.5 | 563.3 |
| **P2** | **268.1** | **78.97** | **783.31 @505 s** | 390.6 | 555.4 |
| P1+P2 | 245.8 | 79.64 | 773.16 @395 s | 390.6 | 558.5 |
| D（seepage） | 301.4 | 78.20 | 734.66（单调） | 395.5 | 560.8 |
| 实验 | 265.5 | 78.90 | 792.5 @435 s | 443.6 | 622.1 |
| OF v2606 | 246.3 | 77.89 | 847 @420 s | 471.8 | 609.8 |

1. **P2 是中心放热峰的唯一闸门**：三条不改气相热容的腿（基线 / P1 / D）中心温度全部单调贴壁温；
   一旦 `C_f` 按物理 `ρ_g` 记，中心在 505 s 冲出 783.3 K（高于壁温 47.3 K），te50 268.1 s（实验
   265.5，+1.0 %），X_end 78.97 %（实验 78.90）。此前 all-null 的判别腿（`capacityReference`、
   `deposition: band`、α 减半、生焓 ON、DT/5）都动在固相侧。
2. **P1 不是独立的一本书，而是同一本账的错误写法**：φ=rhos/ρ_m、`k_b=k_mix·φ`、`C_b=cp_mix·ρ_m·φ`
   ⇒ `α=k_mix/(cp_mix·ρ_m)` 与 φ 无关；核内 `k_cfg=k_mix·φ(0)` 不随 φ 变，所以分母取
   `rhos_ref=ρ_m·φ(0)` 才是正确实现（基线），分母取 `rhos(t)` 会把烧失重复计一次（实测 4.88×）。
   若同时把 k 按 φ(t)/φ(0) 缩放，P1 精确退化为基线 ⇒ 不进默认，只留作交互项臂。
3. **D 在热侧弱耦合**：球内速度差 45 % 只换 te50 −4.6 s、X_end −0.45 pp，与
   `porous_book.md` §7.1 的应力比值 4.4e-7 预测一致 ⇒ 保留为审计臂，不改默认。

## 7. 疑点与未决

- **A. 同一 kernel 内两本物种账**：FIX 写绝对 kg/m³（`_chemical.py:856`）不除 lam，非 FIX 除 lam
  （`:859-861`）。两者相加得到 `drho`（`:886`）——算术上对（`energy.md` 实测闭合到 1e-10），
  但"两本账在同一循环里混算"意味着任何一处 lam 的语义改动都会同时污染两条。建议把
  "物理增量 → 各自账"的转换拆到显式函数并进 G1 allowlist。
- **B. `(1−solid)` 到底该不该出现在 `C_f` 里**：`_fluid_capacity_volumetric`（`_core.py:503`，默认
  False）只在 `_step_sources.py:107` 与 `_chemical.py:946-947` 生效。它取决于 `h_sav`/`ΔH` 是
  "每颗粒体积"还是"每总体积"——本报告按"每总体积"处理，因此建议 P2 打开它；但若
  `exchangeSurface` 的语义是 S/V_per_particle，则 `(1−ε)` 会重复计入。需一次专门的量纲 A/B
  （交换热总量对 `ε` 的敏感度），不能靠读注释决定。
- **C. `TS_capacity=1500` 与配置 `capacity: mixture`/`N2`/wood cp 的关系**：G3 用默认 CONSTANT
  测到 `1.5e3·630`；归档 736 K 腿配置是 `capacity: mixture`，实测 C 需在真腿上重测（本轮只做单格）。
- **D. 辐射只有固相侧**：`_step_sources.py:2144-2155` 无气相项。若颗粒内气相吸收/发射可忽略是
  模型假设；一旦要开，必须新增站点（G1 会强制登记）。
- **E. 与 2D/3D 的混账方向相反**（§3.2）：迁移前必须三格式一起裁（R13），否则修好 ax 会把
  2D/3D 的旧读数变成不可比。

## 勘误（2026-12-08）：密度账站点普查重新登记

> 本报告是 2026-10-23 的 dated 审计，正文不回写（R72）。`test_ax_thermal_books` 的 G1 门在合并后的树上实测到 21 个新站点，逐条读源码确认都是**既有五本账的读取**（无新账），已登记进 `BOOK_SITES`：

- `LBM_ax/_solid_fv_ax.py`：1 处 `rhos`（固相有限体积容量，capacity:instant）。
- `LBM_ax/_step_sources.py`：14 处 `rho` 读取（面源/边界宏量）+ 2 处 `solid_capacity_model(...) * ti.max(lbm.rhos[...])`（capacity:instant）。
- `common/_thermal_base.py`：3 处 `_rho_phys`（Eucken/导热分母）+ 1 处 `rhos` 容量分母。

更新后的账目：rho:lattice 63、capacity:instant 13、rho_phys 6、rho_phys:definition 1、rhos:instant 1、rhos_ref:frozen 3。门：`pytest tests/axisym/test_ax_thermal_books.py`（7 passed / 2 xfailed）。
