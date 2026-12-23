# ax 求解器重审 —— 只信代码

用户指令：**不考虑 devlog 与注释里的叙述，它们不完全可信；重新审计代码、重新推导、清理死代码与死格式；
git 历史里也可能有不成立的结论。**

本目录四份报告（全部以当前工作树代码为准，行号为 Python UTF-8 1-based）：

| 文件 | 范围 | 作者 |
|---|---|---|
| `flow.md`（553 行） | `_flow.py` / `_collision.py` / `_eq.py` / `_slbm.py`：算子重建、矩推导、可达性、矛盾、死代码 | flow-audit |
| `energy.md`（158 行） | `_step_sources.py` / `_chemical.py` / `_evolution.py` / `_reaction_base.py` / `_thermal_base.py` / `_pressure*`：三本账 | energy-audit |
| `deadformats.md`（33 KB） | 配置键→消费者、死格式、校验器/加载器不一致、历史结论证伪 | deadformat-audit |
| `lead_derivation.md` | 独立矩推导 + 数值验证 + A/B 实测 + 三条更正 | Lead |

基线：`HEAD = 5ef72147`（develop），工作树有未提交改动（`eqSplit`、`sourceDensity`、`capacityReference`、
固相 `rhos_ref` 改基）。

---

## A. 一句话题眼

这套 ax 求解器的**数值骨架是干净的**（质量/动量一阶矩精确、源项质量账闭合到 1e-10、Guo 半步与前因子配对、
径向 `+1/(6r)` 与 seed `−1/(6r)` 是不动点、导热/对流有解析解门），**但账本口径是混的**：
同一步里气相有两套密度基、固相有两套容量基、多孔区有一个从未被打开过的 1/ε 均衡开关、
压力台账是只印不用的打印账。历史上「已退役 / 已修复 / 默认 ON」的多条结论在代码里查无实据。

## B. 五条硬结论（每条均可被脚本或数值否证）

### B1 默认多孔均衡把动量通量放大了 1/ε，且没有任何配置关掉它
`_flow.py:135` `scale = min(1/eps, 1e6)`（仅 `porous_eq_superficial` 为 False 时）；`_core.py:965`
默认 False；唯一开关 `flowProperties.porousEquilibriumSuperficial`（loader `_config_loader.py:867-878`）
在 556 条 tracked YAML 中 **0 命中**（flow-audit 脚本 `flow_reach_scan.py`；我的 `Select-String` 同样 0）。
独立推导 + 用代码自己的 `_geq` 数值验证（`lead_derivation.md` §2）：`Σf=ρ`、`Σe f=ρu` 精确，
但 `Σee f = ρ((1/3)I + (1/ε)uu)` ⇒ 代码在 ε<1 处解的对流项是 `∇·(ρuu/ε)`。
A/B 实测（`benchmarks/park3_ax/eqsup_736/`，唯一改动开该开关，1335.8 s）：

| 腿 | te50 | X_end | T@100 | T@200 | T@300 | 峰值 |
|---|---|---|---|---|---|---|
| 默认 1/ε | 306.0 s | 78.66 % | 344.0 | 508.8 | 583.1 | 734.9 K |
| superficial | 301.4 s | 78.20 % | 395.5 | 560.8 | 590.3 | 734.7 K |

⇒ 对 te50 只有 −1.5 %，但**早期中心温度抬 +51 K**；两支都无过冲。属于"必须按原理选一支"而非"按拟合选"。

### B2 气相侧同一步两套密度基，固相侧两套容量基
见 `energy.md` §2：反应热/LTNE 换热/PRANDTL 扩散用 lattice `rho`，出生焓用 `_rho_phys`（比值 2.148 @736 K）；
固相导热用冻结 `rhos_ref=630`，三个热源与辐射用瞬时 `rhos`（末端比值 4.88×）。气相容量默认按整格
（`_fluid_capacity_volumetric` 默认 OFF，configs 0 命中）⇒ 孔隙 0.4 时气相热惯性高估 1.67×。
**固相方程因此是"容量随时间塌缩、导热系数分母冻结"的变量系数抛物方程**，与正确的保守形式
`∂t(C T)=∇·(k∇T)` 不等价，差项恰是 `cap = T·dC/dt`（见 B3）。

### B3 能量审计：最大单通道是"随质量流走但没人收的焓"
`scripts/experiments/ax_energy_audit_736.py`（R34 只读探针）t≈210 s，W/m³：

| 探针 | dE | src | q_exch | cap = T·dC/dt | transport |
|---|---|---|---|---|---|
| 中心 r=0.5 mm | +2.49e5 | +7.66e4 | +1.36e5 | **−4.17e5** | +5.90e5 |
| 壳层 r=11.5 mm | −3.93e6 | −1.82e6 | −2.06e6 | **−4.10e6** | +1.99e6 |

`pyroMassSourceEnthalpy: false` 时这份焓不进气相也不在固相源项里 ⇒ 被系统删除。A/B 实测（真跑，800 s）：
te50 306.0 → **299.1 s**（−2.3 %），末值 −0.22 K、X_end −0.42 pp；中心温度 100 s +51.5 K、200 s +52.4 K。
⇒ 它改变"升温前段"，不改变末态与过冲（气固被 `h_sav=2e5` 锁成热平衡，τ≈1 ms ≪ dt=5 ms）。

### B4 压力-密度解耦：台账是打印账，ρ̂ 不是密度
`_pressure_ledger.py` 三个函数唯一消费者是 `_pressure.py:265-268,285-288`；`_p_abs`/`_p_rho_g`/`_p_div`
无任何物理读取（`_p_rho_g` 读取点 0）。`p_abs = P0 + k(ρ̂−1)`，`k = ρ_ref u_ref²/3`，736 K 时 p 全程只变
±0.5 mPa ⇒ 作为"压力"没有物理意义。`ρ̂` 实测到 2.91（`runs/ckpt_ax_T879_epsfit_e0.54/step_0050000.npz`），
而 `ρ_g=p_abs/(RT)≈0.388 kg/m³` 基本只随 T 变 ⇒ **`Σρ̂` 不能当质量用**（此前多处判断踩过这个坑）。
唯一有后果的是 `ledger_source_weight`（Σw=1，给源项动量）。

### B5 物种质量账本来是闭合的；不闭合的是"出口通量"列
我在 `lead_derivation.md` §5 先报过"气相产出/固相失重 = 1.81×"，**该结论错误**，经 energy-audit 用 17 个 ckpt
复核纠正：每步 `ΣdS_gas/ΣdS_FIX = −1.000`（1e-10 级），`∫固相消耗 −4.26091e-3 kg ≡ ∫气相产出 +4.26090e-3 kg`。
我读的 `*_outlet_outlet_flux.csv` 是 `Σρ_lat Y v_LU 2πr dx²/dt`（`sampling.py:527-563`），正确质量流量需
再乘 `ρ_g·dx`（736 K 因子 4.655e-4），且它读的是边界单元 `(Y,v)` 乘积而不是面通量（ax 无分布级边界账，
`sampling.py:234-251` 返回 None），出口单元 `Y_tar` 峰值 1.59 > 1。**该列在任何记账里都不能用。**

## C. 死代码 / 死格式：本轮已清理与待清理

### 已删除（本轮，已通过 `compileall` + `ruff` + 200 步 verify 冒烟）
- `src/LBM/LBM_ax/_chemical.py` `@ti.func arrehnius`（0 调用点；活路径是 `batch_arrhenius`）。
- `src/LBM/config/_config_validator.py` 白名单里的 `plain` / `zhou2008`（loader 早已响亮 raise）。
- `src/LBM/config/_config_loader.py` 两处把 `plain` 当活格式的 docstring 残留。
- `src/LBM/config/_config_loader.py` 一条假日志：`dragSeedCompensation` 打印 "ON since"，
  而构造缺省自 `ed246558` 起就是 `False`。
- **`flowProperties.eqSplit` pressure 臂**（`_flow.py::_geq_split`、`_mom_divisor`、`_geq` 的编译期分派、
  `_core.py::_p_eq_split_pressure/_p_eq_rho0`）。删除理由见 B4/flow.md §6：只换了 `_macro_local` 的分母，
  `_source` 的 `ΣS=3(a·u)(ρ0−ρ)≠0`、`guo_half_step_velocity` 仍除 ρ、动量注入仍按 ρu ⇒ 实测速度场全 NaN。
  loader 侧**保留 tombstone**（R86）：键出现即点名 raise，绝不静默回退到 density 臂；
  门 `tests/axisym/test_ax_eqsplit_tombstone.py`（4 passed）。腿目录 `benchmarks/park3_ax/eqsplit_736/`
  一并删除（它只产出过 NaN）。

### 待清理（本轮不动，理由见下）
| 对象 | 位置 | 状态 | 处置建议 |
|---|---|---|---|
| `_mrt_axis_source_moments` / `_mrt_axis_regular` 分支 | `_flow.py:737-773`、`set_mrt_axis_closure`（`_io.py:859` 仅定义） | 全仓 0 调用者 | 删，但要同步 `_slbm.py` |
| `guo_half_step_velocity` | `_collision.py:58-75` | 0 调用者 | 删 |
| `_thermal_pressure_acc` | `_flow.py:579-615` | ax 无 `_thermal_T_ref` 写入点，loader `:736-759` 无条件 raise | 删（2D/3D 的 thermalPressure 是另一支，仍活） |
|`eqSplit: pressure` 臂 | 见 §C 已删除 | **已删除**（结构不自洽 ⇒ 速度全 NaN） | 已删；loader 留 tombstone raise |
|`capacityReference` | `_thermal_base.py:171-173` + loader | **只对反应热生效**：`volumetric_heat_capacity_solid` 用它，而气固交换/辐射仍用 `solid_capacity_model(...)*rhos`（瞬时）⇒ 打开后两条热源分母不同基（B2 同族） | 要么三处统一，要么删键并说明 |
| 2D 的 `pyroVolumeProjection` 6 子键 | loader `:1846-1855` 不调 parser | 完全静默 | 加 warning 或删 |
| `configs/studies/packed_bed_biomass_full_pyrolysis.yaml` | — | 加载必 raise（mobility 无主键），校验器不拦 | 修或删 |

## D. 被代码证伪的历史结论（详见 `deadformats.md` §4）

| commit | 声称 | 代码事实 |
|---|---|---|
| `eabac124`(09-30) | `dragSeedCompensation` 构造缺省 ON | `_core.py:556` 是 `False`（blame `ed246558`），从未变 True；loader 还打印 "ON since"（本轮已删） |
| `176205c9` | `app.py` "0 internal references"（可删） | 现 `app.py:360/801/1051/2192/2220` 五处使用 ⇒ 正是后来 5 个 F821 的根因 |
| `3eb233c9` | `drho_cap` 已退役 | 钳位仍在 `common/_reaction_base.py:752-753`（值 1e30），2D/3D `_core.py:141-142`/`:699` ⇒ 只改了默认值，路径没删 |
| `48ed83e4` | `p_abs = P0·rho` | 现台账是仿射 `P0 + k(ρ̂−1)`，两者不是一回事 |
| `48ed83e4` | 1200 步位级 A/B 证明等价 | A/B 源未启动，是空命题 |
| `a54ec844` | `docs:` 提交 | 实际改了 405 行 `_core.py` 语义 |
| `621204fe` | 某键 "retired" | 只是 config pin，代码路径未删 |
| `dbe9c0fe` | "porous layer 不存在" | SLBM 仍拒绝该组合 |
| `51234af1` | 以 `variableSoundSpeed` 替代 `thermalPressure` | `variableSoundSpeed` 已在 被删除 |

## E. 独立推导的要点（`lead_derivation.md`）

- 离散速度/权重取自 `_core.py:44-45`（标准 D2Q9，`cs²=1/3`）。
- `f_eq = r w_k ρ (1 + 3e·u + (4.5(e·u)² − 1.5u²)·s)`，矩恒等式见 B1；`s=1` 时即标准弱可压 LBM，
  `p_lat = ρ/3`。
- 体积平均（seepage）形式的动量方程要求 `1/ε` 出现在对流项时，**压力梯度必须同时乘 ε**、粘性用有效粘性；
  当前代码只放大对流项 ⇒ 两支都不自洽（`s=1` 等价"多孔区当纯 NS"，`s=1/ε` 只放大对流）。
- 拖曳前因子 `β = ε·ν·Dc`（`_flow.py:393-394`）相对对流是 ×ε，与 1/ε 恰好反向叠加（flow.md §5）。

## F. 复现

```
.venv\Scripts\python.exe _tmp\moment_probe.py                 # 平衡态矩验证（eps=1 / 0.4）
.venv\Scripts\python.exe scripts\experiments\ax_energy_audit_736.py --warmup 40000 --steps 2000 --every 10 --write
.venv\Scripts\python.exe scripts\experiments\ax_eqsup_736_leg_maker.py   # 生成 A/B 腿
.venv\Scripts\python.exe scripts\experiments\run_ax_leg.py benchmarks\park3_ax\eqsup_736\ax_T736_eqsup.yaml runs\eqsup_736\leg.log
```
