# LBM2D 标量处理与边界条件审计修复（）

分支：`fix/lbm2d-scalar-bc-audit`（自 develop @7ecb508）。范围：LBM2D 标量
（TF/TS/物种，D2Q5）处理与 BC 编排；跨格式一致性改动单独标注。

## 诊断与修复

### B1 — AA/ET/RegAA 标量 BC 永远到不了角格（修复）

**缺陷**：`boundary_condition_nee_aa` / `boundary_condition_nee_et` /
`boundary_condition_regularized_aa` 的 y 面扫描用 `range(1, nx-1)` 排除角列，
而标量 BC 没有独立的角格通道（流场角格由 `apply_corner_equilibrium[_et]`
负责，标量没有对应物）→ 底/顶 fixedValue/zeroGradient 在 AA 族模式下**静默
不作用于 4 个角格**。AB NEE/NEBB/ES/Reg、NEBB-AA、BOUZIDI-AA（注释明确写了
"y-face sweeps cover all i, so the corner cells are reconstructed there"）
都覆盖角格——AA 三编排器属遗漏而非设计。

**证据**（S2 导热夹具：底 800 K / 顶 300 K / x 周期，5000 步，修复前）：

```
AA bottom row: interior col 15: 800.000 K | corner i=0: 768.240 K | corner i=29: 768.240 K
AA top row   : interior col 15: 300.000 K | corner i=0: 332.413 K | corner i=29: 332.413 K
AB（对照）  : 全行精确 800/300 K
```

角格偏差 ~32 K（跨距 500 K 的 6.4%），热导算例的角列温度被系统性低估/高估。

**修复**：三个编排器在 y 面扫描后追加**仅标量**的角格通道（流场部分不动，
corner-equilibrium 语义保持），面守卫与各自 y 面扫描一致（非周期才施加；
施加顺序 x→y 与 AB 相同，角格上底/顶后写生效——与 AB "last write wins"
一致）。回归：`tests/scalar/test_lbm2d_scalar_bc_audit.py::TestScalarCornerCoverage`
（AB+AA 参数化；修复前 AA 角格 768/332 K 断言即失败）。

### B2 — AA/ET 温度缺上钳制（AB parity，修复）

**缺陷**：AB 宏观恢复对 TF.S/TS.S 钳到 [0,1]（753d535 综合修复）；AA 内核
`_aa_scalar_temperature_d2q5`（AA/ET 共用，经 `_aa_scalar_point`）只钳
`max(0,·)`，且注释声称"AB 只用 max(0,S)"——该注释自 753d535 起已失实。
dS 累积/辐射反馈的无界放大在 AA 下不受上界约束，与 AB 行为分叉。

**修复**：`S_field[idx] = ti.min(ti.max(0.0, S_local), 1.0)` + 更正注释。
回归：`TestAATemperatureUpperClamp`（注入 Σg≈2 的放大态，3 步后 AB/AA 均
≤1.0；修复前 AA 读 ~2.0）。

### B3 — `set_s_BC_flux` 死 API（静默 no-op，加诚实告警）

**缺陷**：`flux_BC` 自 V20260109 起只有写入（setter + 初始化置零），**任何
内核从不读取**（2D/3D/ax 均如此；`grep flux_BC src/` 证实），且 setter 连
`BC[index]` 类型都不改——配置了 Neumann 通流的用户得到的是该面原 BC 类型的
行为，无任何提示。全仓库（configs/tests/examples/frontend）无一处调用，
属"暴露但从未生效"的公共 API（`set_specie_BC_flux` 同样转发到它）。

**修复**：`ScalarBaseField.set_s_BC_flux` 首次调用时发一次 `RuntimeWarning`
（对齐 `set_BC` 对 convective 降级的既有先例），值仍存储。真正实现 D2Q5
Neumann 通流 BC 是新数值方案（需走 oracle/验收阶梯），留作后续工作。
回归：`TestFluxBCWarning`（warns 断言 + 仅告警一次）。

### B4 — Rosseland ε=1 端点 inf/nan（除零防护，三格式）

**缺陷**（审计 F10 已列 P2）：`32σ·dp·T³/(9(1−ε))` 在 ε=1 除零 → 2D/3D 得
inf（ax 旧掩码 `+1e-12` 得 ~1e12× 极大值，掩码位宽不一致）。

**修复**：三格式统一 `ti.max(1.0 - eps, 1e-6)`（`LBM2D/_thermal.py`、
`LBM3D/_thermal.py`、`LBM_ax/_flow.py`）。ε ≤ 0.999994 时逐位不变；
回归 `TestRosselandEndpoint`（ε=1 有限性 + ε=0.5 精确解析和）。

### B5 — inline-NEE 偶半步静默跳过标量 BC（潜在，顺带修复）

**缺陷**：`feat/aa-inline-nee` 实验钩子开启时（`es==1 ∧ post==0`），
`_nee_aa_face_x/y` 整体被跳过——内联 NEE 只重构**流场** `f_comp`，从不处理
`g_comp` → 壁面标量 BC 在偶半步丢失（AA 标量 BC 是按半步交替修正槽位的，
丢一半即系统性偏差）。钩子默认关闭，属潜在缺陷。

**修复**：把 inline 守卫从编排器移入 `_nee_aa_face_x/y` 内部、只包住流场
NEE 调用；标量 BC 两个半步都保持生效。编排器分支相应简化，流场行为逐位
不变（守卫条件原样搬移）。

## 待决策（未改，需用户拍板）

**Rosseland 的 `ε` 槽位读的是发射率场，文献公式应为床层孔隙率**。
维度分析：Rosseland `k_r = 16σT³/(3β)`，不透明颗粒床的消光系数
`β = (3/2)(1−ε)/d_p`（投影面密度）→ 恰得实现的 `32σ·dp·T³/(9(1−ε))`，
其中 **ε = 孔隙率**。按发射率读则物理方向颠倒（黑体 ε=1 → k_r→∞，而黑体
吸收最强应给最短光子自由程/最小辐射导热），且与同场的 SURFACE_UNIFORM
表面发射率语义冲突（`configs/park_macro_*` 同一块里 `emissivity: 0.6` 与
`porosity: 0.4` 并存——两个字段都在，只是 Rosseland 取错了那个）。
**未改的原因**：`test_emissivity_enters_denominator` 把现行契约钉为发射率，
且 Park 标定 v6 配置刚按现行语义跑完——改语义=改标定输入，须重跑验收。
建议后续：`radiationProperties` 拆出独立键（如 `rosselandPorosity`，默认取
`1−solid`），三格式同步，Rosseland 测试与 Park 对比重跑。

## 其它已核实非缺陷（记录备查）

- `_apply_mass_fraction_boundary` 角格双写：面序 0→3 后写生效，与 AB 面扫
  描的角格次序一致；注释"One writer per cell"指无并行竞态。
- 物种 AA/AB 均无上钳制（concentration 形式无界是既有约定，固相路径另有
  100.0 上限）；气相 `max(0,·)` 两格式一致。
- NEBB-AA 无周期守卫 vs AB `_apply_scalar_bc` 有：两者最终都被 field 级
  `BC.periodic` 检查兜住，只是保护层不同，无用户可见差异。

## 验证

- 新增回归：`tests/scalar/test_lbm2d_scalar_bc_audit.py` 6 个（B1×2、
  B2×2、B3、B4）— 全绿。
- 探针：`_tmp/probe_aa_corner.py`（修复前/后对照见 B1 证据）。
- A/B 对照（develop stash 基线 vs 本分支，同一组文件、无干扰顺序执行）：

  | 文件 | develop 基线 | 本分支 | 结论 |
  |---|---|---|---|
  | test_scalar_boundary_cross_format | 4F/3P | 4F/3P | 同一组既有失败 |
  | test_pure_diffusion | 1F/8P | 1F/8P | 既有失败（10k 容差） |
  | test_diffusion_accuracy | 14P | 14P | 一致 |
  | test_lbm2d_scalar_fixes | 10P | 10P | 一致 |
  | test_lbm2d_rosseland | 6P | 6P | 一致 |

  即：本次修复在标量套件上零回归；残余失败均为 develop 既有。
- 分块跑的其余 scalar 文件（thermal 11P、chemistry 16/18、rosseland 6P、
  species_bc 3P、reaction_concentration 6P、reaction_heat_cap 6P、
  mrt_chemistry 8P、thermal_diffusivity 7P、ab_bgk_mass_fraction 33P、
  species_conservation 3P、reaction_closure 5P、porous_default 16P）
  全绿，除下述既有失败。

## 既有失败清单（develop 上已存在，未在本分支修改）

1. `test_lbm2d_chemistry::test_mass_kinetics_tar_zero_d_reference` —
   已记录于 `full_suite_theory_comparison.md`（Park 标定进行中，
   阈值待 v6 重标）。
2. `test_lbm2d_chemistry::test_park_879k_char_within_range` — 同上；另因
   349b7f0 清理把 `park_validation.py` 归档到 `scripts/archive/`，测试的
   `sys.path` 仍指向旧位置（ModuleNotFoundError）。
3. `test_scalar_boundary_cross_format` 4 例 — LBM3D-AA R²=0.9745<0.98、
   LBM_ax-AB 剖面非单调、LBM_ax-AA 撞上 legacy AA 删除后的
   NotImplementedError（测试未跟上 删除）、ax-vs-2D Δ=0.095。
4. `test_pure_diffusion::test_bgk_split_10k` — D_lu=3e-4 下 10k 步远未达到
   扩散均衡（τ ~ L²/π²D ≈ 5e6 步），容差 0.25·T_HOT 物理上不可达，属测试
   标定问题而非求解器缺陷。

## 运行注意（本次踩坑）

Taichi 1.7.4 的 JIT 在 import 与编译之间用 `inspect.getsource` 现读源码：
若 pytest 进程存活期间源码被替换（如 git stash / 编辑 `_boundary.py`），
行号漂移会以 "Cannot find source code for Object: update_bc_kernel" /
`IndexError` 的形式炸掉后续内核编译，且报错头显示的是行号处的无关函数。
跑套件期间不要改动 src/（本次 pure_diffusion/diffusion_accuracy 的
8F/1F 即由此产生的伪影，A/B 干净重跑后消失）。
