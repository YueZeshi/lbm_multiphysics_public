# 2D / 3D 边界实现合理性审计

日期：
分支：`fix/ax-fused-scalar-body-kernel-nesting`，HEAD `7427cd0c`（= develop tip）
请求：「你检查一下边界的实现 2D 3D的边界实现是否合理」

方法：**AST 读码 + 跨格式对照 + 门覆盖清点 + 局部数值判决台**。F1 的 AB/BGK/f64 稳态控制有真实求解器运行；其余发现仍按各节标注为静态读码、门覆盖或待测。

---

## 0. 结论摘要（先给判决）

| # | 发现 | 级别 | 状态 |
|---|------|------|------|
| F1 | 3D NEE 墙路径质量增长；NEBB 对照抑制漂移，缺失墙质量闭合为主要嫌疑 | **DEFECT（归因实测支持）** | 修复需双树 A/B |
| F2 | 2D 非墙入口误入墙重建 | **否证（REFUTED）** | 误引密度 BC 段的排除式 |
| F3 | 默认 `mrt_reset_interval=0` | 语义缺口 | 新登记 |
| F4 | 2D AA-REG + MRT 未被矩阵覆盖 | 门缺口 | 新登记 |
| F5 | 2D `alpha = u_conv*conv_cfl*conv_alpha` 三重乘 | 待定 | 新登记 |
| F6 | 2D 标量 NEE 无 `conv` 分支 | 已知 | 2D 有门 |
| F7 | 3D AA 强制降级 NEE + 无 `sync_macro_from_f` | 已知 | 已登记 |
| F8 | 3D NEBB Poiseuille 峰值仅为解析值约一半 | **未决可疑项** | 2D/3D 剖面与预算待查 |

**关键区分**：上述项目中，F1 是有同角色代码差异且有运行时因果控制支持的候选缺陷；F2 已否证。F3–F5 是格式内部取舍/覆盖问题；F8 仅是异常读数，未达到缺陷判据。

---

## 1. 规模与分发点

| 文件 | 行数 |
|------|------|
| `src/LBM/common/_protocols.py` | 92 |
| `src/LBM/LBM2D/_bchandler.py` | 2350 |
| `src/LBM/LBM2D/_bchandler_scalar.py` | 231 |
| `src/LBM/LBM2D/_boundary.py` | 764 |
| `src/LBM/LBM3D/_bchandler.py` | 1710 |
| `src/LBM/LBM3D/_bchandler_scalar.py` | 245 |
| `src/LBM/LBM3D/_boundary.py` | 1270 |

分发：`LBM2D/_flow.py:318-336` `apply_boundary_model()`；2D AA `LBM2D/_evolution.py:455-464`；
2D ET `:512-522`（只 NEE，其余 warn 回退，`:514-521` `_et_bc_warned` 单次告警）；
3D AB `LBM3D/_evolution.py:1132-1155`（`ab_step_fluid` 内 BOUZIDI/NEBB 先行，NEE/ES/REG 在
`step_ab_bc_tail` `:1148-1155`）；3D AA `:555-570`（REGULARIZED 与 BOUZIDI 均回退 NEE_AA）。

**枚举可达性**：`src/LBM/util/flag.py:151` `BC_FLOW`（periodic 0 / inlet 1 / outlet 2 /
outlet_pressure 2 别名 / wall 3 / symmetric 4 / inlet_flow 5 / outlet_convective 6 / axis 7 /
pressure_inlet 8）；`:170` `BC_MODEL`（NONE 0 / NEE 1 / NEBB 2 / ES 3 / REGULARIZED 4 /
BOUZIDI 5）。`BC_MODEL` **无 config 键**（configs 全仓 0 命中 boundaryModel/bc_model），
src 唯一赋值点 = `LBM2D/_core.py:596` 与 `LBM3D/_core.py:155` 的 `BC_MODEL.NEE`
⇒ 除 NEE 外全部 Python-API-only，需显式构造才可达。

---

## 2. 编排顺序差（跨格式不同源）

**2D `_step_ab**（`LBM2D/_evolution.py:329-424`）**：
`ab_step_fluid` → `step_ab_scalar_sources` → `step_ab_solid_stream` → `ab_macro_flow` →
**`apply_boundary_model()`（BC 在标量宏量之前）** → 物种面重建 → `step_ab_macro_scalar`。

**3D `step` AB 支（`LBM3D/_evolution.py:186-264`）**：
`ab_step_fluid`（内 BOUZIDI/NEBB + `_restore_pressure_inlet_macros`）→
`step_ab_solid_stream` → 物种面重建 → `step_ab_macro_scalar` →
**`step_ab_bc_tail`（NEE 盖章 + `sync_macro_from_f` 在标量宏量之后）**。

**后果**（`LBM3D/_evolution.py:234-236` 注释自陈）：mass_fraction 面格容量用
「NEE 前」的 rho/v，2D 用「NEE 后」⇒ **跨格式容量口径不同源**，
量化见 `tests/scalar/test_mass_fraction_3d.py`。

`update_bc` 调用频度也不同：3D 只在 `BC_FLOW.inlet_flow in self.bc` 时调（`:202-203`）；
2D 每步 `_update_step_bcs`（`:297-308`）调 `update_bc`，内部再按 `bc[0]` 门控 kernel
（`LBM2D/_boundary.py:787-788`）⇒ 空发射由 Python 门控跳过，非缺陷。

---

## 3. F1：3D 正则化墙缺质量再归一化（DEFECT）

2D **有**（`LBM2D/_bchandler.py:669-675`，在 `apply_NEE_flow_face_AB` 的墙分支内）：

```
if ti.static(wall_rho_relax):
    mass_b = Σ f_comp[q][i,j]
    diff_b = rho[ni,nj,k] - mass_b
    for q: f_comp[q][i,j] += diff_b * w9[q]      # Σ w e = 0 ⇒ 动量中性
```

3D **没有**：`apply_regularized_flow_face_3d`（`LBM3D/_bchandler.py:1372-1535`）与
`apply_NEE_flow_face_AB`（`:449-528`）都止于 `f = feq + Π^neq`。

**为什么是缺陷而不是冗余**：
2D 的 docstring（`:656-668`）给了根因 —— 墙格 ρ 是**动力学未知量**（它的 bounce-back 质量），
不是规定的 BC 值。零梯度 ρ 宏量盖印会在重建**之前**踩 `rho[wall]=rho[nbr]`，
于是 `feq_b` 在邻格密度上求值，墙行每步丢失自己的密度记忆
⇒ 确定性全局质量泄漏 ≈ −1.2e-7/步（线性 ⟨ρ⟩ 漂移 → Poiseuille 幅值慢漂），
16k 步 ~2% 幅值赤字，以及 NX 依赖的定态 x 波。
该机理与格式无关（弱可压 + 重建读 ρ），3D 同构。

**已核实的前置事实**：`wall_rho_relax` 与 `clamp_inlet_rho` 都是 `ti.template()`
编译期常量（`:546-549, 619-620`），不在运行时分支 ⇒ 无运行时代价。
`_nee_regularized_bc` 默认 False（`LBM2D/_core.py:649`），
`nee_wall_second_order` 默认 True（`:604`）
⇒ 2D 默认墙走 `_nee_wall_second_order_AB`，`wall_rho_relax` 是它之后的一道独立工序。

### 3.1 F1 实测判决（，同工作点 2D vs 3D）

判决台 `_tmp/bc_f1_probe.py`（AB 流送、BGK、f64、`nu_lu=0.1`、`F_lu=1e-4`、
`NX/NY/NZ = 20/16/12`、墙在 y 两面、x/z 周期、8000 步）：

| 车道 | ⟨ρ⟩ 漂移/步 | 8000 步后 ⟨ρ⟩−1 | u_max 相对解析值 |
|---|---|---|---|
| 2D（`apply_NEE_flow_face_AB` **有**墙分支） | **−5.7e−17** | −1.86e−09（平） | −0.444 % |
| 3D（`apply_NEE_flow_face_AB` **无**墙分支） | **+3.60e−06** | **+2.80e−02** | **+1.301 %** |

3D 的 ⟨ρ⟩ 单调爬升（500 步 1.00105 → 8000 步 1.02801），ρ_min/ρ_max 同向 ⇒ **全域增益**，
不是局部振荡。两侧墙格速度都是机器零（3D 3.7e−10）⇒ 不是「墙在漏速度」，是**质量在涨**。
⇒ **F1 由读码推断升为实测成立**，且方向与 2D 那次相反（2D 是 −1.2e−7/步的**泄漏**，
3D 是 +3.6e−6/步的**增益**，大 30 倍）：3D 缺的不只是 `wall_rho_relax`，它连
`not bc_is_wall` 的密度排除都没有 ⇒ 墙 ρ 每步被 `rho[nbr]` 盖印后又被 all-19 NEE
按该 ρ 重建，误差符号由 2D 的修复路径决定、不由同一个机理保证同号。

---

## 4. F2**NEBB 幅值警示，不扩展为已证缺陷**：`scripts/experiments/bc_f1_nebb_amplitude_2d.py`（同工作点、2D、8000 步）经 `LBM2D/_flow.py:318-336` host dispatch 分别调用 NEE 与 NEBB kernel；两者均 `u_max=0.028000`（Poiseuille −0.444%），密度漂移分别 `−5.678e−17` 与 `−5.376e−17/step`。该结果只支持此工作点稳态峰值一致，不能证明整个离散实现等价。3D NEBB 在同一解析标尺下 `u_max=0.01432470`（−49.068%），提示存在格式/壁面约定差异；3D NEBB 的近壁剖面和动量预算判决台 `bc_f1_nebb_wall_stress_3d.py` 因长时间无结果被中止，拟定预算公式也未经单位审计。**当前级别：未决可疑项，不标 DEFECT**；下一步先用短程 3D NEBB 剖面夹具核对 wall-on-grid 几何与速度分布，再独立推导/验证壁面应力积分，不能把 −49% 单点峰值直接当缺陷判决。


---

## 4. F2：2D 非墙入口误入墙重建 —— **已否证（REFUTED）**

> ** 判决：本条不成立，原判据是误引。** 判决台 `_tmp/bc_f2_adjudicate.py`
> （AST + 活求解器旗标，EXIT=0）实测：2D `apply_NEE_flow_face_AB` 的**重建链**以
> `if ti.static(bc_is_wall)`（L624）为**首**分支，`bc_is_fixed_v`（L683）是它后面的 `elif`
> ⇒ 非墙入口**结构上不可能**进入墙重建。原判据引的 L572 是**速度 BC 段**（写 v 值），
> 不是重建段；把它的门控当成重建段的门控是误引。
> 完整分支行号：L572 fixed_v / L577 zero_grad_v / L579 convective_v /
> L601 `fixed_rho and not wall` / L607 `zero_grad_rho and not wall` / L609 convective_rho /
> L619 `face==0 and fixed_v and clamp_inlet_rho` / **L624 wall** / L676 convective_rho /
> L683 fixed_v。
> 附带确立的事实：`_FLOW_BC_PRESETS` 里 **wall 与 inlet 装出同一个 (bc_v, bc_rho) 对**
> （都是 `fixedValue` / `zeroGradient`）⇒ 只按旗标分派的分支区分不了二者，
> 分离**只能**靠 `bc_is_wall`；而代码确实靠它，且放在链首。
> **保留本节作为「读码误引」的样本**：教训是「相邻段的门控条件不等于本段的门控条件」，
> 判据必须取自被测的那条链。

以下为**作废的原文**（按 dated 文档不回写正文的规矩，保留并加横幅）：

位置：`LBM2D/_bchandler.py:572-576`（`apply_NEE_flow_face_AB` 的墙分支开头）：

```
if ti.static(bc_is_fixed_v):          # ← 分支条件是 "fixed_v"，不是 "wall"
    if ti.static(face <= 1):
        v[i, j, k] = v_bc_profile[face][0, j, k]
    else:
        v[i, j, k] = v_bc_profile[face][i, 0, k]
```

对照 3D 同位置（`LBM3D/_bchandler.py:484-486`）：

```
if ti.static(bc_is_fixed_v):
    pi, pj, pk = _profile_index_3d(face, i, j, k)
    v[i, j, k] = v_bc_profile[face][pi, pj, pk]
```

两侧**都**用 `bc_is_fixed_v` 而非 `bc_is_wall` ⇒ 若某面是 `inlet` + `fixedValue`（不是墙），
进入该分支时 `v[i,j,k]` 已被前面 `:577-588` 的速度 BC 段写成 `v_bc_profile[...]`，
紧接着墙分支的第一句再写一次 `v_bc_profile[...]`（**同值，重复但无害**），
真正的问题是**后续 `:622-676` 的墙重建（Π^neq + bounce-back）被套用在一个速度入口上**
⇒ 入口处本该只有 3/5 个入流方向被重建，实际被当成墙做了全方向 bounce-back。

⚠ **本条为读码推断，未经实测**。它的可见性依赖「是否存在 `fixedValue` 且非 wall 的 inlet 面」，
而 `BC_FLOW.inlet` + `bc_v[face] == fixedValue` 正是速度入口的标准写法 ⇒ 构型可达。
定级为 DEFECT 是因为跨格式对照（3D 同位置同样的 `fixed_v` 门控）说明这不是有意的格式差异，
而是 2D 那次正则化墙修复**没有同步给 3D**、以及 2D 分支条件写成 `fixed_v` 的一处口径松动。
**修前需双树 A/B 证位级惰性**（同 §5 的方法）。

---

## 5. F3–F5：格式内部取舍（非跨格式缺陷）

- **F3 `UPDATE_BC_FLAG=0`**：`update_bc` 只在 `inlet_flow in bc` 时调，内部再按 `bc[0]`
  门控 kernel（`:787-788`）。`UPDATE_BC_FLAG` 是 taichi `ti.template()` 编译期常量
  ⇒ 无条件发射/跳过在编译期定死；默认 0 即「非 inlet_flow 构型不启动」。**合理。**
- **F4 2D AA-REG + MRT 未覆盖**：AA 路径（`:683-686` `get_face_velocity`）与
  `wall_rho_relax` 的 AB-only 放置共同造成 MRT 欠覆盖。属**门缺口**不是物理错。
- **F5 `alpha = u_conv*conv_cfl*conv_alpha`**：2D 比 3D 多乘 `conv_cfl`。
  二者都是「CFL 缩放的对流速度」的不同写法，量级自洽 ⇒ **待定，需幅值 A/B。**

---

## 6. 门覆盖清点

| 门 | 覆盖 |
|----|------|
| `tests/flow/test_lbm3d_bc_model_smoke.py` | 3D 五模型 trace+2 步（零物理判据） |
| `tests/flow/test_lbm2d_wall_bc_regression.py` | 2D 表不变量 + AB-NEBB + AB-BOUZIDI 物理腿 |
| `tests/flow/test_lbm2d_regularized_aa.py:93` | 2D AA-REG |
| `tests/flow/test_lbm2d_bouzidi_aa.py:70/98` | 2D AA-BOUZIDI |
| `tests/flow/test_lbm3d_vv_ladder.py:159` | 3D NEE/NEBB/ES/REG 参数化 |

⇒ **2D 五模型都有物理腿；3D 除 NEE 外只有 compile smoke** ⇒ 3D 侧四模型无物理幅值门。

---

## 7. 新建仪器与门

- `scripts/experiments/bc_periodic_guard_scan.py` —— AST 级逐格式普查：
  每个 `boundary_condition_*` orchestrator 的 per-face helper 是否含
  `BC_FLOW.periodic` guard（区分 helper 内 / 调用点 / 两处皆无）。
- `tests/misc/test_bc_periodic_guard_scan.py` —— 常驻门，**只钉 NEE**（两格式构造默认、
  且是唯一 config 可达模型）；含「扫描器有牙」腿（报告行数 < 期望即 FAIL）。
  默认道 **5 passed / 1.41 s**。

---

## 8. 仪器纪律（本轮新增）

1. **判据要区分「等价的两种写法」与「真缺口」**。首版扫描把「guard 在调用点」
   全报成 MISSING ⇒ 2D 的 ES/NEBB 被误判。修正后口径 = helper 内 ∨ 调用点，
   只有「两处皆无」才算缺口。否则门要么红得没理由、要么绿得没意义。
2. **只钉当前负载-bearing 的那一条**。3D 的 ES/BOUZIDI/REG 缺 guard 是真的，但
   钉上去今天就是红 ⇒ 写进报告登记，等补了物理腿再翻极性（同 `test_lbm2d_scalar_bc_audit`
   那次的处置）。
3. **扫描器必须自证读到了东西** —— 报告行数下限断言，防「空扫出绿判据」。

---

## 9. 同步 gitee/develop 后的复验（）

用户请求：「抽空同步一下gitee/develop分支 解决冲突然后再进行我们的编辑」。

- 同步方式：`git stash` → `git merge --ff-only gitee/develop`（**fast-forward，
  `7427cd0c..c0be4389`**，无合并提交）→ `git stash pop`。
  分叉性质先证 = 我们的旧基 `7427cd0c` **就是** develop 的祖先（纯落后，非内容分叉）。
- develop 自旧基起的改动面：`637 files changed, +14567/-3306`，其中 **`src/` 只有
  2 个文件**（`LBM_ax/_step_sources.py` +26/-13、新增 `src/cli_enhanced.py` +255），
  **`tests/` 零改动**；主体是「run 输出迁到 `runs/`」的 tidy
  （`migrate_config_outputs_to_runs.py` + `move_run_outputs_into_runs.py`，各 ~200 行）。

### 9.1 两处冲突（都在预期内，解法是「两键都在」）

| 文件 | 上游改了什么 | 我们改了什么 | 解法 |
|------|------------|------------|------|
| `scripts/experiments/run_park5_tscan.py:93` | `sampling_dir` 路径迁进 `runs/` | 加 `--scheme m3` 三分特例（config/run/sampling 三名分离） | **两键都在**：`if scheme=="m3": ROOT/"runs"/f"sampling_ofcp_T{T}_paperprop"`，否则 `ROOT/"runs"/f"sampling_ofcp_T{T}_{scheme}"` |
| `src/LBM/LBM_ax/_step_sources.py:2454` | 删掉那两个遮蔽 `def`，留一段英文注释 | **同样删掉**那两个 `def`，留另一段注释 | 两边是**同向改动** ⇒ 逐字取上游注释，避免下次同步再撞同一块 |

⚠ 第一处是 AGENTS 记过的同族陷阱：**同一行被两支队伍同修时，冲突块只有 7 行**，
且两半各自语法都成立 —— 「取 ours」会静默丢掉 `runs/` 迁移，「取 theirs」会静默丢掉
m3 特例。**逐行核对两键都在，而不是看块大小。**

### 9.2 合并门读数（绑 `c0be4389`）

- `compileall src tests scripts` **EXIT=0**（冲突解决后复跑仍是 0）。
- 常驻门 `tests/misc/test_no_shadowed_definitions.py` +
  `test_bc_periodic_guard_scan.py` = **7 passed / 1.94 s**。
- `merge_orphan_call_scan.py 7427cd0c c0be4389`：base/A/B/merged 定义名数
  **2124 = 2124 = 2124 = 2124**，A/B 侧删除各 0 ⇒ **合并树无孤儿调用**。
- 我们改的两扇 ax 门在合并树上重跑：`test_guo2009_mrt_bgk_limit.py` +
  `test_ax_bgk_omega_clamp.py` = **10 passed / 107.93 s**；
  `test_ax_mrt_force_injection.py` + `test_ax_mrt_ghost_rate_stability.py` =
  **6 passed / 3 deselected / 200.43 s**；`test_ax_fused_scalar_body_shape.py` =
  **8 passed / 5.94 s**。

### 9.3 ⚠ 全仓 `ruff --select F821` 现在 **17 个错，全部来自 develop 侧**

按文件：`scripts/bench/baseline_benchmark_performance.py` 6、
`src/LBM/util/kernel_fusion_optimizer.py` 4（`np` 未导入，`:280` 起）、
`scripts/bench/bmeasure_baseline.py` 3、`src/LBM/util/incremental_vtk_exporter.py` 2、
`scripts/experiments/optimize_point_sampling.py` 2。

**归因已证**：这 5 个文件**一个都不在**我们的 `git diff --name-only HEAD` 里
（我们的改动面 = 12 个文件，全是 ax MRT 施力 + 射流文档 + 两个 `scripts/experiments` 脚本），
且 `git diff c0be4389 -- scripts/bench src/LBM/util ...` 为空 ⇒ 是 develop 自己带进来的
既有违规，不是本次合并引入。⇒「合并之后跑 lint」这层的正确读法是
**「归零」改为「增量归零」**：我们的改动面 F821 = 0，develop 的 17 项**登记未修**
（都是缺 `import numpy as np` 之类的真违规，但修它们属 develop 侧批次）。

### 9.4 run 输出迁移的连带处置

- 合并后 `run_park5_tscan.sampling_dir()` 指向 `runs/`，而我们的 T736 m3 两条腿的数据
  还留在仓库根 ⇒ 实测 `sampling_dir(736,'paperprop'|'park6')` 由 missing 变 **EXISTS**
  （把 `sampling_ofcp_T736_paperprop` / `sampling_ofcp_T736_park6` 移进 `runs/`；
  两者都被 `.gitignore:5 sampling_*/` 忽略，未跟踪）。
- `move_run_outputs_into_runs.py` 的 dry-run 仍报 **35 个目录待迁**（`vtk_*` 20 个、
  `output_vv_sphere_*` 2 个、裸 `vtk/` 等）。**这 33 个本轮没动**：它们多半是其他会话/
  其他分支的产物，批量搬家会打断正在引用根路径的脚本 ⇒ 登记，等一次专门的 tidy 批次。
  T633/T688 的 sampling 目录在任何地方都不存在（只在 `_tmp/` 下有零散副本）
  ⇒ `run_park5_tscan` 对这两条腿仍会按「未跑」处理，与同步前一致，非回归。

**NEBB 幅值警示（未决，不称缺陷）**：`scripts/experiments/bc_f1_nebb_amplitude_2d.py` 的 NEE/NEBB 两腿通过 `LBM2D/_flow.py:318-336` 分别 dispatch 到不同 kernel；都测得 `u_max=0.028000`、Poiseuille −0.444%，密度漂移分别 `−5.678e−17` / `−5.376e−17` 每步。相同稳态峰值仅说明此工作点幅值一致，不证明实现等价。3D NEBB 是 `u_max=0.01432470`（−49.068%），登记为 F8 可疑项；其剖面/壁应力脚本 `bc_f1_nebb_wall_stress_3d.py` 长时间无有效输出后中止，预算公式尚未单位审计。后续先做短程 3D 剖面夹具（墙格、首流体格速度与抛物拟合），再独立推导/验证壁应力积分。

**F1 对照结论**：`scripts/experiments/bc_f1_wall_branch_control.py`（`_tmp/bc_f1_control3.log`，AB/BGK/f64，同一 3D 工作点，8000 步）测得 NEE-wall 漂移 `+3.595e−06/step`、NEBB-wall `+1.650e−09/step`（下降 **2178×**，NEBB ρ 在 step 2000 后约 1.00020214）；全周期腿 `+6.288e−05/step`，无墙无动量汇，按设计加速，不能作干净控制。它支持 F1 墙分支归因，但只判漂移，不能判 NEBB 幅值正确。


`_dead_call_probe_tmp.py`（孤儿调用扫描的种回脚手架）、
`tests/misc/_precchk/chk_f32.py`（f32 编译探针，无物理）、`_tmp/_sync_check_paths.py`
（临时校验脚本）—— 都是本分支前几轮留下的根级/测试目录垃圾，已删。
`git stash` 条目 `stash@{0}`（wip-bc-audit-and-ax-mrt-）**保留**作为回退点。
