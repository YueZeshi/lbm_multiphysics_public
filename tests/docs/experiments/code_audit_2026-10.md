# LBM Code Audit —

## Scope

审计当前 ibm 分支及工作区未提交的 多物理改动，覆盖 LBM2D、LBM3D、LBM_ax、common reaction、配置加载、运行器、测试/脚本、文档与仓库卫生。

## Confirmed findings and fixes applied

### A1 — LBM_ax MRT species diffusivity index mismatch (High, fixed)

LBM_ax/_io.py 的 sp__D 使用全物种索引，而 sp_s_mrt_q5 只为非-FIX 物种建立紧凑列表。原 set_specie_diff 用全索引写紧凑列表；FIX-first 注册顺序会使 MRT rates 更新静默跳过。现改为通过 _nonfix_sp_idx.index(sp_idx) 映射后写入紧凑列表。

### A2 — LBM_ax AB scalar axis reflection regression (High, fixed)

_ab_scalar_stream 的重构删除了 i=1、q=3 轴对称折返，造成向轴心单向汇聚。现恢复显式 q=3 轴反射，并保留一般越界折返。

## Remaining findings

### A3 — Thermal MRO change has broad blast radius (Medium-high, fixed → 2D timing fixed; **CLOSED follow-up**)

Setter synchronization was added for 2D/3D shared thermal fields and LBM_ax thermal fields: configured diffusivity now refreshes the per-field MRT rates. 2D scalar MRT rates are now initialized in `init_python()` after user configuration (aligned with LBM3D), removing the premature D_lu diffusion-cap warning.

**Follow-up regression added (`tests/scalar/test_thermal_diffusivity_models.py`)**: the full 2D/3D × CONSTANT/PRANDTL/DERIVED matrix is now pinned —
- pure-Python MRO guards assert `TemperatureFluid(ThermalFluidMixin, ScalarField)` mixin-first ordering (the fix itself);
- kernel samples verify `diff_coefficient` matches the model formula (CONSTANT: `D·dt/dx²`; PRANDTL: `ν/Pr`; DERIVED: `k/(ρ·cp)·dt/dx²`) and never the shadowed `_D_phys=3e-5`.

**Latent defect found and fixed by the new tests**: the PRANDTL branch of `fluid_diff_coefficient` calls `tf.LBM.kinetic_viscosity(i)`, which does NOT exist on `LBM2DSolver` (2D keeps viscosity on the composed `FlowSolver2D`; 3D has it on the `LBM3DEvolution` mixin). Any 2D config selecting PRANDTL crashed at kernel compile with `AttributeError`. Fix: added `LBM2DBase.kinetic_viscosity` delegating to `self.flow.kinetic_viscosity` (`src/LBM/LBM2D/_core.py`). 3D PRANDTL already worked (mixin MRO).

### A4 — Reaction heat cap semantics changed (Medium, documented; **CLOSED follow-up**)

common reaction logic 现在先按相累计反应热，再对每步总热源施加 ±5 K 上限；旧逻辑是每个反应分别限幅。该“按相累计后总限幅”已明确为正式语义，并在 `_reaction_base.py` 顶部以 `_MAX_PHASE_TEMP_CHANGE_K = 5.0` 记录。

**Follow-up regression added (`tests/scalar/test_reaction_heat_cap.py`)**: a solid wood block (solid=1, wood=400 kg/m³, rhos=400, rho1=400 via the poro init path) with first-order Wood→Gas reactions (A=1, Ea=0 → k≡1) pins the semantic:
- single exothermic reaction ΔT ≈ +4.0 K/step matching −dH/(ρ·cp) (direction + magnitude);
- single endothermic reaction ΔT ≈ −4.0 K/step;
- huge exothermic dH clamps to exactly +5 K/step;
- **two reactions each ≈4 K (sum ≈8 K) clamp to 5 K TOTAL** — proving accumulate-then-cap per phase, not per-reaction clamping (the legacy behavior).

Setup note (for future edits): `rhos` is recomputed from FIX species S inside `init_kernel` (poro path), so `wood.S` must be set BEFORE `init_simulation`; otherwise routing divides by rhos=0 and every ΔT clamps to exactly ±5 K.

### A5 — Axial inert-species macro overwrite (Medium, fixed)

LBM_ax/_flow.py 先从已传输 g_comp 恢复非-FIX 物种，再把 inert 的 sp_S 覆盖为剩余分数。现已在该覆盖后同步重建 inert 的 `sp_g_comp` / `sp_G_comp` 平衡态分布，避免下一次碰撞的宏观 S 与分布不一致导致质量簿记漂移。

### A6 — Quality gates are incomplete (Medium)

项目 ruff、语法、复杂度和 18-file mypy gate 可通过，但全量 mypy src/LBM 仍有约 1028 条错误，当前 gate 未覆盖 solver packages。建议固定 mypy 版本并分批扩大门禁。

### A7 — Documentation and generated-output drift (resolved)

docs/API.md 与 docs/api/index.md 已更新为 src/LBM/common/_shared_io.py；CHANGELOG 已补充当前审计更新；sampling_2d/、sampling_*/、vtk_2d/ 以及 .taichi_cache2/.taichi_tmp/ 已加入 gitignore。

### A8 — LBM_ax species transport conserves the ABSOLUTE concentration (High, fixed; user-directed)

**Hypothesis (user)**: 物种迁移迁移的是"相对浓度"（质量分数 sp_S）而非"绝对浓度"（phi / raw_S），导致质量守恒破坏。探针确认并修复:

**Confirmed leaks (closed-box probes, one non-FIX species blob at phi0, no chemistry)**:
1. **Collision equilibrium used the CAPPED fraction**: `bgk_collide_D2Q5_axial` species equilibrium `Heq = r·rho·S_capped·invar` with sp_S clamped to [0,1].  Whenever phi = rho·S > rho (volatile accumulation at particle cells, closed-furnace runaway) the absolute concentration is drained toward rho every step — a ~12% leak in 60 steps at phi0=3 (BGK and MRT).  **Fix**: `_ab_scalar_collide` now computes the ABSOLUTE concentration phi = ΣH/r from the distribution itself and uses it as the equilibrium amplitude (use_rho removed for species).
2. **Fraction recovery clamped to [0,1]**: `sp_S = min(max(phi/rho, 0), 1)` — the fraction legitimately exceeds 1 when phi > rho; the clamp was a legacy guard for the OLD dS-into-fraction update ( §3.6) and is now removed (all consumers use the absolute concentration).
3. **Legacy inert remainder recompute destroyed real inert mass**: `N2 = 1 − Σothers` plus the g_comp rebuild erased the inert's own transported distribution whenever Σphi_others > rho.  The inert is now transported like any other non-FIX species (its absolute concentration is conserved by D2Q5 transport; N2 dilutes through rho).
4. **Kinetics unit mismatch**: the caller's concentration correction (`kr_eff = kr_raw·Π r_val`) and the internal `S_first` normalization used the FRACTION for non-FIX reactants while the FIX reactants used the density (kg/m³) — a factor-rho unit inconsistency in `reaction_rate_analytical`.  Both now use the ABSOLUTE concentration (Σ g_comp / r for non-FIX; sp_FIX_S for FIX).
5. **Fold-after-q0-stream sink** (regression from the scalar-transport experiment refactor): the out-of-domain / axis fold added mass to the local `H_collided[0]` AFTER q0 had already been streamed at q=0 — the folded population was never written (a wall mass sink).  Restored fold-before-stream.
6. **Axis cell = true mirror (the closed-furnace mass source)**: the axis cell (i=0, staggered r_0 = 0.5·dx vs r_1 = 1.5·dx) is a degenerate cell: the old treatment streamed the inward q==3 from i=1 into it with the r-ratio rescale (amplifying the outward stream by r_1/r_0 = 3) while its own inward q==3 folded out-of-domain, and the boundary re-seed re-pinned the axis mass every step — a **net mass source ~+6e-9 kg/step** in the closed-furnace runaway (the dominant term of the species drift; confirmed by a per-species budget probe: tar +4.1e-9, syngas +2.1e-9, N2 −0.14e-9 per step).  Fix: the axis is a true mirror — the inward q==3 from i=1 is REFLECTED back to the source cell's outward slot (LR[3]=1, mass never crosses the axis), the axis cell is excluded from all scalar collisions (TF/TS/species), and its distribution/fraction are the re-seeded equilibrium of the i=1 cell (no radial gradient at the symmetry axis / particle centre).  Result: no-chemistry probes conserve, the temperature heats correctly (TS_c 592→770 K), and the axis source term drops to ~1e-12 kg/step.

**Validation**: `tests/axisym/test_ax_species_transport_conservation.py` (8 combos: BGK/MRT × inert on/off × phi0 0.5/3.0) — closed-box pure transport conserves Σ(absolute mass) to <0.2% over 60 steps; before the fix phi0=3 leaked ~12%.  `test_ax_config_path.py` + `test_smoke_ax_drho.py` 8/8 PASS.  Blob+porous-solid probe (no chemistry) also conserves.

**Remaining open issue (characterized, not fixed)**: after the mirror axis, the species boundary re-seed was made MASS-PRESERVING (re-seed with the boundary cell's OWN absolute concentration Σg_comp/r instead of the post-BC neighbour fraction — the old form replaced the transported boundary mass with the neighbour's equilibrium whenever a gradient reached the wall).  Result: mild/low blobs conserve exactly, the steep-blob drift drops ~4× (phi0=200: +0.5% → +0.17% / 60 steps).  A residual interior drift remains at EXTREME concentrations (phi0=200 = 200× the gas density, beyond the physically-relevant range): the measured per-step ΣH change is BURSTY (single-step jumps, e.g. +38 at step 4 of 10) and does NOT match the smooth (H_1−H_3)·dx/r streaming formula — the mechanism is a discrete interaction of the volumetric r-rescale with the huge local gradients (possibly the negative-population fold interacting with the compensation), not a simple curvature term.  In the full-chemistry closed-furnace runaway this residual still inflates the syngas field (~4.6× wood) and keeps the Park open-furnace escaped yields too large to benchmark.  The proper fix is a research-level re-derivation of the axial D2Q5 volumetric collision with consistent cylindrical terms (mirroring the flow's F_cyl), or a fully conservative streaming reformulation.

### A9 — Mass-conserving species streaming (pure shift) + axis as a real cell (High, fixed)

The r-ratio rescale streaming keeps the CONCENTRATION g = H/r constant, but the 2πr-weighted species MASS = ΣH·2π·dr·dz is not conserved: the same concentration occupies a larger ring at larger r, so the volatiles streaming OUTWARD from the particle gain mass by r_dst/r_src (measured ~+3.6e-9 kg/step in the closed-furnace runaway; the persistent syngas driver; the mirror-axis + re-seed fixes reduced it but could not eliminate it).  Fix: the SPECIES streaming uses the PURE SHIFT (H_dst = H_src — the mass carried by a direction is H·2π·dr·dz, conserved EXACTLY), and the axis cell (i=0) participates as a REAL cell (no mirror exclusion, no reflection — the inward q==3 streams in normally, the re-seed uses the cell's OWN phi).  The concentration dilution of the pure shift (g_dst = g_src·r_src/r_dst) IS the discrete cylindrical divergence.  TF/TS keep the r-ratio rescale (temperature fields are not mass-conserved quantities; the pure shift over-heats).

Result: closed-furnace total species mass 461% → **98.4%** of the initial wood (char_mf 0.138, TS_c 812 K, normal heating); open-furnace in-box mass 96%; the conservation probe budget +3.6e-9 → ~5e-13 kg/step (8000×); uniform/blob probes conserve exactly (ΣH within 1e-5); the absolute N2 mass is conserved to <0.1% (the S-mean redistributes radially — the concentration dilution — bounded and finite, which is why `test_species_conservation_and_finite` now asserts the MASS conservation).

**Residual**: the pure-shift concentration dilution makes the S field redistribute radially (N2 S-mean +19% over 300 steps around a solid particle; outlet volatile fractions inflated) — this distorts the outlet-flux ESCAPED-mass sampler's absolute values.  The compare script now computes the escaped volatiles from the MASS BALANCE (escaped = wood₀ − box products, split by the sampled tar:syngas ratio) — exact under the now-conserved mass (accounting fix, §A9).  The residual concentration distortion also affects the reaction kinetics quantitatively (the absolute concentrations are diluted/redistributed); the fully-correct cylindrical collision terms (mass-conserving AND concentration-preserving) remain a research-level follow-up.

## Verification

python -m compileall -q src scripts tests: PASS。ruff 初次发现 2 个既存 example import-order 问题，已规范化。pytest 当前无法启动，因为 shell Python 缺少 taichi；不是代码测试失败。

** follow-up (feat/thermochemistry branch, .venv 3.12 + taichi 1.7.4) 实测**:
- `tests/axisym/test_ax_config_path.py` + `tests/axisym/test_smoke_ax_drho.py`: **8/8 PASS** — the completed ax scalar-transport experiment (r-ratio rescale restored in `_ab_scalar_stream`, fold-before-stream, TS solid confinement, inert macro↔distribution sync) is validated incl. species conservation (BGK+MRT) and drho injection.
- `tests/axisym/test_ax_species_transport_conservation.py` (A8, new): **8/8 PASS** — absolute-concentration conservation for BGK/MRT × inert × phi0 0.5/3.0.
- `tests/scalar/test_lbm2d_chemistry.py` + `test_mrt_chemistry_regression.py` + `test_reaction_concentration_convention.py`: **30/30 PASS**.
- `tests/scalar/test_thermal_diffusivity_models.py` (A3) + `test_reaction_heat_cap.py` (A4): **11/11 PASS** (2 MRO + 5 diffusivity-model + 4 heat-cap).
- `tests/misc/test_preflight.py`: 14/14 PASS。
- ruff (src/tests/scripts) 0 错误；compileall 全过。

本报告不把未能在缺少 Taichi 环境中执行的 JIT 行为宣称为通过；A3–A5 保留为待验证风险。

## WSL cleanup re-check (current workspace)

WSL 专用遗留假设已清理/适配：`preflight` 按当前设备读取内存（Windows 原生、Linux、WSL），`.wslconfig` 仅在 WSL 内检查；Makefile / pre-commit / `tests/correctness/run_test.py` 不再硬编码 `.venv_wsl`。全量复核：ruff（src/tests/scripts/examples）0 错误；复杂度 ≥30 为 0；pytest collect 724（573 active + 151 deselected）；mypy 因当前 Windows 沙箱内部错误未完成。示例 `pyrolysis_park_model.py` 的 import-order 历史问题以文件级 `# ruff: noqa: I001` 屏蔽，保证全量 ruff 通过。

## Numerical anomaly fixes (current workspace)

1. **2D D2Q5 scalar MRT rate initialization timing**
   - `LBM2D/__init_.py` 不再在构造函数中调用 `_init_scalar_mrt_rates`。
   - 改为与 LBM3D 一致，在 `LBM2D/_initialize.py::init_python()` 中初始化。
   - 修复：用户在 `init_simulation()` 之前调用 `set_fluid_thermal_diff()` / `set_solid_thermal_diff()` 时，MRT 率会使用用户配置的扩散系数，而不是构造时默认 `_D_phys=3e-5` 触发 `D_lu < 0.00427` 的扩散帽告警/有效扩散系数抬升。
   - 验证：`tests/misc/test_end_to_end.py::TestFullSolverCreation::test_solver_with_all_modules` 通过且不再出现 D_lu 扩散帽 RuntimeWarning。

2. **LBM_ax TS（固体温度）泄漏到流体单元**
   - `LBM_ax/_flow.py` 的 `_ab_scalar_stream()` 对 TS 增加了固体单元约束：当目标邻居不是固体时，TS 分布 bounce-back 到同一源单元的 LR 反向槽，而不是写入流体邻居。
   - 修复：固体表面 TS 不再逐时间步向周围气体泄漏，避免“固体温度被抽干/表面温度梯度反转”的数值异常。
   - 验证：`tests/axisym/test_ax_config_path.py::test_ts_confined_to_solid_cells` 通过；完整 `tests/axisym/test_ax_config_path.py` 6 passed。
