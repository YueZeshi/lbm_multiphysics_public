# Changelog

All notable changes to the LBM multi-physics simulation framework.

## [Unreleased]

### feat(psc)

- **feat(2d, psc)**: new immersive-solid coupling `basic.psc` (PSC / immersed moving boundary, Noble–Torczynski) as an alternative to IBM. First slice covers 2D BGK on AB/AA/ET: per-cell analytic solid fraction (disc–cell overlap integrated in closed form, f64 internals), blended collision, momentum-exchange force and torque, and Newton body dynamics. IBM and PSC are mutually exclusive; MRT/SLBM/3D/ax are staged and rejected loudly until implemented. Design: `docs/design/psc-moving-boundary.md`. Gates: `tests/flow/test_psc_cutcell_2d.py`, `tests/flow/test_psc_2d_bgk.py`.

### feat(ax)

- **fix(ax)**: AA now consumes the chemistry gas source with the SAME book as AB (`pyro_lattice_increment` unit conversion, pressure-arm factor, `pressureSourceMomentum` weight) and on BOTH phases, so a `drho` written after a phase-B step is no longer overwritten before it can be injected. Two measured defects were fixed on the way: a `@ti.func` helper mutated its by-value vector argument (drho consumed, flow mass unchanged), and the phase-A-only consumption lost half the source. Gate: `test_aa_injects_the_same_lattice_mass_as_ab`.
- **feat(ax, conservation)**: `basic.pyroMassSource` is REMOVED (any value now raises; 993 shipped/benchmark/test YAMLs were edited to drop the line). Old behavior: the strict ax flow could be pinned to never consume the chemistry gas source `drho` (the pre-A19 dead store, so 100 % of the produced gas stayed out of the pellet's continuity), and the ON arm was the only other choice. New behavior: every flow path consumes it unconditionally; the key is a removed key, and `set_pyro_mass_source` is a tombstone that raises. Reason: conservation is not optional, and a one-choice selector is a label, not a switch (user ruling, R16/R40). Cells that pinned OFF to reproduce archived digits are no longer bit-reproducible. Retirement: none, the switch cannot come back.
### fix(2d, R85 behavior change)
- **fix(2d)**: the 2D concentration form now carries every species on its own book instead of forcing a partition onto the inert. **Old behavior**: each active species was clamped to `S = max(0, sum(g)/rho)` and the inert was rewritten every step as `(rho - sum(active phi))/rho` while its populations were never collided or streamed; the concentration form also read no corruption flags, so a diverging run displayed as "everything is N2". `init_g_from_S` seeded species with `sum(g)=S` while transport recovered `S=sum(g)/rho`. **New behavior**: every non-FIX species (inert included) is collided, streamed and boundary-treated in the concentration form, the clamp and the remainder recompute are gone, and the diffusive fluxes are closed with the correction velocity `u_c = sum_j D_j grad(Y_j)` (`sum_j D_j grad(C_j)/rho` in the concentration form) added to the equilibrium velocity; the whole stencil is compiled out when every species shares one constant diffusivity. `init_g_from_S` uses each field's own `geq5`. **Why**: summing the species equations returns the mixture continuity only when `sum_i J_i = 0`; Fick's law does not satisfy that with unequal diffusivities, so the inert remainder was absorbing the flux imbalance (audit F4), not representing a dependent species. **Measured** (CPU, 3 species, 200 steps): mixture `max|sum(Y)-1|` at D ratio 20 fell `7.57e-2 -> 2.58e-3`, at D ratio 100 on N=64 `1.11e-1 -> 1.70e-2`; all stability-sweep cases stayed finite with worst species mass drift `3.1e-7`; a negative-population state now reads `A=-0.05, N2 untouched` instead of `A=0, N2=1.05` with no error. **Retirement condition**: no opt-out; any replacement must keep `sum_i J_i = 0` and the mixture diagnostic, and a default flip back would need a new derivation plus the cross-form gate. Gates `tests/scalar/test_lbm2d_concentration_independent_species.py` (8 legs) and `test_ab_bgk_mass_fraction.py::test_constant_density_concentration_and_mass_fraction_agree`; probes under `scripts/experiments/2d_*_probe.py`.

### refactor(2d,3d,ax, R85 behavior change)
- **refactor(3d,ax,config,R85 behavior change)**: the solver-side `solid_conduction_face_flux` flag and `set_solid_conduction_face_flux()` are removed; conservative face-flux solid conduction is now **unconditional** for AB thermal in 3D and ax (AGENTS L23). **Old behavior**: it was opt-in via `thermalPropertiesSolid.solidConduction: faceFlux` (or the Python setter); without it the D3Q7/D2Q5 temperature form kept relaxing each cell with its own `D_i = k_i/(cp*rhos)_i`, so a 10x capacity step manufactured/destroyed `sum(cp*rhos*T)` with zero sources (audit 5.45). **New behavior**: every AB thermal 3D/ax step owns its solid temperature through the stored-face-flux adapter; `solidConduction: faceFlux` stays accepted only as a compatibility no-op that carries the optional `solidConductionFloorFactor` (default `3e-3`, still applied), while `solidConduction: temperature` raises `ValueError(... "was removed")` and the setter is a "was removed" tombstone. Non-thermal/2D still fail loudly at the config loader (R16/R86). **Why**: the per-cell diffusivity form lets heat flow uphill at equal temperature, and keeping a second silent arm let archived bad readings be reproduced; L23's face-flux + capacity-floor path is now the only solid conduction driver. **Retirement condition**: no flag and no reintroduced temperature-form arm — restoring it would need a fresh conservation proof plus capacity-step gates on 3D/ax; once 2D gains the same operator the compatibility key can be dropped entirely. Legacy assert-raise legs were flipped to config-level rejection and the stale scope census polarity was flipped (R86), not deleted. Docs `docs/config/thermal.md` §5.2.
- **refactor(force)**: the physically wrong `set_guo_velocity_shift(False)` escape hatch is removed. **Old behavior**: 2D/3D could opt out of the Guo half-shift and fall back to the unshifted trapezoid source weight `(1−ω/2)`; under a fully periodic uniform body force the measured slope was `0.23077·g`, i.e. 77 % of the momentum injection was missing (the same signature drove the historical IBM NaN/convention break). **New behavior**: `set_guo_velocity_shift(False)` raises `ValueError("set_guo_velocity_shift(False) was removed")` at every call site; `set_guo_velocity_shift(True)` is a no-op and `s.guo_shift` stays `True`. BGK always shifts `u*=u+F/2` with source weight `(1−ω/2)`; 2D MRT uses source weight `1.0`, 3D MRT uses the moment-space per-mode trapezoid `(1−s_i/2)` (conserved modes keep margin 1), 2D/3D SLBM uses force weight `1.0`, and ax SLBM keeps its `_force_full_weight` opt-in. **Why**: with the shifted-feQ convention the full weight is the only momentum-conserving choice; keeping a second numerically wrong arm let historical bad readings be reproduced and re-labelled as correct. **Retirement condition**: no opt-out and no reintroduced flag — a different weight would need a new derivation of the lattice forcing convention plus fresh Newton's-second-law gates on 2D/3D BGK/MRT/SLBM. Legacy numeric legs were flipped to assert-raise (R86), not deleted; `scripts/experiments/lbm2d_slbm_guo_shift_probe.py` (A/B-only) was removed.

### feat(3d, config)
- **feat(3d)**: `basic.aaWallClosure: nee | nebb` exposes the AA wall-closure selector to config-driven runs. **Old behavior**: `set_aa_wall_closure` existed only as a Python API, so every config ran the default all-19-direction NEE wall reconstruction plus the AA corner equilibrium (NaN near step 700 at omega~1.633 on the 2026-12-09 fixture). **New behavior**: the loader applies the key after boundary conditions are loaded; absent means `nee` (numerically unchanged). `nebb` is the stable opt-in validated in the 2026-12-09 devlog (1200 steps, Poiseuille R²=0.9978, zero wall-density drift). A value on a solver without the selector (2D/ax) raises by name (R16); an unknown value fails both `--check-config` (`_config_validator.py`) and the solver setter. Docs `docs/dev/boundary-condition-system.md` §4.3.

### feat(3d, opt-in)
- **feat(3d)**: new explicit AA wall-closure selector `LBM3DSolver.set_aa_wall_closure("nee" | "nebb")`. **Old behavior**: 3D AA always used the all-19-direction NEE wall reconstruction plus the AA corner equilibrium; at high omega (20x16x12 force-driven box, y walls, BGK, nu=3e-5, omega~1.633) that leg goes NaN near step 700. **New behavior**: the default stays `"nee"` (numerically unchanged); opting into `"nebb"` makes no-slip wall faces use the existing NEBB bounce-back closure and skips the AA corner equilibrium. **Measured** on the same fixture: `"nebb"` is stable for 1200 steps with Poiseuille R²=0.9978 and zero wall-density drift, while `"nee"` still NaNs. Why it works: the AA corner equilibrium was isolated as a second independent instability channel (a stable NEBB-wall AA run NaNs at step 800 only when corners stay on). Opt-in only, no default change; `"nebb"` requires AA streaming and must be set before the first step. Evidence `docs/devlog/2026-12/2026-12-09.md#e-2026-12-09-aa-hybrid-wall-corners`; gate `tests/flow/test_lbm3d_aa_wall_closure.py`.

### perf(2d)
- **perf(2d)**: `step_ab_macro_scalar` ran three full-grid struct-for loops (zero temperature sources, recover T from the streamed populations, then species/temperature closures); Taichi lowers each top-level loop to its own kernel launch. Merged into a single pass with the original per-cell order (zero dS -> recover T -> species macro -> temperature macro). Every closure reads only the cell it visits (exchange, radiation and reactions are cell-local), so the merge is exact: a CPU A/B probe over 13 field groups (flow, TF/TS populations, S, dS, species S/dS) prints identical SHA-256 hashes on both arms. On the GPU (2D 1024x512 thermal+chemistry) the macro-scatter kernel went 0.817 -> 0.427 ms and launches per step 8 -> 6, with whole-step wall time 3.257 -> 2.854 ms (**1.141x**, warm back-to-back). This also brings 2D in line with 3D (`_ab_macro_scalar_dense`) and ax, which already do it in one loop. Fast-lane gates: 3 PASS (2D chemistry, 2D thermal, gas/solid ledger) / 3 slow-only modules not run. Probe `scripts/experiments/ab_macro_scalar_merge_probe.py`.

### perf(2d, DEFAULT CHANGE)
- **perf(2d)**: the 2D AB collide+stream kernel now launches with 1024 threads per block when `LBM_GPU_BLOCK_DIM` is unset. **Old behavior**: every hot kernel used Taichi's auto block size (128 on this GPU) unless the env knob was set. **New behavior**: `src/LBM/util/gpu_block_config.py::auto_block_dim("2d_ab_flow")` returns 1024 for that kernel only; the AB macro kernel stays on auto (it is *slower* at 1024: 0.363 -> 0.413 ms) and every other format keeps auto. **Measured** (RTX 4060 Laptop, 1024x512 D2Q9 AB, 200 steps / 50 warmup / 3 repeats, thermal PASS): whole step 398.94 -> 507.58 MLUPS back-to-back (**1.272x**); per-kernel profile collide+stream 0.832 -> 0.635 ms. **Why**: the flow kernel is latency-bound at 10 resident blocks; 1024 threads raises in-flight work per block. **Guard**: only applied to low-register pure-flow compilations (44 regs measured); thermal/chemistry variants compile at 72 regs and would spill at 1024, so they keep auto. **Retirement / opt-out**: set `LBM_GPU_BLOCK_DIM` to any value including `0` to restore the exact previous behavior. Sweep evidence `tests/docs/experiments/gpu_block_dim_sweep_*_2026-12-07.json`, per-kernel traces `gpu_kernel_profile_2d_ab_blockdim_*_2026-12-07.json`, bitwise gate `lbm2d_block_dim_bitwise_ab` PASS.

### perf(2d,3d, DEFAULT CHANGE)
- **perf(2d,3d)**: the 2D AA/ET main loops and both 3D AB top-level loops now launch with 1024 threads per block when `LBM_GPU_BLOCK_DIM` is unset. **Old behavior**: only the 2D AB collide+stream kernel had a measured default; AA/ET and 3D AB used Taichi's auto block size. **New behavior**: `auto_block_dim` also returns 1024 for `2d_aa_main`, `2d_et_main`, `3d_ab_flow`. **Measured** (RTX 4060 Laptop, CUDA, Taichi 1.7.4, pure flow, 200/50/3, thermal PASS, same tree, unset vs explicit `0`): 2D AA 538.72 -> 613.45 MLUPS (**1.139x**, main kernel 2.346 -> 1.718 ms), 2D ET 445.61 -> 495.19 (**1.111x**, 0.796 -> 0.638 ms), 3D AB 128x64x64 75.62 -> 92.94 (**1.229x**, loops 3.654 -> 2.796 and 3.081 -> 2.820 ms). **Guard**: only for pure-flow compilations (`not (temperature or chemistry)`) because thermal/chemistry variants carry more registers and would spill at 1024 threads. **Retirement / opt-out**: set `LBM_GPU_BLOCK_DIM` to any value including `0` to restore the exact previous behavior. 2D SLBM, 3D AA, 3D SLBM and ax AB stay on auto (1024 measured 4-50 % slower). Evidence `ab_blockdim_default_*_{old,new}_2026-12-08.json`, `gpu_kernel_profile_*_blockdim_{0,1024}_2026-12-08.json`; bitwise gates `lbm2d_block_dim_bitwise_ab_{ab,aa,et}` and `lbm3d_block_dim_bitwise_ab_ab` PASS.

### perf(3d)
- **perf(3d)**: the 3D AB macro pass accumulated `v` and `rho` directly in the global fields (`self.v[i] += ...` / `self.rho[i] += ...`) inside the unrolled 19-direction loop. Each iteration is a global load+store that LLVM cannot forward across the interleaved `f_next` stores (no noalias proof), so the loop paid 19 extra read-modify-writes per cell. It now accumulates in register locals and writes each field once, matching 2D. **Measured** (RTX 4060 Laptop, 128x64x64 D3Q19 AB, 200/50/3, thermal PASS): copy mode 108.87 -> **161.52 MLUPS (1.484x)**; ping-pong 135.09 -> **191.83 MLUPS**; large grid 256x128x128 83.28 -> **130.39 (1.566x)**. **Not bitwise**: the register chain is reassociable under fast-math, while the memory-dependent chain was not, so sums differ by a few ulp (20-step peak velocity ~7.5e-7 relative, no amplification trend over 200/1000-step runs of the same class) -- the same class as the already-shipped boundary-only `sync_macro_from_f` sweep and the collision/stream fusion. Evidence `3d_ab_macro_local_acc_step_perf_2026-12-08.json`, `3d_ab_macro_local_acc_pingpong_step_perf_2026-12-08.json`, `ab_macro_local_acc_20step.json`.

### perf(3d, opt-in)
- **perf(3d)**: `LBM_AB_PINGPONG=1` now also works in 3D (it was 2D-only). When active, the AB step alternates `f_comp`/`F_comp` and the macro pass no longer copies the streamed buffer back (`do_copy=False`); the NEE boundary kernel edits the canonical buffer (`boundary_condition_nee(f_buf)`), so wall-bounded cases work too. Temperature/chemistry/IBM still pin `f_comp` by name and keep the copy path. **Measured** (RTX 4060 Laptop, 128x64x64 D3Q19 AB, 200/50/3, thermal PASS): fully periodic 108.87 -> **135.09 MLUPS (1.241x)**; NEE wall box 105.84 -> **127.62 MLUPS (1.206x)**. **Bitwise**: periodic pure flow is bitwise-identical (CPU A/B of rho/v/f_comp after 20 steps, same SHA-256). The NEE path is **not** bitwise: after 20 steps peak velocity differs by ~9e-7 relative (a few ulp), the same class as 2D's NEE ping-pong. Exports/checkpoints call `ab_normalize()` first so `f_comp` is canonical. Opt-in only (`LBM_AB_PINGPONG` stays off by default). Evidence `3d_ab_pingpong_step_perf_2026-12-08.json`, `3d_ab_nee_box_step_perf_{copy,pingpong}_2026-12-08.json`.

### perf(ax)
- **perf(ax)**: `sync_scalar_g_at_boundary` scanned the full `nr x nz` grid for the temperature loop and again per species, although every branch writes only on the perimeter (`i in {0, nr-1}` or `j in {0, nz-1}`); the species loop also summed 5 `g_comp` values into `phi_own` for interior cells that can never use it. Both loops now `continue` on interior cells before reading `r_field` / `phi_own`. **Exact** (same per-cell work, fewer cells): a tree-to-tree CPU A/B against `a30ffd1f1` over the `thermal only` and `openz+chem burning` legs is **bitwise identical** for every dumped array (`ax_bitwise_ab.py --compare`, max|delta| = 0). Wall clock not measured (thermal ax has no step-perf probe); the saved work is `5 reads x n_species x (nr*nz - perimeter)` per step.

### perf(3d)
- **perf(3d)**: 3D AB no longer round-trips every post-collision population through `f_comp`. The collision hands its result to the streaming helper in a register (`_ab_stream_fluid_pop(..., f_pop)`), removing one 19-component store + reload per cell per step. Nothing reads `f_comp` in that window (AB boundary kernels operate on `F_comp`; the macro pass copies `F->f` afterwards), and `rho[i] += drho` keeps its old position before the streaming loop because the species collision reads `rho[i]`. **Not bitwise**: step 1 is identical; from step 2 a ~1 ulp difference appears in a few components (LLVM fp-contraction differs when the value is not stored; an explicit cast to the field dtype does not remove it); over 1000 CPU steps every field's sum differs by at most ~1 ulp and peak velocity by ~4 ulp, with no amplification trend. Same class as the already-shipped boundary-only `sync_macro_from_f` sweep, which is documented as "not bit-identical ... <= 1 ulp". **Measured** (RTX 4060 Laptop, CUDA, 128x64x64 D3Q19 AB, 200/50/3, thermal PASS): 92.94 -> 108.87 and 108.76 MLUPS on two independent runs (**1.171x / 1.170x**). Evidence `3d_ab_fused_stream_step_perf{,_repro}_2026-12-08.json`; per-field bitwise probe `ab_fused_stream_bitwise_{1,2,5,20,200,1000}step_2026-12-08.json` (`scripts/experiments/ab_fused_stream_bitwise.py`). No opt-out flag: revert the three touched helpers to restore the old path.

### bench(gpu)
- **bench(gpu)**: honest bandwidth probe for the 2D AB data path (`scripts/bench/ab_stream_bandwidth_probe.py`) with ping-pong buffers so a read-only source cannot sit in L2 and inflate the reading. At 4096x1024 (working set far beyond L2): copy1 273.8, copy9 216.6, macro 187.1, push 180.7, push+masks 166.5, two-pass 167.9, ping-pong 189.5 GB/s. So this access pattern's practical ceiling is ~180-190 GB/s, and the solver's 79.5 GB/s (204 B census) is ~42% of *that*, not just 37% of copy. Evidence `ab_stream_bw_probe_large_2026-12-07.json`, guide §4.13. Zero kernel change.
- **bench(gpu, negative)**: the AB push kernel's `if wall: stream else: bounce` **store pair** costs 0.33 ms/step at 1024x512 (0.794 -> 0.433 when replaced by a single store). Every exact-preserving restructuring was measured and rejected: per-cell clean branch 0.581 (codegen luck, not reproducible), `fq` buffer + two store loops 0.593 (56 regs), `@ti.func` shared arithmetic with two loops 0.841 (87 regs), predicated stream + rare bounce loop 0.884. All of them add ~20 registers and drop occupancy from 12 to 5-9 blocks/SM. The only fast form pollutes wall-cell populations, which are not proven unread. Guide §4.4. Zero kernel change.

### test(merge)
- **test(merge)**: merged origin/develop (15 commits: fixed-grid AMR additions, runner AST batching, AGENTS R94) into local tree with zero conflicts; proved **no numerical change** three ways — (1) `src/LBM` diff across merge is 7 NEW AMR files only, no existing kernel touched; (2) 16 durable bitwise/numeric gates re-run on merged tree (10 PASS, 1 slow-only no-tests, 0 FAIL) plus full R81 merge gate set; (3) tree-to-tree field-hash A/B (`merge_numeric_bitwise_ab.py`, merge-base `0809686eb` vs merged `605261ebd`, six 2D/3D/ax cases) = `BITWISE_IDENTICAL`, hashes still equal the original 2026-12-05 recorded values. Evidence + 3-leg teeth gate. No kernel change.

### bench(gpu)
- **bench(ax)**: pure-flow pyro-no-op launch removal measured and rejected — bit-identical on all six fields, but 1.111x real speedup is smaller than the 1.155x identical-tree control bias, so NO resolvable wall-clock gain; confirms a single launch removal cannot clear this host-bound ax path's noise floor. Evidence + teeth gate added, no kernel change.

- **bench(3d)**: source-grounded compute-side lower bound for 3D AB `ab3d_flop_census.py` — 838 FLOP/cell (BGK collide 819 + macro 19, 19 directions; was a hand estimate that said "3D lower"), = 64.87 GFLOP/s = 0.98% of measured FMA peak at the on-site 77.41 MLUPS, i.e. 3D is even more memory-bound than 2D (1.99%). Erratum pointer on the dated bandwidth report; 4-leg teeth gate + evidence. Zero kernel change, no new timing.
- `ab_register_occupancy.py`: read the 2D AB compiler register count (44/48 regs, 0 shared) from a persisted kernel-profile trace; verdict `REGS_NOT_LIMITER`, closing the register half of the memory-traffic question with a measured value instead of a guess. Gate + evidence added. No kernel or timing change.


- **bench(gpu)**: three-format cumulative speedups are now complete. Added ax AB baseline(288dc502d)->HEAD = **1.2176x** (66.42->80.87 MLUPS, 512x128, identity-tree control 0.9490x/5.1% noise, RESOLVED) alongside 2D 1.2429x and 3D 1.1169x in the readout. The readout's global noise floor is now the max across all control arms (ax 5.1% dominates) so a host-bound format's noise cannot be hidden; verdict files recompute per-item significance against each item's own control. Evidence + 5-leg ax verdict gate + 2 readout legs, all green. Zero kernel change.
- **bench(gpu)**: re-bound the headline 2D cumulative A/B to current HEAD with a same-harness identity-tree control: baseline(288dc502d)->HEAD(f7056fd44) = 1.2306x (314.54->387.06 MLUPS, GPU_ONSITE_EVIDENCE), control = 1.0010x (0.1% noise), significance RESOLVED. Old 1.2707x was bound to stale ref 64ed82cd9; 2D kernels bit-identical since (only ax-only file changed), so this is an evidence refresh, not a new kernel change. Fresh real/control/verdict JSONs + a 5-leg teeth gate. Zero kernel change.
- **bench(gpu)**: the consolidated readout now separates measurement validity from effect size. `TRUSTED` still means all harness dials passed, but every trusted item additionally carries `significance` (RESOLVED / WITHIN_NOISE / NO_CONTROL) against the identity-tree control's noise floor (k=1.5, from `ax_loopmerge_wallclock_decisive`). The 2026-12-07 report reads `overall=ALL_TRUSTED`, `overall_significance=MIXED`: ax swap-fold 1.138x, cumulative 2D 1.231x, cumulative 3D 1.117x are RESOLVED; NEE+sync merge 0.991x and SLBM u-fold 1.012x are WITHIN_NOISE (valid ~1% launch-fold measurements, not creditable speedups). 4 new gate legs with teeth; guide §4.12. Zero kernel change, no new reading. The readout's cumulative item was subsequently repointed to the fresh HEAD-bound evidence above (ARMS_DISTINGUABLE re-validated); path update, not a trust relaxation.
- **bench(ax, negative)**: decisive free-host wall-clock A/B closes the loop-merge candidate — real speedup 0.9958 vs identical-tree control 0.9718; significance UNRESOLVED (effect 0.0042 << required 0.0423), verdict `NO_RESOLVABLE_WALLCLOCK_GAIN`. The 3→1 launch drop is a kernel-profile fact but yields no resolvable wall-clock speed even on an idle host; do NOT land the opt-in flag. Evidence + 5-leg teeth gate (cherry-picking run1's 1.067x is rejected). Zero kernel change.
- **bench(method)**: reusable wall-clock A/B significance primitive `scripts/experiments/ab_significance.py::assess()` — a speedup is RESOLVED only when every real run sits on one side of 1.0 and the smallest effect clears k=1.5× an identity-tree control's noise band. All harness dials watch the GPU but none watches host-CPU contention, which corrupts host-bound ratios; the control leg closes that gap. Wired into the loop-merge evidence (verdict UNRESOLVED, noise 0.0741, required effect 0.11115); guide §4.12; 6-leg teeth gate. Zero kernel change, no speedup claim.
- **bench(ax)**: measured the loop-merge wall-clock A/B and declared it INCONCLUSIVE (noise-floor control) — two runs gave 1.067x / 1.006x while an identical-tree control gave 0.926x (7.4% swing, zero code change). ax is host-bound (~0.727 ms of ~0.915 ms), so the slow-lane CPU load swamps the ratio. `INCONCLUSIVE_HOST_CONTENTION`; gate with teeth blocks promoting run1 to a speedup claim. NO speedup claim, loop-merge still not landed. Zero kernel change.
- **test(ax)**: close the R70 active-leg gap in the loop-merge bitwise evidence — the original pure-flow A/B had `solid=0`, so the main-loop `continue` never fired; a new three-arm check (`ax_loopmerge_solid_wall_ab.py`, solid cell at wall row `i_w=15,j=8`) proves before==merge on all six fields (fold preserves end-of-step state) while before!=nowall on five fields (wall closure demonstrably live, maxdiff 3.07e-3). `SOLID_WALL_SAFE`; gate with teeth, 11 passed with the pure-flow gate. Still feasibility-only, not landed (GPU wall-clock needs a free CPU). Zero kernel change.
- **bench(ax)**: prove the `ab_step_fluid` two-struct-for -> one-loop merge is feasible but do NOT land it (feasibility evidence only): CPU six-field bitwise A/B (`ax_loopmerge_bitwise_ab.py`, `git archive` before/after, swap-fold isolated) is bit-identical, and an instrumented CUDA kernel profile shows launch count 3 -> 1 (total 9 -> 7, registers 69 -> 78). Not a speedup: kernel-sum is instrumented and wall-clock MLUPS was not sampled while the slow lane held the CPU (R59/R92). Needs an opt-in flag + clean wall-clock A/B + R85 decision before any default change. Five-leg evidence gate with teeth. Zero kernel change.
- **perf(ax, DEFAULT ON — R85 behavior change)**: `LBM_AX_SWAP_FOLD` now defaults ON. Old behavior: pure-flow ax AB ran `ab_macro_from_G` then a standalone `swap_flow_and_scalar_G` that copied `G_buffer -> G_comp` (two full-grid passes). New behavior: that copy is folded into `ab_macro_from_G` and the standalone swap is skipped in pure flow, saving one full-grid launch — measured **1.138x** on 512x128 CUDA (`ax_swap_fold_gpu_ab_2d_512x128_clean_2026-12-07.json`, GPU_ONSITE_EVIDENCE). Rationale: the fold is population-bitwise-identical, the f64 rho/v readout shifts <=1 ulp via fp-contraction and was verified not to amplify over 600 steps (R34 closed), and it is the only launch/copy fold with a clear positive GPU result. Retirement / opt-out: set `LBM_AX_SWAP_FOLD=0` to restore the exact pre-change two-kernel path. Thermal/chemical ax cases are unaffected (the scalar swap still runs). The GPU A/B baseline arm now sets the flag to `0` explicitly (default ON would otherwise fold both arms); the wiring gate's default leg was flipped (R86) and both gates are mutation-proven.
- **bench(taichi)**: probe proves each top-level struct-for is its own launch on CPU+CUDA (2 loops=2, 1 fused=1) -- so the ax swap-fold's <=1 ulp readout diff is intrinsic (a second-loop codegen-neutral fold cannot save a launch); verdict NO_CODEGEN_NEUTRAL_FOLD, gate with teeth. Fold was opt-in at this point (R85; later flipped to DEFAULT ON — see entry above); zero kernel change.
- **test(bench)**: long-run wall-bounded 600-step ax swap-fold A/B closes the R34 question -- population bit-identical at every checkpoint, rho/v readout <=1-2 ulp with no growth (collision recomputes rho/u from population, so the readout is off the dynamics path in pure flow). Checkpoint probe + judge() gate with teeth + mutation check. Evidence only: the 1.138x fold was opt-in at this point (since superseded by the DEFAULT ON entry above; flipping the default shifts an observable readout by 1 ulp, an R85 behavior change). Zero kernel change.
- **bench(3d)**: first clean 3D cumulative baseline(288dc502d)->HEAD reading 1.117x (64^3 AB periodic, 200/50/3, seed gradient; both arms foreign=[], thermal PASS); path-difference validator extended to format-aware 3D (LBM3D step/clock functions), trust readout now 5 items ALL_TRUSTED incl 3D cumulative. Zero kernel change.
- **bench(gpu)**: clean GPU_ONSITE_EVIDENCE cumulative baseline(288dc502d)->HEAD reading 1.2707x (1024x512 AB periodic, 200/50/3, seed gradient; both arms foreign=[], thermal PASS) after the harness teardown/persistence fixes; trust readout repointed to the four clean 2026-12-07 A/B files => ALL_TRUSTED (nee 0.99x, slbm 1.01x, ax 1.14x, cumulative 1.27x; path update, not a trust relaxation). Zero kernel change.
- **test(gpu)**: A/B harness now records the foreign PID's command line at latch time (`pid_cmdline` + `GpuWatch.foreign_cmdlines` in `merge_gpu_ab.py`), so a `CONTENDED_OR_INVALID` verdict names the process instead of just a PID that may already be gone (R59/R87). Two new gate legs + `run_arm` 4-tuple; mutation red/restore green. Zero kernel change, no performance claim.
- **fix(gpu-ab)**: repair two harness self-false-positives that invalidated every queued A/B — GpuWatch now excludes the whole uv-shim child process tree (nvidia-smi reports the CUDA child PID, not Popen.pid), and the post-arm idle check retries through brief CUDA teardown; wall-compatible liveness seed stops NEE no-slip arms diverging to NaN. First clean readings on an idle GPU: NEE+sync merge 0.991× and SLBM u-fold 1.012× (both `GPU_ONSITE_EVIDENCE`, ~1 % — launch folds are neutral, kept for kernel-count/bitwise-equivalence, not speed). The same teardown-race fix was applied to the ax A/B harness, yielding the first clean ax swap-fold reading: 1.138× (71.38→81.22 MLUPS, ax AB 512×128, `GPU_ONSITE_EVIDENCE`, opt-in default-off, population bitwise-identical). AoS-vs-SoA CUDA prototype judged the register-reuse direction negative: the shipped SoA layout is ~1.5× faster than AoS `Vector(9)` (two runs, `PROTOTYPE_LAYOUT_NOT_A_SOLVER_READING`). 19 new gate legs, all green; zero kernel changes.
- **test(gates)**: 常驻门集合扩到 34（新增算力侧 AST 普查门）并在 HEAD `e130074d0` 一次性串行复验 34/34 PASS；核验排队 A/B 的 before-ref 隔离性仍成立。
- **bench(gpu)**: 把带宽报告算力侧的「~250 FLOP/格」手估换成源码下界普查 `ab_flop_census.py`（BGK 340 / MRT 217 FLOP/格，dot=5、static 循环展开、互斥臂取下界），取 389.92 MLUPS 得 132.6 GFLOP/s = 实测 FMA 峰的 1.99 %；四腿门有牙、ruff/syntax 过。零内核改动、零新现场读数。
- test(gates): refresh consolidated fast-lane gate set 32→33 on HEAD dac431542, adding the before-ref isolation gate; 33/33 PASS, 0 flaky. Evidence JSON tree/verdict/modules updated. Slow lane and GPU speedups not claimed.
- test(gpu): gate that the two queued A/B before-refs still isolate their folds (before-ref == fold parent, fold subject names the change; mutation with a stale ref goes red), so a 72 h wait cannot silently measure the wrong delta.
- test(gpu): add a static regression gate pinning the rejected optimization directions (ping-pong off by default, retained REG/BOUZIDI sync_macro_from_f, ax deliberate syncs).
- test(gpu): gate the queued A/B evidence-path wiring across the producer scripts and the consolidated readout, so a path drift cannot silently waste a 72 h measurement.
- fix(bench): the 2D AB traffic census counted mutually-exclusive BGK/MRT kernels as two passes (introduced in deb7d0a5b), inflating 79.5->107.6 GB/s and 2.0x->3.0x; derive pass count from source-grounded pass_group and lock it with a CLI-reproduction gate.
- test(evidence): gate that every source-derived census tool still reproduces its stored JSON on the current tree, so a tool/evidence drift cannot hide as a parseable-but-stale file.
- **docs(gpu)**: 纠正现场指南 2D AB 带宽旧手估（~50 GB/s）为可复现普查值 79.5 GB/s（实测 copy 的 37 %），并指向汇总报告。零内核改动、零新读数。
- **bench(gpu)**: 新增只读 `gpu_idle_gap_probe.py` + 8 腿门——定量证明外部长跑段间空窗最长 38.8 s < settle=60，排队 A/B 在其运行期间无法发射；不要手动占卡抢短窗（会重置计时且污染对方算例）。证据 `gpu_idle_gap_probe_2026-12-06.json`。零内核改动、零性能声称。
- **test(gpu)**: 三读数可信度汇总器 `gpu_speedup_readout.py`——加速比仅在 harness verdict=GPU_ONSITE_EVIDENCE、speedup 有限正数、git-ref A/B 的 path=ARMS_DISTINGUABLE 三者齐备时才判 TRUSTED，否则 REJECTED/缺证据 PENDING；6 腿门各有牙。当前三读数未落地，verdict=PENDING。零内核改动、零性能声称。
- **test(gpu)**: ax swap-fold GPU A/B harness 补 R70 liveness 门——此前丢掉探针的 `peak_u`/`finite`，死场仍会判 EVIDENCE；`build_report` 增 `arm_is_live`，失效腿 4→7、变异有牙。修测量工具、零内核改动、零性能声称。
- **test(gates)**: 合并快道门集 24→26，补进 `test_vfield_component_census.py` 与 `test_ab_path_difference_validator.py`；当前树 PASS 26 / FAIL 0。证据 `session_kernel_gates_consolidated_2026-12-06.json` 已刷新。零内核改动、零性能声称。
- **test(audit)**: 新增 `ab_path_difference_validator.py` + 四腿门：A/B 两树必须在探针真执行的（streaming/bc 决定的）函数上有差异才判 `ARMS_DISTINGUABLE`，否则 `VACUOUS_AB`——把「periodic 盒测不到 NEE 折叠」的历史误判变成机械检查。v2 证据测得 14 on-path/10 changed 可分辨；零内核改动、零性能声称。
- **test(audit)**: 新增 `vfield_component_census.py`（只读 AST）+ 四腿门，把「2D 速度场 3→2 缩减」否决做成可复现证据：79 处 v 下标、含 corruption-net 的分量 2 检查、动态 3 分量循环、8 处 3 元写入。零内核改动、零性能声称。
- **test(audit)**: `evidence_integrity_audit.py` 增 `--all` 跨日志模式；全仓 35 引用、0 断链、1 个排队作业前转输出，verdict OK。门扩到 8 腿全过。只读、零内核改动。
- **test(audit)**: 新增 `evidence_integrity_audit.py`，规模化执行 R87——扫 dated devlog 引用的证据 JSON，验存在/可解析/非空壳；今日 devlog 21 引用、0 断链、1 个排队作业前转输出。五腿合成语料门有牙，5 passed。零内核改动、零性能声称。
- **test(gates)**: 合并快道门集 21→23，补进本会话新写的 `test_ab_traffic_census.py` 与 `test_ax_swap_fold_gpu_ab.py`；当前树 PASS 23 / FAIL 0。此前 21 集漏这两门，证据 `session_kernel_gates_consolidated_2026-12-06.json` 已刷新。零内核改动、零性能声称。
- **test(gpu)**: A/B harness `merge_gpu_ab.py` 补 R70 liveness 门——此前只验 thermal/空闲/foreign PID，死场（peak_u=0）或非有限仍会判 EVIDENCE；`build_report` 抽成纯函数、要求 finite 恒真且 `--seed-gradient` 下 peak_u>0，两臂 liveness 落盘。门 8→13 腿，变异有牙，13 passed。零内核改动、零性能声称。
- **test(slow)**: R65 slow 道复验今天的 NEE fold/visco/parity/clock 改动——4 门 3 PASS（`test_lbm2d_et`/`test_s20_aa_nee_corners`/`test_lbm3d_bc_model_smoke`），1 红 `test_nee_wall_second_order_mrt::test_mrt_default_quiescent_linear_profile` 经 pre-change 树 `aba088116` 对照 RMSE 完全相同（0.144188…）判存量红非回归（L13）。证据 `slow_gate_r65_reverification_2026-12-06.json`。零性能声称。
- **test(gates)**: R65 合并门刷新到 HEAD `691aa04ee`（3D SLBM visco host 镜像 + 审计扩面），新增两个门共 21 模块、PASS 21 / FAIL 0。零内核改动、零性能声称。
- **perf(3d)**: 3D SLBM `step()` 每步的 `lbm.visco[None]` 设备读（~120 µs）改 host 镜像，值在写入点从字段捕获、步进期恒定；同时扩展 `step_device_read_audit.py` 扫 helper 模块的别名读（原只认 `self.<field>`，漏报此例）。CPU 位级 A/B（10³ 周期盒 12 步）rho/v 逐位相同、有牙门 2 模块 PASS。无 GPU 计时、零性能声称。
- **test(gates)**: 合并门证据刷新到当前 HEAD（新增 AB 双遍融合上限审计门，19 模块 PASS 19 / FAIL 0，R65）；仅快道，零内核改动、零性能声称。
- **bench(2d)**: 新增 AB 两遍 population 融合成单 pull 核的上限审计（负面结论）：独立 D2Q9 周期盒证明梯度种子下 collide-then-stream 与 stream-then-collide 差 O(1e-1)、均匀种子的 1–2 ulp 是 R70 no-teeth 陷阱，2× 流量上限（144→72 B/格）无法靠朴素单 pull 兑现；门 `tests/bench/test_ab_fused_pull_ceiling.py` 两腿有牙。零内核改动、零性能声称、CPU 读数非 GPU 证据。
- **fix(2d)**: 修复 `29237b229` 引入的已发布回归——AA/ET NEE 被错误加入 `_sync_macro_faces(self._buf_f)`，而 `_buf_f` 仅 AB 创建，导致 2D AA/ET + NEE + 壁面在 trace 时 `AttributeError` 崩溃（慢道 `test_lbm2d_et.py` 5 FAILED，快道因该门 slow 未发现）。删除两处错误行、恢复 fold 前行为（AB 折叠不动）；结构门改为「AB 折叠、AA/ET 禁止 `_buf_f`/`_sync_macro_faces`」并加字节还原变异验证。慢道 5 passed，AA/ET/AB 三格式与 pre-fold 逐位相同。证据 `nee_sync_fold_aae_regression_fix_2026-12-06.json`。另加快道运行时门 `tests/flow/test_aae_nee_wall_smoke.py`（16×8、3 步、AA/ET 各一次，真实走 2D AA/ET + NEE + 壁面调用路径）；重注入崩溃模式 → 两参数臂全红、字节还原 → 绿，堵住「只有 slow 门才发现」的漏检。零性能声称。
- **bench(gpu)**: 新增 `scripts/experiments/ax_swap_fold_gpu_ab.py` 补齐 ax swap-fold 的 GPU A/B 测量缺口（此前只有 CPU 位级证据）——同一棵树仅靠 `LBM_AX_SWAP_FOLD` env flag 跑 shipped/folded 两臂，复用 `merge_gpu_ab.py` 的 idle 闸 + GpuWatch + thermal 三重门；ax 纯流夹具使 fold 守卫为真。门 `tests/misc/test_ax_swap_fold_gpu_ab.py` 三腿（判决逻辑 + 争用/WARN 否决 + flag 注入），变异强制 valid=True → 红、还原绿，3 passed。指南加 §4.10。**等待 GPU 空窗取数，尚无加速比**。零内核改动、零性能声称。
- test(clock): commit the shipped lattice-clock host mirror's bitwise A/B (f32 SHA 11f5e586..., f64 SHA a1367802..., four arms, temperature case) and a gate with teeth — the mirror is default-ON, so its proof must not live in a gitignored _tmp probe. Zero kernel change, zero performance claim.
- test(parity): commit the default-ON AA/ET + ax parity/even-step host mirror's six-case tree-to-tree bitwise A/B (2d-aa/2d-slbm/3d-aa/ax-ab/ax-aa/ax-slbm, git-archive before trees, all six before==after==devlog hash) and a gate with teeth — its proof used to live only in a gitignored _tmp probe. Zero kernel change, zero performance claim.
- test(2d): commit the SLBM u-slbm sync fold bitwise A/B (BGK+MRT, 48x24, 30 steps) and a gate on the verdict builder — the 'bitwise-identical' claim used to live only in a gitignored _tmp probe. Four arms all bitwise; partial/empty A/B or a single differing field flips the verdict to NO. Zero performance claim.
- test(gates): refresh the consolidated fast-gate evidence to HEAD `48899053e` after the AA/ET NEE boundary fix and two new gates — 16 modules, PASS 16 / FAIL 0 (two consecutive runs). R65 re-verification, no kernel change, no performance claim.
- **test(gpu)**: `tests/misc/test_merge_gpu_ab_idle_gate.py` 加第 8 腿，固化 A/B 的树交换机制（before/after 两臂必须经 `LBM_PROBE_SRC` 加载各自 src、探针恒用主树 live 版、`--bc` 透传）——防「两臂导入同一 solver、speedup 静默 ~1.0x 却看似有效」（R69/R70）。变异删 `LBM_PROBE_SRC` → 该腿红、还原绿。门 8 passed。并行静态审计确认 before-ref `29237b229^`=`aba088116`、AB 热核两臂逐字相同、`nee-box` 走被测 NEE 分支。零内核改动、零性能声称。
- **test(all formats)**: 新增 `scripts/experiments/step_device_read_audit.py` + 门 `tests/misc/test_step_device_read_audit.py`——从各 `_core.py` AST 派生**全部** `ti.field` 名（2D 54/3D 74/ax 85），扫 `step`/`step_*`/`_step_*` Python 方法里的 `self.<field>[None]` LOAD（设备→host ~120 µs/次）。比既有 6 字段硬编码门更广：新字段被读回设备也会被拦。三格式零读、verdict `OK`，AST 注入必被检出（有牙）。门 2 passed，证据 `step_device_read_audit_2026-12-06.json`。零内核改动、零性能声称。
- **test(2d)**: 把 step 门 `tests/core/test_step_gate_mirrors_2d.py` 的扫描范围从三个 _step_* 臂扩到 step()/_step_slbm()（原逐步设备读 `t_phys = self.t[None]` 就在 step() 里，此前漏扫；R13 全臂）。6 passed，变异注入 step()/_step_slbm() 各一行 device read → 红并点名，sha256 还原。零内核改动、零性能声称。
- **perf(ax, opt-in)**: 新增 `LBM_AX_SWAP_FOLD`（默认关）= 把纯流 AB 的 `G_buffer -> G_comp` rollover 折进 `ab_macro_from_G`、跳过 swap 的 flow copy；population 逐位相同、readout ≤1 ulp（R34），出货路径逐字节不变。无 GPU 计时、无加速比声称。
- **docs(bench)**: 新增汇总报告 `tests/docs/experiments/gpu_bandwidth_analysis_2026-12-06.md`，把 m01183 的「GPU 上限/实际带宽与算力、瓶颈归因」汇编成一份可引用文档——只取已入库 JSON（roofline 216.2 GB/s / 6649 GFLOP/s、2D AB 79.5 GB/s = 37 % copy、3D AB 39.9 = 18.5 %），不引入新读数；含融合上限重算（2×/3×）、已封死方向与复现命令。零内核改动、零性能声称。
- **test(gates)**: 在现行树 HEAD `c2da2690d` 上合并复验本会话的 13 个内核/门结构门（R65）——含新落地的 3D sync-macro、两个 corruption-net fail-fast 与 merge A/B idle 门。快道 `PASS 13 / FAIL 0`（67 s）。证据 `session_kernel_gates_consolidated_2026-12-06.json` 更新树与耗时；仅快道，slow 与 GPU 现场读数不宣称绿。
- **test(3d)**: 新增 `tests/core/test_species_corruption_net_prep3d.py`——固化 3D 的 corruption net 为「步首单次检查紧跟 `_prepare_species_transport_step`、在 `ab_step_fluid` 消费 drho 之前、按 mass_fraction form 门控」（3D 所有 flag 集中在该单内核置位，与 2D 三次 fail-fast 结构不同，R13 登记差异）。3 腿 AST：调用序列 / 检查仍读 flag 字段 / 置位都在 prep 派发链内且 flag 步内粘滞。三变异各杀 1 腿，还原 PASS 3。防回归门，零性能声称。
- **test(2d)**: 把 mass_fraction corruption net 的三次 fail-fast 检查固化为结构门 `tests/core/test_species_corruption_net_failfast.py`（3 腿 AST：三检查存在且按 validate/scalar_sources/macro_scalar 顺序紧跟置位 kernel、检查仍读 flag 字段、flag 粘滞不在步内清零）。评估过「步末读一次省 ~240 µs」但判定会削弱 fail-fast、且 GPU 锁无法验收益，故不改内核；三种变异各杀 1 腿，还原 PASS。
- **bench(gpu)**: A/B 空闲闸新增 `--settle-seconds` 持续空闲门槛，避免探针发射进外来短段间隙后被新段覆盖。门 `tests/misc/test_merge_gpu_ab_idle_gate.py` 7 腿，settle 变异杀 1 腿。
- **bench(gpu)**: A/B 空闲闸二次加固——`merge_gpu_ab.py` 新增 `GpuWatch`，探针运行期间每 2 s 采样 CUDA PID 并锁定外来活进程（`--watch-poll` 可调）；即便外来段在探针结束前退出也判该臂 CONTENDED。门 `tests/misc/test_merge_gpu_ab_idle_gate.py` 6 腿，双变异各杀 1 腿。
- **bench(gpu)**: 修 `scripts/experiments/merge_gpu_ab.py` 的空闲闸——本机 WDDM 对活进程也报 `[N/A]` 显存，旧 `used_memory>0` 过滤会把活 CUDA 段当 stale，段间低 util 时假报 idle 并放行碰撞探针。改为 `--query-compute-apps=pid` + Windows `tasklist` 判 OS liveness（活 PID 即 busy）。新门 `tests/misc/test_merge_gpu_ab_idle_gate.py` 3 腿，种回变异 1 failed/还原 3 passed（有牙）。

- **bench(2d formats)**: 落实人口遍数勘误——新增 `scripts/experiments/format_macro_bytes.py`（AST + 循环展开，带牙），给出四格式宏量访存**下界**：AB≈52 / AA≈80 / ET≈80 / SLBM≈244 B/格/步（SLBM 的 `rho:R=10`、`u_slbm:R=9` 来自 9 方向邻居拉取）。量化证明「0 遍 population ≠ 流量最少」，纠正此前口头结论。门 `tests/misc/test_format_macro_bytes.py` 三腿（真源码 + 循环展开变异 + 缺字段变异）1 模块 PASS；证据 `format_macro_bytes_2026-12-06.json`。这是下界，非实测带宽/速度排序（R63/R72）。
- **bench(2d formats)**: 新增 `scripts/experiments/format_pass_census.py`（纯 stdlib AST，带牙）——源码核验四种 2D 流送格式每步的 population 场遍数：AB=2（collide+stream + F→f 拷贝）、AA=1（原地 pull+写回）、ET=1（四对方向+strip 快照）、SLBM=0（从 `rho`/`v`/`u_slbm` 宏量重建，完全不碰 `f_comp`）。这是解释格式间 MLUPS 差异的**结构因子**；脚本刻意不重述混合树的历史 MLUPS（G1/R72），只把遍数作为当前树论断。证据 `format_pass_census_2026-12-06.json`；门 `tests/misc/test_format_pass_census.py`（真源码 + SLBM `u_slbm` 变异腿），1 模块 PASS。
- **bench(3d)**: 流量普查扩到 3D AB（`ab_traffic_census.py --format 3d`）。源码 AST 推导：3D 每步走
  **三遍** D3Q19 population（原地 collide 写 `f_comp` → 单独 `f→F_comp` 流送 → `F_comp→f_comp` 宏量），
  2D 只有两遍 D2Q9（collide+stream 融合 + F→f 宏量）。3×19×(读+写)×4 = **456 B/格/步** population
  （+ aux 60 = 516），取现场 77.41 MLUPS → **39.9 GB/s = 实测 copy 的 18.5%**（2D 是 37%）。融合
  ceiling = 每方向读一次写一次 = 152 B population，可降到 **1/3**（ceiling 非实测）。门扩三腿含
  变异（改 `F_comp`/删 `range(19)` 必报 `TeethError`），证据 `ab3d_traffic_census_2026-12-06.json`。
- **bench**: 新增可复现的每格流量普查 `scripts/experiments/ab_traffic_census.py`（纯 stdlib，AST 核对
  2D AB 核体里的分布场读/写模式，模式不在就 `NO TEETH` exit 2）。默认路径 = 144 B/格/步分布场；取
  现场 389.92 MLUPS → 56.1 GB/s = 实测 copy（216.2 GB/s）的 26%；含 aux 上界 60 B 则 79.5 GB/s =
  37%。**修正早先「融合省 3–4×」口径**：pull 式单核的融合下限是 9 读 + 9 写 = 72 B/格/步，相对
  144 B 恰好 **2×**，不是 3–4×。峰值读数持久化到 `tests/docs/experiments/gpu_roofline_2026-12-05.json`，
  证据 `ab_traffic_census_2026-12-06.json`；门 `tests/misc/test_ab_traffic_census.py`（真源码 + 改 store 字段变异 +
  改 aux 字段变异三腿），3 passed——aux 的 60 B 上界也用 AST 锚到核体 `self.LBM.<field>` 访问，字段被改名即
  `NO TEETH`，避免陈旧估计悄悄进带宽论证。
- **test(ax)**: 新增 `tests/axisym/test_ax_step_gate_mirrors.py`——AST 锁住 ax 的时钟/AA 相位/化学计数器
  与门只走 host 镜像、不在 Python 域读 0-D device 字段（每步可省 ~120 µs 设备往返），并验证 setter 与
  `time_lattice` 同时更新镜像与字段；种回验证有牙（插回设备读 / 删掉 `_advance_time` 各 → 1 failed）。
- **perf(2d)**: SLBM 的 `u_slbm ← v` 全网格同步折进 `_slbm_apply_scalar_bc` 内核开头（此前是独立
  `_slbm_sync_u` 核 + 两处调用），每步再省一次 CUDA launch。**逐位相同**——48×24 周期驱动腔 30 步，
  `rho`/`v`/`u_slbm` 三场与改动前树逐位相等；新门 `tests/flow/test_slbm_sync_folded.py` 用 AST 锁
  「折叠在 BC 面写之前 / 无独立 sync 核 / 两处 step 包装各调一次标量 BC」，种回验证 1 failed → 还原
  3 passed。快道 `test_lbm2d_slbm`/`test_nee_sync_in_kernel`/`test_sync_macro_boundary_only` +
  新门 PASS 3 / SKIP 1 / FAIL 0。GPU 收益因外来进程占卡（54 %、73 °C）未取到干净读数，待补。
  3D SLBM 的 u 同步是另一条路径（`LBM3D/_slbm.py`，无此独立核），本条只改 2D（R13 已登记）。
- **refactor(2d)**: AB 分布缓冲改成 kernel 形参（乒乓布局的第一步，**无行为变化**）。新增
  `src/LBM/util/field_buffers.py::FieldBuffers`（Taichi 1.7 不接受 list 作 `ti.template()` 实参，
  而这个带 `__getitem__` 的包装对象可以），2D `_core.py` 建 `_buf_f/_buf_F`，`ab_buffers()` 给出
  「碰撞输入 / 流送目标」，`ab_step_fluid_bgk/mrt` 与 `ab_macro_flow_kernel` 改为接收模板缓冲。
  **口径：逐位相同**——16×8 AB+BGK 热化学 6 步，`f_comp/ρ/v` SHA-256 `f38051b29a687361` 两侧一致；
  2D BC/同步回归 17 passed、R12 影子门 8 passed、`ruff` 通过。
  NEE 边界路径（`boundary_condition_nee` / `_nee_face` / `_apply_boundary_NEE` / `sync_macro_from_f`）
  也改为接收模板缓冲，`apply_boundary_model()` 经 `ab_current_buffer()` 供货；REGULARIZED/BOUZIDI 仍传
  `f_comp`（这步是乒乓布局的第二步，仍是恒等行为）。

- **perf(2d)**: the NEE boundary pass now refreshes the boundary macros inside its own
  launch (`_sync_macro_faces` inlined into `boundary_condition_nee`), removing one
  kernel launch per step; results are bitwise identical to the two-launch version.
- **perf(clock)**: 晶格时钟每步都发布到设备字段，只省掉那次设备读。**旧 → 新**：镜像化早期版本
  仅在「有内核会读时钟」时才写 `t[None]`，导致纯流动算例的 `t[None]` 停在 0（公开契约破裂，
  `test_lbm2d_evolution`/`test_lbm2d_poiseuille`/`test_taichi_kernels` 三条腿读它）。现在每步都写、
  不读；`t[None]` 重新是权威晶格时钟，`time_lattice` 仍是主机侧零成本读法。**实测**（RTX 4060，
  idle，`thermal=PASS`）：每步写无代价——256×64 AB 28.96 MLUPS（惰性版 25.51）、1024×512 AB 388.97
  （389.92）。
- **perf(ax)**: ax 的化学步门改读 host 镜像（R13 收口）。**旧 → 新**：`step()` 每步读
  `chem_subcycle_interval[None]` 与 `chemistry_field_delay[None]`（各一次设备→主机拷贝 + 强制同步）；
  现在读 `_chem_subcycle_host` / `_chem_delay_host`，由共享 setter 与 checkpoint 恢复同步。无算术变化。
  同族的最后一处每步主机侧字段读 `_chem_source_active[None] = _chem_active[None]` 也改为发布
  `_chem_active_host`（`_core.py` 构造时置 1、checkpoint 恢复后回填）；发布的仍是同一个整数。
- **perf(2d)**: 化学步的 `_chem_active` 改为按需发布。**旧 → 新**：`_step_ab/_step_aa/_step_et`
  每步从 Python 写一次 0-D 设备字段（一次设备往返，值不变也写）；现在 `_publish_chem_active()`
  只在值变化时写设备，镜像 `_chem_active_host` 与字段在构造、设置、恢复处保持同值。
  **口径：逐位相同**——16×8 AB+BGK 热化学算例、`chem_subcycle=2`、6 步，`f_comp/ρ/v`
  SHA-256 `f38051b29a687361` 与改动前一致（新门 `tests/core/test_step_gate_mirrors_2d.py`
  增加「step 方法不得直接写 `_chem_active`」的 AST 腿）。只影响 2D 化学步；现场读数待 GPU 窗口。

- **perf(3d)**: 3D 跟随 2D 的 delay/计数器 host 镜像（R13）。step() 的化学计数器不再
  _chem_step_counter[None] += 1（读改写，每次 ~120 µs），_step_aa 的 TF_delay/TS_delay/
  chemistry_field_delay 三个每步门读改读镜像；setter（_shared_io.py）与 3D checkpoint 恢复
  同步镜像。AB 路径与内核内的 delay 读不动。门 	ests/core/test_step_gate_mirrors_2d.py 增加
  3D AST 腿与 3D 接线腿（变异验证：改回设备读即红）。**3D 加速比未测**：3D AA+热 kernel 首次
  JIT >10 分钟/臂，读数留待更省时的夹具，理由见 devlog。
- **perf(2d)**: 温度/化学的每步门改读 host 镜像。**旧 → 新**：_step_ab/_step_aa/_step_et
  每步 	_phys >= self.TF_delay[None] / TS_delay[None] / chemistry_field_delay[None]，
  每次 0-D 读都是 device→host 拷贝并强制同步（~120 µs，与网格无关），温度算例每步白付两次；
  现在读 host 镜像，setter 与 checkpoint 恢复负责同步，内核照旧读字段。**实测**（RTX 4060，
  2D AB 热算例 256×128，200 步 × 3 轮交替）：1.5558 → 1.3991 ms/step（**1.112×**）。
  门 	ests/core/test_step_gate_mirrors_2d.py（AST 禁止再出现设备门读，含 NO-TEETH 腿）。
- **perf(2d)**: 入口密度复位不再是独立 kernel。**旧 → 新**：inlet + 周期 y 工况每步多一次
  `_reset_inlet_density`（一行 `ny` 格）launch；它覆盖的正是 `sync_macro_from_f` 的 x=0 面，现在折进
  该面循环（先按 f 刷新 ρ/u，再 `ρ=1.0`，与旧顺序逐格一致；NEBB/ES 不跑 sync，仍保留独立 kernel）。
  **口径：逐位相同**——64×32 inlet+周期 y、60 步，`f_comp/rho/v` SHA-256 `7da5dff1f172be23` 与改动前
  一致。**实测**（RTX 4060）：256×64 同算例 1.1097 → 0.9560 ms/step（14.77 → 17.14 MLUPS，1.16×）。
  同日体检还量化了 `sync_macro_from_f` 本身的冗余度：跳过它 60 步后 `max|Δrho|=0`、
  `max|Δv|=1.4e-8`（≈1 ulp，仅边界格），说明 BC 内核已给面格写了 ρ/u；整段删除前还必须逐 BC 模型核对
  角点宏量，证据与判定见 `docs/devlog/2026-12/2026-12-05.md`。
- **perf(host)**: ax 跟随 2D/3D 的 host 镜像（`src/LBM/LBM_ax/_evolution.py`、`_slbm.py`、`_io.py`、
  `__init__.py`）：`t` 的每步设备读改写、AA 的 `even_step` 读+写、化学的 `_chem_step_counter` 读+写
  全部改为 Python 镜像 + 异步写。**新增公共 API `set_time_lattice(value)`**（ax 此前只能直接写
  `s.t[None]`，会让镜像过期）；`scripts/` 与 `tests/axisym/` 里 71 处直接写 `s.t[None] = X` 已机械迁移
  到 `set_time_lattice(X)`（同值、同语义；`scripts/bench/host_microbench.py` 保留裸写，因为它测的就是
  该原语）。**口径：逐位相同**——8×8 环向 3 步的 AB/AA/SLBM 三格式 `rho/v/G_comp` SHA-256 与改动前
  树一致（`6c3d0f0c…`/`326f04e5…`/`20e554d8…`）。**实测**：ax AB 512×64 22.43 → 23.02 MLUPS（+2.6%）；
  ax AA 无法用驱动探针测（探针的定向 z 面 BC 被 strict AA 明确拒绝），其 `even_step` 路径由
  `test_guo2009_aa_single_buffer_taichi.py` 覆盖。证据 `tests/docs/experiments/gpu_onsite_ax_512x64_ab_mirror_{before,after}_2026-12-05.json`。
- **perf(host)**: AA/ET 的步奇偶翻转不再做设备读改写（2D `src/LBM/LBM2D/_evolution.py`、2D SLBM
  `src/LBM/LBM2D/_flow.py`、3D AA `src/LBM/LBM3D/_evolution.py`、3D SLBM `src/LBM/LBM3D/_slbm.py`），
  2D 的 `mrt_reset_counter` 同理。**旧 → 新**：`self.even_step[None] = not self.even_step[None]` 每步
  一次设备读（读即同步，现场 120 µs）+ 一次写，而只有 AA/ET/SLBM 内核读该字段；现在 `_even_step_host`
  是权威值，`_advance_even_step()` 只做一次（异步）写。**口径：逐位相同**——2D AA（48×24、6 步）、
  2D SLBM、3D AA（8³、4 步）的 `f_comp/rho/v` SHA-256 与改动前树一致（`63d41890…`/`9c22e6ca…`/
  `a33b63c0…`）。**实测**（RTX 4060 Laptop）：2D AA 1024×512 377.18 → 433.4 MLUPS（+14.9%）；
  2D SLBM 440.88 → 552.18（+25.2%）；3D AA 128×64×64 301.35 → 339.09（+12.5%）。证据
  `tests/docs/experiments/gpu_onsite_*_parity_mirror_2026-12-05.json`。**ax 未跟随**：ax 的
  `_step_ab`/`_step_slbm` 另有 `even_step`/`_chem_step_counter` 的 host 往返，ax 本轮只登记不改
  （其单元测试大量直接写 `s.t[None]`，需先提供 `set_time_lattice()`，属独立一轮）。
- **perf(host)**: 每步的晶格时钟不再做设备读改写。**旧 → 新**：`self.t[None] += self.dt` 是
  f32 device 读 + host 加 + f32 device 写，实测 116–123 µs/步且与网格无关（2D 256×64 的步才 0.98 ms）；
  现在时钟放在 Python float（`_t_host` + `_advance_time()`，2D `src/LBM/LBM2D/_evolution.py`、3D
  `src/LBM/LBM3D/_evolution.py`），只在 AA/ET/SLBM 步内核或温度/化学/时变 BC/pressure ledger 需要时
  才写回设备，`time_lattice` 供 `step()`/checkpoint/VTK 读取，checkpoint 写前 `sync_time_to_device()`、
  读后回填。累加精度按 `default_fp`，因此与旧写法**逐位相同**（f32/f64 两种精度下温度算例 20 步的
  `f_comp/rho/v` SHA-256 一致）。**实测**（RTX 4060 Laptop）：2D AB 256×64 16.4 → 25.51 MLUPS（1.56×）；
  2D AB 1024×512 337.44 → 389.92（1.16×）；3D AB 128×64×64 73.88 → 77.41（1.05×）。证据
  `tests/docs/experiments/gpu_onsite_*_ab_clock_mirror_2026-12-05.json`，经过/未做的 ax 迁移见
  `docs/devlog/2026-12/2026-12-05.md`。

- **perf(gpu)**: `sync_macro_from_f` 改为只刷边界平面（2D `src/LBM/LBM2D/_flow.py` 4 面、3D
  `src/LBM/LBM3D/_evolution.py` 6 面），周期面按 BC 内核同一 `ti.static` 条件跳过。**旧 → 新**：旧实现
  每步遍历全 `_sparse_iter`（1024×512 即 524288 格）只为刷新 `O(nx+ny)` 个边界格——RTX 4060 上占 2D AB
  单步 20.1 %（`gpu_onsite_2d_1024x512_ab_kernel_profile_2026-12-05.json`，1.595 ms/step 里 0.321 ms）；
  新实现只走面循环，宏量算术与累加顺序逐字保留。**口径**：**不是位级相同**——旧扫描在内部格用「重新求和」
  覆盖 `ab_macro_flow` 已写好的同值结果，fast-math 重结合使个别格差 ≤1 ulp（100 步 slot-jet 夹具
  `rho_dev` 0.023219943 → 0.023220420、`v_max` 0.101848989 → 0.101848952；1 步 A/B 证明 `f_comp` 不变、
  仅 rho 1 格 / v 2 格差 1 ulp）。门 `tests/flow/test_sync_macro_boundary_only.py`（2D）与
  `..._3d.py`（3D）：内部格哨兵逐位保留 + 面格按 `f_comp` 刷新（≤4 ulp），两门都做过变异测试
  （换回全扫 → FAILED）。证据/读数见 `docs/devlog/2026-12/2026-12-05.md`；**GPU 实测加速仍待现场窗口**，
  剖析只是相对占比；3D 的实测加速未量，快道全量结果见同日日志。
- **evidence(ax)**: 新增 `scripts/experiments/verify_t03_single_ledger.py`，按求解器实际换算独立复算 T03 单口径质量账；修复前腿复现 `S_lat` 与 `ΔM_g`，但 5 s checkpoint 面通量积分与结案文档相差 1.31e−04，残差 4.82 % 而非 0.71 %，记为可追溯性缺口（原结案脚本未入库）。同时修正 `analyze_t03_mcons_budget.py` 的仓库根路径解析。
- **test(evidence)**: 修正 `tests/axisym/test_ax_pyro_mass_source.py::test_source_without_companion_leaves_the_gas_cold` 的过期判据（旧加性生焓 dT=T_s·drho/rho ⇒ T/rho 恒定；现码为混合形式 dT=(T_s−T_f)·drho/rho，等温夹具下无伴生温升）。夹具新增可选 `ts0`，该门以固相 700 K / 气相 600 K 使混合项非空；ON 臂须使孔隙气体升温、OFF 臂不得升温。其余门默认参数逐位不变，全文件 26 passed。新增 `scripts/experiments/analyze_t03_mcons_budget.py`（R68）与 `tests/docs/experiments/T03_budget_mcons_rerun_2026-12-02.md`（修复后 T03 直接质量账 1.67 %、T05 raw 局部 deficit；只作诊断，不改论文数字）。

- **audit/design**: P-DRY2 判决（审计 §5.294 / design §8.76.66）：干基同键对照腿 `runs/_drybase60`
  （`moisture.value 21.4 → 0`，其余与 b07 逐字同，40 s → 60 s 由 `run_segmented.py` 续跑）跑完，60 s **表面
  +18.89 K / 球心 +3.78 K** ⇒ 预注册 P-DRY2-A/B/C 全部 FAIL（带只装了潜热）。分解：表面 18.89 = 干燥潜热
  12.76 + 水分质量/mixture 容量 6.13（`capacity.type: mixture` 去掉 21.4 kg/m³ 水把 cp 1773.72 → 1800，
  cp 比 −1.483 %、体积热容 cp·ρs 比 −1.85 %，外推 745.26（cp 口径）/≈747.0（体积热容口径）对实测
  744.95）；球心 3.78 = 0.95 + 2.83（容量只解释约 0.5 K）⇒
  「湿/干不能混比」从定性变成 60 s 可扣的口径项：湿基对 of3d（干基）的表面差里 18.89 K 是配置差（模型差
  −50.75 K），对实验（含水分基）则必须用湿基腿。新增判决仪器 `scripts/experiments/dry_basis_judge.py`
  （`--mode dryoff|drybase`，无牙条件 exit 2）。OI-75 保持开启，退役还缺 150 s 干基腿。
- **feat(dem)**: 新增显式 Taichi 后端选择 `DEMSystem(..., arch=None)`（`cpu|cuda|gpu|vulkan`
  严格闭集，默认/缺键逐位保持 CPU）。**旧 → 新**：此前 DEM 内核固定 `ti.init(arch=ti.cpu)`，
  无法请求 GPU，且 `ti.init(arch=cuda)` 在无驱动机器会静默落到 `Arch.x64`；现在
  `src/DEM/_backend.py` 统一解析/校验，`arch=None` 继承已有 runtime（耦合路径由 `basic.arch`
  单一真源，经 `src/LBM/config/_dem_loader.py` 与 `src/DEM/__main__.py` 透传，不 `ti.reset()`
  抢占），GPU 请求解析成 x64 时响亮 `ValueError`（`requested=..., resolved=...`）而非用 CPU
  冒充 GPU。子步循环的 `ti.loop_config(serialize=True)` 用 `ti.static` 限定在 CPU 后端
  （每物理步仍单个 `@ti.kernel`，R10）；cell-list 窄串行扫描保留。门
  `tests/dem/test_dem_arch.py` 默认道全绿，`make lint`/`make annotations`/R15 模块头门/
  `test_no_shadowed_definitions.py` 全绿，`pytest tests/dem -q` 66 passed/28 skipped/4 deselected。
  **边界**：本机无 GPU（`scripts/detect_arch.py` → not present，`ti.cuda` 静默回落 x64），
  GPU 路径与容量上限**未实测**，能力矩阵与 `docs/design/dem-module.md` §9 标 SKIP，
  禁止伪造 GPU 帧率/显存/温度；GPU 就绪后需补容量阶梯与热闸门。

- **feat(dem)**: 新增零重力顶盖驱动腔体 DEM–LBM one-way 算例的**长时 / 60 颗**版本
  `configs/dem_lid_cavity_2d_long.yaml`。**旧 → 新**：在 `configs/dem_lid_cavity_2d.yaml`
  基础上只把 `endTime` 由 `0.2 s` 改 `2.0 s`（`DT=1e-5` ⇒ 200000 步）、注入 `count` 由 12 改 60、
  `maxParticles` 由 32 改 64，并把注入区放大为 `min:[2.0e-3,2.0e-3]` / `max:[4.4e-3,3.4e-3]`
  （lattice 间距 `2r·1.02=2.04e-4`，11 列×6 层，`needed_y=3.22e-3 ≤ 3.4e-3`；
  原区 7 列×3 层只能放 21 颗，60 颗会被 `_lattice_cloud` 响亮拒绝）。半径/密度/材料/
  零注入初速/零重力/one-way/边界/黏度/种子 20261202 全部冻结；门体不新增阈值：
  `tests/dem/_lid_cavity.py::gate_lid_cavity` 增可选 `config=`（默认仍是原短配置），
  新 `tests/dem/_lid_cavity_long.py` + `tests/dem/test_dem_lid_cavity_long.py` 绑定 long 配置，
  原短测试语义逐字不变。**为什么**：短算例 `t_end/τ_v=0.46` 只覆盖随涡加速的初期，长算例
  `t_end/τ_v=4.608 ≥ 2` 让同一套 F1–F5 判据落在充分发展段。**验证/边界/退役条件**与
  41 帧 GIF、JSON 证据见 `tests/docs/experiments/dem_lid_cavity_long_report_2026-12-02.md`；
  首轮 200000 步物理门 **24/25 PASS**，F4 `no_net_settling_y_slope` 全段拟合 FAIL
  （后半段斜率转正）；回环修复为严格分支取采样后半段（`_mean_y_slope`），阈值与 25 项检查未变，物理门 25/25 PASS，已提交并推送 develop。
  仍是**2D-only / CPU / one-way / 零重力、机制证据非定量 Stokes 对标**。

- **feat(dem)**: 新增 2-D **零重力顶盖驱动腔体** DEM–LBM one-way 算例「颗粒随涡」+ 逐帧 GIF + 独立验收。
  `configs/dem_lid_cavity_2d.yaml`：`up` 面 `inlet velocity=[1.0,0,0]`（=顶盖，`u_lid_lu=0.1`、
  `ν_lu=0.064`、`Re=100`、`τ_lbm=0.692`），其余三面 `wall`；`gravity: [0.0, 0.0]`（**显式零重力，
  不改既有通道算例的 −9.81**）；12 颗 `r=1e-4 m`、`ρ_p=2.0`、零注入初速，按
  `lb.step()→dem.step()` 同序步进 20000 步（`DX=1e-4`、`DT=1e-5`、`endTime=0.2 s`）。
  新文件：`scripts/figures/make_dem_lid_cavity_gif.py`、`scripts/experiments/verify_dem_lid_cavity_gif.py`、
  `tests/dem/_lid_cavity.py`、`tests/dem/test_dem_lid_cavity.py`、`docs/figures/dem_lid_cavity_2d.gif`
  及三份 `tests/docs/experiments/dem_lid_cavity_*_2026-12-02.json`。
  **旧行为 → 新行为**：此前 DEM 的可视化只有重力沉降通道流（`configs/dem_flow_coupled_2d.yaml`），
  零重力随涡只是配置上「理论可行」、无算例无门；现在有一份完整可复跑的零重力顶盖算例和四门
  （G-ZERO/G-LID/G-FINITE/G-FOLLOW）判据，色标改从**所有 inlet 面**取最大速度（原脚本只认 left，
  本算例 left=wall 会让色标饱和到 1e-9）。**为什么**：验证零重力下颗粒只能靠流场阻力随涡运动，
  把「随流」变成可否证的门而非叙述；逐帧从 `lb.v`/`lb.rho` 与 `DEMSystem.pos` 读回，不在内核插诊断。
  **验证**（`develop @ 9834e860d`，工作树预存脏文件）：默认道 5 passed/1 skipped；
  `DEM_GATES=1` 物理门 6 passed/114.07 s，门报告 `status=PASS`、0 FAIL；GIF 21 帧/1056×572、
  独立验收 `verdict=PASS`（18 项 JSON 检查全过）；G-FOLLOW 最大位移 0.00431 m = 0.673 L_x、
  cos 均值 0.892、`mode=off` 对照 0、重力负控 Δy=−2.92e-3 m。**边界**：**2D-only、CPU、one-way**；
  未做 3D/ax、双向反作用、温度/组分/热解 deposit；这是**机制证据**而非定量 Stokes 对标；
  2D 拖曳律响应时标 `τ_v=0.434 s`（`t_end/τ_v=0.46`），随涡门的可达性由
  `t_req=√(2·0.05·L_x·τ_v/u_lid)=0.0167 s < t_end` 证明，不得据此宣称强耦合。
  **退役条件**：3D/ax 或双向反作用接通、或做了定量 Stokes 对标后，同步更新
  `docs/design/multiphysics-capability-matrix.md` 与本条边界句。

- **feat(dem)**: 新增可选 `demModel.delay`（SI 秒，默认 `0.0`），延迟 DEM 颗粒物理启动。
  **旧行为 → 新行为**：此前 `step()` 一进入就推进颗粒受力运动；现在 `system.time < delay` 的帧
  只跳过 `_advance_kernel`，时钟 `system.time` 与耦合器 `after_step()` 仍每帧推进（two-way 延迟期
  反作用账恒 0），跨过阈值后无时间相关地恢复且与未延迟系统逐位一致；**`delay=0.0` 与缺键逐位
  兼容**，不改重力/注入初速/流场。**为什么**：流场先建立再放颗粒的工况此前只能靠改物理量伪造
  启动时刻；现在给一个显式、可校验的键（R16：负值/bool/非有限/未知键一律 `ValueError` 点名
  `demModel.delay`）。**边界**：`DEMSystem` 通用实现覆盖 2D/3D，门目前只跑 2D（ax 不支持 DEM）；
  恢复按帧边界判定。**验证**：上游独立验收 lint 绿、DEM 全量 73 门 + delay 12 门全绿、默认 0
  逐位兼容、非法配置有点名 raise 门、耦合烟测 exit 0（唯一发现为非阻塞 NaN/inf 契约偏差）。
  **门**：`tests/dem/test_dem_delay.py`（7 配置 + 5 physics，后者需 `DEM_GATES=1`）。**退役条件**：
  默认 0 永久保留旧行为；若 delay 扩到 3D 专测或热解 deposit，同步更新
  `docs/design/multiphysics-capability-matrix.md` 与 `docs/design/dem-module.md`。

- **feat(dem)**: 新增 2-D DEM–LBM 单向（one-way）耦合「流场 + 颗粒」联合可视化算例与独立验收。
  真实 LBM 通道流（左 `inlet` `u=0.2 m/s` / 右 `outlet_pressure` / 上下 `wall`，`bgk`/`ab`、
  `ν=3e-5 m²/s`）按 `lb.step()→dem.step()`（`SimulationRunner._run_production` 同序）步进 2000 步，
  每 32 步从 `lb.v`/`lb.rho` 与 `DEMSystem.pos` 各读回一次，渲染为 64 帧 GIF。新文件：
  `configs/dem_flow_coupled_2d.yaml`、`scripts/figures/make_dem_flow_gif.py`、
  `scripts/experiments/verify_dem_flow_gif.py`、`docs/figures/dem_flow_coupled_2d.gif`、
  两份 `tests/docs/experiments/dem_flow_coupled_gif_*_2026-12-02.json`。**为什么**：此前 DEM 的图是纯
  力学轨迹或通道状态图，没有从真实耦合求解器逐帧读回的「流场+颗粒同帧」证据；逐帧读回不在内核中
  插诊断（R34 精神）。**验证**（`develop @ 0d1283457`，上游独立验收 8 项全 PASS）：`make lint` 绿；
  GIF 64 帧/1056×572、首中末帧可见速度场+12 颗粒；JSON↔GIF 的 SHA256 与 64 行帧表一致、step 连续、
  全帧 finite；coupled 探针颗粒 Δvx=+1.14e-6 m/s vs control(`mode=off`)=0.0 证明阻力通道真实生效；
  CLI exit 0。**边界**：**2D-only、CPU（`arch: cpu`）、单向 one-way**（仅流→颗粒阻力，`exchange_impulse=0`）；
  **未做 3D/ax、温度/组分/热解 deposit、双向反作用**。拖曳量级极小（`ρ_p/ρ_f≈2083`、t=0.02 s≪颗粒
  响应时标，颗粒运动主要由注入初速+重力驱动）属明示**非缺陷注意项**，不构成验收失败，亦不得据此宣称
  「强耦合/双向/定量阻力对标」。**退役条件**：3D/ax 或双向耦合接通后，同步更新
  `docs/design/multiphysics-capability-matrix.md` 对应格子与本条边界句。

- **fix(ax)**: 修复在线热解气相质量账的两处簿记错误。物种 `sp_S` 是质量分数
  `Y_k`，D2Q5 标量格子的守恒载体是 `phi = rho_lat*Y_k`；此前 open-z / fixedValue
  边界把 `Y_k` 当作 `phi` 重播种，导致 `rho_lat>1` 时惰性载体质量被持续低估。
  同时，流动质量源用参考密度 `P0/(R*T_ref)` 换算而物种源用 `P0/(R*T_f)`，
  同一物理释放量在两本账中大小不同。现在边界按 `rho*Y` 播种，并新增
  `gasState.sourceDensity: fixed / sourceTRef`（默认关闭，归档配置行为不变），
  使流动与物种源共用同一常数换算；动力学仍用局部温度。证据
  `tests/docs/experiments/mass_conservation_fix_2026-12-02.md`：2 mm / 100 s 受控诊断
  的总气残差从 117% 固相损失降到 2.27%，产物气从 8.7e-4 降到 3.19e-3；
  17 passed / 1 failed（失败来自用户未跟踪配置中的退役键，与本次改动无关）。
  **边界**：这是低马赫质量簿记假设，不声称 `rho_phys(T)=rho_ref`；p3 全时长
  与完整网格下的守恒尚未复跑，旧投稿数字不得冒充新结果。

- **feat(dem)**: 新增可选的 2-D 解析 S 型管壁面几何（`demModel.walls.geometry`，复杂几何 DEM）。
  **旧行为 → 新行为**：此前 `demModel.walls` 只有盒形投影钳位；现在
  `geometry: {type: pipe, pipe: {...}}` 选中 `src/DEM/_wall.py` 的解析 S 管投影，颗粒按
  `yc(x) = A·sin(2π(x−x0)/L)` 的上下偏置壁约束在管内，法向速度按恢复系数反射、可选壁面摩擦；
  盒形默认分支逐字保留、行为不变。**为什么**：弯曲管输运算例不能用盒形墙近似；准入条件写死在
  解析器（未知键/未知枚举/不可行几何响亮 `ValueError`，R16）而非靠调用方自觉。**边界**：
  **纯 DEM、2D-only，未接 LBM 耦合**——3D/ax 不支持，`walls.bc=project` 且 `coupling.mode=off`
  是硬准入，其他组合直接拒绝；没有阻力/动量交换，也没有温度/组分/热解 deposit，不能当
  「DEM ↔ 流场」结果引用。**验证**（`develop @ 2ead55474`）：`make lint`/ruff 绿；DEM 门
  61 passed；新 S-pipe 门六项 Check 全过（逐帧 `max(|s|+r−W)=1.97e-16 m`、NaN 帧 0、
  质量漂移 0、`throughput=0.9375`）；两条 CLI 均 exit 0；配置严格性与 3D 拒绝门随 61 项套件通过。
  证据 `tests/docs/experiments/dem_s_pipe_2d.json`（2631 B）、图 `docs/figures/dem_s_pipe_2d.png`
  （101183 B，脚本 `scripts/figures/make_dem_s_pipe_figure.py`）、算例 `configs/dem_s_pipe_2d.yaml`。
  **退役条件**：3D/ax 解析壁面或耦合模式下的壁面投影接通后，同步更新
  `docs/design/multiphysics-capability-matrix.md` 的对应格子与本文边界句。

- **refactor(dem)**: DEM 从 `src/LBM/DEM/` 物理分离为顶层包 `src/DEM/`（与 `src/LBM`
  平级），CLI 入口 `python -m LBM.DEM` → `python -m DEM`。**为什么**：DEM 是独立颗粒
  子系统，不应寄生在 LBM 包内；唯一允许 import LBM 的仍是 `DEM/_couple.py` 桥，
  `LBM.config.load_config` 仍是唯一 YAML 入口，`demModel` schema 不变。**改动**：
  9 个模块 `git mv`；包内/validator/loader/gates/tests/脚本的 import 与 Role/Callers
  头全部改 `DEM.*`；`tests/dem/decoupling.py` 扫描路径改 `src/DEM`、禁止前缀改 `DEM`；
  `scripts/select_tests.py` 新增 `src/DEM/ → dem` 道；`module_role_inventory` 与
  `module_role_header_audit` 纳入 DEM 包；dated 日志/报告按 R72 仅加指路横幅不回写正文。
  **验证**：`python -m DEM -c configs/dem_freefall_2d.yaml --steps 5` exit 0（4 粒子，
  Taichi 1.7.4 CPU x64）；decoupling 门 self_check 11/11、scan_package pass（4 核心文件）；
  `module_role_inventory --check` 59 模块全带 Role:/Callers:。本机无 GPU，GPU 与
  LBM-only vs 耦合倍数的实测见 `tests/docs/experiments/dem_coupling_perf_probe_2026-12-01.md`。
  收尾复核（`tests/docs/experiments/dem_verify_dev_2026-12-01/verification_summary.md`）：lint 与静态门全
  exit 0；`DEM_GATES=1 pytest tests/dem -q` 54 passed / 4 deselected；23 门两轮 coverage 23/23、
  读数逐位一致；纯 DEM CLI 与 LBM 配置校验共用同一份 YAML；CPU 耦合两臂多窗口中位数 1.960×，
  GPU 按设计记 `unavailable`，不冒充测量值。

- **docs(structure)**: 整理 DEM 落地后的全局图景——README 的 `src/LBM/` 结构图补齐
  `DEM`/`DPM`/`particle1d`/`transport`/`sampling`，Format matrix 段新增颗粒子系统入口小表
  （明确 DEM 目前只交换动量，热/组分/热解未接），Validation 表补 DEM 门；
  新增 [`docs/design/multiphysics-capability-matrix.md`](docs/design/multiphysics-capability-matrix.md)
  作为「能力 × 格式 × 验证状态」总矩阵与 P0–P5 进展对照（实绩是 P0 与 P4 力学先落地，
  P1–P3 与在线热解未接）；`docs/INDEX.md` 挂链，并修正把 `design/README.md` 误标为
  设计契约索引的旧描述。**为什么**：DEM 落地后能力边界散在 README、规则书 L01–L23、
  各设计文档与实验报告里，「2D 能否跑 DEM+热解」要翻四处，且 README 目录树完全没有颗粒包。
  **旧行为 → 新行为**：无代码/公共接口行为变化，只补文档与索引；不宣称全量测试绿。
  **门**：`make lint`（语法 + ruff + doc-links）、`git diff --check`；
  DEM/粒子读数仍按各自台账绑定的提交引用：23 门 `develop @ 1c46938e0`
  （`tests/docs/experiments/dem_validation_benchmarks_2026-12-01.md`）、pytest 腿 `c64591c84`
  （`tests/docs/experiments/dem_round4_pytest_sync_2026-12-01.md`）；当前树 `6bed5cc16` 未重跑门。
  **退役条件**：热/组分耦合通道接通后，矩阵中对应 ✗ 与本文小表须同一次改动更新。

- **fix(dem)**: pytest 腿同步 round-3 判据，并补齐全量快道的判决读数。**旧行为 → 新行为**：
  ①`tests/dem/test_dem_collision.py` 的摩擦饱和腿仍在读已删除的 `cap` 键、按 `dv_t` 与 `cap` 比；
  现在按门记账量断言——`cap_velocity>0`、`j_n>0`、`|j_t/j_n − μ| ≤ 0.08μ`（与 `friction_ratio`
  同口径）。②无摩擦腿写死 `|dv_t| ≤ 1e-4`；现在按文档的两项容差
  `SLIP_FLOOR + v_n·v_t·t_c/(2R)`，并把两项都断言住（2D `dv_t=1.868e-3`、几何项 7.782e-2）。
  ③耦合记账腿写死 `n_particles == 8`；门缺省是 2×2 颗粒格（4 颗），改为 `== 4`。
  **为什么**：三条腿与门判据不同源，「门绿、pytest 红」会让下一个人按 pytest 判错或按旧键改门；
  `cap` 键已在摩擦门重写时删除、8 颗是旧算例残留（R86/R63）。**读数**：
  `DEM_GATES=1 python -m pytest tests/dem -q` = 54 passed / 4 deselected / 0 failed（153.93 s，exit 0）；
  全量快道 `pytest tests -q --tb=short -m "not slow"` 在本机 49 min / CPU 2933 s 处 exit
  `-1073741819`（R60 同进程多求解器 access violation **复现**，与 round-3 同一模块、同一栈）；
  R60 规定的串行 runner 只推进到 12/545（7 PASS / 1 FAIL / 4 SKIP，FAIL 为未跟踪文件、非本交付）
  ⇒ 全量完整读数在本环境不可得，分层账见
  `tests/docs/experiments/dem_round4_pytest_sync_2026-12-01.md` §3.2–§3.3。
  **门**：上两条命令；门级判决仍以 `python -m tests.dem.run_benchmarks --isolate`（23/23 门，
  `tests/docs/experiments/dem_round3_fix_2026-12-01.md`）为准，本轮不改物理、不动门判据。
  **退役条件**：G3 若改用 `j_t/j_n` 之外的量记账，需同步改这两条腿；`gate_coupling` 的缺省颗粒
  格若变更，需同步 `n_particles` 断言。

- **fix(dem)**: 闭环上一轮复核打回的 5 处「判据文本 vs 实现」偏离（本轮不改物理，只让配置键、
  门判据与文档三者对齐）。**旧行为 → 新行为**：
  ①`demModel.timeStep.substeps` 原来是死键（解析并存入 `DempModel`，`DEMSystem._substeps()` 从不读它）；
  现在 `auto`/`0` = 稳定性地板 `ceil(dt/(0.05·2π√(m_min/k_n)))`，正数只许**更细**，低于地板
  `ValueError` 点名键与地板值。②G5 已有注册判据 `max_overlap_rel ≤ 0.02` 但实现里没有这个量；
  现在 `_metrics.max_pair_overlap` 逐对算最坏相对重叠并进 metrics，`gate_packing` 增该 `bound` 腿。
  ③G5 的 settled 原来按 `len(runs)-1` 判（与文档「每档」不一致，且 `μ=0` 按构造爬流永不静止）；
  现在只要求**每档 `μ>0`** 静止（`settled_friction_legs`），`μ=0` 只判孔隙率，无 `μ>0` 腿直接
  `ValueError`。④G3 `μ=0` 容差文档只写 `1e-4`，实现用几何允许量（2D 7.8e-2）；现在统一为
  `SLIP_FLOOR(=1e-4 m/s) + v_n·v_t·t_c/(2R)` 两项，两项都进 metrics。⑤canonical 证据原来只覆盖
  10/23 门且无同名 JSON；现在 runner 头部/JSON 自带 `coverage`（`23/23 (complete)`），`--out`/`--json`
  默认同名同日期，任一跑都能被 `dem_gate_determinism_compare.py` 逐位比较。
  **为什么**：这五处每一处都能让「绿」失去意义——死键让配置变成谎话（R16），缺腿让注册判据无法执行
  （R63），判据/文档不一致会让下一个人按文档把 2D 判红，覆盖度 10/23 的「23 门全绿」是空命题（R62）。
  **读数**（`develop` @ `1c46938e0`，三轮 `--isolate` 逐位相同，含最终树 run 3）：23 门 0 FAIL / 0 SKIP；
  packing 2D `max_overlap_rel=2.386e-3`、3D `2.598e-4`（上界 0.02，余量 8.4×/77×），
  `settled_friction_legs=2/2` 两维；`μ=0` 腿 `dv_t` 2D 1.868e-3 ≤ 7.792e-2、3D 4.580e-4 ≤ 2.109e-3。
  **门**：`tests/dem/run_benchmarks.py --isolate`（canonical 读数
  `tests/docs/experiments/dem_validation_benchmarks_2026-12-01.{md,json}` 与 `_run2`，
  汇总 `tests/docs/experiments/dem_round3_fix_2026-12-01.md`），新增 `tests/dem/test_dem_substeps.py`；
  `tests/dpm` 全绿（4 passed / 2 deselected）；改动面快道选集（`tests/dem` + `tests/dpm` +
  config/no-shadowed 门，串行 runner = 19 PASS / 2 SKIP / 0 FAIL）与 lint 三件套读数见
  `tests/docs/experiments/dem_round3_fix_2026-12-01.md` §7。**退役条件**：`substeps` 的稳定性地板公式随接触模型
  （Hertz-Mindlin 的 `k(δ)`）重标定后，改由接触模型自己报告 `t_c`；`max_overlap_rel` 若改为按
  接触对分布判（P99 而非最坏对），阈值需重新预注册。

- **fix(dem)**: `set_wall_bc("none")` 现在真的关掉盒面钳位。旧行为 → 新行为：位置钳位块
  （`src/LBM/DEM/_core.py`）无条件执行，`wall_mode` 只写不读，`none`/`open` 与 `project` 完全等价；
  现在整块包进 `if self.wall_mode[None] == 1:`，`project`（缺省）逐位不变，`none` 让颗粒离开域。
  **为什么**：耦合门 `ledger_residual` 长期卡在 0.844，实测根因是 0.1 m/s 的颗粒飞出盒面后被
  `e_rest = 0.9` 弹回 −0.09 m/s，把 7.5e-4 kg·m/s 的动量记进 `dp_particle`，而流体侧只有 1.05e-9；
  这不是取舍，是「设了等于没设」的静默回退（R16）。修好后 `booked_residual` 1.0 → 5.7e-11、
  `ledger_residual` 0.844 → 8.6e-4。**门**：`tests/dem/` 的 coupling / coupling-control / packing
  （`DEM_GATES=1 python -m tests.dem.run_benchmarks --isolate`，读数
  `tests/docs/experiments/dem_round2_fix_2026-12-01.md`）。**退役条件**：颗粒改用真实几何壁面
  （STL/IBM 级）时，本开关改为按面清单选择，不再有全域布尔。

- **fix(dem-gates)**: 修正五处门自身缺陷，使 3D 四门与堆积门可信。①接触门按维度取步长
  `_pair_dt = min(dt, t_contact/80)`：3D 球质量是 2D 圆盘的 `(4/3)r` 倍，同 `dt = 5e-7` 下每次接触
  只有 16 帧（2D 622 帧），e 偏低 0.04、法向冲量高 10%。②`contact_window` 只数 `dist ≤ 2r` 的帧
  （旧实现把「漂移出 1% 带」也算作接触），并新增下界 `contact_resolved ≥ 0.25·t_contact`。
  ③`coupling-control` 自行调 `ensure_taichi()`：它原先不调 `_begin()`，在 `--isolate` 的新进程里
  报 `TaichiRuntimeError: Cannont create field, maybe you forgot to call ti.init() first?`。
  ④`gate_packing` 所有腿统一 `seed_shift = 0`：按腿号挪 seed 让三条腿的初始装料不同，`diff_1` 里
  混着重排噪声（同 seed 实测两腿 `eps` 逐位相同 0.799655）。⑤`gate_coupling` 的算例从
  64×64/`dt=1e-6` 缩到 16×16/`dt=1e-4`（单格源 7e-9 落在 f32 力槽地板 `eps(0.1)=7.5e-9` 之下，
  且 64×64 的流体动量本身带 1e-9 噪声），并加 `booked_residual` 腿把「DEM 记账」与「力学交换」
  分开证。**为什么**：7 项失败里有 4 项是门量错了东西、1 项是门没初始化、1 项是初始条件不可比。
  **门**：`tests/dem/run_benchmarks.py --isolate`，23 门 0 FAIL 0 SKIP。**退役条件**：
  `_pair_dt` 的 80 帧/接触在接触模型换成 Hertz-Mindlin 后按新刚度重标定。

- **feat(dem)**: 新增 Taichi DEM 颗粒子系统 `src/LBM/DEM/`：`DEMSystem` 用**单个** `@ti.kernel` 推进
  （速度 Verlet：kick-drift + 后踢），法向 linear spring-dashpot（阻尼比由恢复系数反解，`e=1` 时严格
  弹性）、切向 Cundall-Strack 增量 + 库仑上限、均匀网格 cell list 邻居、投影壁面、npz checkpoint；
  `NullCoupler` / `LbmCoupler` 两档耦合，后者经 `lb.dem` + `lb._has_dem` 把颗粒冲量写进
  `momentum_src`，由 `LBM2D/_flow.py` 与 `LBM3D/_evolution.py` 的 `dem_force` 槽位注入。
  `demModel` 是**闭集**：`src/LBM/config/_dem_loader.py` 逐键校验，`_config_validator._validate_dem_model`
  在 `--check-config` 阶段报错；`run/runner.py` 在 `demModel` 存在时每流步推进一帧 DEM 并可选写
  checkpoint；`python -m LBM.DEM -c <yaml>` 是纯 DEM 单文件入口。
  **旧行为 -> 新行为**：此前仓库没有任何颗粒接触/壁面/耦合实现（`git grep -n demModel` 全仓 0 命中，
  `src/DPM/` 只剩 `__pycache__`），颗粒相只能靠 DPM 的单向拖曳近似；现在 DEM 是独立子系统，核心模块
  （`_core`/`_contact`/`_neighbor`/`_io`）不 import 任何求解器，只有 `_couple.py` 同时看到两边。
  **为什么**：LBM-DEM 热解需要真正的颗粒相；把接触力学与 LBM 解耦，接触/壁面/checkpoint 才能在**没有
  流场**的情况下独立判红，而不是被求解器的有限性门遮住。
  **门**：`tests/dem/`（`run_benchmarks.py --isolate` 逐门子进程；pytest 侧物理门 `DEM_GATES=1` opt-in，
  因为 kernel 崩溃会 abort 整个进程）。读数见
  `tests/docs/experiments/dem_validation_benchmarks_2026-11-30.md`。
  **退役条件**：`--isolate` 连续一轮全绿后可移除 pytest 的 `DEM_GATES` opt-in；Hertz-Mindlin 接触上线
  并在新模型下重标定 G2/G3 后，可退役 linear spring-dashpot 默认。设计契约见
  **二审修正（2026-12-01，打回后重跑）**：
  旧行为 -> 新行为：`LbmCoupler` 原先把 `impulse*scale*lb.rho` 写进 `momentum_src`，改为 `impulse*scale`
  （槽位语义是**格点加速度**，`scale = dt_frame/(rho_f*dx^(d+1))`），并新增 `attach(dem)` 钉住
  `dt_frame == lb.dt`、`impulse_floor()` 报出 f32 地板。为什么：多乘一个 ≈1 的格子密度掩盖了量纲错误，
  而 f32 槽位对 `O(1e-11) kg*m/s` 的冲量会直接吃掉（上一轮 `dp_fluid ≡ 0` 的两个根因之一）。
  同时给 `LbmCoupler` 补 `@ti.data_oriented`（缺它时首次 `_flush_kernel` 抛 `TaichiSyntaxError`）、
  把 `_contact.contact_forces` 的 27 格静态展开改成运行期单层循环（3D 首次 step 由 >120 s 降到 15.5 s）、
  `build_cells`/`pair_force` 改原子累加、力矩杠杆对 j 取 `r_j`。退役条件：耦合台账门在 1000 帧腿上
  `ledger_residual <= 2e-3` 转绿并保持一个发布周期。
  **门**：`tests/dem/`（pytest 默认 opt-in，`DEM_GATES=1` 打开）+ `tests/dem/run_benchmarks.py`；
  本轮读数 `tests/docs/experiments/dem_verification_round2_2026-12-01.md`。

- **feat(dem-verify)**: 新增 DEM 颗粒子系统验证套件 `tests/dem/`：解析 oracle（自由落体/恢复系数对/
  接触时间/固体测度/床层孔隙率/Stokes 阻力/旋转衰减）＋纯函数判据（`Check` 四类 kind）＋9 道验收门
  （自由落体、对心碰撞、斜撞 Coulomb 上限、壁面投影穿底、堆积孔隙率随摩擦单调、双向动量记账、
  单向不反作用、checkpoint 往返、静态解耦）＋2D/3D 单文件 YAML 算例（`tests/dem/cases/`）＋
  隔离子进程证据跑步器 `tests/dem/run_benchmarks.py`。**旧行为 -> 新行为**：此前 DEM 没有任何验证入口，
  DPM 的双向耦合测试只断言符号；现在每道门都带解析参考、容差与「判据有牙」自检，并写出
  branch/commit/解释器版本的证据表。**为什么**：DEM 是与 LBM 解耦的独立子系统，接触力学、壁面投影与
  动量记账的正确性无法由求解器自身的有限性/位级门覆盖。**退役条件**：`DEMSystem.step` 的 Taichi
  scalarize 断言修复后 `run_benchmarks.py --isolate` 全绿，可移除 pytest 的 `DEM_GATES` opt-in。
  设计契约见 `docs/design/dem-module.md`。

- **feat(particle1d)**: 新增离线 P0 颗粒内 1D 热解模型 `src/LBM/particle1d/`（纯 NumPy，球坐标有限体积 +
  后向 Euler + Thomas，无量纲坐标 `xi = r/R`；Arrhenius 固相消耗、挥发分质量账、表面辐射；不建 Taichi 对象），
  配套判据注册表 `scripts/experiments/lbdem_cases.yaml`（25 算例 / 68 判据 / 12 个锚点，版本
  `lbdem-2026-11-30-r4`）与判官 `scripts/experiments/lbdem_acceptance.py`（`--validate` / `--selftest` /
  `--judge` / `--emit-template` / `--list`；exit 0/1/2/3 = PASS/FAIL/NO TEETH/VOID）。**旧行为 -> 新行为**：
  此前 `src/` 无颗粒内求解器，颗粒内部只能用 0D 等温或全求解器解析；现在可离线算单颗粒瞬态温度/组分/转化率，
  V1.1–V1.6 判据先于读数登记并已全 PASS。**为什么**：为 P1 在线 DPM 热耦合提供独立 oracle，避免把耦合误差
  算成模型误差。**门**：`tests/particle1d/`、`tests/core/test_lbdem_acceptance.py`（fast 道）；Park 对标两条腿
  证据在 `tests/docs/experiments/particle1d_park_sweep_2026-11-30.md`、
  `tests/docs/experiments/particle1d_park_replay_2026-11-30.md`。**退役条件**：P1 接管在线后本模块降为 oracle，
  V1 判据仍由它出数。

- **feat(2d/ax)**: 边界热统一——`geometry.<zone>.fixedWall` 从 3D 推广到 **LBM2D / LBM_ax**，并给 2D 补齐 3D B1 的 `solid>=1` 固壁⇄气格面通道（此前 2D 纯固壁对气体绝热）。**旧行为 -> 新行为**：2D 的纯固壁（`solid>=1` 且非 `fixedWall`）与相邻气格现在按 `h=2k_g/dx` 解析交换，两侧同一 `analytic_exchange_heat` 反号记账（3D/ax 的 B1 口径）；普查无此类面则整支不 launch（逐位不变）。`fixedWall` 在 2D/ax 是新增能力（此前 loader 对非 3D 直接 raise “only implemented for the 3D solver”），语义与 3D 相同：域内 `solid>=1` 格钉在 Kelvin 值、每宏量步重盖章、气侧按共享面数注解析水库通量、面通道排除墙格。**为什么**：三格式同一角色同一道算术（R13），且用户要求边界热三格式一起完善。**门**：`tests/scalar/test_2d_solid_face_heat.py`、`tests/scalar/test_2d_fixed_wall_stamp.py`、`tests/axisym/test_series_fixedwall_ax.py`、`tests/core/test_fixed_wall_temperature_flag.py`（扩三格式契约）；3D 的 `test_3d_solid_face_heat.py`/`test_3d_fixed_wall_stamp.py` 回归绿。**退役条件**（2D 面通道）：面通量改按 R88 解析接触面积记账（现按 `dx²`/单位深度），与 L19 面加权同时重核。
- **feat(thermal)**: 新增 `thermalPropertiesSolid.interfaceConductance: gas|series`（OI-15，串联热阻）。**旧行为 -> 新行为**：缺省 `gas` 与旧算术逐位相同（只含气侧半格，`h=2k_g/dx`）；`series` 把固相半格热阻加入分辨固壁面的界面导热，`h = 2*k_g*k_s/(dx*(k_g+k_s)) = h_gas/(1+k_g/k_s)`（`k_s` 取该格自己的 conductivity，含 `solidK`/Rosseland，随 char 化下降）。ax 的 `flowProperties.solidInterfaceH>0` 是显式数值覆盖、优先于 `series`（同配打印信息行）；非法取值点名 raise，`--check-config` 报 error。**为什么**：气侧半格对低导热 char 会高估界面换热 1/3~2/3（§5.65.2），先把「是否加固相半格」变成显式、可审计的开关；不改变任何缺省算例。**门**：`tests/core/test_thermal_series_interface.py`（fast：调和恒等、`k_s→∞` 极限、loader/validator）、`tests/scalar/test_series_interface_2d.py`、`tests/scalar/test_series_interface_3d.py`、`tests/axisym/test_series_fixedwall_ax.py`（slow：解析 booking、两侧逐位对消、升温、fixedWall 零双计）。**判据口径**：任何验收算例切到 `series` 前必须按 §5.65.3 重新预注册 C1/C2/t879，旧 `X=40.03/53.135` 不能直接对照；本改动未改任何验收配置。**退役条件**：若 Q1/Q2 证明串联热阻不是主因，删开关回 `gas` 单臂。


- **audit/design**: P-DRY 判决（审计 §5.293 / design §8.76.65）：把 `D0_drying` 速率常数 120.0 砍到 0.12
  （干燥 ×1/1000，腿 `runs/_dryoff60`）后 60 s **表面 +12.76 K**（726.07 → 738.83，与实测 737.0 只差 +1.8 K）而
  **球心只 +0.95 K**（337.39 → 338.35）⇒ 干燥潜热**不是**中期内部赤字的机制（P-DRY-A FAIL、否证腿 P-DRY-X
  FIRED），它整体作用在外壳。同时记账：参考 `of3d/ofax` 的 `mass_yields.csv` 是**干基**（无 moisture 列），我们的
  验收腿是 `wet21p4` ⇒ 「我们 vs 参考」混着 ~13 K 的配置差异，登记 OI-75 并预注册 P-DRY2（`moisture 21.4 → 0`
  的同键 60 s 对照，新增 `configs/park6_3d_2026-11-01/parity/T879_3d60_drybase_wet0.yaml`）。配套读数：
  r<8 mm 核心 60 s 净导热流入 **6.46 W**（抬 26 K 只需 0.6 W，§5.290）⇒ 功率不是瓶颈；OI-74 热电偶套管「简单
  分流」被自己否证（偏差 60 s +13.8 K、78 s 穿零、150 s −67.4 K，而梯度全程 296–369 K，§5.291）；60 s 三个模型
  球心挤在 337–354 K、实测 368 K 是唯一离群点（§5.292）。
- **design/tools**: B2 is closed by analysis before any code (design 8.76.63.1-8.76.63.4): a pure redistribution
  cannot fix a same-sign deficit on every probe (60 s surface -10.9 K and centre -30.6 K are both cold, and the
  secant slope of the B1 arm, -29.64 K/mm at the surface vs +12.98 K/mm at the centre, shows it is a conserving
  transport), so the family is SUPERSEDED-BY-ANALYSIS. Two remaining candidates registered: OI-71 (reaction heat
  routing, `_route_reaction_heat` in src/LBM/common/_reaction_base.py:429-471 sends every reaction heat to TS
  whenever the cell holds solid, so gas-phase `tar => char`/`tar => syngas` heat never reaches the gas) and OI-72
  (`gasAbsorbedFraction` defaults to 0, so the gas does not absorb band radiation while of3d's interior gas runs
  +6.81/+15.66 K hotter than its solid). New tool `scripts/experiments/gasphase_heat_bound.py` bounds OI-71 at
  0.214 J of standing tar at 60 s (2.14 J at 10x), two orders below the ~45 J the interior needs => OI-71 is a
  bookkeeping issue, not a temperature lever.
- **audit/design**: char-shell profile read from the 60 s / 150 s 3D frames (audit 5.287): the species book is exact
  (sum of all `specie_*_S` / `solid` = 1050.0000 in both frames), char/(char+wood) is 0.92 % at 60 s (no cell above
  Y_char 0.3, max 0.174 in the outer 0.3 mm) and 19.9 % at 150 s (Y_char > 0.5 over 3826 cells, depth -2.34..-0.04 mm).
  That maps one-to-one onto the depth inversion of audit 5.286 (3.48 mm at 60 s, 1.02 mm at 150 s) and turns B2 into a
  derived one-parameter family instead of a search: design 8.76.63 pre-registers
  `kappa_eff = kappa_w + (kappa_c - kappa_w) * Y_char` with `d_w = 3.48 mm` (287.4 1/m) and `d_c = 0.5 mm`
  (2000 1/m), criteria B2-A..D, bit-identical leg B2-P1 and a dose-preservation leg B2-P2; new OI-70 requires any
  run-time change of the radiation deposition book to be accounted in the same step (otherwise the Q4 balance
  `dE = q_in + H_out` is polluted). No src change: OI-70 must land first.
- **audit**: per-shell gas-solid exchange on the 879 K 3D arm (audit 5.286.1 addendum): the exchange product is
  1.94e5 W/m3K against the reference OI-55 value 2.0e5, yet the interior shells exchange only +0.14 W (0-4 mm)
  and +1.60 W (4-8 mm) at 60 s while the 11.5-12.7 mm shell is a -12.15 W sink; the interior gap is -2.3..-2.8 K
  where of3d runs +6.8..+15.7 K. Scaling argument: 0-8 mm holds ~1.5 J/K, so an interior source of 3-4 W instead
  of 1.7 W would move that region +70..+100 K in 60 s, i.e. enough for the -30 K deficit without deepening the
  deposition. Consistent with audit 5.226 / OI-57 (gas is a conduit); what is new is the shell-level power split
  and the O47g1 counterfactual (10x weaker `exchangeCoef` moves the gap to -9.7..-26.3 K and leaves the centre
  temperature at 529.82 vs 529.51).
- **audit**: `B1` (deposition depth 1.0 -> 2.0 mm with `kappa*t` conserved) judged **NOT ADOPTABLE (3/6)**:
  `B1-A` PASS (+22.83 K, the 60 s interior-excess target), `B1-B'` FAIL (outside [+25, +55]),
  `B1-P3` FAIL (150 s centre 550.54 vs measured 530.00), `B1-S` FAIL (surface offset +26.68 vs base
  +13.24); the dose and 60 s stored-energy legs (P2a/P2b) pass, so the arm did exactly what it promised and
  still fails. Inverting the two-point response gives the required depth per window: 3.48 mm (60 s centre),
  0.63 mm (60 s surface), 1.02 mm (150 s centre), 0.02 mm (150 s surface) => no constant depth exists and the
  constant-depth family is **CLOSED** (audit 5.286, design 8.76.62, OI-69). A new gas-solid split table (audit
  5.286.1) shows our interior gas sits at -0.3..-8 K relative to the solid where of3d runs +6.8..+31.3 K, and a
  10x weaker `exchangeCoef` (the O47g1 frame) pushes the gap to -9.7..-26.3 K without moving the centre
  temperature (529.82 vs 529.51), so exchange strength is not the lever either.

- **tool / audit**: `radial_conduction_reference.py` gains `--surface-csv / --centre-csv / --surface-col /
  --centre-col`, so the 1D spherically symmetric conduction bound can be driven by ANY pair of surface/centre
  series (both our probe CSVs and the reference probe tables, whose header lives in the `#` banner). Feeding
  each code its OWN surface history shows the of3d centre sits **+66.40 K above the pure-conduction bound** at
  120 s (mean 37.16 K) while ours sits +7.63 K (mean 8.52 K): the reference carries >=0.6 W of interior
  volumetric heating against our 0.2 W, so OI-67 was chasing a field our mechanism does not produce. Same
  instrument on three 783 K arms on disk gives the deposition-depth dial: 1 mm band 14.70 K mean excess, of3d
  47.26 K, 6 mm 60.61 K, 6 mm gain-aligned 89.02 K, i.e. the reference absorption depth is O(2-3 mm) against our
  0.7 mm hard shell (`kappa*t = 0.126`, `bandPasses 29.14` => 97.5 % of the band energy inside 0.7 mm, one
  eighth of the 5.6 mm mean free path). Pre-registered arm `B1` (design 8.76.61) changes only
  `bandThickness 0.0020` + `bandAbsorption 63.0` so `kappa*t` and hence the dose are conserved by construction.
  Audit 5.284 / 5.284.1, design 8.76.61, OI-67 supplement, new OI-68.
- **tool**: `solid_power_parts.py` gains `--eps-udf EXPR` and a loud WARN when a frame carries a uniform 1.0
  `TS_emissivity`. The axisymmetric chain applies the emissivity UDF at source time (`_emissivity_local`) and
  leaves the field at its seed value, while the 3D chain refreshes the field, so reading the field alone gave
  ax eps = 1.0 vs 3D eps = 0.889 and a phantom 7.4 % P_rad gap (audit 5.277.1). Gate
  tests/misc/test_solid_power_parts_eps_udf.py (3 legs: the UDF must override the field by exactly its ratio,
  the uniform-field warning must name audit 5.277, a non-uniform field must stay silent).

- **audit**: P-T8 judged **a PASS, b/c FAIL, falsifier fired, OI-66 CLOSED as a tool artefact**. The radiative
  dose is format-identical to 15 digits (sum rad*V = 1.975278e-06 m2 on both 60 s frames) and the 7.4 % P_rad
  difference is entirely the emissivity SOURCE; after the fix the 60 s book reads P_rad 32.3116 vs 33.9684 W,
  net 22.2583 vs 21.6100 W (-0.65 W, -2.91 %) and dE +19.44 J (+1.01 %), so the earlier "3D gets 5.2 W less
  input yet stores the same energy" was an artefact. Errata on audit 5.274.3: P_rad and P_exch are
  temperature-weighted, so they cannot support input-to-temperature inference at different temperatures; the
  per-band b/c criteria are demoted to diagnostics (ax carries the whole dose on ~54 ring cells, 3D on ~3500
  shell cells, so a band ratio is not a comparable quantity). P-T9 registered in design 8.76.58 (per-cell
  surface-shell energy balance 30->60 s, criteria a/b/c and falsifiers A/B). Audit 5.277, design 8.76.57.1.

- **audit**: the 3D surface surplus (+12.509 K at the same probe depth, 0.2 mm, solid fraction 0.065) lives in
  the 0-3 mm shell and tracks the adjacent gas (+11.6 K), not the radiation book: the equal-depth axial profile
  runs -2.154 / +1.849 / +10.505 / +12.509 K at 3.7 / 2.7 / 1.7 / 0.2 mm depth while the centre agrees to
  1.76 K, and both formats are wall-heated gas columns (3D 845.76 -> 875.20 K, ax 810.818 -> 879.000 K) whose
  wall temperature and wall distance are identical. E-P1 therefore decomposes as +12.5 K box artefact + 0.7 K
  physics, which is why the ax arm reads -0.734 K. Audit 5.270, design 8.76.51 (P-T2 pre-registered), OI-65.

- **config**: `T879_3d60_dx1p0_wall_grad_wet21p4.yaml` -- a 60 s 3D diagnostic arm identical to the 3D wet leg
  except that its four lateral thermal BCs are `zeroGradient` instead of `fixedValue 879.0`; it tests whether the
  box side walls carry the shell offset and is explicitly not an adoptable arm.

### Added
- **tool**: pt2_judge.py judges the P-T2 arm mechanically -- it reproduces the registered baseline (726.066 / 337.394 / 707.373 / 857.695 K) or refuses with NO TEETH when the parent frame drifts by more than 0.01 K, then applies criteria a-d and falsifiers F1-F3 (exit 0 CONFIRMED, 1 other, 2 NO TEETH). Gate tests/core/test_pt2_judge.py 8 legs.

- **audit**: P-T2 judged **CONFIRMED but worth only 29.5 %** -- with the four lateral thermal BCs switched to
  `zeroGradient` (60 s, one thermal cycle) the surface falls 726.066 -> 720.566 K (-5.500), the centre 337.394 ->
  335.893 (-1.501), the shell gas 707.373 -> 689.565 and the near-wall gas 857.695 -> 765.966 (the latter proves
  the BC landed). All four criteria pass and no falsifier fires, yet the same-instant ax surface is 707.431 K
  against 3D 726.066 (+18.636), so box wall heating explains only 5.5 K. The gas-to-surface gain is just 0.31, so
  the 11.6 K shell-gas difference at 150 s is worth 3.6 K, leaving the flow topology (thin annulus vs wide box)
  as the leading candidate; P-T3 pre-registered in design 8.76.52. Audit 5.271.
- **audit**: P-T3 judged **NOT TOPOLOGY** -- dropping the inlet from 0.01 to 0.002 m/s moves the 60 s 3D
  surface by +0.706 K and the ax surface by +0.690 K, so the cross-format gap goes +18.635 -> +18.652 K
  (change 0.016 K) and the "both formats shifted together" falsifier fires. A five-fold inlet change is worth
  0.7 K in either format, so the surface balance is radiation plus solid conduction, not through-flow; with this
  the last of the three candidates left by P-T2 is gone. The same-instant energy book then localises the
  18.6 K inside the solid: the first millimetre receives 27.124 W (ax) against 27.101 W (3D), 3D loses MORE to
  the gas (-11.44 vs -10.05 W), total stored energy is equal (1921.8 vs 1920.4 J), yet the 3D surface reads
  +18.6 K hotter; that shell is only ~4 % of the solid mass, so the difference must be internal redistribution.
  P-T4 pre-registered (design 8.76.53) as an equal-depth profile plus per-band conduction read on the existing
  frames. Audit 5.272, tool scripts/experiments/pt3_judge.py with gate tests/core/test_pt3_judge.py.
- **audit**: P-T4 judged **NEGATIVE on local conduction** -- the pole-column face flux across the surface cell
  is -27810.9 W/m2 in 3D against -27817.4 in ax (ratio 1.00), so the staircased partial-volume cells do not
  conduct less, and the equal-depth profile at 60 s is resolution-limited (8 ax cells per 0.25 mm band, +-8 K
  scatter with flipping sign) so it is NOT JUDGEABLE. What actually differs is the surface cell solid fraction:
  0.0930 (3D) against 0.1488 (ax), and across the three 3D 60 s arms it tracks temperature monotonically
  (720.57 K -> 0.1046, 726.07 -> 0.0930, 726.77 -> 0.0914). That field evolves with conversion (3D dry
  0.4161 -> 0.0627; ax wet 0.4082 -> 0.1488 -> 0.0654), so the 18.6 K is the amplified image of the 5.5 K wall
  seed through a temperature -> conversion -> solid -> capacity feedback with a gain near 474 K per unit solid
  fraction (3.4x amplification). Consequence: the 3D E-P1 surplus is not an independent physical difference and
  cross-format surface readings cannot judge a few-K effect at 879 K. P-T5 pre-registered (design 8.76.54) as an
  insulated-wall plus epsT arm testing superadditivity. Audit 5.273.
- **audit**: P-T5 judged from the already-run insulated-wall arm (runs/_t879wallgrad is the b07 chain with four
  lateral walls set to zeroGradient and endTime 60, so no new leg). Surface 720.566 K (criterion <= 705 FAIL),
  solid162 0.1046 (>= 0.12 FAIL), centre 335.893 K (marginal PASS), both falsifiers silent. The wall seed is worth
  only 5.500 K = 29.5 % of the 18.635 K gap and the two seeds do not superadd. The remaining 13.1 K is not an
  energy difference: at 60 s the 3D net input is 21.45 W against 26.63 W in ax (3D gets 5.2 W less) while the
  stored energy is 1921.769 against 1920.387 J and the volume-average temperature 537.4 against 535.1 K, yet the
  surface differs by 13.1 K and the centre by only 0.7 K, so the difference is radial profile shape (3D flatter).
  Errata recorded for 5.273.5 and design 8.76.53.1: the amplification figure applies to 30 % of the gap only,
  because 474 K per unit solid fraction is a differential gain inside the 3D arm family and is not a
  decomposition of the gap. New OI-66 (3D energy book short by 5.2 W while storing the same energy; staircase
  surface cells suspected) and P-T6 pre-registered (does one solid(T) relation serve both formats). Audit 5.274.
- **audit**: P-T6 judged **NOT JUDGEABLE** at 1 mm (the registered 0-2 mm / 0.25 mm partition holds only two
  cells per format, so the eight bands do not exist; the criteria are kept unchanged rather than relaxed to two
  bands). The full radial profile at 60 s through the sphere centre still yields two hard facts. First, the
  conversion law has no format difference: the solid fraction differs by at most 0.0031 beyond 2.2 mm depth and
  0.0002 beyond 4.2 mm, so the branch worried about in 5.274.5 is closed early. Second, the temperature offset
  decays with depth and crosses zero near 7 mm (+13.5 K at 0.2 mm, +10.2, +8.3, +6.2, +4.2, +2.4, +1.1, +0.1,
  then -0.5 and -0.9 K at 12.2 mm), so the residual 13.1 K is a boundary-layer-scale difference of about 7 mm
  rather than a domain-wide energy difference (the volume-average temperatures differ by 2.3 K). Combined with
  the equal local conduction flux (5.273.3) and the 5.2 W book shortfall at equal storage (5.274.3), only two
  candidates remain: the surface-shell exchange-area-to-solid-volume geometry, and the OI-66 book omission.
  P-T7 pre-registered to test the geometry route with zero new legs. Audit 5.275.
- **audit**: P-T7 judged by falsifier A -- the surface cell exposed-area-to-solid-volume ratio is 9217.5 1/m in
  ax against 9556.3 1/m in 3D, a 3.7 % difference that can explain at most 2 K of the 13.1 K gap, so the geometry
  route is out and the residual goes to OI-66 (the 3D energy book). The pointer is the per-band radiation split
  at 60 s: the depth<0 band carries 4.842 W in 3D against 9.560 W in ax (a factor two) while the 0-0.5 mm band is
  15.948 against 14.996 W (+6 %), so the first-millimetre total agrees and only the band bookkeeping differs. With
  this all five physical explanations of the cross-format surface offset are closed (local conduction ratio 1.00,
  inlet, wall seed 29.5 %, conversion law identical, geometry 3.7 %), leaving bookkeeping or an actual dose/book
  discrepancy, which P-T8 tests by recomputing per-cell absorbed radiation from the frames. Audit 5.276.
### Added

- **audit**: P-T1 judged **CONFIRMED** -- the ax b07 win line (drying Ea 40k, temperature-dependent
  emissivity, 0.7 mm equal-gain band) transfers to the 3D 1.0 mm wet leg: surface 839.243 K against a
  registered 836.178 (+3.065, band 12), centre 529.510 against 526.606 (+2.904, band 10), m/m0 0.47136
  (-0.01996, band 0.02), X_wood 65.507 % (+1.657 pp, band 3), no falsifier fired. E-P2 -0.490 PASS and
  E-P3 +0.0104 PASS; E-P1 +13.243 FAIL and E-P5 -20.12 pp. The centre history is format-independent to
  2.6 K in every window while the 3D surface runs 11.6-18.6 K hotter after 40 s, i.e. the gas-side
  offset of audit 5.268, and the conversion gap is only 0.54 pp, so the E-P5 deficit is absolute
  calibration, not discretisation. Audit 5.269, design 8.76.50.

- **fix(tools)**: `solid_mass_history` silently rebased m/m0 and X_wood on the oldest surviving frame
  when the t=0 frame had been pruned by the segmented driver (0.54545 / 58.49 % on
  runs/_t879wet21ea40kepsb07 against the true 0.47136 / 65.51 %). `baseline_of()` now raises naming the
  frame time and the `--m0` / `--wood0` escape hatch, and prints which baseline it used; `pt1_judge.py`
  gained the same flags. Gate `tests/core/test_solid_mass_history.py` 8 -> 9 legs (pruned leg must raise,
  override must rebase), `tests/core/test_pt1_judge.py` 11 legs.
- **audit**: the late 3D-ax surface gap (+10 to +13 K) is carried by the gas side, not by the solid
  radiation book -- the gross incoming term eps*sigma*sum(S/V)*T_amb^4*V is bitwise identical on both
  formats (66.8651 W, sum rad*V 1.975297e-06 m3), yet 3D nets +7.3378 W against ax +9.2909 W because its
  shell cells are hotter (812-863 K vs 838-856 K). The carrier is the shell gas: T_F 846.93 vs 835.30 K,
  shell conductance 0.5591 vs 0.3664 W/K, exchange -3.08 vs -5.29 W (whole-domain T_F 877.61 vs 866.53 K).
  So the L19 wall-area surplus does not enter as extra solid irradiation, and no dose key can cancel it.
  solid_power_parts.py gained `--tamb` (default 783.0, bitwise for the 783 K battery) plus V_solid and
  P_rad-per-solid-volume columns; cross-format per-band power densities are explicitly declared
  incomparable at 1 mm (ax has 16+18 cells in the first two bands). Audit 5.268, design 8.76.49.
- **audit**: 3D transfer survey -- the 0-20 s windows are format-independent (ax +17.49 / -15.99 vs 3D
  +18.37 / -15.43, centre rows bitwise equal), so the early-window failure is a model gap (OI-64), not
  discretisation; after 40 s the 3D box runs 10-13 K hotter at the surface with the centre within 0.94 K,
  the distributional form of the L19 wall-area gap. The epsT lever transfers (surface windows 0 / 0 /
  -2.23 / -10.14 / -22.65 / -17.09 / -12.22 K, versus -13.98 K per window on the ax wet arm). New 3D wet
  config `T879_3d150_dx1p0_wet21p4_ea40k_epsT_b0p7p29.yaml` with the P-T1 pre-registration (design
  section 8.76.48) written before the leg finished.

- **audit**: P-M17 (drying pre-factor x2) judged NOT ADOPTED -- the 0-10 s surface window moves 0.03 K while the
  centre drops 8 K (E-P2 broken at 10.25 K). The decisive result is compositional: the measured loss at 40 s is
  4.60 % of m0, larger than our entire water inventory 3.38 %, while the measured centre is still 310 K at 20 s,
  so the sink must sit on the surface (migration + evaporation) and not in the bulk. New tool
  `scripts/experiments/early_surface_budget.py` reverses the three measured slopes into an implied capacitive
  depth that is non-monotone (0.87 / 0.63 / 1.39 mm), so no fixed skin can follow. The 0-20 s windows are now
  registered as a model-form limit: audit 5.266, design 8.76.45.6 / 8.76.46, new OI-64 (supersedes OI-63).
- **audit**: P-M16 (constant surface absorptivity) judged NOT ADOPTED: eps 0.85/0.70 fix the 0-10 s surface
  window (+23.19 -> +14.52 / +5.76 K) but break the 10-20 s window (-13.90 -> -41.83 / -70.96 K). The measured
  5-10 s acceleration (18.0 -> 24.0 K/s) cannot be reproduced at any emissivity, so the whole surface-radiation
  family is exhausted and the residual early-time error points at the drying front (new OI-63). Two 20 s probe
  configs T879_pm16_eps085_20s / _eps070_20s; audit 5.265, design 8.76.43.


- 审计 §5.264 + 设计 §8.76.41：**P-M15（0.7 mm 等增益薄带）PARTIAL，但 E-P1/E-P2/E-P3 首次同时达标**。臂 `T879_r9_ax150_band1p0_p20p4_wet21p4_ea40k_epsT_b0p7p29.yaml`（bandThickness 1.0 → 0.7 mm、passes 20.4 → 29.14，等增益 G 0.974574，日志 0.974565）→ `runs/_r9axwet21ea40kepsb07`：表面 **826.734 K**（E-P1 +0.734）、球心 **527.748 K**（E-P2 −2.252）、m/m0 **0.47038**（E-P3 +0.00913）、X 64.97 %、水 7.90 %；表面末期两窗 **−0.48 / −0.31 K**（第一次几乎逐点对齐测量）。判据 a（−13.90 对 ≥ −12）/e（越 0.47 上界 4e-4）/f（表面出带 5 对 ≤ 4）差一点，否证 A/B/C 未触发。三轴交易结构：带越薄三点越准、0–10 s 过冲越糟（+16.22 → **+23.19**）。**决定停止自加轴**：把 OI-62 锚点、E-P4 判据形式、E-P7 是否全窗硬判据三项交操作者；下一通道登记为「表面壳热容/接触热阻」。
- 审计 §5.263 + 设计 §8.76.40：**P-M14（P-M13 + C2）两轴严格可加，E-P7 出带窗 14/14 → 7/14**。臂 `T879_r9_ax150_band1p0_p20p4_wet21p4_ea40k_epsT.yaml` → `runs/_r9axwet21ea40keps`：表面 **830.141 K**（预测 830 ± 4）、球心 **532.089 K**（531 ± 4）、m/m0 0.44822、X 67.47 %、残余水 7.17 %；14 条逐窗预测-实测残差**最大 +0.57 K**（其余 ≤ 0.28 K），表面 RMS 20.10 → 15.88 K。判据 a/b/e/f PASS、c（表面出带 ≤ 3，实测 5）/d（球心出带 ≤ 2，实测 3）FAIL，否证 A/B/C 未触发。设计记下**免测规则**（已单独量过的旋钮可按窗口相加，残差预算 ±1 K）；注册 **P-M15 = 0.7 mm 等增益薄带**（passes 29.14，k = passes·a_s·λ = 3.6716 不变）。**注册勘误**：初版误以为父腿还是 1.5 mm/12.5 passes，实测 1.0 mm/20.4 从薄带腿起就一直在（`:446-447`，日志 gain 0.974574），已在 §8.76.40.4 留痕。- 审计 §5.262 + 设计 §8.76.39：**P-M13（干燥 Ea 24100 → 40000、A 13.6 → 120，879 K 处解析配平）PARTIAL**。臂 `T879_r9_ax150_band1p0_p20p4_wet21p4_ea40k.yaml`（`runs/_r9axwet21ea40k`）：表面 844.224、球心 **535.919**、m/m0 **0.42341**、X 70.14 %、残余水 **6.56 %**；球心最佳相位 **+15.5 → +7.0 s**、球心 RMS 24.01 → **16.82 K**、末期球心窗 −7.74 → **+6.17 K**。判据 a/b/c/e PASS、d（40–60 s 球心窗 ≥ −18 K，实测 −24.92）FAIL，否证 A/B/C 未触发 ⇒ 相位轴四个点（Ea 24.1k +15.5 s / front2 +7.5 / front05 +4.0 但冻结 / Ea 40k +7.0 不冻结）连成一条线：**温度敏感性是相位杠杆且不冻结水分**。
- 审计 §5.261 + 设计 §8.76.38 + 新仪器 `scripts/experiments/phase_shift.py`（门 `tests/core/test_phase_shift.py` **5 passed**）：**球心误差的主体是相位**。湿腿球心最佳提前量 **+15.5 s**（RMS 24.66 → 8.53 K、七窗只剩末期出带），干腿只 +0.5 s ⇒ 滞后由干燥汇产生；P-M8/P-M10 把滞后压到 +7.5/+4.0 s 但冻结水分。**P-M12（k ×1.25）NOT ADOPTED**：球心 531.159 → **581.515 K**、X 78.00 %、m/m0 0.35385、末期球心窗 +41.71 K ⇒ 相位翻过头（−5.0 s）且转化率越界，与 §5.215 KDH 同型；相位灵敏度 −82 s / 单位 alpha。注册 **P-M13**（干燥 Ea 24100 → 40000、A 13.6 → 120 在 879 K 解析配平，新配置 `T879_r9_ax150_band1p0_p20p4_wet21p4_ea40k.yaml`），判据 a–e + 否证 A/B/C。
- 审计 §5.259 + 设计 §8.76.37.6：**P-M8 前向干燥判决 NOT CONFIRMED**。臂 `runs/_r9axwet21front2`（L = 2 mm）球心 531.159 → **539.850 K**、球心 RMS 24.01 → **18.36 K**、90–120 s 窗 −26.77 → **−10.48 K**，但末期窗 −7.74 → **+7.10 K**（翻号）；判据 a/c/f 未过、否证 A/B/C 全未触发。加权重潜热账（`_tmp/dry_band3.py`，旧账漏乘 w 会算出 969 J > 415 J）给出 30 s −5.214 W 对父腿 −6.643 W、积分 362.0/380.4 J ⇒ L = 2 mm 的权重剖面均值 0.4077，**是斜坡不是前沿**。注册 **P-M10**（L = 0.5 mm，陡度 26 倍；判据 a–f 不变 + g/h 两条位置判据 + 否证 D），新配置 `T879_r9_ax150_band1p0_p20p4_wet21p4_front0p5mm.yaml`。
- 审计 §5.258 + 设计 §8.76.37 + 新键 `chemicalProperties.moistureFrontLength`：**P-M8 前向干燥落地**（ax 独占，缺席逐位不变）。干燥速率乘 `w(d) = 1/(1 + d/L)`（`d` = 固相掩膜 SDF 深度）；`_core.py:915` 三成员、`_io.py:115` setter（L ≤ 0/NaN 响亮失败）、`_io.py:131` 播种（无固相格抛）、`_evolution.py:377` 在 `init_simulation` 播种、`_chemical.py:193` 按反应物名打 `is_moisture` 标记、`:619` 内核 `ti.static` 乘法、`_config_loader.py:2760` 读键并拒绝 2D/3D。门 `tests/axisym/test_ax_moisture_front.py` **6 passed**（缺席键惰性/权重逐格对 `sdf_from_mask` 复算/只压 moisture 反应，wood 消耗分数逐位不变）。筛选臂 `T879_r9_ax150_band1p0_p20p4_wet21p4_front2mm.yaml`（L = 2 mm → `runs/_r9axwet21front2`），判据 a–f 与否证 A/B/C 在读数前落库。
- 审计 §5.257 + 设计 §8.76.36.1：**P-M9 干燥速率 ×0.1 筛选腿 NOT CONFIRMED，但确定了 P-M8 必须等量重分布**。新配置 `configs/park6_3d_2026-11-01/parity/T879_r9_ax150_band1p0_p20p4_wet21p4_A01.yaml`（wet21.4 + `D0_drying` A 13.6 → 1.36，预注册 `d58bd009e`）→ `runs/_r9axwet21A01`：表面 843.615 K、球心 **549.694 K**、m/m0 **0.40856**、X_wood 71.54 %。判决：60–90 s 球心窗 −38.49 → **−27.53**（判据要改善 18 K，实测 10.96）a FAIL；150 s 球心贴上限进带 b PASS；m/m0 掉出 [0.42, 0.47] c FAIL 且**否证 C 触发**。副产品：前半段整体变好（10–20 s 表面 −26.80 → −20.88、20–40 s 球心 −24.73 → −12.92、90–120 s 球心 −26.77 → −2.52），末期翻号（120–150 s 球心 −7.74 → **+17.26**）；机制是「少吸热 ⇒ 床更热 ⇒ 转化更多（X 70.79 → 71.54 %）⇒ R4 放热更多」，质量反而下降，与 §5.250 的 A 自补偿同类结构性负反馈。逐带 D0（A = 1.36）：30 s 总 −2.021 W（湿腿 −6.64）、60 s −2.894、90 s −2.714、150 s −1.566 ⇒ 汇后移摊平。**结论**：P-M8 必须写成「等量潜热按 `1/(1+depth/L)` 重分布」而非「让干燥更慢」，判据追加「120–150 s 球心窗不得超 +5 K」与「Σ latent 与湿腿差 ≤ 5 %」。未改求解器代码。
- 审计 §5.256 + 设计 §8.76.35.1：**表面轴闭合——C2 发射率叠在校准后的含水率上，E-P1/E-P2/E-P3 首次同带**。新配置 `configs/park6_3d_2026-11-01/parity/T879_r9_ax150_band1p0_p20p4_wet21p4_epsT.yaml`（wet21.4 + `emissivityUdf: "1.0 - 0.3*min(max((T-600.0)/300.0, 0.0), 1.0)"`，预注册 `cbf8cc378`）→ `runs/_r9axwet21eps`：150 s 表面 **830.693 K**（E-P1 +4.693，此前 +18.67）、球心 **526.327 K**（E-P2 −3.673）、m/m0 **0.43829**（E-P3 −0.0227）、落差 304.366 K、X_wood 68.12 %。**P-M7-a CONFIRMED**：表面残差 −1.71 K、球心 −0.17 K（预注册预测 832.40 / 526.50）、10–20 s 表面窗 −26.80 **逐位不动**、后三窗 −11.76/+6.71/+4.53（预测 −12.97/+7.88/+5.85），四条否证腿全未触发 ⇒ 两条轴（含水率管球心、C2 管表面壳层）在温度上**可加**。质量预注册写 0.414 ± 0.010、实测 0.43829（机制方向上升，未伤判据）⇒ 新纪律「机制方向已知的量，预测必须写符号」。球心滞后形未动（60–90 s −38.49 → −38.73）⇒ P-M8 仍是球心中段唯一候选；E-P5 反向变差（X 70.79 → 68.12 %）⇒ OI-62 判据冲突不可回避。未改求解器代码。
- 审计 §5.254/§5.255 + 设计 §8.76.33/§8.76.34：**含水率标定腿——球心 531.2 命中 530 ± 10，表面仍高 18.7 K，两条轴分开**。新配置 `configs/park6_3d_2026-11-01/parity/T879_r9_ax150_band1p0_p20p4_wet21p4.yaml`（含水 21.4 kg/m³ = 干基 3.4 %）→ `runs/_r9axwet21`，150.0013 s rc=0：表面 **844.670** K、球心 **531.159** K、落差 313.511 K、`m/m0` **0.41361**、X_wood 70.79 %。P-M4-a PASS（530 ± 10，预测 529.98），四条 held-out 也全 PASS（表面 844.51 预测 / `m/m0` 0.412±0.010 / X 70.79 / 60–90 s 球心 −38.49）⇒ 模型形式扩展第一次通过未被拟合的列。**灵敏度 8.9 倍差**：含水率 0→31.5 让球心动 67.70 K、表面只动 7.60 K（四条腿表面全落在 8 K 带）⇒ 表面 +18.7 K 与含水率无关。球心七窗是**滞后形**（+0.40/−4.49/−10.85/−27.97/−38.49/−26.77/−7.74），150 s 命中而中间 90 s 差 30 K ⇒ 不得再调含水率。新工具开关 `reaction_heat_frame.py --with-drying`（默认关、逐位不变）给出 D0 逐带：30 s 总 −6.64 W，4–10 mm 占 57 %、核 8 %、表面壳 4 %，63 % 潜热在 0–60 s 释放 ⇒ 我们的干燥是体均匀 Arrhenius，真实颗粒是表面向内的前沿；预注册 P-M7（表面轴：C2 发射率 / L2 反应热位置，三条判据）与 P-M8（前沿受限干燥：60–90 s 球心窗须升到 −10 内、150 s 球心仍 530 ± 10、0–10 s 表面窗不得升过 +25）。未改求解器代码。
- 审计 §5.253 + 设计 §8.76.32.5：**含水率（潜热）通道——E-P3 首次在物理 A 下通过，球心从 +46 K 翻到 −22 K**。新配置 `configs/park6_3d_2026-11-01/parity/T879_r9_ax150_band1p0_p20p4_wet31p5.yaml`（唯一改动 `initialCondition.chemical.moisture.value: 0.0 -> 31.5` kg/m³ = 干基 5 %）→ `runs/_r9axwet31`，150.0025 s rc=0。读数：表面 849.667→**842.069** K（−7.60）、球心 575.968→**508.266** K（−67.70）、`m/m0` 0.35794→**0.43769**（+7.98 pp，E-P3 −0.0233 **PASS**）、X_wood 77.40→**67.93 %**。簿记：278 个固相格、m_water 2.702778e-04 kg、潜热 **610.83 J** = 150 s 显热的 52 %、150 s 剩 2.06 % 水分。判决 P-M1 FAIL（过冲）、P-M2 PASS（−7.60 ≤ 8）、P-M3 触发但机制与注册不同（m0 是**干基**、水不进 m0；m/m0 升高是转化变慢不是水残留）⇒ 新规则「质量判据位移必须二分水账与转化账」。结构后果：①「E-P3 只能靠砍 A」是假矛盾，A 阶梯降级为可达性证据；②含水率是第一个把晚期七窗（+49/+33/+25 → −45/−41/−29）符号翻正的旋钮（§8.76.20.9 规则三）；③表面几乎不动（E-P1 仍 +16.07）⇒ E-P1/E-P2 必须独立判。预注册 P-M4-a…e（标定只占 150 s 球心一列，21.4 kg/m³，其余 held-out）。未改求解器代码。
- 审计 §5.252 + 设计 §8.76.32.4：**径向纯导热参照量——球心 530 K 落在容量带内，P-RC1…P-RC3 全部 INCONCLUSIVE**。新工具 `scripts/experiments/radial_conduction_ref.py`（1-D 径向导热、隐式 Euler、ghost 表面节点）带三条自证：Bessel 级数 rel 5.97e-3/1.86e-3/1.91e-4、能量闭合 1.70e-14、网格收敛 0.186/0.285 K；门 `tests/core/test_radial_conduction_ref.py` **6 passed**。实测表面史 + parity 容量（cp 1800）给球心 **453.3 K**，我们自己的表面史 457.2 K；把 cp 换炭 1054 给 **591.8 K**（alpha ×1.71 ⇒ 球心 +138 K），而表面史 +24 K 只带 +3.9 K。内插 cp ≈ 1338 给 530.0 K（木容量的 74 %）⇒ 字面上 P-RC3 触发，但实测值落在 453–592 的容量带**内**，判据对被测量没有分辨力。新规则：**以球心温度为判据的量必须先钉容量史**；预注册 **P-RC4**（容量按本腿帧 C_tot(t)/C_tot(0) 缩放）三支判决。开发中被自证拦住两次错（表面符号反、ghost 改半格 −54 %）。未改求解器代码。
- 审计 §5.250/§5.251 + 设计 §8.76.32：**动力学轴第一次过 E-P3，代价是球心更热**。K1–K3（A×0.40）判 K1 FAIL（`m/m0` 0.39236，带 [0.44,0.48]）、K2 FAIL（表面只降 4.06 K，需 ≥8）、K3 PASS（末三窗全改善）；预注册阈值因`∫k`对数缩放忽略温度反馈而差 7 pp ⇒ 新规则「动力学筛选必须用耦合腿预注册」。预注册 K4（可达性）后跑 A×0.15：`m/m0` **0.44048**、**E-P3 −0.0205 首次 PASS**、表面 RMS 24.11→**13.87**、E-P1 +23.67→+15.65，但 E-P2 +45.97→**+60.51**、X_wood 63.84 %（of3d 85.63 %）⇒ **E-P6 不成立**（第二个反例，方向与 §5.236.6 相反）。机制：壳里剩余质量以木/中间体（cp 1800/1054）存在 ⇒ 容量升 ⇒ 表面冷 8 K；芯里 R1–R3 的 +80 kJ/kg 吸热被砍 ⇒ 球心热 14.5 K。新事实：150 s 径向落差实测 296.0 K、of3d 290.2 K、我们 273.7（A×1）/251.1（A×0.15）⇒ 剖面偏平，砍 A 更平；据此预注册 1-D 径向纯导热参照量 P-RC1…P-RC3 判「实测球心能否由导热单独解释」。**OI-62 升级为必选口径**：E-P3 与 E-P5/X 不能同时进验收表。未改求解器代码。
- 审计 §5.249 + 设计 §8.76.31：**质量缺口是动力学，不是热场**。0-D 网络换温度史：同一网络同一温度史下
  场 77.400 % 对 0-D 77.685 %（**0.285 pp** ⇒ 实现无常数因子）；改喂**实测**温度史，park6 给 X_wood
  **90.236 %**（剩余固相 26.35 %）对实测 46.13 % ⇒ 过转 **1.72×**（用参考 of3d 自己的史校准本工具
  高估 1.25×，故取 **≥1.38×** 下界）。我们 50 s 比实测冷 13 K 却多转化 6.7 pp 的悖论由此解释。
  关键结构结论：修热场到实测会让转化从 0.382 恶化到 0.264 ⇒ **热场再准也过不了质量判据**。
  速率量级：k1(826 K) = 4.71 /s、三路合计 ≈4.9 /s、t90 ≈ 0.49 s ⇒ park6 不可能在 826 K 表面下只转 54 %，
  实验隐含 A ≈ 0.4× park6。新门 `tests/core/test_kinetics_scale.py` **4 passed** 钉住常数与三个读数。
  预注册 K1–K3（A×0.40 腿，未跑）+ **OI-62**（验收口径：对实测 vs 对 park6 平权，二者不可同时满足）。
- 审计 §5.248 + 设计 §8.76.30.5/§8.76.30.6：**P-D5 判决 —— 温度残差主因在输入侧**。R1–R6 的 A 全部减半
  （`T879_r9_ax150_band1p0_epsT_Ahalf.yaml` → `runs/_r9axb10eps_Ahalf`）：X_wood 77.40→69.88 %（D1 PASS）、
  150 s 表面 837.40→833.29 K（**−4.11，D2 FAIL**）、90–120 窗 −5.51（D3 FAIL，差 0.49）、40–60 −2.14（D4 PASS）。
  环增益实测 **0.55 K/pp**（150 s）/0.73（90–120）/1.38（60–90）⇒ 7.9 pp 质量缺口只解释 +4.3 K，
  余 +7.2 K 在输入侧；0–20 s 两窗逐位不变。
- 审计 §5.246/§5.247 + 设计 §8.76.29/§8.76.30：**3D 组合腿（λ=1.0 + eps(T)）C-P1/C-P2/C-P4 FAIL，
  但两旋钮可加性成立到 2.3 K**（七窗 +18.37/−15.43/−8.44/−12.56/+17.28/+28.42/+23.51，
  相对薄带父臂 90–120 −17.09、120–150 −12.22，40–60 却 −10.14 更冷）；**炭比热不是晚段杠杆**
  （char cp 1054→1400：K1 −0.37、K4 −0.46、K5 −2.64 pp 全 FAIL，40–60 错向 −6.65）⇒ 容量轴关闭。
  新配置 `T879_r9_ax150_band1p0_epsT_cp1400.yaml` / `..._Ahalf.yaml`（均 --check-config PASSED）；
  预注册 P-D5（A×0.5 诊断腿）用来分开「输入侧错」与「转化率反馈环」。
- 审计 §5.245 + 设计 §8.76.28：**P-D3 三个早期候选全部关闭、未起腿**，`f20/f40` 两条配置退役未跑。
  ① gasAbsorbedFraction 斜率 −43.84 K/单位 f（ax）/ −157.77（3D），f=0.2/0.4 把窗推更负；
  ② eps(T) 在 T ≤ 600 K 恒 1，C2 腿前三窗逐位相同 ⇒ 40 s 前零作用；
  ③ λ 1.5/1.0/0.5 → −30.69/−15.99/+42.90 K，dx=1 mm 上无解（λ<dx 过冲 42.9 K）。
  新事实：20 s 时 of3d 差 **−68.61 K**、我们 −26.67 K ⇒ 早期冷不是本实现独有（实测 0–25 s 是 S 形、
  实验 20 s 已失重 2.3 % 水，两侧配置 `moisture: 0.0`）⇒ E-P7 前两窗降为口径限制（**OI-61**），
  可修缺陷只剩后三窗。
- 审计 §5.244：**OI-59 结案**——`TS_dS` 在 face-flux 腿上恒零是适配器每步消费并清零的结果（`src/LBM/LBM_ax/_solid_fv_ax.py:287-291` 读入 `booked` 后清零，`:308` 再清一次），不是缺源；`booked` 未入 checkpoint ⇒ 帧后处理拿不到固相源功率，须持久化或按 `solid_source_integral.py` 核内重积分。
- 审计 §5.243：**表面壳是节流件不是蓄水池**。新工具 `scripts/experiments/solid_shell_energy.py`（门
  `tests/core/test_solid_shell_energy.py` **5 passed**）。3D 薄带腿 11.7–12.7 mm 壳：储能 41.3 / 16.8 / 4.0 W（5/20/30 s）
  对全域 69.4 / 58.7 / 40.2 W ⇒ **28–42 W 向内流走**，大于全域辐射输入 23.7 W ⇒ 表面自 9 s 起就是流穿件，
  这解释了 §5.242 的穿越。测得壳容量 **1.786 J/K**（确认 §5.242 的 1.8 J/K 估计到 1 %）。壳能量 30 s 达峰后
  排水（45–50 s −23.5 W）而均温仍升至 853.9 K ⇒ 末期温度靠自身容量坍塌（wood 1800 → char 1054）买来。
  口径警告：60 s 后容量基准变化快于温度，dE/dt 与 rest 列不再是热流，表只引 0–50 s。
- 审计 §5.242 + 设计 §8.76.27：**早期缺口是 8.8 s 的一次穿越，不是"冷"**。新开关 `shape_residual.py --dump STEP`
  打印配对曲线（门 `tests/core/test_shape_residual.py` **9 passed**，新腿断言合成腿在 9 s 处翻号）。
  表面 d：4 s **+31.04** / 8 s +7.62 / 10 s −13.44 / 14 s **−15.57** / 20 s −9.86 / 30 s −4.24 K；ax 同形（+29.70 / −15.70），
  两格式逐点差 ≤1.6 K ⇒ 是模型相位缺陷，不是网格或轴对称化。① 单元面在 ΔT=195 K 时通量 81 W（全域辐射输入 23.7 W 的 3 倍）
  ⇒ 表面被自身梯度节流，测量侧能量经气相分布到达所以减速更慢；② 定量目标：首毫米壳 1.8 J/K × 31 K ≈ 56 J ⇒ **9 s 内扣住约 6 W、
  10–25 s 释放**；③ 迄今所有旋钮在 0–25 s 同向 ⇒ 不可能造出穿越。P-D3 预注册（判 4/8/12/16/20/24/30 s 七点，X1 穿越 / X2 窗口不劣化 3 K /
  X3 不许用末期变热换早期）。
- 审计 §5.240 + 设计 §8.76.23.2：**深度轴在半个格厚处断掉**。ax λ = 0.5 mm 腿（`runs/_r9axb05p37`，37.50 passes
  同增益、150.1 s、rc=0）10–20 s 窗 **+42.90 K**，比 1.0–1.5 mm 两点外推的 −1.3 高 44 K；0–10 s 也 +48.14。
  机制：λ < dx 时沉积被压进最外层一格。新口径：λ 不得小于 dx、不许跨格厚外推深度轴、单指标 PASS 不构成证据
  （该腿 E-P3 −0.0496 PASS 而表面 0–10 s 错 48 K，是 E-P6 的第一个真实反例）。
- 审计 §5.241 + 设计 §8.76.25.1/§8.76.26：**C2（发射率随温度下降）是免改码的晚期旋钮**，用既有活键
  `emissivityUdf`。ax 腿 `runs/_r9axb10eps`（父腿 `runs/_r9axb10p20`，150.1 s、rc=0、610 s）前三窗**逐位不动**
  （+17.49/−15.99/−6.03），晚期 60–90 +27.04 → **+5.65**、90–120 +33.79 → **+16.37**、120–150 +25.37 → **+11.47**，
  RMS 表面 24.11 → **13.80**；150 s 表面 837.40（−12.27）、球心 571.31（−4.66）、m/m0 0.38161（E-P3 −0.0794）。
  C2-a/b/c PASS、**C2-d FAIL（判据书写错误：要求累积效应出现非累积形状，保留 FAIL 不重判）**，替代判据 C2-d′
  与组合腿判据 C-P1…C-P4（含朴素加性预测）在起跑前登记。
- 审计 §5.239 + 设计 §8.76.22.5：**P-D1（薄带 1.0 mm / 20.4 passes，同增益）两格式裁定 PASS，但只在头 50 s 有效**。
  3D 腿 `runs/_t879d10p20` 七个窗表面 +18.37 / −15.43 / −6.21 / −2.42 / +39.93 / +45.51 / +35.73 K，
  RMS 32.92（基线 36.46）；150 s 表面 859.11（−3.08）、球心 574.83（−7.30）、m/m0 0.37888（基线 0.35229，
  实验 0.4613）。① 杠杆强度随时间单调递减（+8.20/+18.30/+12.96/+10.76/+1.65/−4.17/−3.51），90 s 后只剩零头；
  ② **0–10 s 反而变差 +8.20 K** ⇒ 新增筛选口径：任何候选都要同时报 0–10 s 与 10–20 s；
  ③ 球心的改善全在晚段（0–60 s 读不到该键）；④ E-P7 仍 FAIL（6/7 窗）、E-P3 仍 FAIL（−0.0821）。
  厚度轴已到折衷点，配对顺序改为「薄带打底 + 只作用于晚期的旋钮」。
- 审计 §5.238 + 设计 §8.76.24：**固相容量随转化塌 3.3 倍**（C_tot 9.730 → 2.951 J/K），修正 §5.237.3 的汇需求算术
  （4.05 W → 1.23 W、10.8 倍 → 3.3 倍、早窗 75 K → 约 16.5 K，方向结论不变并在 §5.237.3 顶部加勘误横幅）。
  新工具 `scripts/experiments/exp_energy_history.py`（门 6 passed）；两探针折算体均温登记为**诊断不算结论**（形状假设，L17 家族）。
- 审计 §5.237 + 设计 §8.76.23：**形状缺口的两条算术边界**——深度轴外推到 λ→0 仍两头在带外
  （早 +13.4 K / 末 +15.5 K，需 λ ≤ −0.69 mm 才修好末值）；焓轴需放大 10.8 倍而早段会多冷 75 K。
  结论：需要「强度随时间上升」的通道，模型里没有 ⇒ 三条模型形式候选（收缩 / 转化相关表面属性 / tar 裂解吸热）
  进设计 §8.76.23 决策菜单，各带预注册判据；并明确 E-P7 不得单独充当验收（参考 of3d 与 ofax 自差 221.33 K）。
- 审计 §5.236 + 设计 §8.76.22：**P-D1 第一级**。`bandThickness` 1.5 → 1.0 mm 在 3D 上，passes 不动时只
  +1.29 K（G 0.9658 → 0.8955，少给的剂量抵掉摊薄），**剂量配平**（passes 20.4）后把 10–20 s 表面窗从
  −31.37 抬到 **−13.57 K**、20 s 表面 580.33 → 597.14 K，球心不动 ⇒ 第一个不动容量的合格早期杠杆。
  勘误：§8.76.21.3 的 P-D1 判据写反（拿 of3d 538.39 K 当锚，E-P7 锚是实验 607 K，差 69 K），改为
  **P-D1′** 并新增「判据行必须写明锚点」规则。新配置 `T879_3d150_dx1p0_band1p0_p20p4_fv_ck5.yaml` /
  `T879_r9_ax150_band1p0_p20p4.yaml`（150 s 腿 `runs/_t879d10p20` / `runs/_r9axb10p20` 在跑）。
- 审计 §5.235 + 设计 §8.76.21：**早期窗杠杆筛选（20 s 探针腿）**。`exchangeCoef` ×10 只动 10–20 s 窗
  **+0.78 K**（相间导纳不是杠杆，OI-55 作为早期抓手退役）；wood `capacity` ×0.6 把它从 −31.37 推到
  **+42.21 K**、20 s 表面 +66.2 K（灵敏度 −123 K/因子，球心不动）⇒ **均匀旋钮不可能满足 E-P7**，机制必须
  随时间变号。`bandAbsorption: 0` 被加载器点名拒绝。新增预注册 P-D1（剂量深度 1.5 → 3.0 mm 必须使早期
  窗变冷；ax 20 s 已有 −44.7 K 的方向证据）与 P-D2（转化相关汇必须只改末段）。`shape_residual.py` 的
  最小样本数改为随 `--t-max` 缩放（20 s 探针腿 21 行可判，150 s 仍要 50 行），门 **8 passed**。
- 审计 §5.234 + 设计 §8.76.20.9：**形状残差按七个窗判定，新预注册 E-P7 FAIL（14 个窗-侧超带）**。
  新工具 `scripts/experiments/shape_residual.py`（读实测 `879K/experiment/temperature_park.csv` 与腿的 1 s 采样；
  牙：实验 < 20 行或腿在 0–150 s 内 < 50 样本 ⇒ `NO TEETH` exit 2；门 `tests/core/test_shape_residual.py` **6 passed**）。
  3D 表面逐窗 +10.17 / **−33.73** / −19.17 / −13.18 / **+38.28** / **+49.68** / +39.24 K，球心 +0.50 / −3.99 / −9.33 /
  **−21.44** / −15.28 / +21.43 / **+49.04** K；ax 表面 −30.69 / +37.13 / +29.48 同号，两格式幅度差 0.01–16 K。
  ① **过零点 ~55 s**：50 s 前冷、55 s 后热，跨窗符号相反 ⇒ 常数偏移量不可能修好；② 两格式逐窗同号 ⇒ 形状缺陷不是离散化；
  ③ 球心比表面更晚且后段反超 +49 K；④ RMS 表面 36.46 K 与端点 +36.19 同量级。探针深度更正：20 s 真表面
  （0–0.25 mm 箱）587.97 K 对 0.5 mm 行 579.33 K = **+8.6 K** ⇒ 10–20 s 窗真表面约 −25 K，150 s 仅 3.4 K。
- 审计 §5.233 + 设计 §8.76.20.8：**质量缺口 = 温度缺口的投影**。16 条 783 K 臂的 150 s 表面温度对
  150 s 质量差回归得 `d150/dTsurf150 = **−0.00343 /K**`（n = 16，**R² = 0.846**）；用 879 K 档的 +36 K
  预测 **−0.1234**，实测 3D **−0.1087** / ax **−0.1389** ⇒ 预测夹在两者之间。三条后果：
  ① 禁止再用反应网络/产物分布/相分配解释 150 s 质量缺口（温度已解释 85 % 方差，其余 15 % 是已饱和的剂量谱）；
  ② 带换算 1 K ⇒ 0.34 pp ⇒ E-P5 的 0.05 ≈ **±14.6 K**，与 E-P1 的 10 K 同尺度 ⇒ E-P6 是算术必然；
  ③ 抓手只剩温度史的**形状**（早段晚点火、末段偏热 36 K）。工具 `mass_anchor_arms.py --temp` +
  `fit_slope()`（点数 < 3 或温度零方差返回 None，不编斜率），门 8 passed。
- 审计 §5.232 + 设计 §8.76.20.7：**783 K 电池的整臂质量锚**（`scripts/experiments/mass_anchor_arms.py`，
  复用 `solid_mass_history` 帧积分；门 `tests/core/test_mass_anchor_arms.py` **5 passed**）。16 条臂对
  `783K/experiment/massdrop_783K_column.csv`（150 s 内插 **0.6953**）：**1/16 PASS**——唯一进带的是
  g08cf02（**0.6630，−0.0320**），缺省 co05 **−0.1609**，过转化端 k2 **−0.2993** / kr **−0.2579**，
  欠转化端 shallow **+0.1755** / cl3 **+0.0788**。① 过转化不是 879 K 档特例（两档共 18 条腿仅 1 条进带，系统性口径）；
  ② 实验落在我们旋钮平面中间（g08cf02 与 cl3 之间），但那条解靠少给剂量换来 ⇒ 新预注册 **E-P5**
  （783 K 质量 ≤0.05，现 FAIL）与 **E-P6**（达标必须同时过 E-P5 + E-P1 + E-P2，禁止挑单指标）；
  ③ 双温度都是"晚点火"：20 s 全臂 0.9996–1.0000 对实验 0.9930 / 0.977，50 s 0.9959–1.0000 对 0.9703 / 0.907。
  杠杆标定：alpha ×1.667 ⇒ −0.097，增益 0.8 + 弱耦合 ⇒ +0.129（一个显著杠杆 ≈ 0.1 m/m0），与 +36 K
  偏热同量级同方向 ⇒ 过转化可由偏热解释，无需新物理。
- 审计 §5.231 + 设计 §8.76.20.6：**E-P3 从帧积分判定（FAIL −0.109），并判出「晚点火 → 失控」的形状**。
  固相物种在 checkpoint 里是密度场（`specie_<name>_S`，kg/总体积）⇒ 质量不必等新采样列。新工具
  `scripts/experiments/solid_mass_history.py`（3D `dx³`、ax 环体积 `2π r dr dz`；牙：帧 < 2 或 m0 ≤ 0 ⇒ `NO TEETH` exit 2、
  相邻帧固相质量增长 > 1 % ⇒ VIOLATION exit 1），门 `tests/core/test_solid_mass_history.py` **6 passed**。
  ① **E-P3 FAIL**：150 s 3D **0.35229** / ax **0.32207** 对实验 **0.46125** ⇒ **−0.1087 / −0.1389**（带 0.05）；
  `m0 = 5.405555e-03 kg`（of3d 5.426e-03，差 0.38 %）。② 形状是**先慢后快**：20 s 只掉 0.02 %（实验 2.3 %，那是水分）、
  50 s 已 0.8397 对 0.9068（反超 6.7 pp）⇒ 与温度史「20 s −27 K、150 s +36 K」同一件事（动力学门控过陡）。
  ③ 早期不可比：两侧 `moisture: 0.0`（干料）而实验前段是水分 ⇒ E-P3 只判 ≥120 s。④ **E-P4 记 FAIL（结构）**：
  我们表面单调上升、上界 879 K（唯一外部源是 879 K 炉膛 + 内部净吸热）⇒ t_peak → ∞，不可能落在 320 s ± 60 s；
  复现「先过冲再回落」需要 879 K 之外的一条汇（碳化吸热/收缩/发射率下降）⇒ 模型形式问题；E-P4 的正确形式应是「320 s 表面值」，
  改判据归操作者（§8.79/§8.80.3）。
- 审计 §5.230 + 设计 §8.76.20.5：**等深度剖面——+36 K 不是探针深度假象，而我们两格式自己的表面差就有 8–11 K**。
  §5.229 把两个**不同深度**的差并排放着（+36.19 K 对实验，深度 ≈ 0；−25.4 K 对 of3d，探针 r = 0.0122 m / R = 0.0127 m
  ⇒ **深度 0.5 mm**），两者不能互减。150 s 等深度剖面（3D `runs/_t879dx10d125` 与 ax `runs/_r9axdt250`）：
  0.12 mm **863.64 / 852.98**、0.50 mm **860.20 / 852.12**、1.00 mm 850.09 / 843.58。① 深度口径最多值 **7 K**
  （3D 自己 0 → 1 mm 只降 13.5 K）⇒ 「对实验 +36 K」在 0–0.5 mm 任一口径下都是 +34…+38 K，§5.229 的判决不是采样假象。
  ② 两条锚点各自成立：表面箱对实验 **+37.64**、0.5 mm 对 of3d **−27.36**。③ **跨格式本底 +8.08 K（0.5 mm）/ +10.66 K（表面箱）**
  与 10 K 判据带同尺度，且形状不同（3D 0 → 3 mm 降 102.4 K、ax 77.3 K，2.5 mm 以里 ax 反而 +9.62/+14.44 K）
  ⇒ S-P2 必须先扣本底，E-P1 不受影响。顺带修 `surface_depth_profile.py` 的帧查找（原来只 `glob` 传入目录，帧在
  `ckpt/` 下 ⇒ 传 run 目录报 `no checkpoint under`，读起来像「没帧」；现同时搜 `<dir>` 与 `<dir>/ckpt`，失败点名两条路径
  与「帧数 / 带 `tLattice` 的帧数」），门 `tests/core/test_surface_depth_frame_lookup.py` **5 passed**。
- 审计 §5.229 + 设计 §8.76.20：**把实验曲线放进 879 K 判决表——我们相对实验是 +36 K 偏热，of3d 高 62 K 且 200 s 后冻结**。
  新工具 `scripts/experiments/exp_target_879.py`（牙：实验与两套参考探针序列各 ≥50 行、两者在 150 s ±1.5 s 内有读数，
  否则 `NO TEETH` exit 2）。① 实验（Park macro-TGA，5 s 间隔 0→360 s）：150 s 表面 **826 K**、球心 **530 K**，
  表面峰值 **868.0 K @320 s**（另一份归档 862.58 K @354 s）——**低于炉温 879 K**。② of3d：150 s **887.6 / 597.4 K**
  （相对实验 **+61.6 / +67.4**）、峰值 890.69 K @124 s，**高于实验峰值 22.7 K、高于壁温 11.7 K**；ofax 表面 666.2 K
  （−159.8）而球心 +44.3。③ 我们 3D 1.0 mm：150 s **862.2 / 582.1 K**，相对实验 **+36.2 / +52.1 K**；120 s 更差
  （+43.5 / +42.2）⇒ 「表面还差 36.5 K」的叙事方向反了（那是对偏热的仿真补热）。④ **参考在 200 s 之后不是解**：
  of3d 的 `m_total_m0` 与 `Ts_avg_K` 从 200 s（0.181667 / 875.298 K）到 500 s 逐位不变（冻结 60 %），ofax 从 260 s
  冻结（67.5 %）⇒ ≥200 s 的参考读数不得当"参考解"引用。⑤ 质量：150 s 实验 0.462（内插）、of3d 0.318（快 14 pp）、
  ofax 0.4242。设计预注册实验判据 **E-P1**（150 s 表面 ≤10 K，现 +36.19 **FAIL**）/ **E-P2**（球心 ≤10 K，+52.13 **FAIL**）/
  **E-P3**（质量 ≤0.05，**NOT JUDGEABLE**，需加我们自己的 m_total 列）/ **E-P4**（峰值时刻 ±60 s 且峰值 ≤889 K，**NOT JUDGEABLE**）；
  参考自己过同样判据也全 FAIL（+61.56 / +67.40 / −0.144）⇒「对 of3d 达 ±10 K」不能单独充当验收。
  禁止动作追加：不许再把「补表面 36.5 K 到 of3d」写成路线目标；不许在 ≥200 s（ofax ≥260 s）窗口引用 of3d/ofax；
  不许用这批读数去动 band 三旋钮。
- 审计 §5.228 + 设计 §8.76.19：**反应热通道实测——我们的化学是净吸热，四条通道全部有数**。
  新工具 `scripts/experiments/reaction_heat_frame.py`（帧重建 Arrhenius 速率 × (−ΔH)；双牙：无固相物种即 NO TEETH、
  耗木率积分对库存变化比值不在 [0.5,2] 即 exit 1）。① 净反应热 **−1.706 W（30 s）→ −0.717（120 s）→ −0.303（150 s）**：
  三条 wood→volatiles 都是 +80 kJ/kg 吸热（合计 −1.70 W），唯一百 kJ/kg 级放热 R4（inter→char）只 **+1.258 W**；
  逐带看 150 s 内芯（0–8 mm）仍吸热、放热只在 8–10 mm（+0.449 W）。② 自证：150 s 耗木率积分 2.130e-5 kg/s 对库存
  变化 2.427e-5 kg/s（比值 1.139）。③ 四条通道 150 s 全域：辐射 **+9.08**、气固交换 **−6.45**、反应热 **−0.30**、
  导热 ±0（纯重分布，表面带向里 −2.87）⇒ 表面要到 887.6 K 需 +3.1 W，**没有任何一条能提供**（反应热方向相反，
  补 3.1 W 需 11 倍量级放热 ⇒ 非物理）⇒ P-S2 四分支全否，判决落到「参考侧有第四条通道」（OI-58：879 K 档 `Ts` 壁面
  是否仍 `zeroGradient`、环隙气相是否被抬到 ≥879 K）；P-S1 不再阻塞路线。禁止动作追加：不许用「反应热放热不足」
  解释缺口、不许以任何形式重开 ΔH 轴。
- 审计 §5.227 + 设计 §8.76.18（S-d 段）：**固相导热逐带账**（新工具 `scripts/experiments/solid_cond_ax.py`，
  谐均值面通量 + 「全域导热积分必须为 0」的牙，自证 1.8e-15 / 4.4e-16 W）。① 导热是**纯重分布**（合计精确 0）：
  30 s 表面两带（10–12.7 mm）向里送 **12.18 W**（辐射的 25 %），150 s 退到 **3.84 W**。② 150 s 表面壳
  （11–12.7 mm）收支 = 辐射 **+3.64 W**、导热 **−2.24 W**，全域气固交换 **−6.45 W** ⇒ 三条可读通道相加为负；
  把表面 852.0 → 887.6 K 需净 **+3.1 W**（辐射的 34 %、气固的 48 %）⇒ 量级可判，S-a/S-b/S-d 可在帧上算，
  只有 S-c 需要运行期仪器。③ **硬上限**：参考 150 s 表面 887.56 K > 炉温 879 K，且同刻表面气相 862.34 K 低于
  固相 25.2 K ⇒ 在参考自身符号下辐射与气固交换**同时为负**、导热也向外 ⇒ 我们的通道集不可能复现该点；
  OI-58 升级为定量上限，P-S2 追加第 0 优先项「先查参考是否有第四条通道」。
- 审计 §5.226 + 设计 §8.76.18：**气相收支表落地，缺口从「气相」移到「固相表面运行期」**。
  新工具 `scripts/experiments/gas_energy_ledger.py`（单帧三表：气相输运重建 / 固相源 / 气相簿）。
  ① 全域积分（`runs/_r9ax`，[W]）：30 / 60 / 150 s 的**壁面→固相辐射 +48.06 / +35.65 / +9.08 W**（全是增益，
  床仍处处低于 879 K）、**固相→气交换 +0.87 / +13.89 / +6.45 W**、气相簿 `q_add` +1.18 / +13.59 / +5.92 W、
  对流带走 4.00 / 7.97 / 2.50 W、气相储能 261.35 → 263.36 J（全程 0.017 W）⇒ **气相是导管不是热源**。
  ② **P-G2 FAIL**：150 s 重建残差 3.22 W = 交换的 49.9 %、对流的 129 %，而储热率只有 0.017 W（190 倍）
  ⇒ 1 mm 一阶差分的截断，不能当缺额；四路里也没有一项在 −38 K 方向 ⇒ P-G3 落到**固相表面收支**。
  ③ **`TS_dS` 在 ckpt 里恒零**（`TF_dS` 278/8100 格非零、`TS_dS` 0/8100）⇒ 固相反应热事后不可恢复（**OI-59**），
  下一步仪器必须运行期（设计 §8.76.18.3 预注册 P-S1：辐射 / 气固交换 / 反应热 / 导热散度四路，
  开关缺省关且关时逐位不变；P-S1a 残差 < 10 %、P-S1b 排序稳定、P-S1c 主项 ≥ 3.1 W）。
  ④ 后处理勘误：帧里 `specie_<name>_S` 是**密度 kg/m³**（`Σ == rhos`、`rhos/solid == 1050`），不是质量分数 ⇒
  固相体积热容 = `Σ Y_i·cp_i`。禁止动作追加：不许再用「气相冷」解释表面缺口、不许把重建残差当缺额。
- 审计 §5.225 + 设计 §8.76.17：**化学热总量轴关闭，缺口主现场移到气相**。
  ① 投递账（新 `scripts/experiments/gas_delivery_ledger.py`，3D 20 s，ε = 1.0，吸收必须用气相温度）：
  孔内腿剂量格 4708、P_abs **60.3015 W**、气固交换 **42.0942 W（69.81 %）**、剂量格 solid 0.010–0.600；
  外膜腿剂量格 4404、P_abs 56.4044 W、交换 9.7569 W（17.30 %）、剂量格 `solid ≡ 0` 且 `exchangeSurface ≡ 0`
  ⇒ 膜格吸的热没有通道回固相（3D 换热门只 `0 < solid < 1`，`src/LBM/LBM3D/_evolution.py:1949`）。
  ② 同深度探针（新 `scripts/experiments/ax_radial_probe.py`，ax 150 s）：气相 0 / 6.25 / 12.2 mm = **−31.06 / −38.39 /
  −17.38 K**（584.64 / 638.58 / 844.96 对参考 615.70 / 676.98 / 862.34），固相中深只 −3.18 K、两端 −13.94 / −35.25 K；
  参考内部气相比固相**热 31.3 K**，我们同深度气相**冷 3.96 K** ⇒ 缺口第一现场是气相能量方程（新欠账 **OI-57**）。
  ③ R4 放热灵敏度臂（`R4_intermediate_to_char` ΔH −300 → −600 kJ/kg）：20 s +0.000（D-P0 PASS，20 s 前无化学）、
  90 s 峰 +3.929、150 s 表面 **851.060 → 853.607（+2.547）**、球心 +2.150、X_wood 78.586 → 80.099 %（+1.513 pp）⇒
  补 36.5 K 需 **14.3 倍** ⇒ ΔH ≈ −4.3e6 J/kg 非物理 ⇒ **OI-56 CLOSED-BY-MEASUREMENT**（球心与表面同幅 = 体相旋钮；
  90 s 峰后回落 = 末期辐射损耗受限）。④ 参考 879 档边界口径矛盾：`Ts` 壁面 `zeroGradient`、固相 `as = 0 / E = 0`，
  但参考 150 s 在 12.2 mm 处 Ts 887.56 > Tg 862.34（局部交换项为负，无源项可维持 25 K）⇒ **OI-58**。
  预注册 P-G1…P-G4；禁止动作：不再调 ΔH、不再扫 `bandThickness`/`bandPasses`、不拿化学热解释参考表面偏高。
  新配置 `T879_r9_ax150_r4dh2.yaml`、`T879_r9_ax20_r4dh2.yaml`（`--check-config` PASSED）。
- 审计 §5.224 + 设计 §8.76.16：**带功率的相分配（`radiationProperties.gasAbsorbedFraction`，opt-in，缺省 0）**。
  参考 `heterogeneousP1` 是 `a: 0`、`as: 0`、`borderAs: 180` / `borderL: 1.5e-3`（份额全在气相边界层），
  我们历史 100 % 写固相。新键把带总功率的这一份额搬到气相，两种落点都量了：ax 20 s 表面 f=0 581.646 /
  **f=1 孔内 537.805**（参考 538.387，−0.582 K）/ f=1 外膜 330.132 K；3D 20 s f=0 580.327 / f=1 孔内 422.558 /
  外膜 328.220 K；ax 150 s f=0 853.708 / f=1 831.437（参考 887.557）。把 f 当插值量反解：20 s 要 +0.987、
  150 s 要 −1.520 ⇒ **单旋钮无解**，剂量三旋钮（厚度 / passes / 相份额）全部出局。缺省保持 0：30 s 帧
  `runs/_r9ax30f0b` 对改码前 `runs/_r9axdt250` **145 键 0 差异**。新欠账 **OI-55**（气膜 ↔ 固相表面的相间
  导纳，参考 h·SAV = 2.0 × 1.0e5 = 2e5 W/(m³K)；外膜两格式都掉到 330 K 因为膜在自由流里没有交换面）。
  新门 `tests/core/test_radiation_gas_fraction.py` 24 passed（拆分恒等 / 外膜总量守恒 rel 1e-12 / Beer-Lambert
  衰减 / dead 份额与无气格响亮报错 / 配置仲裁）。新配置 `T879_r9_ax20_gas1.yaml`、`T879_r9_ax20_gas1film.yaml`、
  `T879_r9_ax150_gas1.yaml`、`T879_r9_ax30_base_f0.yaml`、`T879_3d20_dx1p0_d125_fv_gas1.yaml`、
  `T879_3d20_dx1p0_d125_fv_gas1film.yaml`。
- 审计 §5.223 + 设计 §8.76.15：**剂量旋钮是饱和旋钮**。`G = 1 − exp(−passes·a_s·λ)`，12.5 passes 已 0.96578，
  1.5 mm 上提到 18 passes（+2.7 % G）只把 150 s 表面 +1.407 K / 球心 +1.875 K / X +0.593 pp；同几何 1.5 → 3.0 mm
  形状旋钮则给 +9.677 / +28.335 / +9.274 pp ⇒ 两旋钮平面里**没有同时对上三量的点**。20 s 补点 2.0 / 2.5 mm
  = 563.187 / 554.119（对参考 +24.8 / +15.7），曲线在 2.5 mm 折（连续书剖面被 bandThickness 截断 + 逐格离散）。
  参考 120 s 越过炉温 890.19 K > 879 K 而我们同几何到不了炉温以上 ⇒ 参考过热来自表面附近内部热源；下一杠杆
  按序 L1 气相吸收份额（OI-54）/ L2 反应热释放位置（需先补 OI-53）。3 mm 腿降级为诊断。
  新配置 `T879_r9_ax20_band2.yaml`、`T879_r9_ax20_band2p5.yaml`、`T879_r9_ax150_band1p5_p18.yaml`。
- 审计 §5.222 + 设计 §8.76.14：**剂量形状是第一个真杠杆，但两端不能同用一个厚度**。带模型总量 ∝
  bandAbsorption × bandThickness，钉住 a·t = 0.27 只摊厚 ⇒ 20 s 表面 1.5 / 3 / 6 mm = 581.646 / **536.986** /
  484.683 K（参考 538.387，3 mm 只差 −1.4 K）；但同一 3 mm 在 150 s 把球心 585.871 → **614.206 K**（参考
  597.396）、X_wood 81.430 → **90.704 %**（参考 85.628）⇒ 12.5 passes 里混着形状误差（在替过浅的带补总量），
  passes 必须与厚度联合重标；冲突的根在**吸收相分配**（参考 P1 只把 24 % 吸在边界层，我们全写进固相），
  新欠账 **OI-54**。band3 150 s 腿重跑读数逐位相同（863.38474005 / 614.20609206），单腿 8 min 42 s。
  新配置 `T879_r9_ax20_band3/band6.yaml` + `T879_r9_ax150_band3.yaml`。
- 审计 §5.221 + 设计 §8.76.13：**20 s 的表面升温 92 % 是辐射**。只改 emissivity 的三条 8000 步短腿
  （ε = 1.0 / 0.5 / 0.0）给出表面 581.646 / 462.482 / 330.132 K ⇒ 升幅 276.65 / 157.48 / 25.13 K；
  等效 ε ≈ 0.8185 才对上参考 20 s（538.387 K），而两侧都声明 ε=1 ⇒ 差在吸收路径（参考 P1 前 1.5 mm 只吸
  24 %）。12.5 passes 是为 150 s 调的、20 s 多 43.3 K ⇒ 剂量**形状**错而不是总量错，下一杠杆是
  bandThickness / bandAbsorption / bandSdfMode；20 s 腿 2 min、敏感 43 K ≫ 5 K 带 ⇒ 剂量形状实验先过 20 s 筛。
- 配置层修掉 **8 个死通量通道**（R90 家族）：6 份战役胎 T633/T688/T736/T783/T831/T879_park6_3d.yaml 的
  `outlet_flux` 写 `face: y+` 而其流动是 z 向（y 面是壁）⇒ 改 `face: z+`；2 份冻流腿
  （parity/T783_freezeflow_3d150_fv、T879_freezeflow_3d150）六面皆壁、没有对流出流面 ⇒ 删掉两项 outlet_flux
  并留注释。修后 `tests/misc/test_flux_sampler_face.py` 5 passed，三份代表配置 --check-config PASSED。
- 第二条陈旧门按 R86 翻极性：`test_campaign_twin_still_switches_the_ax_physics_off` 里
  `down.flow.type == inlet`（2D 面序遗留）改为当前 3D 契约 forward=inlet / back=outlet_pressure / 其余 wall。
- 环境：**.venv 里的 lbm.exe 原是从另一棵检出 D:/yzs/lbm 拷来的启动器**（内嵌别人的 shebang + from cli
  import run），三条腿 exit 1、traceback 落在别人树的冲突标记。`uv sync --reinstall-package lbm`（联网）
  把 lbm==0.2.0 指回本仓，`lbm -c <cfg> --check-config` 恢复；顺带移除另一棵树的 meshio / pymupdf / pypdf /
  rtree / path / nest_asyncio（唯一 import 在 extract_reference_text.py 的 try 里）。新门
  `tests/misc/test_venv_entrypoint.py`（2 腿）钉住 exe 的 venv 根与 editable pth。
- 陈旧门按 R86 翻极性：`test_face_exchange_accounting_is_ax_only` → `..._is_ax_plus_3d`（3D 的 B1 半格通道与
  `_solid_fv.py` 已让 LBM3D 有面通量记账；现在断言 ax 在、3D 在、**2D 不在**）。
- 审计 §5.220 + 设计 §8.76.12：879 K 匹配对的**能量账** —— 固定容量床焓 3D **4401 J** / ax **4443 J**（+0.95 %，
  两格式能量已对齐），辐射单通道 ∫P_rad 5008 / 4609 J ⇒ E_fix/∫P_rad = 0.879 / 0.964，残差 661 / 1074 J 与
  转化率同向（放热反应）；缺口梯子：20 s 床里比参考**多** 543 J（27 W）、150 s **少** 216 J（1.44 W）
  ⇒ 过冲是缺额的 2.5 倍，主问题是早期放太多 + 晚期反应汇，不是缺通道。新欠账 **OI-53**（帧里 TS_dS 恒 0，
  反应功率事后不可恢复）。
- `scripts/experiments/solid_energy_history.py`（Role/Callers 头）+ 门 `tests/core/test_solid_energy_history.py`
  **5 腿**：固定容量焓解析值、辐射通道吃 `--tamb`、缺字段 NO TEETH、单帧 NO TEETH、缺口梯子取参考同刻值。
  口径陷阱写进 docstring：帧容量随质量消耗塌（9.73→3.31 J/K）、3D 键 `TF_S` 对 ax 键 `TS_F`、ax 的 ckpt 落腿根。

- 审计 §5.219 + 设计 §8.76.11：879 K 上第一条 **dt 匹配**的 1.0 mm 跨格式对（ax runs/_r9axdt250 与 3D
  runs/_t879dx10d125，都是 2.5e-3 = 参考自己的 dt）——dX **+2.100 pp**（783 K 同网格 −0.241 pp，比 8.7×）、
  dTS_center +3.744 K、dTS_surf −8.478 K，否证 B 未触发 ⇒ VERDICT RECORDED；「格式差 = −0.744 pp」作废
  （那是 dt 不匹配对），「879 K 没有专属格式差」不变。路径 A（3D 减半 dt，120000 步约 5 h）跑到 20 s 停掉，
  因为它已冗余；代价是 3D 的 dt 响应未测（新欠账 OI-52）。
- `scripts/experiments/sp_judge.py` 新增 `--ax-dt`（缺省 1.25e-3 = 原注册，行为不变），
  S-P3 与 DT-ASYM 都吃它；门 `tests/core/test_sp_judge_dt_asym.py` 扩到 5 腿（override 正反两条）。

- 审计 §5.218 + 设计 §8.76.10：dt 敏感性臂判决（ax 879 K 1.0 mm，剂量匹配 12.5）——把 dt 从 1.25e-3 翻到
  2.5e-3 只让表面动 **2.648 K**（P-B1 PASS）、球心 5.553 K、X 动 **2.844 pp**（P-B2 FAIL，带 1.5 pp）；否证 D/E
  均未触发。第一趟因基配置的 bandPasses 是 3.25 而同时改了剂量（差 47.337 K / 14.041 pp）⇒ dt 与剂量必须先
  分离再归因；P-B2 的 1.5 pp 带小于 ax 自身 dt 散布 2.84 pp，登记为注册缺陷。对 §8.76.8 的后果：879 K 那对
  dt 不匹配，其 |ΔX| = 0.744 pp 小于 dt 转换项 ⇒ 只能支撑「格式差 < 10 pp 带」。路径 A（3D 减半 dt，配置
  configs/park6_3d_2026-11-01/parity/T879_3d150_dx1p0_dt125_fv_ck5.yaml）已起跑。

- 审计 §5.217.4(e) + 新工具 `scripts/experiments/tf_ts_gap.py`：气-固表面温差的符号史显示 5 s 时 3D 气相低于固相表面 61.6 K（ax 7.8 K）、150 s 时 ax 为 +11.1 K 而 3D 为 -22.4 K ⇒ 同剂量对的 -11.1 K 壳层残差是耦合方向问题（相关非因果）；门 `tests/core/test_tf_ts_gap.py` 3 legs。

- 审计 §5.217 + 设计 §8.76.8：879 K 上第一条**两格式剂量相同**的 1.0 mm 对（`runs/_t879dx10d125`，bandPasses
  3.25 → 12.5，增益 0.96578）跑满 150 s，`sp_judge` 判 `S-P0` PASS、`dX = -0.744 pp`（783 K 同网格 -0.241 pp）、
  `dTS_center = -1.809 K`，否证 B（`|dX| > 10 pp`）未触发 ⇒ 879 K **没有专属格式差**；`R9-P0`–`R9-P2` 在 3D 上
  同样 PASS（表面 862.186 K、`X_wood` 79.330 %）。判决前登记的 dt 不对称（ax 1.25e-3 / 3D 2.5e-3，配置名里的
  `d125` 并未改 `DT`）与 `sp_judge` 的 `S-P3` 只约束 ax 腿这两件事一并记入。

- 验收工具的判决标签对齐已注册状态（审计 §5.154、设计 §8.36）：`lbm3d_acceptance.py` 新增 `SUPERSEDED_CRITERIA`
  与第三档退出码——一条被判判据都不剩时退 2 并打印 `NOT JUDGEABLE`，不再把掩码簿记时代的 `t879` X 列
  打成 `NOT ACCEPTED`（rc 1 → 2）；`t783` 的注册判决逐字不变（注记五），现行判据仍是 `t783a` 的 `C-A1`–`C-A3`。
- 审计 §5.153.24 + 设计 §8.19.1：参考 150 s 的 +17.60 K 表面间隙给我方交换导纳设了上界
  `G ≤ 0.315 W/K`（`exchangeCoef ≤ 0.367`，现值 1.716 W/K 需要 30.20 W 而可用输入只有 5.549 W）；
  `O47` 的半程读数（t ≤ 66 s）显示弱耦合触发 `O47-P5` 但只把早期表面压低 1.6/3.4 K，
  所以早期赤字只能由输入支付（等效增益 0.760–0.835）。

- `scripts/experiments/cb_judge.py`: a trimmed checkpoint is no longer read as a `C-B2` failure -
  when no frame sits near 20 s or 50 s the leg is reported `NO TEETH` and the run exits 2, because
  `--depth` early samples can only come from frames and the segment driver deletes old ones.

- `scripts/experiments/ph_judge.py`: mechanical verdict for the deposition-thickness arms
  (design 8.22.4 `P-H1`/`P-H2`/`P-H3`/`P-H4`) from the sampler CSVs; exit 0/1/3/4/5 for the four
  branches and `INCONCLUSIVE`, 2 for `NO TEETH`.  Baseline and low-gain self-tests both land
  `INCONCLUSIVE`, so the bands are not vacuously true.

- 审计 §5.153.23：`cb_judge` 的两处缺牙（错口径崩溃、缺帧被读成 FAIL）与帧保全约定；
  `ph_judge` 的旗标次序与自测读数。

- `scripts/experiments/cb_judge.py`: when `--leg` points at a sampling subdirectory instead of the leg root
  (the frames then live in `DIR/T783/`), it now reports `NO TEETH` and exits 2 instead of crashing on
  `TypeError: unsupported operand type(s) for -: 'NoneType' and 'float'`; the `M2` verdicts are unchanged.

- 审计 §5.153.22 + 设计 §8.18：`M2`（3.1 倍气量）判 FAIL——150 s 表面 +0.023 K、最热气相 +0.89 K、`X_mass` +1.87 pp；
  气量是内部均匀化旋钮而不是表面升温旋钮，早期表面被夹在 `M2`（−25.9 K）与基线（+35.1 K）之间。

- `scripts/experiments/ref_energy_like_for_like.py`: runs the reference three-probe
  parabola estimator on our own fields (where the capacity-weighted mean is
  known) and prints both sides through the same estimator. It quantifies the
  estimator bias (+42 K at 150 s on a rim-hot profile) and retires the
  reported 52 K bulk deficit and 3.6x energy-per-kg gap.

- `scripts/experiments/cb_judge.py`: mechanical judge for the absolute benchmark
  criteria `C-B1`/`C-B2`/`C-B3` (design 8.23): equal-depth surface temperature,
  centre probe, `X_mass` from the three solid species integrals, `NO TEETH` when
  a sample is missing.

- 两条沉积厚度诊断臂配置：T783_shallowband_3d150_fv.yaml（bandThickness 0.001 m、bandAbsorption 270.0）与 T783_deepband_3d150_fv.yaml（0.006 m、44.9），同一增益、只改沉积深度。
- 审计 §5.153：对参考的赤字是剖面形状问题（runs/_oi42g1 早期表面过热 +33…+38 K、t≈85 s 符号翻转、后段 −14.2 K），并给出 C_tot 随转化下降、E 不能跨臂直比的口径警告。
- 设计文档 §8.22：两条沉积厚度对照臂的预测与 P-H1–P-H4 判决规则（写于读数之前）。

- docs(design): 8.20 records what 5.151 changes - the conversion gap is thermal, `O47` is promoted, `M1`/`M2` are low-leverage by construction.
- feat(tools): `gas_gap_profile.py` + `o47_judge.py`; audit 5.150 puts the shell-resolved gas-solid gap on record (ours 3-7x smaller than the reference).
- feat(configs): `T783_o47_gasfilm_3d150_fv.yaml` (exchangeCoef 0.2) and design 8.19 register the OI-47 pricing leg before its reading.
- feat(tools): `solid_energy_audit.py --csv` archives the per-window table (`m3a_energy_windows.csv`), so the 5.147.7 integral stays falsifiable after the frames are slimmed.
- feat(tools): `solid_energy_audit.py --nonrad-pin W` prints the non-radiative column and its integral; `M3a` gives -783.4 J over 150 s, which closes the 5.147.6 caveat for our arm only (the reference keeps it open, 5.147.8)

- **docs(audit)**: **§5.147**——用「只依赖表面温度史」的积分给参考颗粒的吸收功率定价：
  `E_abs = gain·σTamb⁴A·∫(1 − (Ts/Tamb)⁴)dt`。自证腿 `runs/_an783`（gain 0.584179）给 2746.1 J，
  而同一腿账簿存焓 2423.5 J ⇒ 差 322.6 J（11.7 %）正好是气相交换与出流焓的量级。参考的积分只有
  **82.27 s**（我们是 108.75 s，因为它更热），按我们的 gain 只能吸收 2077 J，而 §5.109.5 用同一三条探针
  重建的体均温要求 **2693 J** 已存 ⇒ 矛盾 ⇒ 参考的有效增益 **≥0.757（不含损失）/ ≥0.847（含 320 J 损失）**，
  `gain = 0.584` 被排除。若按 Zuk 的 `cp_s = 2400` 算容量，要求增益 1.010（超过物理上限）⇒ 说明容量或
  重建至少有一处差 ~15 %（归 OI-46）。**H-gain1 由候选升为受支持**；同时记录一条负结果：先试的 1-D 径向
  反演（用三条探针拟合表面通量）不可辨识（`h_v·V = 1.64 W/K` 与辐射同量级），工具未入库。
- **feat(configs)**: 新判据臂 **G1M2** `configs/park6_3d_2026-11-01/parity/T783_g1m2_3d150_fv.yaml`
  （783 K、`bandPasses: 40.0` 即增益 0.99998、再发射 on、`bandSdfMode: analytic`、`faceFlux`、1.0 mm、
  只把 forward 入口 `velocity[2]` 由 0.01 改 0.031 以对齐参考气量），`--check-config` PASSED；
  判决条件写在设计文档 **§8.18.3**（写于任何读数之前：`G1M2-P1` 表面 ±15 K、`X_mass` ±1.5 pp、球心 ±8 K）。
- **fix(tools)**: 三个 host 仪器把固相存储显焓算小 **1/solid = 1/0.6 = 1.6667**——
  `solid_power_parts.py:115`、`q8_conduction_ab.py::_stats`、`solid_source_integral.py` 都写
  `C_SOLID * solid * V * (T-305)`，而算子容量是 `cap_raw = cp*rhos`、`rhos` 已是床密度
  （`rhos = solid*rho_matrix`，§5.92.1 实测 `Σ(S_sp)/rhos = 1.0032`）⇒ 再乘 `solid` 把每份焓压到 5/3。
  **旧读数 -> 新读数**：`runs/_m3a` t=5 s `E` 86.884 -> **144.807 J**、`C_tot` 5.8380 -> **9.7300 J/K**
  （与 §5.69 的 FV 账簿同源）；`OI-19` 的缺额 +8.888 -> **+14.757 W**（43.8 -> 43.6 %）。**所有判决用比值/
  温度/份额，一条判决都不变**。工具新增 `m_s` / `C_tot` 两列自证（审计 §5.145）。
- **feat(tools)**: 新增 `scripts/experiments/solid_energy_audit.py`——按检查点帧打印固相
  `m_s` / `C_tot` / `E` / 体均温，并在相邻帧间给出 `dE/dt`、**质量带出焓** `−dm/dt·cp·(T̄−305)`
  与两者之和（= 算子实际必须供给的功率）；`--rad-closure off` 另打 E = 0 闭合的带源项
  `σTamb⁴·Σ(rad·dx²)`（增益已含在 `rad_surface` 里，不再乘 gain）。`runs/_m3a` 实测：辐射 25.2361 W
  恒定、`dE/dt` 30.07 → −0.28 W、95–100 s 质量带出焓 13.2 W ⇒ 后段存储下降是化学带走质量，不是热流失。
- **feat(tools)**: 新增 `scripts/experiments/m_judge.py`——按设计文档 §8.18 的四条带机械判决
  `M3a`(表面 756–781 K) / `M3b`(730–750 K) / `M1`(+2…+6 K) / `M2`(表面 +10…+30 K 且最热气相 +20…+50 K)；
  没有 `--leg` 标签命中已注册带 ⇒ `NO TEETH` 退 2（什么都没判不算通过，R62），带外退 1。
- **feat(scalar)**: 新增 `radiationProperties.bandReemission: on|off`（2D/3D 带状沉积），把「弥散相不再发射」
  （OpenFOAM `heterogeneousP1` 的 `E 0.0`）变成可跑的闭合：`off` 时 `solid_radiation` 的驱动退成
  `eps*sigma*(S/V*dx)*Tamb^4`（仍经 `quartic_exchange(0.0, T_amb)` 求 `Tamb^4`，不形成 `O(T^4)` 中间量）。
  **旧行为 -> 新行为**：此前只有带再发射一种闭合；现在缺省 `on` 逐字不变（`ti.static` 只做编译期剪枝），
  `off` 是显式 opt-in。`deposition: surface` 上写该键、或未知取值都点名 raise（R16），轴对称响亮
  `NotImplementedError`（R13：ax 的带状源走自己的体积闭合）。门 `tests/core/test_band_reemission.py`
  3 腿（值口径 / 契约 / 内核算术，种回 1 红）+ 连带 44 passed。

- **docs(audit)**: 新增 §5.143 —— `OI-42` 的面积/增益定价腿 `runs/_oi42g1`（`bandPasses` 3.25 → 40.0，
  `gain 0.99998`，其余逐字同基线）跑完 150 s：`X_mass` 13.878 → **41.676 %**、表面 653.165 → **742.392 K**、
  球心 481.150 → **531.238 K**、`sum(rad·dx²)` x1.71177。`P-OI42-1/2/3` PASS、`P-OI42-4` **FAIL**——FAIL 的
  原因是判据设计错（`P_rad` 不是外生量：面积 x 驱动塌缩 0.6368 对实测 0.7623，有效辐射温度 733.5 K），
  面积侧前提已由 50 s 帧验过。壳吸收的第一性积分给出漫射、通量加权的 **F = 0.5847**（平均路径 5.3192 mm），
  所以 `bandPasses 3.25` 的 0.584179 是几何正确答案（差 0.09 %）⇒ **`OI-42` 关闭、缺省不动**。参考 `E = 0`
  的净输入约 0.585 σTamb⁴，要在 757 K 上用带再发射闭合给同样净输入需 gain 4.63 > 1 ⇒ 参考是另一个闭合，
  不是更大增益。新登记 `OI-46`。
- **docs(design)**: 设计文档 §8.16.1 落判决，§8.18 补记 `M3a`（增益 0.584179 + 关发射）才是参考闭合的
  忠实复刻（716 K 处净输入 12430 W/m² 对参考 12477 W/m²，差 0.4 %），`M3b`（0.2366）降为薄壳估计对照腿。
- **docs(audit)**: 新增 §5.142 —— 把 OpenFOAM 参考算例 `macroTGA_879K` 的输入逐项对上 park6：`blockMeshDict`
  （半径 53 mm 圆柱 vs 我们 53x53 mm 方盒，**截面 3.14x**）、`patches`（拓扑同）、`save879__T/U`（inlet 0.075 速度
  `(0 0 0.01)` 与我们逐字同）、`solidThermophysicalProperties`（`K wood 0.341` = 0.6x0.2046、`K char 0.156` =
  0.6x0.0936 ⇒ **固相导热口径与我们逐字相同，OI-42 残差不是 k**）、`heatTransferProperties`（h 2.0 / SAV 1e5
  逐字同）、`radiationProperties`（`borderAs 180` / `borderL 1.5e-3` 同，但 **`E 0.0` 无再发射** vs 我们的
  `-eps*sigma*T^4`）、`chemistryProperties`（3 条 Arrhenius 的 Ea 148/116/158 kJ/mol 对应我们的 R1/R3/R4，
  `wood = targas` 的 A 是 2.0e10 对我们 1.08e10）。结论：**「X_mass 13.9 % 对参考 42.5 %」不能当求解器精度判据**，
  三处 setup 差（截面 3.14x、辐射闭合、气相初温）各自都能移动表面几十 K。新登记 OI-43（无再发射）、
  OI-44（气相初温）、OI-45（截面/气量）。**旧行为 → 新行为**：此前把该比值当「绝对精度缺口」挂在验收线上，
  现在记为「量级参考」，良定义判据只留同 setup 的 `C-A1`–`C-A3`。
- **feat(tools)**: 新增 `scripts/experiments/oi42_judge.py` —— 把设计文档 §8.16 的四条 `OI-42` 判据做成
  仪器：`P-OI42-1` 表面温度落在 [690, 745] K 且比基线高 ≥35 K、`P-OI42-2` `X_mass ≥ 20 %`、`P-OI42-3`
  球心落在 [495, 535] K、`P-OI42-4` `sum(rad·dx²)` 对 `2.0268e-03 m²` 在 ±1 % 内且 `P_rad` 比值对
  `1.712` 在 ±2 % 内（判据逐字来自 §8.16，读数前写好）。帧侧直接复用 `solid_power_parts.parts()`，
  因此 `P_rad` 与 §5.130 逐位可比；样本不在容差内、缺文件、缺帧一律 `NO TEETH` 退 2。审计 §5.141：
  几何侧先行读数 `sum(rad·dx²) = 2.026789e-03`（对预注册偏 −0.0005 %）、面积比 1.71177（对 1.712 偏
  −0.013 %），`n(rad>0)` 与基线逐位相同 4708 格；活性自证 = 基线对自己的四条全 FAIL（rc 1）＋ 定价腿读
  t=150 s 而只到 78 s 时拒判（rc 2）。`P_rad` 比值要等 150 s（`q_rad ∝ 783⁴ − T⁴`，中间态比值混着增益与温度）。
- **feat(tools)**: `scripts/experiments/lbm3d_acceptance.py` 补上解析口径的电池 `t783a` —— 表
  `tests/docs/experiments/park6_3d_2026-11-01/lbm3d_acceptance_legs_analytic.csv` 上 `C1`/`C2` 按 `R86`
  翻极性记 `RECORDED`（这两条的机制主张是「跨网格反号、零点在括号内」，而解析簿记下 1.0 mm 的
  `ΔTS_center` 已是 −0.083 K、0.80 mm 是 +0.487 K，同号且远在容差内，旧判据会把一张正确的表读成 FAIL），
  改由 `C-A1 |dTS_center| <= 2.0 K` / `C-A2 |dX| <= 1.5 pp` 在**每个** 3D 网格上判一次；`ax_by_dx` 让
  0.80 mm 的 3D 腿对同网格的 ax 腿（`C3`/`C4` 仍按注册定义用 1.0 mm 参照，detail 里写明 `vs ax:1.0mm`）。
  **旧行为** = 任何表都按掩码口径判 `C1`/`C2`；**新行为** = 电池名在 `ANALYTIC_BATTERIES` 里才切解析口径，
  手写表与 `t783`/`t879` 电池逐字不变。理由：`A4` 的最后一格（`C1`/`C2` 在解析口径下翻极性）此前只写在
  设计文档里，仪器仍只认掩码表 ⇒ 判决不可机械复现。读数：四条 `C-A` 用掉容差的 24 % / 4 % / 23 % / 16 %，
  末行 `ACCEPTED`。门 `tests/misc/test_acceptance_analytic_battery.py` 5 腿（0.38 s，种回 1 / 2 failed）。
  退役条件 = 掩码簿记被彻底移除（届时 `t783` 电池一起删）。
- **docs(audit)**: 新增 `§5.138` —— 把**绝对**转化率差距归因到颗粒升温史而不是动力学。参考腿
  `data/reference/park_macro_tga/783K/of3d`（`porousGasificationFoam`、18132 格、`m0 = 5.426059616e-03 kg` ⇒
  632 kg/m³，与 park6 同一 12.7 mm 颗粒）在 150 s 给 `X_mass 42.53 %` / `X_wood 56.88 %`，我们
  `runs/_an783` 是 13.9 % / 18.6 %。把参考的**固相三探针温度史**喂给 `pyrolysis_network_0d`，我们的六步
  网络给 `X_mass 47.58 %` / `X_wood 58.62 %`（参考 42.53 / 56.88，+12 % / +3 %），`of` 三步网络给
  53.45 / 64.43 ⇒ 动力学不慢；我们的网络在自己的温度史上给 14.99 / 19.78 %（求解器 13.88 / 18.64 %，
  活性腿）。差距在热场：150 s 时 `r = 12.2 mm` 参考固相 756.6 K、我们 653.2 K（−104 K），球心 532.1 对
  481.2 K（−51 K）。第一候选是辐射簿的有效面积 `sum(rad_surface·dx²) = 1.184031e-03 m²` = 几何
  `4πR² = 2.028e-03 m²` 的 **58.3 %**（恰为 `bandPasses` 增益 0.5842，吸收与发射同一因子），折算平衡
  表面温度 736.4 K 对 756.6 K（解释 83/104 K）。登记 `OI-42`。同时记下 `ofax` 参考腿是 ±1.5° 楔形、
  `theta_scale = 120`、壳层比 of3d 冷 145 K，**不得**当热场替身（本轮第一版据此误报 2.8× 动力学差，已撤回）。
- **docs(audit)**: 新增 `§5.139` —— `A2-i` **PASS**：省键腿 `runs/_an783i` 与显式 `analytic` 腿 `runs/_an783`
  的 `wood`/`char`/`intermediate` 三条积分序列 `n = 151/151`、时间戳相同、`max|d| = 0.000e+00`，末帧
  `solid`/`TS_S`/`TF_S` 逐位相等、`t` 同为 150.068603515625 s。至此 `A1`/`A2-i`/`A2-ii`/`A3` 四臂全过，
  设计文档 `§8.15` 的 `C-A1`–`C-A3` 成为现行判据；`C7`/`C7-R`/`C7-R879` 按 `R86` 记 `SUPERSEDED-BY-
DEFAULT-FLIP`、`C1`/`C2` 记 `SUPERSEDED-BY-OPERATOR`、`C3`/`C4` 仍 `RECORD_ONLY`——旧 FAIL 读数原样保留，
  只是不再作现行判据。验收表顶部加「口径注记七」。
- **docs(experiments)**: 欠账清单补「`A2-i` PASS / `OI-36` CLOSED / 新开 `OI-42`」；设计文档 `§8.15` 标题
  从「提案」改为「2026-11-25 生效」，《`A2-i` 前提》一节补上逐位读数。
- **feat(scalar)**: `radiationProperties.bandSdfMode` 的缺省改为按维度解析（提交 `8112658d`）：**旧行为** = 不写该键一律走掩码书（`continuous_band_weights` + 格心深度）；**新行为** = 3-D 场（`np.ndim(s) == 3`）缺键取 `analytic`（逐格体积积分），2-D/轴对称缺键仍 `mask`，显式值永不覆盖，且只在 `deposition: band` 时才写键（`surface` 配置的杂键检查不变）。理由：0.80/1.0 mm 的跨格式差在解析簿记下全部塌掉（`§5.135`/`§5.136`：`|ΔTS_center|` 4.691→0.083 K、3.114→0.487 K、7.096→0.611 K；`|Δrate|` 2.317→0.043 %、1.600→0.207 %、2.433→**0.094 %**），说明掩码书的格心量化是两格式唯一的系统差；退役条件 = `A2-i` 逐位复现通过且 `C1`/`C2` 门按 `R86` 翻极性完成。爆炸半径：`git ls-files configs tests/docs/experiments` 中 176 个 3-D 配置缺该键（286 个 ax 配置不受影响）。
- **docs(audit)**: 新增 `§5.137`（+ 设计文档 `§8.14.6`）——翻转落地的三条不变量（显式不覆盖 / 只写 `band` / 场秩判维度而非 `lb.nz`）与 **`A2-ii` PASS**：0.80 mm 真配置（`T783_park6_3d_judge_dx0p80_fv_chord_ck5.yaml`）的省键臂与显式 `analytic` 臂 `sha256[:16] = 9cc43b95b896e4a3`、`Σ rad·V = 9.472249091e−07`、8442 格、峰值 0.368392 **逐位相同**，显式 `mask` 臂 `824360f3311233e0` / 6494 格 / 0.500101 可分辨（逐带最大差 13.1 pp）；ax 侧 `arm absent` 给 `effective=mask`、`Σ rad·V = 1.184031138e−06`（与已入库 ax 腿一致到印刷位）。`G2` 用隔离树 A/B 复验掩码路径逐位不变（`git archive 8112658d~1 src` 与工作树都是 `mask md5 adbeaba8f5ebd6c2b1c14035ffd2545d`、`total 0.0011840311367901837`、3100 格、`cell-weighted-centre`），并勘误 `§5.134.7` 引用的 `sv sha 134319a7…`（出自另一探针的哈希口径，复算不到）。门 `test_band_sdf_mode.py` + `test_band_sdf_3d.py` = 20 passed / 4.74 s，加两条配置门 = 34 passed / 11.98 s。
- **docs(design)**: `§8.14.4` 把 `bandSdfMode` 缺省翻转的落地形态钉准，三处自我勘误：① 缺省**不能**在 `_resolve_radiation_deposition`（`src/LBM/app.py:2002`）里解析——它看不到场，真正的落点是 `_load_radiation_props`（`:2226`）里的调用点 `:2234`；② 判维度**不能**用 `lb.nz`（`LBM_ax` 也有 `nz`，会把轴对称误判成 3-D），用场秩 `np.ndim(s) == 3`（与 `_band_sv_continuous:1755` 的守卫同源）；③ 默认键**只在 `deposition == band` 时写入**，否则每一条 `deposition: surface` 配置会被杂键检查（`:2048-2057`）变成加载期硬失败。`A2` 拆成两臂：`A2-i` 显式 `analytic` 腿在翻转树上重跑 150 s 必须与 `runs/_an783` 逐位相同；`A2-ii` 省键 3D 配置的初始化期沉积必须与显式 `analytic` 孪生逐位相同、与 `mask` 孪生逐带差 ≥8 pp。
- **feat(tools)**: 新增 `scripts/experiments/band_default_probe.py` —— 单臂起一条 `SimulationRunner`，在 `init_simulation` 之后打印 `TS.radiation_surface` 的 `sha256` 前 16 位 / `total` / `cells` / `max`（`--arm absent|analytic|mask`；一进程一臂是 `R60` 要求），`A2-ii` 靠它 2–3 min 取证而不必跑 150 s 腿。
- **docs(audit)**: 新增 `§5.135` —— `bandSdfMode: analytic` 的 0.80 mm 判据腿（`runs/_an783dx08c`，783 K、弦长、150 s）让 **`A1` 三条全过**：`|ΔTS_center|` **+0.487 K**（480.444 对 479.957，容差 2.0）、`|ΔX|` **+0.350 pp**（18.511 对 18.161，容差 1.5）、`|Δrate|` **0.207 %**（1.75623 对 1.75260 K/s，容差 2.0 %）⇒ `mask` 的 3.114 K / 0.705 pp / 1.600 % 被压到 15.6 % / 49.6 % / 12.9 %，预测带（0.3–1.2 K / 0.1–0.6 pp / 0.05–0.6 %）逐条命中。同腿 `mask` → `analytic` 位移：`X` +1.055 pp、`TS_center` +3.600 K、壳层 −1.352 K、升温率 +1.82 %。`P-134` 与 `A1` 是两套判据（`P-b` 仍 FAIL、`P-c` 读到 0.207 % ⇒ `INCONCLUSIVE`，因为残差已被消掉而不是「只是口径」）。
- **docs(design)**: `§8.14.3` 记 `A1` PASS 并重述 `A4`——`C3`/`C4` 不可测（879 K 0.80 mm 腿不存在），而 `C1`/`C2` 的机制主张（1.0 mm 的 +9.5 K/+4.1 pp 是离散化、加密反号）在解析簿记下**失去对象**（1.0 mm 的 `ΔTS_center` 已 −0.083 K、0.80 mm +0.487 K，`ΔX` 两侧同号）⇒ 翻转后必须记 `SUPERSEDED-BY-OPERATOR`，门翻极性成「解析口径下两格式差 ≤2 K / ≤1.5 pp」（`R86`）。`A3`（879 K、1.0 mm、解析，`runs/_an879`）已启动，判据 `|Δrate| ≤ 2.0 %`（`mask` 2.433 %）。
- **docs(design)**: `§8.14.2` 量出翻转 `bandSdfMode` 缺省的爆炸半径：`git ls-files configs tests/docs/experiments` 的 884 个 `.yaml` 里 **462 个**含 `bandAbsorption`（286 ax、176 3D），显式写 `bandSdfMode` 的只有 4 个且都是 `analytic` ⇒ 翻转会移动 **172 个 3D 配置**；缺省分支必须按维度解析（`analytic` 在 2D/ax 是 `R16` 硬失败），且 `G2` 指纹（`sv sha 134319a7` / `total 1781745.4429734177` / 3100 格）必须在翻转树上用显式 `mask` 重跑复现。
- **feat(tools)**: `p134_judge.py` 增打同腿 `pair:` 行——从 `wood_S_global_integral.csv` 算 `X = 1 − wood_S(t)/wood_S(t0)`（`t0` = 首个样本）并打印 `mask` → `analytic` 的 `ΔX`，`A5` 的成对读数表直接取这一行（本轮自检：1.0 mm +1.382 pp、0.80 mm +1.055 pp）。
- **docs(audit)**: `§5.134.9` 给出 `bandSdfMode: analytic` 判决腿（`runs/_an783`，1.0 mm、弦长、150 s）的逐字判决：`P-a` **PASS**（首 0.5 mm 29.7 %、1.0–1.5 mm 21.2 %，都在注册带内）、`P-b` **FAIL**（壳层 −1.64 K 对 [−25,−5]、球心 +4.61 K 对 [0,+3]；FAIL 的原因是注册带按「解耦热容」估的，而壳层被气相 1.716 W/K 钳住，带子不改）、`P-c` 待 0.80 mm 腿。同一腿上量到 **1.0 mm 跨格式差几乎全塌**：`\|ΔTS_center\|` 4.691 → **0.083 K**、`\|Δrate\|` 2.317 → **0.043 %**、`ΔX` +1.140 → **−0.241 pp**（ax 侧本来就是解析壳积分，§5.127）⇒ 3D 的辐射剂量量化就是 1.0 mm 跨格式差的全部来源，与 ε=0 孪生的 0.002 K / 0.522 %（§5.125.7）互证。场与化学位移：`X` 17.254 → **18.635 %**（+1.381 pp）、`TS_center` +4.608 K、`TS_surface` −15.199 K、`char_S` +3.9 %、`inter_S` +7.9 %。注册判决**不加冕**（`C7` 仍 FAIL、`C7-R` 仍 1.0 mm FAIL 2.317 % / 0.80 mm PASS 1.600 %）；新配置 `T783_an0p8_chord_3d150_fv.yaml`（`runs/_an783dx08c`）已在跑，为 `P-c` 的 0.80 mm 带内读数。同时修 `p134_judge.py`：缺 `--ax` 时不再把 `P-c` 静默 `SKIPPED` 并计入通过，改为打印 `NOT JUDGED` 并返回 3（`PARTIAL`）。
- **docs(audit)**: `§5.125.7` 记 3D 关辐射臂（`runs/_r0dx08c`，0.80 mm、弦长、ε=0、150 s）：`X` **0.000 %**、`TS_center` **340.164 K**、升温率 **0.35077 K/s**。与 ax 臂（340.162 K / 0.35260 K/s）并排后两条结论落地：① **ε=0 时两格式球心只差 0.002 K**，说明导热/体积换热/对流/投影/固相面通量之间无可分辨差，ε=1 时的 3.114 K（0.80 mm）/4.691 K（1.0 mm）100 % 记在辐射剂量落点（与 `§5.130.7` 的 1.73×/1.23×/0.26× 同向）；② 升温率的 `|Δrate|/mean` 从 **1.600 %（ε=1）** 落到 **0.522 %（ε=0）**，差值 1.08 pp 就是辐射落点及其化学后果的份额（67 %）。净输入分解（`solid_power_parts.py` 同帧）：ε=0 时 `P_rad` 逐位 0、`P_exch` +5.9215 W、net +5.9215 W、`E` 418.071 J；ε=1 时 +12.8600/−5.3999/+7.4601 W、1454.449 J ⇒ 辐射单独给 12.86 W（毛输入的 70 %）、存焓多 1036 J。`R0-P1/P2` 仍按构造作废，本条只作事后记账，不改 `C7`/`C7-R`。
- **feat(scalar)**: `radiationProperties.bandSdfMode: analytic` 接线落地（提交 `5be9f318`）：3D 带沉积的剂量改成逐格体积积分 `∫ a_s e^{-a_s d} dV`（半径取 PLIC 面积 `A = 4*pi*R^2`、球心取固相体积加权质心、按 `s_frac/fill` 缩放，再走同一个 `gain*area` 归一化 ⇒ **吸收总量不变，只动落点**）；剂量加权平均深度 0.694 mm 对闭式 Beer-Lambert 0.685 mm（+1.3 %），掩码书 0.776 mm（+13 %）。缺省仍是 `mask` 且**逐位不变**（指纹 `sv sha 134319a7` / `total 1781745.4429734177` / 3100 格），因为 t783 C1–C4、C7 判决对、879 K 两对、Q8 A/B 全部产自掩码书；2-D/轴对称写 `analytic`、或 analytic 缺 PLIC 面积，都点名 raise（R16）。加载器新增 `bandSdfMode`（`mask|analytic`）与 `bandSdfSub`（整数 `[1,16]`，缺省 4；非 analytic 时 warning 说明被忽略），`_config_validator.py` 同步枚举/范围检查。门 `tests/core/test_band_sdf_mode.py` 8 腿（掩码==缺省逐位、analytic 总量 1e-12 且平均深度对闭式 2 %、`diag["weight"]=="volume-integral"`、2-D 拒绝、未知模式点名、加载器四条），种回三处各红一腿；辐射相关 8 个门文件 95 passed / 52.93 s。审计 `§5.134.7`；判决腿 `configs/park6_3d_2026-11-01/parity/T783_an1p0_chord_3d150_fv.yaml`（`runs/_an783`）待跑 `P-a/P-b/P-c`。
- feat(tools): `p134_judge.py` 机械判 §5.134.4 预注册的 `P-a`/`P-b`/`P-c` 三条带（缺省即注册值，几何直接 import `band_depth_parity_probe`），`--new` 不换腿时必然 FAIL；退出码 0/1/2/3 区分通过、带外、`NO TEETH`、`P-a VOID`。
- **feat(tools)**: `scripts/experiments/band_depth_parity_probe.py` 新增 `--d3-analytic-shell`（+ `--sub`），在真帧上把 3D 的带权重换成解析体积积分再与 stored 逐带比；`--frame 3d=runs/_chord783/ckpt:3d:0.001 --d3-analytic-shell` 逐位复现审计 §5.134.2（29.8/34.2/21.2/6.5 对 stored 40.2/39.9/8.0/0.0）。
- **feat(scalar)**: `src/LBM/GEO/sdf.py` 新增 `band_cell_integrals_3d`（3D 带沉积的解析体积积分参考实现，**无调用点**）：对每格做中点细分体积积分 `∫ a_s e^{-a_s d} dV`，返回 `(integral, fill)`；新门 `tests/core/test_band_sdf_3d.py` 10 腿 / 2.03 s，判据全对闭式（总量 `∫_0^λ a e^{-as}·4π(R−s)² ds`、`fill` 对 `(4/3)πR³`、立方对称 `rtol 1e-12`、剂量加权深度对 Beer-Lambert 0.716 mm、整格带外逐位为零），两条带牙腿（点测 vs 体积积分首 0.5 mm 42.99 % vs 32.75 %，切格承担 42 % 剂量），种回去掉带截断 5 failed、`dV` 写错 4 failed。真实帧（`runs/_chord783` 末帧）实测：首 0.5 mm 剂量份额 40.21 % → **29.81 %**、1.0–1.5 mm 8.02 % → 21.23 %、1.5–2.5 mm 0 → 6.55 %，**总量不变**。审计新增 `§5.134`（仪器/读数/移动量 + `P-a/P-b/P-c` 预注册），设计文档 `§8.12` 定落地形态 `radiationProperties.bandSdfMode: mask|analytic`（缺省 `mask` 逐位不变，2D/ax 写 `analytic` 点名 raise）与五条门，并明令禁止把 `analytic` 直接设成缺省（会移动 t783 已 ACCEPTED 的 C1–C4 与 C7 判决腿）。
- **docs(audit)**: `§5.133` 把「tar 产率 1.44 倍」追到根因 —— 新增 `scripts/experiments/species_selectivity.py`（把每个物种折成 kg 并拆颗粒内/颗粒外），发现跨格式差全在**炉膛**（颗粒内 ax/3D 的 char 0.912、syngas 1.014、tar 1.183，总账却是 0.368/0.241/1.441）；再量同一物理点的 `Σφ/理想气体密度`：3D 从 485 K 的 1.084 涨到 783 K 的 **2.561**，ax 恒 0.98–1.26 ⇒ 3D 的 `raw_S` 是参考密度浓度、ax 的 `S·rho·lam` 跟随 1/T，**783 K 差 2.56 倍**（对 `Ea = 108 kJ/mol` 等效 +44 K）。`OI-32` 改 CONFIRMED、`§5.128` 的「速率中性」作废、预注册 `P-133`。
- **docs(audit)**: `§5.132.6`/`§5.132.7` 把单位修好后的 tar 产率补齐：`tar/wood₀` 3D 1.325 %(1.0 mm)/1.364 %(0.80 mm)、ax 1.909 %/1.970 % ⇒ 原样列的 3.22× 是单位、修正后的 **1.44×**（两网格稳定到 0.2 %）才是模型差；而这 1.44 倍**不是**温度造成的（ax 内区比 3D 热 4–7 K，按 `Ea = 108 kJ/mol` 应更少），登记 `OI-41`（需 kernel 侧分反应台账）。\n
- **docs(audit)**: 新增 `§5.132`——撤回 `OI-39`：`lam = P0/(R*T)` 可从 ckpt 的 `TF_S` 加配置 `gasState` 闭式复算，
  按 `lam` 加权后 ax 的逐格 `Σ_j dS_j` 闭合到 f32 零（278/278、424/424 格，均值 −0.00000），最佳单一常数 0.53 仍留 0.5 % 残差 ⇒
  是逐格温度换算不是拟合；ax 的源项记账没有欠账。同时新开 `OI-40`：`src/LBM/sampling.py:403-441` 对 ax 气相挂格点 `rho`,
  而代码的绝对浓度是 `phi = S*rho*lam` ⇒ ax 的 `tar_S`/`syngas_S` 等 `global_integral` 列 = `Σ phi/lam·V`，床温下比质量大 2.23 倍
  （3D 解析到 `raw_S` 的 kg/m³、固相 FIX 列均不受影响）；气相库存的跨格式绝对比废，按 tar/wood0 归一化：3D 1.325 %、ax 原样 4.262 %、ax 修正 1.909 % ⇒ 原样比 3.22× 是单位，    修正比 1.441×（0.80 mm 1.444×）才是模型差，且两网格稳定到 0.2 %。

- **docs(audit)**: 新增 `§5.131`——物种源项的**逐步质量闭合**：3D 三条腿（1.0/0.80 mm、783/879 K）
  逐格 `Σ_j dS_j` 到 f32 精度为零（正负格数各半），ax 两条腿每个反应格都为正（+0.15…+0.25 of scale）；
  但 `src/LBM/LBM_ax/_chemical.py:661-671` 把非 FIX 块除以 `lam = rho_phys/rho_lattice` 后才写，
  `lam` 不在 ckpt 里 ⇒ ax 的闭合**不可判**，新开 `OI-39`（存 `lam`/`rho_phys` 或内核侧质量台账）。
  同时结掉「域内物种合计 89.8 %/91.1 %」：缺额在边界出口（R90 家族采样面），库存闭合不能当判据。
  新工具 `scripts/experiments/species_closure.py`。

- **docs(audit)**: `§5.130.7` 把 `§5.130` 的「净输入相等」细化到逐深度：外生沉积 `P_rad` 的 3D/ax 比值 0.00–0.50 mm **1.73×**、0.50–1.00 mm **1.23×**、1.00–1.50 mm **0.26×**（3D 压在最外层），总量相等是两条通道抵消的结果；落点差转 `OI-36` 的 `P-b` 定量。

- **feat(tools)**: `scripts/experiments/solid_power_parts.py` 把固相热输入拆成辐射带源与 LTNE 换热；783 K 同帧读数给出净输入跨格式相等（1.0 mm −0.05 %、0.80 mm +0.85 %），而球心升温率差 2.317 % / 1.600 % ⇒ `C7-R` 的残差是分布不是输入（审计 `§5.130`）；`R0-P1/P2` 的落点判决按构造不可达，转给 `OI-36` 的 `P-b`。

- **docs(design)**: 新增 `docs/design/band_sdf_3d_analytic.md`（OI-36 提案）：3D 球面带沉积走掩码 EDT，把 45.4 %（解析 27.7 %）剂量压在最先 0.5 mm；提案给 3D 补 `band_cell_integrals_3d` 与 `bandSdfMode: analytic`（缺省 `mask` 逐位不变），附预测表（1.0 mm `−17.7/−9.2/+17.9/+9.0 pp`）、五条门与 `P-a`/`P-b`/`P-c` 预注册。未实现。

- **审计 `§5.128`：物种浓度把手收窄（`OI-32`）——ax 的物种总量被 EOS 密度钉住、3D 是自由态变量，但对 park6 的一阶单反应物网络速率中性**：
  上一轮探针的「ax `Σg/ρ` 比 `S` 小 400 倍」是读错量纲（`_ax_conc_nonfix` 的 `r_field` 是半径米、`lam = P0/(R T)` 又漏乘），
  本轮乘过 `lam` 后重读同帧：ax 的 `Σφ/ρ_phys` 恒等于 `ΣS`（1.011，代数恒等式），3D 的 `Σφ/ρ_phys` 从 0.90 走到 2.32 ⇒
  3D 的 `raw_S` 总量是自己守恒、与流场密度解耦的自由态变量。但 park6 七条反应全是单反应物、非 `elementary`，
  `kr_folded = kr_raw`、`consumed = φ(1 − exp(−k dt))` ⇒ 每步消耗比例与 φ 标度无关，**X 差不能记在这条上**；
  仍敏感的是反应热幅值（与 `OI-37` 同框）、气相质量注入与多反应物/elementary 网络。`OI-32` 退役条件改为
  「uniform 状态下两格式同一微步 `dS` 对拍门」。本轮未改 `src/`（3D 关辐射腿在分段跑）。

- **`C7-R879` 前瞻注册并 FAIL 在 2.433 %；相对升温率差是网格的函数、对炉温近乎不敏感（审计 `§5.126`、设计文档 `§8.11.1`）**：
  `C7-R` 在 0.80 mm 是追溯判定，故先注册一个独立点（879 K、1.0 mm、弦长 `faceFlux` 对，X/TS 已发表但升温率从未算过，
  容差同 2.0 %，预测 `|Δrate| ∈ [2.5, 4.0] %`）再读数：3D 2.32061 / ax 2.37777 K/s ⇒ **2.433 %**，超容差 122 % ⇒ **FAIL**
  （预测方向对、带低估 0.067 pp，如实记）。同一 1.0 mm 网格上 783 → 879 K 把两格式速率各抬 34.8 %/34.9 %，而相对差只动
  0.116 pp ⇒ `ΔTS_center` 4.691 → 7.096 K 的 +51 % 几乎全是标度效应；反过来 1.0 → 0.80 mm 把相对差压 0.72 pp ⇒
  **相对差随网格走、对炉温不敏感**，0.80 之后的 1.6–1.8 % 平台才是模型份额。`§5.114` 判决总表加 `C7-R` 行（0.80 PASS / 1.0 FAIL）
  与 `5.114.4`（`P-66`、`C7-60` = VOID；`OI-34` RETIRED），验收状态仍是**未达成**。
- **审计 §5.125（`OI-34` 作废）**：判据算例两格式的气相扩散率都是同一个常数
  `8.92770945475e-05 m²/s`，ax 的 `Tref` 只服务 `diffusitivity.type: Schmidt`（本算例不用）与
  Eucken 的动态 μ（不读 `Tref`）⇒ 它不改 μ/k/D，不是 `C7-R` 1.6 % 平台的解释；
  不为它给 2D/3D 补 Tref 语法。同节预注册 `R0-P3a/P3b`（0.80 mm ε=0 孪生，判辐射沉积份额是否为平台来源）。
- **审计 §5.124 + 设计文档 §8.11（`C7-R` 归一化升温率）**：新工具 `scripts/experiments/rate_agreement.py`；
  三档网格的跨格式升温率差 2.317 %（1.0 mm）/ **1.600 %**（0.80 mm）/ 1.775 %（0.66 mm，ax `DT 0.00125`），
  符号稳定且 0.80 之后**平在 1.6–1.8 %**（不随加密归零 ⇒ 模型差不是离散差）。`C7-R` 的 2.0 % 门槛由
  `C7b` 已接受的 5.191 K 折算（3.44 K @ 100 s），0.80 mm PASS、1.0 mm FAIL；`C7` 的 FAIL 不改写，
  `C7-R` 在 0.80 mm 标「追溯判定」、0.60 mm 记 `VOID`。下一个可量化通道是 `OI-34`（Tref 锚）。
- **审计 §5.121–§5.123（879 K 弦长跨格式对、OI-38 探针、`P-DT`）**：弦长口径下 879 K 的 1.0 mm 跨格式
  差从 4.63 倍收到 1.066 倍（`ΔX +3.974 pp`、`ΔTS_center +7.096 K`，诊断腿非判据）；0.66 mm ax 的 NaN
  只有 `DT` 减半能救，四条命名通道（TS 子步、压力投影、固相面通量、Darcy）逐条被否；`P-DT` 判 FAIL
  （`|ΔX| 0.409 pp` 超限 2.7 倍）⇒ `P-66`、`C7-60` 一并 `VOID`，`OI-38` 以「该网格族本机不可用」退役；
  `DT 0.00125` 诊断腿否证 `OI-35` 的幂律（`ΔTS_center` 4.691 → 3.114 → **3.522** K，先降后升）。
- **P-0D 在 1 s 帧上判红：P-0D-1/P-0D-2 过、P-0D-3 不过；0.66 mm 的 ax 腿启动即 NaN，P-66 四条带全 VOID（审计 `§5.119`/`§5.120`，新 `OI-38`）**：0.66 mm 判据腿（1 s 检查点）跑完后按 §5.118.6 重算 145.06→150.07 s 的逐窗簿记：逐窗残差 −1.512 / −1.524 / −1.537 / −1.551 / −1.568 W，极差 **0.056 W**（15 s 帧距上同一段腿是 0.165 W）⇒ P-0D-1 PASS；五个窗的 `res·dt` 之和 −7.700 J 与 `solid_energy_closure.py` 整段残差**逐位相同** ⇒ P-0D-2 PASS；逐壳末窗份额 0–3 mm +0.9 % / 3–6 +6.8 % / 6–9 **+16.9 %** / 9–12.5 +65.8 % / 12.5–12.7 +5.3 % ⇒ 0–9 mm 合计 **24.6 % > 15 %** ⇒ P-0D-3 FAIL、总判 **P-0D FAIL**。判红的原因是**判据的分布假设**而非窗化：145→150 s 的逐壳物种增量里 tar 与 syngas **处处在增**（tar 全域 +1.15e+04，0–3 mm 也 +6.61），内层没有 tar 的二次反应可放热；要把逐壳热量归到六个反应上需要反应进度，而帧只有库存（OI-37）⇒ 另立 **P-0D-3'**（逐壳残差对全物种计量残差 ≤ 0.3 W/壳，前置 OI-37），P-0D 的口径不改。同轮 0.66 mm 的两条腿：3D 腿到 150.001 s，X **17.287 %**、`TS_center` **475.554 K**、`TS_surface` 647.758 K、char 1.5218e−05（与 1.0 mm 的 X 差 0.033 pp、球心差 0.988 K ⇒ 3D 侧已平）；ax 腿（41×455、DX 0.00066、DT 0.0025）第 200 步 `V: NaN/Inf at (0,0)`、第 400 步 `TS: NaN/Inf at (0,208)`，采样 CSV 从 t = 1.0 s 起全 `nan`，而同配置族的 0.80 / 1.0 mm ax 腿正常 ⇒ 触发条件含 DX × DT，登记 **OI-38**（候选：显式固相面通量子步/容量地板、轴行 1/r、band 支撑壳 2.27 格、组分扩散撞 R28 地板）。按设计文档 §8.7「NaN ⇒ VOID，不用 1.0 mm 顶替」，`P-66-T`/`P-66-T-rate`/`P-66-X`/`P-66-B''` **全部 VOID**，`C7` 的 FAIL 不变；0.66 只提供 3D 单边信息，「加密能否把跨格式差压进 2 K」在该点上未被回答。**`C7-60` 随之卡住**（0.60 mm 比 0.66 更细，见设计文档 §8.10 追加段）。
- **逐壳质量项：23 W 的固态显热流；15 s 窗口分辨不了 ±1 W 的反应热（审计 `§5.118`，`OI-37` 保持未量化）**：`solid_shell_budget.py` 新增 `--mass-term`（`stored` 改用中窗容量 `(cap_a+cap_b)/2`，并单列 `mass = Σ T_mid·(cap_b−cap_a)·V/dt`）。783 K / 1.0 mm / 弦长腿 135.05→150.07 s：`mass = −22.985 W`（按 `cp·T` 反解的固体质量流 2.1e-5 kg/s 与 `ΣS` 差分的 2.15e-5 kg/s 一致到 3 %）、辐射 +13.398 W、阻尼换热 −2.796 W、`stored` +8.538 W、`res_rad` −2.064 W；质量项 81.7 % 落在 9–12.5 mm（与辐射同层）。口径：`h = Σ cap·T·V` 的两帧差恒等于 `stored + mass`，而 `dh = ∫q + ∫rxn + mass` ⇒ `∫rxn = stored − ∫q`，**质量项与 Σcap·T 的下跌严格抵消**，再加进残差就是重复记账（第一版读到 −25 W，已改）。无化学对照（`runs/_q8_fv` 0–20 / 20–40 s）给出 **+2.551 / −1.383 W**（符号相反，两段按 20 s 相加 +23.36 J 与 `solid_energy_closure.py` 的 +23.362 J 逐位一致）⇒ 15 s 窗口的仪器噪声是 ±1–2.5 W，而整腿反应热只有 −1.66 W（化学计量：木料 −322 mg × 80 kJ/kg、char +3.1 mg × 300 kJ/kg）⇒ **逐壳反应热分布在本机帧距下不可判**（实测倒挂在 6–9 mm，化学计量预期在 9–12.5 mm），§5.117.6 的整腿 −1.1 W 结论不撤回。预注册 `P-0D`（等 0.66 mm 腿的 1 s 帧在 145→150 s 重算：逐窗极差 ≤0.4 W、积分残差与 `solid_energy_closure.py` 差 ≤10 %、6–9 mm 份额 ≤15 %；任一不成立即把「噪声是窗化」作废，且不许改 `C7`/`C7b` 判决）。
- **P-0D 的窗口序列仪器（记录在 `§5.118.8`）**：新增 `scripts/experiments/solid_window_closure.py`，把 `solid_shell_budget.py` 的算术滚到每一对相邻帧（逐窗 `rad/ex/stored/mass/res`、残差极差、积分残差、末窗逐壳切开），`--p0d` 按 `§5.118.6` 三条机械判决（`NO TEETH` exit 2）。干跑（1.0 mm 弦长腿、15 s 帧距）：极差 0.165 W、积分 −32.986 J 与 `solid_energy_closure.py` 逐位相同、0–9 mm 份额 **+78.9 % > 15 %** ⇒ `P-0D-3` FAIL。该红是设计意图：15 s 帧距上逐壳反应热不可判，仪器必须判红；真正的判决在 0.66 mm 腿的 1 s 帧上重跑。
- **最外壳残差是辐射（已结清），但「≈14 % 辐射」是簿记假象：补上质量损失项后残差就是未记的反应热（审计 `§5.117`，新 `OI-37`）**：`solid_shell_budget.py` 新增 `--rad/--tamb/--emissivity/--rad-frame`、`--cap-mode const|field`（field = 适配器的 `cap_raw` = `Σcp_sp·S_sp`）、`--ex-damp`（复刻 `analytic_exchange_heat` 的阻尼，须传步长 dt）、`--floor-loss`（复刻 `book_pass` 的容量地板损耗）后，9–12.5 mm 壳的残差从 **+10.442 W 掉到 −0.756 W**、总计从 +12.706 W 掉到 −1.895 W ⇒ §5.90/§5.92 挂账的「最外壳 +5…+11 W 未记账热」就是辐射。但三条腿的总残差与辐射项成固定比例（14.1 % / 14.4 % / 13.8 %）时不能读成「辐射多记 14 %」：`stored` 用常量容量（部分填充格高估存量），且化学窗口里容量本身在缩——正确恒等式是 `dH/dt = ∫q dt + ∫T·(dcap/dt) dt`，783 窗口第二项 **−610.842 J** 对 ∫q **+321.963 J**，`stored` 只是两项净额（符号都能翻）。新仪器 `scripts/experiments/solid_energy_closure.py`（`--leg TAG=DIR:FMT:DX:DT:TAMB`）做时间积分闭合：无化学腿 dH +849.041 / ∫rad +619.613 / ∫ex +206.066 / 质量项 0 / 残差 **+23.362 J（2.83 %，分段符号相反 ⇒ 梯形误差）**；783 腿 −321.863 / +403.123 / −81.158 / −610.842 / **−32.986 J**；879 腿 +30.259 / +240.786 / +19.650 / −207.756 / **−22.422 J**。稳定的 −1.1 W 就是预算里唯一没记的反应热：783 窗口 wood 掉 6.167e-4 kg × 80 kJ/kg = 49.3 J 吸热、char 生成 1.1754e-5 kg × 300 kJ/kg = 3.5 J 放热 ⇒ 净 −45.8 J 对实测 −32.99 J；879 窗口净 −16.5 J 对实测 −22.42 J（同号，量级差 ≤1.4 倍）。「辐射项系统性多记 14 %」的假设**撤回**；登记 `OI-37`（内核 `TS.dS` 把换热/辐射/反应热三合一，要分离反应热需 OI-20 的独立后处理 kernel）。顺带：`--radii` 缺省只到 0.0125 而真半径 0.0127 ⇒ 缺省下 `TOTAL` 行与各壳之和不相等（§5.116 的同一条教训）。
- **新仪器 `scripts/experiments/r0_judge.py`（设计文档 `§8.8` 的辐射关断判决）**：`--leg3d/--legax` 读两侧采样 CSV，打印 `X` / `TS_center` / `Δ` / 50–150 s 最小二乘升温率，再按 `R0-P1`（`|ΔTS_center| ≤ 0.8 K` 且 `|Δrate|/rate ≤ 0.6 %`）、`R0-P2`（`≥ 2.5 K` 或 `≥ 1.3 %`）机械判决；退出码 0 = P1、1 = P2、2 = `NO TEETH`（缺文件或窗口内样本不足都是 2，避免把「读不到」读成「带外」）。自检复现 `§5.115`：辐射开着的同一对腿给 `+4.691 K` / 2.317 %，判决 `R0-P2`。
- **设计文档 `§8.8` 的辐射关断孪生已备配置（`--check-config` PASSED）**：`T783_radoff_3d150_fv_chord.yaml`（3D）与 `T783_ax150_chord_fv_radoff.yaml`（ax）由对应弦长腿逐字文本外科，只改 `name`、`emissivity: 1.0 -> 0.0` 与四处输出目录。 ε = 0 是精确关断（`src/LBM/common/_thermal_base.py:339-357` 的 `q = ε·σ·(S/V)·(Tamb⁴ − T⁴)` 只以乘积出现），沉积权重的几何信息全部保留，单变量地判「落点差是不是 1.6 % 升温率差的原因」。两条腿都须等当前 0.66 mm 3D 腿结束（R92）。
- **band 沉积份额的半径口径勘误：真半径 0.0127，份额差从 ~11 pp 更正为 19–24 pp（审计 `§5.116.8`，`OI-36`）**：`format_depth_budget.py` 的 `--radius` 缺省是 0.0125，而 `configs/park6_3d_2026-11-01/parity/T783_chord_3d150_fv.yaml:207` 写的是 0.0127 ⇒ `§5.116.2–§5.116.4` 的三张表整体偏了 0.2 mm 深度（0.4 个带宽）。用 `--radius 0.0127` 重跑：`rad share` 1.0 mm 3D 40.2/39.9/**8.0**/0.0 对 ax 22.6/31.9/**30.0**/0.0、0.80 mm 3D 38.6/41.2/**9.7** 对 ax 29.7/32.2/**28.8**（1.0–1.5 mm 带差 +22.0 / +19.1 pp，总变差距离 23.8 / 18.5 pp）；逐带 `Ts` 移动 ≤1 K（1.0 mm Δ = −4.22 / −0.57 / +5.52 / +2.38 K）；`Q_vol` 域和差 1.3 % / 1.4 %（旧表 0.03 % / 1.7 %，同一量的两个窗口，半径偏小会把最外壳格切出统计）。`Σ rad·V` 两格式仍逐位相同 ⇒ §5.116 的「输入相等、差在落点」结论不变。
- **新仪器 `scripts/experiments/band_depth_parity_probe.py`：在真掩码上验 band 沉积的代码路径（审计 `§5.116.9`）**：`--frame LABEL=DIR:3d|ax:DX` 用帧里的真 `solid` 重算距离场与 `continuous_band_weights`（`cell_volume` 3D `dx³` / ax `2π r dr dz`、`solid_fraction` 真值、`support=shell`、`passes=3.25`），与 stored 的 `TS_radiation_surface·V` 逐带比：3D 预测 38.0/42.7/8.8 对 stored 40.2/39.9/8.0，ax 20.6/31.9/33.9 对 22.6/31.9/30.0（差 ≤4 pp）⇒ 对求解器实际算法的理解已验证。理想球掩码腿给出 3D 34.6/30.7/24.1/10.6 对真掩码 40.2/39.9/8.0/0.0 ⇒ 份额差有相当一部分是真掩码形状（PLIC 部分填充格）而非 EDT 与解析 SDF 的算术差，候选 A 相应收窄、`OI-36` 的退役判据仍为「3D 也走解析 SDF 后 ≤2 pp」。
- **1.6 % 的跨格式升温率差不是源项差，是同一份辐射功率的落点差（审计 `§5.116`，新 `OI-36`）**：四条 150 s 腿同帧用 `format_depth_budget.py --bin 0.0005` 配对后可见 `Σ rad·V` 两格式**逐位相同**（1.0 mm `1.184031e-06`、0.80 mm `9.472249e-07`）、`Q_vol` 域和 1.0 mm 只差 0.03 %，但 1.0–1.5 mm 带的辐射份额 3D 是 1.9 % / 0.3 %、ax 是 12.7 % / 11.6 %（约 11 pp 从最外层挪来）；温度剖面同符号（0–0.5 mm −3.30 / −2.44 K、1.0–1.5 mm +6.21 / +2.94 K、1.5–2.0 mm +3.26 / +3.86 K）⇒ `§5.115` 的 1.59 % / 2.24 % 不能用「谁多得了热」解释。机制候选 A：距离场不 parity（ax 解析球 SDF `src/LBM/app.py:1703-1714` vs 3D 掩码 EDT `src/LBM/app.py:1715-1716`，两侧都 `volumeWeighting: solid`，`layer = 1.5 mm ≈ 1.5 dx` 的壳层里量化深度决定落带）；候选 B：阶梯界面的部分填充簿记（`OI-16` 家族）。登记 `OI-36`（总量相等、份额差 ~11 pp；退役条件 = 3D 也走解析 SDF 后份额差 ≤ 2 pp；**不许**直接改 3D 默认，会移动 783 K 已注册读数），判别实验在设计文档 `§8.8`（辐射关断孪生）与 `§8.9`（ax `volumeWeighting: cell` 灵敏度）预注册，均须等 0.66 mm 腿结束（R92）。
- **`ΔTS_center` 是「球心升温率差」的时间积分，不是电平偏置（审计 `§5.115`，新 `OI-35`）**：`c7_judge.py` 新增 `--history t1,t2,...`（同一批采样 CSV，差一律 `ax − 3D`）后可见：`t ≤ 15 s` 两格式球心**逐位相同**（都是 305.000 K），此后 `ΔTS_center` 单调长到 3.114 K（0.80 mm）/ 4.691 K（1.0 mm），无台阶无翻转；四条腿的球心升温率 `1.7150 / 1.7428 / 1.7119 / 1.7521 K/s` ⇒ 两格式只差 **1.59 %（0.80 mm）/ 2.24 %（1.0 mm）**，3.114 K 就是这 1.6 % 在 150 s 上的积分。速率幂律 `p = 1.56`、总量幂律 `p = 1.83` ⇒ 外推 `ΔTS_center(0.66) ≈ 2.19–2.31 K`，并预注册补充 `P-66-T-rate = 2.15–2.35 K`（写于 0.66 mm 腿 `t = 12 s`、全部球心仍 305.000 K 时）。后果：反解 `ΔTS_center = 2.0 K` 需要 `dx ≈ 0.58–0.63 mm`（3.4–4.3 M 格、单帧 0.7–0.9 GB）⇒ **0.66 mm 这一档已不足以让 `C7-T` 通过**，`C7` 的 FAIL 与本轮判决不变；登记 `OI-35`（容差与网格族不匹配；退役条件 = 造 0.6 mm 腿，或把观测量改成归一化升温率并重新预注册）。
- **现行判决总表（审计 `§5.114`）+ `t879` 的 X 列可能不再 FAIL 的观察**：判据散在 `§1`、设计文档 `§8.7`、`§8.2` 与三张口径注记里，现压成一张表（11 行，每行点名注册文本/现行读数/状态/依据）：`C1`/`C2` = RETIRED-OPERATOR（温度口径）、`C3`/`C4` = RETIRED-CLOSURE（缺省辐射增益）、`C5`/`C6` = DIAGNOSTIC-ONLY（OI-13）、`C7` = **FAIL**（3.114 K 对 2.0 K，容差的 156 %）、`C7b` = **PASS**、`C8` = RETRACTED、`C9` = NOT A CRITERION、`P-66` = PENDING。同节记一条不算判决的观察：`t879` 换上弦长 + `faceFlux` 后同网格 1.0 mm 的 `ΔX` 是 +0.448 pp、`ΔTS_center` +3.810 K ⇒ 旧「X 列物理不可达（`dx ≈ 0.35 mm`）」至少有一半价签贴在已退役的闭合上；但 `C3`/`C4` 注册的是 0.8 mm 跨网格弦线，且 `t879` 的 0.8 mm 两条腿都不存在（ax 0.8 mm 在 879 K 启动即 NaN），故不作判决。
- **新仪器 `scripts/experiments/p66_judge.py`（0.66 mm 外推点的机械判决）+ `NO TEETH` 退出码修正**：`--grid/--d3/--ax/--d3-ckpt/--ax-ckpt/--time/--tol/--dt`，打印两侧 `TS_center` 与 `X` 及其差；在 `--grid 0.66` 上按设计文档 `§8.7.6`/`§8.7.7` 的三条预注册带机械判决（`P-66-T` 1.90–2.25 K、`P-66-X` 0.38–0.52 pp、`P-66-B''` 2.4–2.8 K，并同时报温度项与簿记项），1.0 / 0.80 mm 上逐位复现审计 `§5.111`（4.691 K / 1.141 pp）与 `§5.113.6`（+2.0683/+0.6506、+1.1151/+1.5480）。顺带修掉一个退出码缺陷：`raise SystemExit(str)` 退的是 **1**（与「带外」撞码），现由 `particle_delta_decomp.no_teeth()` 统一打印并退 **2**；`decompose(tag="")` 不再打印空行。三条腿实测：缺样本 ⇒ 2、带外 ⇒ 1、全在带内 ⇒ 0。
- **新仪器 `scripts/experiments/particle_delta_decomp.py`（审计 `§5.113.6` 的分解入库）**：`--pair LABEL=DIR:3d:DX,DIR:ax:DX`、`--time/--dt/--tol/--centre/--radius`，按 `solid` 分带打印 `w_b`、带内 `Ts` 与两个分解项，并逐位复现 `§5.113.6` 的两张表；缺帧 / 无可解析帧（超过 `--tol`）/ 颗粒内无固体格 ⇒ `NO TEETH` 退 2。
- **分段驱动不再从半截检查点续跑（`scripts/experiments/run_segmented.py` + 新门 `tests/core/test_run_segmented_frames.py`）**：`glob("step_*.npz")` 会匹配 `step_0002000.npz.tmp.npz` 且它排在真帧**之后**，于是驱动把写了一半的临时档当最新帧拿来续跑、又在段末把好帧当「旧帧」删掉（2026-11-24 0.66 mm 腿 `advanced nothing (step 2000 -> 2000.0)` 的直接原因）。现在只有 `step_<数字>.npz` 算帧（`FRAME_RE` 严格匹配）、并用中央目录偏移与成员长度做 O(1) 完整性判定（`archive_is_complete`，不解 645 MB 载荷），启动时清扫 `*.tmp.npz`（`purge_partial_frames`）。门四腿：真帧被接受、临时档被忽略（并断言裸 `glob` 排序确实选中它，否则腿没牙）、截断档被拒且临时档被清、缺 `tLattice` 的档不算帧；种回验证「去掉严格匹配」⇒ 1 failed、还原 ⇒ 4 passed。
- **颗粒平均差拆成温度项与体积簿记项：前者随加密减半、后者反而变大（审计 `§5.113.6`）**：按 `solid` 分带拆 `ΔT̄ = Σ w̄_b·ΔT_b + Σ Δw_b·T̄_b`（`Σ Δw_b = 0` 自证）⇒ 1.0 mm 温度项 **+2.0683 K**、簿记项 **+0.6506 K**；0.80 mm 温度项 **+1.1151 K**（−46 %）、簿记项 **+1.5480 K**（变大）。带内温度差都在收（全填充 +2.29 → +0.91、中间带 +2.29 → +1.38），所以颗粒平均几乎不动（2.72 → 2.66 K）是两个在反向移动的项对冲。⇒ `P-66-B''` 的 2.4–2.8 K 平台**不是**物理差平台，主要量的是部分填充格的体积簿记（OI-16 家族）；`C7-T` 继续用点探针，不受这项影响。
- **跨格式差是随深度变号的剖面差，`§5.112` 的「±0.6 K」作废（审计 `§5.113.5`）**：重跑 `surface_depth_profile.py`（同两腿、`--bin 0.002`）得到 1.0 mm 的箱差 −0.68 / +0.26 / +1.00 / +1.96 / +2.93 / **+3.14** K（随深度单调上升），0.80 mm 是 +1.38 / +4.74 / +4.15 / +4.18 / +4.21 / +2.93 K ⇒ 球心点探针 +4.691 K **不是离群点**，是剖面最深处的取值；加密时表面壳往正走（−0.68 → +1.38）、内部往小走（+4.7 → +3 K），这才是点探针从 4.691 掉到 3.114 K 的原因。颗粒平均 +2.72 K 与其说「把噪声对冲掉」，不如说颗粒体积 40.2 % 在最外 2 mm（那层是负差）。自写探针（球心 0.150、半径 12.7 mm、体积加权）独立重算给出同一排序（−1.05 / +5.30 / +6.80 / +6.56 / +4.35 / +3.83 K）。`C7` 文本、`§5.111` 的 FAIL、`P-66-B''` 均不动。
- **体均温里容器壁只占 1.5 %；真正的脆弱性是点探针与颗粒平均给出不同的收敛速度（审计 §5.113）**：初版曾报「域内固体 69 % 是容器壁」——错，那是自写探针把球心取低了一个半径（`0.1373` 对配置的 `0.150`）。正确口径（`geometry.wood_particle.center = [0.0265, 0.0265, 0.150]`、`radius 0.0127`）下 `r <= 12.7 mm` 覆盖固体体积 **98.5 %**、壁 1.5 %（壁温 659.6 K），`§5.112` 的全域体均温不作废。颗粒平均 Ts 3d10 590.2857 / ax10 593.0046 / 3d08 590.9452 / ax08 593.6083 K ⇒ `DeltaTs_particle` **+2.7189 K（1.0）→ +2.6631 K（0.80），只收 2 %**，而球心点探针 +4.691 → +3.114 K（收 34 %）⇒ 两条观测量在收敛速度上分道：点探针在往 2 K 里收、颗粒平均是 2.6 K 的平台。`P-66-B` 作废、改登记 `P-66-B'' = 2.4–2.8 K`（写于 0.66 mm 腿 150 s 读数之前），并写死判定规则：点探针 < 2.0 K 而颗粒平均 >= 2.4 K ⇒ `C7` 按注册文本记 PASS，但必须同时登记「系统性 2.6 K 未消」，不得只宣布过了。`solid_particle_bulk.py` 的球心改为绝对坐标（缺省取配置值），旧 `--centre-z 0.0125` 的「距域顶」口径删掉。同帧另记三条：辐射权重 88.2 %（3d10）/84.5 %（ax10）落在 0–2 mm、其余各箱恒 0（`bandThickness: 0.0015` 在 1.0 mm 网格上就是 1.5 格）；交换面积份额两格式差 ≤2.1 pp（总导逐位同）；床内气速只有最外 2 mm 差 30 %、8–12.7 mm 一致到 1 %。
- **C7 的观测量本身是脆的：球心点探针与体均温给出不同的收敛速度（审计 §5.112，设计文档 §8.7.7）**：1.0 mm 上每
  个深度箱的两格式差都在 ±0.6 K 以内（最深箱 −0.02 K），而 `TS_center` 点探针差 +4.691 K ⇒ 球心那一格在该网格上
  是离群点；0.80 mm 上箱差一致为 +1.4…+4.7 K、点探针 +3.114 K。体均温 `Σsolid·Ts·V/Σsolid·V` 更稳：`ΔTs_bulk`
  +3.464 K（1.0）→ +2.736 K（0.80）（ax 侧钉住 594.80/594.67 K，3D 侧 591.34 → 591.93 K），线性外推 0.66 mm ≈ +2.23 K。（**勘误 2026-11-24**：本条曾按「体均温含 69 % 容器壁」宣布读数作废——该根因是探针球心取错一个半径，已撤回；壁只占 1.5 %，`DeltaTs_bulk` 读数有效，见审计 §5.113。）
  登记诊断 P-66-B（写于 0.66 mm 腿读数之前）；`C7` 判据文本与 `§5.111` 的 FAIL 均不变。
- **C7 判 FAIL、C7b 判 PASS：0.80 mm 上两格式的球心温度仍差 3.114 K（审计 §5.111，设计文档 §8.7.5）**：3D 0.80 mm
  弦长判据腿（`runs/_fv783dx08c`，30 000 步、5 s 检查点、14:23 到 150 s）落地后，`scripts/experiments/c7_judge.py`
  机械判决：`ΔTS_center(0.80) = +3.114 K` 对 2.0 K 容差 ⇒ `C7-T` FAIL；`ΔX(0.80) = +0.705 pp` 对 1.5 pp ⇒ `C7-X`
  PASS；`C7` FAIL、`C7b` PASS（两个分量都比 1.0 mm 小：4.691 → 3.114 K、1.141 → 0.705 pp）。`§8.7.3` 的六条预测全中。
  两格式网格趋势**反向**（3D `X` +0.202 pp、ax −0.233 pp）⇒ 1.0 mm 的跨格式差是两侧离散误差同向叠加；`char_S` 的
  格式比稳定 2.7–2.8× 而 `X` 只差 0.7 pp。同时登记 0.66 mm 的外推检验（写在该腿启动后 3 min、读数之前）：
  `ΔTS_center(0.66)` 预测 1.90–2.25 K（正落在 2.0 K 边界）、`ΔX(0.66)` 预测 0.38–0.52 pp。验收表 `C1`–`C6` 不变。
- **新工具 `scripts/experiments/c7_judge.py`**：按设计文档 `§8.7` 机械判 C7/C7b（`--leg LABEL=DIR:dx_mm` 可重复，
  读 `wood_S_global_integral.csv` / `TS_center_point.csv` / `char_S_global_integral.csv`，取最近 150 s 的样本）。
  缺腿、未到点、单网格 ⇒ `NO TEETH` 退 2；过退 0，不过退 1。
- **判据对的配置奇偶差（审计 §5.110.6，新登记 OI-34）**：3D 与 ax 的 0.80 mm 弦长配置逐叶比较，
  物理键只剩三处差异——ax 才有四物种 `viscosity` 记录（`Tref`/`dynamic` 在 2D/3D 语法里被明确拒绝，
  写不出来）、3D 才有 `refreshBackend: kernel`、`center` 列表长度按维度不同。全局粘性两侧逐字相同，
  差异只在 Schmidt 扩散的温度锚（ax `nu(783)/Sc` 常数对 3D `nu(T)/Sc`，600 K 处约 20 %），只走气相组分
  输运；登记 OI-34（退役条件：语法接受后补进 3D 配置并量 A/B，或证 |dX| < 0.1 pp）。
- **三点探针重构不是绝对量的仲裁器（−28.4 %），弦长口径的 ax 0.80 mm 点补全（审计 §5.110）**：0-D 代理工具
  新增 `--temp-csv`，用外部温度史驱动每个壳；自证腿（`runs/_axchord783`，帧驱动 18.830 % 对三探针驱动
  13.480 %）证明三探针二次式低估 5.35 pp，原因是速率对温度指数敏感而三探针表示不了 6.25–12.2 mm 的陡前沿
  ⇒ 该路径只作下界，不仲裁绝对量级。弦长口径三腿（同树）：3D 1.0 mm X 17.254 % / 476.542 K，ax 1.0 mm
  18.394 / 481.233，ax 0.80 mm 18.161 / 479.957 ⇒ ax 的 X 已网格收敛（−0.233 pp、−1.276 K）；C7 的 ax 侧
  输入就绪，3D 0.80 mm 弦长腿仍等内存。
- **参考实现的「体均温」列是格数平均，前两节的总量结论作废（审计 §5.109）**：`mass_yields.csv:Ts_avg_K` 由
  `docs/audit/tools/regen_refdata.py:70` 的 `sum(Ts)/len(pel)` 产生（不带体积、集合由 `eps0<0.5` 定义），从 t=5 s
  起高于最热的固相探针（150 s：638.524 对 611.162 K），而三探针剖面处处单调向外 ⇒ 该列不是颗粒体均温。
  三探针重建体均温 581.8 K，我们同刻 594.8/591.3 K ⇒ 我们多存 9.5–13.0 K。作废「总量欠 13–18 %」与「均温需要
  gain 1.024」；形状判决不变且更锐（参考表面比我们冷 41.7 K、球心热 51.1 K）。
- **匹配转化率的深度臂落在预注册分支之外，但把 OI-33 钉到 57–81 K（审计 §5.109.6）**：6 mm 带 gain 0.768 拿到
  `X_mass` 38.087 %（P1 过）而整体热 32–61 K（P2/P3/P4 皆不成立）⇒ 对 band-vs-体积吸收不可判；可用事实是
  匹配转化率下 rim 在 6 mm 带 +56.9 K、在 1.5 mm 线 +80.5 K，而 1.5 mm 线的球心只差 −11.0 K ⇒ 「band 表示不了
  参考」收窄为「rim 表示不了」。
- **band 家族的最后一个交互项也关闭（审计 §5.108.8）**：参考实现的三反应表 + 深带 6 mm + gain 0.878 跑出
  `X_mass` 52.664 % / rim 709.767 K，对同参数但用本仓六反应的 `t0p006` 只 +2.396 pp（薄带 +2.794 pp）⇒ 动力学与
  深度两个旋钮**可加**，深臂的 +13.6 pp 过冲不是动力学假象；换参考表反而把 rim 再抬高 25.9 K（model-3 的
  `char1 => 0.65 char + 0.35 gas` 强放热落在外壳）。⇒ band 辐射模型的可达集不含参考工作点，绝对量级的唯一
  剩余路线是移植 `heterogeneousP1`（OI-31 升级）。属绝对量级，判据电池与 C7/C7b 状态不变。
- **深度臂证明 band 辐射模型表示不了参考实现（审计 §5.108，新登记 OI-33）**：在 783 K / ax / 1.0 mm / `faceFlux`
  工作点上固定「匹配参考转化率」的 gain 0.878、只改沉积深度：`bandThickness 6 mm` 给 `X_mass` 50.268 % /
  均温 649.821 K / 球心 580.539 K / rim 683.869 K / gap 103.330 K，`10 mm` 给 53.111 % / 659.643 / 617.658 /
  678.126 / **60.469 K**。预注册的「同功率更深 ⇒ rim 冷、球心热」方向全对（球心 +99/+37 K、gap −62/−43 K、
  rim 同功率 −11.8/−17.6 K），但 rim 只以 ~2.1 K/mm 下降 ⇒ 要够到参考的 611 K 需约 40 mm 沉积深度（半径的 3 倍），
  band 家族在颗粒内部饱和。可达集在 (X, mean, gap, rim) 上三点同时落空：同均温下我们多转化 ~8.5 pp、gap 对得上
  时 rim 高 67 K、rim 根本对不上。参考自己的气/固探针（150 s：固相 532.8/555.7/611.2 K，`solid−gas` 表面 −0.6 K）
  表明表面耦合强度与我们相同，差别是它从外壳多抽走 30–70 K 并推进核心 ⇒ 残余在**表面能量平衡**（OI-33），
  不是沉积深度也不是总功率。属绝对量级，判据电池不受影响。
- **0.80/0.66 mm 的弦长版判据配置 + ax 网格收敛（审计 §5.107）**：归档的 0.80/0.66 mm 判据配置没有 `bandPasses`
  （单次 gain 0.236621），与 1.0 mm 锚点的弦长口径 0.584179 不可比，故补出四条弦长变体（3D/ax 各 0.80、0.66，
  只改 `bandPasses: 3.25` + 名称 + 输出目录，`DT` 保持 0.0025）。ax 0.80 mm 跑完：`X_mass` 13.692 %（−0.174 pp）、
  球心 479.957 K（−1.743 K）、均温 −0.128 K、gap +0.728 K ⇒ **ax 侧在 C7 的分辨率下是网格收敛的**。3D 的 0.80 mm
  两条仍等 ≥4.5 GB 内存，C7/C7b 保持 PENDING。
- **增益扫描判死「单参数假说」（审计 §5.106.7–§5.106.10）**：在 783 K / ax / 1.0 mm / `faceFlux` / 弦长工作点上把
  `bandPasses` 从 2.0 扫到 7.03（gain 0.417→0.850，五点）。`X_mass` 与各温度量对 gain 全部线性（残差 0.78 pp /
  5.4 K），但「命中参考实现所需的 gain」互不相容：`X_mass` 要 0.881、球心 0.922、均温 1.024（>1）、rim
  **0.390**、`rim−centre` 要 **−11.9**（符号相反）。rim 在任何可达 gain 下都已过热（基线 646.7 K 对参考
  611.2 K），而唯一能压平剖面的深度臂（`bandThickness 0.0125`、gain 0.895）球心 626.3 K / gap 54.5 K 都对了、
  rim 却 680.8 K 更热 ⇒ 压平与功率在该臂里混淆。结论：参考不是「我们换个总功率」，在匹配其转化率的功率上它
  外壳冷 36–76 K、核心热 51 K，即**体积式沉积**（`heterogeneousP1`）与薄带单次 Beer-Lambert 的差别；
  下一步改为过定检验（固定 gain 0.878、只改 `bandThickness` 到 6/10 mm，两参数对三个观测量）。全部属绝对量级，
  判据电池两格式共用同一 gain，验收判决不变。
- **六支单键双胞胎：只有辐射臂能同时抬转化率与均温，残余是未标定的吸收功率（审计 §5.105/§5.106）**：在 783 K / ax /
  1.0 mm / `faceFlux` / 弦长工作点上，每次只改一个键跑满 150 s（各 541–635 s CPU）：动力学换成参考的 Park
  model-3 三反应 `X_mass` 13.866 → **16.660 %**（+2.794 pp，`X_wood` +7.768 pp）；`bandPasses 4.0`（gain 0.660）
  → **20.317 %**（+6.451 pp，均温 +6.944 K）；`bandPasses 2.0`（0.417）→ 2.590 %；`bandThickness 0.0125` +
  `passes 1.0`（gain 0.895，沉积穿透整颗）→ **55.160 %**、均温 662.001 K、`rim-centre` 从 164.981 压到
  **54.522 K**；k → 0.341/0.156/0.156 → 12.442 %（均温 612.559 K，温度像参考、转化率反向）；`darcy 6e10`
  → 13.953 %（死杠杆）。参考实现同刻是 36.643 % / 638.524 K / gap 78.353 K，需要「+22.777 pp 且 +43.726 K」，
  只有辐射臂同时给得起 ⇒ **OI-31（总吸收率无法从归档恢复）成为首要残余**，按同形状增益线折算等效 gain ≈ 0.80–0.86
  （吸收功率 18–20 W 对我们 13.2 W）；`depth` 臂同时证明沉积**穿透深度**不是细节（gap 165 → 54.5 K）。不改任何验收
  判决：判据电池两格式共用同一 gain，公共亏损在差值里相消。顺带修 `leg_observables.py` 的 `X_mass` —— 它漏算
  `char1`，首次读 `model3` 打出 25.931 %（真值 16.660 %），9.27 pp 幻影失重；现在 `--solid-species` 缺省含 `char1`
  并对未计入的 `specie_*_S` 打 NOTE。
- **Q5 判决：跨格式转化率收敛到 1.0 pp，球心温度差 4.68 K 越线（审计 §5.104）**：3D 783 K 弦长腿（`runs/_chord783`，
  5 段跑完，150.07 s）对 ax 弦长腿（`runs/_axchord783`）：`X_wood` **17.254 / 18.394 %**（Δ +1.140 pp）、`X_mass`
  **12.833 / 13.866 %**（Δ +1.033 pp）、体积均温 591.335 / 594.798 K、球心 477.017 / 481.700 K（**Δ 4.683 K**）、
  rim 643.685 / 646.681 K、gap 166.667 / 164.981 K。⇒ Q5-a 的 X 半边 PASS、温度半边 FAIL（2.0 K 容差是温度口径
  时代给的：那时两格式共享同一非守恒扩散、同网格差分一阶相消；`faceFlux` 去掉共享项后剩下的是 3D 盒 vs ax 单面壁的
  真实几何差，属 L19 家族，旧容差不能复用）；Q5-b 未触发，band 支撑两侧 `gain`/`area` 逐位相同（3D 3500 格、ax 82 格，
  `depth_max` 0.0125 / 0.01199 m）。顺带修 `scripts/experiments/leg_observables.py` 的静默重基缺陷：分段驱动删旧 ckpt，
  工具原先拿「最早可用帧」当 t=0 ⇒ 3D 的 X 被重基到 120 s（12.117 % 而非 17.254 %），照此判会把 4.82 pp 的假差
  当成 Q5-b；现在 `--baseline-wood` 显式给基线，缺基线且首帧 t > 1 s 即 `NO TEETH`。设计文档新增 §11（M/A/X 三组
  弱预注册）与三支新双胞胎配置（`model3`/`pass2`/`pass4`，与已有 `depth`/`kref`/`darcy6e10` 串行排队）。
- **参考实现的固相能量方程读通了：OI-29 作废、OI-30 收窄为「总吸收率旋钮」（审计 §5.103）**：取到
  `data/reference/of_case_macroTGA_879K/SOURCE.txt` 指向的上游（`pjzuk/porousGasificationFoam` @
  `a9da3e5e`，tutorial `macroTGA_879K`），读 `volPyrolysis.C::solveEnergy()` 原文：容量 `rho*Cp*(1-eps)`、
  导热 `K*(1-eps)`、颗粒表皮 laplacian 行清零（**绝热**）、源项 `chemistrySh - heatTransfer - heatUpGas + radiationSh`。
  逐项对照后只剩两项结构性不等价（辐射 `heterogeneousP1` 对 band 预给 `gain`；动力学 model-3 对
  Park proposed 六反应）。**OI-29 作废**：参考的 `K 0.341`/`rho 1050` 各带 `/0.6`、`*1/0.6` 换算，能量方程
  两侧又同乘 `(1-eps)=0.6` ⇒ 扩散率 1.8034e-07 对 1.8037e-07 m²/s **相同到 4 位**，没有导热亏欠，`kref`
  双胞胎降为敏感性。**OI-30 收窄**：1.5 mm / 180 m⁻¹ 是从参考 `constant__radiationProperties` 的
  `borderAs 180`/`borderL 1.5e-3` 抄来的（放宽 `bandThickness` 反而破坏等价），未标定的只是**总吸收率**
  （`gain = 1-exp(-passes*a*L) = 0.584179`，参考由 P1 解出），`depth` 双胞胎降为敏感性；新登记 **OI-31**
  （吸收功率无法从归档恢复，只能用 passes=2/4 两支夹逼，绝对温度对比必须注明口径）。顺带把 §5.100 的挥发分
  显热 **11.6 → 9.4 W**（原式把床密度又乘了一次固相分数；真实木料库存 `sum(wood_S*V)` = 5.405555e-03 kg）。
  新工具 `scripts/experiments/leg_observables.py`：一条命令读任一腿的 X_wood/X_mass/均温/球心/rim/gap。
- **参考实现并排放上来：整体欠热 13–18 %，剖面还更陡（审计 §5.102；新登记 OI-29/OI-30）**：把 `data/reference/park_macro_tga/`
  里同几何（25 mm 球、1.5° 楔形）同炉温的两条参考实现腿（`ofax`/`of3d`）与我们两条 ax 弦长腿并排，t=150 s 读：体积均温
  **594.80 / 638.52 K（783 K）**、**650.39 / 713.71 K（879 K）**；球心 **481.23 / 532.81**、**541.63 / 574.31 K**；近表面
  **650.67 / 611.16**、**803.72 / 666.23 K**；X_mass **13.866 / 36.643 %**、**52.781 / 57.581 %**。⇒ 两条独立结论：①总量欠
  13–18 %（超量比 0.79–0.87，时间上几乎恒定、两个炉温同号，乘性口径）；②形状反了（边缘 +39/+138 K、球心 −52/−33 K）。
  账：783 K 我们吸收 13.23 W，而我们自己表面温度下的黑体交换是 22.0 W（`sigma*(783^4-650^4)*4*pi*R^2`）⇒ 只拿到 60 %，
  正好是弦长增益 0.5842。**OI-30**：band 把 58.4 % 的入射通量全塞进外侧 1.5 mm，而 a=180 在整条弦上的光学厚度 `a*2R=4.5`
  ⇒ 物理吸收 0.989、衰减长度 `1/a=5.6 mm`（穿透内部）；参考算例的 `borderL/borderAs` 数值相同但跑在 P1 里。**OI-29**：
  判据配置的固相导热恰是参考颗粒值的 0.6 倍（0.2046/0.0936 vs 0.341/0.156，0.6 就是固相分数），而面通量算子不做 solid 缩放、
  容量用床密度 630 ⇒ 有效扩散率 1.80e-07 对 3.00e-07 m²/s、150 s 扩散深度 5.2 对 6.7 mm。三支诊断双胞胎已建
  （`depth`/`kref`/`darcy6e10`，各约 600 s CPU），判据（R-P1..3、K-P1..3、D-P1..3）写在跑之前；GPU 腿一结束就按序跑（R92）。
- **面通量 150 s 表面账 + 拖曳口径核对（审计 §5.100/§5.101）**：两条 ax 弦长腿在 t=150 s 的固相侧瞬时账是
  辐射 **+13.23/+12.80 W**、LTNE 换热 **−4.89/−7.86 W**、存储 **−0.85/−5.22 W** ⇒ 残差 **+9.19/+10.17 W**；
  该残差与「挥发分以固相温度带走显热」同量级（783 K 腿末段 dX_mass/dt = 0.365 %/s ⇒ cp_s·T·dm/dt ≈ 11.6 W），
  且**存储焓不是单调的**（783 K 峰值 1478.6 J @125 s、879 K 峰值 1290.0 J @60 s 后 90 s 掉 338 J）⇒ 「存储速率 = 得到的热」
  在化学起跳后作废。顺带修 `scripts/experiments/format_depth_budget.py`：它的 advective 列（P=+9.27/+9.96 W）是
  阶梯掩码的闭合面残差（S1=+2.751e-05/+2.407e-05 m³/s，占 P 的 91 %/86 %），现在工具自己打印该检查。
  另核出判据配置的拖曳比参考算例**低 6000 倍**（`darcy: 1e7 m⁻²` vs `save879__Df` 的 `6e10 m⁻²`），颗粒内孔速
  8.76e-3/1.19e-2 m/s ⇒ 颗粒对穿流是透明的；登记 OI-27/OI-28 并预注册 D-P1/D-P2/D-P3（6e10 双胞胎：表面 >690 K、
  X_mass >20 %、报载体位移）。
- **0-D 逐壳网络代理：把「化学的温度依赖」与「温度场形状」分开归因（审计 §5.99）**：新工具 `scripts/experiments/pyrolysis_network_0d.py`
  读一条腿的 checkpoint 序列，按球心距离分壳、每壳用它自己的实测固相温度史驱动一个 0-D 集总网络（不导入求解器、不改内核，R34）。
  活性证明（R70）：同一温度场下复现求解器自己的读数到 **+0.47 / +0.34 / +0.65 / −0.08 pp**（783 K X_wood 18.394→18.865、
  X_mass 13.866→14.209；879 K 64.545→65.197、52.781→52.706）。三个数并列：实验失重 **30.44 %（783）/ 53.84 %（879）**、
  参考实现实跑 36.65 / 57.59、本仓弦长簿 **13.87 / 52.78** ⇒ 弦长之后 **879 K 已对上（−1.06 pp）**，缺口全在低温端（2.2 倍）；
  同一温度场换成参考实现的 Park **model-3 三反应**，783 K 只回升到 18.97 %（+5.1 pp）。新登记 **OI-25**：判据配置用的是
  Park **proposed（Table 10，六反应）**，而参考算例 `constant__chemistryProperties` 是 **model-3（Table 9，三反应）**
  （A 差 1.9 倍与 6.7 倍），配置自己的 `basic.author` 却写着「Park model-3 scheme」。敏感性（纯 ΔT 缩放 f）：
  783 K 需 f ≈ 1.10 才到 30.44 %，879 K 在 f = 1.00–1.02 就对上 ⇒ 单一缩放不能同时修两头，新登记 **OI-26**：
  温度剖面**形状**不对——两个炉温上外壳都偏冷 50–76 K（640.18 / 776.15 对实验 715.93 / 826.42）、球心持平或偏热
  （483.94 / 544.52 对 484.24 / 529.11）⇒ §5.97 的 H-gas 分支里被否掉的是**初温**（+2.2 K），**通量**这一支仍开着。
- **783 K 的弦长点与「温度敏感性太陡」的登记（审计 §5.98.9/§5.98.10，预注册 Q5）**：同一条 ax 判据腿加 `bandPasses: 3.25`
  后 `X` **0.077 → 18.394 %**、`TS_center` **404.662 → 481.233 K**（对实验 484.24 K，只差 3.0 K）、`TS_surface` 531.998 → 650.666 K。
  与 879 K 的弦长点（`X` 64.545 % 对实验 53.84 %）合起来看：模型的两个炉温之比 `X(879)/X(783) = 3.51` 而实验是 1.77
  ⇒ **表观活化能约陡一倍**，单个几何增益不能同时修两头；残差从「热输入」换成「化学的温度依赖」（六个集总反应的 Ea 是
  park3 时代搬来的，从未按这两个炉温标定过）。预注册 Q5：3D 783 K 弦长腿（`runs/_chord783`）与 ax 弦长腿同网格对照，
  `|ΔX| ≤ 1.5 pp` 且 `|ΔTS_center| ≤ 2.0 K` ⇒ 弦长修正没有破坏跨格式收敛（C1–C4 只换基态数值）；否则先查两侧 band 支撑集合
  （3D `cells=3500` / ax `cells=82`）的空间分布差，不许给两个炉温分别取 `bandPasses`。- **辐射簿的增益是按平板写的：弦长修正（`bandPasses: 3.25`）把 879 K / 150 s 的 `X` 从 6.724 % 拉到 64.545 %（审计 §5.98、设计文档 §9.5/§9.6）**：
  `src/LBM/app.py:2092` 的 `gain = 1 - exp(-passes * kappa * L)` 是「正入射穿过厚度 L 的平板」式子，`passes` 缺省 1
  （`src/LBM/app.py:2060`）；park6 是 R = 12.5 mm 的**凸**球、L = 1.5 mm、`kappa = 180 1/m`，各向同性入射的平均弦长
  5.3088 mm = 3.539 L、方向平均吸收 **0.5844** ⇒ 等价 `bandPasses = 3.252`（平板簿 `gain = 0.236621` 少算 **2.47 倍**）。
  新工具 `scripts/experiments/band_chord_factor.py`（--self-test 三条：光学薄极限、凸壳恒优于平板簿、全吸收 4R/3）。
  ax / 879 K / 1.0 mm / 150 s 只加一行 `bandPasses: 3.25`：`X` 6.724 → **64.545 %**、`TS_center` 452.454 → **541.627 K**、
  `TS_surface` 626.385 → **803.723 K**，三个量一起落进实验（53.84 % / 529.11 / 826.42）与 OF（57.59 % / 574.33 / 908.25）之间，
  且是能量簿闭合的 `faceFlux` 口径（§5.69 `dE/booked = 1.0012`）。同轮否掉「气相初温」：把气相整体初始化到 879 K
  （参考算例的初值）只把 20 s 表面抬 **+2.20 K**（`Q_ex` 由 t=0 的 568 W 上限掉到 10 s 的 3.9 W）。
  三臂只拿到 `passes = 2`（+64.1 K），`passes = 3` 与 `emissivity = 0` 被热闸停（D-R4 作废）。
  ⇒ 判据配置一律显式 `bandPasses: 3.25`（配置层，R19/R16，不改内核；取值由解析值固定，不许扫参）。- **对同源 Park macro-TGA 参考比出「表面热输入少 3–4 倍」，并把辐射簿与气相通道写成互斥候选（审计 §5.97、设计文档 §8.6/§9）**：
  `data/reference/park_macro_tga_of_v2606/`（实验 + 上游 porousGasificationFoam）与 park6 是同一个制样
  （R = 12.7 mm、ε0 = 0.40、h = 2.0、SAV = 1e5、borderAs = 180 / borderL = 1.5 mm、初温 305 K）。t ≤ 20 s 化学尚未起跳，
  两条 3D 腿表面几乎同值（783 K：330.4/330.9、349.8/355.8、376.7/397.1 K；879 K：345.1/346.0、374.6/383.4 K）⇒
  **差不在算子，在热输入**：表面升温 5 K/s 对参考 17 K/s，0–1.5 mm 球壳 20 s 只存 ≈340 J（≈17 W）而实验需要 ≈900 J（≈45 W）。
  按内核式子从场里积出的辐射只有 **16.0 W（879 K）/ 9.99 W（783 K）**，恰是两个炉温下 `σA(T_w⁴−T_s⁴)` 的 **23.7 %**
  —— 即 `bandPasses` 缺省 1 时的 `gain = 1 − e^{−0.27}`（`src/LBM/app.py:2060/2092`，注释自己写着 OpenFOAM 的
  heterogeneousP1 是 2 程、带反射 3–4 程；park3 族用 `bandPasses: 3`）。新工具 `scripts/experiments/reference_track.py`
  出对照表；预注册三臂判别实验（`passes = 2/3` 与 `emissivity = 0`，879 K / 1.0 mm / 20 s）写在设计文档 §9。
  **C7/C7b 暂停**（不是失败）：3D 0.80 mm 腿被热闸停在 t = 10.8 s 后连两段无推进（`NO TEETH`），状态记 SUPERSEDED，
  源项修好后在新基态上重跑再判。
- **ax 侧补建 0.80/0.66 mm 的判据配置，并在 0.80 mm 上量到 783 K 的跨格式差收窄（审计 §5.96、设计文档 §8.5）**：
  `C7` 要求同网格两侧，而 ax 侧此前只有 1.0 mm 的腿。新增 `T783_ax150_eqdepth_fv_dx0p80_kfix.yaml`、
  `T783_ax150_eqdepth_fv_dx0p66_kfix.yaml`、`T879_ax_leakprobe_fv150_dx0p80_kfix.yaml`、
  `T879_ax_leakprobe_fv150_dx0p66_kfix.yaml`（`tests/docs/experiments/park6_3d_2026-11-01/configs/`，由 1.0 mm 的 `_kfix`
  配置文本外科，只改 `DX`/`name`/四处输出路径，`DT` 与 3D 侧同为 0.0025）。783 K / 0.80 mm 跑出
  `X` 0.061 %、`TS_center` 402.763 K、`TS_surface` 528.491 K（1.0 mm 是 0.077 / 404.662 / 531.998）；与 3D 1.0 mm 并排，
  `ΔTS_center` 2.391 → 0.492 K、`ΔX` +0.020 → +0.004 pp，等深度剖面上 1 mm 深处的 4.46 K 偏差降到 0.28 K。
  **879 K / 0.80 mm 第 600 步即 NaN**（首发 `V` 的轴行径向分量，启动瞬态内发散，与 `L18` 的「ax 改网格即 NaN」同族）
  ⇒ 按预注册该点作废，879 K 的 `C7` 在本机没有可判点；783 K 的 `C7` 等 3D `dx0p80` 腿（`runs/_fv783dx08`）跑完后判。
- **固相 mixture 的「没写物种表就借物种构造缺省」通道关闭（审计 §5.95，OI-24 结案）**：`solid_capacity_m` /
  `TemperatureSolid.conductivity` 的 MIXTURE 分支逐物种读 `capacity_m` / `conductivity`，物种没写 `thermal` 时返回
  构造缺省 **100 J/(kg·K) / 1.0 W/(m·K)**（`src/LBM/common/_specie_base.py:209-211`）——不是任何材料的值，且不报错。
  现场：park6 的 3D 0.80 mm 判据配置里 `moisture` 声明 `state: solid` 却没有 `thermal`（该物种质量恒 0，所以既有读数未被污染）。
  第一版修法（加载期硬失败）被 park6 自己的工作点否掉；查 ax 发现 `_rebuild_fix_props`
  （`src/LBM/LBM_ax/_io.py:2087-2092`）早就是「表里没有 → 场级 `TS_conductivity` / `TS_capacity`」并写进 docstring
  ⇒ 按 R13 让 2D/3D 跟随 ax。改后 `moisture` 100/1.0 → **1000/0.2**，三条有表的物种不变，加权平均权重为 0 所以
  既有腿逐位不变（f32 恒等加法），回落点名 WARNING + `lb._solid_mixture_fallback` 留痕。新门
  `tests/core/test_solid_mixture_unmapped.py`（3 腿：回落取值 / 半张表保留 / 2D≡3D parity，种回 `for name in []` ⇒ 2 红），
  连带 `test_solid_species_mixture_2d3d` + `test_ax_solid_mixture` + `test_ax_solid_k_species` **16 passed / 24.18 s**。
  残留：park6 位级复跑（等内存）；湿木算例必须显式写 `thermal: {capacity: 4180, conductivity: 0.6}`。
- **两侧固相算子都接上之后的跨格式表（审计 §5.94）**：783 K / 1.0 mm / 150 s 的 `X` 0.057 %（3D `faceFlux`）对
  0.077 %（ax，§5.93 修复后），879 K 对 6.276 % / 6.724 % ⇒ 跨格式 `ΔX` 从温度口径的 −4.119 / −13.104 pp 收到
  **+0.020 / +0.448 pp**，`ΔTS_center` 从 +9.477 / +8.824 K 收到 +2.391 / +3.810 K。两个来源都是数值缺陷
  （温度口径多造焓 OI-19；ax 面通量算子 k = 0，§5.93），不是物理。`ΔTS_surface` 仍 13–17 K，但那是 1.0 mm 上
  「最近格心」探针的深度锯齿（§5.86），等深度剖面只差 4.46 K ⇒ 不作判据。验收结论不改（t783 C1–C4 仍是温度口径
  下的 ACCEPTED，t879 仍 NOT ACCEPTED），但 `C1/C2` 的 fv 版本需重预注册、`C3/C4` 的 0.80 mm 腿仍等内存。
  ax 879 K 腿配置归档 `T879_ax_leakprobe_fv150_kfix.yaml`。
- **`ax` 的面通量算子整段跑在 `k = 0` 上（审计 §5.93，重大缺陷）**：`src/LBM/LBM_ax/_solid_fv_ax.py:273` 用
  `_effective_solid_k` 取导热，而它是 `thermalPropertiesSolid.solidK` 专属通道；park6 配的是
  `conductivity.type: mixture` + 逐物种 `solidCond` 表 ⇒ `TS_k_species_active = False`、`TS_k_* = 0` ⇒
  `k = 0`（把 `TS_conductivity = 0.20487` 覆盖成 0）。后果：所有 ax `faceFlux` 腿的固相导热一次也没发生，
  只做交换/辐射/界面。修法：新增唯一 k 选择器 `src/LBM/LBM_ax/_step_sources.py::_solid_conductivity`
  （CONSTANT / POLYNOMIAL / MIXTURE `fix_mass_weighted` → `solidK` 覆盖 → Rosseland），`_solid_diffusivity` 与
  适配器都改调它，`_effective_solid_k` 在未武装时回落到 `TS_conductivity`。修后 783 K / 1.0 mm / 150 s 重跑：
  `ax X 6.921 -> 0.077 %`、`TS_center 305.000 -> 404.662 K`、`TS_surface 633.200 -> 531.998 K`；同刻 3D
  `X 0.057 % / 402.271 / 545.408 K` ⇒ **两格式从「X 差 121 倍」变成「差 0.02 pp、球心差 2.4 K」**。
  逐壳预算的 `6-9 mm` 残差 `-9.74 -> -0.46 W`，与 3D 的 `-0.55 W` 同值到 0.1 W 级；等深度剖面 0–1.5 mm 最大差
  `90.59 -> 4.46 K`。作废清单见 §5.93.5（6 条 ax `faceFlux` 腿 + 7 节读数），温度口径腿、3D 面通量腿、
  Q8 A/B、Q4 账簿门不受影响。门：`tests/axisym/test_solid_fv_axisym.py::test_face_flux_conductor_reads_the_mixture_table_and_never_runs_insulating`
  （合成 mixture 表 0.5 / `solidK` 0.9 两条腿，种回验证过）。**新 OI-24**：3D `src/LBM/LBM3D/_thermal.py:74` 的
  MIXTURE 分支缺同型「表未配置 = 0」门。
- **逐壳能量预算：3D 闭合、ax 不闭合，且不随 `dx` 收敛（审计 5.90 / 5.91）**：用算子自己的面通量
  （同一组面、同一调和平均、同一环体积）逐格算散度再分壳，3D 783 K 每个内壳残差 `<= 0.64 W`，
  ax 的 `r = 9 mm` 两侧却是 `+4.198 / -1.029 W`（783 K）与 `+5.746 / -0.672 W`（879 K），符号相反、量级相同。
  把 `dx` 从 1.0 mm 加密到 0.5 mm，`6-9 mm` 残差 `+4.198 -> +4.966 W` 不降反升 ⇒ 不是离散误差（OI-22 实验 ② 判决）。
- **算子 κ 是内禀值、不乘 `solid`（§5.91.3）**：`src/LBM/LBM_ax/_solid_fv_ax.py:273` 的 `cond` 来自
  `_effective_solid_k`（`src/LBM/LBM_ax/_step_sources.py:420-446`），返回 `(k_wood*S_w + k_inter*S_i + k_char*S_c)/sum(S)`，
  即木料 0.2046 / intermediate 0.0936 W/(m K)，**不乘 `solid`**；主机孪生用 `k_s*solid = 0.1228`，通量低 1.67 倍。
  代入后 `6-9 mm` 要 9.4 W 交换才闭合，而同帧气相 `TF_dS` 只给出 1.27 W（1.0 mm）/ 0.33 W（0.5 mm）⇒ 差额没有去处，
  必须进算子内部记账（OI-20 第一笔）。
- **新仪器 `scripts/experiments/solid_shell_budget.py`**：只读 checkpoint（numpy，无求解器），逐壳打印 `P` /
  `ex` / 辐射原始权重 / 储热 / `res = stored + P - ex`，参数 `DIR:3D|ax:DX:DZ:DT[:KS]`，不足两帧 `NO TEETH` 退 2。
- **勘误（§5.89 顶部横幅）**：5.89.1 的合计蓄热率 `9.73 / 5.93 W` 是「平均的乘积」，逐格口径为 `6.11 / 3.63 W`，
  偏高约 1.6 倍；绝对瓦数作废，分布结论（3D 四层 1.00-1.17 K/s 对 ax 0.0000-0.905 K/s）不变。
- **两格式的壳层蓄热率（审计 5.89）**：783 K / 150 s、两侧 `faceFlux` 1.0 mm，3D 存 9.73 W 且四层升温率挤在 1.00-1.17 K/s（整体被抬起），ax 存 5.93 W 且 0.0000/0.0080/0.3290/0.9046 K/s （热量只在最外 3.5 mm，内 6 mm 150 s 一格没动）⇒ 总量差三分之一、分布差一个数量级；`X` 的放大器是 `exp(0.058*dT)`，所以判 `X` 必须先判分布。壳层级的传导功率归属仍不发布（阶梯球面的边界格会污染分箱），等 `OI-20` 的 kernel 侧逐格记账。
- **同一 783 K 工作点的算子 A/B（审计 5.88）**：存焓 `1796.6 J`（温度口径）对 `1439.7 J`（`faceFlux`）⇒ 多存 `462.6 J`（+32.1 %），固相体均 `578.350` 对 `496.670 K`；体积交换符号翻转（`-2.3035 W` 对 `+2.6304 W`）。多出来的焓按深度是近乎常数的偏置（`+91.58 K` 表面 → `+59.80 K` 12–13 mm），入口是粒内 `rhos` 低到 `0.0152 kg/m3` 的部分填充格（`D = k/(cp*rhos)` 高 2.7 万倍，`L23` 的孔隙尺度版本）。
- **783 K 的两种固相导热算子对照（审计 5.87）**：同一 150 s 工作点上 `faceFlux` 与温度口径给出完全不同的深部温度。温度口径下两格式的中心都被抬到 452–462 K，而 `k/(rho*cp) = 1.80e-07 m2/s` 意味着 150 s 只穿透 5.2 mm ⇒ 温度口径给深部开了一条非守恒输运通道（OI-19）。换成 `faceFlux` 后 `3D X 8.691 -> 0.057 %`、`ax X 4.572 -> 6.921 %`（`dX +4.119 -> -6.864 pp`），`3D TS_center 461.900 -> 402.271 K`、`ax TS_center 452.423 -> 305.000 K`（`dTS +9.477 -> +97.271 K`）。验收表的 `C1`/`C2` 因此记作 **PENDING-OPERATOR**（读数属温度口径），待 `faceFlux` 的 1.0 / 0.66 mm 两腿重测。
- **新仪器 `scripts/experiments/format_depth_budget.py`**：按到球心距离分箱（3D 每格 `dx^3`、ax 环体积 `2*pi*r*dx^2`），逐深度打印 `Ts` / `Ts-Tf` / `Q_vol = sum coef*surf*(Tf-Ts)*V` / 孔隙气速 / 辐射份额，并积分颗粒表面的对流通量。783 K 的读数：3D `Q_vol = +2.6304 W`、ax `+1.7809 W`；辐射 `sum rad*V` 两格式逐位相同 `4.795895e-07`。判别量是交换的符号：3D 全深度 `Ts-Tf = -1.4..-1.8 K`（气相略热，逐深度放热），ax 壳层 `+18.33 K`（固相把 6.50 W 交给气体）而 1–4 mm 交回 7.31 W ⇒ ax 是「辐射加热 + 气体扫走」的准稳态，3D 是体积式加热。
- **表面探针是最近格心、不是等深度量（审计 5.86）**：`src/LBM/sampling.py:456-458` 用 `int(round(loc/dx))` 取最近格心，
配置里「表面下 1.0 mm」的 `TS_surface` 在 1.0 mm 网格上实际命中球面格（深度 0），0.5 mm 网格命中 0.75 mm ⇒ ax 的
`TS_surface` 1.0/0.5 mm 差 −51.8 K 是深度错位而不是网格敏感（等深度 0.25 mm 箱只差 +3.47 K）。探针深度随 `dx` 锯齿
（0.80 → 0.50、0.66 → 0.47、0.50 → 0.75 mm），已在设计文档 `6.6` 里作为 `D2` 的追加口径（预期 `d` 大 5.4 K，不得计入
`H-band`）。新仪器 `scripts/experiments/surface_depth_profile.py` 按到球面距离分箱并给体积加权剖面；ax 0.5 mm 腿顺带给出
`X` 6.921 → 7.044 %（+0.123 pp）⇒ ax 的 `X` 在 1.0 mm 上已收敛。
- **等深度跨格式对照**：150 s、两侧 1.0 mm 时 0–1.1 mm 壳层 ax 高 77–91 K、1.3 mm 起反转（ax 冷 11–93 K）⇒ 783 K 的 88 K
表面亏空差不是探针假象，与「ax 陡壳 + 冷心、3D 平剖面」一致。
- **`D2` 网格收敛判据预注册 + 判决执行器**：`docs/design/acceptance_rescoping_2026-11-23.md` 新增 `6`，在 0.80 / 0.66 mm 腿跑完之前写死观察量（`X` / `TS_surface` / `TS_center` / 表面亏空 `d`）、两个互斥假设
  （`H-band` 沉积带被网格量化 vs `H-topology` 贯穿流摊平）、二阶 Richardson 规则（`r = 0.825`）与四条「不许事后调整」；新仪器 `scripts/experiments/d2_convergence.py` 从每腿的采样 CSV 取 `t = 150 s` 机械执行判决
  （`D2-PASS` / `D2-PARTIAL` / `H-BAND-REJECTED` / `VOID`，`NO TEETH` 退 2），四条分支各用假腿验过活性。同时把 3D 0.80 mm 腿的内存守卫阈值从 2.6 GB 抬到 4.2 GB（1.63 M 格腿的建场峰值更大）。
- **表面亏空 2x2 与一处误归属更正（审计 5.85）**：四个 ax `faceFlux` 腿里，流动臂的炉温-表面亏空跨 96 K 只差 3.05 K，去贯穿流臂漂 24.30 K ⇒ `D1` 必须限定在「同一流动配置」。同时更正 5.83.3 把 `runs/_ff_ax150` 误当成温度口径腿的说法（该配置第 78 行即 `solidConduction: faceFlux`）。
- **表面热预算与径向分布（审计 5.84）**：band 辐射只吸收入射的 23.7 %（`gain=0.236621`）并摊在 1.5 mm 壳层，
  折算功率 3D 7.83 W / ax 5.85 W；体积换热 3D +2.418 W（摊在整球）、ax +3.229 W（66 % 压在 8–10 mm）。
  ⇒ 两格式拿到同量级的热，150 s 的 `X` 差只能记在落点（3D 摊平成 404→544 K，ax 压成 305→633 K 薄壳 + 630 K 热极）。
- **去贯穿流对照与验收判据重划提案（审计 5.83）**：ax 783 K 的 `faceFlux` 腿把 `down`/`up` 的 inlet/outlet 改成 `wall` 后
  `X` 6.944 %（流动臂 6.921 %）、`TS_surface` 645.358 K（633.200 K，+12.158 K）⇒ ax 的流动不是表面亏空主因；
  但 `vmax = 6.878e-03 m/s`，只能称「去掉贯穿流」。据此把审计 5.82.3 的「亏空与炉温无关」收窄为「同一流动配置内」，
  并新增提案 `docs/design/acceptance_rescoping_2026-11-23.md`（`D1`–`D4`，未生效）。
  同时登记本机新硬约束：**主机内存**——3D 1.0 mm 腿要约 2.0 GB 空闲、0.80 mm 要约 2.3 GB，实测只有 0.44–0.61 GB，
  预检直接 BLOCK，`C3`/`C4`/`D2`/`D3` 的 3D 半边全部排队。
- **3D 783 K 的守恒闭合读数（审计 5.81 / 5.82）**：1.0 mm `faceFlux` 腿给 `X` **0.057 %**（温度口径 8.6914 %）、`TS_center` 402.271 K、
  `TS_surface` 545.408 K；ax 同口径 6.921 % ⇒ 跨格式 `ΔX` 从 +4.120 pp 变成 **−6.864 pp**，`C1` 的 X 列按 `OI-13` 口径降级、
  `C3`/`C4` 在守恒闭合下无腿。同时登记一条新判据：**表面亏空**（炉温 − `TS_surface`）在守恒闭合下与炉温无关（3D 237.6/235.6 K、
  ax 149.8/146.8 K，差 2–3 K），温度口径下漂 30–101 K；跨格式差 88 K 由穿透流解释（3D 气相热于固相 24.2 K、ax 固相热于气相 2.9 K）。
  登记 `OI-21`：跨格式 X 判据退役条件 = 同拓扑同闭合的网格收敛序列，或与实验 TGA 对比。
- **783 K 的闭合差与 `t783` 电池复测（审计 5.79 / 5.80）**：20 s 双胞胎（只差 `solidConduction`）存焓 −118.2 J（−5.91 W），
  表面 −20.461 K、体均 −25.53 K、`max|ΔT|` 69.38 K，与 879 K 的 −7.5 W 同量级；两臂 20 s 内 `X` 都是 0（879 K 同刻 5.16 %）。
  ax 1.0 mm 的 150 s 复测腿（只加 `faceFlux`，583.6 s）给出 `X` 4.5716 → **6.921 %**、`TS_surface` 610.321 → 633.200 K、
  `TS_center` 452.423 → **305.000 K**——**守恒闭合在 783 K 抬高 X、在 879 K 压低 X**（40.031 → 29.083），
  符号由伪焓落点相对点火阈值决定 ⇒ `C1`/`C2` 的符号判据改闭合后可能逐格式翻转。ax 腿另有 1–3 号面零梯度/周期包裹的口径差（已登记）。
- **ax 温度口径的伪焓份额与落点（审计 5.78）**：`solid_source_integral.py` 加 `--arch ax`（环体积）后量得 ax 40 s 探针腿
  缺额 233.800 J = **35.4 %**（+6.68 W），对 3D 无化学腿 43.8 %（+8.88 W）⇒ 份额同量级，跌幅差（ax −27 %、3D −88 %）来自**落点**：
  3D 温度口径把壳层抬高 180.9 K（824.343 对 643.399 K），ax 反而压低 56.4 K（675.833 对 732.246 K）并把体心抬 198.3 K。
  `§5.77.4` 第 1 条的「份额更大」改为「落在 Arrhenius 壳层 / 落在内部」。该工具在化学打开、`cap` 不冻结的窗口上**不可用**（会给伪值）。
- **冻固相没有改变 `X`：`§5.75` 的作废范围收窄（审计 5.77）**：修好 restart 武装后用同一条配置重跑到 150 s
  （`runs/_fv879b`，5 段）得 `X = 6.279 %` 对冻固相腿 `6.275 %`（差 0.004 pp）、`TS_center` 448.644 对 448.638 K、
  `TS_surface` 643.399 对 643.805 K、场级 `TS` `max|Δ|` 0.903 K，而 `solid` 积分确实从 5148.1484 演化到 4916.9766。
  ⇒ `X`/`TS`/`char`/`inter`/径向 `TS` 分箱这些一阶读数**恢复有效**；仍作废的只是从 `solid`/孔隙场读出的量与
  「孔隙反馈」类论证。`runs/_ff3d150`（冻流腿）仍未重跑，引用前须复验。
- **两侧都用守恒算子后 `X` 仍差 4.63 倍 ⇒ `X` 列的跨格式验收无解（审计 5.77.4）**：`runs/_axleak_fv150`（ax `faceFlux`）
  对 `runs/_fv879b`（3D `faceFlux`）= 29.083 % 对 6.276 %，`TS_center` 305.0 对 448.6 K（ax 体心停在进气温度）。
  守恒算子在两侧都拉低 `X`（3D 53.14→6.28、ax 40.03→29.08），3D 降得更狠（伪焓在壳层占的份额更大）。
  ⇒ `C5`/`C6` 重预注册把 `X` 降为同格式网格收敛判据，或改「同拓扑（两侧冻流）」对照。
- **造焓的证据链收口：`B1` 界面通道在 park6 上从未启动，kernel 侧源功率积分缺 43.8 %（审计 5.76.9 / 5.76.10）**：
  四条 park6 3D 帧 `solid.max()` 全 `0.600000`、`n(solid>=1) = 0`（`porosity: 0.4`），而
  `_ensure_solid_face_exchange()`（`src/LBM/LBM3D/_evolution.py:1171-1179`）只把 `solid>=1 ∧ 非 fixedWall` 当墙 ⇒
  `_apply_solid_interface_flux()`（`:232-233`）整条腿不 launch（ax 谓词相同，`src/LBM/LBM_ax/_step_sources.py:1463-1484`）；
  783 K 的壁是**面** `fixedValue` BC、`wall_mask` 全 0 ⇒ `_stamp_fixed_wall_temperature` 也从未启动。真通道是体积式 LTNE
  换热（`Σ(coef·surf·V) = 1.716049 W/K`，两格式逐位同）。⇒ `§5.76.8` 的 `F = 2.6–3.2` 不得当 `k_g` 证据、`§5.76.6` 的
  「毛注入 ≥ 11.4 W」降为上界、**`OI-15` 从 park6 判据路径摘掉**（只在有 `solid>=1` 格的几何里启动）。
  替代量法不依赖任何 host 侧通道算式：温度口径臂 `TS_dS`（kernel 写的源项）逐帧积分 `∫P dt = 342.414 J`（10→40 s、
  均值 11.415 W）对存焓 `ΔE = 608.878 J` ⇒ 缺额 266.465 J = **43.8 %、等价 +8.88 W**；fv 臂同口径 12.116 W 对 booked
  12.11 W 闭合 0.05 %（其 `TS_dS` 每步被适配器清零）。⇒ `OI-19` 量化升级为「源功率积分缺 43.8 %」。
  新工具 `scripts/experiments/solid_source_integral.py`（`--leg` 可重复、口径可换、不足两帧 `NO TEETH` 退 2）。
- **`Q8` 受控 A/B：化学关掉后，温度口径仍向固相多造 +7.5…7.7 W（审计 5.76，新 `OI-19`）**：两条配置
  （`tests/docs/experiments/park6_3d_2026-11-01/configs/T879_q8_nochem_fv40.yaml` / `..._temp40.yaml`）除
  `solidConduction` 键外逐字相同、都无 `chemistry:` / `reactions:`；t=40 s 两腿 `specie_wood_S` 都是 5.405555e+06、
  `Σ solid` 都是 5148.147（零转化）。读数：存焓 fv/temp 132.1/200.5（10 s）→ 509.4/809.5 J（40 s），
  Δ 折算 +6.84 → +7.72 → +7.73 → +7.50 W。判据：`B1` 界面通道两臂同内核，其驱动力 `ΣA·(TF−TS)` 在 40 s 是
  fv 0.3363 对 temp 0.2076 K·m²（fv 大 62 %），驱动力更大的臂反而少存 300 J ⇒ 温度口径臂必有一项额外焓源；
  该源 20 s 后锁定、不发散，与 `L23` 受控台阶 3.2–8.5 J/s、`§5.75.5` 同刻差量 7.77 J/s 三方吻合。
  ⇒ 「容量反馈放大算子差」的旧解释作废（改为「温度口径多造焓、面通量守恒」），温度口径不能再做 879 K 的
  `TS`/`X` 仲裁；783 K `C1`/`C2` 状态不变（同闭包两格式之差，泄漏一阶相消，判读须注明）。
- **撤回 879 K `faceFlux` 的 `X` 读数：那条腿的固相演化从未武装（审计 5.75）**：分段路的 `restart` 分支跳过
  `load_initial_conditions()`，`porosityEvolution` 的掩码/`rho_matrix`/`solid0` 从未建过 ⇒ `solid` 冻在初始条件上
  （842 700 格里 0 格变化），而 `rhos` 照常按化学变。干净对照：`runs/park6_long/T783_3d300`（连续腿）`solid` 积分
  5148.148 → 2114.955（300 s）、`runs/park6_long/T879_3d300`（连续腿）5148.148 → 2914.660（150 s，`X` 53.14 %）。
  ⇒ `§5.66`/`§5.72`/`§5.73`/`§5.74` 里所有来自 `runs/_fv879`、`runs/_ff3d150` 的 3D 读数（`X` 6.273 %、`TS` 448.638/643.805 K、
  固相体积 5.1481e-06 m³、存在焓 1569.32 J、95 分位 644.78 K、`Qvol` −0.290 W、径向分箱、界面 `sum A*dT` 1.1064e-01 K·m²、
  冻流 5.885 % 与「−0.388 pp / +7.44 K」）**全部作废**；8.47 倍的 `X` 差是伪影，不是「两个容量反馈不动点」。
  `783 K` 的 `C1–C4`（ACCEPTED）与 ax 侧全部读数来自单发腿，**不受影响**。修复 7d6a8ec6 + 门
  `tests/core/test_restart_arms_model_setup.py`；重跑腿 `runs/_fv879b` 进行中，读数落 `§5.75.5`。
- **restart 不再丢掉模型武装：`porosityEvolution` 在续跑腿上从第 0 步就是关的（修复 + 门）**：
  `src/LBM/run/runner.py` 的 `_load_initial(restart)` 只调 `prepare_restart_fields()` + `import_checkpoint()`，
  整段跳过 `load_initial_conditions()`，而后者是唯一武装 config 驱动开关的地方（`porosityEvolution` 的
  `_evo_mask` / `rho_matrix` / `solid0` / `_evo_fix_solid_S`、`darcyUdf`、`emissivityUdf`、`evo_refresh_backend` +
  `refreshInterval`、`seed_rhos_refresh_envelope`、`geometry.<zone>.fixedWall`）。实测（2026-11-23 五段 879 K
  faceFlux 150 s 腿）：`poroON=0`、`restarts=10`（ckpt 里残留早先 aborted 腿的 `step_0000000.npz`，驱动 `--restart auto`
  从第 0 步起就在 restart 模式），t=150 s 时 842,700 格里 `solid` 与初始条件**逐位相同**、`rhos` 却按化学变了
  ⇒ 固相体积/热容/孔隙全部冻在 IC。旧行为 → 新行为：restart 分支在 `import_checkpoint()` 之前调
  `load_initial_conditions()`，重新武装开关并重播种子场，import 随后覆盖状态（恢复值仍赢；`solid0` 改从几何 IC
  捕获，否则 Darcy 的 `X = 1 − solid/solid0` 从 1 起算）；日志新增 `Re-arming config-driven model setup before restore...`。
  门 `tests/core/test_restart_arms_model_setup.py`（slow、13 s）：8³ 3D 夹具 fresh → ckpt → restart，断言 `poro_evo`、
  `_evo_mask`、`solid0` 逐位相同、`_evo_fix_solid_S`、`evo_refresh_backend/interval`，并把 `wood` 写 315 后 `solid == 0.3`；
  mutation（还原 `runner.py`）报 `restart left porosityEvolution unarmed`。退役条件：无 —— 续跑不得依赖进程历史；
  若将来 ckpt 显式存武装标志，改成「断言导入的标志与配置一致」而不是重武装。
  连带：`tests/core/test_empty_solid_zone.py` 的 `_load()` 补 `runner.mode = "production"`（陈旧红，与本修无关）。
- **879 K 的 `X` 是两个容量反馈不动点，不是算子精度（审计 5.73，OI-17）**：只换固相传导算子的两条 3D 腿
  （同球 R=12.7 mm、同 0.01 m/s 入口、同六面 879 K、同辐射、同六反应）在 150 s 给出固相体积 5.1481e-06 / 2.9147e-06 m³、
  存在焓 1569.32 / 1072.24 J、固相 95 分位温度 644.78 / 843.02 K、`Qvol` −0.290 / −9.686 W、`X` 6.273 % / 53.135 %。
  `porosityEvolution: true` 让热容随转化下降 ⇒ 正反馈：8.47 倍 `X` 差对应 1.77 倍剩余热容，温度口径另背 3–10 J/s 的非守恒源。
  ⇒ 新登记 **OI-17**：「同一时刻的转化率」不是算子/格式精度的度量。旧行为 → 新行为：无代码变化（只登记与改判据）。
- 仪器：`scripts/experiments/radial_conduction_reference.py` —— 用腿自测的表面温度史做 Dirichlet、
  解 1D 球对称纯传导（backward Euler + Thomas），给球心温度下界；3D `faceFlux` 腿平均高出 8.74 K、ax 腿高出 28.61 K
  （150 s 时 +51.78 K）⇒ 「ax 内部过冷」作废。
- **收敛：879 K 的 X 差不是算子缺陷（审计 5.71）**：五项同口径（`C_tot` 9.73 J/K、`k` 质量加权同值、
  `Σ(coef·surf·V) = 1.716049 W/K` 逐位相同、`dE/booked` 1.001/0.995、只有 `V_cells/V_eq` 差 1.28×）证明两侧固相算子等价，
  `OI-16` 的「算子不等价」指控撤回；差别在**固相温度剖面**（3D 640→518 K 平缓、ax 751→313 K 陡峭），
  ax 外壳靠表面辐射（关交换对照腿只降 3.3–12.8 K）。⇒ 879 K 的 X 列（6.273 % vs 29.083 %）不是跨格式判据，
  是「同一颗球在方盒贯穿流与圆柱环隙绕流里的两个传热问题」（L19 机制版）。
  新配置 `T879_freezeflow_3d150.yaml` / `T879_freezeflow_ax150.yaml`（进出流面全改 `wall`，单变量去流动，
  `--check-config` PASSED）预注册冻流判据 Q6；`T879_noexch_ax40.yaml` 为关交换对照腿。
- 仪器：`scripts/experiments/solid_heat_partition.py`（固相容量/质量三元组）与
  `scripts/experiments/solid_gas_handoff.py`（`exchange|profile|flow|penetration` 四个跨格式探针）——
  OI-16 的取证工具；审计 §5.70 记下「两侧热入率同量级（21.39 vs 19.98 J/s），3D 的等温线穿透比 ax 快 2.5–6 倍，
  差别来自颗粒内气相通道而非固相算子」。

### Added
- **Q4 双侧固相账簿：`booked`（求解器记下的焦耳）对上 `stored`（算子存下的焓）（审计 5.69）**：3D 与 ax 的
  面通量适配器各加一个 `booked` 标量场（`apply_sources` 里按 `C_raw·V` 累加 `dS·v_scale`，用未上地板的容量以便
  把地板份额留在读数里），并各加 `enthalpy()` / `booked_energy()`；新 `scripts/experiments/fv_ledger_report.py`
  先读 `stored0` 再手步进到 `endTime`，打印 `booked / stored / stored0 / dE / dE/booked / n_sub / rate`。
  真腿读数：3D 879 K 5 s `booked=106.965 J dE=107.096 J ratio=1.001228 rate=21.39 J/s`；ax 879 K 40 s
  `booked=799.200 J dE=795.450 J ratio=0.995307 rate=19.98 J/s`（两侧 `C_tot = 9.73 J/K`）。
  旧行为 → 新行为：无物理变化（只加诊断场与脚本）；两条腿的界面给热率同量级（差 7 %），
  所以 150 s 的 X 差 29.083 % vs 6.273 % **不是热输入差**，登记 OI-16（两种格式对部分填充格的容量/面积簿记不等价）。
- **修 ax 账簿少乘一个 `dr` 的体积缺陷**：`SolidFvConductionAxAdapter.apply_sources` 原写 `2π(i+0.5)dr·dz`，
  环体积应为 `2π r_c dr dz`（`self.op._vol(i)`），`booked` 因此膨胀 `1/dr = 1000×`（40 s 腿读 2.0e4 J/s）。
  门为何没牙：夹具 `dx=dt=1.0` 时漏掉的 `dr` 数值上等于 1 ⇒ 夹具增参 `dx/dt`、ledger 腿改物理网格
  `dx=1e-3`、断言改与独立 host 体积比（`booked/host=1.000000`）。3D 的 ledger 腿同修（懒建适配器、容差 1e-5）。
  旧行为 → 新行为：诊断口径修正，物理读数不变。退役条件：无（缺陷已修）。
- **ax `write_back` 补齐 `TS_G_comp` 播种**：ax 宏量恢复读 `TS_G_comp` 再抄进 `g`，只播 `TS_g_comp` 会在
  下一次 launch 被丢弃（3D 早已两侧都播）。实测逐位无变化（影子对平衡场是不动点），保留是为 R13 与将来
  宏量口径改动时的安全性。旧行为 → 新行为：无可见变化。

### Added
- **真算例 5 s 双胞胎腿（`T783_park6_3d_probe5s_{temp,fv}.yaml`）与 `run_config_to_end.py`**：把
  `solidConduction: faceFlux` 放进真实 park6 3D 腿各跑 2000 步（~8.6 步/s）。两臂 t=5 s 读数几乎相同
  （`TS_surface` 330.9335 vs 330.3809 K 即 −0.167 %、`TS_center` 305.0208 vs 305.0000 K、`max T` 差 3e-4 K、
  `wood_S` 积分逐位同）——守恒面通量在耦合腿里行为中性；床的升温由气固界面交换主导，单看「床暖没暖」
  判别不出壁面导热的死格缺陷（该判据作废，审计 5.63）。新增 `scripts/experiments/run_config_to_end.py`
  作为 `load_config` + `run_case(mode="production")` 的薄入口（本机 `.venv/Scripts/lbm.exe` 是另一棵树的
  陈旧 console script，跑本仓算例会死在 `Unknown EOS 'compressible'`）。
- **面通量接线补两个缺口：`fixedWall` 储热层 + periodic 响亮拒绝（审计 5.62）**：`SolidFvConduction` 新增
  `pin` 场，`live=1 ∧ pin=1` 的格当无限热容储热层（每步从 stamp 后的 `TS.S` 重读温度、不 book、不吃
  `dS`），否则 `is_fixed_wall` 被标 dead 会让 783 K 炉壁与床完全解耦——`ΣCT` 仍守恒，但床永远停在初温。
  新门腿：10³ 中面 400 K 储热层 40 步 ⇒ `wall=[400.0000, 400.0000] K near=+2.050 K far=+0.000 K`
  （旧掩码 near 恒 0）。`TS.BC` 默认 `periodic` 现在被 `_apply_bc` 响亮拒绝（R16）而不是静默零梯度绝缘。
  P4：`interface_leak_uniform_porous.py capstep` 从 `dE=-2.291907 J`（`dE/booked`=-392）变为
  `+5.801111e-03 J`（≈基线 booked +5.841019e-03，残差 1.66e-7·ΣCT）。门 4 passed / 28.57 s +
  10 passed / 10.49 s。旧行为 → 新行为：接面通量时壁面开始真正供热、周期标量面从静默绝缘变成报错；
  缺省（temperature）逐位不变。退役条件：P1–P3/P6 判据通过。**面通量接成配置开关（L23 第二段，审计 5.61）**：`thermalPropertiesSolid.solidConduction: temperature|faceFlux`
（缺省 `temperature`，不动任何东西）＋ `solidConductionFloorFactor`（`[0, 1)`，只在 `faceFlux` 下合法）。
`faceFlux` 时 3D AB 的固相导热走 `SolidFvConduction3D`（每个内部面一份通量，一格加一格减），六面
`TS` 标量 BC 映射到 FV 面（`fixedValue` = Dirichlet，其余零梯度）。修 `seed()` 未设 `_seeded`
⇒ `step()` 每步重播种、首步一次性丢 5.5e-3（1.275752 J）的问题；修后 `[fv-wired] drift=1.347e-06`、
`max|dT|=7.548 K`、`n_sub=1`。门 `tests/scalar/test_solid_fv_solver.py` 3 passed / 22.31 s、
`tests/scalar/test_solid_fv_config.py` 7 passed / 14.60 s。旧行为 → 新行为：缺省逐位不变，只有显式
`solidConduction: faceFlux` 才切换算子（过冲证据见 §5.52，C5/C6 待重预注册）。退役条件：P1–P4/P6 判据通过后。- `src/LBM/LBM3D/_solid_fv.py`: `SolidFvConduction`, a conservative face-flux Laplacian for the 3D solid temperature (opt-in, NOT wired yet). One stored flux per interior face, added to one cell and subtracted from the other, so `sum(C*T)` can only change through boundary fluxes; capacity is floored at `3e-3*max(C)` as a stability device only. Gate `tests/scalar/test_solid_fv_conduction.py` (3 passed / 3.41 s): a 10x capacity step conserves to `3.250e-07` relative over 400 steps where the D3Q7 temperature form loses `-4.003341 J` (0.72 %, audit 5.45), a linear profile between Dirichlet ends is a fixed point to 0.000e+00 K with one flux value on every interior face, and the floor raises only the cells below it (audit 5.60).
- **879 K 的三通道账簿：辐射是唯一大正项，反应热按转化量归一后 3D 低 13 %（审计 5.59）**：
  用 `park6_channel_budget.py --sources` 把两支 879 K 腿积到 150 s —— ax exchange +129.8 / radiation
  +1652.3 / reaction -94.2 / `Sigma dS` +1488.0 J；3D -91.4 / +1543.2 / -108.7 / **+1143.1** J；
  `X` 40.03 / 53.14 %。辐射占 `Sigma dS` 的 111 % / 135 %（另两项为负）=> 879 K 的固相升温由
  `Tamb = 879 K` 的辐射驱动；3D 辐射少 6.6 % 是表面更热的反馈；3D 可记账热少 23 % 却更热 => 供热
  只能来自界面输运泄漏（879 K 缺额 ax 302.13 / 3D 540.43 J）。按单位转化量 `|Q_rxn|`/kg 43.5 /
  37.8 kJ/kg（-13 %）。预注册 P6：面通量落地后 3D `Sigma dS` >=1339 J、`|Q_rxn|`/kg 差 <=5 %、缺额
  份额 <=10 %。门 `tests/core/test_park6_channel_budget.py` 18 passed / 1.00 s。旧行为 -> 新行为：无
  （只加读数与预注册）。退役条件：P6 三条判过。
- **3D 辐射源与其闭合式一致到 6.6e-5；「879 K 辐射少记 12.8 %」撤回（审计 5.58）**：新增一步夹具
  `scripts/experiments/radiation_book_probe.py`（10^3 均匀多孔、换热系数与面积置 0、四臂含 880/879 K
  的近-Tamb 相消区）与逐格通道拟合 `scripts/experiments/radiation_book_fit.py`。读数：305/1200、900/1200、
  1200/305、880/879 四臂的内核辐射与 `eps*sigma*(S/V)*(Tamb^4-T^4)` 相对差 6.6e-05 / 6.6e-05 / -6.6e-05 /
  -6.37e-05 => 3D 辐射代数没有缺陷。门 `tests/scalar/test_radiation_book_is_exact.py`：慢道 2 passed /
  17.34 s，快道 2 passed / 0.30 s（钉 `_route_reaction_heat` 写 `TS_dS` 与 `solid_radiation` 的 S/V 代数）。
  旧行为 -> 新行为：无（只加仪器与门，求解器未改）。退役条件：无。
- **879 K 的交换簿：结构翻转，「3D 交换更强」反号（审计 5.56）**：新增孪生腿
  `configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_probe150s_satbook.yaml`（只改 name / checkpoint interval /
  输出路径）。读数：ax 末帧 net −8.359 W / gross 8.931 / intensity 5.205 / 固相更热 71.0 %；3D −6.451 / 6.922 /
  4.034 / 78.4 %。783 K 的结构差（38.1 对 52.9 %）在 879 K 收缩到 7.4 pp，且 3D 交换强度反而低 22 % ⇒ 「3D 多换热」
  不能解释 T879 的 X 列；3D 的净放热少 1.9 W（少还一份给气相）才是这一档的方向。门：快道 9 passed / 1 deselected，
  slow 道 1 passed。
- **单帧跨网格：「固相更热」份额不收敛（审计 5.55.6）**：交换强度 `gross/Σh·V` 从 1.0 mm 的 0.905/1.342
  （3D +48 %）收敛到 0.8 mm 的 0.821/0.831（+1.2 %），而「固相更热」的 `h*V` 份额缺口从 14.8 pp 扩到 23.2 pp
  （38.1/52.9 → 21.6/44.8 %）⇒ 交换强度是 1 mm 的体素化产物，结构差是格式级的。单帧 `net/gross` 是抵消主导量，
  不可跨网格引用。
- **`booked` 的格式差是净额不是强度（审计 5.55）**：新增 `scripts/experiments/exchange_saturation_book.py`，
  逐格复算 `analytic_exchange_heat` 并拆出交付项、未饱和上限、`gross = Σ|q|` 与「固相更热」份额。1.0 mm 对：
  `3D/ax` 的 `booked`ex 0.710、上限 0.746、gross 0.868、`ex+rad` 0.904（与独立账簿 0.887 差 2 %）；net/gross
  89.2 % → 73.1 %，末帧「固相更热」的 `h*V` 份额 38.1 % → 52.9 %。结论：3D 一半以上接触面上热量从固相流向气相，
  这是 §5.45 未记账泄漏的下游效应，不能据此改 `exchangeCoef/Surface`。门 8 passed / 3.48 s。退役条件：
  面通量修法落地后按预注册 P5 复核。
- **面通量修法会不会闭合：先做符号与量级检验，答案是「会过冲」（审计 5.54）**：新增
  `scripts/experiments/postfix_expectation.py`（速率口径的 `dE = booked + gap` 首阶像）。1.0 mm 同窗读数：
  `3D/ax` 现状 `dE` 1.046 / `booked` 0.887 / `gap` 1.235；拆掉未记账通道后 `dE` 比 → **0.887**，即 3D 从
  更热（+4.6 %）翻成更冷（−11.3 %）。结论：L23 的正当性是记账正确性而非验收精度，落地后必须重新预注册 C3–C6。
  门 `tests/core/test_postfix_expectation.py` 7 passed / 2.38 s。旧行为 → 新行为：无（只加仪器与门）。
  退役条件：3D 出现面通量腿后用它重算这张表。
- **L23 第一段的施工定位：面通量通道 2D 无、3D 无、ax 有（审计 5.53）**：新增
  `scripts/experiments/solid_conduction_scope.py` 把五个决定点扫成机器可读的表 —— 共享的 `k/C` 分子
  （`src/LBM/common/_thermal_base.py:196`）、3D 的逐格扩散率（`src/LBM/LBM3D/_scalarField.py:122`
  `tau_i = 4·D_i + 0.5`）、3D 固相碰撞点（`_evolution.py:1358`）、ax 的面通量函数（`_step_sources.py:961`）、
  ax 的武装闸（`_io.py:1502`）。结论：3D 的 84.2 % 未记账焓不是系数错，是这个格式没有面通量通道；
  ax 有通道（仅径向）但 park6 武装不起来。门 `tests/core/test_solid_conduction_scope.py` 5 passed / 0.76 s，
  变异（改名 `_substep_face_flux_TS`）⇒ 扫描腿红。旧行为 → 新行为：无（只加仪器与门，求解器未改）。
  退役条件：3D 面通量落地时把「3d 无通道」那条腿翻成正向点名。
- **标量输运的未记账焓在整条腿上定价（审计 5.52，探针 `scripts/experiments/conservative_conduction_pricing.py`）**：
  `CONTRIBUTING.md` L23 的修法（守恒面通量 + 纯容量地板 `3e-3*C_max`）此前只有单帧读数（0.0125 s、1.2 %），
  现在沿归档帧逐窗积分：温度形式的未记账能量 `drift` 是台账缺口的 **45.0 %（ax 1.0 mm）/ 49.4 %（ax 0.8 mm）/
  84.2 %（3D 1.0 mm）**，地板化后的残差在腿尺度是 **1.96 %**（3D 1.0 mm，正好压在 P2 的 2 % 线；0.8 mm 单窗
  3.12 % 越线，因为它的最坏格要 4087 子步而 `3e-3` 地板只买到 2 子步）。`--floor-k` 把导热一起抬会让残差
  翻倍（23.97 → 41.04 J）而子步一个不省 ⇒ 地板只抬容量。旧行为 → 新行为：读数从「单帧 1.2 %」变成
  「整腿 1.96 %」，且 `drift` 不是常数偏置（逐窗跟随 `|TS_dS|`）⇒ 常数修正项被否。
  门 `tests/core/test_conservative_conduction_pricing.py`（8 腿）。

- **守恒标量算子的刚性定价（容量地板）**：`scripts/experiments/capacity_floor_tradeoff.py` 量出 park6 3D 1.0 mm 的守恒面通量算子需要 **89 个显式子步**（最坏格 `C = 38.2 J/(m3 K)`，纯木料的 3.4e-5），而把容量从下往上  夹到 `3e-3*C_max` 只要 **1 个子步**，残差是温度形式缺陷的 **1.2 %**（0.0125 s 窗）、**0.42 %**（0.05 s 窗），  被抬的 144 格只持有容量的 **0.0013 %**。ax 腿 `C_min` 4362 / 19 947 ⇒ 全部 `n_sub = 1`，刚性是 3D 体素化产物。  落地判据 P1/P2/P3 见审计 §5.51.4。门 `tests/core/test_capacity_floor_tradeoff.py`（快道 6 passed / 1.11 s、  慢道 1 passed / 26.50 s）。old behaviour: 没有地板概念；new: 地板是 `C_max` 的配置化份额；reason: 89 子步不可付。  retirement: 出现无条件稳定的面通量实现（局部隐式/ADI）时删掉地板。
- 温度形式标量算子在真实 park6 容量场上每秒凭空造 3.2–8.5 J（ax 1.0 mm 3.2005、ax 0.8 mm 2.4534、
  3D 1.0 mm 8.4835 J/s），而守恒的面通量形式在同样模板上只差 ≤1.1e−13 J —— 即 §5.46 未记账焓的 61–138 %。
  逐面恒等式 `dE/dt = Σ A·flux·(C_lo − C_hi)` 残差 ≤2.1e−14，71.5–80.0 % 落在容量比 >2 的面上。
  新探针 `scripts/experiments/capacity_drift_on_real_field.py`、门 `tests/core/test_capacity_drift_real_field.py`
  （5 passed）、审计 §5.50、README §8.145。代价：3D 场显式刚性需 89 子步。
- 焓矩换装被原型否掉（背景：AGENTS L23 的修法原定为「TS 矩改成 `C·T`」）—— numpy D3Q7 上裸换矩守恒到 2.4e−16，却把 40 K 的坡走成 1118 K，对 FV 面算子差 1394 K；
  加 `k·T·∇lnC` 面通量修正也只抵掉一半（588 K）并开始破坏守恒。对比度 2/5/10/20× 给 221/748/1394/2339 K，与 `dt` 无关。
  结论：L23 的修法必须是面通量格式或界面容量平滑 + TRT，不是换矩。新脚本 `scripts/experiments/enthalpy_moment_prototype.py`、门 `tests/core/test_enthalpy_moment_prototype.py`（5 passed / 17.1 s）、审计 §5.49、README §8.144。

- 验收底账回归门 `tests/core/test_acceptance_battery_regression.py`（快道 4 passed / 0.44 s）：直接读入库的两张 park6 底账 CSV，用 `lbm3d_acceptance.py` 同一个 `_evaluate` 重算判决——t783 电池钉成全 PASS（C3 +0.1334 K、C4 +0.6494 pp 到 1e-3），T879 电池钉住当前失败状态（温度列翻转 PASS、转化率列 +13.104 -> +5.094 pp 不翻转）。内核改动若挪动了读数，这条门会红；X 列哪天开始翻转，也会红并逼着改判据（R86）。同一提交记下 L23 焓形式的改动面：`TS` 矩边界 206 处（矩本体 88 必改、源项 51 必查、读温度 44 确认），审计 5.48。

- 3D 稠密 5 s 腿跑通，补齐审计 5.46 的 3D 一列：同一 5 s 窗口、同一 dx 下两格式给固相的总焓差 +0.8 %（99.570 / 98.802 J）、辐射差 -0.1 %，而未记账的界面输运通道 3D 高 16.4 %（30.716 / 26.392 J）；接触面积比 1.1942 x 单面积强度比 0.9746 = 1.164 与实测吻合，即格式差由气固接触面积承担。同一提交记下判「挂死」的口径：本机 3D 首步 JIT 886 s，判据是采样 CSV 有没有新行，不是进程是否活着（本轮六次误判都在 10-20 min 处 kill）。

- **标量输运不守恒焓（OI-14 机制，新增 L23）**：求解器扩散的是 S（温度），每格 `D = k/(cp*rhos)`，
  因此容量逐格变化时被搬运的是温度而不是焓 —— 闭合域、零源、零流动，`Σ cp*rhos*T` 也会漂。
  夹具新臂（`interface_leak_uniform_porous.py`，`--h-mult 0`、400 步、同一线性初值）：均匀容量
  `+9.887695e-06 J`（舍入级，控制组）、冷半域容量 1/10 **`−4.003341 J`**、镜像到热半域
  **`+4.003352 J`**（两臂和 1.1e-5 J）⇒ 符号只由低容量在哪一侧决定；容量比 2/5/10/20 对数饱和，
  步数 100/200/400 快速饱和。这解释了 park6 固相焓账 34–45 % 的未记账差额（消融腿 flow +45.72 %、
  noflow +45.37 %、norad +67.21 %）。门 `tests/scalar/test_scalar_capacity_step_energy.py`
  （slow，3 passed / 31.57 s）。**求解器本轮不改**：把守恒量换成 `cp*rhos*S` 会改所有标量算例的
  默认行为，需三格式同步 + 位级 A/B + 全门重跑，退役条件见 AGENTS L23。
- 新 `scripts/experiments/run_with_stack.py`：跑任何算例时每 90 s 打一次 faulthandler 栈，卡住的腿自己报出停在哪个 kernel（旧行为：腿停在 `t(LU)=0` 之后只能靠猜；新行为：栈直接点名 `export_checkpoint` 或 `step -> launch_kernel`）。3D 5 s 稠密腿第五次仍卡在首步之后，配置差异已排除，P2 维持监控口径（devlog e-2026-11-22-47）。
-- **界面通量的量级检验**：`solid_enthalpy_ledger.py` 增 `--flux K` 与 `--gas-side`。1.0 mm 上界面平均气固
  温差 × 接触面积 × `k/dx` 给出的估计是实测未记账量的 2.5–5.7 倍（ax 3705.83 J 对 1173.93 J、3D 3692.23 对
  1449.96），反解界面有效导热 0.036–0.087 W/(m·K) 且逐窗上升 ⇒ 未记账通道是真实界面传导、不是凭空造热，
  但**没有单一系数能替它**，必须在源项里记账；估计总量 3D/ax = 0.996 而实测比 1.235（面积比 1.194）⇒ 差在
  接触面数量（审计 §5.43）。旧行为：只有份额与面积归一；新行为：绝对量级也有界。
- **未记账界面通道的逐格式定量**：`solid_enthalpy_ledger.py` 新增 `--contact LABEL:fmt` 与 `per_area()`，
  把三笔总量除以气固接触面积（复用 `park6_interface_area.contact_area`）。1.0 mm、0–150 s：ax `dE` 2567.90 /
  `booked` 1393.97 / `gap` 1173.93 J（45.7 %），3D 2685.83 / 1235.86 / 1449.96 J（54.0 %）；**单位面积**
  `gap` 4.1798e+05 对 4.3231e+05 J/m²（+3.4 %），总量 +23.5 % ≈ 面积 +19.4 % × 单位面积 +3.4 %，而 `booked`
  单位面积 3D 低 25.7 % ⇒ 「3D 更热」的载体是这条不记账的界面通道（审计 §5.42）。旧行为：只有总量份额
  （§5.41），无法区分「格式差」与「面积差」；新行为：两者分开。退役条件：界面通量记账后此通道消失。
- **固相焓账第二路**：`scripts/experiments/solid_enthalpy_ledger.py` + 门
  `tests/core/test_solid_enthalpy_ledger.py`（5 passed / 0.46 s）。只读求解器自写的 `TS_dS`（仿射 S 每步）
  折算成焓，与帧差 `Σ cp_s·rhos·ΔT·V` 对账：ax 1.0 mm 0–5 s dE 98.802 J、源项只解释 67.417 J，缺口
  **31.8 %**（0.8 mm **24.5 %**）⇒ 与 §5.27 的预算同量级同号且随加密变小，机制是焓穿过气固界面跟着共享
  标量格子走（审计 §5.41）。旧行为：缺口只由重算闭式源项的一条账给出（§5.27/§5.36），可被质疑为口径
  artifact；新行为：两条独立账互证。退役条件：无（读数工具）。
- **逐面容量参考算子（P3 路线 B 的目标实现）**：`scripts/experiments/fv_solid_conduction_reference.py`
  与门 `tests/core/test_fv_solid_conduction_reference.py`（5 passed / 0.55 s）。逐面通量 `k_f·ΔT`、除以本格
  `C_i`：封闭域守恒 `Σ C·T` 到 **1.5e-16**、均匀介质二阶（误差比 3.96/4.00/4.01）、导热阶跃稳态通量连续
  （k₂/k₁=1/10/100 相对差 6.8e-13/2.0e-12/3.8e-12）。反读数：今天的温度算子在容量台阶上只漂 2.2e-7 ⇒
  OI-14 的 34–48 % 不能归给算子不守恒（审计 §5.40）。
- **容量梯度源项探针（P3 路线 A 的证伪）**：`scripts/experiments/capacity_gradient_source_probe.py`
  与门 `tests/core/test_capacity_gradient_source_is_singular.py`（4 passed / 0.84 s）。量 2026-11-22 预注册的
  `S_corr = D·∇lnC·∇T`：在 park6 壳层上 `|S_corr|` 的 p99/p50 ≈ 1e16（p50 2.0e-12、p99 5.3e+04 每步），
  能量积分 1e10 W 对同批腿实测输运通道 10.910 J/s。该项按构造 `~ D·lnκ·ΔT/dx` ⇒ 网格越细越大，不是
  可细化的闭合项。审计 §5.39、README §8.135、OI-14 修法行随之改写。
 **容量台阶夹具补「park6 排列」两臂，帧差把容量变化与温度升幅分开记账**：`scripts/experiments/interface_leak_uniform_porous.py` 新增 `prop_area`（换热面积 ∝ solid，与 park6 的 `TS_exchangeSurface = 1e5 × occupancy` 同构）、`derived`（D = k/(rhos_ref·cp)）与 `--h-mult` / `--steps` / `--skin-solid`，并在夹具写完 `solid/rhos` 后重播 `_seed_rhos_ref()`（原先 derived 臂读到 `init_simulation()` 的默认密度）。读数：面积均匀的 1e6 倍容量台阶 `dE/booked = 2783`，面积 ∝ solid 的同一台阶只有 0.9497（恒定 D）/ 0.9514（derived）；把容量比降到 10、交换强度乘 100 后为 0.9896–1.0459（随步数累积）。`scripts/experiments/park6_channel_budget.py` 新增 `dbook` / `transport_dt` / `share_dt` / `resid` 与 `--windows` 的两份额列。门 `tests/scalar/test_scalar_capacity_gradient_leak.py` 4 passed / 25.84 s（slow）、`tests/core/test_park6_channel_budget.py` 17 passed / 0.55 s。退役条件：无（探针与账簿长期保留）。
- **879 K 验收电池跑满：温度列通过、转化率列不过**（`lbm3d_acceptance.py finalize --battery t879`，表 `tests/docs/experiments/park6_3d_2026-11-01/lbm3d_acceptance_legs_T879.csv`，报表 `acceptance_report_T879.md`）。旧行为：高温复核电池只跑到三条腿（0.66 mm 缺）。新行为：四条腿在 t = 150 s 对齐（接缝全 clean）——ax 1.0 mm `TS_center` 503.270 / `TF_surface` 656.043 / X 40.031 %；3D 1.0 512.095 / 844.740 / 53.135；3D 0.8 503.649 / 793.811 / 48.244；3D 0.66 497.717 / 716.859 / 45.125。判决 rc=1：C1/C2 `TS_center` PASS（+8.824 → −5.554 K，零点 0.791 mm）、C3 PASS（+0.379 K = 19 % 容差）、**C1/C2 X FAIL**（+13.104 → +5.094 pp 同号、括号内无零点）、**C4 FAIL**（+8.213 pp = 548 %）。`TF_surface` 在 879 K 上不可判（1 mm 3D 844.7 K 越过 783 K 进气温度，0.66 mm 掉 71.8 K ≈ −211 K/mm）⇒ L18 在高温端更极端。理由：§5.1 预注册的高温复核只有跑满才算数。退役条件：X 列在可及括号内翻号（需要 dx ≤ 0.4 mm 的 3D 腿，本机不可达）。
- **OI-14 的机制定位：标量算子守恒温度、不守恒焓**（新探针 `scripts/experiments/interface_leak_uniform_porous.py`，新门 `tests/scalar/test_scalar_capacity_gradient_leak.py` 2 腿 / 13.66 s）。旧行为：park6 的固相焓升比求解器自己写的源项多 34–44 %，只知道「按离散接触面积记账」（§5.28/§5.32），说不出为什么。新行为：均匀多孔夹具 20 步 `dE/booked = 0.9566`（容量乘孔隙 0.9534）——算子在均匀容量介质里守恒；把一半域写成 `solid = 1e-6`（交换门 `solid > 0` 仍开、容量小 6 个数量级）后 `dE = +10.565 J` 对 booked `+3.80e-03 J`，**比 2783、99.96 % 未记账**。机制：标量求解器解仿射 `S`（温度），扩散系数按 1/rhos 放大 ⇒ 容量台阶上的温度梯度通量不受源项送达能量约束。park6 1.0 mm / t = 25 s 普查：`solid ≤ 0.05` 的 768 格只持 0.26 % 容量、比主体（370.51 K）高 84 K。理由：把「谁的问题」从格式对标里拆出来，落到一条可复算的算子性质上。退役条件：输运改成按焓加权，或交换门加固体分数地板（任一都会让台阶臂从 2783 掉到接近 1，届时重读 OI-14）。
- **接触面积比在 0.2 mm 上仍 1.17：C5/C6 的同网格残差是离散几何项，不是格式分歧**（新探针 `scripts/experiments/park6_contact_area_ladder.py`，新门 `tests/core/test_park6_contact_area_ladder.py` 快 3 腿 / 慢 2 腿）。旧行为：`C5/C6`（同 dx 0.8 mm）FAIL 只能把载体收窄到「气固界面输运通道」，说不出这一项会不会随加密消失，所以验收口径一直悬着。新行为：用加载器同一份解析占用（`src/LBM/GEO/_volume_fraction.py`）在任意 dx 上重建 solid 场并数同一套 gate↔gas 面（`--fast` 只判「可证全满 / 可证全空 / 切格」，与精确盒-球积分逐位相同），得到 `A_3D/A_ax` = 1.188 / 1.195 / 1.156 / 1.168 / 1.162 / 1.174 / 1.167（dx = 1.0 / 0.8 / 0.66 / 0.5 / 0.3 / 0.25 / 0.2 mm），**无下行趋势**；两侧绝对值到 0.2 mm 仍是 `A/A_sph` = 1.527 / 1.309。1.0 mm 实测 `transport` 比 1.1633 逐位 = 面积比 1.1942 × 单位面积比 0.9741 ⇒ 同网格判据恒夹 ~17 % 几何项，`C5/C6` 改为**诊断项**，验收仍按 `C1–C4` 的跨网格括号；泄漏本体（占固相焓升 34–44 %）登记为 `OI-14`。理由：把「同网格差」与「两格式是否求同一个连续问题」分开，避免用一个几何量去判求解器。退役条件：两侧界面泄漏份额都降到 <5 %，或该通道被显式面通量记账。
- acceptance: `park6_channel_budget.py --per-area` 将输运通道除以气固接触面积，并把 P2 预注册改成协议无关的两条（`R(0.8)/R(1.0)=1.0044` 与同窗 per-area 漂移 ≤15 %）。旧行为：1.21 点值来自 0–25 s 窗而 P2 采用 5 s 稠密腿。退役条件：P2 实测入档。
- acceptance: P2 的数值预注册（1.21 ± 0.02）：接触面积比 1.1994 × 每单位面积强度比 1.0103，两条路径互证；否证条件三条写在审计 5.31。退役条件：0.8 mm 稠密腿落盘后实测比值已入文档。

- **输运通道按深度拆开（`park6_channel_budget.py --bands`）**：逐格、1 mm 径向箱、全帧梯形，箱和与 `--dense` 逐位相等（3D 2461.337 / 1384.426 / 1076.912 J；ax 2457.506 / 1531.738 / 925.768 J）。1.0 mm 对上内区 0–11 mm 的每 cm³ 输运 3D 只高 2–7 %，151 J 的输运差里内区只占 23 J（+1.6 %），128 J（85 %）在最外三箱（那三箱建模热 ax 1413.0 对 3D 1267.5 J，即 §5.19.1 的壳层 ±15 % 几何调制）；焓升分布整体内移一格而总焓差 0.16 %。⇒ C5/C6 的候选载体再削掉「3D 内区泄漏更强」这一条，剩 P2。门 `tests/core/test_park6_channel_budget.py` 加三条腿（箱和还原、两种存储序的格心距、未知格式 exit 2），现 11 passed / 0.51 s。审计 §5.30、README §8.125。退役条件：无（探针与账簿）。

- **界面接触面积比在 0.8 mm 上照样成立（P1 PASS）**：`park6_interface_area.py` 量出 `A(3D,0.8)/A(ax,0.8) = 1.1994`（预注册 1.194 ± 0.03；按 `A/V` 读 1.2013），两侧加密各收约 2.4 % 面积（3D ×0.9777、ax ×0.9736）⇒ 同 dx 下 3D 多出来的 19–20 % 气固接触面积是**离散差**，不会因两边同时加密而消失，与 §5.27 的输运通道份额差同向。ax 网格阶梯是非单调的（0.9 > 1.0 > 0.8，±3 % 体素相位），量级不足以解释 0.9 mm 的焓凸起。门 `tests/core/test_park6_interface_area.py` 加两条腿（ax 阶梯 `A/V` 比 + 非单调序；P1 比值），现 9 passed / 0.66 s，缺 `runs/` 时 skip。审计 §5.28.4、README §8.124。退役条件：无（P1 是几何事实）。

- **验收：把界面输运速率拆成「接触面积 × 单位面积速率」——格式差在面积，网格响应在泄漏强度**（`park6_interface_area.py`）。ax 三条腿（t=0，`V_solid` 逐位相同）的接触面积 2.8086e-03 / **2.8908e-03** / 2.7344e-03 m²——**面积本身也在 0.9 mm 取局部最大**，与输运速率的 10.910 / 12.224 / 7.825 J/s 同向，坐实「凸起是球壳在该网格上的阶梯化」；但两者不成比例（0.9 mm 面积 +2.9 % 对输运 +12.0 %，0.8 mm −2.6 % 对 −28.2 %），拆开后单位面积速率 3884 / 4229（+8.9 %）/ 2862（−26 %）J/(s·m²)。同一 dx（1.0 mm）比格式：3D 3924 对 ax 3884，**差 1.0 %** ⇒ 同一网格上两格式的单位面积输运速率一样，格式差几乎全由离散出来的接触面积（1.1942×）承担。退役条件：3D 支持轴对称/周期扇区，两格式的界面离散与面积计数一致。

- **验收：0.9 mm 的凸起归到界面输运通道，显式源项三网格一致到 0.23 %**（`park6_channel_budget.py --windows/--dense`）。旧行为：审计 5.24 只把凸起定在「化学点火之前、整颗颗粒一起平移」，机制留着三个候选（球面体素化相位、径向闭包子步未武装、轴行极点）。新行为：三条 ax 腿（1.0/0.9/0.8 mm）0–25 s 窗口的显式源项（体积换热 + 辐射，即求解器写进 `TS_dS` 的部分）是 11.719 / 11.697 / 11.724 J/s（相对离散 0.23 %），输运通道 10.910 / **12.224** / 7.825 J/s（非单调，0.9 mm 是局部最大）；输运速率差 × 25 s 预测存能差 +32.85 / −77.13 J，实测 **+32.326 / −77.008 J**（1.6 % / 0.2 %）⇒ 三个候选机制都不需要，凸起是球壳在 0.9 mm 上阶梯化的方式。退役条件：界面输运通道被并入显式源项，或 0.9 mm 网格上不再复现该局部最大。

- **验收：气固界面接触面积可量，同 dx 下 3D 比 ax 多 19.4 %**（`scripts/experiments/park6_interface_area.py`，新门 `tests/core/test_park6_interface_area.py` 7 腿）。数 gate 格（`0 < solid < 1`）与纯气格相邻的面，按格式各自的离散几何给面积：同 dx = 1.0 mm、`V_solid` 逐位相同（5.1481e-06 m³）、`Σ exchangeSurface·V` 逐位相同（8.580247e-01）的两条腿上，ax 接触面积 2.8086e-03 m²、3D **3.3540e-03 m² = 1.1942×**；而 ax 加密 1.0→0.8 mm 只降 2.6 %，同期其输运通道降 35 %（审计 5.27）⇒ 面积解释**格式差**（同 dx 下 3D 输运速率比 1.206 对面积比 1.194，差 1 %），不解释**网格响应**。旧行为：C5/C6 的「3D 多送输运热」只能说「气体更热」；新行为：几何载面被量出来并预注册 P1/P2（3D 稠密腿出读数后判）。退役条件：3D 支持轴对称/周期扇区，两格式的界面离散一致。

- **验收：固相入热的输运通道逐窗可量**（`park6_channel_budget.py --windows`）。求解器写进 `TS_dS` 的只是
  体积换热 + 辐射；同 dx 1.0 mm 累计 0–150 s，`dE` 两格式差 0.16 % 而 `Q_ex` 份额 13.0 %（ax）对 9.2 %（3D）、
  输运残差 37.7 % 对 43.8 %；ax 加密 1.0→0.8 mm 时换热项只降 2.4 %、输运项降 35 %。退役条件：该通道被并入
  显式界面源项，或 C5/C6 的残差被归到别的载体。

- **验收：3D/ax 同帧距的 5 s 入热腿**（`configs/park6_3d_2026-11-01/parity/T783_park6_3d_probe5s_ckpt1p0.yaml`、`configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe5s_ckpt1p0.yaml`）。ax 1 s 帧距把 0.1 s 账簿的 `dE` 逐位复现（98.802 J），所以 3D 孪生腿用 1 s 帧距即可与 ax 逐行对读；用途是把审计 5.26 的 34 % 输运份额在两格式上量出来。退役条件：34 % 那块被定位或消除。
- **0.9 mm 的凸起不在辐射侧；顺带发现 park6 的入热账簿比守恒账小三个量级（2026-11-22）**：
  旧行为——`park6_channel_budget.py` 把 0–25 s 的体积换热算成 `Q_ex = 0.12 J`、辐射 `Q_rad = 241.63 J`，
  残差 356.31 J 被记成「未建模」；审计 §5.9 据此写下「`Q_ex` 仅 0.02 % ⇒ 换热通道不是载体」。
  新行为——三条 ax 腿关辐射重跑（`..._norad.yaml` 家族）后，t = 25 s 的守恒账是 318.800 / 355.831 /
  243.399 J（1.0 / 0.9 / 0.8 mm），辐射贡献 246.938 / 242.233 / 245.331 J 与账本的 `Q_rad` 吻合 0.7 %；
  非辐射通道占 0.9 mm 入热的 59.5 %，而账本只给它 0.12 J ⇒ **残差 356.31 J 就是那条非辐射入热**，
  §5.9 的「0.02 %」作废，份额表在账本对齐前不得引用。同时 0.9 mm 的凸起关辐射后更大（+37.032 J =
  +11.6 % 对 1.0 mm、+112.432 J 对 0.8 mm）⇒ 辐射不是载体、还略微抵消凸起。同网格 1.0 mm、t = 25 s
  3D 存 613.862 J 对 ax 565.738 J（+8.5 %，`C_tot` 两侧逐位相同）⇒ C5/C6 的 +16.6 K 也生在化学前的入热。
  工具：`scripts/experiments/park6_mesh_energy.py` 支持任意腿（`--leg LABEL=DIR:DX`），门
  `tests/core/test_park6_mesh_energy.py` 7 腿 / 0.36 s 钉住两个反向与地板。
  理由：把「同网格残差落在参考不确定度里」继续压到「化学前的气→固入热」这一条通道，并暴露账本口径错误。
  退役条件：账本的 `Q_ex` 与「开−关辐射」的差对齐到 1 % 内，且拆开体积换热与 TS 导热两路。
- **ax 0.9 mm 的网格凸起是入热而非化学：t=25 s 就已反向，且整颗颗粒一起平移（2026-11-22）**：
  旧行为——审计 §5.22 只记录了 ax 的 dx 响应非单调（0.8 / 0.9 / 1.0 mm），没有说凸起是什么；
  §5.23 只能声明「单网格判决落在参考自身不确定度内」，说不出不确定度的来源。
  新行为——新增 `scripts/experiments/park6_mesh_energy.py`（同 ledger 代数算 `E`、`C_tot`、`V_solid`、
  `Ts_bar`）与门 `tests/core/test_park6_mesh_energy.py`（6 腿 / 0.49 s，钉反向与地板）。实测 t = 25 s：
  `E` = 565.738 / **598.064** / 488.730 J（1.0 / 0.9 / 0.8 mm），而 `C_tot` 三点逐位相同（相对离散 9.6e-8）、
  `V_solid` 完全相同 ⇒ 凸起生在入热侧、化学点火（60–70 s）之前（0.9 比 1.0 多吸 5.7 %、比 0.8 多 22.4 %）。
  t = 150 s：`E` 在 1.0 与 0.9 之间打平（相对差 4.7e-5），但 0.9 的 `C_tot` 低 2.1 %（转化 6.93 % 对 4.57 %）
  ⇒ `Ts_bar` 仍高 5.7 K；0.8 mm 两头都输。空间上是整颗颗粒一起平移：0.9 对 0.8 逐深度 `dTs`
  +21.59…+27.51 K、`dTg` +18.68…+27.58 K、`gap` ≤1.5 K；0.9 对 1.0 `dTs` −3.0…−6.9 K。
  理由：把「同网格判决落在参考自身不确定度里」这句话换成可复算的量（入热 ±5～20 %、容量 ±2 %）。
  退役条件：ax 的 `E(25 s)` 在 0.8–1.0 mm 之间变单调（或定位到具体闭包并修好）。

- **3D 圆管腿的流通截面实测是圆，配置与 STL 入库可逐字节再生（2026-11-22）**：
  旧行为——L19 判否的主力腿（3D 圆管 vs ax 圆柱）的配置与 STL 都在 gitignore 的 `configs/_tube/` 里，复现不了；
  「3D 圆管腿真的是圆管」也只是从孔径读数 26.565 mm 推断的。
  新行为——入库 `configs/park6_3d_2026-11-01/parity/T783_park6_3d_tube30.yaml` / `..._tube150.yaml` 与
  `data/stl/tube_r27p2_l300.stl`（`make_tube_stl.py --r-in 0.0272 --r-out 0.038 --length 0.3` 逐字节再生，411,734 B）。
  门 `tests/core/test_tube_leg_geometry.py`（4 腿 / 0.35 s）钉住再生、r_in 27.2 mm > 半宽 26.5 mm、截面 2217 气格
  （等效半径 26.57 mm）、两条配置只差 endTime/标签/输出节奏；变异 STL 尾行或 endTime 均变红。
  实测：气格最大到轴心 26.5 mm、r>26.5 的格子 0 个、角部气格 0 个；与 ax NR27（壁面 r = 27.0 mm、2290 mm²）
  面积差 **3.2 %**（方盒 22.7 %）。同几何 150 s：`TS_center` 452.423 / 463.024（**+10.60 K**）、
  `TF_surface` 622.881 / 635.513（+12.63 K）、`X` 4.572 / 9.108 %（+4.54 pp）；按面积敏感度折算剩余 3.2 % 后约 +11.1 K。
  理由：把几何这一端真正对齐后，C5/C6 的同网格残差只能是格式/离散差，L19 被正面否掉。
  退役条件：同几何、同网格、同面积差 ≤1 % 复跑后球心差落进 2.0 K。

- **关反应 A/B：ax 的网格敏感度是输运的，不是化学反馈（2026-11-22）**：
  旧行为——ax 的 1.0 → 0.8 mm 冷却（`TS_center` −17.3 K）比 3D（−9.3 K）大约 1.9 倍，这条敏感度里是否含化学反馈没有实测；
  两条已入库的 nochem 配置又沿用化学腿的输出路径（`vtk`/`ckpt`/`snap`），一跑就会覆盖 `runs/_axprobe/T783_ax150_eqdepth*/` 的帧。
  新行为——两条 nochem 配置的 `vtk`/`ckpt`/`snap` 改到 `runs/_axprobe_nochem/<name>/`（与 `output_dir` 父目录对齐，两条 `--check-config` PASSED），
  CPU 单线程各跑满 150 s：1.0 mm 化学 452.423 / 关反应 452.679、0.8 mm 435.086 / 435.146 K，`X` 4.5716 / 0 / 1.5562 / 0 %.
  网格敏感度球心 **−17.337（化学）对 −17.533 K（关反应）**、`TS_surface` −16.631 对 −21.182、`TF_surface` −7.122 对 −15.493 K
  ⇒ 关掉化学敏感度不消失、表面还变大；同一网格开/关化学只动球心 −0.256 K（1.0 mm）/ −0.060 K（0.8 mm），但动表面 −7.198 / −2.647（固相）、−14.973 / −6.602 K（气相）。
  理由：把「化学反馈」这一端钉死后，C5/C6 残差与网格敏感度只能是输运/离散化，速率律与反应热路由（B4/B6）不参与。
  退役条件：C5/C6 的同网格球心差落进 2.0 K。
- **域尺寸不是 3D/ax 格式差的载体：面积匹配后差反而从 +9.5 涨到 +12.9 K（2026-11-22）**：
  旧行为——3D 方盒横截面 2809 mm² 对 ax 圆柱 2290 mm²（比 1.227），同入流速度下 3D 每小时多带 23 % 的焓，
  「3D 更热」无法排除「只是域更大、围限更弱」。
  新行为——新配置 `configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_nr30.yaml`
  （只改 `spaceControl.geometry[0]` 0.0265 → 0.0300、name、输出路径；`--check-config` PASSED）把 ax 横截面补到
  2827 mm²（与方盒差 0.6 %），150 s 跑满：`TS_center` **452.423 → 448.957 K**、`X` 4.5716 → 3.8545 %，
  即 3D−ax 的球心差 **+9.476 → +12.943 K**、`X` 差 +4.120 → +4.837 pp ⇒ 域尺寸/围限被否，方向相反。
  同一格式的域尺寸效应是整颗颗粒一起平移（逐深度 −3.38…−3.76 K，`gap = Ts − Tg` 逐深度差 ≤0.03 K）；
  顺带定位的残留落点：12–13 mm 箱 `gap` ax +0.45 K 对 3D +4.51 K，而 0–11 mm 两侧都在 −1.27…−1.43（差 ≤0.1 K）。
  理由：把「域大小」这一端钉死后，同网格残差只能是壳层近表面那一层的交换面积/占用率或固相导热。
  退役条件：两侧同面积、同来流、同网格复跑后球心差落进 2.0 K。
- **轴向焓通量：化学之前单位面积一致，壁距差是柱内径向再分配（2026-11-22）**：
  旧行为——§5.17 的 +17 K 壁距差无法区分「3D 多进了热」与「同一份热换了半径」；且两类探针读数都不可靠：
  ax 的 ckpt 存 `v = (u_r, u_z, 0)`（`src/LBM/LBM_ax/_slbm.py:152`），按 index 2 读轴向速度整列为 0；
  `half = 0.5·dx` 的平面窗口会漏掉两个邻层（`0.0495 − 0.05 = 5.000000000000004e-4 > 5e-4`），通量恒 0。
  新行为——新探针 `scripts/experiments/park6_gas_column_flux.py`：轴向分量按格式取（3D index 2 / ax index 1），
  平面按 `k = round(z/dx − 0.5)` 取最近层并打印实际用的层；门 `tests/core/test_park6_gas_column_flux.py`
  （6 腿 / 0.36 s，变异「ax 轴向改回 index 2」即红）。1.0 mm 对：t = 25 s `Phi(0.050/0.150/0.250)` 比
  **1.288 / 1.325 / 1.284**，除以截面比（方盒 2809 mm² vs 圆柱 2206 mm² = 1.273）后 **1.012 / 1.041 / 1.009**；
  环隙气温 14–17 / 17–20 / 20–25 mm 两侧差 ≤2 K（749.1 / 748.7；761.2 / 760.1；773.3 / 771.3）⇒ 单位面积通量一致、
  径向摆放不同（3D 堆颗粒侧、ax 堆壁侧），与颗粒侧径向梯度 ax 12.35 对 3D 10.14 K/mm（1.22×）同向。
  产物 `tests/docs/experiments/park6_3d_2026-11-01/gas_column_flux_1p00mm.md`。
  理由：把「总量」这一端钉死后，格式差的载体只剩「同一份热怎么在壁与颗粒之间摊开」。
  退役条件：两侧颗粒表面法向热流 `k_g ∂T/∂n` 积分到同一数量级。
  更正：本节上方两条 `### Added` 的温差（+17.07 / +14.53 / +8.77 / +15.46 K 等）是探针 1800 K 标尺下的旧值，
  按 `normalize.Trange = [250, 2300]` 应乘 1.139（见 `### Fixed` 的温度标尺条目）。

- **`park6_channel_budget.py --sources` 重复 flag 不再静默丢腿**：旧行为 —— `--sources` 是普通
  `store` + `default=None`，命令行给两个 `--sources` 时第二个**覆盖**第一个，两腿表变成一腿表
  （879 K 第一次跑只印出 `3d879`，读数看着完整其实缺一条腿）；与 `--dense` 此前的缺陷同族。
  新行为 —— argparse 动作改成 append + 循环逐腿记账，任一腿无行则 exit 2；help 注明 repeatable。
  理由：探针的重复 flag 若静默取最后一个，被丢的那条腿在表里不留痕迹，只能靠人记得命令行。
  门 `test_sources_books_every_leg_the_cli_names`（两腿各两帧 => `rest(rxn+)` 出现 4 次，旧行为
  只能 2 次）。退役条件：无。
- **`TS_dS` 的第三个写入者：反应热被读成「辐射缺口」（审计 5.58）**：`src/LBM/LBM_ax/_chemical.py:470`
  的 `_route_reaction_heat` 也写 `TS_dS`（`dT = -dH_solid/(cp_s*rhos*TS_v_scale)`），所以
  `TS_dS = 体积换热 + 辐射 + 反应热`。旧行为：`park6_channel_budget.py --sources` 把 `rest`（= dS - 换热 -
  辐射）印成未记账项，879 K 上被读成「辐射少记 12.8 %」（累计 1618.08 J 对闭合式 1854.3 J）；
  新行为：列名改为 `rest(rxn+)`，docstring 写明三通道，`--windows` 的 `transport` 列同步标注为「反应热 +
  界面输运」。逐格拟合给出 alpha=0.74982 / beta=0.74836（879 K）而逐格比值 p50=1.05（坏格全是低 solid 带状
  表面格）=> 系数没错，缺的是第三通道。`gap = dE - booked` 不受影响（booked 本来就含反应热）。
  退役条件：无。
- **固相熵账探针的容量漏洞（审计 5.57）**：`solid_enthalpy_ledger.py` 的 `dE` 原写 `Σ c_s(a)·ΔT·V`，
  把热解掉的容量记成被加热——879 K（转化 40–53 %）上 `dE` 偏高 65 %（ax）/ 111 %（3D）。改为状态口径
  `Σ c_s(b)(T_b−305)V − Σ c_s(a)(T_a−305)V`，并单列 `d_kin`/`d_cap`（`dE = d_kin + d_cap`）。修后与
  `park6_channel_budget.py --dense` 逐腿吻合 <0.1 %。783 K 未记账份额改为 43.3 / 49.8 %（旧 45.7 / 54.0），
  §5.54 的 `dE` 比 1.046 → 1.002（判词不变）。同 commit 让 `--dense` 可重复（原来第二个静默覆盖第一个）。
  退役条件：无（口径错误已删除）。
- **模块开关缺键时不再是 `None`（3D / ax）**：`module.radiation`、`module.chemistry`、
  `module.porous_media` 缺省时，`LBM3DSolver` 与 `LBM_ax` 过去把入口的 `None` 直接存进
  `self.radiation / chemistry / poro / temperature`，于是 `ti.static(None)` 在编译期抛
  `TaichiTypeError: Invalid constant scalar data type: <class 'NoneType'>`，错误行指向内核里第一条用到它的
  语句（12³ 冒烟实测指向 `src/LBM/LBM3D/_evolution.py:1945` 的辐射门），与真正缺的键毫无关系。
  旧行为：只开 `module.temperature` 不开 `module.porous_media` 的算例（纯流体加热通道，合法用法）以不可读
  的类型错误死掉；新行为：三格式（2D 本来正确、3D 与 ax 修齐）在构造期落成 `bool`，默认语义不变（缺键 = 关），
  同一冒烟 20 步跑到 `tmax 399.99999 K`（六面 `fixedValue: 400`、无固相，应得）。
  门 `tests/core/test_module_flags_are_bool.py`（快道 5 腿 AST + 慢道 1 腿真编译）。退役条件：无。
- `thermalPropertiesSolid.diffusivityDensity` 与 `capacityReference` 不再是 ax 专属：2D/3D 的
  `DERIVED` 固相导热与 `capacityReference` 分支本来就在共享核里，加载器却以「2D/3D have no
  rhos_ref」拒收（这句话在字段落地后就不成立了）。旧行为：2D/3D 传键即 `ValueError`；新行为：
  三格式都接受，`diffusivityDensity: instantaneous` 的分母取 `rhos(t)`、`reference` 仍取冻结
  `rhos_ref`（默认，逐位不变），`instantaneous` 在无 `rhos` 场的算例上响亮报错。门
  `tests/core/test_solid_diffusivity_density_book.py`（6 passed，含两条真编译腿；`ti.static`
  两支必须各自写全值）。退役条件：无。
- **壁距气相剖面：格式差在壁上为零、向颗粒侧单调长到 +17 K（化学之前）（2026-11-22）**：
  旧行为——格式差只能按「到球心距离」分箱看，无法回答「是不是壁边界条件不同」；壁温口径只能从 CSV 表面温度间接推。
  新行为——新探针 `scripts/experiments/park6_wall_gas_profile.py` 只取气格（`solid < 0.05`），按到**最近壁**的
  距离分箱（3D 取四面侧壁最近者；ax 取 `r = NR·dx` 的外壁面 per R29），轴向只取 35–65 % 段（流动面不是壁），
  体积加权（3D `dx^3`、ax 环体积 per R23）；门 `tests/core/test_park6_wall_gas_profile.py`（5 腿 / 0.3 s：
  四面壁对称与 band 计数、ax 壁在 `NR·dx`、环体积比、缺箱留洞、`load` 只留气格）。1.0 mm 对、`X_ax = 0` 的 t = 25 s：
  0–1 mm 两侧都是 **783.00 K（差 −0.00）**、1–2 +1.81、5–6 +6.43、9–10 +11.09、13–14 **+17.07 K**；t = 150 s 同列
  +1.26 … +9.90 K。首格梯度 ax 4.96 对 3D 3.16 K/mm（1.57×），整条 14 mm 气柱 ax 掉 92.0 K、3D 掉 75.0 K（1.23×）。
  ⇒ 壁 BC 两侧一致，种子是**气柱的换热能力**；产物 `tests/docs/experiments/park6_3d_2026-11-01/wall_gas_profile_1p00mm.md`。
  理由：把「壁上相同」这一端钉住后，剩下能查的只有气柱内部的输运与导热，不再重复排除壁 BC。
  退役条件：补到 0.8 mm 同网格的壁距剖面并复现同一形状。
- **格式差在化学点火之前就存在，且生在壳层：撤回「点火放大亚 K 级种子」（2026-11-22）**：
  旧行为——审计 §5.14 把同网格残差（0.8 mm `TS_center` +17.471 K、`X` +3.665 pp）归成「点火把亚 K 级离散种子放大」，
  于是所有候选通道被逐条排除后，结论停在「种子太小、无法再拆」。
  新行为——新探针 `scripts/experiments/park6_shell_gap_timeseries.py` 对两侧同一批 ckpt 帧按到球心距离分箱、
  箱内按体积加权（3D `dx^3`、ax 环体积 `2*pi*r*dx*dz` per R23），逐帧打印 `dT = 3D - ax`；门
  `tests/core/test_shell_gap_timeseries.py`（6 腿 / 0.4 s，变异「去掉体积权重」即红）。1.0 mm 对在 `X = 0` 的 t = 25 s 已有
  `dTs`：0-1 mm **-0.05**、5-6 -0.49、9-10 +0.50、11-12 **+6.23**、12-13 **+14.53** K，同帧 12-13 mm `dTg` +10.16 K，
  气固两列逐箱逐帧相差 <= 0.5 K；峰值在 75-100 s（+19.74 / +18.91），150 s 回落到 +14.83 K（不单调）。
  ⇒ 差值不是亚 K 种子被放大：开头就是一次径向再分配（壳层更热、内圈更冷），载体在**多孔壳层的气相**。
  同一批帧还打了控制腿（固相内体积加权 `|v|`）：两侧在 25 / 50 s 是 0.979 / 0.998（`X = 0`），
  125 / 150 s 才长到 1.589 / 1.729 ⇒ 1.7× 的穿流差是「转化更多」的后果，「穿流更快灌热壳层」被否。
  环隙气相（`solid < 0.05`，13–28 mm 环体积加权）给出更靠前的位置：t = 25 s 的 `dTg` = 13–14 mm +8.77 K、
  20–21 −0.24 K、25–26 −3.98 K（50 s 13–14 +12.71，150 s 13–14 +9.93 / 25–26 −2.29）⇒ 3D 把热焓堆在
  颗粒侧、ax 堆在壁侧，形状在化学之前就存在 ⇒ 种子在壁—颗粒整条气柱，不在颗粒内部。
  理由：归因决定下一步查哪一侧；「点火放大」会把工作导向化学，而读数是 `X = 0` 时已存在。
  退役条件：在 0.8 mm 上补到早期帧并复现同一「内圈负、壳层正」形状后，本条并入同网格差的正式归因。
- **ax 0.66 mm 的第一现场是轴行速度，不是标量闭包也不是入流；ax 网格下限 0.8 mm 的理由更正**（2026-11-22）：
  旧行为——审计 §5.12.1 把 ax 0.66 mm 的 NaN 现场记成 `[NANCHECK step=5200] TS: NaN/Inf at (0,208)`，
  据此判「显式径向闭包/界面耦合的稳定性上限」，把触发点放在标量闭包上。
  新行为——三条 3 s 腿（只改 `name` / `endTime: 3.0` / `output_dir` / 采样 interval，第三条另把 `down`/`up` 的
  flow 改 `wall`）把现场拉开：dx 0.80 mm 跑完 1,200 步 **0 条 NANCHECK**（`vmax 0.06075`）；dx 0.66 mm 第一条是
  `step=200` `V: NaN/Inf at (0,0) comp=0`、同段 `TF (0,1)`、`TS (0,208)` 要到 step 400；关掉入流后崩溃点同格同分量，
  只是时钟推到 `step=600`（step 700 打出 `RHO: range [0.000, 49687800.000]`）。`check_python` 每 100 步按
  RHO → V → TF → TS 打印（`src/LBM/LBM_ax/_io.py:3386-3442`）⇒ 标量 NaN 是下游；150 s 长腿日志
  `_tmp_ax066.log` 的 467 条 NANCHECK 第一行与 3 s 腿逐字相同。
  ⇒ 触发点是 0 号径向行（`r = dx/2`）与 `z = 0` 面的交线格，即**轴行自己的闭包**；来流只加速。`TS` 的 `d_lu`
  缺口（`capacity_model = MIXTURE` ⇒ 宿主算不出 `d_lu` ⇒ `m` 恒 1）登记为并存的第二缺口、不是触发点。
  理由：下限结论不变，但归因错了会把人送去修 `d_lu`（错误方向）；要下移下限得做轴行极点处理。
  退役条件：轴行闭包加极点处理后 0.66 mm 在 DT 0.0025 下稳定，且与 0.8 mm 同族（`TS_center` 落在 1.0→0.8 的单调序列上）。
- **固相导热算子：轴向两格式都回到配置值，径向不可跨格式判；park6 同网格残差的候选清单关闭**（2026-11-22）：
  旧行为——候选清单里只剩「固相导热算子软硬」（§5.10 只量了气相算子），而 equalx 显示 3D 球心比 ax 冷 19–25 K、
  球心只靠固相导热取热，这条一直无法排除。
  新行为——新探针 `scripts/experiments/solid_conduction_deff.py`（`solid = 1`、`rhos = 0` 关掉换热、无化学/流动/辐射）
  量得平坦场沿 z 的 `D_eff/D_lu`：3D **0.999808**、ax **1.000558**，互差 0.075 %；环带（径向）3D 0.6183 / ax 0.5633，
  但两侧质心漂移方向相反（+3.75 / −1.45 格）⇒ 「平均半径」不是同一几何量，这一行不能当格式差。
  ⇒ 轴向算子无口径差；径向 9.7 % 即便当真符号也反（ax 更慢 ⇒ ax 球心应更冷）。
  理由：C5/C6（同网格 +17.471 K / +3.665 pp）的归因必须能落到一个可修的口径上，逐条排除到「点火放大亚 K 级离散种子」才算收口。
  门 `tests/scalar/test_solid_conduction_operator.py`（快道 6 腿 / 0.29 s + 慢道 1 腿）。
  退役条件：3D 支持轴对称/周期扇区后，径向算子可在同几何下直接量，环带行的「不可比」说明随之作废。
- **转化深度剖面：两格式烧在同一层壳，「3D 更表层集中」被判否；新增 `park6_reaction_depth.py`**（2026-11-22）：
  旧行为——同位转化率表（下面 `equalx` 那条）把「同一份全局转化率被摊在不同径向分布上、3D 更表层集中」当机制留下，只是推断。
  新行为——新探针取包围目标转化率的**帧区间**（不是单帧），把该窗口消耗的木质按到球心距离分箱、体积加权
  （ax 用环体积 `2πr·dx²`，R23），输出份额、局部燃尽率、`burn/pp`、平均反应半径。实测（dx = 1.0 mm 两侧同网格，
  t = 100–125 s 帧）：两腿都只在 10–14 mm 薄壳里烧（0–8 mm 恒 0），**平均反应半径 ax 11.963 mm / 3D 12.004 mm
  （差 +0.041 mm）**；归一化后活跃箱差 −13.5 %…+5.4 %（12–14 mm 3D 略高 +5 %、9–12 mm 略低 −8…−14 %）。
  ⇒ 「3D 反应更表层集中」被否，equalx 的「球心冷 / 表面热」只能归到温度场的径向梯度差，与反应位置无关；
  C5/C6 的载体收窄到「气相/固相温度场的径向剖面」。方法要点：两腿窗口的转化率宽度必然不同（3D 2.38 pp、ax 1.10 pp），
  绝对燃尽率之比 2.16 恰好等于窗口宽度比 ⇒ 只能比 `burn/pp`。理由：否证一个已写进审计/README 的机制读法，
  比继续在「径向再分布」名下找载体更省时间。门 `tests/core/test_park6_reaction_depth.py`（5 passed / 0.32 s）钉住
  份额归一化、gas 噪声必须被掩膜剔除（首版把 4.06 % 的转化报在球外）、ax 质心留在轴上、包围区间选择、无近帧目标被拒。
  退役条件：3D 支持轴对称/周期扇区后，同几何下深度剖面可直接逐格比，本探针的分箱近似不再需要。
- **同位转化率对比：同网格残差里有一块与时钟无关的径向再分布；`lbm3d_acceptance.py` 新增 `equalx`**（2026-11-22）：
  旧行为——同网格对比（C5/C6）只在固定时刻上读数，而两侧点火时钟差 9–24 s，所以「差额」分不清是相位还是物理。
  新行为——`equalx` 把两条腿各自插值到共同转化率网格（`EQX_TARGETS = 0.2/0.5/1/2/3/4/6 %`）并在匹配时钟上比温度。
  实测（同网格）：0.8 mm 的 X 0.2/0.5/1.0 % 上 dt = −20.4/−22.6/−24.3 s、`dTS_center` = −22.15/−24.27/−25.16 K、
  `dTS_surface` = −11.33/−10.61/−9.66 K；1.0 mm 的 X 0.2…4 % 上 dt = −11.9…−16.2 s、`dTS_center` = −15.77…−19.51 K、
  而 `dTS_surface` = **+1.08…+4.03 K**。⇒ 对齐时钟没有把差消掉，且表面与球心符号不同：同一份全局转化率被摊在
  不同的径向分布上（3D 更表层集中）。这不等于动力学错（球心探针不在反应区），也不能用「固定时刻 3D 全线更热」
  来推论（那是 X 已高 3.4× 的后果）。顺带读完「多孔速度簿记 1/ε」假设：3D 与 ax 的 `scale = 1/eps` 平衡态用法同形、
  `_mom_divisor` 不乘 eps、标量对流两侧都用 superficial ⇒ 簿记同形，1.78× 穿流比仍开放。
  理由：C1/C2（符号翻转与零交点）是时钟+再分布的测量，C3/C4（0.8 mm 落进容差）是两个离散误差在固定时刻抵消，
  C5/C6（同刻同网格）又含径向再分布成分——三件事必须分开写，不能互相代言。
  门 `tests/core/test_lbm3d_acceptance_criteria.py` 追加 5 条腿（时钟消除与偏移打印、单腿目标标 `--`、无共同转化率退 2、
  跨网格告示、缺 `dx=` 横幅退 2）⇒ 42 passed / 1.47 s。退役条件：两侧都能给出同位转化率的壳层剖面，
  或同网格固定时刻差本身落进 2.0 K / 1.5 pp（那时相位与再分布都不再是待解释项）。
  **更正（见上条）**：「3D 更表层集中」这一机制读法已被深度剖面否定（平均反应半径只差 0.041 mm）；径向再分布仍存在（表面与球心符号不同），但不能归因给反应位置。
- **ax 的已验证网格下限 = 0.8 mm：0.66 mm 在 DT 0.0025 下 NaN、在半 DT 下状态偏 +268 K，且已排除几何簿记**（2026-11-22）：
  旧行为——ax 侧被当作「加密到 0.66 mm 就能拿到第三个网格点」（audit §5.12.1 曾据此计划用同 DT 三点序列测观测阶）。
  新行为——0.66 mm ax 腿有两种失败：DT 0.0025 时 t ≈ 13–41 s 球体底极点 NaN；DT 减半到 0.00125 虽跑满 150 s，
  但 `TS_center` 573.03 K 对 0.8 mm 的 435.09（**+268 K**）、`X` 17.47 % 对 1.56 %。触发量是 dx 不是 dt——
  同一条 0.8 mm 腿 DT 减半只动 +0.249 K（`X` +0.018 pp）。几何簿记已排除：t=0 场上 `V_solid` 与 `Σ exchangeSurface·V`
  在 1.0/0.8 mm 逐位相同，`Σ coefDarcy·V ∝ dx²` 恰是 `set_poro_Darcy` 的 `coefDarcy *= dx**2`（拖曳率
  `beta/dt = eps·nu_phys·darcy` 与 dx、dt 都无关），`Σ radiation_surface·V ∝ dx` 是 `S/V·dx` 的定义。
  新门 `tests/core/test_poro_coefficient_mesh_scaling.py`（3 passed / 0.34 s）钉住两条缩放律与 t=0 的四个积分，
  变异 `coefDarcy *= self.dx**2` → `*= self.dx` 变红。ax 的网格误差只用 (1.0, 0.8) 两点括号；
  0.66 mm 的三种失败与 L18 并列登记为能力边界（audit §5.12.2、README §8.103）。理由：判据必须建立在
  已验证的网格窗口内，否则「ax 参考腿」自己就是不可复现的。退役条件：出现能解释 0.66 mm +268 K 的机制修好它，
  或 ax 侧给出 ≥3 个已验证网格点。
- **0.8 mm 上的「通过」是两个大误差之差；battery 每次判决都打 scope note**（2026-11-22）：
  旧行为——C3/C4 判「同一网格 0.8 mm 上两格式一致」，而判决只印 PASS，读者会把它读成「两码收敛到同一个答案」。
  新行为——新增 `scripts/experiments/acceptance_grid_convergence.py`（斜率和 dx→0 极限直接复用
  `park6_dx_convergence.py`，只加按格式分组与容差算术；T0 给 p = 1 / 2 的括号，因为 1.5 倍的网格窗口钉不住阶）
  与门 `tests/core/test_acceptance_grid_convergence.py`（6 passed / 0.94 s：自证、已知极限还原、容差倍数文本、
  未跑满腿/单网格/缺目录三条 NO TEETH；变异成 |v − 中间点| 时 3 条红）。实测 t = 150 s 各格式自身网格误差：
  `TS_center` 3D 18.46..37.55 K（9.2..18.8× tol）、ax 30.82..69.35 K（15.4..34.7×）；`X_pct` 3D 5.62..11.69 pp、
  ax 5.36..12.06 pp ⇒ **最小的一对也是容差的 3.6 倍**，最大 35 倍。`lbm3d_acceptance.py` 因此新增 `SCOPE_NOTE`
  （18..38 K / 31..70 K / 9..19× / 15..35×），`check()` 在 final verdict 前打印，门 `test_check_prints_the_scope_note`
  把数字钉死。理由：一个 PASS 若隐藏「两边各自的误差都比容差大一个量级」，它就是在用两个大误差的抵消冒充收敛。
  同一轮把 ax 0.66 mm 的 NaN 定性为**时间步**而非几何：DT 仍 0.0025 时 t ≈ 13–41 s 在球体底极点 NaN，DT 减半
  到 0.00125 后正常（t = 43 s 仍 401.997 K）⇒ 显式径向闭包的稳定性上限，故 ax 的阶改由同一 DT 的三点序列测。
  退役条件：出现两侧 ≤0.5 mm 且各自网格误差 ≤ 容差一半的同网格复跑。
- **多孔体力通道的 ε 口径三格式不一致已成门，并登记 L22**（2026-11-22）：旧行为——体力 `F_ext` 在 2D/3D 直接进
  `force()`（不乘 ε）、ax 乘 `a *= eps`，纯体力驱动稳态速度差 **1/ε**（ε=0.4 时 2.5×），而三处拖曳都 ∝ ε，
  全仓没有任何门盯着这条口径。新行为——`tests/core/test_porous_body_force_eps_book.py`（3 passed / 0.23 s）把
  2d/3d/ax × 拖曳/驱动六条锚点语句钉在源码里，再用纯 Python `_steady()` 复算两侧稳态（体力比落在 (2.4, 2.6)、
  压力通道逐位相同且等于 `1/eps` 倍标准）；牙齿腿证明把 3D 的 `F = F_ext #` 改成 `F = F_ext * eps #` 会被抓到。
  判决：**park6 判据腿 `ext_f = 0`、走压力通道（三格式同代数）⇒ 本算例的格式差与这条 book 无关**，颗粒内
  1.78×/2.14× 的穿流差只能来自两侧驱动场本身。理由：先把「哪个通道真的在使劲」问清楚，可以避免把 1/ε 当嫌疑人。
  退役条件：出现 `bodyForce`/IBM 驱动的多孔算例且需跨格式对标。
- **气相导热算子的有效扩散已量：两格式互差 ≤0.4 %，park6 的格式差不在标量算子**（2026-11-22）：
  旧行为——审计 §7 第 4 项一直挂着「同网格比 ax 与 3D 的气相导热算子」，早前一次读数说「3D 环形场多抹 2.5–3×」，
  但那个探针**没有播种 populations**（写完 `TF.S` 就开跑，`init_simulation` 之后写 S 不进输运场，R25 读侧），指纹是
  均匀 400 K 浴一步变 422.2222 K（= 400/0.9，S 1/3 → 10/27）、环形腿质量 37803 → 124694（3.3×）。新行为——
  `scripts/experiments/scalar_conduction_deff.py` 修三处自身缺陷（① 3D 调 `init_scalar_g_comp()`、ax 调
  `s.scalar.init_scalar_g_from_S()`；② `--nxy` 默认 8 把 σ=4 的高斯裁掉，20 步就饱和 ⇒ 假 `D/D_lu = 0.0795`；
  ③ `fit_deff` 截距误带 `0.5·slope` 使 `sigma2_0` 印 19.7 而非 16.0），并与独立的 numpy D3Q7 精确格点控制组逐点对照。
  实测 `D_eff/D_lu`：平坦场 dl 0.1 → 3D 1.0039 / ax 1.0069 / 控制 1.0038，dl 0.3 → 0.9803 / 0.9875 / 0.9746
  （互差 0.4 %、对控制组 ≤1 %）；环带 σ=4 dl 0.1 → 0.8470 / 1.0895 / 0.8303，dl 0.3 → 0.7616 / 0.9148 / 0.7603
  （3D 对控制组 2.0 % / 0.2 %，ax 高 12–20 %，其中约 10 % 是 ax r 行等权矩本身的矩高估，修正后 2–9 %，且方向是
  ax 径向抹得略多、与 park6「ax 更冷」相反）。判决：**标量导热算子没有格式级精度差**，park6 的同网格差（C5/C6 的
  +17.471 K / +3.665 pp）不在算子；早前「3D 环形多抹 2.5–3×」的指控撤回。
  理由：这条把审计 §7 第 4 项关掉，并把候选收窄到壁–气耦合入热与入流气热状态。顺带发现 3D AA（默认）标量单缓冲
  有固定方向偏置（中心漂 0.6263 格、`D/D_lu = 1.1586`，`nz` = 61/121/181 三条腿逐位相同；AB 同夹具漂移 0），
  已登记 CONTRIBUTING.md §10 **L21**。门：`tests/scalar/test_scalar_conduction_operator.py`（4 快道 + 1 慢道，慢道
  `|D/D_lu−1| ≤ 0.05` 且两格式互差 ≤0.01，一条腿一个子进程以免多求解器挂死）。退役条件：出现两侧 ≤0.5 mm 的
  同网格复跑（现 ax 0.66 mm 为 NaN），或探针换成非等权矩的柱面积分后 ax 侧残差仍 >5 %。
- **收敛阶与极限已实测：「0.8 mm 交叉 ⇒ 两格式收敛到同一连续极限」撤回**（2026-11-22）：
  旧行为——README §8.88 / 关闭项 C-06 把「1.0 mm +9.48 K → 0.66 mm −6.47 K、零交点 0.72…0.80 mm」读成两格式收敛到
  同一条连续极限，判据文档 §5.5 对 C3/C4 的解释建立在这个读法上。新行为——新增 `scripts/experiments/park6_dx_convergence.py`
  （读同一套采样 CSV，报每条腿 `(dx, value)`、局部斜率、三点拟合阶、可选 `dx→0` 极限；同 dx 退 2、未跑满腿抛错、
  `p` 出 `[0.5, 3]` 时不报极限）与门 `tests/core/test_park6_dx_convergence.py`（11 条，两次变异变红）。实测：五个 series
  在同一批网格上拟合出 p = 0.95 / 2.31 / 0.94 / 0.05 / **3.05** ⇒ 1.5 倍的窗口测不出阶；同阶假设下 `TS_center` 的极限
  3D [415.0, 434.1] K 与 ax [365.7, 404.3] K **不相交**（3D 高 30…49 K）；`X` 两侧外推都是负转化率（−10.5…−0.4 pp）⇒ 不可信。同轮补的第三条 ax 0.9 mm 腿（60,000 步，`vmax 0.0886`、`tmax 783.37 K`、无 NaN）给出 `TS_center` 452.423（1.0）/ **455.787**（0.9）/ 435.086（0.8）、`X` 4.5716 / **5.9185** / 1.5562 % ⇒ ax 序列**非单调**（0.9 mm 比两侧都热），三点阶 p = 6.000 撞搜索上限；同时发现在这条「加密序列」里案例本身随网格重贴（ax 壁距 13.80 / 13.85 / 14.10 mm、3D 盒长 53 → 52.8 mm，ax 的 `V_solid` 三腿逐位相同 5.148148e-06 m³ ⇒ 非单调不在固相簿记）。
  理由：C1/C2（符号翻转、交点位置）仍是测量结论，但「收敛到同一极限」未被证明、且在可信阶带内被数据否掉 ⇒ C3/C4 的 PASS
  只能读成「0.8 mm 上两个离散误差恰好抵消」。退役条件：出现第三条两侧都可信的网格点（ax 0.66 mm 现为 NaN）或更宽窗口
  （0.5 mm 起）后重跑该报表，且同阶极限区间相交。
- **无强制穿流 A/B 推翻「对流是载体」：网格敏感度 103 % 不变**（2026-11-21 夜）：
  旧行为——审计 §5.7/README §8.97 把 ax 的「加密冷却」归到气相温度场的**数值扩散/伪混合**（入口 783 K 炉气
  被粗网格抹进可渗透颗粒），没验证过它是对流还是导热。新行为——同一份 ax 配置只把 `down`/`up` 的 flow 从
  `inlet`/`outlet_pressure` 改成 `wall`（辐射两臂都开，配置 `..._eqdepth{,_dx0p80}_noflow.yaml`），跑满 150 s：
  穿流只值 ~1 K（1.0 mm `TS_center` +0.79 K、`X` +0.39 pp；0.8 mm +1.36 K / +0.24 pp），而网格敏感度
  `TS_center` −17.909 K（有穿流 −17.337 K，**103 %**）、`X` −2.8650 pp（−3.0154 pp，95 %）⇒ **对流不是载体**，
  载体在导热（783 K 壁 → 气相边界层 → 气固交换）。理由：这条 A/B 把「重写对流算子」这条昂贵路线否掉了，
  下一步改成量气相导热算子的有效扩散（含 ax「radial-FV substep 未武装」这条启动横幅）。退役条件：C5/C6 转绿。
  同轮修：两条 no-flow 配置第一版沿用父本输出路径，覆盖了两条 ax 参考腿的原始 CSV/ckpt（读数在底账与
  `acceptance_pivot_0p80mm.md` 里没丢，参考腿已原样重跑恢复）；4 个输出路径键已改到各自的 `..._noflow` 目录。
- **ax 参考腿的时间误差已量：DT 减半给 +0.300 K / +0.0772 pp（越过 2.0 K 容差的 10 % 预注册）**（2026-11-21 夜）：
  旧行为——四条验收腿全在 `DT = 0.0025`，C3/C4/C5/C6 的差值里混着「参考腿自己的时间离散误差」，没量过。
  新行为——按审计 §5.3 的预注册跑 ax `DT: 0.00125` 腿（120,000 步 / CPU 20 min），实测 `TS_center`
  452.423 → 452.723（**+0.300 K**）、`TS_surface` +0.880 K、`TF_surface` +0.706 K、`X` 4.5716 → 4.6488 %
  （+0.0772 pp）。判决：`X` 过预注册（≤0.15 pp），`TS_center` **越过 0.2 K**（150 %）⇒ 读数须标「含未分辨的
  时间误差」。理由：0.300 K 只占 C5 容差 15 %、同网格差 1.7 %，不影响 FAIL 判决，但说明 2.0 K 的尺子已贴着
  参考腿自身误差。退役条件：ax 与 3D 两侧都跑到 DT/2 且残差 ≤ 容差的 10 %。
- **`park6_shell_profile.py --also-*`：同格式跨网格剖面——网格敏感度是整颗颗粒（气+固）一起偏移**（2026-11-21 夜）：
  旧行为——剖面工具只能比 ax vs 3D 在同一网格上的差，看不到「同一格式加密后怎么变」。新行为——新增
  `--also-dir / --also-dx / --also-format / --also-label`，把同格式的第二个网格摆在基线旁边逐深度比
  `Ts` / `Tg` / `Ts−Tg`。实测（t=150 s）：ax 1.0 → 0.8 mm 全线 `Ts` −15.3…−20.9 K 且 `Tg` 同步（`gap` 仍是
  −1.0…−1.2 K）；3D 1.0 → 0.8 mm 全线 −8.1…−9.6 K、`gap` 同样不变 ⇒ **「加密冷却」是整颗颗粒连气相一起平移**，
  载体是气相温度场的数值扩散（入口 783 K 炉气灌进可渗透颗粒，粗网格把热气体抹进内部），不是化学、不是辐射
  （`Σ rad·V` 两格式都恰好 ∝ 1/dx，关辐射后 ax 的敏感度反而更大）。量级差 2 倍（ax −15…−21 K、3D −8…−10 K）
  ⇒ C5/C6 的 +17.47 K 是两格式数值扩散量级不同。理由：把「格式差」换成可判的「斜率序列 / 有效扩散系数」。
  退役条件：C5/C6 转绿，或 ax 0.66 mm 稳定性修好、两侧三点斜率可比。
- **绝对存能账 `--abs`：1 mm 上两格式吸热差 0.16 %，0.8 mm 上 3D 多 5.7 %**（2026-11-21 夜）：
  旧行为——通道预算只给**窗口**份额（需相邻两帧），缺帧腿算出来是假比值；判据只报点温度，把「同样多的热分给
  更少的固相」与「ax 少吸热」读成同一个数。新行为——`park6_channel_budget.py --abs` 只要**一帧**就算
  `E = Σ cp_s·rhos·(Ts−305)·V`、`C_tot = Σ cp_s·rhos·V`、`Ts_bar`（热容加权），并打两腿比值表。实测：
  1 mm `E` 3D/ax 从 t=25 的 1.085 单调收到 t=150 的 **1.0016**，而 `TS_center` 差 +9.48 K ⇒ 该温差来自
  `C_tot` 小 3.6 %（3D 烧掉更多，`X` 8.69 % 对 4.57 %），是**分配**不是多吸热；0.8 mm `E` 3D/ax = **1.0571**，
  且 `E` 随 1.0→0.8 加密 3D 只变 −0.4 %、ax 掉 −5.6 %，而 ax 的反应反而更少 ⇒ **ax 的外源通道在 0.8 mm 上少送热**。
  理由：把 C5/C6 的 +17.47 K 从「格式差」细化为可查的两项（辐射面积簿记 / 气固交换门）。退役条件：C5/C6 转绿。
- **壳层逐深度剖面工具：同网格差是「整颗颗粒都更热」，不是壳层分辨率或气固换热**（2026-11-21 夜）：
  旧行为——只有单点读数（球心/表面）与能量份额，无法判断 +17.471 K 长在壳层还是长在整颗颗粒上。新行为——新脚本
  `scripts/experiments/park6_shell_profile.py` 读两侧 checkpoint（dx=0.8 mm、t=150 s），按**到球心距离**分箱
  （两腿几何不同，只有这种切法可比），打印 `T_solid` / `T_gas` / `T_solid − T_gas` 的深度剖面。实测：球心 0–1 mm
  就 +15.46 K（容差的 7.7 倍），到 12–13 mm 才涨到 +21.54 K ⇒ **差在深度上均匀**，若来自「壳层被气体夹住的程度」
  球心应接近 0；`T_solid − T_gas` 两侧几乎相同（−0.97…−1.18 K 对 −1.03…−1.21 K，逐深度差 ≤0.4 K）⇒ 换热通道不是
  载体（与关辐射 A/B 同向）。理由：把残差落到「进到固相的总热量 / 分配它的那本账」，下一步改为同一本账下比
  `Σ cp_s·rhos·(Ts−305)·V`。退役条件：C5/C6 转绿（同网格差落进 2.0 K / 1.5 pp）。
  附记一个读数陷阱：`park6_channel_budget.py` 的账本守卫用**每腿第一帧**算 `V_solid` / `m_wood`，3D 腿早期帧被
  磁盘巡边员删除后第一帧是 t=144 s（已烧 4 %），会打印 `rel 2.8 % / 4.1 %` 的「几何不一致」——那是缺帧。
- **验收口径修正：C3/C4 是跨网格弦线，同网格新增 C5/C6 且当前 FAIL；`pivot` 子命令入库**（2026-11-21 夜）：
  旧行为——`lbm3d_acceptance.py` 只把 3D 各网格腿与 ax 的 **1.0 mm** 腿比，C3/C4 的「0.8 mm 应有值」靠两点
  内插（弦线）；稿面读作「两格式一致」。新行为——新增 `pivot` 子命令把两侧放在**同一 dx** 上比（`--dx` 必须与
  两腿采样横幅一致，否则 NO TEETH 退 2；取样时刻必须一致；`--out` 写出 markdown 表），并登记**同网格判据
  C5 `|ΔTS_center| ≤ 2.0 K`、C6 `|ΔX| ≤ 1.5 pp`**（容差与 C3/C4 同，不放宽）。ax 0.8 mm 腿跑完后实测：
  `TS_center` ax 435.086 / 3D 452.557（**+17.471 K = 容差 874 %**）、`X` 1.5562 / 5.2211 %（**+3.665 pp = 244 %**）、
  `TS_surface` +15.507 / `TF_surface` +12.577 K ⇒ **C5/C6 FAIL**。同时证明网格敏感通道不是辐射：关掉辐射后
  ax 的 1.0 → 0.8 mm 敏感度不降反升（球心 −18.391 vs −17.337 K，表面 −29.776 vs −16.631 K），而辐射自身与网格
  几乎无关（同网格 on−off 球心 +62.799 / +63.853 K）。理由：ax 1.0 → 0.8 mm 掉 −17.34 K、3D 掉 −9.34 K，
  两点外推 ax ≈ 366 K / 3D ≈ 415 K（1 mm 读数 452 / 462 K）⇒ 两侧都远离渐近区，1 mm 的 +9.5 K 是两个离散误差
  之差，C3/C4 的跨网格 PASS 不能读成格式等价。附带修正 `park6_channel_budget.py` 的 `DX = 0.001` 模块常量
  （0.8 mm 腿的能量被放大 1.5625 倍，读出假比值）并加两本账守卫。门：`tests/core/test_lbm3d_acceptance_criteria.py`
  36 腿 / 1.48 s（4 条 `pivot` 腿含横幅不符退 2；变异 `DX_REL_TOL → 1e9` 变红）。判据全文审计 §5.5、README §8.94、
  devlog `e-2026-11-21-20`。退役条件：同网格差落进 2.0 K / 1.5 pp（C5/C6 转绿），或两侧同网格收敛序列
  （≥3 个网格点）到位后改用收敛阶判据。
- **3D 热解验收判据改为「网格括号」C1–C4 + 可复跑判定脚本**（2026-11-21）：旧行为——「一致」写成带宽
  （表面 ±20 K / 球心 ±10 K / 转化率 ±2 pp，`docs/audit/parity_acceptance_criteria_proposal_2026-11-16.md`），
  在 1 mm 上必然红，且把残差归因到 `L19`「方盒 4 面热壁 vs ax 单管壁」。新行为——主判据是四条网格
  括号：C1 符号翻转、C2 零交点在 `(0.66, 1.0) mm` 内、C3 `|ΔTS_center| ≤ 2.0 K @ 0.8 mm`、
  C4 `|ΔX| ≤ 1.5 pp @ 0.8 mm`；容差取 1 mm 实测偏差的 1/4 与 1/3，且已由 0.66 mm 反号证明可达成。
  新脚本 `scripts/experiments/lbm3d_acceptance.py`：`measure` 从采样 CSV 生成底账
  `tests/docs/experiments/park6_3d_2026-11-01/lbm3d_acceptance_legs.csv`，`check` 只读底账判
  PASS/FAIL/PENDING（不依赖 `runs/`），exit 0/1/2。现状 `C1 PASS / C2 PASS / C3,C4 PENDING` ⇒
  `NOT ACCEPTED`（缺 0.8 mm 点）。判定逻辑有门 `tests/core/test_lbm3d_acceptance_criteria.py`
  （7 腿 / 0.4 s，合成表钉五种结局 + `measure` 往返，两次变异均变红）。理由：`L19` 已被 §8.85 实测否证（STL 圆管 vs 方盒 150 s 只差
  0.8 K / 1.1 K / 0.41 pp），残差是 O(dx) 离散化（1.0 mm +9.476 K → 0.66 mm −6.474 K）。
  判据全文 `docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md`，README §8.90，devlog
  `e-2026-11-21-02`。退役条件：0.8 mm 腿落地后若 C3/C4 仍 PENDING（说明该网格点不可达），或出现
  `dx ≤ 0.5 mm` 的双侧同网格复跑（那时改用收敛阶判据）。
- **3D 标量格式（D3Q7）的 Chapman–Enskog 核验脚本 + §8.89 推导**（2026-11-21）：新脚本
  `scripts/experiments/ce_d3q7_scalar_check.py` 按代码实际式子（`_initialize.py:513-522` 的 `w7/e7`、
  `_eq.py:48-55` 的 `equilibrium_cs4`、`_scalarField.py:120-122` 的 `τ=4D+½`、`_evolution.py:1406-1427`
  的 `geq(dS,u)` 源项）做展开核验：矩 `Σw=1`/`Σwe=0`/`cs²=1/4`；扩散 24/32/48 格 `D_meas/D_CE =
  1.006827/1.003833/1.001701`，对 k² 外推 **0.999991**（`D=(τ−½)/4` 成立到 1e-5）；源项 50 步
  `gained=5.00000000e-03` vs `R·steps`（`rel 2.29e-12`、`std 0`）。旧行为——这套格式只有数值收敛读数、
  没有算符层核验；新行为——有可复跑的系数核验（`worst deviation 9.38e-06`，`tol 2e-3`）。
  同时登记 **OI-12**：`--restart auto` 在 park6 型 3D 热解腿（多物种 + 辐射 + 多孔）上会把状态弄坏
  （t=16 s 重复 20 行、t=17 s 跳 +39.5 K、t=18 s 起 `nan`），长跑必须一次跑完。退役条件：新增覆盖
  多物种/辐射/多孔的续跑门，且 60,000 步「两段续跑」与「单跑」逐位一致。
### Docs
- **B3（竞争支路）判定「不移植、按 `k·dt` 定界」，并补两条门钉住边界**（2026-11-18）：3D 的 `Reactions.update_dS` 把共享同一反应物的支路建成竞争组做联合解析积分（`_reaction_base.py:327/512-545`：`consumed_total=phi·(1-e^{-K dt})`、按 `k_r/K` 分配），ax 逐支 `S(1-e^{-k_i dt})` 后靠 `_scarcity_scale`（`LBM_ax/_chemical.py:398`）裁剪，差 `O(k·dt)`。定界：park6 六温度 150 s 腿两侧均 `DT=0.0025 s`，Park R1–R3 的 `k_sum(558 K)=3.0e-4/s`（`k·dt=7.6e-7`）、`k_sum(600 K)=2.3e-3`（`5.9e-6`）、`k_sum(831 K)=6.8/s`（`1.7e-2`）；反应主体 `T_eq≈560–600 K` ⇒ 相对差 ≤6e-6，最热表层格 1.7e-2 折算 `T_eq` 偏置 `≈0.3 K`（`1.7e-2/(Ea/RT²)`），而实测跨格式差 11.2–15.0 K ⇒ B3 不是差值的来源，移植会改**参考格式** ax 的数值、收益为 0。新行为只是**门**：`tests/core/test_ax_3d_reaction_rate_parity.py` 增 `test_competition_branches_agree_while_k_dt_is_small`（`k·dt≈1e-4` 判相对差 ≤1e-3，实测 2.66e-5）与 `test_competition_gap_grows_with_k_dt`（活性腿：`k·dt≈2.8e-2` 时差必须 >10×，实测 1.389e-2 vs 2.66e-5），全门 6 passed / 98.5 s。退役条件：出现 `k·dt ≳ 0.1` 的算例（高温 + coarse dt）时把竞争组移植到 ax 并用 park6 879 K 腿 A/B。审计 `docs/audit/ax_vs_3d_pyrolysis_consistency_2026-11-18.md` §4 B3，devlog `2026-11-18.md` e-2026-11-18-06。
- **脚本目录清理：删除 299 个零引用脚本（39 777 行）**（2026-11-01）：口径是「Makefile、CI、`tests/`、
  `CONTRIBUTING.md`、活文档、`src/`、`configs/` 与其它脚本都不引用它」；被日期化报告引用的一次性脚本按 R68
  留作证据，本轮不动。`scripts/` 剩 652 个入库脚本，`scripts/README.md` 重写为目录契约（补 `dev/`、
  `maintenance/` 角色与「被报告引用的一次性脚本不得删」的边界）；引用已删脚本的 benchmark provenance
  注释加勘误行（R72 不回写正文）。更激进的「只留常驻工具 + 门禁仪器」口径另轮评估。
- **核心文档与具体算例解耦**（2026-11-01）：`CONTRIBUTING.md`/`CONTRIBUTING.zh.md`、根层 README/PROJECT/DESIGN
  （含 `.zh.md`）、`docs/dev`、`docs/config`、`docs/api`、`docs/design`（非 dated）、`docs/theory`、
  `docs/tutorials`、`docs/CONVENTIONS`、`docs/reference`、`docs/llm` 与 `docs/README_{zh,en,fr}.md`
  只保留通用契约（单位/符号/坐标约定/初始化顺序/不变量/响亮失败要求/道次定义/门路径/命令）；
  算例名、一次性读数、事故叙述、日期与 commit、已失效脚本与路径引用一律搬出正文。`CONTRIBUTING.md` 现为
  「规则 + 一句为什么 + 怎么查」，实测读数按 R68/R72 进 `docs/devlog/` 与本轮台账
  `docs/audit/core_docs_case_decoupling_2026-11-01.md`（逐条「原句 → 处理 → 证据落点」）；
  契约常量（如 `D_lu` 地板、`OMEGA_SCALAR_MAX`、`TAU_MIN`、checkpoint 标签值、ax 轴向几何约定）
  保留在规则里。`docs/INDEX.md` / `INDEX.en.md` / `INDEX.fr.md` 重写为通用导航（不再枚举按日期的
  报告标题），并在 §10 指向证据台账。`docs/config/YAML_best_practices.md` 的生成示例改用真实 API
  `build_case` / `write_case`（原示例 import 的 `LBM.config._io` 模块不存在）。

- **「单算例」命令修正（2026-11-01）**：`CONTRIBUTING.md` §2 与 `docs/CONVENTIONS/PATHS.md` 里写的 `make run CASE=…` / `make verify` 两个目标在 `Makefile` 中从不存在（执行即 `No rule to make target`），改为真实入口 `lbm -c configs/<case>.yaml`（只校验用 `--check-config`，轻量诊断用 `--verify`，大网格预检仍是 `make preflight CASE=…`）；台账补勘误节（R72），并登记门覆盖缺口 —— `check_doc_links` 只解析文件路径，裸 `make <target>` 它看不见。

### Removed

- **仓库根 `openfoam/` 移除**（2026-11-01）：唯一内容 `erfc_conduction_1d`（3D erfc 传导的 OpenFOAM 算例包，7 文件 / 2.3 KB）迁到 `benchmarks/vv3d/erfc_conduction_1d_openfoam/`，字典内容未改，新增 `benchmarks/vv3d/README.md` 说明用法与对应门；根目录不再挂零引用算例包。同时补上 `check_doc_links.py` 对 `benchmarks/`、`data/` 前缀的检查盲区。
- **ax 定向开口面「缺种群」开关退役：`set_open_z_missing_pop_bc` 恒抛**（2026-11-01）：旧行为是
  `set_open_z_missing_pop_bc(False)` 选择「只盖宏量」的闭包；实测该臂在 strict 定向面上**不写任何入流种群**
  ⇒ 全流场 `rho≡1`、`Q≈0`（10…8000 步零流量），而旧门只断言「交付 < 92%」，被 0.0 空洞放行（R16 静默回退）。
  新行为：strict 定向面只有一种闭包，`_z_flow_bc_point` 无条件重建 Zou-He 缺种群；setter 改为 raise 墓碑、
  文案点名「唯一闭包」与「删除该调用」；`open_z_missing_pop_bc` 字段从 `LBM_ax` 上消失。
  理由：死选择器 + 错误臂真能被选中；无退役条件（用户 m00002 裁定「必开的格式直接退化成固定计算」）。
- **3D 球面表面积采样键退役：`radiationProperties.surfaceAreaSamplesPerCell` / `radiationSurfaceAreaSamplesPerCell` 恒抛（2026-11-04）**：旧行为是按该键的采样密度做球面蒙特卡洛、把样本面积整份分配给最近下角点单元，问题见下方 "Fixed" 缺陷⑨（35 % 表面格零面积）。新行为：3D 表面面积改为解析积分，两个键在任何取值都 `ValueError`，文案点名 `radiationProperties.<key> was removed` 并指路删键（R16）；仓内 `configs/park_open_3d.yaml` / `configs/park_open_3d_fex.yaml` / `configs/park_open_paper_3d.yaml` 与 `scripts/cases/gen_park_open_configs.py` 已同步删键。

### Changed
-- **OI-14 的修法方向再改一次**：P3 路线 A（加源项，§5.39 否证）→ 路线 B（逐面容量）；§5.40 的参考算子
  证明路线 B 本身正确但不能解释 34–48 %，故下一步从「改离散」改为「量 `dS` → `ΔT` 的换算口径」。
  参考算子保留为将来真正改离散时的判据。退役条件：定位到那笔帐的真实来源。
- **P3 修法从「加源项」改为「逐面容量」**：审计 §5.37 预注册的路线 A（`S_corr = D·∇lnC·∇T`）被 §5.39 的
  量级与细化双重证据否证；OI-14 只剩路线 B（面通量 `k_face·(T_j−T_i)`、更新除以本格 `C_i`，三格式同改）。
  在那之前，1 mm 上测得的 `transport` 份额（ax 39.6 % / 3D 48.1 %）只能当离散误差读。退役条件：路线 B 落地。
 acceptance: P2 的窄带降级为监控。旧行为：预注册了 `R(0.8)/R(1.0)=1.0044 ± 10 %`。原因：ax 自己的 per-area 跨网格差 1.48×（体素相位级），容差比噪声还窄。退役条件：补到相位匹配的第三个网格点。
- **同网格判决（C5/C6）的适用范围写进 pivot 输出；腿路径多一层不再被读成坏腿（2026-11-22）**：
  旧行为——`pivot` 只打判决表与 `SAME-MESH FAIL`，而 ax 参考腿自己的网格响应跨 0.8 / 0.9 / 1.0 mm 摆动
  23.7 K（非单调，12× 容差），于是「+17.471 K FAIL」容易被读成「3D 在连续极限下差 17 K」。
  新行为——每次 `pivot`（PASS 也打）在判决表后固定打四行 `SCOPE:`，点名 ax 的三个读数与
  「a FAIL here says the two codes differ at THIS mesh pair; it does not locate the difference in the
  continuum limit」；同时新增 `_sampler_dir()`，腿既可用采样目录也可用其父目录寻址（父目录下恰好一个
  `*/TS_center_point.csv` 才下潜，多个不猜）。旧读取陷阱：恢复重跑把 ax 0.8 mm 的 CSV 写进
  `.../dx0p80/T783/` 后，README §8.94 那条 `pivot --ax-dir runs/_axprobe/T783_ax150_eqdepth_dx0p80`
  报 `NO TEETH: ax leg has no sampler banner`，把「路径少一层」误诊成「腿坏了」。判决本身不变（C5
  +17.471 K = 874 %、C6 +3.665 pp = 244 %）；门 67 passed / 4.14 s，新增一条腿钉父目录寻址。
  理由：判决和它的适用范围必须由同一个输出一起给，分开写就一定会被分开引用。
  退役条件：ax 的网格响应变单调并给出可信的 dx → 0 极限后，`SCOPE` 里的「不定位连续极限」可改成给极限。
- **ax 的网格响应被证明非单调，判据的「网格误差」口径随之收窄（2026-11-22）**：旧行为——`SCOPE_NOTE`
  与审计 §5.12 用 (1.0, 0.8) 两点外推给 ax 一个 [366, 404] K 的极限括号，把 0.8 mm 上的一致读成「两个大
  误差相减」，而那颗 0.9 mm 的点因缺 `bandVolumeWeighting: solid` 被挂起。新行为——补回该键重跑 0.9 mm 后
  序列**反向**（`TS_center` 0.8→0.9→1.0 mm = 435.086 → **458.792** → 452.423 K；`X` 1.556 → **6.933** →
  4.572 %），所以 ax 的极限括号作废，`SCOPE_NOTE` 只保留 3D 的 18..38 K 与单调的 `TF_surface`
  13.58..29.29 K（6.8..14.6× 容差），其余序列标注「非单调、不判」。工具自己拒绝这种序列：
  `park6_dx_convergence.monotonicity()` 让 `report()` 打印 `NON-MONOTONIC` 并不给阶/极限（`--extrapolate`
  也不给），`acceptance_grid_convergence.analyse()` 打印 `T0 suppressed` 且判决行写 `non-monotonic in dx,
  not judged`。同网格 A/B（该键开/关）读出 `TS_center` +3.005526 K ⇒ 丢一颗键就是 1.5× 的 2 K 容差；
  因此新增家族配置门 `tests/core/test_park6_ax_mesh_leg_configs.py`（4 腿）钉住 16 个 `..._eqdepth*` 配置的
  辐射键、`units: si`、`timeControl`、几何与输出路径。退役条件：有了 0.9 mm 凸起的机制解释并把它变成
  单调点，才可重开三点外推。
- **验收电池参数化：`lbm3d_acceptance.py finalize --battery {t783,t879}`**（2026-11-21）：旧行为——879 K
  复核电池（判据文档 §5.1）只能手敲四条 `--leg` 并另给 `--out`，腿清单与「写哪张表」两件事容易配错，
  而配错后 `check` 只看表、不会报错，等于把 783 K 底账换成 879 K 读数。新行为——每条电池同时注册
  腿清单与底账（`BATTERIES`），`--leg` 只顶替腿、`--out` 才换表，未知电池是 argparse exit 2
  （不静默回落 t783）。门 `tests/core/test_lbm3d_acceptance_criteria.py` 增至 17 腿，新增「两条电池
  不得共享腿目录或底账」「`--leg` 保留电池表」两条；变异（把 t879 指向 783 K 底账、去掉 `choices`）
  均变红。退役条件：无（`--leg`/`--out` 仍可显式覆盖）。
- **验收的转化率基准加两条守卫（`m0` 必须来自 t≈0 且各腿一致）**（2026-11-21）：旧行为——`X = 1 − m/m0`
  把每条腿 CSV 的**第一条**采样当 `m0`，表头被截断（分段驱动截断/去重、人工裁剪）时 `m0` 悄悄变成更晚
  时刻的质量，整条腿 X 被系统性低估，而**低估的 3D 转化率正好让 C4 以错误理由通过**，下游 `check` 只看表、
  查不出来。新行为——`measure` 调 `_mass_baseline`：① 每腿 `t_first ≤ 0.5 s`；② 各腿 `m0` 相对离散
  ≤ 5e-3（实测 ax/3D 差 8.6e-8）。不过即 NO TEETH（exit 2）且不写表。门增至 20 腿，三处变异（放开
  `HEAD_TOL_S`、放开 `M0_REL_TOL`、把它收紧到 1e-12）均变红；顺带把合成夹具的数值精度从 7 位改成 10 位，
  与真实采样器一致（7 位下「真实差放行」那条腿其实在比两个相同的数）。退役条件：出现 `m0` 与几何无关的
  算例（例如同一电池内故意换孔隙率），那时改用逐腿基准列而不是跨腿一致性。
- **验收的腿标签 dx 与运行横幅 dx 对账**（2026-11-21）：旧行为——`measure` 只从 `--leg LABEL=DIR` 的标签里
  读 `dx`，而 C3 的「最近 0.8 mm 腿」正是靠这个数选的；标签写错或 config 的 `DX` 在跑完后被改过，C3 就会
  把某个网格的读数当成另一个网格，**用错网格却照样 PASS**（`check` 只看表）。新行为——采样 CSV 第一行
  横幅自带运行真实 `dx`，`measure` 逐腿比对，相对差 `> DX_REL_TOL = 1e-6` 即 NO TEETH（exit 2）并同时打印
  两个值；横幅里没有 `dx=` 的腿直接拒绝（无法验证即不信）；标签无 mm 后缀的腿跳过。六条真实腿实测
  `rel = 0.00e+00`。门 20→23 腿，变异两处（`DX_REL_TOL=1e9`、横幅缺失分支改 `continue`）均变红。
  退役条件：采样器不再在横幅里打印 `dx`（那时要改由运行元数据提供同一事实）。
- **新增 ax 侧的 0.8 mm 同网格枢轴腿（预注册）**（2026-11-21）：C3/C4 在 0.8 mm 上的期望值原本来自
  1.0/0.66 mm 两点线性内插，而 ax 参考腿只有 1 mm ⇒ 判据隐含未验证的内插假设。新增
  `configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_dx0p80.yaml`
  （只改 `name` / `DX` / 输出路径 / ckpt，`--check-config` PASSED），跑到 150 s 后可直接报
  `Δ = 3D(0.8) − ax(0.8)`；执行顺序与判读规则见判据文档 §5.2（若 NaN 则把 ax 稳定阈值收窄到
  (0.8, 1.0] mm，属 `L18` 边界）。退役条件：ax 稳定到 0.5 mm 或更细，届时改用双侧同网格收敛阶。
- **修 `tests/workspace_tmp.py` 的只读残留**（2026-11-21）：`_fresh_dir` 原来用 `rmtree(ignore_errors=True)`，
  遇到 git 留下的只读对象就静默失败，名字只能一直往后 roll（`<name>1` … `<name>50`），第 50 次重跑时由
  **夹具**抛 `could not get a clean tmp dir`（今天第二次撞到）。新增 `_force_rmtree`（`chmod 0o777` 后重试
  同一次删除）；新门要求只读残留必须拿回同名目录且为空。验证：连跑 3 次语料门，目录数稳定不涨。
  退役条件：无（工具性修复）。
- **`measure` 缺 `--leg` 时点名参数**（2026-11-21）：原来报 `NO TEETH: fewer than two legs produced a reading`，
  把「没给参数」说成「数据不够」。现在先判空并打印 `needs at least one --leg LABEL=DIR`，退 2；门 29 passed。
  退役条件：无（报错文案）。
- **`lbm3d_acceptance.py report` 子命令**（2026-11-21）：判据报告由 `_evaluate()` 单一判决器渲染成 markdown
  （腿表 + 判据表 + 诊断），与 `check` 的终端输出共用同一判决；门加 3 条（32 passed）。旧行为：报告读数靠手抄。
  退役条件：无（工具性）。
- **3D 热解验收 C1–C4 全部 PASS**（2026-11-21；**跨网格弦线口径**，同网格 C5/C6 见上方 2026-11-21 夜条目）：补上 `dx = 0.8 mm`、150 s 的实测腿后，`ΔTS_center = +0.133 K`
  （容差 2.0 K 的 7 %）、`ΔX = +0.649 pp`（容差 1.5 pp 的 43 %），符号翻转与零交点（0.798 / 0.723 mm）不变。
  该腿分段跑（热闸每 ~18 s 停一次），入表依赖 `run_segmented.py` + `segmented_seam_check.py --skip-head 9`
  两道守卫；四条腿 `t` 极差 0、`dx` 标签与横幅一致、`m0` 离散 8.6e-8。旧行为：C3/C4 无实测点（PENDING）。
  退役条件：`dx ≤ 0.5 mm` 的两侧同网格复跑（届时表以该网格为准）。
- **新增 C3/C4 时间稳定性报表**（2026-11-21）：`scripts/experiments/acceptance_time_sweep.py` 把同一批腿
  在多个时刻的 `3D − ax` 打印成表（`acceptance_time_sweep.md`），确认翻号在 t ≈ 60–75 s 之间出现并此后
  一直成立（不是终点巧合），且 0.8 mm 腿 @121 s 的 `dTS −0.32 K` / `dX +0.19 pp` 离容差一个量级。
  翻号判定要求两端都越过噪声地板（0.05 K / 0.01 pp），否则报 `floor`；把地板改成 0 门即红。
  退役条件：C1–C4 改成时间积分判据（届时不需要逐时刻表）。
- **C2 增二次拟合诊断**（2026-11-21）：`check` 在三条 3D 腿齐了以后多打一行 `quadratic crossing`（过
  三点的二次根）与两点直线的 `dx0` 并排，`shift` 是两者之差；**不参与判决**（C2 仍按注册规则判）。
  目的：把「零交点是三点数据的形状还是两点内插的产物」变成可读的数字。门 4 条（合成二次根回收、
  无根返回 None、诊断不改判决、中间腿下凹时 shift 变大），27 passed / 1.3 s。
  退役条件：C1/C2 改成三点以上的拟合判据（届时诊断变正文）。
- **C3/C4 判据读数附带容差占用率**（2026-11-21）：`check` 在 C3/C4 读数后打印 `(NN% of tolerance)`。
  5 % 的读数对任何合理容差都通过，77 % 的读数只在这个刻度下通过；两者都印 PASS 而不给比例，
  「ACCEPTED」会掩盖判据贴着边线。门 28 passed / 1.25 s。退役条件：容差改成由解析终点导出（届时不需要
  这个提示）。
- **预注册 ax 参考腿的 DT 减半腿**（2026-11-21）：四条腿都用 `DT = 0.0025 s`，C3/C4 的差值里混着参考腿
  自己的时间离散误差。新增 `..._eqdepth_dt0p00125.yaml`（`--check-config` PASSED，`arch: cpu`，20 min）；
  判定 `|dTS_center| ≤ 0.2 K` 且 `|dX| ≤ 0.15 pp`（各为容差 10 %）才算参考腿时间收敛，否则报告必须写
  「差值含未分辨的时间误差」。诚实边界：3D 侧仍 DT 0.0025，只是必要条件。退役条件：3D 侧也跑 DT/2。

- **探针温度标尺：park6 探针按 1800 K 带宽解码，全部温差低报 12 %（2026-11-22）**：
  旧行为——`scripts/experiments/park6_shell_profile.py` 把 `TRANGE` 写死成 `(250, 2050)`，而两条 park6 判据腿的
  `normalize.Trange` 都是 `[250, 2300]`；凡是 import 这个 helper 的探针（`park6_shell_profile.py`、
  `park6_shell_gap_timeseries.py`、`park6_wall_gas_profile.py`）都把 `TS_S`/`TF_S` 按 1800 K 带宽还原，
  **每个温差偏低 1800/2050 = 0.878**，绝对温度被压缩。指纹：两侧壁邻格都被 `fixedValue 783.0` 钉住，
  探针却读出恰好 718.00 K（= 250 + 0.26×1800，而 0.26 = (783−250)/2050）。
  新行为——`TRANGE = (250, 2300)`；门 `tests/core/test_park6_trange_constant.py`（3 腿）从两条判据配置里读
  `normalize.Trange` 并钉住该常量，同时把「0.26 ↔ 783 K」与「1800 带宽读成 718、差 65 K」写成判据，
  `tests/core/test_shell_gap_timeseries.py` 的夹具带宽同步改 2300。修正后 0.8 mm 深度剖面 `dTs` 0–1 mm
  **+17.61 K**（旧 +15.46）、12–13 mm **+24.53**（旧 +21.54）；1.0 mm 壳层 12–13 mm 在 t = 25 s 的 `dTs`
  **+16.55**（旧 +14.53）；环隙 13–14 mm 的 `dTg` **+9.99**（旧 +8.77）。方向与结论不变，幅度上调 13.9 %
  （README §8.95/§8.97/§8.108、审计 §5.16 已加指路更正，新读数见 §5.17）。
  理由：探针读数直接写进判据文档，标尺错会让所有归因幅度系统性偏小且无法被量级检查发现（绝对温度只与 CSV 差 12 %）。
  退役条件：无（标尺由门钉在配置上）。

### Fixed

- **验收工具强制执行电池预注册（879 K 的 C3/C4 只记录、不参与判决）**：旧行为 —— `check` / `report` /
  `finalize` 不知道审计 §5.1 在两条细网格腿出数**之前**定下的判读规则，T879 电池跑满后把 C3/C4 一起判成
  `FAIL`，`NOT ACCEPTED: 4 criterion/criteria not satisfied` 里混进两条没人承诺过的判据（读起来像「879 K 四门
  全红」，实际被判失败的只有 X 列）。新行为 —— `RECORD_ONLY = {"t879": ("C3", "C4")}` + `_battery_of(table)`
  按**表格文件名**匹配 `BATTERIES` 认电池 + `_evaluate(..., record_only)` 把这两条改成 `RECORDED` 并排除出 `rc`；
  `check` / `report` / `finalize` 三条路径同时生效，判词另起一行 `recorded, not judged (battery pre-registration,
  audit 5.1)`。重判 T879：C1/C2 `TS_center` PASS（+8.824 → −5.554 K，零点 0.791 mm）、C1/C2 `X_pct` FAIL
  （+13.104 → +5.094 pp，括号内无零点）、C3 `RECORDED +0.379 K`、C4 `RECORDED +8.213 pp (548 %)`。
  理由：预注册的价值在于「出数之后再改判据」不可能 —— 但工具若不执行预注册，纸面预注册就只是一句注释，
  而判词是别人唯一会读的东西。退役条件：无（豁免按电池表名绑定，`test_only_the_registered_table_names_are_recognised`
  与 `test_the_record_policy_follows_the_battery_table` 双向钉住）。
- **`park6_channel_budget.py --windows` 的输运份额不再随窗口衰减**：旧表把 `E = Σ cp_s·rhos·T_s` 的帧差整体当温度升幅，热解把 `rhos` 拉低的那一段被算进输运通道。旧行为 → 新行为：末窗 ax 份额 10.0 % → 36.2 %、3D −20.7 % → 48.6 %，全窗均值 ax 39.6 % / 3D 48.1 %，同刻格式差稳定 +5.4…+12.4 pp（旧表被读成「份额随时间衰减」）。理由：容量变化不是能量输运，混在输运里会让任何分账的时间趋势失真（R32）。实现：`_rates()` 逐窗拆成 `d_temp = Σ C_prev·ΔT·V`、`d_cap = Σ ΔC·(T−305)·V`、进入、退出四项（残差 ≤1e-12），`--windows` 多打 `dC/dt`、`transp_dT` 与新份额三列，旧列保留。退役条件：无。门 `tests/core/test_park6_channel_budget.py`（纯容量变化腿要求 `dbook == dE`、`transport_dt == 0`；四分项回加腿要求 `transport_dt + dbook == transport`）。
- **`rhos_ref` 缺口收口到 2D/ax，并修好「2D 标量分布从未入档」与 2D 无热档 `init_simulation` 崩溃**
  （2026-11-21，接上一条的 3D 修复）：旧行为 —— ① `rhos_ref` 三格式都只由配置路径播种，而
  `src/LBM/run/runner.py:344-366 _load_initial` 在重启时跳过 `load_initial_conditions`，2D/ax 的
  `thermalDiff: derived` 分母重启后落 `tol` 地板；② 2D `export_checkpoint` 归档的是稠密镜像 `scalar.g`
  （`(nx,ny,nz,5)`），而内核流的是 SOA `g_comp`/`G_comp`，镜像两步之间全是 0，且导入侧优先读 `g_comp` 键
  ⇒ `ValueError: ti.field shape (4, 4) does not match the numpy array shape (4, 4, 1)`（2D 标量续跑必崩）；
  ③ `src/LBM/LBM2D/_initialize.py:65-89` 无条件读 `self.TF.conductivity_model`（引入提交 `48bb30d4`）
  ⇒ isThermal=False 的 2D 算例 `AttributeError: 'LBM2DSolver' object has no attribute 'TF'`（7 条既有门一直红）。
  新行为 —— 2D/ax 的 export/import 都带 `rhos_ref`（2D 无键回退到 `self.rhos` 且额外守 `getattr(self, "rhos", None)`，
  因为 flow-only 档两个键都没有）；3D 的恢复块移到 `_ckpt_load_poro` 之后，legacy 回退才读到真正的 `rhos`；
  2D export 改为归档 `g_comp`/`G_comp`，旧档 `(nx,ny,1)` 切片由 `_ckpt_squeeze_legacy_scalar` 压掉尾随单轴；
  2D init 的两处条件各加 `self.temperature and`。门：`tests/core/test_restart_rhos_ref_archive.py`
  （4 腿 / 0.70 s，纯 AST + 两条牙齿腿）、`tests/core/test_restart_rhos_ref_runtime.py`（3 腿 / 62.1 s，slow：
  2D 往返 + `g_comp` 逐方向复原 + 旧形状档可加载 + ax 往返），三支 checkpoint 门 22 passed / 73.0 s。
  理由：同一处「配置路径的场没被存档」会在接缝处把算例换成另一个；2D 标量档则是根本读不回来。
  README §8.93，devlog `e-2026-11-21-06`。退役条件：无（缺口修正，不回退）。
- **3D 的 `--restart auto` 不再把状态弄坏：补回两处重启期初始化（BC profile 重建 + `rhos_ref` 入档）**（2026-11-21）：
  旧行为 —— 3D 热解腿（多物种 + 辐射 + 多孔 + `thermalDiff: derived`）从 checkpoint 续跑时，
  `v_bc_profile` / `rho_bc_profile` 恒 0（`init_boundary()` 的唯一调用点在 `init_simulation()` 里，重启路径只跑
  `init_python()`），而 `_nee_velocity_bc` / `_nee_density_bc` 读的正是 profile ⇒ 入口 v=0、出口 rho=0，
  第一个 `step_ab_bc_tail()` 就把两个 z 面清零（`f≈0`、`rho→0`、`|v|` 钉 `VELOCITY_LIMIT` 0.3），
  一步后整域发散（实测 t=17 s 跳 +39.5 K、t=18 s 起 `nan`）；同时 `rhos_ref` 未入 checkpoint ⇒
  `derived` 固相扩散率分母落 `tol` 地板（D≈2.8e7、ω≈9e-9），壳层导热冻死。
  新行为 —— `resume_python_init()` = `init_python()` + `refresh_boundary_profiles()`（`@ti.kernel`，体内调
  `init_boundary()`），`_run_production` 与 `_run_verify` 两条重启路径都改调它；`export_checkpoint` 写 `rhos_ref`，
  `import_checkpoint` 有键恢复、无键（老档）用当前 `rhos` 冻结并打 `warning`。修后逐位忠实：
  从 t=0.5 s 帧续 2 步 / 续 200 步与一次性直跑，**204 个数值场 0 差异**（修 1 单独落地时 52→17 键，残余均为固相标量）。
  理由：checkpoint 写读本身忠实（import 后 dump 71 字段 0 差异），缺口在被遗忘的 Python 侧初始化；
  旧门 `tests/core/test_restart_continuity_3d.py` 一直是绿的，因为夹具是闭盒（无 inlet/outlet）+ 12 步 + 无 derived 导热。
  门：slow `test_restart_rebuilds_bc_profiles_and_rhos_ref`（1 passed / 733 s，开盒 + derived，另有三条 profile/`rhos_ref` 断言）、
  快道 AST `tests/core/test_restart_wiring_3d.py`（3 passed / 0.26 s，把「两件事都调」「两条路径都调」「export/import 带守卫」钉死，
  两次变异均变红）。README §8.92，devlog `e-2026-11-21-03`。退役条件：无（缺口修正，不回退）；
  `2D` / `ax` 的 `rhos_ref` 同样未入档，属同类潜在缺口（未在本轮改）。
- **六个 park6 3D base 配置的进/出口面修正为 `forward`/`back`（原先是闭式炉）**（2026-11-19）：旧行为 —— `configs/park6_3d_2026-11-01/T{633,688,736,783,831,879}_park6_3d.yaml` 把边界写成 `down: inlet` + `velocity [0,0,0.01]`，而 3D 的 `down` 是 **y** 法向（`forward/back` 才是 z，`src/LBM/config/_bc_throughflow.py:17-37`）⇒ 法向入流恒 0，域是闭式炉；新行为 —— `forward: inlet` / `back: outlet_pressure` / `down`,`up` = 783 K wall，与归档 `parity/*_judge` 腿同 port。理由：判据腿本来就跑的是 `_judge`（采样 CSV 首行横幅已验证），但 `run_park6_3d_campaign.py` 从 base 派生，今天用 base 重跑会得到另一条物理装置；修完 `--check-config` 由 `0 error / 1 warning` 变 PASSED，`scripts/experiments/legacy_tangential_inlet_baseline.txt` 由 95 条减到 80 条（`tests/misc/test_bc_throughflow.py` 会因陈旧项报红，已同步删）。连带作废：§8.35/§8.39/§8.60 的 3D 臂是闭式炉而 ax 臂是开管，那两条排除需重导出（OI-10）。退役条件：无（这是配置错误修正，不回退）。
- **ax/3D 热解剩余四处分歧（B4/B5/B6/B7）全部对齐 ax（2026-11-18）**：审计 `docs/audit/ax_vs_3d_pyrolysis_consistency_2026-11-18.md` §4 的四条 C 级口径差，逐条改成与参考格式 ax 同代数，各带常驻门（devlog `2026-11-18.md` e-2026-11-18-08）。
  ① **B4 非基元多反应物实为假一级**：旧行为是共享 2D/3D `Reactions.update_dS` 只按**首反应物**折速率（`kr_folded` 里其他反应物完全不出现 ⇒ O2 翻倍对速率零影响），且 `reaction_with_kr_analytical` 的 `ds` 少除一个 `ν_first`（把首反应物质量当反应进度）。新行为按 `Π[S_j]^ν_j` 折速率、把 `ν_first−1` 的额外幂补回首反应物、`ds` 除以 `ν_first`（`src/LBM/common/_reaction_base.py`），与 ax `_chemical.py:596-608`/`:262` 同构；修后 3D/ax 每步消耗分数 `2.806589603e-01` 相对差 **0**、二次方活性腿 `f(2c)/f(c)=1.719341` 两侧相同。受影响的是仓内 4 条真在用的多反应物式（`configs/studies/biomass_gasifier_{2d,ax}.yaml` 的 `2 char + 1.0 H2O`、`char + 1.0 CO2`、`2 char + 1.25 O2`、`2 wood + 1.25 O2`）在 2D/3D 侧的读数，ax 侧不变。
  ② **B5 固相 `MIXTURE` 热容分子/分母不同源**：旧行为是 3D `solid_capacity_m` 分子累加**所有 FIX 物种**、分母用 `rhos`（= Σ **is_solid** FIX `S`）——未开 porosityEvolution 时 `rhos=0`，`max(rhos,tol)` 把 cp 放大到 `tol` 地板量级；新行为分子/分母同为 `Σ is_solid S`（`src/LBM/common/_thermal_base.py`），`denom<=tol` 时退回历史口径避免 cp 归零，与 ax `_collision.py:143-156` 同代数。实测 3D=ax=**1520.000 J/(kg·K)**（旧 3D 公式 6519.500），改配比两侧同步 1520→1040。
  ③ **B6 `first_coef != 1` 时 ax 反应热多乘一个系数**：旧行为 `dH = deltaH·consumed·first_coef`（`deltaH` 本义已是「每 kg 首反应物」，`consumed` 正是那份质量）；新行为 `dH = deltaH·consumed`（`src/LBM/LBM_ax/_chemical.py`），`first_coef == 1` 的式子逐位不变。热腿 3D=ax=`6.236866e-03`（rel 0），A/B 旧公式 `1.247373e-02`（恰 2×，`ν_wood=2`）⇒ 受影响的是 ax 侧多反应物式的热源（减半）。
  ④ **B7 3D SLBM 每步算两次化学、气固不同相位**：旧行为是 SLBM 源项 kernel（早于物种 collide+stream）与 macro 各调一次 `update_dS`，固相库存消费「输运前」dS、气相消费「输运后」dS（R89 同相位被破坏，`tar => char` 凭空造质量）；新行为反应源只在 `slbm_macro_recovery` 算一次，FIX 库存应用移到 `update_dS` **之前**（对齐 AA/AB，`src/LBM/LBM3D/_slbm.py` + `_evolution.py::_slbm_macro_chemistry`）。3 步气固账 `lost=gained=5.211525e-08`（rel **1.270e-16**；旧树 `gained` 比 `lost` 多 **30.1 %**），25 步 rel `3.099e-07`；顺带省掉一次化学 kernel。
  门：`tests/core/test_solid_mixture_capacity_parity.py`（B5，2 passed）、`tests/core/test_slbm_gas_solid_ledger.py`（B7，3 passed）、`tests/core/test_ax_3d_reaction_rate_parity.py` 增三条腿（B4/B6，全门 9 passed / 99.6 s）。四条退役条件均为「无」（口径本身的正确性）；B4 的幂律只对非基元律生效，真基元律仍走 `kinetics: elementary`。

- **3D 的 `solid==1` 固体面对气相完全绝热，与 ax 的面通量换热不等价（2026-11-18，对齐 ax）**：旧行为是 3D 的体积换热只走 `0<solid<1`（`_evolution.py:598` AA / `:1799` AB），`solid>=1` 的格子在气侧**没有任何通道**——探针（`scripts/experiments/ax_vs_3d_interface_flux_probe.py`，壁 1200 K / 气 300 K / 40 步）测得 3D 气侧恒 `300.000 K`、ax `737.822 K`，即「完全没通道」而非量级偏差；此前只有显式 `fixedWall`（`808a435f`）能补上，未声明的固壁全绝热。新行为：`src/LBM/LBM3D/_evolution.py` 增 `_ensure_solid_face_exchange()`（主机普查 `solid>=1 & !fixedWall` 与 `solid<1` 的邻接面，无此面则整支不 launch ⇒ 既有无此面算例逐位不变、零开销）+ `_apply_solid_interface_flux` 内核（气格 `TF.dS -= q/(c_g·v_scale)`、固格 `TS.dS += q/(c_s·v_scale)`，两侧同一 `analytic_exchange_heat` ⇒ 逐位抵消，`h=2·k_g/dx`、`k_g` 由 `TF.diff_coefficient` 换算 m²/s 后得出），在 AA / AB 两条 `step()` 路径各挂一次；探针修后 3D 气侧 `884.659 K`（与 ax 剩 1.34× 差来自环几何 `r·dx` 与两侧默认物性，非代数差）。门 `tests/scalar/test_3d_solid_face_heat.py`（slow，4 腿：普查/逐角色对账/能量对消/升温+不双计）；`tests/scalar/test_3d_fixed_wall_stamp.py` 按 R86 翻极性（原「未 flag 固相床必须停在 305 K」编码的正是本缺陷，现断言被加热：305.018→307.607 K）。影响面结构性为零：park6 颗粒 `solid=0.6`、30 s 圆管全 `fixedWall` ⇒ 普查 False ⇒ 逐位不变；受影响的只有「热算例 + 未标 `fixedWall` 的 `solid>=1` 格」（`configs/park_open_3d*.yaml` 那类满固床）。2D 不属同一缺陷：其 `solid>0` 门把 `TF.dS`/`TS.dS` 都写进固体自身格（单格 LTNE），不是跨面通道，故不改。退役条件：面通量改按 R88 解析接触面积记账（现按格面 `dx²` 记账），并与 L19 的面积口径一起收敛。审计 `docs/audit/ax_vs_3d_pyrolysis_consistency_2026-11-18.md` §4 B1，devlog `2026-11-18.md` e-2026-11-18-05。
- **3D 热解在纯固格（`solid==1`）照常反应，气相质量凭空消失（2026-11-18，对齐 ax）**：旧行为是 3D 的 `update_dS` 对所有格算消耗，`solid==1` 的格没有气相碰撞相、写出的气相 `dS`/`drho` 无人消费（AA `_evolution.py:565`、AB dense 循环无 solid 门），而 FIX 固相库存照样按 `dS` 减少 ⇒ 该格「反应掉」的木料既不在固相也不在气相；ax 的 `is_bnd` 一直排除 `solid>=1`（`_chemical.py:508-509`）。新行为：共享 `Reactions` 增 `skip_pure_solid`（`src/LBM/common/_reaction_base.py`，缺省 `False`），3D 置 `True`（`src/LBM/LBM3D/_core.py:566`），`update_dS` 把 `solid>=1` **并入既有 skip 支路写零源**（裸跳过会重放陈旧 dS、让 FIX 反复扣）；探针实测修前 3D 0.865606 / ax 0，修后 0/0（`scripts/experiments/ax_vs_3d_pyrolysis_divergence_probe.py --case solid`）。2D 保持 `False`（已量：单格 LTNE 下 `solid==1` 格照常反应，分数与 3D 纯气格逐位相同 ⇒ 设计选择而非遗漏；特征化腿 `test_2d_pure_solid_cell_still_reacts_by_design`）。理由：两侧只能往「纯固格不反应」收敛，因为该格没有气相通道去接收产物。门 `tests/core/test_ax_3d_reaction_rate_parity.py::test_pure_solid_cell_does_not_react`（3 passed）。退役条件：3D 实现「纯固格产气重分配到邻接流体格」并带守恒门。审计 `docs/audit/ax_vs_3d_pyrolysis_consistency_2026-11-18.md` §4 B2，devlog `2026-11-18.md` e-2026-11-18-04。**加载期警告（2026-11-18 补）**：`skip_pure_solid` 让纯固格写零源是正确物理，但「床被声明成 `solid==1`、反应物库存又落在这些格里」会**静默**永远不热解，看起来像「动力学不对」。`src/LBM/app.py` 新增 `_warn_pure_solid_reactant`（在 `load_initial_conditions` 末尾、全部 IC 装完之后调用，仅 `isChemical`）：普查 `solid>=1` ∩ 首反应物 `S>tol` 的格子，WARNING 点名**格数与物种**并给出两种修法；普查自身异常只降级 debug，绝不让诊断打断加载。门 `tests/core/test_pure_solid_reactant_warning.py`（快道 4 腿，0.7 s：报数报物种 / `solid=0.6` 静默 / 反应物在相邻气格静默 / `skip_pure_solid=False` 静默），真 3D 现场读数 `216 pure-solid cell(s)`（6³ 全域 `solid=1`、`wood=0.5`）。
- **3D 的 inlet 面法向与来流方向不一致 ⇒ 域是闭合炉（2026-11-05，缺陷⑩ 的第二条腿）**：`boundaryCondition.down.flow.type: inlet` 的面法向是 y，而 twin 写的速度是 `[0,0,0.01]`（z 向）⇒ 入口面法向分量恒 0、不透流，气相物种永远不会被吹出域。新行为：`src/LBM/config/_bc_throughflow.py` 逐面判据 + `--check-config`（`-k`）对**不在 baseline 的**切向 inlet 报 ERROR、exit 1 并指路 `forward/back`；运行期 `app.load_boundary_conditions` 打 ERROR 级日志；已归档的 47 份历史 twin 冻结在 `scripts/experiments/legacy_tangential_inlet_baseline.txt`（只 warning）。门 `tests/misc/test_bc_throughflow.py`（6 passed；种回 `git add -f` 一份切向配置即红）。顺带修 `src/cli.py` 的 `-k` 把 `source_path=config_file`（不存在的变量）传给 `validate_config` 的 NameError。规则见 `CONTRIBUTING.md` R91，证据 `tests/docs/experiments/park6_3d_2026-11-01/README.md` §7.22，devlog `2026-11-05.md` e-2026-11-05-12。
- **3D 质量台账：`outlet_flux` / `inlet_flux` 省 `face` 时缺省面落在墙上，出流通道恒 0（2026-11-05，缺陷⑩）**：`sampling.items` 里的 `outlet_flux`/`inlet_flux` 在 2D/ax 可以省 `face`（缺省 `x+`/`x-`、`z+`/`z-` 恰好是流向面），但 3D 盒子的 x± 面通常是 `wall`（`_face_axis_3d`，`src/LBM/LBM3D/_bchandler.py:70-81`：faces 2-3 才是 y 法向、4-5 是 z 法向）⇒ 采样面通量按构造恒 0。归档 T879 150 s 臂因此「读」出初值 36.8 % 的质量缺失（追踪质量 5.4056e-3 → 3.417e-3 kg、outlet 累积 1.18e-13 kg），而同一算例的化学内核自证守恒（完整 park6 七反应在 3D 上 400 步净漂移 5.4e-9 相对）。新行为：`scripts/experiments/fix_flux_sampler_face_3d.py` 给全语料 **34 个 3D 配置 / 68 项**补 `face`（`--check` 归零），`scripts/experiments/build_park6_3d.py` 生成器直接写 `face: y+`/`y-` 并把「down/up 是 y 法向、管轴是 z」的残余写进 manifest 的 `residual`；常驻门 `tests/misc/test_flux_sampler_face.py`（4 腿；种回删掉一个 `face: y+` 即红）。行为变化 = 3D 台账从「恒 0」变为真实通量，旧档 3D 出流读数不可用。残余（未闭合）：twin 的入口/出口挂在 `down`/`up`（y 法向）而管轴是 z ⇒ 物理上是横流炉，改挂 `forward`/`back` 会替换现役归档，记 `tests/docs/experiments/park6_3d_2026-11-01/README.md` §8.3 open item。证据 §7.22，devlog `2026-11-05.md` e-2026-11-05-11。
- **气→固反应（`tar => char` 类）三种格式的相位错位（2026-11-05）**：3D 的 AB/AA 与 ax 的 AB 在同一宏量步里先用**新算出的** `dS` 更新 FIX（固相）库存，而气相物种的源项要等下一步碰撞相才被消费——于是「固相先涨、气相后跌」，首步气相的付款永不发生。ax 小算例（`A => B`，气→固）5 步净 +0.095（转移量的 25 %），3D 首步固相 +106.3 而气相 +0.0。新行为：3D `_ab_macro_scalar_dense` / `_aa_macro_point` / `aa_macro_solid` 与 ax `step_ab_macro_scalar` 都把 FIX 库存应用挪到 `update_dS` 之前（消费与本步碰撞相同的一份 pending dS）；2D 与 3D SLBM 本来就同相位，不动。修后 ax 净 +9e-6、3D 逐步 `dgas = −dsol`。门 `tests/core/test_gas_solid_ledger_2d3d_ax.py`（4 腿；种回修复前的代码 3 腿全红）。
- **`outputControl.vtk.interval` 越界（单位坑）从「跑起来才打一条 warning」升级为校验期硬提示 + 全语料门（2026-11-05）**：旧行为是 `src/LBM/app.py` 在求解器构造时打一条 `logger.warning("vtk interval … only the step-0 field")` 就继续——45 s 的 GPU 生产腿 `park_open_3d_prod` 因此只落了 `park_open_3d_prod_0.vts` 一帧，事后无法复核帧序列；语料门 `tests/misc/test_vtk_interval_cadence.py` 只覆盖 ax（`is_axial`），2D/3D 的 24 份配置仍带着 dt=1 时代的继承值（`configs/park_open_3d.yaml` / `park_open_2d.yaml` / `park_macro_3d*.yaml` / `thick_particle_*` 等一律 `interval: 20000`）。新行为：① 单点判据 `src/LBM/config/_vtk_cadence.py::vtk_cadence_advice` —— 点名 `outputControl.vtk.interval`、单位是**秒**、实际会写几帧，并给出可直接抄的替换值（`endTime/10`）与「这腿刻意不要场」的合法写法（`>= VTK_INTERVAL_SUPPRESSION = 1e6`，常量在 `src/LBM/util/constant.py`）；② `--check-config`（`-k`）经 `_config_validator._validate_output_cadence` 报 `[ERROR]` 并以 exit 1 拒绝，求解器构造期同一段文字走 ERROR 级日志（不再可能只被 warning 淹没）；`interval <= 0` 直接 `ValueError`；③ 修工具 `scripts/experiments/fix_vtk_interval_cadence.py` 从「仅 ax」扩到**全语料**，按 `endTime/10` 文本外科修好 24 份入库配置（三种格式一起，`git diff --stat` 每份只动 1 行），并顺手修了本机 gitignored 的 `configs/my_case_post.yaml`（800 s → 0.1 s）；④ 门 `tests/misc/test_vtk_interval_cadence.py` 从 ax 扩到全语料（分母 ≥100 份、独立第二实现重述判据、刻意抑制负腿保留），并新增 4 条提示函数语义腿（合法帧序列不误报 / 刻意抑制不误报 / 无跑长不判 / 刚过界有牙）。规则见 `CONTRIBUTING.md` R53。退役条件：无——这是单位口径的正确性，不是过渡开关。
- **3D `surfaceAreaMode: analyticSphere` 的表面面积簿是「球面采样 + 最近下角点分配」⇒ 35 % 表面格零面积、其余逐格中位偏 2×（2026-11-04，缺陷⑨）**：`src/LBM/app.py` 的 `_cartesian_sphere_cell_areas` 用 Fibonacci 球面采样把 `4πR²/count ≈ 1.25e-7 m²` 整份塞给 `cKDTree` 找到的最近**下角点**单元——样本面积之和恒等 `4πR²`（总量腿因此恒绿），但 R=12.7 mm / DX=1 mm 实测 3002 个 cut cell 里 **1047 个（35 %）拿不到任何面积**、其余格逐格相对误差中位 100 %（mean 339 %、p90 270 %），等于一半球面永不加热，且面积落点与真实 patch 无对应关系。新行为：`src/LBM/GEO/_volume_fraction.py` 新增解析积分 `_arc_in_rect`（圆周落在 (y,z) 矩形内的角测度）/ `_sphere_box_patch`（patch = `∫R·arc(ρ(x))dx`，面板在矩形边界与角半径处切分，自适应 Gauss-Legendre）/ `cartesian_sphere_patch_areas`，`_cartesian_sphere_cell_areas` 改为逐球调用并对重叠区取 `np.maximum`；实测 Σ = `4πR²` 到 +8.9e-16、3002 个 cut cell 全部有面积、每轴 25 个内部薄片满足 Archimedes `2πR·dx` 到 1e-15。PLIC 本体（`run_strict_geometry` → `linear_cube_fraction_and_area`）实测**无需调整**：cut cell 数 3002 = 精确计数、复原前总面积 −0.006 %、逐格中位误差 3.6 %、无缺失格也无幽灵格（一阶局部重建，曲率误差由总面积复原吸收）。门：`tests/core/test_analytic_radiation_area.py`（14 passed；新增 `test_3d_area_book_covers_every_cut_cell_and_keeps_archimedes` 同时钉「无缺失格」与「逐行 Archimedes 不变量」，`test_loader_writes_3d_field_with_exact_analytic_area` 走生产加载链，`test_3d_area_book_rejects_retired_sampling_key`）。规则见 `CONTRIBUTING.md` R88，devlog `2026-11-05.md` e-2026-11-05-06。
- **2D/3D 热解只注入质量、不记「出生焓」，与 ax 的 `heatUpGas` 不等价（2026-11-03，缺陷⑧）**：ax 的化学步在写 `drho` 的同时把新气在**出生温度**上的显热带进气相（`src/LBM/LBM_ax/_chemical.py:665-686`：`TF.dS += (T_s−T_f)·drho/(ρ_phys·v_scale)`，cp 在"气相通道按定容量存温度"的记账里抵消），而 2D/3D 只有质量注入，`basic.pyroMassSourceEnthalpy` 被 loader 当 "axisymmetric-only" 忽略 ⇒ 3D 气相少一块与 `drho` 同阶的加热。新行为：`src/LBM/common/_reaction_base.py` 在 `drho` 写入后加编译期门控的出生焓项（2D/3D 共用同一插入点，R13），新增 `set_pyro_mass_enthalpy(bool)` 与 `_pyro_mass_enthalpy` 标志（**缺省 OFF**，既有 2D/3D 读数不动），loader 把 `basic.pyroMassSourceEnthalpy` 路由到该 setter 并打日志；`basic.pyroMassSource` 退化为警告（2D/3D 流量通道恒消费 `drho`，键只为语料兼容保留）。口径残余：2D/3D 无 gasState/ρ_g 簿，该增量与 `drho` 同按"格点归一"密度记账（305 K 偏 1.1×、900 K 偏 2.7×），与既有 `drho` 同源同偏差。门：`tests/core/test_pyro_mass_enthalpy_2d3d.py`（快道 8 passed；慢道 1 passed，60 步 ON/OFF 断言 `max|TF_on−TF_off|>0`）。孪生簿仍 OFF（既有六温度 150 s 证据在 OFF 簿下产出）；T879 50 s A/B 实测该增量只有 −0.018 K / −0.012 K（表面/气相，@50 s，wood 相对差 2.9e-6），远小于本战役 +20…+60 K 的残余差 ⇒ 保持 OFF、证据继续有效；证据 `tests/docs/experiments/park6_3d_2026-11-01/README.md` §4 defect ⑧，devlog `2026-11-03.md` e-2026-11-03-06。
- **3D 热解的流体导热记账是「炉温下的一个常数」，与 ax 的 Eucken 动态 κ(T) 不等价（2026-11-03，缺陷⑥）**：3D 侧没有 `conductivity.type: eucken`（setter 只在 ax），此前的 3D 六温度孪生把 Eucken 公式在**腿温**上算成一个常数 κ_lattice，而 ax 逐格用 `k=μ(T)·Cv·(1.32+1.77 R_s/Cv)` 且 `D=k/(ρ_phys·c_p)`；按 `D = κ/(ρ·c_p)` 口径，常数簿在 305 K 高 2.6×、900 K 低 2.8×。新行为：`scripts/experiments/build_park6_3d.py` 改为写入 `thermalPropertiesFluid.conductivity: {type: polynomial}`，四次多项式拟合 `κ_eucken(T)/ρ_g(T)`（305–900 K，241 点，最大相对误差 2.05e-3，`ρ_g=P0/(R_s T)`），孪生配置与 `manifest.json` 同步记录拟合带/误差/三个温度点的 κ_lattice；`scripts/experiments/check_park6_3d_conductivity.py` 作为常驻自检（读回 `TF.conductivity_model=POLYNOMIAL` 与系数）。证据：`tests/docs/experiments/park6_3d_2026-11-01/README.md` §4.6，devlog `2026-11-02.md` e-2026-11-02-01。
- **2D/3D 配 `flowProperties.viscosity.type: sutherland` 一配就 TypeError（2026-11-02）**：加载器 `_config_loader.py:504` 无条件调用 `set_viscosity_sutherland(As, Ts, dynamic=(basis=="dynamic"))`，而 2D/3D 的 setter 只有 `(As, Ts)` 两个形参（ax 早有 `dynamic`）⇒ 任何带 sutherland 粘度的 2D/3D 配置在加载期裸抛 `TypeError`，与配置内容无关。新行为：2D/3D setter 接受 `dynamic: bool = False`——`False`（= `basis: kinematic`，历史核内口径，Sutherland 多项式直接进 LU ν）保持原算术；`True`（OpenFOAM 动力学 μ）响亮 `ValueError`，点名缺 `flowProperties.gasState` / `rho_g = P0/(R_mix T)` 与两条逃生路径（`basis: kinematic`、`type: constant`），不得把 μ 当 ν 静默使用（R16）。门：`tests/core/test_solid_species_mixture_2d3d.py`（kinematic 可载 + dynamic 断言 raise）。
- **2D/3D 的 `chemicalProperties.species.<n>.thermal.{capacity,conductivity}` 被静默丢弃（2026-11-02）**：加载器只在 `hasattr(lb, "set_solid_cp_species")` 时装载该表，而这两个 setter 原先只存在于 ax（`LBM_ax/_io.py`）⇒ 2D/3D 整表跳过且**无告警**，`thermalPropertiesSolid.capacity/conductivity: mixture` 回落到物种构造缺省（cp 100 J/kgK、k 1.0 W/mK，正确值应为 wood 1800 J/kgK / 0.2046 W·m⁻¹K⁻¹、intermediate/char 1054 / 0.0936）——固相表观扩散率因此偏大约 90×，颗粒几乎等温而有限性检查全绿。新行为：`SharedIOMixin` 补 `set_solid_cp_species` / `set_solid_cond_species`（写物种 `unit=MASS` 的 cp 与 cond），加载器的「mixture 是否启用」判定同时识别 ax 的 `TS_capacity_model`/`TS_cond_model` 与 2D/3D 的 `TS.capacity_model`/`TS.conductivity_model`（R13 三格式同角色同一道算术）。门：`tests/core/test_solid_species_mixture_2d3d.py`（2D/3D 各一腿断言 1800/0.2046 与 1054/0.0936 进 mixture 簿）。
- **辐射带 `deposition: band` 在 3D cut cell 上按 cell 体积分摊 ⇒ 薄片每步可升温 1e5 K 量级（2026-11-02）**：`app.py:1639 _band_sv_continuous` 把该带功率按 **cell 体积**摊成 S/V，而固相能量方程除以 `cp·rhos`（`rhos ∝ occupancy`）⇒ 对固相分数 `f→0` 的薄片 `dT/dt ∝ 1/f`。实测 25.4 mm 球、DX=1e-3 的 3D 网格最差格 `solid=2.0e-5` 隐含 `dT≈1.26e5 K/step`，879 K 工况 30 步内速度场 NaN（633 K 不复发）。新行为：文档化键 `radiationProperties.bandVolumeWeighting: solid`（按吸收固相体积分摊，总功率不变）作为 cut-cell 网格的正确口径；缺省 `cell` 语义保留给全占据网格（ax 的 shell 全占据，二者等价）。退役条件：3D 有了 cut-cell 辐射带的回归门后，把 `solid` 收成 3D 缺省。证据：`tests/docs/experiments/park6_3d_2026-11-01/README.md` §4。
- **ax 融合 AA 内核的 3 处参数/形状漂移（`_flow.py`，4 行）**（2026-11-01）：`ebdb5083`（2026-10-18 内核融合）
  把 AA 壁面/碰撞阶段改成融合版时，(a) `G_comp[i, j][opp[q]] = post` 把 9 维向量整体写进单标量槽（孪生
  未融合版是 `post[q]`），Taichi 1.7.4 CPU JIT 因此生成非法 LLVM IR，原生 abort
  `0xC0000409`（`"Ptr must be a pointer to Val type!"`，无 Python 异常，只看到 `Fatal Python error: Aborted`
  与残留进程）；(b) `:1460` / `:1682` 的 `_wall_mrt(...)` 少了末位 `row`；(c) `:1491` 的 `_collide_mrt(...)` 少了末位 `row`。
  修复后 `tests/axisym/strict/test_guo2009_aa_dual_buffer.py` 13 s 通过、`..._aa_single_buffer_taichi.py`
  4 passed / 346 s、`..._restart.py` 1 passed / 303 s、`test_guo2009_mrt.py` 3 passed / 62 s（AA 与 AB 逐场
  `atol=2e-6` 相同）、`tests/axisym/test_smoke_ax_drho.py` 8 passed / 7 skipped。新增常驻门
  `scripts/dev/ti_call_arity_scan.py`（AST 比对 ti 函数调用实参与签名区间，空输入 exit 2 = NO TEETH）。
- **定向 z 面「入口交付 82%」是把润湿环的自解流量记成漏流**（2026-11-01）：`2a54d9c7` 起轴向 inlet/outlet
  不再盖 `i=nr-1`（外表面 `r=R` 的润湿行）。旧门用整环标称做分母，读到 0.8224；实测驱动的 0..nr-2 行标称
  2.010619、入口列 `Q0 = 2.016508`（比值 1.00293），发展段整环通量沿线平到 0.0245 %，`Q0/发展段 = 1.0003`。
  剖面 `uz_max/u_mean_driven = 1.688` 对解析 2.0 是 −15.6 % 压平——润湿环的物理后果（2.0 需要无滑移壁）。
  门改为驱动行账（含 span < 0.5 %、`uz_max/u_mean_driven ∈ (1.60, 1.80)`）并写进 AGENTS §10 `L16`。
- **`configs/studies/bessel_transport_probe.yaml` 缺 `normalize.Trange`**（2026-11-01）：438 个热配置里唯一
  一个（`49e00f03` 从 `_tmp` 提升时漏段），加载期 `_config_loader.py:1263` ValueError。补 `[300, 1300]`
  （等温 300 K 在带内）；`tests/core/test_trange_band_guard.py` 1 failed → 48 passed。
- **参考数据资产回归**（2026-11-01）：三个 `docs/comsol/pyrolysis_wood_experimental_data_*.txt`（Park 2010
  实测序列）被 `c5c84c5c` 的「无引用文件」扫描误删（扫描器看不见 `% series` 动态拼名），按原 blob 恢复；
  `data/reference/park_macro_tga/anchors.csv` 重算漏写实验峰列，用修好路径的
  `docs/audit/tools/regen_anchors.py` 重新生成（688 K 中心峰 722 K @ 720 s）并同步 `manifest.json`。
  `tests/core/test_wood_sphere_calib_assets.py` → 8 passed，`tests/core/test_reference_data.py` → 28 passed。
- **仓库元数据（license / 作者 / 引用）对齐**（2026-10-30）：`LICENSE` 原是从
  [Lettuce](https://github.com/lettucecfd/lettuce) 复制的 MIT 模板（两份文件除末尾空行外逐字节相同），
  带着与本项目代码无关的 `Copyright (c) 2019, Andreas Kraemer`；现改为
  `Copyright (c) 2025-2026, Zeshi Yue (岳泽世)`，来源与删除依据记在 `README.md`。
  `CITATION.cff` 的 `repository-code` 由死链 `https://github.com/zeshiyue/lbm`（HTTP 404）改为 Gitee
  主仓，作者名由 `Zeshi (Sylvain)` 拆为 `given-names: Zeshi` + `alias: Sylvain`，并补 `type: software`。
  `PROJECT.md` 头部作者与 BibTeX（键 `LBM2025`→`LBM2026`、`year` 2026、`author = {Yue, Zeshi}`、URL 改
  Gitee）、`pyproject.toml` 的 `authors`（`ZeshiYUE`→`Zeshi Yue`）统一；许可元数据升级到 PEP 639
  （`license = "MIT"` + `license-files = ["LICENSE"]`，构建要求 `setuptools>=77`），并新增
  `[project.urls]`。根 `README.md` 补 License / Citing 段；`docs/README_{zh,en,fr}.md` 的
  「引用信息待补充」改为指向 `CITATION.cff` 的 BibTeX；新增 `.mailmap` 把作者历史身份变体
  （`yzs@yzs.dev` 等 4 种）归一到 `Zeshi Yue <609190542@qq.com>`（不重写历史，只影响
  `git shortlog` / `git log --use-mailmap`）。实测 `https://pypi.org/pypi/lbm/json` → 404，PyPI 上
  `lbm` 未被占用，包名无需注册改名。见 `docs/devlog/2026-10/2026-10-30.md` e-2026-10-30-02。

### Added
- **0.66 mm × 150 s 腿（T783）：3D 与 ax 的 park6 残差是 1 mm 网格的离散化，不是格式级物理差**（2026-11-20）：150 s 等深度下 1.0 mm 的 3D 对 ax 是 `TS_center` +9.476 K / `X` +4.120 pp，同一条腿收到 `dx = 0.66 mm` 后变成 **−6.474 K / −0.931 pp**（`TF_center` +9.546 → −6.559 K、`TS_surface` +17.118 → −10.836 K）——符号翻转；三条量的零交点落在 `dx ≈ 0.72…0.80 mm`（0.798 / 0.723 / 0.792），是干净的 O(`dx`) 行为，说明两格式收敛到同一条连续极限。旧行为 → 新行为：此前把 +9.5 K / +4.1 pp 当「内部储热真实差」并列了三个格式候选（OI-11），现在归因改为 3D 离散化、三个候选全部不需要动，OI-11 按 C-06 关闭。仍然成立：表面温度在任何单一网格上都不可判（1.0 → 0.66 mm 变 27.95 K ≈ +82 K/mm），ax 侧无法对齐加密（1.0 → 0.5 mm NaN）。退役条件：出现 dx ≤ 0.5 mm 的两侧同网格复跑。README §8.88、devlog `e-2026-11-20-04`。
- **0.66 mm × 150 s 腿（T783）：1 mm 上的 3D−ax 球心差也是离散化**（2026-11-20）：`_tmp/T783_3d150_dx0p66_open.yaml` → `runs/_mesh_open/T783_3d150_dx0p66`，2.9 M 格；第一版在 t = 124 s（step 50,000）写第 6 帧 ckpt 时因**磁盘满**崩（`OSError: [Errno 28] No space left on device`，2.9 M 格单帧 ≈ 1.08 GB），CSV 完整后删 `ckpt/`（6.5 GB）腾挪，并按 `checkpoint.interval: 1e9` 重起 v2 腿跑满 150 s。t = 124 s 三代表（等深度 0.1615 / 0.1629 m，ax 1.0 / 3D 1.0 / 3D 0.66）：`TS_center` 409.061 / 415.866 / **403.720** K（3D−ax 由 **+6.81 翻成 −5.34 K**）、`TF_center` 410.233 / 417.125 / 404.812、`X` 1.2881 / 2.9102 / **0.9607 %**（+1.62 pp → **−0.33 pp**）、`TS_surface` 586.493 / 605.434 / 572.457（表面列仍不可判，§8.86）。⇒ **格式级热差没有证据**，1 mm 上的 3D−ax 残差主要由 3D 离散化造成；OI-11 的三候选（气侧容量口径 / ax 面通量 `h = 2k_g/dx` / 标量输运算子）降级为「不需要动」，等 v2 跑满 150 s 后关闭。旧行为 → 新行为：此前把 +10.6 K / +4.5 pp 当「内部储热真实差」并列出三个格式候选，现在归因改为网格；退役条件：v2 的 150 s `TS_center` 若重新变正且 > ±3 K。README §8.87、devlog `e-2026-11-20-03`。
- **开盒加密重导（T879 30 s，`dx` 1.0 → 0.66 mm）：1 mm 上的表面温度不是收敛量**（2026-11-20）：`_tmp/T879_3d30_dx0p66_open.yaml` → `runs/_mesh_open/T879_3d30_dx0p66`，2.9 M 格 / 12,000 步 / 约 70 min；`TS_surface` 491.501 → **458.971 K**（≈ +96 K/mm），3D−ax 表面差由 **+18.6 K** 翻成 **−14.0 K**，而 `TS_center` 只差 0.003 K ⇒ 表面读数在 1 mm 上无判决力（ax 侧无法对齐加密，L18），后续判据改用球心/同位转化率/物种积分；OI-10 关闭。退役条件：无。
- **150 s 圆管腿 `runs/_tube/_fw150_b1`：L19「方盒≠圆管」实测出局**（2026-11-20）：`_tmp/T783_3d_tube150_b1.yaml`（`configs/_tube/_fw30.yaml` 的 150 s 版）60,000 步 / 10.1 MLups / 约 85 min，等深度采样下 3D 圆管与 3D 方盒只差 **0.8 K（表面）/ 1.1 K（球心）/ 0.41 pp（X）**，而两者与 ax 都差 **+17.93 / +12.63 K / +4.53 pp** ⇒ 换掉支撑几何（四面平壁 → 单面圆管壁）不改变残差，L19 的「周长 212 vs 166 mm、+27.7 %」不能再当解释；残差转入 OI-11（气侧容量口径 / ax 面通量 h 口径 / 标量输运算子）。自检：定温壁 177,600 格漂移 1.955e-05 K、孔径 26.565 mm（6.49 % 一格）。退役条件：无（读数归档）。
- **等深度采样的 30 s ax 腿配置 `configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe30s_eqdepth.yaml`**（2026-11-19）：原 `..._probe30s_judge.yaml` 的两个「surface」采样点都落在 `z = 0.162 m`（k=162，球面内 0.7 mm、固相），而 3D 腿的 `TF_surface` 在 `z = 0.1629 m`（k=163，球面外 0.8 mm、气相）⇒ 旧表把「固相格温度」与「气相格温度」当同一物理量相减，读出 `TF_surface` 3D−ax = **+49.9 K**。改到同格心（0.1615 / 0.1629）后 ax 自己从 430.005 → **469.269 K**，等深度下 3D−ax 只剩 **+10.64 K**（圆管）/ **+9.24 K**（方盒），`TS_surface` 不受影响（+0.001 K，3D−ax = +11.75 K）。同一轮在新树重跑 3D 圆管 30 s，与归档腿**逐位相同**（`TS_surface` 431.55684359、壁漂移 1.955e-05 K、孔径 0.026565 m）⇒ 定温壁走 `is_fixed_wall` 分支、`_apply_solid_interface_flux` 明确排除（`src/LBM/LBM3D/_evolution.py:1197-1199`、`:1220`、`:1227`），B1 修不到它。退役条件：无（配置与读法长期有效）。
- **`tests/core/test_pyro_mass_source_unit_book.py`：钉住「drho 是格子增量、气相 dS 是物理 kg/m³」这本账**（2026-11-19）：`gasState` 打开时 `pyro_lattice_increment` 做 `drho_phys / rho_phys` 折算，所以 `Σdrho / Σ气相dS` 天然等于 `1/rho_g`（park6 T783 归档帧实测 1.6674），曾被我读成「3D 凭空多注入 67 %」。门有三条腿（ON 逐格闭合 max rel 2.9e-6、ON 时比值必须 ≠1、OFF 时恒等），2 passed；变异测试把 `_pressure.py:149` 的分母乘 2 会让 ON 腿红。`drho` 在流动碰撞核里被清零（`_evolution.py:407` 等三处），所以夹具用自写 kernel 直接调 `update_dS`/`_rho_phys` 读，不能 `step()` 之后读。
- **`scripts/experiments/park6_equal_conversion_compare.py` + 两张同位转化率表**（2026-11-19）：把 `X(t)` 反查成时间再读表面/球心温度，150 s 窗口 `max |ΔTS| = 6.75 K`（同刻对照 24.60 K），300 s 窗口 X ≥ 0.4 重新张开到 +41…+82 K；并读出「同位转化率下 3D 球心反而冷 6.5–22.5 K」。产出 `tests/docs/experiments/park6_3d_2026-11-01/equal_conversion_{150s,300s}.md`，devlog `2026-11-19.md` e-2026-11-19-03。
- **三维面元簿记的 A/B 工具与数值基准**（2026-11-05）：`scripts/experiments/compare_plic_area_ab.py`
  （两臂采样序列对照 + CSV）、`scripts/experiments/check_plic_area_book_3d.py`（旧 MC 簿 vs 精确
  patch 簿的逐格覆盖/误差统计，无覆盖即 exit 2）、`scripts/experiments/report_lbm_progress.py`
  （从运行日志取 MLUPS / ms·步⁻¹ / 步·秒⁻¹，兼容 UTF-16 日志，无窗口即 exit 2）；算例
  `configs/park_open_3d_ab10.yaml`（`park_open_3d` 的 10 s A/B 臂）与
  `configs/park_open_3d_prod.yaml`（生产腿：只把日志间隔 100 s → 2 s，其余同 `park_open_3d`）。
  读数：614 400 格上旧簿 **25.2 % 切格零面积**、单格误差中位 59.5 %；A/B 到 10 s 时中心固相温度
  +7.5 %、`char_S` 15.2×；843 370 格吞吐测到 **CUDA 10.71 MLUPS vs CPU 4.57 MLUPS（×2.34）**。
  生产腿（`park_open_3d_prod`，GPU，45 s / 614 400 格）`rc=0`、墙钟 56.5 min、中位 8.96 MLUPS，
  末态 `char_S` 4.57e-6、挥发分全部离开域；其 10 s 读数与 A/B 新臂逐位一致。
  见 `tests/docs/experiments/park6_3d_2026-11-01/README.md` §7.19–§7.21。
- **Park3 六温扫描：Park 2010 Table 10 六反应在 633–879 K 的探索性跨温观测**（2026-10-30）：
  六档炉温都有成功运行记录（`returncode=0`，`dt=2.5e-3 s`，CPU 单线程），但各温度运行源码快照并非完全一致，且部分 dirty diff 未保存；本记录不足以把跨温差异因果归于反应网络，也不足以作为全温段同源验证。新增 `park6_tscan_report.py`（从已保存指标生成 CSV/Markdown 表，不重新计算指标或生成曲线图）。记录的 park6/旧 model-3 `t50` 比值为 `1.066/1.044/1.042/1.043/1.043/1.040`；失重 RMSE 数值仅描述现有异树运行结果。性能数据勘误指出，早期性能数字无法由当前提交链复核，已撤回。见 `tests/docs/experiments/park6_tscan_2026-10-30/README.md` 和 `docs/devlog/2026-10/2026-10-30.md`。
- **Park3 六反应（Table 10 发表值）在最新求解器上的 879 K 重跑**（2026-10-30）：
  物性、几何、辐射、边界全部沿用 `configs/park3_ofaligned_2026-10-28/`（按 OF 对齐），只把
  `chemicalProperties.reactions` 换成 R1..R6 + `D0_drying`，`R6 tar → gas` 直接用发表值
  `A = 4.28e6 s⁻¹`（不再用 `park_open` 时代的 ×0.05 = `2.14e5`）。生成器
  `scripts/experiments/build_park6_ofaligned.py` 断言"恰好替换一次"，剥掉 reaction/name/输出
  路径后与 base 逐项相同；`run_park6_ofaligned.py` 串行跑腿并记录 git head/dirty；
  `park6_ofaligned_analyze.py` 出指标与图。读数（879 K，同树 `e85c1df8`，窗口失重 0–360 s /
  温度 1.02–310 s）：park6 t50 120.5 s、X@100 40.4 %、终态失重 82.1 %，失重 RMSE 4.79 pp、
  中心温度 RMSE 22.15 K；同树 model-3 为 116.1 s / 42.5 % / 81.5 % / 5.85 pp / 32.26 K；
  OF ax 为 128.5 s / 39.2 % / 80.8 % / 3.79 pp / 23.69 K。结论：旧 ×0.05 标定不必要（发表值
  稳定且更接近实验）；879 K 换网络几乎不改失重曲线 ⇒“高温偏快”不在反应侧，但**热失控时刻**
  被显著修正（中心温度穿过 700 K：park6 255.0 s、同树 model-3 243.1 s、OF 257.6 s、实验 258.6 s）；
  同树基线必须重跑（previous→m3latest 中心温度 RMSE 35.01→32.26 K）。可视化
  `visualization_T879.{png,pdf}`（四面板）。见
  `tests/docs/experiments/park6_ofaligned_2026-10-29/README.md` 与
  `docs/devlog/2026-10/2026-10-30.md` e-2026-10-30-01。**只测了 879 K，其余五档未跑。**
- **ax 辐射吸收支撑集（`radiationProperties.bandSupport: shell|particle`，默认 `shell`）**（2026-10-29）：
  `deposition: band` + `bandEnergyBook: continuous` 时，吸收功率落在哪些格子可选——`shell`=历史截断
  （只有 `d ≤ bandThickness` 的格子参与）、`particle`=整颗固相按同一 `a_s·exp(−a_s·d)` 剖面参与。
  吸收总量不变（`gain = 1 − exp(−a_s·λ)` 与 support 无关，`sum(w)=1`），因此只隔离"穿透深度"；
  默认路径逐位不变（门：`tests/core/test_radiation_continuous_book.py`、
  `tests/core/test_radiation_deposition_flag.py`）。879 K/100 s A/B：`particle`（配历史 cell 权重）把
  中心 448.5→474.0 K（OF 471.7）、表面 742.8→642.8 K（残差 +132→+32 K），但转化率 42.5→33.8 %
  （OF 39.2 %）⇒ 温度两端靠拢、转化更远；`particle`+`solid` 权重塌到 0.1 % 转化 ⇒ 两个候选都只作为
  诊断口径，**不翻转任何默认**；残余差异定位到相间/气相分配。见
  `tests/docs/experiments/park3_modelterm_probe3_2026-10-29/README.md` 与
  `docs/devlog/2026-10/2026-10-29.md` e-2026-10-29-03。
- **ax 辐射带内权重（`radiationProperties.bandVolumeWeighting: cell|solid`，默认 `cell`）**（2026-10-29）：
  `deposition: band` + `bandEnergyBook: continuous` 时，带内 `G·A` 的分配方式可选——`cell`=历史口径
  （按格体积，薄切格 `dT/dt ∝ 1/f`，实测展布 295.8×）、`solid`=按吸收固相体积 `V·f` 分摊（总功率不变，
  展布 1.278×）。默认路径逐位不变（门：`tests/core/test_radiation_continuous_book.py`）。
  879 K/100 s A/B：`solid` 使转化率 42.5→1.4 %、带内最高温 878→633 K，两极端均不等于 OF ⇒
  **只作为候选/诊断口径，不翻转默认**；缺的是穿透深度（P1 式分布），见
  `tests/docs/experiments/park3_modelterm_probe2_2026-10-29/README.md` 与
  `docs/devlog/2026-10/2026-10-29.md` e-2026-10-29-01。同轮把 species D(T) 从待测清单移除：
  D ÷/× 6.375 后固相质量差 ≤1e-6、探针温度差 ≤2e-3 K。

- **ax park3 macro-TGA presets: porosity evolution ON** (2026-10-27): the six baseline_band cases, the bandcal preset and the two leak_low cases now set initialCondition.solid.porosityEvolution: true; the solid fraction follows the reacting mass (0.600 -> 0.3595 at 100 s, 879 K) so k_eff / exchange area / band area shrink with the particle. A/B: X@100 49.3 -> 42.0 % (OF 39.2, exp 33.0), centre 845 -> 612 K at 185 s (OF 610 K). See docs/devlog/2026-10/2026-10-27.md e-2026-10-27-01.

- **ax 多孔流场验证模块（darcy/darcy-high × Brinkman 闭式）**：仪器
  `scripts/experiments/ax_darcy_pipe_profile_verify.py` 三模式——模式 A 主矩阵
  （lane × λR{0.05..30} × nr{8,12,16,24}=48 腿，预注册判据 V1–V5：有限性/同口径幅值
  bulk/bulkT/剖面 L2 收敛/lane 差/稳态）出 fig1–5；  模式 B `--fields` 采 nr=32（`--fields-nr` 可调）十二腿
  vz/rho 2D 场，出「流场+界面曲线」配套图 fig6–11 与 A22 带密度场对比 fig12；
  模式 C `--dc-ladder` 阻力梯级（每档 g 按 plug 目标自动抬升）出 fig15。
  结论：两 lane 均合理、适用域分层（λR≲3 等价；A22 带 default 轴行密度塌陷、
  darcy-high 精确守恒）；park 木球床生产点 λR≈12.7 落带内 ⇒ 生产 config 挂
  darcy-high 组合道的量化依据。`--lam-rs` 极端阻力延伸实测 default 失效边界
  β≈4（Dc_SI≈1e8，轴心 41.8× 过冲）、β≥40 NaN。`--fields-accel` 压差扫描归因
  1e10 档剖面锯齿：float32 噪声底为主因（g×100 后内部行 L2 2.47%→0.10%），残余
  ~1.07% 在近壁一格。`--dc-ladder` 识别 darcy-high 阻力饱和值：**bulk 无饱和**
  （Dc_SI 1e9→1e13 跨 4 个数量级 bulk/plug=0.9977 逐位不变，顶档步数加倍逐位
  稳态）；剖面（格心）灵敏度饱和在 Dc_SI≈1e9（δ≈0.07 格，连续介质解在格心上
  即 plug，属可观测性极限）；物理红线 **δ=1 格 ⇔ Dc_SI\*=1/(ε·DX²)=5e6 m⁻²**
  （β=ν、λR=nr、与 nr 无关），生产点 4e6 在红线内侧 ~20%（δ≈1.1 格）；λR 钉定
  加密（nr=16→256）内部行 L2 0.13%→0.02% 单调、bulk→0.9995 ⇒ 极端档剖面误差
  是网格分辨率现象而非 lane 缺陷。报告
  `tests/docs/experiments/ax_darcy_pipe_profile_verify.md`，
  数据/图在同目录 `data/`、`figs/darcy_pipe_verify/`。

- **JSON→YAML 人工编辑流程**：新增文档说明 `json2yaml case.json case.yaml`，生成带来源信息、默认保护已有文件的 YAML，供用户查看和编辑；`lbm --emit-yaml` 也可完成转换。

- **ax 压力演化（`basic.pressureEvolution`，默认 OFF）**：把绝对压力 `p` 与真实气相密度
  `rho_g` 解耦成两个物理量，取代每步全局 Poisson 投影。密度基 LBM 的 `rho` 本来就是压力变量、
  连续性本来就是压力方程（已由 streaming 显式积分），本模式按物理单位**公开**它：
  `p_abs = P0 + k(rho−1)`（**仿射映射**，斜率 `k(i,j) = rho_g(i,j) u_ref²/3`，
  `rho_g = p_abs/(R_mix T)` 用**局地** T、`u_ref = dx/dt`；`p_abs = P0·rho` 是错 6 个量级的
  旧口径，冻结 `T_ref` 的斜率同日在热厚颗粒腿上暴露为 2.0–2.9× 的斜率场，一并修掉），
  再用 EOS 给出**真实气体密度**
  `rho_g = p_abs/(R_mix T)`（1/T 的 2.4× 落在 `rho_g` 上，不压在只能容 1e-2 的格点载体上，
  `_rho_phys` 改读它）；化学反应与物种浓度按**真实 ρ** 记账（`_ax_conc_nonfix` 乘
  `λ = rho_real/rho_lattice`，`dS` 因此是 kg/m³，稀缺钳制与生成焓伴随项分母同步换真密度）；
  并给质量源补动量半边：`basic.pressureSourceMomentum`（默认 ON）让产气注入携带当地速度
  `w(1+3e·u/θ)`。每步 1 个 kernel、无椭圆求解、无迭代次数（新模块
  `src/LBM/LBM_ax/_pressure.py`）。armed 需 `flowProperties.gasState`（`referencePressure`
  必填；`referenceTemperature` 可选、只作 audit 刻度）+ 温度模块、与
  `basic.pyroVolumeProjection` 互斥、仅 ax/2D；OFF 路径逐位不变（injector 静态分支 + seed/静止门复跑）。
  先试的「给 p 单写低马赫显式方程」版本被实腿否证（无化学 400 步 `p_abs` 跑到 7.9e10 Pa），
  已删除并在 docstring/设计文档 §2.1 留台账。设计 `docs/design/ax_pressure_evolution.md`（§10 热厚颗粒
  实验与「产气在压强通道里天生不可见」的机制），读数
  `tests/docs/experiments/ax_pressure_evolution.md`（压力门 14 + 化学真实ρ 3 + 加载期 4 +
  2D 6 = 24 passed；相关回归 6 文件 61 passed / 13 deselected，2D/契约 4 文件 17 passed；
  实腿 1200 步 ON/OFF 逐位相同）。
- **热厚颗粒热解动画驱动** `scripts/experiments/ax_thick_particle_pyro_gif.py`：读真实 ax 腿
  （缺省 `configs/thick_particle_ax_dt5e4_pyro_on.yaml`），每帧用一个独立诊断 kernel 读
  `TF_S`/`rho`/`rho_g`/物种/`drho`（不改内核语句序，R34），Pillow 拼 GIF；`--window` 裁剪、
  `--hot-ic/--wall-t/--inlet-t` 诊断覆盖、出口自动开 `openZScalarBC`（否则开放面是永久冷阱）。
  999 步读数：`p_abs` 动态压 2.2e-3 Pa、`rho_L` 1.00074–1.00173、`drho ≤ 3e-6`、
  `u_max` 0.049→0.010 ⇒ 产气走 `rho_L` 与注入动量，压强通道干净。GIF
  `runs/ax_thick_particle_gif/ax_pyro_fields.gif`。
- **平面 2D 压力台账（同 `basic.pressureEvolution`）**：把 ax 已交付的 p / rho_g 算式抽成
  **唯一一份** `src/LBM/common/_pressure_ledger.py`（`ledger_p_abs`（仿射）/
  `ledger_pressure_scale` / `ledger_rho_g` / `ledger_source_weight`，R13 同角色同算术），
  平面 2D 用新外壳 `src/LBM/LBM2D/_pressure.py` 接上：`p_abs = P0 + k(rho−1)`、
  `rho_g = p_abs/(R_mix T)`、`div_u` 只作诊断；质量源的四个
  `drho` 注入站点（AB/MRT/ET/AA 分派）统一携带当地速度 `w(1+3e·u)`（θ=1）。仅 AB 流送
  （AA/ET 带键响亮 raise）、需 `flowProperties.gasState` + 温度模块、与投影互斥；默认 OFF，
  OFF 路径与历史 `step` **逐位相同**。新门 `tests/scalar/test_pressure_evolution_2d.py`
  6 passed（含「斜率逐格随局地 T」）。读数 `tests/docs/experiments/ax_pressure_evolution.md` §8。

- **736 K 经典热解腿的现代格式复现配置**：
  `configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_mbal.yaml` = 旧
  `..._h300_kt.yaml` 的 1:1 迁移副本（仅把已退役的 `thermalPropertiesSolid.solidCp/solidCond`
  搬进 `chemicalProperties.species.<n>.thermal`，其余字节不动；gasState 与
  `pressureEvolution` 由探针注入，便于与旧腿逐位对读）。配套探针
  `scripts/experiments/ax_projection_off_gas_mass_balance.py` 新增 `--no-birth-enthalpy`
  归因开关。读数：新格式（pressureEvolution ON、投影 OFF）从 305 K 冷启在 736 K 壁下跑到
  t≈255 s（产气 4.03e-3 格点质量）后 NaN；去掉伴生焓后同格式跑满 600 s 全稳定
  （`prod_lat=4.3004e-3`、`u_max=0.0586`、`T=722–748 K`、`drho_max` 峰值 1.73e-2）
  ⇒ 失稳主因是生焓闭合的「反应–放热–更热–更快」正反馈，而非产气质量注入或仿射压力映射。
  报告 `tests/docs/experiments/ax_projection_off_gas.md` §5。

- **ax OF 物性对齐通道**：`thermalPropertiesFluid.conductivity: {type: eucken}`（Eucken 气相导热，
  `k = mu*Cv*(1.32+1.77*R_s/Cv)`，内核逐格 mu 由物种质量分数加权；宿主镜像
  `src/LBM/LBM_ax/_eucken.py` 提供 NASA7 质量基 cp 与 CFL 参考界）、
  `flowProperties.viscosity: mixture` + `chemicalProperties.species.<n>.viscosity`
  （constant / sutherland / `dynamic: true`）、`diffusitivity.type: Schmidt`
  （`D = nu(Tref)/Sc`）、`thermalPropertiesFluid.capacity: NASA7`（质量基 `Cp/Ru/M`；
  核内乘 R 不除 M，契约由门锁死）。旧 checkout 的未合并实现逐 hunk 重生；species
  黏度/扩散率缺值改为响亮失败（不再静默默认）。
- **Park macro-TGA 六温度 OF 物性对齐扫描**：`benchmarks/park3_ax/tscan_oflatt/`
  （633–879 K，`darcy: 2.5e6` 保持，endTime 633→1500 / 688→1200 / 736→800 / 783、831→600 /
  879→500 s）。结论：终态转化率与 OF 差 ≤ 2.2 pp，时间尺度快 1.4–2.0×，879 K 在 t=30 s
  发散（弱可压载体体积源过载，列入 operable envelope）；736 K 归因控制腿显示 mu/kappa/cp
  各 < 5 s、边界辐射单项 160 s。三方参考数据集
  `tests/docs/experiments/data/park_macro_tga_reference.csv`、对比脚本
  `scripts/experiments/compare_park_macro_tga_scan.py`、报告
  `tests/docs/experiments/ax_macro_tga_ofprops_scan.md`。

- **darcy-high 高阻力道 × 压强-密度解耦格式的组合覆盖（）**：这两条线此前
  **从未同时**出现在一个算例或一条门里（`tests/axisym/test_ax_darcy_high.py` 只测阻力道、
  `tests/axisym/test_ax_pressure_evolution.py` 只测压强台账）。新增门
  `tests/axisym/test_ax_darcy_high_pressure_evolution.py`（快道 5 条，**5 passed in 268.19 s**， 当前树），
  钉住四件事：① 两个开关可同开且互不排斥（`_check_darcy_high_admissible` 从不看 `_pres_on`）；
  ② 高阻力真生效（生产 DX/DT/μ/porosity 下 5 步后 |u_z|max 经典道 3.53e-2 vs 高阻道 6.56e-5，
  差 540 倍；β = eps·ν_lu·D_lu = 1800 vs 0.075）；③ 注入增量走**唯一一本密度簿**
  `drho/(rho_lat·P0/(R·T))`（判据随 `31a02eaf` 的收簿从「台账 rho_g」翻过来：台账公布的
  `rho_g` 现在只是读数，与那本簿在 rho_lat=1.5 处差 1.5 倍 ⇒ 门钉住两本账必须分清）
  且**注入动量账在高阻力道里失效**
  （β=1800 时碰撞后速度已被压到 ~1e-8，开/关给出同一格点状态）；④ 被困产气只能堆在格点载体里
  （源格 rho 1.002165 vs 经典道 0.991956，方向相反）而 p_abs 只动 3.2e-5 Pa
  ——**压强台账是读数，不是泄压**。新增配置
  `configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_mbal_dh6e10.yaml`
  （母本同参数副本：阻力道 `darcy-high` 6e10 + `dragSeedCompensation: true` +
  `pressureEvolution`/`pressureSourceMomentum: true` + `pyroVolumeProjection: false`）；
  探针 `scripts/experiments/ax_projection_off_gas_mass_balance.py` 加
  `--porous-model` / `--darcy` 两个开关，让对照臂共用一份配置。
  读数 `tests/docs/experiments/ax_T736_darcy_high_rhop.md`。
- **ax 高阻力 + 产气在解耦格式下的实测腿（）**：6e10 + 产气在
  `basic.pressureEvolution` 格式下**能跑满**：开 `basic.pyroMassSourceEnthalpy` 跑到 t=300 s、
  关掉跑到 t=600 s，四条腿（6e10 / 2.5e6 × 生焓开/关）全部有限，产物与经典 2.5e6 腿差 +4.5 %
  （produced 4.197261e-03 vs 4.014944e-03）。
  **归因更正**：「t≈185 s NaN」这条读数绑定的是**密度簿收成唯一一本（`31a02eaf`）之前**的树
  （archived `p = P0·rho` 口径 + 生焓伴随项在 736 K 放大 2.16×），收簿后炸点消失
  ⇒ 炸的是**密度簿不一致**，不是 6e10 的阻力墙。
  **但「能跑」≠「可信」**：6e10 腿是**靠载体超标 129 %** 活下来的（`rho_lat` 峰值 2.29，
  弱可压只容 Δρ ~ 1e-2），而 `p_abs` 全窗只动 9.4 mPa ⇒ **载体健康度必须读 `rho_lat`，
  不能读 `p_abs`/`rho_g`**；6e10 的载体容量墙（`D_lu ≤ c_s²/(eps·ν_lu) = 11.1` ⇒
  `D_c ≤ 1.1e7 m⁻² @DX=1e-3`）原样还在，解耦格式**没有**新增泄压通道（`p_abs`/`p_div` 只被读出，
  旧补救 `basic.pyroVolumeProjection` 与解耦互斥）⇒ 6e10 的**定量精度仍无参考解可对标**。
  新增可跑配置 `configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_mbal_dh6e10_nb.yaml`
  （关生焓的 600 s 腿）。
  读数 `tests/docs/experiments/ax_T736_darcy_high_rhop.md`。
- **736 K 家族的五条新腿（）**：`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_{ctl,ngs,ngs_nb,ngs_dh,ngs_dh_nb}.yaml`
  ——把…22 那批实测从临时脚本搬成可复现的算例（此前只有工作树里的副本）：
  `ctl` 对照腿（`basic.pressureEvolution` **缺席** ⇒ 只改 arch/输出目录，用来把「武装台账」
  与「换 arch/格式」分开）、`ngs` 新格式完整热解腿（`pressureEvolution: true` +
  `gasState.referenceTemperature: 305` + `arch: cuda`）、`ngs_nb` 同上但关掉
  `basic.pyroMassSourceEnthalpy`、`ngs_dh` 把阻力道换成 `darcy-high`（系数仍 2.5e6 ——
  本腿比的是阻力道的算法口径，6e10 的腿是 `..._kt_mbal_dh6e10.yaml`）、`ngs_dh_nb` 两条因果分开用。
  两处顺带修正（**不改物理**，只让文件说的和跑的一致）：① 四条腿的 `basic.name` 之前重名
  （都叫 `..._kt_ngs`），现在每条腿用自己的名字；② 两条 darcy-high 腿的
  `basic.dragSeedCompensation` 之前钉 `false`，但 `arm_darcy_high_lane` 会把导出阻力速度口径
  武装成 `true`（`load_axis_closures` 先、`initialCondition.solid.porousModel` 后 ⇒ 后者赢），
  那个 `false` 既无效又误导 ⇒ 按门
  `tests/core/test_ax_unwired_knob_seals.py::test_every_campaign_leg_pins_the_drag_convention_it_ran`
  的规则改成 `true`（darcy-high 钉 true，其余腿钉构造缺省）。
  读数 `tests/docs/experiments/ax_T736_darcy_high_rhop.md`。
- **3D 体积投影（`basic.pyroVolumeProjection`，默认 OFF）**：把 ax 已交付的「产气体积由投影
  经开面带走」机制移植到 3D，新模块 `src/LBM/LBM3D/_pyro_projection.py`
  （`LBM3DPyroProjection`）。链路：demand prepare（residual `d = drho − div(ρu)`，3D 6 面 /2；
  source `d = drho [+ρ·dT/T]`）→ Jacobi `div(ρ∇φ) = d`
  （`φ_new = (rr·Σφ_nb − d)/(6·rr)`，`rr = max(ρ, 0.05)`，开面 Dirichlet `φ = 0`）→
  位移 `du = α∇φ`。接线在 `src/LBM/LBM3D/_evolution.py` 的 `step`（`ab_step_fluid` 前后
  各一段，均在 `ti.static(self._pyro_proj_armed)` 内 ⇒ 未武装算例的内核语句序列不变），
  checkpoint 存取在 `src/LBM/LBM3D/_io.py`；loader 的 3D 臂在
  `src/LBM/config/_config_loader.py`（键族早已登记在 `_BASIC_KEYS`，本条只补消费路径）。
  **与 ax 的必要偏差（登记）**：ax 的半权重位移质量账 `−1.5ρ(u·du) ≠ 0`（ax 读存过的 ρ，
  无害），而 3D 的 `_ab_macro_flow_sparse` 要**重新求和** F_comp ⇒ 3D 改用**标准 Guo** 位移
  `ΔG = w·ρ·[3(e·du) + 9(e·u)(e·du) − 3(u·du)]`：`ΣΔG = 0` 精确、动量账 `ρ·du`
  ⇒ 恢复出的速度正好加上 `du`。setter 对非法组合**响亮拒绝**：expansion 无温度场、
  mobility（未移植，需 3D Darcy β 约定）、多孔、非 AB 流送、闭域（无开面可泄体积）、
  周期面、`iters < 1`、demand 非法、`α ∉ (0, 1]`。
  门 `tests/flow/test_lbm3d_pyro_projection.py`（7 条 setter 拒绝腿 + 武装闭炉冒烟腿：
  8³ AB-BGK、`bc = [wall]×5 + [outlet]`、`iters=20`、20 步后 rho 有限 `[1.0000, 1.0000]`、
  `|v|max = 5.17e-18` + 质量账 `ΣΔG = 0` + 动量账），与
  `tests/misc/test_no_shadowed_definitions.py` 同跑 **13 passed in 664.49 s**
  （，`.venv`，本机）。日志 `docs/devlog//.md` e--7。
- **ax darcy-high × 无生焓的 T 扫描（633–879 K，5 条新腿）**：`configs/park_macro_ax_m3_T{633,688,783,831,879}_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml`（在 T736 家族成员上只关 `basic.pyroMassSourceEnthalpy`；`basic.pyroVolumeProjection: false` 显式钉死，与 `pressureEvolution` 互斥）。读数由脚本生成：`scripts/experiments/ax_ngs_dh_nb_tscan_readings.py`（读 `runs/sampling_axT<T>_ngs_dh_nb/*.csv`，自证「初始中心木密度 = 630.0 kg/m³」与「跑满 800 s」两条判据）。报告 `tests/docs/experiments/ax_ngs_dh_nb_tscan.md`（⚠ 横幅：六条读数都是**工作区**运行、不是绑提交的读数；T736 锚点跑在 00:24–00:48，早于 `31a02eaf`；633/688 K 在 800 s 仍是**时间截断**而非收敛）。物理读数：木头只在 T ≥ 736 K 烧完（wood_center → 0 kg/m³），唯一过冲是 736 K 的 TS_center 峰值 750.09 K @ 460 s（比壁温高 14.1 K）。
- **darcy β 敏感性的三个脚本从 `_tmp/` 搬进仓**（R68：报告引用的脚本不能只活在 gitignore 的 `_tmp/` 里）：`scripts/experiments/ax_dh_beta_sweep.py`、`ax_dh_beta_sensitivity.py`、`ax_peak_track_plot.py`；报告 `tests/docs/experiments/ax_darcy_beta_sensitivity.md` 的脚本引用与树绑定横幅同步更新（原引用的 `0e04b1a5` 在**任何分支上都不存在**，已改成「工作区读数、重跑前不得当结论」）。

### Changed

- **`flowProperties.eos` 改名：`ideal_gas` → `compressible`（）**。取值改为
  `compressible | incompressible | vanderwaals`，与「可压缩 / 不可压缩」语义对齐——旧 `ideal_gas`
  旗标并不闭合 `p = ρRT`，它只选「平衡态乘 ρ + 动力黏性支」对「定密度」。`FLUID_STATE_EQUATION`
  新增 `COMPRESSIBLE = 0`，`IDEAL_GAS` 保留为 IntEnum 别名（同一成员、数值不变 ⇒ 轨迹不变）；
  YAML 里的旧拼写 `ideal_gas` / `weakly_compressible` 仍可加载，但每进程一次性告警点名。
  127 份 configs + 47 份 benchmarks + 41 份 `examples/**` 配置 + `build_case` 默认值的 token
  已同步改名。
- **eos 改名收尾（）**：补齐上一轮漏掉的声明点——`build_case` 默认值
  （`_case_factory.py`）、`examples/**` 39 份配置、`examples/config_template_3D.yaml`、
  `tests/correctness/*.yaml` 与 `docs/LBM_TOOLBOX_PLUGIN*` 示例；2D `description_flow` 横幅不再
  手写 `weakly_compressible`（并把 `vanderwaals` 从误报的 `unknown` 修正），与 3D 一样打印
  `FLUID_STATE_EQUATION(...).name.lower`。新门
  `tests/misc/test_case_factory.py::TestBuildCaseEosSpelling`（canonical / 无 legacy 告警 / 活性腿）
  与 `tests/core/test_flow_info_eos_label.py`（2D/3D 对三个 flag 打印同一名字）。
- **ax 固相物性口径**：`thermalPropertiesSolid.solidCp` / `solidCond` 退役（加载期
  `ValueError` 点名迁移位置），固相 cp/k 改由
  `chemicalProperties.species.<name>.thermal.{capacity,conductivity}` 提供（仅
  `state: solid`）；只有 `capacity` / `conductivity` 为 `mixture` 时生效，非 mixture、
  未知键、非正值均响亮拒绝。
- **已裁决登记项修复两件（）**：① `_rho_phys` 的 scope docstring
  "exactly one site" 过期——重写为两点名（热解质量源 + DERIVED 流体扩散率的
  Eucken/C2 两个 physical 分支），惰性、内核零接触，门
  `tests/core/test_ax_unwired_knob_seals.py::TestRhoPhysDocstringHonesty` 钉住；
  ② 孤儿 `basic.pyroVolumeExpansion` / `pyroVolumeProjectionMobility`
  （主开关缺/假时曾被静默忽略）改为加载期 `ValueError` 点名配对，显式 `false`
  仍合法；门在 `tests/axisym/test_ax_pyro_projection_source_demand.py` 的
  loader 契约类（raise 三腿 + accept 孪生）。语料核查 0 份在役配置受影响。
- **3D `drho_cap` 退役（）**：`src/LBM/LBM3D/_core.py` 的 `self.drho_cap`
  由 `1e-4` 改为 `1e30`（与 2D 一致 ⇒ 无操作；ax 的 cap 早在 删除）。
  **旧行为 → 新行为**：旧的 `1e-4` 对称 cap 把闭炉产气腿的载体过载变成**静默节流**
  （整个反应源——dS / 热 / ρ 同比例——被压到 ~3.7 % 的燃烧率，report §20.1）
  ⇒ 现在让过载**响亮失败**（ρ → NaN）。**理由**：3D 体积投影落地后，注入体积由投影
  经开面携带走，压强载体不再过载，cap 的防护作用消失。**退役条件（已满足）**：
  3D `basic.pyroVolumeProjection` 可武装且闭炉腿 rho 有限
  （门 `tests/flow/test_lbm3d_pyro_projection.py`）。**未武装投影的闭炉算例会过载到
  NaN，这是预期行为**——物理上新生气体无处可去，算例应当武装投影或开面。
  依赖旧 cap 静默节流的归档腿**不再逐位可复现**。

### Fixed
- **2D/3D 固相 DERIVED 扩散率口径当日二次反转，定案"冻结表观分母"**：上午落地的
  矩阵密度口径（`rhos/solid`）当晚随 ax 侧 `d3692667` 一并退役——在役配置的
  `conductivity` 是**体相有效**导热率（Zuk Table 6 的 k=0.25 与 rho_app=630
  配对、OF 的 K 已含 (1−ε)），矩阵分母对体相有效 k 双重计数 (1−ε)（唯一在役
  3D 固体 DERIVED 腿 `park_macro_3d_688_p7cal.yaml` 的 α 会被压低 1.67×）。
  新口径 **α = k/(ρ_app,ref·cp)**：2D/3D 新增 `rhos_ref` 稠密场（两个 `_core.py`），
  `common/_shared_io.py::set_porous_solid` 在 IC 加载时从 `rhos` 播种冻结
  （`add_rho_solid` 是累加 ⇒ 多区播种收敛到正确的 t=0 总值），
  `common/_thermal_base.py::solid_diff_coefficient` 的 DERIVED 分支改读它。
  瞬时分母同样不可用：热解使 `rhos` 随 FIX 存量下降（879 K 腿实测 630→95.3），
  α 抬高最多 6.6×、颗粒提前变"热薄"。**活性门翻极性（R86）**：
  `test_2d/3d_derived_frozen_apparent_density` 钉「rhos 烧掉 80% 后 D 必须不动」
  +「改 solid D 必须不动」两个有牙负控（原矩阵密度腿极性反转、不删腿）。
  读数影响仅 `park_macro_3d_688_p7cal.yaml`（回到论文配对 1.6534e-7）；其余在役
  config 走 CONSTANT，逐位不变。详见
  `docs/audit/porous_thermal_formulas_review.md` 文首更正。
- **`park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dt15.yaml` 的 VTK 永不落场**：
  `outputControl.vtk.interval` 是 800.0 而该腿 `endTime` 是 600.0 ⇒ 除 step-0 外不写任何帧
  （`tests/misc/test_vtk_interval_cadence.py` 在 `1c8ed725` 之后判红，纯 `origin/develop` 树同样红）。
  改为 `600.0`（= 该腿自己的 `endTime`，与其 4 条兄弟腿 `interval == endTime` 的约定一致）。
  只影响 VTK 写盘节奏，**不改物理**。旧行为 → 新行为：`800.0`（不落场）→ `600.0`（t=600 s 落一帧）。
- **ax 736 K OF 对齐腿 t≈78 s NaN（回归 `b340dc07`）**：生焓伴随项的分母被换成
  `_rho_phys` 而分子仍是格子温度 ⇒ 2.16× 正反馈。改为混合增量
  `dT = (T_s − T_f)·drho_real/rho_real/TF_v_scale`；`_rho_phys` 收成唯一一本账（删掉
  `p_abs/(R T)` 第二本，该腿差 3.85 %）；显式 `unit: mole-based` 的 `deltaH` 改为
  load-time raise（缺省 J/kg 约定不变）。800 s 结果：te −5.7 %、X −0.7 %、char +2.6 %、
  Ts −0.6 %、Tc −23.2 %（容量簿待重锚）。

- **`app._log_drag_lane` 在 2D/3D 上必崩（）**：它用 `float(nu)` 取 `lb.visco`，
  而 2D（`src/LBM/LBM2D/_core.py:591`）与 3D（`src/LBM/LBM3D/_core.py:152`）把 `visco`
  存成 `ti.field(float, shape=)` ⇒ 抛
  `TypeError: float argument must be a string or a real number, not 'ScalarField'`
  ⇒ **任何 2D/3D 配置只要写了 `initialCondition.solid.porousModel: darcy|darcy-high`
  就在加载期崩掉**（ax 无事：`src/LBM/LBM_ax/_io.py:461` 存的是普通 float）。
  新增模块级 `_host_scalar(value)`（`float` → 0 维字段 `value[None]` → None）并改用它
  取 dx/nu/darcy。告警文案同时按格式分派：解耦格式下**不再**建议
  `basic.pyroVolumeProjection`（与 `basic.pressureEvolution` 互斥），改为说明
  「解耦格式不提供体积泄放、格点密度仍是唯一载体」并指向
  `tests/docs/experiments/ax_T736_darcy_high_rhop.md`。
- **单进程快道被一个测试模块打断（Ti runtime 被 teardown 杀掉）**：
  `tests/core/test_darcy_drag_lane_host_scalar.py` 的模块级 fixture 调 `ti.init`，又在
  teardown 里 `ti.reset` ⇒ `ti.reset` 把**会话级** runtime（`tests/conftest.py:59-81`）
  一起杀了，而 `conftest._ti_initialized` 仍是 True ⇒ 同一个 pytest 进程里后面任何自建
  runtime 的模块都在 `ti.field` 处抛
  `TaichiRuntimeError: Cannont create field, maybe you forgot to call ti.init first?`。
  实测：`pytest tests/core/test_darcy_drag_lane_host_scalar.py tests/core/test_eq.py`
  = **5 failed / 4 passed**（5 个 `test_eq.py` 用例全死），单跑 `test_eq.py` = 5 passed；
  `make test-fast` 是单进程 `pytest tests/` ⇒ 这 5 个红是本模块引入的（串行 runner 一模块一进程，
  反而看不出来）。修法：fixture 不再 `ti.init`/`ti.reset`，改用会话 runtime 并断言它活着
  （`ti.lang.impl.get_runtime`），走时序与改前一致。
- **ax `fluid_capacity` 的文档口径错了两个身位**：文档写「per CELL [J/K] = cp·rho·VOLUME」，
  实现返回的是 `cp_f(T)·ρ_L`（格点簿、**无**体积因子）⇒ 差 1/dx³ = 1e9。改成写明 LATTICE 簿，
  并写清 SI 体积热容要用 `_rho_phys = ρ_L·P0/(R T)`（`src/LBM/LBM_ax/_step_sources.py:94-103`）。
- **darcy-high 与显式 `dragSeedCompensation: false` 冲突时原来一声不响**：两个键都能 arm
  darcy-high 阻力道，但 arm 的时机不同（`porousMedia.model` 在 `run/runner.py:294`、basic 键在
  `:315`；`initialCondition.solid.<zone>.porousModel` 在 `:389`）⇒ 同一个显式 `false` 在不同
  声明路径下**有效约定不同**（前者 BARE、后者 DERIVED）。现在加载期响亮告警：点名两个键、说清
  哪条路径的 lane 赢、给出修法；**不改**任何物理（在库有 54 条配置撞这个组合，改行为会动既有读数）。
- **`_chemical.py` 的注释与公式脱节**：生焓伴随项已改成 `(T_s − T_f)·drho/rho`，但上方两段注释
  还写着旧的 `dT = T_s*drho/rho` ⇒ 同一段里两条互斥的公式。注释改齐（公式不动）。
- **`fluid_capacity` 的 docstring 还留着半句旧的**：写着「ONE definition for all **four**
  gas-side consumers … birth-enthalpy companion … DERIVED fluid diffusivity's denominator」，
  实测只有**两个活调用点**（LTNE 气相侧、气体反应热）—— 生焓伴随项读 `_rho_phys`（cp 要约掉），
  派生扩散率分母是 `cp_f·_rho_phys`（cp 与 ρ 分开）。改成 "ONE definition, TWO live callers"
  并加一句 订正（**只动 docstring，一行计算语句未碰**）。

### Removed

- **ax 流格式 / 标量闭合选择器删除：`basic.flowFormat` 与 `basic.scalarStreamMode` 认键即 raise**
  （2026-11-01）。**旧行为 → 新行为**：旧版两键仍被接受，但各自只剩一个合法取值
  （`flowFormat: strict`、`scalarStreamMode: 20`）。一个单选项选择器不是开关而是标签；现两键**删除**，
  出现即在 `load_basic_config` 抛 `ValueError`，文案点名 `basic.<key> was removed: <理由>. Delete the
  basic.<key> key from the config.`；`build_case` / `initialize_lbm_solver` 的 `flow_format=` 参数一并删除
  （传即 `TypeError`）；ax 只读属性 `strict_flow`（= `streaming_model != SLBM`）取代 `_strict_flow`，
  `set_strict_flow` / `set_guo2009_flow` / `set_scalar_stream_mode` 删除，`set_plain_flow` /
  `set_zhou2008_flow` 保留为恒抛 `ValueError` 的墓碑（R14）。**理由**：死选择器 = 静默贴错格式标签——
  脚本实际跑在 strict 上，读数却可标成 plain/legacy（标签指向已删除的核）。**checkpoint 兼容性不变**：
  `flow_format`（1 = strict / 0 = SLBM）与 `scalar_stream_mode`（= 20）标签仍写、仍校验，旧档接受。
  **退役条件：无**——ax 只剩一种格式，要重开须先重新引入被删核。门
  `tests/axisym/test_ax_format_hygiene.py`、`tests/core/test_basic_key_registration.py`；同步清理
  configs / benchmarks / scripts / frontend / docs（dated 报告只加指路横幅，正文不改）。
- **ax TDW（温度相关声速权重）退役并删档（，用户裁定「TDW 已退役 请删档」）**。
  `flowProperties.variableSoundSpeed`（`theta = T/TRef`，`cs^2(theta) = theta/3`）曾有完整武装路径；
  现按 R16/R86 变成**认键即点名拒绝**：任何格式、任何取值（含合法形状 `{TRef: 500}`、`None`）都在
  加载期 `ValueError`，消息点名键、退役日期、说清无合法值并指向替代载体
  （`flowProperties.gasState` 的质量源换算、pyro 体积投影）与 bannered 历史记录
  （`docs/TDW_retired.md`、`tests/docs/experiments/ax_variable_sound_speed_*.md`）。
  删除的内核面：`_vs_on` / `_vs_T_ref` 字段、`vs_theta_at` / `w9_of`、`_vs_theta` / `_w9` 委托、
  `_geq` / `_source` / `_guo_displacement` 的 `theta` 形参、`_geq`/`_macro_local`/`_radial_recon`/
  `strict_raw_velocity` 的 `if ti.static(_vs_on)` 武装分支（只保留原 `else` 算术，逐字不动）、
  `ab_inject_pyro_mass` 与 AA 播种路径的 theta 权重、`init_kernel` 的武装播种分支、
  `_evolution` 的武装注入权重。默认（未武装）路径**逐位不变**：同脚本 200 步字段哈希前后相同
  （`scripts/experiments/tdw_removal_bitwise_probe.py`，读数 `internal_reports/tdw_removal_report.md`）。
  同案删除：`configs/thick_particle_ax_dt5e4_tdw_projection.yaml`、TDW 专用仪器
  `scripts/experiments/{ax_tdw_moment_audit,ax_tdw_first_step_trace,ax_tdw_uniform_probe,
  ax_variable_sound_speed_weights,ab_tdw_idealgas_shortleg,run_ax_pyro_tdw_comparison}.py` 与其门
  `tests/misc/test_ax_tdw_moment_audit.py`；`ax_dt_blowup_probe.py` 去掉 `--vs` 武装开关但保留探针本体。
  `tests/axisym/test_ax_variable_sound_speed.py` 翻成退役门（任一取值 raise + 源码无武装机器 +
  语料/仪器无重新武装 + 无键默认路径仍走教科书权重）；`tests/axisym/test_ax_thermal_pressure_coupling.py`
  的替换指向改为「替代品也已退役」。历史 dated 设计/状态报告只加 退役横幅，正文不改。

### Docs

- **物性对齐与扫描报告**：`tests/docs/experiments/ax_transport_align.md`（物性通道契约与六温度 LBM/OF 对照）、`ax_macro_tga_3way_reference.md`（参考数据集口径与缺陷）、`ax_macro_tga_ofprops_scan.md`（三臂扫描与结论）。
- **分支模型修订**：稳定且完成验证的修改应同步到 `develop` 并在 `develop` 上提交；临时/过程分支无需单独提交，可在合入后清理。
- **规则书重建**：`CONTRIBUTING.md` 从 626 KB / 7018 行的历史堆积重建为 87 条规则（R01–R87）+ 12 条限制（L01–L12）+ §0–§12，并立三条通则（G1 实测优先 / G2 门优先 / G3 历史外置）；长度上限写进规则（≤ 500 行 / 40 KB，工作区注入上限 64 KB）。
- **历史归档**：旧全文逐字留在 git 历史（`git show c0be4389:CONTRIBUTING.md`）；分节处置与删除/改写对照见 `docs/archive/AGENTS_migration.md`。
- **开发日志拆分**：日志从 `CONTRIBUTING.md` 移出到 `docs/devlog/<YYYY-MM>/<YYYY-MM-DD>.md`（一天一个文件、只追加），索引 `docs/devlog/INDEX.md` 自动生成；旧规则书 99 条 + 旧事故志 20 条迁入（共 119 条 / 43 日），工具 `scripts/maintenance/split_legacy_devlog.py`；`CONTRIBUTING.md` 不再允许出现带日期的日志条目。
- **中文摘要**：`CONTRIBUTING.zh.md` 重写为只读速览（不得含主版之外的规则）。
- **规则文档对齐**：`docs/CONVENTIONS/PATHS.md`、`docs/dev/doc-conventions.md`、`docs/dev/branch-management.zh.md` 与新版 AGENTS 的分层、长度预算和分支模型对齐。
- **新增检查**：文档路径检查（`scripts/check_doc_links.py`）与 `from __future__ import annotations` 检查（`scripts/no_future_annotations.py`）。
- **Makefile**：新增 `hooks` / `doc-links` 目标，本地与 CI 复用同一入口。
- **交接文档 850 mm 夹层床三阶梯复现**：新增三阶梯算例（`configs/ax_bed850_leg{2,3}_*.yaml`）与报告 `tests/docs/experiments/handoff_850mm_bed_ladder_repro*-*.md`；修 `configs/studies/packed_bed_biomass_full_pyrolysis.yaml` 的重复 `basic:` 键（该文件此前从未被 YAML 解析成功过）；登记交接文档 Phase-3 化学（2 固相物种格式）在 4 mm 与 1 mm 两档网格上均把温度场打成 NaN 的未定因缺陷（`docs/devlog//.md` e--6）。
- **ax 新格式只读审计入库**：`internal_reports/format_audit.md`（D1–D10 + 12 条单位簿链条 + 8 条定点实验建议；结论全部绑 `c893a625`）。同日补「处置状态」表：D1（生焓伴随项改混合增量）、D3（密度簿收成唯一一本）、D8（`fluid_capacity` 口径）、D10（`unit: mole-based` 改 raise）**已修**；D1-② / D2 / D4-ρ刻度 / D6 / D7 **仍开**（登记处见该表，尚未并入 open-items 清单）。
- **devlog 锚点与索引**：`docs/devlog//.md` 补 `<a id="e--5">`（原先缺锚 ⇒ 索引漏计 1 条），`docs/devlog/INDEX.md` 重新生成（155→**157** 条 /：80→**82** 条；新增条目 `e--7`＝本次推送前复核）。
- **设计文档去临时路径**：`docs/design/ax_pressure_evolution.md` 里引用 `_tmp/wt_*` 隔离树的段落改成 R69 的做法；易变计数「42 passed / 8 min 9 s」换成可复现的两条 pytest 命令。
- **冷启动报告逐节重绑树**：`tests/docs/experiments/ax_park3_of_aligned_736_cold_start.md`（原先整篇绑 `d8fcdf9c` —— 该 commit 只存在于**本地**备份分支 `backup/develop-pre-sync-20261022`，任何远程都没有）⇒ §1–§2 标为历史树、§3 标为改前工作区、§6/§7 改绑 `31a02eaf`；决定性的 λ 日志原文入库（原先只存在 `_tmp/oflatt736_nogas.log`）。
- **对照脚本的两个静默坑**：`scripts/experiments/park3_of_aligned_compare.py` 的 `--of-json` 原来被静默忽略（参考行写死在代码里）⇒ 现在真读文件，坏路径/坏 JSON/缺指标响亮 exit 1；docstring 与代码对齐（`m0 = wood+inter+char`，char1 即 intermediate，漏掉会把 te 读成 128.4 s）。
- **峰值温度图可复现**：`scripts/experiments/plot_ofaligned_736_peak_temperature.py` 补 `Role:`/`Callers:` 头，默认输出对齐已入库的图 `docs/figures/ax_ofaligned_736_peak_temperature.png`，读数改成从序列算出来（重跑出的 PNG 与入库图 SHA256 相同），缺 run 目录时点名路径与重建命令后 exit 1。
- **配置头与真实内容对齐**：`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_mbal_dh6e10_nb.yaml` 的头按文件真实内容重写（`darcy` 真是 6.0e10，不是头里写的 2.5e6；引用的 `_tmp/ofalign_nan_probe.py` 已入库为 `scripts/probe/ofalign_nan_probe.py`）。
- **开放项增量清单入库**：`tests/docs/experiments/open_items_inventory.md`（**增量**口径：
  只登记 那份之后新增/变更的条目，不做全库重审）——OI-01/OI-02（darcy-high 两条声明路径
  效果相反：`porousMedia.model` 路径显式键赢 ⇒ BARE，`initialCondition.solid.*.porousModel` 路径
  lane 赢 ⇒ 显式 `false` 被**静默丢弃**，在库 **54** 条配置全撞）、OI-03（633–879 K 六条腿的读数
  未绑提交）、OI-04（633/688 K 在 800 s 是时间截断不是收敛）、OI-05（新格式审计仍开 D1-②/D2/D4/D5/D6/D7）、
  OI-06（受影响快道 12 个红模块的存量归因）、OI-07（`compare_park_macro_tga_scan.py:391` 死调用点）、
  OI-08（引用门依赖 local-only PDF ⇒ 与 R77「引用必须落地到可复核位置」打架）；另附 C-01..C-05
  五条**已关闭**（别再当开放项）。
- **受影响快道的 12 个红模块已归因**：`develop@9a0e7538` 上 332 模块的受影响面快道有 12 个模块失败，
  **没有一个由本轮引入** —— 逐条在 pre-push 隔离树（`git worktree add --detach _tmp/pre_push_da90aab4 da90aab4`）
  上对照：3 个模块同样红（存量）、2 个模块依赖 local-only 资产（`docs/ref/*.pdf`、`runs/`）、
  1 个模块 3 passed 后进程级崩溃（堆损坏 0xC0000374 / 访问违例 0xC0000005）、
  2 个模块的失败已在 archived `e844cda6` 树上复现、3 个模块是 devlog 已登记的已知红。
  归因方法踩的坑：PowerShell 管道是文本模式，`git archive … | tar -x` 会把二进制流打坏（解出 0 个文件），
  且 venv 里 LBM 是 editable 安装 ⇒ 在隔离树里跑必须显式 `PYTHONPATH=<tree>\src`。
- **test(gpu)**: cumulative speedups are now guarded against silent staleness. `cumulative_reading_freshness.py` checks each reading's `after_ref` is an ancestor of HEAD and no format-relevant kernel changed since (ax-only edits do not invalidate 2d/3d); verdict FRESH / STALE_KERNEL_TREE. 5-leg teeth gate, mutation-tested. All three current readings are FRESH. Zero kernel change.

## [0.2.0] — In Development

### — 同步 gitee/develop（fast-forward `7427cd0c..c0be4389`）+ 2D/3D 边界实现审计

#### 同步：两处冲突，均按「两键都在」解
- 方式：`git stash` → `git merge --ff-only gitee/develop` → `git stash pop`。
  分叉性质先证 = 旧基 `7427cd0c` 是 develop 的**祖先**（纯落后，非内容分叉）。
- `scripts/experiments/run_park5_tscan.py:93`：上游把 `sampling_dir` 迁进 `runs/`，
  我们加了 `--scheme m3` 三分特例 ⇒ 解为两键都在（`runs/` + m3 分支）。
  冲突块只有 7 行且两半各自语法成立 ⇒ 取任一侧都会静默丢掉另一侧的改动。
- `src/LBM/LBM_ax/_step_sources.py:2454`：两边**同向**删掉了那两个遮蔽 `def`
  （fused kernel 接管名字后旧入口必须删除，AGENTS「不得去 `_kernel` 尾巴」同族），
  只是注释措辞不同 ⇒ 逐字取上游版本。
- 连带：T736 m3 两条腿的 `sampling_ofcp_*` 从仓库根移进 `runs/`，
  实测 `sampling_dir(736, 'paperprop'|'park6')` 由 missing 变 EXISTS。

#### 合并门读数（绑 `c0be4389`）
- `compileall src tests scripts` EXIT=0；常驻 shadow-def + bc-periodic-guard 门
  **7 passed**；`merge_orphan_call_scan.py 7427cd0c c0be4389` 定义名数
  2124/2124/2124/2124、A/B 侧删除各 0 ⇒ **无孤儿调用**。
- 我们改的 ax 门在合并树上重跑：MRT/BGK-limit + omega-clamp **10 passed**（107.9 s）、
  force-injection + ghost-rate **6 passed / 3 deselected**（200.4 s）、
  fused-scalar-body-shape **8 passed**（5.9 s）。
- ⚠ **全仓 `ruff --select F821` = 17 个错，全部来自 develop 侧**
  （`scripts/bench/*` 9、`src/LBM/util/kernel_fusion_optimizer.py` 4 的 `np` 未导入、
  `incremental_vtk_exporter.py` 2、`optimize_point_sampling.py` 2）。**归因已证**：
  这 5 个文件一个都不在我们的 12 文件改动面里，且 `git diff c0be4389 --` 为空
  ⇒ develop 既有违规，非本次合并引入。**登记未修**（修它们属 develop 侧批次）。
  ⇒ 「合并之后跑 lint」的正确读法是**增量归零**，不是全仓归零。

#### 2D/3D 边界实现审计（`tests/docs/experiments/bc_implementation_audit_2d3d.md`）
- 枚举可达性：`BC_MODEL` 五种中 **src 唯一赋值点只有 `BC_MODEL.NEE`**
  （`LBM2D/_core.py:596`、`LBM3D/_core.py:155`）⇒ 其余四种 Python-API-only。
  ⇒ 门覆盖的结论是「**3D 除 NEE 外四模型只有 compile smoke，无物理幅值门**」，
  而 2D 五模型都有物理腿。
- 新登记 2 项跨格式缺陷：**F1** 3D 正则化两侧都无 `wall_rho_relax` 质量再归一化
  （2D 有，`LBM2D/_bchandler.py:669-675`）；**F2** 2D/3D 的 NEE 墙分支都以
  `bc_is_fixed_v`（不是 `bc_is_wall`）为门控 ⇒ 非墙的 `fixedValue` 入口会被套用
  全方向 bounce-back 重建。**两条均为读码推断，未经实测**，修前需双树 A/B 证位级惰性。
- 新增常驻门 `tests/misc/test_bc_periodic_guard_scan.py`（AST 级逐格式普查
  per-face helper 的 `BC_FLOW.periodic` guard，只钉 NEE + 有牙腿）+ 仪器
  `scripts/experiments/bc_periodic_guard_scan.py`。

#### 新增方法论
- **判据要区分「等价的两种写法」与「真缺口」**：周期 guard 首版把「guard 在调用点」
  全报成 MISSING ⇒ 2D 的 ES/NEBB 被误判；正确口径 = helper 内 ∨ 调用点。
- **只钉当前负载-bearing 的那一条**：3D 的 ES/BOUZIDI/REG 确实缺 guard，但钉上去今天
  就是红 ⇒ 写进报告登记，等补了物理腿再翻极性。
- **同一步数/同一参考系才可比**（承接 10-17）：跨格式比边界算术前先确认两侧读的是
  「NEE 前」还是「NEE 后」的 rho/v —— 容量口径不同源时，差异可能是取样时刻不是实现。

### — ax 受限圆射流 x 新 MRT 施力三车道 A/B：收益已兑现但限于 3–6 %，另登记 all-omega 非 BGK 等价

#### 判决（`tests/docs/experiments/ax_jet_mrt_lanes.md`）
回应 `ax_mrt_moment_forcing.md` §9 的方向判断「要看到收益得去有强梯度/IBM 的构型」：
夹具 = nr=41（R_TUBE=40 lu）/ nz=400 / 孔板 bore 10 lu + 厚 8 格 / ν=0.032 / u_in=0.02 /
strict 轴对格式 / **400 000 步 = 1.25 个流动周期**；三车道 = BGK / MRT all-omega /
MRT Wang ghosts（`set_mrt_rates_wang`），四条读数预登记。

| 读数 | BGK | all-omega | ghosts | 判定 |
|---|---|---|---|---|
| span(developed) | 0.2143 % | 0.3665 % | 0.3680 % | ghost 未超地板（地板的 1 %） |
| outlet/inlet | 1.0038 | 1.0072 | 1.0070 | 同上 |
| (J+pA) budget rel | -1.041e-04 | -1.044e-04 | **-1.012e-04** | **超地板 9.4 倍** => 动量预算多闭合 3 % |
| 剪切层 peak | 0.013332 | 0.013333 | **0.014152** | **+6.15 %**（mean 不动） |
| peak/mean | 11.1616 | 11.1580 | **11.8380** | **+6.09 %** => 层更陡（= R4 预登记方向） |
| r_1/2 @z=32 lu | 9.500 | 9.500 | 9.500 | **无齿**（bore 仅 10 lu 宽，判据 argmax 落同格） |

- **三条车道全存活**，rho 带最宽 0.99789..1.01960，无一条走到爆破门 => 10-17 的
  动量行钉住（s3=s5=ω）在强梯度构型稳定；§9「没救活任何会崩的腿」原样成立
  （没有腿需要救）。
- **对 §9 的处置**：方向判断被证实（收益确实在强梯度构型），但收益**限于
  budget + peak/mean 两条读数、量级 3–6 %、不是数量级**，且**沿程质量守恒上
  完全不可见**。§9 立论从「未兑现」改为「已兑现但限于强梯度构型的动量/剪切层
  读数，必须以同一步数的 all-omega-vs-BGK 差为地板」。
- **附带判决（新缺陷登记，已裁决）**：**all-omega 车道与 BGK 不逐位等价**——
  代数上 `S = diag(w,...,w)` 应与 BGK 同一作用，实测 span 差 **1.71 倍**、
  outlet/inlet 差 0.0034，而 u_max / rho 带 / r_1/2 同族。判决台自己的预登记
  指南原话「a mismatch there is a defect, not a payoff」。**候选解释已裁决**
  （`_tmp/ax_mrt_s_vector_probe.py`，零步进、exit 0，读 `LBM.s_mrt` 九个分量、
  f32 精确比较）：**候选②「all-omega 车道不真是 all-omega」已证伪**——实测
  all-omega 车道 9/9 分量逐位等于 `np.float32(1.677852)`，ghost 车道 =
  `(w, 1.1, 1.0, w, 1.2, w, 1.2, w, w)`，两车道只在下标 `[1, 2, 4, 6]`
  （e/eps/q_r/q_z）不同。=> **候选①成立：1.71 倍 span 差是矩变换路径的 f32 舍入累积**，
  不是率集错误。**这保住了 §9 的既有读数**：「ghost vs 全 ω」的基线是真全 ω，
  其 1.4–5 % 幅值差不必重解。判决台自身两条仪器纪律：① f32 场必须用
  `np.float32(expected)` 比，不能用 1e-12 容差比 f64 字面量（首版判据因此全红）；
  ② `set_mrt_rates_wang` 只置旗标 + 清缓存，真正的率写入在
  `_sync_mrt_shear_rates` 里、由 `step` 调用 => 零步进判决台必须显式调它，
  否则读到上一个车道残留值（实测首版就这么把 ghost 车道读成全 ω）。
  **新登记**：f32 舍入累积的**步数标度**未量（50k/100k/200k/400k 四档）——
  若线性，则任何"代数等价"的 MRT/BGK A/B 都必须同一步数比，否则比的是舍入不是物理。

#### 新增方法论
- **噪声地板不能由冒烟期估计**：5000 步时 all-omega vs BGK 只差 4e-3，400 000 步时差
  0.1522 %（x38）=> 地板随步数增长，判据门槛必须用同一步数的实测地板。
- **一条读数无齿要响亮说**：r_1/2 三条全读 9.500 lu 不是"无差异"，是 bore 只有
  10 lu 宽、`prof >= 0.5*peak` 的 argmax 落在同一格 => 该读数在本夹具不可用
  （AGENTS「门必须自证有齿」同族）。
- **零步进判决台也要复现步进路径上的状态写入**：`set_mrt_rates_wang` 只置旗标 +
  清 `_srt_visco_synced` 缓存，真正的率写入在 `_sync_mrt_shear_rates` 里、由
  `step` 每步调用。不步进的判决台不显式调它，读到的是上一个配置残留的值
  （实测：首版把 ghost 车道读成全 ω，判据全红，看起来像"Wang 旗标不生效"的假缺陷）。
- **f32 场必须用 f32 期望值比**：`s_mrt` 是 f32 场，`np.float32(1.6778524) !=
  1.6778523489932886`（f64）。用 1e-12 容差比 f64 字面量会同时放过"差 1 ulp"
  与"差 1.1"两种情形 => 用 `np.float32(expected)` 做逐位比较。

### — ax 几何栅格器缺行：从射流个案绕法升级为结构性缺陷清单（判决 + 普查，零代码改动）

#### 判决（`tests/docs/experiments/ax_geometry_missing_row_census.md`）
- 「ax 的 zone 覆盖不到最外径向行」确认为**代码事实**而非射流个案：
  `src/LBM/LBM_ax/_io.py:403` 传 `Lr/Lz` 给 `StlReader`；`src/LBM/GEO/stl_reader.py:42-44`
  按 `np.round(x/dx)` 建板、`:275` 又返回 `voxel_array[1:-1, 1:-1, 1:-1]` 削掉一圈；
  `LBM_ax/_io.py:422-427` padding 回 `(nr, nz)` 时缺行留在**最后**。
- **暴露面普查**（`_tmp/ax_geometry_outer_row_census.py`，314 个 ax 配置 / 403 zone）：
  **24 个 zone 落在最外径向格或越过 Lr**——`1-cell gap` 14 个（`configs/studies/ax_bed_sweep/*.yaml`
  的 `zone_wall` x9、`configs/thin_layer_tube_ax*.yaml` x12 族、`configs/studies/biomass_bed_ax.yaml`
  + `biomass_gasifier_ax.yaml`、`configs/ax_jet_15mm_pipe_2mm_inlet.yaml` + `configs/ax_jet_poro_bed.yaml`
  的 `zone_plate`）、`COVERED` 10 个（声明外缘 > Lr，全部靠 overshoot 绕法，非已修证据）。
- **实测后果**（`_tmp/ax_wall_gap_solver_probe.py` / `ax_wall_gap_refine.py`，真实 loader +
  真实求解器，20 000 步，`ax_bed_sweep/ref.yaml` 69x240）：墙环**8 格而非 9 格**，
  LAST row 68 (r=17.125 mm) solid=0.0/darcy=0.0、**open at 240/240 z-planes**；
  流动侧该行只占环加权 |M| 的 **0.0516 %**（发展段）=> **漏流否决**（射流当年的 NaN
  仍是入口 BC 把 u_jet 盖在单格上，`jet_setup_root_cause` §0 原判成立）；
  **温度侧成立**：`right.thermalSolid fixedValue 873 K` 盖在那个没有墙的格上
  （TS.S=+0.573 => 873.000 K 而 solid=0）=> 炉温接触点外移一格、落在热容近零的格。
- **一条被推翻的中间结论（如实登记）**：`_strict_geometry.py:90-94` 的 `gx = arange(nr+1)*dx`
  与 `gz = (arange(nz+1)-0.5)*dx` 形状不同，曾据此断言"径向 node / 轴向 cell-centre 混合约定、
  缺 IBM `_support_origin` 那种半格分派"——**错**。消费者 `:161-173` 把
  `signed[i..i+1, j..j+1]` 当 cell (i,j) 四角、`:171` 传 `r0 = i*reader.dx`
  （`full = pi*((r0+dx)^2-r0^2)*dx` 正是 `[i*dx,(i+1)*dx]` 环体积）=> **两轴都是 cell-centred**，
  实测中心与 `r_field`/`z_field` 最大差 **1.7e-18 m / 0.0 m**（`_tmp/ax_strict_grid_convention.py`）。
  留下的事实只有：**几何角点网格比场多一行**（最后一行覆盖 `[Lr, Lr+dx]`），
  与 `stl_reader.py:275` 的 `[1:-1]` 是同一事实的两面。
- **修法未动代码**：候选 (a) StlReader ax 分支改格心板 / (b) 几何网格补到 nr 行；
  共同硬门槛 = `scripts/audit_ax_cases.py` 全量 + OF 锚点位级 A/B（314 配置回归面），
  登记为独立批次。便宜的定量 A/B 已建成未读数（`_tmp/ax_wall_gap_ab.py`）。

#### 新增方法论
- **判据的参考系必须与被测对象同族**：普查首版按「声明外缘 >= Lr」判 `LAST ROW OPEN`，
  改为按**场实际跨度 nr·dx** 判并拆 `COVERED` / `1-cell gap` / `interior` 三档。
- **网格约定只能由消费者对 index 的用法定，不能由角点坐标的表达式定**：只看角点数组
  形状不同就判"混合约定"，是 AGENTS「按形状 grep 不按名字 grep」同族的失明模式
  （`extract_kernel_formulas.py` 把叶子折成 `<v>` 后"行数为 0 不构成缺位证据"同族）。

### — 受限圆射流「+22 % 沿程质量盈余」结案：瞬态填充残差，非内部源

#### Fixed（文档面 / 判决，零代码改动）
- **推翻并结案 `docs/audit/jet_confined_laminar_validation.md` §6.1 登记的
  「沿程质量盈余 ~22 %，源在全管内部、沿程准稳态累积」**。判决主证据 =
  **域内质量台账**：盈余若为稳态源，10.65 s 应给存量 +0.013 %，而 34 帧实测存量变化
  **-0.0066 %**（t >= 1.4 s 钉在 0.99993–0.99994）=> **没有质量被创造**。
- 三条互证：① 算例只跑了 **2.96 % 个流动周期**（10.67 s / 360 s，管截面/喷口截面 = 225）；
  ② 稳态复现探针（`_tmp/ax_bore_probe.log`，同类小喷口 + 孔板几何，**1.25 个流动周期**，
  40 万步 x 2 臂）发展段跨度 **喷口臂 0.2366 % / 全截面臂 0.0145 %**，而 2 万步冒烟臂
  （0.0625 周期）读 2.2007 % 且**符号相反** => 盈余随周期数收敛到 0、符号翻过 = 瞬态签名；
  ③ 盈余**全部住在远端环隙**（1.2071 vs bore 0.0110），而 z >= 75 mm 近壁回流负行数 = 0
  => 回流尚未翻过来，与「定态未到」同一件事。
- **同案撤销**「21 % 盈余归因速度入口 ES 重构」的**量化嫌疑**（§6.4）。ES 全向填 feq
  缺非平衡应力的**结构性判断仍成立**，但本案不能作其证据；可用的入口侧量化读数改为
  稳态探针的 0.2366 %。该节要求的「速度入口 + 控制体动量通量」守卫**仍应建**，
  但其判据必须**按流动周期定标**——本案 3 % 周期上瞬态项 22 % ≫ 入口项 0.24 %。
- 远场通量与速度绝对水平**仍不作定量依据**，理由从「被源抬高 22 %」改为
  「定态未到（需 >= 3 个流动周期 ≈ 1.1e7 步，CPU 20–25 步/s 下约 4.6 天）」：
  要求的是算力，不是改代码。近场结论、远场速度形态结论**不变**。
- 判决全文 + 三件判决台（零求解器运行，只读 `_tmp/jetgif/` 的 33 帧 + 终场）：
  `tests/docs/experiments/jet_surplus_verdict.md`；
  脚本 `_tmp/jet_storage_ledger.py` / `jet_surplus_growth.py` /
  `jet_return_flow_check.py` / `jet_surplus_adjudication.py`。
- 联动更新：`docs/paper_figures/README.md` A05/A06 的「已登记缺陷/开放项」标注
  **撤销**并改写为已结案；`open_items_inventory.md` §11.3 增加关闭条目。

#### 新增方法论（本次唯一可迁移的增量）
- **守恒判据的时间尺度必须与所判的量同阶**：本案 10.7 s 相对**粘性时间**（1.1 s）是长的，
  相对**流动周期**（360 s）只有 3 %；原判据用前者直觉否定后者，把 3 % 周期的读数判成
  准稳态。**存量台账是瞬态/源的唯一判决**（源 => 存量单调涨；瞬态 => 填充完成后钉住）。
- **判决证据落在磁盘上 ≠ 判决被做出**：稳态探针的判决日志 21:22 就写完了，
  但 §6.1 到 10-15 仍写「运行中」，A05/A06 到 10-16 仍标开放项。

### — gitee/develop perf 同步 + ax 构造热修

#### Changed
- **同步远程 `gitee/develop`**（`6fb01a55..43e83753`，8 个提交，分支
  `perf/2d3d-host-hotpath`）：2D/3D 组合求解器 `@ti.data_oriented` 链式
  `__getattribute__` 塌陷（每读一跳 ~0.36 µs，2D 生产腿 -7.7 %、钩子 4.00x）、
  kernel 融合、CUDA async streams（CPU 惰性）、ax host 子步缓存等；机制与读数见
  `CONTRIBUTING.md` 对应专节与 `docs/optimization/`。本地 `develop` 快进后合入
  velocityProfile 特性（零冲突）。

#### Fixed
- **ax 构造 `UnboundLocalError`（远程重构引入，同步时热修）**：perf 重构把
  `_init_async_streams` 的 `def` 插进 `_init_params` 方法体中部 => `_init_params`
  后半段（eos、`collision_model`/`streaming_model`/`single_buffer_aa` enum 校验、
  MRT rate 场、pyro 旗标）静默变成 async 方法体，而那三个名字是 `_init_params`
  的形参 => **每次 ax 构造崩溃**。2D/3D 不受影响（切法不同，同树构造冒烟通过）。
  修法 = 28 行方法线段级搬迁回 `_init_params` 之后 + 缝合被劈开的注释；
  `__init__` 调用序不变 => 构造语义不变。守卫
  `tests/axisym/test_ax_init_split_guard.py`（4 门：MRT 强制转换 / 非法值拒绝 /
  尾段赋值 / 结构门 inspect.getsource；破碎树 4 红、修复树 4 绿）。
- **`test_ax_bgk_omega_clamp.py` 门过期（develop 既有红，非同步回归）**：10-15
  MRT 升格在 `_collide_mrt`/`_wall_mrt` 正当钳 BGK 等价 ω（只喂 Guo 力因子
  `(1.0-0.5*ω)`，松弛率走 `s_mrt`），文本代理 `"s_mrt" not in body` 误判 + 站点
  常数 8->10。代理换成精确不变式：钳值在 s_mrt 函数内的每次加载都必须位于力因子内
  （AST maximal 表达式收集；种植 `rate = omega` 齿检通过）。模块 9 passed。

#### Verified（合并树 lane）
- velocityProfile 单测 41 passed；集成门 3 passed（2D/ax 各 8000 步）；
  2D Poiseuille+壁面+validation 28 passed/12 deselected；
  3D bc smoke+Poiseuille 2 passed/17 deselected；
  config robustness+validation 147 passed/1 skipped（= 合并前基线逐位吻合）；
  远程改过的 23 个源文件「def 位移」静态扫描 0 命中。

### — velocityProfile：非均匀 / 射流型入流边界

#### Added
- **`boundaryCondition.<face>.flow.velocityProfile`**（仅 `type: inlet`）：入口速度按切向
  网格逐格变化，射流的非均匀性不再需要几何打孔（concrete 板 / zone_plate）。四种 spec：
  内置 `parabolic` / `uniform` / `plug`、`{type: window, center, width, edge}` 顶帽缝射流、
  显式乘子列表、裸数。解析器 `config/_velocity_profile.py`（纯 numpy），loader 接线
  `config/_config_loader.py`，形式校验进 `_config_validator.py`（`--check-config` 可见）。
- **机制 = 复用既有场 + 活跃旗守卫**：三个求解器的边界 handler 本来就逐格读
  `v_bc_profile[face]`（Poiseuille/Ghia 入口机制）；loader 写入乘子x速度并置
  `v_bc_profile_active[face]=1`，守卫三处 stomp 点——2D `_init_boundary_face`（init 铺平）、
  2D `update_bc_kernel` face-0 inlet 分支（**每步**铺平，本特性唯一的每步 stomp）、3D
  `_init_boundary_face`。ax 原本无该场：新增 `v_bc_profile`（4 个 (nr,) 场 + active 旗），
  AB `_z_flow_bc_point` 与 SLBM `_slbm_bc_face` 两条路径读取。setter
  `SharedIOMixin.set_v_bc_profile` 三格式共用一份实现。

#### Fixed
- **channel 抛物线零点锚定**（集成门抓出的 1.5% 质量差）：2D/3D 的 wall BC 是 full-way
  （v=0 盖在边界**格心**），第一版按格心 `t=(j+0.5)/n` 构建使零点落在墙格外半格，墙格带
  ~0.09·U 被 stamp 盖 0 => 入口质量比声明值少 **1.46%**（ny=20 实测），且与实测稳态离散
  抛物线（节点口径，中游吻合 0.3%）半格错位。改为节点口径 `t=j/(n-1)` 后入口即精确稳态；
  channel 窗口同样显式排除两端墙节点；n=2 面无流格，响亮报错。

#### Verified
- `tests/misc/test_velocity_profile.py` **41 passed**（builder / loader 桩 / validator /
  4 个 AST 防回退门：2D 每步 stomp、2D/3D init stomp、ax 两条读取路径必须读旗标/场）。
- `tests/flow/test_velocity_profile_inlet.py` 真实求解器集成门：2D 平行板 8000 步——init 与
  每步 stomp 后 profile 存活、中游逐点吻合节点口径离散抛物线、入口列均值精确等于声明速度
  （墙格在 profile 里本就是 0，stamp 是 no-op）；ax 圆管 8000 步——pipe 形式环权重均值 =
  声明速度（1.4e-8）、中游 ring 比 2.013、逐点吻合 `1-(r/R)²` 至 0.6%、入口列与 profile
  逐位一致；无 profile 的 ax 入口行为不变（旗标 0）。

### — ax 热化学钳位三处修复：移植收口 + 合并地雷取证

#### Fixed
- **径向 funds clamp 的非负池守卫**（`LBM_ax/_step_sources.py`，TF/TS/物种三处）：可行集
  `delta ∈ [-H0, H3]` 在任一池为负时是**空集**，无守卫的 `min/max` 对折叠后恒返回 `-H0`
  （换号），幅值由物理 `γ ~ dx·w·|S|` 变成 `r·w0·|S|`（外环 x53）。实测均匀 266 K 亚带场、
  四面绝热、20 步：**-158.7 K（无守卫）/ +10.3 K（有守卫）**，环加权库存在两棵树都守恒
  => 虚假径向泵而非能量泄漏。冷壁 Bessel 由 xfail 转硬门（0.7999/1.1513/3.8376 ->
  0.1956/0.1637/0.1472，恢复收敛）。
- **Arrhenius 速率改直接式，删 `[300,2500] K` 温度分箱 LUT**（`LBM_ax/_chemical.py`）：域内与
  直接式恒等（2.86e-14），净效果只剩截断；而 b=0 时截断是**速率平台**——250/300 K 消耗比
  实测 1.0000（解析 ~0.14），D0 干燥被抬 x6.9、τ=1155 s 与 1200 s 跑长同量级 => 承重。
  配套加载期守卫 `_check_chemistry_T_domain`：只拒「负 Tmin x 带下沿 <=0 K」这一组合
  （第一版误伤 `wall_dirichlet` 的 `[0,1000]` 夹具，被既有套件当场抓出）。
- **干燥产气进连续性方程**（`_chemical.py::total_gas` 取消 `not sp_isInert` 筛选）：连续性只认
  质量，旧筛选把 `moisture=>N2` 的全部产物质量写进惰性物种，蒸汽从不推流动（湿球腿 ≈ 总产气 13%）。
- **7 处因标量层拆分而悬空的指针**改指 `_step_sources.py`/本树实际行号，并删除一个全仓无引用的
  `SRC_FLOW` 死常量（其中 `ax_thermochem_guard_bitwise.py` 的用法注记会让 A/B 仪器去 patch 一个
  已无 clamp 的文件 => 静默退化成 no-op）。

#### Verified
- **双树负控**（移植前 `d21cfa96` 隔离树 + 新门）= 4 failed / 3 passed / 1 xfailed，红腿恰覆盖
  三处修复；当前树 = 7 passed / 1 xfailed；健康态对照位移 1.9e-5 K = f32 地板。
- **合并地雷取证**：上游 `043d2ea8` 写于标量层拆分**之前**，① 改的是 `_flow.py`；`develop@c0156fe3`
  合并该支时**把 ① 静默丢弃**（`_step_sources.py` 守卫数 0），而它同时带进来的绊线门立刻变红
  （develop 纯树 = 1 failed / 6 passed / 1 xfailed）——正是「守卫会随提取被静默带走」的兑现。
  补回后合并树（`merge-tree` 零冲突）= 7 passed / 1 xfailed。
- 静态门 compileall(src tests scripts) EXIT=0、全仓 `ruff --isolated --select F821,F811,E9`
  All checks passed、`_gbk_print_scan.py`（显式传 18 个被改文件）0 命中、`tests/misc` 常驻 AST 门
  5 passed；慢道靶向 15 模块（逐模块子进程）全 exit=0；轴对称快道全量 **PASS 40 / SKIP 55 /
  FAIL 0（total 95）**（较基线 40/54/0/94 多 1 模块 = 全 slow 的新门默认道不收集）。
- 移植保真：守卫 9 行与上游逐行相同；`_evolution.py` 恰 +8/-0；其余差异全是 develop 侧既有内容。

### — ax 标量层拆分 + 三格式命名统一 A1/A2

#### Changed
- **ax 标量层拆分**（`refactor/ax-evolution-hygiene`）：D2Q5 温度/物种事务整体搬进新模块
  `LBM_ax/_step_sources.py::AxialScalarSolver`（30 方法 / 1943 行），由 `AxialEvolution` 组合为
  `self.scalar`；`_flow.py` 3471 -> 1528 行。位级证据：三格式 x 三条腿 = 9 个 SHA 全等。
- **三格式命名统一**：A1 硬切改名（3D 全量 + 2D 大小写变体），A2 给 40 个模块加
  `Role:`/`Callers:` 职责头并配三道常驻 AST 门（`module_role_inventory` /
  `module_role_header_audit` / `ast_docstring_only_diff`）。

### — LBM2D scalar/BC audit fixes (fix/lbm2d-scalar-bc-audit)

#### Fixed
- **AA/ET/RegAA scalar BC never reached corner cells** (`LBM2D/_boundary.py`):
  the y-face sweeps ran `range(1, nx-1)` and the scalar BC has no corner
  pass (the corner-equilibrium pass is flow-only), so bottom/top scalar BCs
  were silently skipped at the 4 corner columns in NEE-AA, ET and
  Regularized-AA. AB / NEBB-AA / BOUZIDI-AA always covered them. Measured on
  the x-periodic 800 K/300 K conduction fixture: AA corners sat at
  768.2 K / 332.4 K (≈32 K error); after adding a scalar-only y-face corner
  pass to the three orchestrators, AB and AA both hit the Dirichlet pins
  exactly. Regression: `tests/scalar/test_lbm2d_scalar_bc_audit.py`.
- **AA/ET temperature missed the upper clamp** (`LBM2D/_evolution.py`):
  AB macro recovery clamps TF.S/TS.S to [0, 1] (753d535) but the shared
  `_aa_scalar_temperature_d2q5` kernel only clipped at 0 (its comment even
  claimed AB had no upper clip). Inflated states now pin to S <= 1 in AA/ET
  like AB; stale comment corrected.
- **inline-NEE even substep silently skipped scalar BC** (`LBM2D/_boundary.py`):
  with the `feat/aa-inline-nee` experiment hook on, the wall guard skipped
  the whole `_nee_aa_face_x/_y`, dropping the scalar BC on even substeps
  although the inlined path only reconstructs flow. The guard now covers
  the flow call only; scalar BC runs on both parities.
- **`set_s_BC_flux` was a silent no-op** (`common/_scalar_base.py`):
  `flux_BC` is read by no kernel in 2D/3D/ax, so a configured Neumann flux
  did nothing. The setter now warns once (mirrors the convective-outlet
  downgrade warning). Real flux-BC implementation left as future work.
- **Rosseland ε=1 endpoint produced inf/nan** (`LBM2D/_thermal.py`,
  `LBM3D/_thermal.py`, `LBM_ax/_flow.py`): `32σ·dp·T³/(9(1-ε))` now floors
  `1-ε` at 1e-6 (ax's old `+1e-12` mask unified); byte-identical for
  ε <= 0.999994. Semantics note (audit F10): the slot reads the emissivity
  field while the literature formula uses bed porosity — left unchanged
  until the calibration-impacting decision is made
  (`tests/docs/experiments/lbm2d_scalar_bc_audit.md`).

#### Verified
- New regression file `tests/scalar/test_lbm2d_scalar_bc_audit.py` (6 tests)
  green; A/B develop-vs-branch comparison over `test_scalar_boundary_cross_format`,
  `test_pure_diffusion`, `test_diffusion_accuracy`, `test_lbm2d_scalar_fixes`,
  `test_lbm2d_rosseland` shows identical results (all remaining failures
  pre-existing on develop: 4 cross-format, 1 pure-diffusion 10k tolerance,
  2 known chemistry baseline deviations per
  `tests/docs/experiments/full_suite_theory_comparison.md`).
- Pre-existing Taichi JIT hazard noted: editing `_boundary.py` between a
  pytest process's import and JIT trips `inspect.getsource` line drift
  ("Cannot find source code for update_bc_kernel") — run suites without
  concurrent source edits.

### — Removed three declared-but-unused dependencies

#### Removed
- **`meshio`, `rtree`, `pydantic-settings`** deleted from `pyproject.toml` after a
  full-repo import scan (491 `.py` files across `src/ tests/ scripts/ frontend/
  examples/`). None is imported anywhere, and nothing installed depends on them:
  - `meshio` — the only tie-in is pyvista's `io` extra, which we do not install;
    pyvista's own `import meshio` statements are all inside `if TYPE_CHECKING:`.
  - `rtree` — no importer at all (`trimesh` is its usual host, not used here).
  - `pydantic-settings` — `frontend/server/settings.py` uses `os.environ` +
    `pathlib.Path`, not `BaseSettings`.
  Also dropped from `frontend/requirements.txt` and from the version list in
  `scripts/verify_dependency_env.py`. Lock goes 139 -> 136 packages, installed
  131 -> 128 (0 out-of-lock).

#### Kept despite looking unused
- `python-multipart` — provides the `multipart` module. `routers/geometry.py`
  uses `UploadFile`/`File` for STL upload and **FastAPI raises an install error
  without it**. Package name ≠ import name; this is a common false positive.
- `ruamel.yaml.clib` — loaded internally by `ruamel.yaml` via `try: import`, so
  a source grep finds nothing.
- `typing-extensions` — `cantera_tool/ctml2yaml.py` imports `Required`;
  `_types.py` imports `TypeForm`.
- `uvicorn[standard]`'s `websockets` — `routers/runs.py` exposes
  `@router.websocket("/{run_id}/ws")`.

#### Verified
- `make lint` exits 0; `uv sync` idempotent; lock/venv diff: 0 out-of-lock,
  0 version differences.
- All three verification scripts green after the removal
  (`verify_dependency_env.py` ALL OK, `verify_anchor_libraries.py` ALL OK with
  300 stable f32 steps, `verify_console_backend.py` ALL OK).
- `tests/misc` 6 PASS / 1 SKIP / 1 FAIL — the single failure is
  `test_cad.py` exiting `0xC0000005` at interpreter shutdown after all 3 of its
  tests pass, i.e. the pre-existing cadquery finalizer crash (see
  `docs/dev/dependency-envelope.md` §4.5), not a regression.

### — One-command install; pip/`uv run` removed from the tooling path

#### Changed
- **`uv sync` is now the entire install.** `[tool.uv] default-groups` covers both
  `dev` and `frontend`, so a single bare `uv sync` yields the solver stack, the
  LBM Console backend and the dev tooling. No `--all-groups`, no `--inexact`,
  no `uv venv` first step. Slim solver-only env: `uv sync --no-default-groups`.
- **`Makefile` Python resolution rewritten** to probe for the interpreter by file
  existence (`.venv/Scripts/python.exe` -> `.venv/bin/python` ->
  `.venv_wsl/bin/python` -> `python3`) instead of branching on `$(OS)`. Git Bash
  exports `OS=Windows_NT` while using POSIX paths, so the old branch silently
  fell through to the system `python3`, producing misleading errors such as
  `No module named ruff`. A missing venv now emits an explicit warning.
- **`Makefile` `lint`** uses `$(PYTHON) -m ruff check src/ tests/` instead of
  `uv run ruff check` — `uv run` re-syncs `.venv`, and a solver process holding a
  DLL can abort that sync half-way (`frontend/DEVELOPMENT.md` #12).
- **`Makefile` `setup`** replaced `pip install -e ".[dev]"` (which both bypassed
  `uv.lock` and silently ignored the non-existent `[dev]` extra, so pytest/ruff/
  mypy were never installed) with `uv sync`. Its verification step uses
  `uv run --no-sync`, because `$(PYTHON)` is expanded at Makefile *parse* time —
  before `uv sync` has created `.venv` — so on a fresh clone it would still be
  the system interpreter.
- **CI** (`.github/workflows/python-package.yml`): `uv sync --group dev` -> `uv sync`;
  dropped the hardcoded `python-version: "3.12"` (the pin comes from `pyproject.toml`).
- **Install docs** in `docs/README_zh.md`, `PROJECT.md`, `PROJECT.zh.md` now show
  `uv sync` alone instead of `pip install -e .` / `uv venv && uv sync`.

#### Fixed
- **All `ruff` findings in `src/` and `tests/`** — `make lint` now exits 0.
  - `test_native_guo2009_poiseuille.py` was missing `import numpy as np`; the
    7 `F821` errors meant the file's assertions **never actually ran**.
  - 4 x `F841` fixed by completing the assertions the test names promised rather
    than deleting the binding: `macro_ghat`'s returned density is now checked
    (`test_native_guo2009_eq46.py`); the NEES closure is now asserted equal to the
    wall equilibrium under zero source (`test_native_guo2009_wall_contract.py`,
    `test_native_guo2009_wall_distribution.py`); and
    `test_porous_contracts.py` now genuinely exercises a *fractional* porosity
    (0.75) and checks `coefDarcy·dx²·porosity`, matching its own name — it had
    been passing all-ones masks.
  - `scripts/analyze_3d_heating_root_cause.py` is outside the `make lint` gate
    (`src/ tests/`) and was left untouched; `scripts/` still carries 16
    pre-existing findings (14 x `F841`, 2 x `I001`) in analysis/probe scripts.

#### Verified 
- **Install is reproducible and lock-exact.** Deleting `.venv` and running a
  single `uv sync` reproduces the curated environment byte-for-byte:
  **0 packages outside `uv.lock`, 0 version differences** (131 installed vs 139
  in the universal lock; the 8 absent are macOS/Linux-only: appnope, pyobjc-*,
  uvloop, and cffi/pycparser/pexpect/ptyprocess which are their transitive deps).
- `uv sync` is idempotent — a re-run reports "Audited 131 packages" with no
  install or uninstall actions.
- `make lint` exits 0 (`scripts/check_syntax.py` + `ruff check src/ tests/`).
- All three verification scripts pass on the freshly synced environment:
  `scripts/verify_dependency_env.py` (library-level imports/APIs),
  `scripts/verify_anchor_libraries.py` (cadquery STL -> pyvista voxelize -> LBM2D
  cylinder flow 300 steps -> `export_VTK_pyvista` -> pyvista readback), and
  `scripts/verify_console_backend.py` (real uvicorn subprocess against
  `/system/info`, `/cases`, `/cases/parse`; confirms the `torch_installed` field
  is gone).
- `tests/axisym/strict/` passes after the F841 assertion fixes.

#### Note
- `requires-python` stays `==3.12.*`. It is what makes the one-command install
  self-contained: `numpy>=2.3,<2.6` and `scipy 1.18` already require >=3.12, and
  `uv sync` fetches the 3.12 interpreter automatically even on a 3.13/3.14-only
  machine. Widening to `>=3.12,<3.14` is a one-line change but requires re-running
  the whole §5 replication procedure. Rationale recorded in
  `docs/dev/dependency-envelope.md`.

### — Out-of-band packages eliminated; torch removed; frontend group

#### Changed
- **LBM Console backend deps moved into uv.** The 16 web packages formerly
  installed out-of-band via `pip install -r frontend/requirements.txt` are now a
  `[dependency-groups] frontend` group in the root `pyproject.toml`, listed in
  `[tool.uv] default-groups`. A plain `uv sync` therefore no longer uninstalls
  fastapi/uvicorn/pydantic — the failure mode behind `frontend/DEVELOPMENT.md`
  #12. `frontend/requirements.txt` is demoted to a pip-only fallback.
- **`ruamel-yaml-clib>=0.2.15`** declared explicitly (C speed-up for the
  ruamel-yaml parser, which sits on the config-load hot path).

#### Removed
- **torch / torchvision** (~385 MB). The project deliberately does not integrate
  torch; the packages were orphans left after `pyproject.toml` dropped them in
  commit `5d712a8`. Also removed: the `torch_installed` probe field in
  `frontend/server/routers/system.py`, its two frontend type declarations, and
  the stale torch/torchvision entry in the `docs/README_zh.md` dependency list.
- **Sphinx toolchain** (sphinx + 7 sphinxcontrib packages + snowballstemmer +
  roman-numerals + docutils): the repo contains no `conf.py`/`.rst` and the
  Makefile has no docs target — early leftover.
- **Unused leftovers**: sympy, pytz, decorator, path, typish, pymupdf,
  nest-asyncio, setuptools — no imports anywhere in the project.

Net effect: the venv went from **37 packages outside `uv.lock` to 0**, so every
installed package is now pinned, reproducible, and protected from `uv sync`.

### — Dependency envelope re-baselined (numpy ceiling corrected)

#### Changed
- **`pyproject.toml` dependency envelope** re-derived from the three anchor
  libraries (taichi / cadquery / pyvista) instead of ad-hoc pins:
  `numpy>=2.3,<2.6` (was `>=2.0,<2.2`), `scipy>=1.17,<2.0` (was `>=1.16,<1.17`),
  `vtk>=9.3.1,<9.8`, `pyvista>=0.49,<0.50`, `cadquery>=2.8,<3.0`,
  `pandas>=3.0.5,<4.0`, `taichi>=1.7.4,<2.0`, `matplotlib>=3.10,<4.0`,
  `cantera>=3.2.0,<4.0`; dev group gains an explicit `pytest-timeout`.
  Full rationale and matrix: `docs/dev/dependency-envelope.md`.
- **`frontend/requirements.txt`** numeric upper bounds aligned with the solver
  (`numpy>=2.3,<2.6`, `pyvista>=0.49,<0.50`, `matplotlib>=3.10,<4.0`).

#### Fixed
- **numpy ceiling misattribution**: the recorded reason for `numpy<2.2`
  ("f32 case NaN after 200 steps under numpy 2.5") was wrong — that NaN came
  from the speed-unit-convention split (m/s stamped as LU -> Ma 2.4, see
  `frontend/DEVELOPMENT.md` #13). The real binding constraint is
  `cadquery -> numba 0.67 -> numpy<2.6`. `frontend/DEVELOPMENT.md` #15 and
  `frontend/requirements.txt` comments corrected.
- **mypy blocked by casadi stubs**: casadi 3.8's generated `.pyi` contains a
  duplicate `INOUT` parameter (`Sparsity.dfs`), which aborted the entire mypy
  run. Added a `[[tool.mypy.overrides]]` entry to skip casadi stubs rather than
  pinning casadi down.

#### Verified 
- taichi 1.7.4 + numpy 2.5.3: f32/f64 `from_numpy`/`to_numpy` roundtrip, and a
  real LBM2D cylinder-flow case (200x80, Re=100, STL geometry voxelised by
  pyvista) run 300 steps with no NaN.
- cadquery 2.8.0: sphere/cylinder/box/cone STL generation from scratch plus
  union/cut booleans. pyvista 0.49.0: STL read, `DataSetFilters.voxelize`,
  `ImageData` save/read roundtrip, and VTK readback of `export_VTK_pyvista`
  output (16000 points, `solid/rho/velocity`).
- `ruff check` clean on `src/`; mypy gate unchanged (3 pre-existing errors).

#### Known (pre-existing, A/B confirmed unrelated to this upgrade)
- 28 configs still fail `--check-config` on the same
  `diffusionForm=mass_fraction requires 2D AB BGK` contract.
- `thick_particle_2d --verify` fails early with `species transport invalid
  (flags=32)` — reproduces identically under the pre-upgrade numpy 2.1.3.
- `pytest tests/core` long runs are unstable on this machine (segfault / IO
  stall); the pre-upgrade baseline stalled the same way.
- `init_field3` multi-channel branch raises `AxisError` on any numpy version
  (`np.concatenate(..., axis=3)` on 3-D arrays).

### — Thin-layer tube case, ax axis scalar-streaming fix, porous/BC fixes

#### New
- **`configs/thin_layer_tube_ax.yaml`** — biomass thin-layer pyrolysis in a
  tubular furnace (LBM_ax): SURFACE_UNIFORM radiation 873 K, macroporous
  asbestos supports both sides (eps 0.95 / darcy 2.5e3), jet inlet through a
  nozzle plate (central orifice, 0.04 LU), modeled conducting cylinder wall
  (near-closed porous ring eps 0.5 / darcy 2.5e8), Park 2010 six-step kinetics,
  macroporous biomass layer (eps 0.9 / darcy 2.5e4 — two orders above the
  thick-particle case). Report: `tests/docs/experiments/thin_layer_tube_ax.md`.
- **`basic.scalarStreamMode`** config key (LBM_ax): explicit override of the
  scalar streaming mode. Default 16 (branch-tip pure-shift experiment) kept;
  `0` = legacy r-ratio baseline (recommended for cases with sustained
  volumetric sources — see Fixed below).

#### Fixed
- **LBM_ax axis-column scalar runaway** (`LBM_ax/_flow.py` `_ab_scalar_stream`):
  the axis cell (staggered r0 = dx/2) exchanged O(1)-mismatched population
  weights with cell 1 — pure shift pinned phi_axis ≈ 3·phi_nb (axis TS ran to
  the 1300 K clamp in 5 s under any sustained source), and ω≈2 inverted the
  r1-weighted arrivals to near zero (transport starvation). Removed the
  static `dest == -2` pure-shift bypass that ignored the mode table; the
  axis face now branches per mode (r-ratio interior: conservative no-flux
  reflection, exact at both cells; pure interior: asymmetric pair, coefficient
  sum = 1). Species keep their historical behavior (any rescaled crossing
  leaks mass — closed-box N2 test).
- **`set_poro_Darcy` multi-zone overwrite** (`LBM2D/_io.py`, `LBM3D/_io.py`,
  `LBM_ax/_io.py`): per-zone coefficient calls used a full-field
  `init_field` overwrite — the second porous zone zeroed the first. Now
  accumulates per zone via `np.maximum` (exact for the first call; matches
  the `set_porous_solid` max-accumulation pattern).
- **ax z-face flow BC stamped solid-bearing cells** (`LBM_ax/_flow.py`
  `apply_flow_BC/_aa/_aaax`): inlet/outlet equilibrium was stamped onto ALL
  face cells including (partially) solid ones, pumping a sealed porous cavity
  (rho 0↔4.5e9). Solid-bearing face cells are now skipped.
- **ax BC banner name map** (`LBM_ax/_info.py`): labels {1:wall, 2:inlet,
  3:outlet} were inverted vs the `BC_FLOW` enum (labels only; assignment was
  always correct).
- **`TI_ADV_OPT` env knob** (`config/_config_loader.py`): `TI_ADV_OPT=0` ->
  `ti.init(advanced_optimization=False)` to cut LLVM compile peak memory for
  the fused multiphysics kernels on RAM-constrained machines.

### — Workspace cleanup and documentation reorganization

#### Maintenance / Cleanup
- **Workspace cleanup (~1.2 GB of gitignored run artifacts removed)**:
  - 137 directories: `output*` (incl. `output/` 594 MB), `sampling*`, `vtk*`,
    `tools_work/` (556 MB diagnostic work area), and Python caches
    (`.mypy_cache`, `.pytest_cache`, `.ruff_cache`, `.uvcache`, `__pycache__`).
  - Root probe/temp scripts (`probe_ax_*.py`, `_tmp_*.py` x4, `_cleanup_probe_test.py`,
    `_probe_dsh_env_test.py`), `bdy_dump_*.npz`, and generated
    `docs/dev/lbm-algorithm*` / `lbm-architecture*` diagram byproducts.
  - All files were untracked (gitignored); the git-tracked codebase was untouched.
- **Docs reorganized**:
  - Audit reports moved root -> `docs/audit/` via `git mv` (history preserved):
    `CODE_AUDIT.md`, `CODE_SCAN_REPORT.md`, `THEORY_ANALYSIS_REPORT.md`,
    `THEORY_ANALYSIS_REPORT_REVIEW.md`, `verify_theory.py`. Cross-references updated in
    `docs/INDEX.md`, `docs/PLAN.md`, `docs/dev/dpm-experimental-decision.md`,
    `docs/dev/et-mrt-inout-investigation.md`.
  - `CONTRIBUTING.md` slimmed 59 KB -> 15 KB (730 -> 284 lines): all dated fix/audit logs
    ( ->) extracted to `docs/archive/AGENTS_HISTORY.md` (chronological,
    content verified verbatim against HEAD). `CONTRIBUTING.md` is now the living guide only,
    with a pointer to the history doc.
  - `docs/INDEX.md` and `README.md` updated for the new `docs/audit/` +
    `docs/archive/AGENTS_HISTORY.md` layout.

### — Audit refresh and workflow hardening

#### Fixed
- Refreshed code-audit and static-scan metrics to HEAD `5cdf601`; current complexity gate is empty (0 functions at CC >=30).
- Added z-aware 3D point sampling and corrected axisymmetric center sampling coordinates.
- Preserved Park outlet-flux sampling in the configuration generator and corrected 3D mass-probe units.
- Synchronized thermal MRT relaxation rates after diffusivity setters across solver formats.
- Added Taichi temporary-cache ignore rules and removed stale API-path/lint configuration entries.

#### Verification
- Ruff passes for `src/`, `tests/`, `scripts/`, and `examples/`.
- Python compileall passes; pytest collection reports 724 tests with 0 collection errors.

### — AA full BC coverage · SLBM parity · ET streaming · sparse + consolidation

#### Added
- **LBM2D AA full BC coverage**: NEBB (Zou/He), BOUZIDI (q-interpolation curved wall),
  REGULARIZED (stress-tensor reconstruction) for AA streaming — `_bchandler.py`
  (`apply_NEBB_flow_face_AA` + Bouzidi/Regularized AA variants), `_boundary.py`
  (`Boundary_condition_NEBB_AA` face orchestrator), `_evolution.py`
  (`_apply_boundary_NEBB_AA`; NEBB no longer falls back to NEE_AA)
  — tests: `tests/flow/test_lbm2d_nebb_aa.py` (16), `test_lbm2d_bouzidi_aa.py` (18),
  `test_lbm2d_regularized_aa.py` (28)
- **SLBM flow parity + IBM**: unified force (`_slbm_force` = ext_f + dpm + ibm),
  unconditional Guo force application, MRT feq parity fix (≡ BGK to 15 digits),
  streaming-model-aware omega compensation (`common/_ibm.py`)
  — `tests/flow/test_lbm2d_slbm_flow.py` (20)
- **ET streaming (LBM2D)**: full twisted-pull implementation (NEE/ES/wall/corner BC,
  `_step_et`) + strip-snapshot race fix + MRT f64 meq fix — mass-stable inlet/outlet
  — `tests/flow/test_lbm2d_et.py` (5/5); investigation: `docs/dev/et-mrt-inout-investigation.md`

#### Changed
- **Module consolidation**: shared modules moved to `src/LBM/common/` (`_eq`, `_ibm`,
  `_reaction_base`, `_scalar_base`, `_shared_io`, `_specie_base`, `_thermal_base`,
  new `_snode.py`); config subsystem moved to `src/LBM/config/` (`_case_factory`,
  `_config_loader`, `_config_validator`)
- **Sparse macro fields**: unified allocation on a shared snode — sparse=dense bitwise
  verified across the 36-config matrix

#### Fixed
- **3D sparse segfaults**: OOB write in AB streaming wrap branch; padding-region guard
  for grouped sparse iteration when `nz % blk != 0`
- **Chemistry regression**: drop molemass factor in analytical reaction; restore drho gas source

#### Docs
- `docs/dev/sparse-macro-fields.md` — sparse macro field unification notes
- `docs/dev/et-mrt-inout-investigation.md` — ET MRT inlet/outlet root-cause + fix
- BC docs updated for AA NEBB/BOUZIDI/REGULARIZED coverage

#### Maintenance / Cleanup
- **Removed ~450 disposable files**: `scripts/archive/` (198 frozen diagnostic scripts),
  `notebook/` (+ `notebook/log/*.log`), `.hermes/`, `tests/benchmark/run_*` generated
  configs/logs/vtk/output, `tests/debug_*.py`, `data/stl/` (byte-identical duplicates of
  `src/LBM/GEO/stl_repo/`), `examples/benchmark/validation_images/`, `benchmark_results.csv`,
  and one-off diag/sweep scripts in `scripts/`. All recoverable via git history.
- **LBM3D `import_checkpoint` decomposition**: monolithic checkpoint restore split into
  section loaders (`_ckpt_load_metadata/flow/bc_state/temperature/chemistry/poro`) that reuse
  the shared `Common` helpers `_ckpt_restore_stacked` / `_ckpt_restore_scalar_gG` — mirrors the
  LBM2D refactor and removes duplicated stacking logic (bitwise roundtrip test still passes).
- Docs: `docs/README_zh.md` directory tree updated (scripts/, DPM/, data/reference).

### — Boundary-condition fixes · streaming naming unification · tooling

#### Added
- **Case factory**: `src/LBM/config/_case_factory.py` — config-driven case runs (`tests/misc/test_case_factory.py`, `test_config_driven_run.py`)
- **WSL OOM preflight gate**: `scripts/preflight.py` evaluates flash-exit risk before commits (`make preflight`)
- **LBM3D NEBB edge/corner reconstruction**: `_boundary.py` edge/corner reconstruction + S_MAGIC=1.0
- **LBM_ax AA z-face flow BC**: `apply_flow_BC_aa` (dual-buffer writes G_buffer+G_comp)

#### Fixed
- **LBM3D scalar BC normalization**: species raw_S init + boundary raw_S pin (target = S_BC·ρ, Yall scale-invariant)
- **LBM2D AA scalar BC normalization**: `apply_NEE_scalar_AA_face` gains is_temperature/rho params (species target = S·ρ)
- **LBM3D AA long-range divergence**: boundary-aware kernel IO (periodic wrap / OOB clamp+discard), inlet velocity override,
  skip NEE reconstruction on periodic faces, inlet switched to ES full-direction BC
- **set_viscosity syncs MRT shear rates**: LBM2D s_mrt / LBM3D s_mrt_D3Q19

#### Changed
- **Streaming naming unification**: SPLIT->AB, EVENODD->AA, SIMPLIFIED->SLBM (kernel methods, docs, scripts)
- **Pre-commit hook dual-platform**: Windows `.venv\Scripts\python.exe` / WSL `.venv_wsl/bin/python`
- **Makefile dual-platform**: unified Windows/WSL Python resolution entry point
- **CI simplification**: streamlined GitHub workflow + pre-commit

#### Docs
- `docs/dev/boundary-condition-theory.md` — BC algorithm taxonomy + cross-format matrix
- README / docs/INDEX cleanup (streaming names, validation table, doc navigation)

### Added
- **Boundary dual-buffer**: Pre-kernel NEE for AA streaming to fix boundary timing
- **Chemical subcycling**: configurable `chemistrySubcycle` to skip chemistry every N steps
- **SpecieMixin refactor**: Extract common species thermodynamics into `_specie_base.py` (~200 lines shared across 2D/3D)
- **ThermalBase extract**: `_thermal_base.py` with shared fluid/solid thermal functions (~186 lines)
- **Steady-state detection**: config-driven convergence check (YAML `steadyState` section)
- **Solid skip in SPLIT kernels**: prevent NaN from velocity amplification at solid cells
- **LBM_ax solid skip**: geometry with obstacles no longer NaN in axial mode

### Fixed
- **MRT conservation**: float64 back-transform to prevent negative density
- **D3Q7 scalar MRT**: ghost moment relaxation factor correction
- **AA scalar streaming**: parity flag fix for even/odd step pattern
- **Chemical reaction heat sign**: exothermic reactions now correctly heat the solid
- **Self-limiting cap**: species concentration capped relative to ambient
- **Omega cap**: unified 1.8 limit across all BGK kernels
- **Temperature init order**: S fields must be set before `init_simulation`
- **LBM3D SPLIT t increment**: time now advances in SPLIT mode
- **Star imports**: 22 files converted from `from ... import *` to explicit imports
- **Mixin class naming**: 14 classes renamed from `LBM2D_BASE` to `LBM2DBase`

### Cleaned Up
- **Dead code removal**: root-level test scripts (`test_biomass_pyrolysis.py`, `validate_porous_analytical.py`)
- **Archive cleanup**: obsolete scripts/tests moved to `tests/archive/`
- **Benchmark data**: VTK files removed from tracking; `.gitignore` updated for `output/`, `results/`, `tests/benchmark/*/vtk/`
- **Ruff ignore list**: reduced from 16 to 13 rules (F405,F403,N811,W293 cleaned up)
- **Pre-commit config**: added ruff check, ruff format check, no-future-annotations hook

### Code Quality
- **CODE_AUDIT.md**: 47 files, 20,714 LOC, 14 issue categories documented
- **Docstring sweep**: `_initialize.py`, `_thermal.py` (2D+3D) from 0% to 100%
- **Matrix validation**: moved from import-time execution to test suite
- **OOM protection**: conftest.py with 7 environment variables forcing single-thread

## [0.1.0] — Mainline

### Architecture
- D2Q9 / D3Q19 lattice support with SPLIT and AA (even-odd) streaming
- BGK and MRT collision models (inlined matrix variants)
- Temperature field (TF fluid + TS solid) with D2Q5/D3Q7 scalar transport
- Multi-species chemistry with Arrhenius kinetics (6-step Park pyrolysis model)
- Porous media correction (eps scaling) for resolved geometry
- Axisymmetric LBM (LBM_ax) with r-factor scaling

### Features
- YAML-driven simulation configuration
- CLI entry point (`lbm` / `cli.py`)
- Steady-state, production, restart, and verify run modes
- VTK/CSV output with configurable sampling
- Reaction heat feedback with dS source terms
- Radiation (Rosseland model) for solid temperature
- Chemical subcycling with configurable skip interval
- Species fixed/non-fixed distinction with dS reset

### Testing
- bench(gpu): add `chain_pending_gpu_abs.py` to sequence the pending SLBM-fold and ax swap-fold A/Bs after the queued NEE A/B releases its shared worktree; barrier needs JSON + worktree release, each arm keeps its idle/liveness gates (no kernel change, no speedup claim)
- 66 test files covering flow, scalar transport, chemistry, axisym, MRT
- Thermal diffusion steady-state validation (R² > 0.99)
- MRT matrix verification against analytical computation
- OOM-guarded conftest for CI environments
- experiments: `reaction_sink_profile.py` 把一帧的 `specie_*_dS` 按 dt 与反应焓换成瓦并按深度分箱；60 s 读数 = 干燥 3.55 W + 热解 3.26 W（净输入的 31 %），其中 4 mm 以内 6.41 W、核心 0.39 W ⇒ 核心冷不是化学吸热造成（audit 5.288）。
