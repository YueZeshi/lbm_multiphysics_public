# Handoff: 2D Park6 浓度/角点问题（2026-12-20）

机名：yuezeshi 本机 · 代码树 `/home/yuezeshi/lbm_multiphysics` · 数据 `/data/yuezeshi/lbm_multiphysics`

## 1. 当前状态

- 工作分支：`work/packed-bed-local-integration`（HEAD `ed6c6a610`），工作树有大量既有改动，**不要 reset/clean**。
- 集成分支：`develop` = `fd601a6dc`，已推送到 `origin/develop`。
- 最近合并的远端分支：`fix/2d-concentration-transport`（提交 `fd601a6dc`，见第 3 节）。

## 2. 已完成、不要重做的修复

1. **checkpoint 丢气相分布**：`src/LBM/LBM2D/_io_output.py` 物种原来保存的是从未更新的镜像 `sp.g`（全零），已改为保存 `g_comp`/`G_comp`（提交 `ed6c6a610`，develop `64ac79dc2`）。
   验证：探针续算后 tar 场和 281.6 → 284.4 连续，不再归零。
2. **远端浓度修复** `fd601a6dc`（作者 Zeshi Yue）：每个非 FIX 物种（含惰性）独立碰撞/流送/边界，删除 `S=max(0,φ/ρ)` 钳位与惰性残余重算，扩散通量用修正速度 `u_c = Σ_j D_j ∇(C_j)/ρ` 闭合。
   自带门 `tests/scalar/test_lbm2d_concentration_independent_species.py` 8 条腿通过；稳定性探针显示 D 比 20 时组成偏差 7.6e-2 → 2.6e-3，所有工况有限、无负物种。

## 3. 当前要解决的问题

在 `develop` 代码上全新复现 200 µm 颗粒解析 Park6 算例，**在 step 89,000（t = 4.45 s）发散**：

```
FloatingPointError: nonfinite Park6 field/species at first sampled bad step 89000:
['rho', 'tar_S', 'syngas_S', 'N2_S']
```

诊断（读 `nonfinite_first_step_000089000.npz`）：

- 非有限的格点只有 **(0,0) 和 (0,799)** 两个，即入口面与上下壁面的角点；
- 角点 `rho = NaN`，相邻内部格 `rho(1,0) = 1.0` 正常；
- 气相物种在角点也是 NaN（`S = φ/ρ` 的连带结果），而 `wood_S / TF_S / TS_S / coefDarcy` 全部有限；
- 出口列正常，**全域 `u_x ≥ 0`，没有任何回流**（所以不是出口边界问题）；
- 角点速度 ux = uy = 0（入口与壁面约束叠加）。

判断：入口 fixedValue 与壁面 noSlip 在角点同时写同一格、顺序冲突，角点 ρ 变成 NaN，随后被 `apply_corner_equilibrium` 传播。旧代码跑同一算例没报错，说明新实现改变了角点处的运算顺序或除零保护。

## 4. 复现方法

配置（已在仓库里）：

- Park6 manifest：`configs/packed_disks_2d_park6_200um_table10_newcode_20261220.json`
- 运行目录：`/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_200um_phi50_park6_table10_newcode_20261220`
- 诊断 dump：`.../diagnostics/nonfinite_first_step_000089000.npz`
- 失败日志：`.../segment_logs/park6_from_000000001_to_000200001.log`

新代码需要从 `develop` 的 src 运行（工作树里是旧分支代码）：

```bash
git worktree add /tmp/newcode develop
PYTHONPATH=/tmp/newcode/src .venv/bin/python scripts/experiments/continue_packed_bed_park6_guarded.py \
  --run /data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_200um_phi50_park6_table10_newcode_20261220 \
  --park6-manifest configs/packed_disks_2d_park6_200um_table10_newcode_20261220.json \
  --until-time-s 1500 --segment-seconds 10 --max-segment-steps 200000 \
  --stop-after-seconds 3600 --max-wall-slice-seconds 3600 \
  --initial-step <latest paired step> --arch cuda --poll-seconds 60
```

（该目录已在 step 89,000 停止；重新从配对 checkpoint 续算即可复现或验证修复。）

## 5. 建议的修法

1. 读 `src/LBM/LBM2D/_boundary.py` 的角点段：AB 约 214–256 行、ET 约 317–350 行、另有 698–700 行的标量角点补齐。注释已写明"角点的 ρ 和 v 必须先由面 BC 设好，再由 `apply_corner_equilibrium` 写平衡态"。
2. 最小干预：角点平衡 pass 之前，把角点 ρ 显式钉为相邻内部格的值（或入口值 1.0），并让壁面速度优先。角点没有唯一物理 BC，钉住是合理的最小处理。
3. 按 R13 覆盖 2D 的 AB/AA/ET，并检查 3D/ax 的对应角点；一次性改三处或显式登记为什么只改一处。
4. 门：复用仓库里现成的 corner canary 算例，断言四个角点的 ρ 有限且 `|ρ−1|` 有界；种回验证（mutation）证明门有牙。

## 6. 修复后的守恒核查（用户口径）

闭合判据：

```
wood(0) = wood(t) + intermediate(t) + char(t) + 累计出口 tar + 累计出口 syngas
```

要点：

- 出口通量的正确测度：每步出口列 `Σ_j u_x·S`（**不乘 dx**），再对时间积分；这与场和是同一无量纲测度。
- 入口若有回流，必须从出口积分里扣掉。
- 惰性单独一条账：`N2 入口 = N2 出口 + 域内 N2 变化`，这是出口边界守恒性最灵敏的判据。
- 现有工具 `scripts/experiments/outlet_flux_ledger.py` 写的是逐 checkpoint 的原始通量（行值里乘了 dx），与场和比较时要除以 dx、并按步数积分。
- 残差要给出相对 `wood(0)` 的比例。

## 7. 已知注意事项

- 已完成的三个算例（200 µm 颗粒、200 µm REV v70、380 µm 纤维 F5）都是**修复前**代码跑的，它们的 tar/syngas 历史已被取代，不要当新结论引用。
- 新探针的 `equal D bitwise identical: False` 自检尚未解释。
- 两个 stash 保留着合并前的本地改动：`stash@{0}`（7 个文件）、`stash@{1}`（CHANGELOG + `_step_sources.py`），不要 drop。
- `runs/` 是指向 `/data` 的符号链接。
- R92：GPU 任务串行、长跑走守卫；一次只跑一个。
- git 身份未配置，提交时用 `git -c user.name="YUEZeshi" -c user.email="609190542@qq.com" commit ...`。
- 推送需要用专用密钥（默认 ssh 不选中它）：
  `GIT_SSH_COMMAND='ssh -i ~/.ssh/id_ed25519_lbm_gitee_v2 -o IdentitiesOnly=yes' git push origin develop`

## 8. 相关文件

| 用途 | 路径 |
|---|---|
| 浓度/边界修复 | `src/LBM/LBM2D/_step_sources.py`、`_scalarField.py`、`_evolution.py`、`_boundary.py` |
| checkpoint 修复 | `src/LBM/LBM2D/_io_output.py` |
| 角点机器 | `src/LBM/LBM2D/_boundary.py`、`_bchandler.py`（`apply_corner_equilibrium`） |
| 通量账本 | `scripts/experiments/outlet_flux_ledger.py` |
| 浓度门 | `tests/scalar/test_lbm2d_concentration_independent_species.py` |
| 既有诊断记录 | `tests/docs/experiments/park6_gas_species_reset_diagnosis_20261219.md` |
| 算例速查 | `tests/docs/experiments/park6_case_quick_reference_20261219.md` |
