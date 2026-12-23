# ax 产气体积源投影：source 需求在生产腿上跑通（）

分支 `feat/ax-idealgas-expansion-source`。前序：`pyrolysis_requirements_to_format.md`
（④ 路线 10 000 步 A/B）、`ax_pyro_volume_projection_dt_envelope.md`（residual 的 NaN 结案）。

判决台：`scripts/experiments/ax688_pyro_long_canary.py --config configs/ax688_proj_on_probe.yaml`
门：`tests/axisym/test_ax_pyro_volume_projection.py`（本轮新增两条腿，见 §3）。

## 1. 根因：`residual` 需求在**本配置自己的边界条件**下是死路

`ax688_proj_on_probe.yaml` 的 BC 是 `down: inlet` + `up: outlet_pressure`（**有入口驱动**），
而它**没有声明 `pyroVolumeProjectionDemand`**，因此走默认 `residual`
（`d = drho − div(ρu)`）。

`residual` 要求投影去消掉**已发育流场本身携带的散度**。在一个有入口驱动的域上，那个散度
不是产气源：实测 peak `|div(ρu)|` 9.5e-3 对注入量 2.0e-5（**470×**），入口列 **510×**。
而一个 all-Neumann 的 `du` **改不了造成它的边界通量** ⇒ BC 盖章与投影互相拆台，
环路增益 > 1（实测 `|d|` 每步涨 198×）⇒ NaN。

这就是此前"5000 步 NaN"的直接原因——**不是投影这个机制不行，是这个配置选了它唯一算错的
需求形式**。

## 2. 修法与实测：只换需求形式，不动任何核

`residual → source`（`_io.py:967` 的键 `basic.pyroVolumeProjectionDemand`），
其余三个旋钮（`Relaxation: 0.05` / `Iters: 16` / `expansion` 默认 off）一字未动，
**求解器代码零改动**（本轮 `git diff --stat` 只碰一个配置 + 一个测试文件）。

同一配置、同一夹具、同一 DT：

| 量 | `residual`（旧） | `source`（新） |
|---|---|---|
| 结局 | **NaN @ index 5000**（t = 25 s） | **SURVIVED 6000 steps**（179 s） |
| step-0 `u_max` | 0.05000 → **0.06084（+22 %）**，而此刻 `drho ≡ 0` | 0.05000（**逐位保持**） |
| `u_max` 轨迹 | — | 0.05000 → 0.06770 → 0.09009 → **0.09588** |
| 对 0.3 限幅器 | — | 峰值 **32 %**，健康 |
| `T_c` @5999 | — | 650 K（正常升温） |
| `solid` @5999 | — | 99.90 % |

三条独立读数互相印证：① **源为零时是空操作**（step-0 不再改入口流场，
这正是 §1 那条"灾难级签名"的反面）；② 响应有界且远离限幅器（之前 10 000 步 A/B 里
`u_max` 顶到 0.30000 的削顶读数同源于此）；③ 热化学账正常演化
（`wood` 159440 → 159188、`intermediate`/`tar`/`char` 单调长出）。

## 3. 新增的门（零 JIT，默认道）：把"惰性"变成会执行的东西

本轮之前，"源为零必须是空操作"这条契约**只存在于散文里**（`pyro_projection_dt_envelope`
§5 的修法定义），没有任何门钉它。现有门只有**活性腿**（"非零需求必须动"），
**缺回归地板**——于是一道门可以只看见"什么都没发生"而照样绿。

`tests/axisym/test_ax_pyro_volume_projection.py` 两条互补腿：

- `test_zero_source_must_be_a_no_op_for_the_source_demand`：**逐位**断言
  `G_buffer` 在零源下 `solve_apply` 前后 `array_equal`。判据是**位级**而非容差，
  因为契约是"解出了 φ ≡ 0"，φ 非零就会动到每一个布居。
  **这条在真实现状下即绿**——即 `source` 形式的惰性本来合格，
  它此前缺的是门，不是修法。
- `test_the_source_demand_carries_a_real_non_zero_demand`：活性孪生。
  同一零产气夹具上只往轴行注入非零量，断言 `G_buffer` 确实动了。
  **没有这条，上面那条在一个死掉的投影上也会绿**（本轮建门时第一版正是靠这条的
  意图才没写成装饰门）。

## 4. 登记未做（本轮只解决 demand 一项）

1. **带源账闭合门**仍未建：本次 `gas` 96.24% vs 归档锚点 99.65%（投影 ON vs OFF 不同口径，
   且本腿只跑 6000 步）——`pyrolysis_requirements_to_format.md` §6 的验收判据 3
   **未做**。这是下一步的第一优先。
2. **投影位级 A/B 腿**：`ax_bitwise_ab.py` 的 10 条腿**不含**投影腿，投影路径目前
   没有位级惰性证据（只有缺省 OFF + pin 等于构造默认的间接保证）。
3. **`expansion`（热膨胀半边）默认 OFF**，未在本腿试装；按 `ax_gas_expansion_magnitude_ledger.py`
   §2 的读数（产气半边的 0.1%）它的优先级仍在产气之后。
4. **开口面 Dirichlet φ=0** 在生产腿上的长期合适性未评估（本腿 6000 步有界，
   但 10 000 步以上未跑）；Neumann 变体未做。
5. 该配置的两个缩放旋钮（`Relaxation: 0.05`、`Iters: 16`）仍是**数值旋钮**，
   取自 的 `α·iters` 稳定边界扫描，不是物理量——严格版最终要把它们
   换成收敛判据（残差驱动）而不是固定值。

## 5. 环境登记（本轮非本改动引入）

- `tests/core/test_ax_unwired_knob_seals.py::TestCampaignClosurePins::test_the_migration_script_still_sees_an_unpinned_leg`
  在本机 **setup 阶段 error**：`PermissionError` 建不出 `_tmp/wstmp/...` 目录。
  与 `.pytest_cache` 同一根因（WinError 5），是工作区写权限问题、**不是门变红**，
  与本轮改动无关（本轮只碰 `ax688_proj_on_probe.yaml` 与一个测试文件）。
  同模块其余 **29 passed**。