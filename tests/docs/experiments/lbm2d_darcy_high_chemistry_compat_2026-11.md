# LBM2D `darcy-high` × 化学反应兼容性（2026-11-29）

> 树：`develop` @ `c24c34239`（2026-11-26）· 机：本机 Windows 原生 · 参考文献读数见
> `tests/docs/experiments/biomass_gasification_feasibility_2026-10.md` §3.3。
> 读数由 `scripts/experiments/lbm2d_darcy_high_chem_compat_probe.py` 一次跑出（矩阵表即其 stdout）。

## 0. 一句话结论

**LBM2D 上 `darcy-high` 与化学反应不存在"兼容/不兼容"问题——2D 根本没有这条车道，两条配置路径都响亮拒绝，
与有没有化学无关。** 真正要小心的是"用 2D 的显式 Darcy 顶替 `darcy-high`"：本算例
（eps=0.4、nu_lu=0.03、dx=5e-4 m）显式车道的稳定性边界是 `darcy < 3.33e8 m⁻²`，
而 ax/3D 生产口径是 `6e10 m⁻²`（β=180）——在该点上"化学 + 超边阻力"十步把 T 推到 8.0e5 K，
进程仍 `exit 0`。

## 1. 两条配置路径

`porous-high` 在 2D 有两个入口，拒绝点不同：

| 配置路径 | 触发位置 | 时机（`src/LBM/run/runner.py` 阶段序） | 消息 |
|---|---|---|---|
| `porousMedia.model: darcy-high`（`porousMedia.darcy` 为 LU 制整场填充） | `src/LBM/config/_config_loader.py:1180-1184`，`hasattr(lb, "set_poro_Darcy_high")` | `:263 load_porous_config`，**化学 `:283` 之前** | `porousMedia.model 'darcy-high' is not implemented on LBM2DSolver (needs a darcy-high drag channel)` |
| `initialCondition.solid.<zone>.porousModel: darcy-high`（物理 m⁻²、mask×dx²） | `src/LBM/app.py:1226-1231`，同一 `hasattr` 守卫 | `:365/:378 load_initial_conditions`，**化学与几何都载完之后、第 1 步之前** | `porousModel: darcy-high is not available on this solver (no darcy-high drag channel — it would silently fall back to the plain Darcy lane); use darcy / darcyForchheimer / ergun` |

两条都是**能力拒绝**：读的是求解器类有没有那条车道（`hasattr`），不读 `chemicalProperties`。
门 `tests/core/test_lbm2d_darcy_high_refusal.py` 把两条路径、带/不带化学节的同一消息、
"porous 阶段早于化学阶段"的阶段序、以及 3D/ax 的 accept 腿一起钉住（快道 7 passed）。

能力实测（类级 `hasattr`，不构造求解器）：

```text
set_poro_Darcy_high: LBM2DSolver False · LBM3DSolver True · LBM2DAxialSolver True
```

另一条同族守卫在 `_config_loader.py:1173-1179`：`darcy-high` 要求 AB 流送，SLBM/AA 先被拒。

## 2. 显式车道的实际边界（本算例）

2D 只有显式 Guo 力 Darcy（`src/LBM/LBM2D/_flow.py:184-185`，
`F += -eps*nu*coefDarcy[i]*v[i]`），一步映射 `m = 1 - beta`，
`beta = eps * nu_lu * coefDarcy_lu`（`coefDarcy_lu = darcy * dx²`）。本算例：

```text
nu_lu = nu*dt/dx² = 0.03      eps = 0.4      dx = 5e-4 m
beta = 0.4 * 0.03 * darcy * 2.5e-7 = 3e-9 * darcy
beta < 1  ⇔  darcy < 3.33e8 m⁻²
```

`beta` 与网格无关（`dx` 在 `coefDarcy_lu` 与 `nu_lu` 间抵消），只随 `DT` 线性移动——
所以"加密网格"救不了它，只能降 `DT`、降 `coefDarcy`、或升当地孔隙率
（`src/LBM/LBM2D/_io.py:188-192` 的 `_DRAG_REMEDY`，与 `src/LBM/common/_shared_io.py:448-506`
的 `_warn_explicit_drag_stability` 一致）。

## 3. 探针矩阵（脚本生成）

`configs/studies/biomass_gasifier_2d.yaml` 的逐腿单点改动，`--skip-preflight`，`python -m cli`：

| leg | rc | beta_upper | beta_kernel | steps | vmax | tmax [K] | 判决 |
|---|---|---|---|---|---|---|---|
| solid-darcy-high | 1 | -- | -- | -- | -- | -- | 能力拒绝（化学在场） |
| porous-darcy-high | 1 | -- | -- | -- | -- | -- | 能力拒绝（化学未载） |
| explicit-2.5e6 | 0 | -- | -- | 200 | 0.04329 | 938.1 | **兼容车道跑通** |
| explicit-beta1 | 0 | 2.5 | -- | 40 | 0.02000 | 925.5 | β=1，`m=0`，速度钉在入口值 |
| explicit-6e10 | 0 | 450 | 180 | 10 | 0.02039 | **8.019e5** | 超边阻力 + 化学 → 热爆 |
| control-nochem-6e10 | 0 | 450 | 180 | 10 | 0.02039 | 921.8 | 只超边、无化学：10 步内不动 |
| control-chem-2.5e6-10st | 0 | -- | -- | 10 | 0.02039 | 921.8 | 只化学、无超边：10 步内不动 |

要点：

* **拒绝腿与化学完全无关**：有没有化学节，`ValueError` 文本逐字相同（门里的 `test_chemistry_presence_does_not_change_the_refusal`）。
* **兼容车道就是出厂算例那条**：`darcy: 2.5e6`（β=0.0075）200 步跑通，vmax 0.0433、Tmax 938 K，
  与 `biomass_gasification_feasibility_2026-10.md` §3.3 的 60 s 结论同族。
* **β=1 不是"稳定边界"而是"零流动"**：`m=1-β=0`，内部速度被压回入口值（vmax 0.0200），
  物理上等于没有发展流动——所以可用区间是 β 明显小于 1，不是"小于等于 1"。
* **超边阻力单独不炸、化学单独不炸，两者同场才炸**：10 步窗口里 β=180 无化学与 β=0.0075 有化学的
  Tmax 都是 921.8 K；β=180 + 化学 10 步到 8.0e5 K。这是耦合项（阻力进入量/组分通量后在反应源上放大），
  不是纯流场发散。
* **`exit 0`**：生产模式没有 NaN 门，热爆仍然 exit 0（与可行性报告 §3.2 的 defect D-gas2 同形）。

## 4. 对使用者的三条建议

1. 2D 想"大 Darcy"：只能降 `DT`、降 `darcy`、或升孔隙率；把 ax/3D 的 `6e10`（或任何
   `darcy > 3.33e8` 的本算例值）搬到 2D，等于把 `m` 推到负几百，读数不可用。
2. 需要 `darcy-high` 这条隐式车道本身：用 3D（AB）或 ax——两者的 `set_poro_Darcy_high` 真实存在，
   且 `porousMedia.model` 路径会先 `arm_darcy_high_lane()` 再建场。
3. 化学与多孔在 2D 同时开时，先看加载期 `upper-bound drag rate beta = ...` 那条 WARNING：
   `eps*beta_upper` ≥ 1 就已经在讨论"发散"，而不是"精度"。

## 5. 已知缺口（未修，登记）

* **`--check-config` 对这两条能力拒绝是瞎的**：两条 darcy-high 配置都能 `PASSED`，只有跑到
  solver 建立后的加载阶段才拒。ax 侧同样（`biomass_gasification_feasibility_2026-10.md:171` 已记）。
  修法要么让 `-k` 构造求解器（重），要么在校验器里按 `basic.dimension` 复制一份能力表（易漂）；
  本次不改，只登记。
* **发散仍 `exit 0`**：`explicit-6e10` 是 D-gas2 的又一实例；生产模式是否要 NaN/温度合理性门
  是独立议题（会改一批算例的退出码），本次不改。

## 6. 复算

```powershell
$env:PYTHONIOENCODING='utf-8'
.venv\Scripts\python.exe scripts\experiments\lbm2d_darcy_high_chem_compat_probe.py --out _tmp\dh2d_compat.md
.venv\Scripts\python.exe -m pytest tests\core\test_lbm2d_darcy_high_refusal.py -q
```

单腿：`... --only explicit-6e10`。脚本用 `scripts/workspace_tmp.py::scratch_dir` 生成临时配置，
不写 `configs/`（临时 yaml 也不会留在被 gitignore 的 `configs/my_case*.yaml`）。
