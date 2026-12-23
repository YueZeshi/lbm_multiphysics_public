# 跨格式算法对标（2026-12-17）

> 代码基线：`82695ff39`（已推送到 `origin/develop`）。本轮为受控算法对标，不跑生产长腿。
> 格式：`LBM2D` / `LBM3D` / `LBM_ax`。判读口径：静态公式覆盖 + 受控数值门；不把 WIP 路径与 AB+BGK 生产路径混判。

## 1. 静态公式覆盖

命令：

```bash
.venv/Scripts/python.exe scripts/experiments/extract_kernel_formulas.py census
.venv/Scripts/python.exe scripts/run_tests_serialized.py tests/misc/test_extract_kernel_formulas.py
```

结果：仪器活性门 PASS（18.6 s）。census 显示三格式共同覆盖平衡态、碰撞 BGK/MRT、宏量恢复、流送、边界闭合、源项等角色。结构性缺席：

| 角色 | 缺席格式 | 判读 |
|---|---|---|
| `diffusivity-model` | 2D / 3D | ax/common 独有语义；跨格式物性不可直接搬 |
| `face-exchange-accounting` | 2D | 3D 格面 FV + ax 环体积 FV；2D 仍无保守面通量账 |
| `source-injection-exchange` / `source-injection-radiation` | 2D / 3D | ax 内联、common 共享；2D/3D 的角色被融合核吸收，不等于物理缺席 |
| `storage-convention` / `subcycle` | 2D / 3D / common | ax 特有 |

结论：静态门前提出**能力不对称**，不是纯数值误差；其中 2D 面通量记账缺位与此前守恒审计一致。

## 2. 三家族开关声明与 2D 编译活性

命令：

```bash
.venv/Scripts/python.exe scripts/run_tests_serialized.py tests/core/test_capacity_ref_three_family_parity.py
```

结果：PASS（29.6 s）。`_p_capacity_ref` 在 `LBM2D/_core.py`、`LBM3D/_core.py`、`LBM_ax/_core.py` 各声明一次默认值；loader 是唯一合法写入点；2D 两条 `ti.static` 分支都能编译并给出可区分容量。

## 3. 2D/3D 热口径受控对标

命令：

```bash
.venv/Scripts/python.exe scripts/run_tests_serialized.py tests/flow/test_cross_format_tf_convention.py --lane all --no-retry
```

首次执行红，根因不是物理口径，而是夹具没有给 3D 保守 faceFlux 固相算子提供非周期 TS 面：

```text
ValueError: thermalPropertiesSolid.solidConduction = faceFlux does not implement a periodic scalar face (face 0)
```

修正夹具（六个 TS 面给 `BC.zeroGradient`，纯 0-D 换热不引入边界通量）后复跑：PASS（42.7 s）。判据仍是 2D/3D 的 TF/TS 相对差 `< 2e-3`，且温度朝解析平衡收敛。

## 4. 2D/3D 体积力动量守恒黄金判据

命令：

```bash
.venv/Scripts/python.exe scripts/experiments/force_momentum_gold_crossfmt.py
```

结果（`d<u_x>/dt = g`，`nu=0.05`、`g=1e-4`、300 步）：

| 路径 | 斜率/g | 偏差 | 判定 |
|---|---:|---:|---|
| 2D BGK | 1.00002 | +1.96e-05 | OK |
| 3D BGK | 1.00000 | −1.47e-06 | OK |
| 3D MRT | 1.00000 | +9.14e-07 | OK |

旧 `set_guo_velocity_shift(False)` 逃生舱按名字 ValueError，力注入始终全权重。

## 5. 三格式标量边界线性剖面（当前存量红）

命令：

```bash
.venv/Scripts/python.exe scripts/run_tests_serialized.py tests/scalar/test_scalar_boundary_cross_format.py --lane all --no-retry --pytest-args "-k cross_format_agreement -vv --tb=short"
```

第一次执行先被 faceFlux 的非周期面要求挡住：3D 的 TS 面默认周期、ax 的 z 向流面周期。夹具已改为 3D TS 全零梯度、ax 的 z 流面改为 wall（纯扩散无体积力，v=0）。复跑后暴露当前真实失败：

```text
AssertionError: LBM2D vs LBM2D max|Δ|=nan — cross-format scalar disagreement
```

即失败点在 LBM2D 自己的 5000 步导热剖面，不是 2D/3D/ax 之间的口径差。`docs/audit/full_suite_attribution_2026-11-12.md` 已把该模块登记为既有红（基线 3 failed / 新树 3 failed）。本次 gasState 硬门没有触碰 2D 标量导热/边界算子，不能把这条红归因于本次改动。

## 6. 总结

- **已证等价**：2D/3D 0-D 热口径、2D/3D BGK/MRT 体积力动量守恒、三家族容量开关声明、跨格式公式角色覆盖。
- **未证等价 / 存量红**：三格式标量边界线性剖面；当前失败是 LBM2D profile NaN，属已登记基线红，需单独定位 2D 标量边界/长时间导热路径。
- **结构差异**：2D 无保守 faceFlux 固相面账；ax 独有轴闭合/存储/子步/气固交换角色。跨格式比较必须限定 AB+BGK，并显式声明 `diffusionForm`、`fluidCapacityVolumetric`、`sourceDensity` 与 `speciesSourceBook`。
- **本轮附带修正**：两个夹具改为符合当前 faceFlux 非周期面契约；一个此前因夹具而红的门恢复 PASS，三格式标量门则把假失败推进到真实存量红。
