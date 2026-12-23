# 多层嵌套固定网格 AMR（2D）实现与测试记录（2026-12-06）

## 范围与实现

- 树：`develop`，分支上含已合并的 `origin/develop=ff0d6eb80`（内核 launch 优化）；
  本轮改动仅新增/修改 `src/LBM/amr/` 与 AMR 测试/脚本/文档。
- 新增 `LBM.amr.NestedAMR2D`（`src/LBM/amr/_nested_2d.py`）：把两级
  `FixedAMR2D` 的界面代数递归化，支持**任意级数的静态嵌套**（实测三级，
  r=2 与 r=3）。`RefinementRegion` 新增可选 `children` 字段，坐标相对父 patch。
- 调度：父级 restrict → 父级 step → r 个子步线性插值写子级 halo → 递归推进
  子级。**每一级只用自己的 step 前/后 DDF 耦合自己的子级**：曾把祖先 DDF 传入
  递归，导致细层 halo 索引用粗层 shape 而报 `IndexError: index 20 is out of
  bounds for axis 2 with size 20`，已改为 `_advance(level)` 自洽版本。
- `coarse` / `levels[0]` / `fine_solver()` 兼容两级 API；新增 `level_solver(depth)`。
- `set_equilibrium(field_fn)` 的采样坐标是**根层粗格索引**（不是米）；可视化脚本
  曾按米写高斯中心，导致场近似均匀、质量漂移 0，已改为索引坐标 (20,10)/σ=4。

## 门禁读数

| 项目 | 读数 |
|---|---|
| `tests/amr/test_nested_amr_2d.py` | 7 passed（97.14 s，最终复跑） |
| `tests/amr/test_fixed_amr_2d.py`（两级回归） | 9 passed（84.26 s，最终复跑） |
| `scripts/check_syntax.py` | Syntax OK，0 error |
| `scripts/check_doc_links.py` | 114 files / 2527 path tokens / 1021 unique / 70 known missing，OK |
| `ruff check src/LBM/amr tests/amr scripts/experiments/amr_nested_visual_demo.py` | All checks passed（I001/F841 已修） |

新门覆盖：嵌套配置校验（margin/overlap/r）、三级初始化一致性、均匀流 40 步守恒
（质量 <1e-5、x 动量 <1e-4）、高斯脉冲 30 步有限且质量 <5e-5、深层级联动量、
r=3 嵌套 20 步守恒、两级兼容属性。

## 可视化与算例读数

`scripts/experiments/amr_nested_visual_demo.py`：40×20 粗格（dx=dt=0.001）、
r=2、两级嵌套 patch `(10:30,4:16) → (4:36,4:20)`、高斯脉冲、30 粗步：
L0 40×20 / dx 1.00 mm，L1 42×26 / 0.50 mm，L2 66×34 / 0.25 mm；
m0=8.019315872e-4，m30=8.019229203e-4，相对漂移 −1.08e-5，finite=true。
产物在 `tests/docs/experiments/nested_grid_amr_2d_2026-12-06/`：
`grid_layout.png`、`density_nested.png`、`readings.json`。

## 已知限制

- 所有级共享单一 r 与 halo；不同区不同加密比、2:1 balance 之外的跳级不支持。
- 无动态 regridding/负载平衡；细层未接热/化学/多孔/IBM/辐射。
- halo 是 Dirichlet DDF 覆盖，未做非平衡外推；强剪切界面精度未标定。
- 只覆盖 D2Q9 / AB / BGK（MRT 可用但三级门未测）/ 周期 BC。
