# R5 决策纪要 — DPM 定位：experimental → 已接线 runner

决策人: PM（lbm 项目组）
来源: R5 审计项（原快照报告已随文档清理删除，本文件是该项现存的唯一记录）

> **当前状态（以本节为准，正文中的 读数已被晋升推翻）**
>
> - 模块在 `src/LBM/DPM/`（`_base.py` + `_dpm2d.py` / `_dpm3d.py`），导入
>   `from LBM.DPM import DPM2D` / `DPM3D`。
> - **2D 已接线 runner**：YAML `dpmModel` 段 → `src/LBM/config/_dpm_loader.py`
>   → `src/LBM/run/runner.py`（默认 `start: after-steady`，checkpoint `.dpm.npz`
>   侧车）。**3D 仅 Python API**（loader 对 `dimension != 2` 直接拒绝）。
> - 门：`tests/dpm/`（耦合 / checkpoint / config 三模块）+ `scripts/select_tests.py`
>   对 `src/LBM/DPM/` 的路径映射。
> - 老包（顶层 ``DPM``，3 个文件）只是 `src/LBM/DPM/` 的兼容转发 shim（每个文件
>   两行 `from LBM.DPM ...`），已按裁决删除。**这与下面"否决删除"不冲突：删的是
>   shim，不是实现。** AGENTS R14：已删 API 不留别名。门：`git grep "from DPM\."` 为 0。

## 决策

**DPM 标记为 experimental**：支持边界限于 Python API 手动耦合（`examples/DPM/`
模式）；YAML runner 不提供 DPM 配置段，`_config_validator` 对 `particleModel`
维持废弃报错；`_has_dpm` 挂点保留（编译期常 False，零运行时开销），接线前不得移除。

## 为什么不删（ 备选方案 3，否决）

实现完整（Stokes/过渡/Newton 阻力、重力浮力、Brownian、DRW 湍流扩散、壁面
反弹/逃逸/捕获、单向/双向耦合）且有示例价值；删除实现会留下死引用，所以保留。

## 晋升为正式特性的标准（接线 PR 必须满足）

1. `tests/` 覆盖：2D/3D 各至少 1 个沉降基准（终端速度与 Stokes 解误差 < 5%）
   + 双向耦合动量守恒检查。
2. YAML `dpmModel` 配置段：loader + validator + 至少 1 个 config 模板。
3. runner 主循环接入：coupling 频率可配，checkpoint 往返测试含颗粒状态。
4. 文档：README 特性表由 experimental 转正，示例迁移至 config 驱动。

## 达成情况

- **criterion 1 ✅**：`tests/dpm/test_dpm2d_coupling.py` — Stokes 终端沉降误差
  在 5% 判据内 + 双向耦合对称性测试。
- **criterion 2 ✅**：`dpmModel` 段（`_dpm_loader.py`）+ 模板
  `configs/dpm_settling_2d.yaml` + `tests/dpm/test_dpm_config.py`。
- **criterion 3 🔶**：runner 接线完成（production/verify + `after-steady` 相位
  + `.dpm.npz` checkpoint 侧车），checkpoint 往返由
  `tests/dpm/test_dpm_checkpoint.py` 覆盖；**但 coupling 频率不可配** —— 每步
  耦合，`_dpm_loader` 无 `couplingInterval` 类键。
- **criterion 4 🔶**：`DESIGN.md` §Particle Transport 已转正并写明导入契约；
  README 无 DPM 特性条目；`examples/DPM/` 的示例仍是 Python API 直接实例化
  （未迁移为 config 驱动，config 驱动路径与示例并存）。

设计（用户确认）：DPM 默认 `start: after-steady` —— 流场先收敛（steadyState 段
检测），随后进入 DPM 跟踪相位（duration 秒；单向 = 冻结流场纯粒子步进，双向 =
流场继续步进）。

## 已知开放缺陷

DPM2D 边界内核对穿出域的颗粒处理不完整：reflect 未能拦住高速穿底颗粒，颗粒深
出域后 active/速度状态冻结不一致。修复前沉降类模板建议 `wallBC: escape`
或缩短 duration。
