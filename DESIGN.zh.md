# DESIGN.zh.md — 架构与算法设计决策

> **本文为中文版，完整内容见英文版 [`DESIGN.md`](DESIGN.md)。** 中文版覆盖核心设计决策，英文版含更多实现细节。

## 核心设计：`@ti.func` 组合取代 Mixin 继承

**决策：** 将 v0.1.x 的 mixin 继承体系替换为 v0.2.0 的 `@ti.func` 组合。每个物理模块是一组 `@ti.func` 构建块，在单个 `@ti.kernel` 内被调用。

**原因：** Mixin 继承产生深 MRO 链（~8 个类），重构脆弱。`@ti.func` 是编译期内联宏——无函数调用开销，无运行时派发。显式 `ti.template` 参数传递使数据流可视化。

## 算法：三种流模式

### AB（双缓冲；原 SPLIT，拉式流，Lallemand & Luo）
每步 4 个 kernel 启动。每个 kernel 完成一个阶段：碰撞 → 推送到 F 缓冲区 → 宏量重建 → 标量输运。优点：简单、CPU 友好、易调试。缺点：4 趟全局内存，带宽约为 AA 的 2-3 倍。

### AA（偶奇交换；原 EVENODD）
单 kernel。采用偶奇模式：偶数步从邻居 f 读取，写入 f[ip][opp_q]；奇数步交换角色。无需额外缓冲区。**GPU 推荐**——省掉 F 缓冲区与多余的 kernel 启动，这是它在大网格上胜过 AB 的原因；具体倍数随机器与网格而变，现场测法见 `PROJECT.md` §Performance。

### SLBM（无分布函数；原 SIMPLIFIED）
不存储分布函数。仅存 ρ, u（每格点 4 个 float）。每步从邻居宏量场重建 f^eq，施加松弛修正。每格只存 4 个量，带宽受限 GPU 上收益最大；具体倍数随机器与网格而变，现场测法见 `PROJECT.md` §Performance。

## 碰撞模型

### BGK（Bhatnagar-Gross-Krook）
单弛豫时间。D2Q9 内联于 `_flow.py`；D2Q5/D3Q19/D3Q7 在 `_collision.py`。

### MRT（多弛豫时间）
每矩独立弛豫率。变换矩阵（M, invM）是编译期内联常量——零全局内存读取。D2Q9 MRT：10 个速率。D3Q19 MRT：19 个速率。D2Q5 MRT 已实现但已回退——守恒缺陷（M5 矩阵 m0=3*g0 破坏 ∑g 守恒）。

## 边界条件

**决策：** 数据表驱动。单个 `apply_NEE_flow_face(face, ...)` 取代 8 个重复的逐面函数——一个逐面入口 + 编译期面分派，而不是 8 份近似副本。

支持的方案：NEE（默认，最稳定）、NEBB（AA 不兼容）、ES（AA 小误差）、RegBC、Bouzidi（插值反弹）。周期边界使用编译期 `ti.static` 包装。

## 场分配

`_core.py` 中的 `_allocate_fields` 管理所有条件场。`hasattr` 防止重复分配。`delattr` 在禁用功能时释放 GPU 内存。BGK 模式跳过 MRT 字段（GPU 上每格点节省约 64 个 float）。

## 传热：LTNE + 表面对流

采用局部热非平衡（LTNE）模型，带体积热交换源项（与 Park 的 porousGasificationFoam 相同）。区分表面（外部对流，h_sav ≈ 8100 W/m³K）和内部（孔隙尺度平衡，h_sav ≈ 100000 W/m³K）——防止颗粒边界的"热短路"。

## 颗粒与离散相能力

旧版嵌入式颗粒亚网格模型（`ParticleBag`）已被移除，不应作为当前能力使用。
当前颗粒相关能力为：

- **DPM**（`src/LBM/DPM/`）：离散颗粒与 LBM 流场的欧拉-拉格朗日耦合。2D 已接入
  YAML runner（`dpmModel` 段 + `src/LBM/config/_dpm_loader.py`），3D 仅 Python API；
  导入写 `from LBM.DPM import DPM2D` / `DPM3D`（旧的顶层 ``DPM`` 包只是转发到这里的
  兼容 shim，已删除，不要再建）。详见
  [`docs/dev/dpm-experimental-decision.md`](docs/dev/dpm-experimental-decision.md)。
- **IBM**（`src/LBM/common/_ibm.py`）：浸没边界标记点及粒子动力学。

## 数据布局优化

**AOS → SOA** 迁移已在 LBM2D 中完成。每个分布分量是一个独立的 `ti.field`，拥有自己的 `dense` SNode。收益在 AA 大网格上最明显，AB 与化学密集型场景增益较小；具体幅度随机器与网格而变。

**下一步（推迟）：** FP16 混合精度（2× 带宽）、手工共享内存分块（1.5-2×）。

## 重构记录（v0.1.x → v0.2.0）

- Mixin 继承 → `@ti.func` 组合
- 8 个重复 BC 函数 → 数据表驱动
- 3D `step_aa_kernel` → 3 个 `@ti.func` 子函数
- 2D `step_split_scalar_sources` → 2 个 `@ti.func` 子函数
- 共享 IO mixin：`_shared_io.py` 消除 2D/3D 重复的 IO 实现
- 共享平衡态：`_eq.py` 合并 4 个重复的 `@ti.func`
