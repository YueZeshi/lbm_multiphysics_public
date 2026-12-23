# 3D 温度钳制移除：已回退，附精确根因（）

> **本文件 §5 描述的「下一轮」已于 执行完毕**：3D 的 12 处钳制已移除，根因（固相体积
> 源缺 `rhos > tol` 判据）已按 §5 第 2 步修好，第 3 步随之解锁；`park_open_3d_fex` 50 步与 1000 步
> 两腿均全有限（历史 NaN 在第 4 步）。完整证据、门与仍未做的部分见
> **tests/docs/experiments/cross_format_alignment.md**。以下原记载保持原样。

**结论先行：3D 的钳制本轮**没有**移除**，回退到归档状态。理由不是"改不动"，而是
**移除了会 NaN**，且 NaN 的真因在钳制之外。本文件记录实测过程与根因，供下一轮接手。

## 1. 分支调查（用户的记忆是对的，但内容不同）

`fix/ax-thermochem-clamp-port` 这个分支**存在**，但：

- `git log HEAD..fix/ax-thermochem-clamp-port` **为空** ⇒ 它没有 HEAD 之外的提交；
- 它**仍然带全部钳制**（3D 10 处 + 3D `_step_sources` 2 处 + 2D 3 处）。

`develop` / `feat/batch-2d` / `feat/batch-3d` 也都还带着。所以**没有任何分支做过
2D/3D 的钳制移除**——ax 那一版是唯一的先例（）。

（3D 的钳位注释写的是 `# T 钳制 [0,1] `，即**最近才被加回/标注**，不是遗漏。）

## 2. 做了什么、验证到哪一步

- 移除 12 处 3D 钳制 → 两文件 compile 通过。
- 跑**已记录的失稳腿** `configs/park_open_3d_fex.yaml`（H8 气相辐射腿，
  `docs/audit/LBM3D_STATIC_AUDIT.md` §13.5③）：
  **第 4 步 NaN**（钳制在时该腿稳定，TF_center 877.7 K）。
- 定位到**第 1 步** `TS.dS = +6678`，第 2 步 `TS = +5843`，第 3 步 `TS.dS = -1.3e19`，第 4 步 NaN。

## 3. 真根因（在钳制之外，是既有潜伏缺陷）

逐胞测量（`park_open_3d_fex`，1 步后）：

```
全域：rhos = 0 的格 613132 / 614400；真有固相的格只有 1268
肇事格 (9,15,299)（z 出口面那一列）：
    solid       = 1.66e-29      ← _denormal_，**能通过 `solid > 0` 门**
    rhos        = 1.11e-26      ← 体相热容 cp·rhos ≈ 0
    rad_surface = 2.50e-03      ← **非零**（平滑过的表面场渗进了流体格）
    → TS.dS = q / (cp·rhos) = 6678
    → T = 300 + 5843·1000 K，T⁴ 在 f32 溢出 → Inf → Inf−Inf → NaN
```

两处叠加，各自都要修：

1. **除以近零体相热容**：固体辐射的体积源被 `cp·rhos` 除，而 `rhos≈0` 的格上
   `radiation_surface` 却非零（几何平滑渗漏）。`ti.max(rhos, tol)` 把"没有固相"
   变成"除以 1e-12"＝爆炸。
2. **f32 的 T⁴ 溢出**：`ti.pow(T,4)` 在 T≈4e4 K 溢出 f32（上限≈3.4e38）→ Inf，
   `Inf−Inf` → NaN。**这才是 §13.5③ 当年那个 NaN 的物理面**，钳制只是把它盖住了
   （钳制把 T 限在带内 → T⁴ 不溢出）——典型的"钳制掩盖真缺陷"。

## 4. 本轮实际交付（安全且严格更优的部分）

| 项 | 状态 | 说明 |
|----|------|------|
| 2D 钳制移除（4+1 处） | ✅ 保留 | 与 ax 对齐；生产腿逐位不变；门有齿 |
| `quartic_exchange()` 新 helper | ✅ 保留 | `Ta⁴−T⁴ = −(T−Ta)(T+Ta)(T²+Ta²)`，恒等式、无数常数、**消掉 f32 溢出**；`solid_radiation` 与 2D 流相辐射点已改用它 |
| 3D 钳制移除（12 处） | ❌ **回退** | 会 NaN；真因是上面第 1 条（除以近零热容），**不在钳制上** |

2D 侧连同 `quartic_exchange` 一起回归：**63 passed / 0 failed**
（`test_trange_linear_map_2d` / `test_trange_band_guard` / `test_h8_fluid_radiation` /
`test_radiation` / `test_lbm2d_thermal`）。

## 5. 3D 要真正对齐 ax，顺序必须是（下一轮）

1. **先修 `radiation_surface` 的一致性**：它必须随固相库存一起为零（无固相 ⇒ 无固体表面 ⇒
   无固体辐射源），而不是在流体格里留一个平滑残值。这修的是**病灶**，不是症状。
2. **再修除数**：`q/(cp·rhos)` 在 `rhos→0` 处没有物理意义，正确做法是**按固相体积分数加权**
   或**只在固相存在处施加**（`rhos>0` 的物理判据，不是 `>tol` 的除法兜底）。
3. **然后**才移除 12 处钳制——`quartic_exchange` 已经就位，届时 f32 溢出不再是拦路虎。
4. 每步都跑 `park_open_3d_fex`（NaN canary）+ 3D 热/辐射慢道。

⚠ 这三步会改**能量账本**（此前被钳制静默丢弃的源会真的进账），所以 3D 热腿归档需要重跑，
不能像 2D 那样"带内 ⇒ 逐位不变"。这是 3D 与 2D 的本质差别：**2D 的问题纯是整流，
3D 的整流下面还压着一个真缺陷。**

## 6. 未做 / 登记
- 3D 全部保持归档（`git checkout` 复原，未留半成品）。
- 本轮净改动 = 2D 钳制移除 + `quartic_exchange` + 2D 门 + 两处陈旧断言/docstring 更新。
- 2D 的 Arrhenius LUT 下限平台（T<300 K 冻结到 300 K 速率）仍未修，与本次正交。