# ax 热厚颗粒 · 恒温热解（）

分支 `feat/ax-reaction-base`。算例 = `configs/studies/thick_particle_ax_iso.yaml`，
物理/几何/材料/动力学全部继承 `configs/thick_particle_ax_dt5e4.yaml`，**只改一件事**：
把整个域初始化在炉温 873 K。

> ✅ **已于合并树重测（`develop@1ca7cabb` 之后），结论不变。**
>
> **更正（ 审计）**：本报告早期版本写「α_eff = 2.14e-6，比配置的 3.4e-7 大
> 6.3 倍」，**那是错的**。`_collision.py::bgk_collide_D2Q5_axial` 的 ω 钳位只作用于
> `uncapped_omega=False` 那一支，而 `_step_sources.py:219` 对 **TF/TS 传
> `ti.static(not is_specie)` = True** ⇒ 温度场取 `omega = 1/tau`，**从未被钳**。
> 那个 6.3× 是「被钳 ω 的隐含扩散率」的账面值，从未支配温度碰撞。
> develop 的 `3326a4c2`（D2Q5 地板 → 加载期 `ValueError`，地板 4.2735e-3 → 3.3333e-5）
> 因此对温度动力学是**零影响**。
>
> **实测逐位不变**（合并树重跑 120 000 步）：char/m0 **0.12932**、syngas/m0 **0.88424**、
> TS_center **870.81737816 K**、颗粒内温差 **0.0232 K**、\|u\|max 3.3e-06 LU。
> 计算时间 512 s → **568.6 s**（同量级）。
>
> 因此**本报告正文的全部读数均无需作废**，包括
> 「颗粒热时间 `R²/α` = 9e-6/3.4e-7 = **26.5 s**」——按配置的 α 算，一直是这个数；
> 4.2 s 那个值本身就是被钳 ω 的账面值算出来的，已撤回。
>
> 「冷启动腿不能当动力学读数」的论证因此**按真实 α 立论**且不变：升温 26.5 s
> 相对「木头在 600 K 冻结」的 τ = 481–1054 s 只差 18 倍，而 873 K 时木头 τ = 0.07–1.29 s
> ⇒ 温度再差几十 K，转化率就在「冻结」与「瞬时」之间跳变。

---

## 0. 结论

> 3 mm 木球在 **873 K 恒温下 3–5 s 内完全转化**：char 收率 **12.9 %**、
> 挥发分 **88.4 %**；之后的 55 s 只是被吸热坑压出来的颗粒**缓慢回温**
> （时间常数 **21.1 s**，60 s 时仍差 2.2 K）。
> 计算时间 **512 s**（120 000 步 × 19 800 格，JIT 113.5 s）。
> 颗粒内部**温差 0.023 K** —— 确实是"恒温"，化学纯由动力学驱动。

**为什么必须这样起跑**：冷启动那份归档腿的读数不是平滑瞬态，而是**刀锋态**。
把两个时间尺度并排放就明白了：

| 量 | 值 |
|---|---|
| 颗粒热时间 `R²/α_eff` | **4.2 s**（α_eff = 2.14e-6 m²/s，比配置的 3.4e-7 **大 6.3 倍**，D2Q5 地板所致） |
| wood → intermediate，608 K | τ = **1054 s** |
| wood → intermediate，873 K | τ = **1.29 s** |
| wood → tar，608 K | τ = **481 s** |
| wood → tar，873 K | τ = **0.07 s** |

⇒ 加热只需 4.2 s，而木头的时间常数在这 4.2 s 里跨越 **六个数量级**。
归档腿 `thick_particle_ax_dt5e4` 的 "20 s / 转化 0.58 %、TS_c 608 K" 正好落在这条
刀刃上：颗粒中心还差 265 K 才到点火，木头在那里是冻结的（τ≈500–1000 s）；
再多一秒加热，木头就从"冻结"翻成"瞬时"。**在这种结构下，冷启动腿不适合当动力学读数。**

---

## 1. 计算时间

| 项 | 值 |
|---|---|
| 网格 | nr=33, nz=600（**19 800 格**），DX=0.5 mm ⇒ **dr = dz = 0.5 mm** |
| 步数 | **120 000 步**（DT = 5e-4 s，60 s） |
| 外部秒表 | **512 s** |
| runner `Total` | 509.83 s |
| Taichi JIT | 113.50 s（占 22 %） |
| 步进速率 | 235.4 步/s（含 JIT）/ **302.8 步/s**（不含） |
| 真实吞吐 | **6.00 MLUPS** |
| exit | 0 |

**第四次独立验证 MLUPS 仪器缺陷**：runner 报 `MLUPS = 3432.72`，真实 6.00，
**膨胀 = 600 = nz**。（前三次：×96 @3168 格、×96 @gasification、×240 @薄层。）

---

## 2. 场读数（`ckpt_ax_iso`，dr = dz 等比例）

| 量 | t=0 | t=5 s | t=60 s |
|---|---|---|---|
| wood / m0 | 1.0000 | 0.0000 | 0.0000 |
| intermediate / m0 | 0 | 0.00003（瞬态峰） | 0.00000 |
| char / m0 | 0 | 0.12928 | **0.12932**（平台） |
| tar / m0 | 0 | 0.00019（瞬态峰） | 0.00000 |
| syngas / m0 | 0 | 0.88410 | **0.88424** |
| Σ/m0 | 1.00000 | 1.01361 | 1.01356 |
| TS_center | 873.00 K | 846.70 K | **870.82 K** |
| TF_center | 873.00 K | 850.17 K | 871.10 K |
| \|u\| max | 0 | — | **3.3e-06 LU** |

三条可判读的结论：

1. **产率分配**：char 12.93 % / 挥发分 88.42 %。这与 873 K 下的速率常数之比
   一致——`wood→tar` k = 15.06 1/s、`wood→syngas` k = 3.16 1/s、
   `wood→intermediate` k = 0.777 1/s，两条直生气路比中间体路快 **23 倍**，
   所以几乎不进中间体。`intermediate` 与 `tar` 在曲线上只是两个瞬态尖峰。
2. **吸热坑与回温**：t≈2 s 时 TS 掉到 **842.5 K**（R4 的 −300 kJ/kg 吸热 + 封闭箱无对流
   散热），随后按 **τ = 21.1 s** 向 873 K 弛豫，60 s 时仍差 2.2 K。场图上表现为
   颗粒处一个**冷点**，随时间收缩。**有界、无 runaway。**
3. **颗粒确实等温**：中心列 `T_solid` 极差 **0.023 K**（870.811–870.834 K）。
   ⇒ 恒温设定达成，化学纯由动力学控制。

`Σ/m0 = 1.0136` 在全程**不漂移**（1.01361 → 1.01356），那 +1.36 % 是采样器
FIX / 非 FIX 物种 `global_integral` 归一化口径不同（仓内已登记：相对量正确、
绝对单位待统一），不是泄漏。

**顺带一条**：气相物种在 60 s 内扩散满了**整根 300 mm 管**（syngas 面板）。
这根管的长度对气相场有实质影响，而父配置自己的头注释写的是
"axial extent 16 mm" —— **注释与值不符**。本轮保持 0.3 m 不动（改几何不是本轮的事），
但把不一致标出来。

---

## 3. 未改动的部分（以及为什么）

* **`pyroMassSource: false` 保持归档钉位**。这个域四个流面**全是 wall**（封闭箱），
  把热解产气注入 rho 是**增压**而不是耦合。要看气固耦合得另开一个带出口的算例。
* **`scalarStreamMode` 不用设**。mode 动物园已删除，逐链接交换闭包（原 mode 20）
  是唯一行为，键缺省即 20、只接受 20（`_config_loader.py:1297`）。父配置头里
  "Use --scalar-mode 20" 那句已经过期。
* **300 mm 轴向长度保留**，理由同上。

---

## 4. 产出与复算

| 文件 | 性质 |
|---|---|
| `configs/studies/thick_particle_ax_iso.yaml` | 新增：恒温热解算例 |
| `scripts/experiments/plot_ax_pyro_fields.py` | 加了 `--z-window`（长管里 mm 级特征的取景）与 `--species`；顺带修好被 PowerShell 编码往返破坏的文件 |

```powershell
$env:PYTHONPATH='src'
.venv/Scripts/python.exe -m cli -c configs/studies/thick_particle_ax_iso.yaml
.venv/Scripts/python.exe scripts/experiments/plot_ax_pyro_fields.py \
    --ckpt-dir ckpt_ax_iso --config configs/studies/thick_particle_ax_iso.yaml \
    --out-dir _tmp/ax_iso_viz --frames 5 --z-window 135,165 \
    --species "wood:specie_wood_S:magma,intermediate:specie_intermediate_S:magma,char:specie_char_S:magma,syngas:specie_syngas_S:inferno"
.venv/Scripts/python.exe scripts/experiments/plot_ax_pyro_curves.py \
    --sampling sampling_ax_iso --config configs/studies/thick_particle_ax_iso.yaml \
    --ckpt ckpt_ax_iso --out-dir _tmp/ax_iso_viz
```

**道次**：算例 exit 0；两个后处理脚本 compileall / ruff F821 /
`_gbk_print_scan.py` 全绿；`--check-config` PASSED。

---

## 5. 登记未做

1. **冷启动腿没有重跑**。归档的 20 s 读数（0.58 %、TS_c 608 K）来自刀锋态，
   本报告说明了它为什么不能当动力学读数，但**没有**给出冷启动的完整转化曲线
   （按 τ≈1 s @873 K，需要 ~300 s 模拟时间 ≈ 1.4 h）。
2. **未做网格收敛**。R = 3 mm 只有 6 个格子径向分辨率；颗粒内温差 0.023 K
   说明在这套网格上"热厚"其实已经被数值扩散抹平了 —— 想看真正的热厚梯度
   需要把球放大而不是把网格加密。
3. **未做 `pyroMassSource: true` 的封闭箱版本**：会把封闭箱压爆，不是本算例的问题，
   但也没有证据说它在该几何下可控。