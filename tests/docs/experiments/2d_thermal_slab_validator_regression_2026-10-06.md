# 2D 热平板验证腿：归档读数已不可复现（ 定位到窗口）

状态：**实测成立、根因未结**。这不是「benchmark 文件坏了」，而是 `scripts/validate_physics.py`
的 `thermal` 腿在/03 之间从「有界但非单调」变成**发散**，而它身上挂着一个
已发表的验收读数（AB+MRT 伪电流修复 = 0.0492 / monotonic=True）。

## 1. 读数（同一把尺，逐位）

| 树 | 日期 | `AA+BGK thermal` RMSE | `AB+BGK thermal` | `AB+MRT thermal` | FAIL 数 |
|---|---|---|---|---|---|
| `18882bbc` | 09-30 | **0.0449**，monotonic=True | **0.5007**，mono=False | **0.0492**，mono=True | 2 |
| `0c8b517b` | 10-01 | **0.0448**，mono=True | — | — | — |
| `7591cfec` | 10-03 | **7 533 366 196 986.2168**，mono=False | — | — | — |
| `e415135f` | 10-05 | 同上，逐位相同 | — | — | — |
| HEAD `24413005` | 10-06 | 7.533e12 | **1.0937e37** | **0.1442**，mono=False | **5** |

发散是**确定性的**（10-03 / 10-05 / HEAD 三个树上读数逐位相同，且同一棵树重跑两次逐位相同），
不是 A12 那种双稳态抽签。场形态（`lbm2d_thermal_slab_floor_probe.py` leg C）：
`min = −1.42e13 / max = +1.58e13`，而两端壁值 `0.8 / 0.2` 完好，
**第一个内部格在第 2 个点上就飞掉**（`head = [0.8, −4.51e11, 4.85e12, …]`）
⇒ 局域数值失稳，不是慢漂移，也不是边界闭合漏账。

⇒ 结论：窗口 = **`0c8b517b`(10-01, 干净) → `7591cfec`(10-03, 发散)**。

## 2. 归档侧的连带后果（这才是要紧事）

AGENTS 记着：`validate_physics` 现在两条腿并报，其中**历史腿**（字段名 `thermal`，
=D 没设 ⇒ `D_lu=3e-05` 低于可达地板 `0.0042735` ⇒ 碰撞被钳到 ω≈1.95）
「语义与数值一字未动，**因为 AB+MRT 伪电流修复的验收读数 0.0492/mono 就是在它上面量的**」。

今天那个读数变的是 **0.1442 / monotonic=False**，而且 BGK 三条腿整场发散。
⇒ **「这条腿语义与数值一字未动」这句话已经不成立**，而挂着它的那个验收数不再可复现。
任何引用 `0.0492` 的地方（`docs/audit/LBM3D_STATIC_AUDIT.md:406`、
AGENTS 的第七批条目）现在都缺一个「在什么树上量的」绑定 —— 按本仓规矩，
**逐位/读数声明必须绑码树 commit**，那几个数绑的是 09-20 前后的树。

## 3. 已排除的候选（都做过实测，不是推理）

1. **不是求解器回归到 3D/ax**：同一份 `scripts/validate_physics.py`（10-01 版）跑在
   10-01 的 src 上给出 0.0448；跑在 HEAD 的 src 上给出 7.5e12 ⇒ 变的是 **src**，不是脚本。
2. **不是「同进程多求解器」的累积效应**（AGENTS 记过的 ~9 个访问违例族）：
   把新增的第二条腿（`thermal@D0.05`）从脚本里去掉，读数不变（仍 5 FAIL / 同值）。
3. **不是可达性改动**：`thermal@D0.05` 这条**可达**扩散率的腿从头到尾干净
   （HEAD：AB+BGK 0.0000、AB+MRT 0.0000、AA+BGK 0.0017、SLBM 0.0027，全部 monotonic=True）。
   ⇒ 只有「低于地板 + ω 钳位」这一角被伤到。
4. **不是 2D 温度钳位单点移除**：把 `_step_sources.py` 的
   `self.TF.S[i] = tf_G` 单点塞回 `ti.min(ti.max(0.0, tf_G), 1.0)`（09-22 前的写法），
   隔离树实测读数**不变** ⇒ 若真是解钳造成的，它散在**≥2 个站点**上
   （AGENTS 记的 21 行 / 12 处：2D `_step_sources.py` ×3 函数 + 2D `_evolution.py` AA 标量核），
   单点塞回不是反证。**这条排除只排除了「单点」，没有排除「解钳」本身。**

主嫌疑（未证）=/03 `feat/2d3d-trange-unclamp` 那一族：低于地板的 D 使 ω 撞钳位，
钳位 + Dirichlet 对本来就是「精确周期-2」的已知临界角（AGENTS 09-29 的判读）；
把宏恢复的整流拿掉之后，这个临界角的越带增量不再被钉回 ⇒ 由「非单调」升级为「发散」在
物理上是**预期的**。但这需要逐站点实测才能立案，本文不替它背书。

## 4. 复现（一键，判决证据都在版本控制里）

```bash
# HEAD（发散）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \
  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/Scripts/python.exe scripts/validate_physics.py
# 场形态与局域定位
PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/lbm2d_thermal_slab_floor_probe.py
# 对照树（归档读数在它上面）
git archive 18882bbc -o /tmp/a.tar && mkdir -p /tmp/a && tar -xf /tmp/a.tar -C /tmp/a
PYTHONPATH=/tmp/a/src .venv/Scripts/python.exe /tmp/a/scripts/validate_physics.py
```

⚠ 复现时**必须**核验 `LBM.__file__` 指向你想测的那棵树：本轮我自己就在
「用绝对路径跑旧脚本」时把它自己的 `sys.path.insert(../src)` 当成了当前树，
差点把「旧 src 复现归档数」读成「当前 src 复现归档数」（判据没错，归因全错）。

## 5. 待裁（这是用户的决定，不是我的）

1. **窗口内二分到单提交**：`git bisect 0c8b517b..7591cfec`，判据 = 上面 leg C 的
   `RMSE < 1`。~7 步 × 1 min。若落到解钳那族 ⇒ 要么 (a) 承认「ω≈1.95 + Dirichlet」在解钳后
   不可用，把历史腿退役、验收读数迁到 `thermal@D0.05`（会改动已发表数），
   要么 (b) 判它是一条真缺陷并按 §「主嫌疑」去修根因而不是把钳位塞回来。
2. **在裁决之前不要重跑对标**：`validate_physics` 的 BGK 热腿现在是发散的；
   以它为门禁重跑任何 2D 热算例只会把这份损伤烘进归档。

## 6. 顺带结掉的两条（因为「重跑」要先有数）

- `data/reference/park_macro_tga/`：按它自己 `manifest.json` 的逐文件 sha256 重算
  ⇒ **51/51 全中，0 失配**（清单里第 52 项是 `tarball_sha256`，不是文件）。
  `anchors.csv` 18 行无 NaN/Inf。
- `data/benchmark/`：1075 份 CSV，**0 缺表头 / 0 空文件 / 0 列数不齐**。
  唯一实质损伤是一枚**发散读数**而非存储损坏：
  `ax_macro_tga_legs/ax688_diag_surf_darcy/syngas_S_global_integral.csv`
  在 t=10 s 跳到 1.81e18、t=15 s 变 `inf`、之后回落到精确 0.0 ——
  属已登记的 `*_darcy` DIVERGED 家族，**同参数重跑不会把它跑好**。
  ⚠ 我第一遍把「列数不齐」数成 102 份，是我的扫描器把每份 CSV 首行
  `#,"LBM simulation: …"` 元数据注释（2 列）当成了表头；真表头是第一条非 `#` 行。

## 7. 二分结果（ 补）：不是「解钳」，是标量 ω 地板被抬到稳定边缘

`git bisect 0c8b517b..7591cfec`（判据 = `lbm2d_thermal_slab_floor_probe.py` leg C 的
`RMSE < 1`，一腿一进程 + `LBM.__file__` 自证）落到单个提交：

    5ccf164e  refactor(ax): 把 OMEGA_SCALAR_MAX 从 1.95 改成 1/TAU_MIN
      OMEGA_SCALAR_MAX  1.95      -> 1/TAU_MIN = 1.99960
      TAU_SCALAR_MIN    1/1.95    -> TAU_MIN   = 0.50010
      标量 D_lu 地板     0.0042735 -> 3.3333e-5      （低 128 倍）

`validate_physics` 的历史热腿请求 `D_lu = 3e-05`：
旧口径下它被地板抬到 0.0042735 ⇒ **ω = 1.95**（有阻尼余量 ⇒ 已知的有界周期-2，0.5007）；
新口径下只抬到 3.3333e-5 ⇒ **ω = 1.99960**，即 BGK 稳定界 ω<2 的**边界上**
⇒ 周期-2 模不再被阻尼，从「非单调」升级为 1e13/1e37 发散。
**这条提交自己文件里就写着正确顺序**（`_scalarField.py` 旧注释）：
「真正去钳位需先把设率处 τ 下限从 TAU_MIN 抬到 1/1.95」—— 它做了前半，没做后半。

用户 的裁定（保留 `OMEGA_SCALAR_MAX = 1/TAU_MIN`、钳位只兜底、不修精度）**不变**；
本节的结论是：这条裁定的**语料侧后果**当时没人量。实测（跟踪集 + 递归 + 解析值，
按 `thermalProperties{Fluid,Solid}.thermalDiff: constant` 算 `D_lu = value*dt/dx^2`）：

    常量声明的标量扩散率条目 376 条（TF 188 / TS 188）
      D_lu >= 0.0042735 （不受地板移动影响）        199
      落在 [3.3333e-5, 0.0042735) （被抬到 1.95 的抢救没了） 177   <- ax 154 / 3D 19 / 2D 4
      低于新地板                                     0

⇒ 「ω 地板」从 1.95 变成 1.9996 不是只影响一支验证脚本，而是 177 个在役声明的**格子工作点**
被换了档。ax 那 154 条属用户已裁的口径（P7 重跑已登记为义务）；
**2D/3D 那 23 条今天没有任何记录说它们被重档过**。

## 8. 同批查到的另一件事：三条 2D 热解腿根本没有固相

顺着 `park_open_2d.yaml` 的 A39 守卫报错往上追（守卫报的是后果），实测：
非 ax 的 22 份在役配置里声明了 `initialCondition.solid` 的，**3 份的固相区覆盖 0 格**，
且恰好就是那三条 2D 圆柱腿：

    EMPTY  configs/park_macro_2d_m3.yaml
    EMPTY  configs/park_open_2d.yaml
    EMPTY  configs/thick_particle_2d.yaml
    OK     其余 19 条（含全部 3D 腿、biomass_gasifier_2d、thick_particle_3d_cylinder）

机理：这三条写的是 `type: cylinder` + `axis: [0, 0, 1]` + `center: [.., .., 0.15]`，
而 2D 域在 z 方向只有一格厚（`Z = DX`，z≈0）⇒ 体素化掩膜整场为零。
日志自证：`surface radiation (porous): ... applied on 0 cells`，终诊断 `wood: 0.0000`、
`Solid (FIX) 0.0000` ⇒ **没有热解、没有气固换热、没有辐射面**，
而有限性检查全绿。「跑完了、有数、数是空的」。

处置（本批已落）：`app._load_poro_solid` 加加载期守卫（点名的区覆盖 0 格 ⇒ ValueError），
门 `tests/core/test_empty_solid_zone.py`（raise 腿 + accept 腿 + AST 防删腿，3 passed / 9.9 s），
普查台 `scripts/experiments/empty_solid_zone_census.py`（一腿一进程，--one 子模式）。
**未做**：这三条配置本身没改 —— 改它们=让它们第一次真的开始热解，属物理变更，
且要先回答「它们当年那些非零 char 数是哪棵树上出来的」（怀疑晚于 `5ccf164e` 的
`_axis_rotation` 改动，未证）。
