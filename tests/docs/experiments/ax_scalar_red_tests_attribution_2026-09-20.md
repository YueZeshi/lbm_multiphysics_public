# ax 标量四个红测试的逐项归因（）

CONTRIBUTING.md「LBM_ax 标量轴链接 (0,1) 残余偊极」条目记录了 4 个红色标量测试，并把它们
归到一条共同机制（轴链接 (0,1) 记账残余偊极 + 执行序敏感）。本轮把这 4 个测试逐个拆开
复现、隔离、A/B，结论是：**4 个失败有 3 个互不相同的成因，其中只有一个是真实的
mode-20 记账问题——而它已经在本分支上被修复了。**

## 0 结论速览

| 测试 | `develop` (`38e05adc`) | `feat/lbm2d-perf` HEAD | 真实成因 | 本轮处置 |
|---|---|---|---|---|
| `test_mode20_species_uniform_is_stationary_in_physical_units` ×2 | FAIL `2.856e-02` | **PASS** `4.292e-07` | z 面 BC 盖章把反演种子泵进 z 面孔板/壁环（既有缺陷） | **`40784991` 已修**，无需再动 |
| `test_axis_readout_legacy_mirror_kept_for_mode16` | FAIL `4.858e-02` | FAIL | **测试病态**：断言把 rho 混进「分数镜像」 | 改断言为纯 `sp_S` 不变式 |
| `test_flux_form_solid_ts_slab_conserves_energy` | FAIL `2.068e-02` | FAIL | **mode 19 漏在 TS pure-shift 白名单** | 白名单补入 19 |
| （其余 8 个） | — | PASS | — | — |

修复后三个测试文件合计 **12 passed / 0 failed**。

## 1 复现基线

```bash
.venv/Scripts/python.exe -m pytest \
  tests/axisym/test_ax_physical_units_scalar.py \
  tests/axisym/test_ax_axis_readout_consistency.py \
  tests/axisym/test_ax_flux_form_scalar.py \
  -q -m "slow or not slow" --basetemp=tmp/pt_ax
# develop: 4 failed, 8 passed, 387 s   ← 与 CONTRIBUTING.md 记录一致
```

⚠️ 这三个文件全部带 `pytestmark = pytest.mark.slow`，而仓库默认 `-m "not slow"`
⇒ 不加 `-m` 会得到 `12 deselected` 的假绿，**必须先放开 slow**。

## 2 逐项归因

### 2.1 physical_units ×2 —— 记录过期，缺陷已被 `40784991` 修复

隔离探针 `_tmp/ax_mode20_uniform_isolate.py`（测试自己的夹具
`test_ax_physical_units_scalar._species_physical`）：

| 变体 | 改动 | maxdev（20 步） |
|---|---|---|
| A | 夹具原样（z 面 `BC_FLOW.wall`） | **2.856e-02 @ i=1** |
| B | 仅把 z 面换成 `periodic` | 4.252e-07（固定点） |

径向剖面呈**周期 2 振荡**（0.2753 / 0.3286 / 0.2926 / 0.3038 / 0.3063 / 0.2964），
远在 `d_lu = 0.04` 的 CFL 窗口内，不是文档记载的高 `d_lu` 退化。

**但「z-wall 触发」这一步是错的**——探针当时跑在 `develop` 上。切到
`feat/lbm2d-perf` 后同一脚本给出 `4.292e-07`。用 `git archive` 建隔离树严格二分
（每个树内 `LBM.__file__` 已核验指向该树）：

| rev | A 变体 maxdev | 含义 |
|---|---|---|
| `develop` `38e05adc` | 2.856e-02 | 缺陷存在 |
| `8fb00f4d`（仅 chem 签名修复） | 2.856e-02 | 与本次无关 |
| **`40784991`**（z 面 BC 盖章：恢复固体跳过守卫 + 种子映射按流格式分派） | **4.292e-07** | **修复提交** |
| `97de6264`（标量出口自由流出） | 4.292e-07 | 无进一步影响 |

即：**z 面 `wall` 上的 `apply_flow_BC*` 盖章把按 strict paper-seed 推导的反演种子
无条件泵进 z 面孔板/壁环，造出径向虚假梯度；`40784991` 的按流格式分派修掉了它。**
CONTRIBUTING.md 该条目记「4 红」是在 `40784991` 之前测的，之后未更新。

### 2.2 readout mode-16 —— 测试病态，代码正确

探针 `_tmp/ax_mirror16_test_quantity.py`（单线程与多线程各 3 次）：

```
spS0=0.445966333 spS1=0.445966333 |dS|=0.00e+00
rho0=0.915924013 rho1=1.024866581 |drho|=1.09e-01   |d(test)|=4.858e-02
```

- **镜像是逐位精确的**（`sp_S[0] == sp_S[1]`），且与线程数无关；
- 断言比较的是 `sp_S[0]*rho[0]` vs `sp_S[1]*rho[1]`——**镜像只复制分数 `sp_S`**，
  `rho` 是两个流场量，本就允许不同（此夹具差 10.9 %）；
- `4.858e-02` 与 pytest 报的 `4.85847e-02` 逐位吻合 ⇒ 失败**全部**来自 rho 项。

⇒ CONTRIBUTING.md 把这条归给「内核内跨格读写（mode-16 镜像读邻格 `sp_S`）的执行序依赖」，
**在这条路径上不成立**。处置：断言改为纯分数不变式 `sp_S[0] == sp_S[1]`，保留
「轴泵使 `ΣH/r_0` 高于镜像读出」那条有诊断价值的断言，并在 docstring 写明
rho 不参与镜像。

> 注：CONTRIBUTING.md 记录的另一现象（同夹具同代码、循环内**多读一次** `sp_g_comp`
> 即把轨迹翻到另一分支）**本轮未复现也未证伪**——它与本条是两个独立主张，
> 不应再用本条镜像作为它的例证。

### 2.3 TS slab —— mode 19 漏在 TS pure-shift 白名单

`src/LBM/LBM_ax/_flow.py` 的 TS pure-shift 白名单
`{1,2,4,8,14,15,16,20,21,22}` **不含 19**；白名单引入于 `ab67bd44`（，
当时是 `{1,2,4}`），而 mode 19 诞生于 `fc3ad274`（）——**属漏登记**
（20 是今晨 `6e48149c` 才补的）。后果：mode 19 的固相 TS 走 r-ratio 重标
`H/r_src·r_dst`（文档记载的非保守分支），而 mode 19 自身的模型是 pure-shift
逐链接记账。

非侵入判定（夹具 `test_ax_flux_form_scalar._ts_solver(mode)` 本就参数化）：

| mode | 在白名单 | 60 步能量漂移（修前 → 修后） |
|---|---|---|
| 16 | 是 | 3.607e-06 → 3.607e-06 |
| **19** | **否** | **2.068e-02 → 3.498e-06** |
| 20 | 是 | 4.080e-06 → 4.080e-06 |
| 21 | 是 | 4.080e-06 → 4.080e-06 |

白名单成员资格与守恒性**一一对应**；补入 19 后漂移下降约 **5900×**，与同族齐平。

## 3 被证伪 / 需修正的既有假设（避免下轮重走）

1. 「4 个红测试有共同机制 = 轴链接 (0,1) 残余偊极」——**不成立**。三个成因互不相同：
   z 面盖章种子污染（已修）、测试病态、TS 白名单漏登记。
2. 「mode-16 镜像读邻格 `sp_S` 的执行序竞态」——**该路径实测逐位确定**。
3. **方法论教训**：`develop` 与 `feat/lbm2d-perf` 之间隔 3 个未合并提交，
   任何 A/B 必须先**固定版本**（用 `git archive <rev> src tests` 建隔离树，
   并核验 `LBM.__file__`）。本轮的第一版「z-wall 触发」结论就是踩了这个坑。

## 4 本轮改动

| 文件 | 改动 |
|---|---|
| `src/LBM/LBM_ax/_flow.py` | TS pure-shift 白名单补入 `mode == 19`，并把理由（记账模型与 r-ratio 不自洽、两处实测漂移数字、漏登记的时间线）写进注释块 |
| `tests/axisym/test_ax_axis_readout_consistency.py` | mode-16 读出断言改为 `sp_S[0] == sp_S[1]`；docstring 记录 rho 不参与镜像及其实测值 |

爆炸半径：mode 19 仅被 `tests/axisym/test_ax_flux_form_scalar.py` 使用，
`configs/` 下无任何算例使用（生产为 20 或 0）；其余模式的 TS 分支走 `ti.static`
编译期分派，**逐位不变**。

## 5 复现命令

```bash
export PATH="/c/Users/administer/.workbuddy/binaries/PortableGit/versions/1.2.0/usr/bin:$PATH"

# 三个文件全绿（12 passed）
.venv/Scripts/python.exe -m pytest \
  tests/axisym/test_ax_physical_units_scalar.py \
  tests/axisym/test_ax_axis_readout_consistency.py \
  tests/axisym/test_ax_flux_form_scalar.py -q -m "slow or not slow"

# TS 守恒跨模式扫描（19 应与 16/20/21 齐平在 ~4e-6）
.venv/Scripts/python.exe _tmp/ax_ts_slab_mode_sweep.py

# 镜像/密度分离（|dS| 必须为 0）
.venv/Scripts/python.exe _tmp/ax_mirror16_test_quantity.py 16

# 严格 A/B：在任意 rev 的隔离树上复跑
mkdir -p tmp/ab_<rev>/_tmp && git archive <rev> src tests/axisym | tar -x -C tmp/ab_<rev>
cp _tmp/ax_mode20_uniform_isolate.py tmp/ab_<rev>/_tmp/
(cd tmp/ab_<rev> && D:/YZS/lbm/.venv/Scripts/python.exe _tmp/ax_mode20_uniform_isolate.py)
```

## 6 遗留（未结，交给下一轮）

- **「观测敏感」主张仍开放**：同夹具同代码多读一次场即翻轨迹（CONTRIBUTING.md 记录）
  本轮未复现；它若为真，代价是**跨提交二分不可用**，需要先解决它才能做顺序无关的
  (0,1) 双格推导。建议下一步就做它的最小复现（X/Y 两种读法各跑 N 次，
  看轨迹是否稳定分裂）。
- **mode-19 在物理尺度下的行为**：`dx=5e-4/dt=1e-3` 的均匀场夹具下，mode 19
  20 步即发散到 `1e26`（`dx=1` 正常），mode 20/21 两尺度均为机器级固定点。
  与本次 TS 白名单改动无关（修前修后同样发散），但是一个独立的待查项。
- **`rho` 在轴链接的 11 % 差**（`0.9159` vs `1.0249`，夹具 `axis/wall/wall/wall`）：
  与 z 面盖章修复后的 mode-20 标量场无关（场已固定点），但流场侧的这 11 %
  尚未归因；它是 §2.2 那条断言的直接来源。
