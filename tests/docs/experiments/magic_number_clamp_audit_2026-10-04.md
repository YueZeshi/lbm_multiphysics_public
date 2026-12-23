# 魔法数与钳位彻查（）

分支 `feat/ax-reaction-base`，基于 `develop@1ca7cabb`（已并入 `gitee/develop@a8bfe3ff`）。
裁定出处：`` 用户「拒绝魔法数与钳位」。本次是**第二次**彻查——第一次留下了
`5ccf164e`（移除了标量 ω 钳位）**并自登记"界还没量出来"**。

---

## 0. 结论

| # | 对象 | 判定 | 处置 |
|---|---|---|---|
| **F1** | `_collision.py` 里 `OMEGA_SCALAR_MAX` 的 docstring | 🔴 **陈旧**：仍写 "capped at 1.95"、"D_lu < 0.00427"、"4.9× over-diffusion"，而常量已是 `1/TAU_MIN ≈ 1.9996`、地板已是 3.3333e-5 | **已修**（docstring-only） |
| **F2** | ω 的**精度界** | 🟠 **至今未量出**：阶梯仪器 8 档全红，生产档位 2 条 strict-xfail | 保持 OPEN，禁止引用「实测界」 |
| **F3** | `OMEGA_MRT_MAX = 1.95` | 🟠 字面魔数、**0 门**、生产不可达（需 ν_lu < 0.00427），与标量侧刚做的去魔数形成对照 | 登记，建议下一轮处置 |
| **F4** | **我自己三份报告的错误断言** | 🔴 「固相 α 被膨胀 6.3×/7.86×」是错的 | **已更正** |

普查底数（`scripts/experiments/numerical_guard_census.py`，纯 AST 无 JIT）：
**152 个守卫站点、53 个布尔物理开关**。

---

## 1. F1（已修）：钳位 docstring 与实现脱节

`src/LBM/LBM_ax/_collision.py::bgk_collide_D2Q5_axial` 的 docstring 写着

> omega is capped at OMEGA_SCALAR_MAX **(1.95)** by default … the cap RAISES the
> effective diffusivity of any scalar with **D_lu < 0.00427** … wood TS
> D_lu≈8.7e-4 → omega 1.99 → capped 1.95 → effective alpha 1.07e-6 m²/s,
> **~4.9× the physical 2.17e-7**. Temperature fields (TF/TS) pass
> uncapped_omega=True …

三个数字全部过期：`5ccf164e` 已把 `OMEGA_SCALAR_MAX` 改成 `1/TAU_MIN ≈ 1.9996`
（推导：BGK 标量稳定性 τ > 0.5 ⇒ ω < 2），地板随之由 4.2735e-3 降到 3.3333e-5。
**同一次改动的 `_io.py::_scalar_tau_omega` docstring 已经更新**，两侧口径分裂。
已按当前实现重写，并把「精度界仍是 OPEN」写进去，防止下一轮再被当成已证事实。

---

## 2. F2：ω 精度界至今没有量出来（不是我的结论，是仪器自己说的）

跑 `scripts/experiments/measure_scalar_omega_bound.py`（8 档阶梯，Fo=0.005、L=20、门 0.06）：

```
  D_lu     omega   steps       RMS  verdict
  5.0000e-02  1.53846     40  0.08544  FAIL
  2.0000e-02  1.78571    100  0.09676  FAIL
  1.0000e-02  1.88679    200  0.10055  FAIL
  5.0000e-03  1.94175    400  0.10245  FAIL
  2.5000e-03  1.97044    800  0.10341  FAIL
  1.0000e-03  1.98807   2000  0.10399  FAIL
  8.2672e-04  1.99013   2419  0.10405  FAIL
  2.4802e-04  1.99703   8064  0.10430  FAIL

no rung passed -- the fixture or the ladder is wrong
```

**这个结果与仓里已登记的完全一致**（`tests/axisym/test_ax_conduction_analytic.py:100-126`）：

* 通过的那档用 Fo=0.05–0.3、L≈48 ⇒ RMS 0.012–0.025；**阶梯用 Fo=0.005、L=20 ⇒ 全档 ~0.10**。
  一个**分不开档位的度量不能授权一个松弛界**。
* 生产格扩散率（8.2672e-4 / 2.4802e-4）两条腿注册为 **strict-xfail**，理由原文就是
  「returns RMS ~ 0.10 on EVERY rung INCLUDING d_lu = 0.05」。
* 仓里还**撤回**过一个更早的读数：「production d_lu FAILS at RMS 0.104 ⇒ ω~2 不可用」
  ——同一个 0.104 也出现在**通过**的档位上 ⇒ **是夹具的问题，不是输运的问题**。

⇒ **现状：生产代码里的 ω 上界是一个「稳定性有推导、精度无测量」的数。**
本轮没有去猜一个更好的值——那正是重蹈 `5ccf164e` 登记的同一个坑。
**能做的是把「未标定」这件事钉在代码注释里**（已做，见 F1）。

---

## 3. F3：`OMEGA_MRT_MAX` 是本轮最实的一条

普查器对它的判定是 **X CANDIDATE: no gate can see it**（2 处站点、**0 处测试提及**）。查证：

```
src/LBM/util/constant.py:129   OMEGA_MRT_MAX = 1.95      # 字面量
src/LBM/LBM2D/_evolution.py:81 omega = min(1.0 / tau, OMEGA_MRT_MAX)
src/LBM/LBM2D/_evolution.py:100 omega = min(1.0 / tau_val, OMEGA_MRT_MAX)
```

**可达性**（本次自己算的，不是抄的）：τ = 3·ν_lu + 0.5 ⇒ 上限咬住的条件是
`1/(3ν_lu+0.5) > 1.95`，即 **ν_lu < 0.00427**。@dx=5e-4、dt=1e-3 换算成物理
**ν < 1.07e-6 m²/s**；而生产配置用空气 1.5e-5 m²/s（ν_lu = 0.06 ⇒ ω = 1.346），
**差 14 倍，永不咬住**。

**对照的不一致**很刺眼：标量侧刚做完「去魔数 + 给推导 + 登记未标定」，
MRT 侧**原样留着字面 1.95，零门、零推导**，而且它的注释
「cap at stability limit (MRT tolerates >BGK's 1.8)」暗示这 1.95 有界可依，
其实没有——**MRT 的稳定性上界从未被推导或测量**。

处置建议（下一轮，本轮未做）：
① 要么给出与标量侧同款的推导（MRT 剪切矩的稳定条件），
② 要么承认它是不可达的死守卫并删除，
③ 无论哪种，**先补一枚能看见它的门**——现在它连「被删」都测不出来。

---

## 4. F4：我自己写错并传播了三份报告的错误

**错误断言**：「ax 的固相热扩散率被地板**膨胀 6.3× / 7.86×**」——
这句话我写进了 `ax_pyro_tga_ramp60` / `ax_thick_particle_isothermal` /
`ax_thin_layer_diagnosis` 三份报告，还据此把一整轮的数字标成「作废」。

**真相**：钳位只作用于 `bgk_collide_D2Q5_axial` 里 `uncapped_omega=False` 的那一支，
而调用点 `_step_sources.py:219` 传的是 **`ti.static(not is_specie)`（位置参数）**，
对 **TF/TS 即 True** ⇒ 温度场取 `omega = 1/tau`，**从未被钳**。被钳的只有物种，
而生产物种 D_lu ≈ 0.16 ⇒ ω ≈ 1.23，**本来就咬不住任何上限**。

那个 6.3×/7.86× 是「被钳 ω 的隐含扩散率」的账面值，从未支配温度动力学。

**两个可推广的教训**：

1. **我自己也踩了同一个 grep 坑**。第一次查 `uncapped_omega` 只搜了关键字拼写，
   得出「零调用点传 True ⇒ docstring 撒谎」的**反向错误结论**。位置实参是 grep 看不见的
   ⇒ **判「某个旗标没人用」之前必须看实参位置**。
2. **上一轮我仅凭算术推导就把三份报告的数字标成「作废」，没跑一次数**。
   本轮补跑：两条腿在合并树上**逐位相同**，证明那些数字**本来就没被作废**。
   与 AGENTS 的「门改了没跑 ≠ 门是绿的」互为镜像：**「被标注作废」≠「真的作废」**——
   两侧都得真跑一次数。

---

## 5. 本轮做了什么 / 没做什么

**做了**：F1（docstring 重写，**doc-only、零物理**）、F4（三份报告更正）、
并把 F2 的「未标定」状态写进代码注释。

**没做（登记）**：
* F3 的处置（推导 or 删除 or 补门）——需要 MRT 稳定性条件的研究级推导，
  不该由一次审计顺手删掉一个守卫；
* F2 的精度界——需要一个**能分开档位**的阶梯（现在的分不开）；
* `numerical_guard_census.py` 自身的一处精度问题：它把 **docstring 里的常量名**也计为
  「站点」（`_io.py:2281` 那行在「本文不再这么做」的说明文字里），这会让 P/S 类的
  站点计数偏高。**门自己也要审计**。

**道次**：`compileall src` EXIT=0、全仓 ruff F821 All checks passed、
`--check-config` 抽样通过；F1 为 docstring-only，故无位级风险（另由
`git diff` 核对确认只改注释）。

---

## 6. 复算

```powershell
$env:PYTHONPATH='src'
python scripts/experiments/numerical_guard_census.py          # 152 站点 / 53 开关
python scripts/experiments/measure_scalar_omega_bound.py      # 阶梯：8 档全红
python -X utf8 -m pytest tests/axisym/test_ax_conduction_analytic.py \
       -m "slow or not slow"                                   # 2 passed / 2 xfailed
```