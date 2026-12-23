# ax AB+BGK 多孔动量账（porous_book）

> 日期 · 树 `develop` @ `032820ea` · 行号一律 **1-based**、绑该 commit。
> 口径：**只信代码**。注释/文档只当「待核对的声称」，每条结论都能由代码行或本文附的
> 读数复现。禁跑 GPU 算例：所有实测取自仓内既有 `runs/` 产物 + numpy 复刻 + 门测试。
> 配套门：`tests/axisym/test_ax_porous_momentum_book.py`（G1/G2/G3，默认道 10 passed）。

---

## 0. 结论（先读这七条）

1. **代码在多孔区实际求解的方程**（推导见 §3，量纲＝格点、按单位体积记账）：

   ```
   ∂t(ρu) + ∇·(s ρ u u) = −∇(ρ/3) + ∇·(ν∇(ρu)) + ρ a_t
   s   = 1/ε   (默认, _flow.py:131 的 scale=min(1/ε,1e6))   |  1 (flag on, :123 跳过)
   a_t = ε(a_ext + f_ibm/ρ + a_th) − β u − γ|u|u
   β   = ε ν_lu D_c      (_flow.py:358)
   γ   = ε F_c           (_flow.py:359)
   ```
   均衡矩由 G1 数值核验：`Σf = rρ`、`Σe f = rρu`（**与 s 无关**）、
   `Σee f = rρ[(1/3)δ + s uu]`；源矩 `ΣS = 0`、`Σe S = r ρ a_t`（`a_t` 含 Rong 几何项
   `(1/3)/r_lu(1−2·sf·u_r/r_lu)`，`_flow.py:674`）。两者都是**精确恒等式**，不是近似。

2. **五本账的 ε 因子并不自洽**（§2.7）：质量存储 **1**、对流 **s**、拖曳 **ε**、
   体驱动力 **ε**、压力梯度 **1**。没有任何单一文献口径同时给出这五个因子：
   体积平均（intrinsic，Rong2010）是 `[ε, 1/ε, ε, ε, ε]`，superficial/seepage 是
   `[1, 1, 1, 1, 1]`。现状默认是**前者的拖曳/体驱动力/对流 + 后者的存储/压力**的混合。

3. **稳态均匀体积力下 ε 会相消**：`u = a_ext/(ν_lu D_c)`，A/B/C/D 四个候选**同值**
   （§4；numpy 两条车道 4 个 β 全部 1.00000 收敛到该值）。所以「体驱动力 → 渗透率」
   这条通道**无法**判别任何候选；能判别的只有压力驱动通道（A/B 比 C/D 大 `1/ε=2.5×`）
   与对流项（A/C 是 `1/ε`，B/D 是 `1`）。

4. **`porousEquilibriumSuperficial` 只改对流项**。A/B 两臂的拖曳、体驱动力、压力梯度
   因子完全相同 ⇒ 这次 A/B **不检验** D1 那个 2.5× 的拖曳/压力口径（§5.5 的门证明两腿
   物理键只差 1 个）。

5. **实测 A/B（736 K，单旋钮，1336 s）**：superficial 臂球内 `|v|` **1.45×**、球内
   `ρ` +1.9%、中心 `T@100 s` **+51.5 K**、`te50` **−4.6 s（−1.5 %）**、末态几乎不变
   （`ΔT_end −0.25 K`、`ΔX_end −0.46 pp`）。效应**完全局限在多孔格**：流体区温度逐点
   相同、速度差 0.2 %（§5.2）。

6. **这 45 % 的球内速度差不是线性应力响应**：`(s−1)ρuu` 与拖曳 `ρβu` 的比值是
   **4×10⁻⁷**（§6）。所以 A/B 的差是「温度-热解-产气」正反馈放大出来的，不是体积应力
   项的直接积分。要定论需要给 sampling 加球内速度探针（现在只有 T 与质量），见 §8。

7. **建议**：不要用这个 flag 当「多孔方程修复」。先把口径在文档里钉死（C 或 D），再
   一次性对齐五个因子；A/B 判据与推荐 patch 见 §7。

---

## 1. 范围、方法与口径

| 项 | 内容 |
|---|---|
| 代码范围 | `src/LBM/LBM_ax/_flow.py`（2457 行）、`_collision.py`（324）、`_core.py`、`_io.py`、`src/LBM/config/_config_loader.py`；只读，未改 src |
| 交付 | 本文 + `tests/axisym/test_ax_porous_momentum_book.py` |
| 行号 | 1-based，绑 `032820ea`。**不要用 PowerShell `Get-Content` 核对行号**（本仓 UTF-8 中文/框线会让它丢行 5–33 行）；用 `python -c "open(...,encoding='utf-8').read.split(chr(10))"` |
| 语料口径 | `git ls-files configs benchmarks` + ruamel 解析值，570 份 tracked YAML（R51）；不是文本 grep |
| 实测来源 | ① numpy 复刻拖曳车道（`_tmp_porous_book_probe.py`）；② `runs/sampling_ax_T736_epsfit_e0.54` vs `runs/sampling_ax_T736_eqsup` 的 CSV；③ `runs/ckpt_ax_T736_*/step_0020000.npz` 场；④ 门测试 |
| 未做 | 任何 GPU 算例（>2 min 禁用）、全量 pytest |

---

## 2. 代码事实

### 2.1 均衡 `_geq`（`_flow.py:119-139`）

```python
119  def _geq(self, k, rho, u, r, eps=1.0):
122      scale = 1.0
123      if ti.static(not self.LBM.porous_eq_superficial):
131          scale = ti.min(1.0 / ti.max(eps, EPS), 1e6)
139      return r * w9[k] * rho * (1.0 + 3.0*eu + (4.5*eu*eu - 1.5*uu)*scale)
```

- **没有 θ / 变声速权重**：TDW（`variableSoundSpeed`）已于 从代码删除，
  `_geq` 里只剩常数声速 `1/3`（前次审计 flow.md §2.1）。
- `eps` 由调用点传 `_porosity(i,j)`（`_flow.py:142-146`：`1-solid`，地板 `EPS=1e-12`）；
  唯一例外是**源项**里钉 `1.0`（`:676`，理由见 §3.2/G1）。
- `scale` 上限 `1e6` 是为「非零速度的播种/重启格」防爆（注释 :126-130）；它只在
  `eps < 1e-6` 时生效。
- 1.0/ε 的口径出处只有这一个 `ti.static` 分支；开关写入点
  `_io.py:1539`（`set_porous_eq_superficial`，字段 `:1553`）、config 键
  `_config_loader.py:870-881`、构造默认 `_core.py:965 False`。

### 2.2 多孔源项 `_source`（`_flow.py:670-679`）

```python
672  sf     = tau_paper + 0.5
673  r_lu   = r / dx
674  at_r   = acceleration[0] + (1.0/3.0)/r_lu * (1.0 - 2.0*sf*u[0]/r_lu)
675  at_z   = acceleration[1]
676  geq_force = self._geq(k, rho, u, r, 1.0)          # ← eps 钉 1
677  K      = 3.0 * ((e9[k][0]-u[0])*at_r + (e9[k][1]-u[1])*at_z)
679  return K * geq_force
```

docstring 自称「Rong2010 Eq.(9)」。几何项 `(1/3)/r_lu(1−2 sf u_r/r_lu)` 就是柱坐标
变换里那一条；它在静止态给出 `at_r = (1/3)/r_lu`，**正是** `_macro_local:655` 的
`+1/(6 r_lu)` 反向补偿的那一项（两处配对，静止态 raw 矩 `−1/(6r_lu)` 由
`init_flow_strict:880` 的 `G_comp = geq − 0.5 source` 一次性写入）。

### 2.3 Guo 半步与 `(1−ω/2)` 前因子

| 位置 | 行为 |
|---|---|
| `_macro_local:647` | `a, u_forced = _acceleration(i,j,u0,rho,tau)` |
| `_acceleration:350` | `u = u0 + 0.5*a`（均衡吃半步速度） |
| `_acceleration:354-359` | `a *= eps`；`beta = eps*nu_dc`；`gamma = eps*fc` |
| `ab_step_fluid:905` | `Geq[k] = _geq(k, rho, u, r, _porosity(i,j))`（用 `u0+a/2`） |
| `ab_step_fluid:923` | `post = (1−ω)G + ω·Geq + (1−0.5ω)·source` |
| `init_flow_strict:880` | `G_comp = geq − 0.5·source`（初值即半步） |
| `_macro_local:656` | 导出 `v = u_forced = u0 + 0.5 a`（z 分量原样，r 分量另加重构） |

`(1−ω/2)` 与半步是**配对**的：源项的一阶矩精确等于 `ρ a`（G1 读数残差 ~1e-18），
一步后 raw 动量 `= ρ(u0+a)`，两拍后速度前进 `a`。这与「feq 吃偏移速度 ⇒ 源权重
`(1−ω/2)`；吃物理速度 ⇒ 权重 1.0」（AGENTS R21）一致。

### 2.4 速度恢复 `_macro_local`（`_flow.py:636-656`）

```python
644  rho = ti.max(sumG / r, EPS)
645  div = r * rho
646  u0  = (mr/div, mz/div, 0)
647  a, u_forced = self._acceleration(...)
654  r_lu = r / dx
655  ur = (u0[0] + 0.5*a[0] + 1.0/(6.0*r_lu)) * r_lu/(r_lu + tau_paper/3.0)
656  return rho, (ur, u_forced[1], 0), a
```

- **导出的 v_z 是半步速度**（`u0z + a_z/2`），不是碰撞后的 raw 矩比；`v_r` 另过一次
  A22 重构。`ab_macro_from_G:2130-2145` 再套 `limit_velocity_axial(u, VELOCITY_LIMIT)`
  （`_collision.py:29`，NaN→0、超限按比例缩放），写 `v_raw = v = u`。
- `_radial_recon:659-667` 返回 `(f_rec, s) = (r_lu/(r_lu+τ/3), dx/(6 r_field[i]))`，
  供 seed 车道使用（`:417-519`）。

### 2.5 拖曳的所有通道（`_acceleration:335-527`）

| 通道 | 行 | 触发（编译期） | 稳态/性质 |
|---|---|---|---|
| ① 精确指数积分器 | `373-399` | `ti.static(_drag_exact_expint and not _drag_seed_compensation)`，且 γ=0 | `w=(1−e^−β)/β`（β≤1e-4 用 Taylor `1−β/2+β²/6`）；一步 `u1 = e^−β u0 + (1−e^−β)F/β` ⇒ **刚性被精确解析** |
| ② 轴物理权重 | `400-415` | `ti.static(_axis_drag_physical)` | i=0 行把 u_r 置 0（`u=(0,v1/denom,0)`），其余同 ③ |
| ③ seed 补偿 | `417-519` | `ti.static(_drag_seed_compensation)` | 先在 `(r,z)` 上乘 `f_rec`、加几何偏移 `s`，再走 ①/④ 的公式 |
| ④ 代数 Padé（默认） | `520-526` | else | `u = v/(1+β/2)`，γ>0 时 `denom = ½(denom+√(denom²+2γ|v|))`；**一步映射 = (1−β/2)/(1+β/2)**，β>2 为负 ⇒ 振荡 |

`_axis_drag_physical` 与 `_drag_exact_expint` 在 `_io.py` 的 setter 层互斥
（`set_poro_Darcy_high` 会先 `_check_darcy_high_admissible`，`:3009-3039`）。

### 2.6 五个 ε 门（谁决定谁）

| 门 | 位置 | 默认 | 语料可达性 |
|---|---|---|---|
| `poro`（走不走多孔分支） | `_core.py:299`（来自 `module.porous_media`） | 配置决定 | ax 521 条里 515 条 True |
| `porous_eq_superficial` | `_core.py:965` | **False** | 570 份 tracked YAML **1 命中**（就是 A/B 腿），`configs/` 0 命中 |
| `_drag_seed_compensation` | `_core.py:556` | False | 141 条 True / 202 False / 178 缺 |
| `_drag_exact_expint` | `_core.py:566` | False | 2 条 True（都是 darcy-high 腿） |
| `drag_lane` 实际值 | ckpt `drag_lane` 字段 | — | 两腿都是 `[1 1 0]` ⇒ 实际跑 ①+③ |

### 2.7 五本账的 ε 因子（本文的核心表）

| 账 | 代码位置 | 现状因子 | 体积平均口径（intrinsic, Rong2010） | superficial/seepage 口径 |
|---|---|---|---|---|
| 质量存储 | `_macro_local:644`（`rρ`，无 ε） | **1** | ε | 1 |
| 对流应力 | `_geq:131`（`s`） | **1/ε** 或 1 | 1/ε | 1 |
| 拖曳 | `_flow.py:358-359`（`β=ε ν_lu D_c`, `γ=ε F_c`） | **ε** | ε | 1 |
| 体驱动力 / IBM / 热压 | `_flow.py:354`（`a *= eps`，在加完外力之后） | **ε** | ε | 1 |
| 压力梯度 | `_geq:139` 的 `ρ/3`（无 ε） | **1** | ε | 1 |

---

## 3. 独立推导

### 3.1 均衡矩（D2Q9，`Σw=1, Σwe=0, Σw ee=(1/3)δ, Σw eee=0, Σw eeee=(1/9)(δδ+δδ+δδ)`）

```
Σ f_eq        = r ρ
Σ e f_eq      = r ρ u                                  （与 s 无关）
Σ ee f_eq     = r ρ [ (1/3) δ + s u u ]                （s = scale）
```
G1 数值核验（f32 kernel，`eps=0.4, ρ=1.1, u=(0.07,−0.04), r=2.5`）：`Σf=2.750000`、
`Σe f=(0.1925,−0.11)=rρu`、`Π = rρ[(1/3)δ + s uu]` 逐元 1e-7 内；`s` 实测 2.5 / 1.0。

### 3.2 源矩

```
Σ S  = 0                       （质量中性，任何 s 都成立：3 阶矩为零把它抹掉）
Σ e S = r ρ [ a_t + 3(s−1)(u·a_t) u ]     （s = 源项里 geq 的 scale）
```
代码钉 `s=1`（`:676`）⇒ **`Σe S = r ρ a_t` 精确**。若源项也乘 `1/ε`，会多出
`3(s−1)(u·a_t)u` 的伪动量源：`eps=0.4` 时实测 `|Δ| = 8.6e-3`（G1 读数），
远大于 f32 噪声。⇒ `:676` 的 `1.0` **不是笔误**。

### 3.3 一步碰撞后的动量

`post` 的一阶矩：
```
Σ e post = (1−ω)·Σe G + ω·Σe Geq + (1−ω/2)·Σe S
         = (1−ω) rρu0 + ω rρu + (1−ω/2) rρa_t          （u = u0 + a_t/2）
         = rρ[u0 + a_t]                                  （ω 相消）
```
⇒ 一步后 raw 动量 = `ρ(u0 + a_t)`，所以**两拍**速度前进 `a_t`；导出的速度（半步）与
平衡态一致。这条与 §3.2 的源矩配对，是「Guo 半步 + (1−ω/2)」正确性的可观测量。

### 3.4 宏观方程

对 `post` 的流送取一阶矩（`Σ e f(x+e) = Σ e f + ∇·Π`）：

```
∂t(ρu) + ∇·Π^eq + ∇·Π^neq = ρ a_t
Π^eq  = ρ[(1/3)δ + s u u]
Π^neq ≈ −ν ∇(ρu)                 （BGK，ν = ν_lu；MRT 走 _collide_mrt 的矩空间）
```
⇒ 本文 §0-1 那条方程。逐项对应：

| 项 | 代码 | 与标准形式的对应 |
|---|---|---|
| `∂t(ρu)` | 质量账无 ε | intrinsic 形式需要 `ε∂t(ρu)`（存储也带 ε）；seepage 形式需要 1 |
| `∇·(sρuu)` | `s=1/ε` 默认 | Rong2010 Eq.(5) 的 `∇·(ρuu/ε)`；seepage 形式是 `∇·(ρuu)` |
| `−∇(ρ/3)` | `−∇p`（p=ρ/3） | intrinsic 形式是 `−ε∇p`；seepage 形式是 `−∇p` |
| `∇·(ν∇(ρu))` | BGK 粘性 | 体积粘性口径下应为 `∇·(ε ν_eff ∇u)`（未实现，见 §7-D3） |
| `ρ a_t` 的 `ε a_ext` | `:354` | intrinsic 形式 `ε ρ g` ✓；seepage 形式 `ρ g`（无 ε） |
| `−ρβu` | `β=ε ν_lu D_c` | intrinsic 形式 `−ε μ/K u` ✓；seepage 形式 `−μ/K u` |
| `−ργ|u|u` | `γ=ε F_c` | 同上（Forchheimer 的 `ε` 与 Darcy 同口径） |
| 几何项 | `:674` | 柱坐标变换项，与 `_macro_local:655` 配对；与 ε 口径无关 |

### 3.5 稳态、均匀、无梯度：ε 相消

```
0 = ρ ε a_ext − ρ β u   ⇒   u = ε a_ext / (ε ν_lu D_c) = a_ext / (ν_lu D_c)
```
**与 ε 无关**。这就是 §5.1 两条车道在 4 个 β 上都给出 `u_A = F/(ν D_c)` 的原因，也是
「体驱动力→渗透率」无法判别候选的原因（A/B/C/D 同值）。压力驱动才分层：

```
代码（A/B）： 0 = −∇p − ρβu       ⇒ u = −∇p/(ε ν_lu D_c)     ← 比标准大 1/ε = 2.5×
C/D：         0 = −ε∇p − ρβu      ⇒ u = −∇p/(ν_lu D_c)       （= K/μ 形式）
```
其中 `D_c = 1/K`。⇒ **ε=0.4 时压力驱动的渗流速度在现状代码里是标准的 2.5 倍**；
A 与 B 在这一项上**完全一样**。

---

## 4. 四个候选闭合与解析预测

| 候选 | 内容 | 质量 | 对流 | 拖曳 | 体驱动力 | 压力 | 体积粘性 |
|---|---|---|---|---|---|---|---|
| **A 现状默认** | 只有 1/ε 的 eq | 1 | 1/ε | ε | ε | 1 | BGK ν |
| **B 现状 flag** | `porousEquilibriumSuperficial: true` | 1 | 1 | ε | ε | 1 | BGK ν |
| **C 体积平均**（intrinsic，Rong2010） | 存储 ερ、eq ×1/ε、压力 ×ε、体积粘性 | ε | 1/ε | ε | ε | ε | `ε ν_eff` |
| **D superficial/seepage** | 全部去 ε | 1 | 1 | 1 | 1 | 1 | ν |

解析预测：

1. **均匀体积力**（`F` = 加速度）：A/B/C/D 全部 `u = F/(ν D_c)`（ε 相消，§3.5）。
2. **压力驱动**（`∇p` 固定）：A/B 给 `u = −∇p/(ε ν D_c)`；C/D 给 `u = −∇p/(ν D_c)`。
   ⇒ 现状比 C/D 大 `1/ε`（ε=0.4 ⇒ 2.5×）。**这是唯一能一刀判别「现状 vs 标准」的通道。**
3. **对流项**：A/C 是 `1/ε`（=2.5×），B/D 是 1。这一项在实测里只由本 flag 控制。
4. **瞬态**：只有 C 的存储带 ε（时间常数 ×ε）。
5. **736 K Park 腿的方向**（定性，基于「拖曳/压力口径 → 球内渗流 → 球内焓输运 →
   热解」）：现状压力通道过强 ⇒ 球内渗流偏快；若 C/D 修正压力/拖曳，`1/ε` 的 2.5×
   消失 ⇒ 球内渗流更慢 ⇒ 中心升温更慢 ⇒ `te50` **更晚**。**注意**：本 A/B 只翻对流，
   不测这条预测（§5.5）；要测必须另做 C/D 的 A/B。
6. 本仓语料**没有** `bodyForce`/`ibm` 配置（0 命中）⇒ 实际上 ε 口径只在
   「压力驱动 + 对流」两条通道上被触发；体驱动力通道在生产用例里恒零。

---

## 5. 实测

### 5.1 两条拖曳车道（numpy 复刻 `_flow.py`，`_tmp_porous_book_probe.py`）

参数 `eps=0.4, ν_lu=0.1841(736 K), F_ext=1 ⇒ a_drive=0.4`；`u_A=F/(νD_c)`、`u_B=u_A/ε`：

| β | expint 稳态 | Padé 稳态 | u_A | u_B | expint/u_A | Padé/u_A | Padé 一步因子 | 到 1e-6 的步数 |
|---|---|---|---|---|---|---|---|---|
| 0.06 | 6.666667 | 6.666667 | 6.666667 | 16.666667 | 1.000000 | 1.000000 | 0.941748 | 230 |
| 1 | 0.4 | 0.4 | 0.4 | 1.0 | 1.000000 | 1.000000 | 0.333333 | 13 |
| 10 | 4.000000e-2 | 4.000000e-2 | 4.000000e-2 | 0.1 | 1.000000 | 1.000000 | **−0.666667** | 35 |
| 1800 | 2.222222e-4 | 2.222222e-4 | 2.222222e-4 | 5.555556e-4 | 1.000000 | 1.000000 | **−0.997780** | 6218 |
| **4418.4（本腿）** | — | — | — | — | expint 因子 `e^−β → 0`（一步到位） | Padé 因子 **−0.999095** | ≈15200 |

> 门里用 `β=0.0625` 而不是 0.06，是因为 `(u_A − u1)/u_A = e^−β` 与 `Padé 首步 =
> 2a/(2+β)` 这两条恒等式在 0.0625 上可以 1e-9 精度断死；结论与 0.06 行相同
> （u_A=6.4、u_B=16.0、因子 0.941748）。

读数含义：
- 两条车道**都**落在 `F/(νD_c)`，比值 **ε=0.4** 对 `u_B` ⇒ 「1/ε」读法就是 2.5×。
- 指数积分器：`β≥10` 时首步残差 = `e^−β`（10 时 4.5e-5，1800 时下溢为 0）——
  这是它「精确」的严格含义：**刚性一步解析**。
- Padé：`β>2` 一步因子为负 ⇒ 首步冲到 `2F/(2+β)`（=2× 稳态），然后符号交替振荡；
  `β=1800` 要 6218 步才衰到 1e-6，本腿 `β=4418.4` 要 ~1.5 万步（=75 s 物理时间）。
  ⇒ 该腿必须走 darcy-high（①+③）车道；若同 darcy 用默认 Padé，会在 5 s 步长下
  产生一个符号交替、幅度 2× 的寄生振荡。

### 5.2 A/B 两腿的场（ckpt `step_0020000`，t=100 s；父本 `runs/ckpt_ax_T736_epsfit_e0.54`，A/B `runs/ckpt_ax_T736_eqsup`）

几何：球 `solid>0.5` 240 格（i∈[0,11], j∈[138,162]，R=12.7 mm，DX=1 mm）；过渡带
`solid∈(0,1)` 281 格、27 个不同 solid 值（最小 eps 0.39999998）；流体 15919 格。

| 量 | A 默认 1/ε | B superficial | B/A |
|---|---|---|---|
| 球内 mean `|v|` | 1.2989e-3 | 1.8857e-3 | **1.452** |
| 过渡带 mean `|v|` | 2.7469e-3 | 3.3695e-3 | 1.227 |
| 流体区 mean `|v|` | 5.9813e-2 | 5.9700e-2 | **0.998** |
| 球内 mean `ρ` | 1.1287 | 1.1496 | +1.9 % |
| 球内 max `ρ` | 1.1963 | 1.2455 | — |
| 全场 max`|v|` | 9.814e-2 | 9.785e-2 | 0.997 |
| `max|ΔTS|` | — | — | t=50: 2.203e-2；t=100: 2.651e-2 |
| 流体区 `ΔTS` | — | — | **0**（逐点相同） |
| 流体区 `max|Δ|v||` | — | — | t=100: 4.62e-3（=0.2 % of 0.06） |

球内 mean`|v|` 的 B/A 随时间的走向：t=50 s **0.995**（两腿几乎相同）、100 s 1.452、
200 s 1.192、400 s 0.908、600 s 1.467 ⇒ 不是单调偏移，是**反应耦合后的振荡放大**。

### 5.3 A/B 的 CSV 读数（`runs/sampling_ax_T736_{epsfit_e0.54,eqsup}/*_point.csv`，164 行 = 0–800 s / 5 s，`np.interp`）

| 读数 | A 默认 | B superficial | 差 |
|---|---|---|---|
| `TS_center` T@100 s | **343.969 K** | **395.454 K** | **+51.5 K** |
| `TS_center` T@200 s | 508.784 | 560.826 | +52.0 |
| `TS_center` T_end | 734.910 | 734.663 | −0.25 |
| `TF_center` T@100 s | 346.534 | 398.722 | +52.2 |
| `TS_surface` T@100 s | 591.266 | 583.703 | −7.6 |
| `te50`（wood+inter+char ≤50 % m0） | **306.03 s** | **301.42 s** | **−4.6 s** |
| `te50`（仅 wood ≤50 %） | 238.19 | 228.86 | −9.3 |
| `te10` / `te90`（A） | 135 / 390 s | — | — |
| `X_end = 1 − m_end/m0` | **78.66 %** | **78.20 %** | −0.46 pp |
| char_end | 1.153760e-3 kg | 1.178188e-3 kg | +2.1 % |

`m0 = 5.405555e-3 kg = ρ_s 630 × 4/3π(0.0127)³`（**不含 (1−ε)**，与 3D 的标记级
口径不同）。**`te50` 有两个定义**：`scripts/compare_macro_legs.py:183` 用「仅 wood
≤50 % 初值」，README `:35-40` 的 306.0/301.4 是「wood+inter+char 总量 ≤50 % m0」。
两者我都在 CSV 上复现了（306.03/301.42 与 238.19/228.86）。引用 te50 时必须写口径。

### 5.4 A/B 腿是单旋钮（G3 门证明）

对 570 份 tracked YAML 逐叶键 diff：
`benchmarks/park3_ax/eqsup_736/ax_T736_eqsup.yaml`（腿）对
`benchmarks/park3_ax/epsfit/ax_T736_epsfit_e0.54.yaml`（父本）**只差 6 个键**：

```
basic.name                                    （簿记）
sampling.output_dir                           （簿记）
outputControl.checkpoint.path                 （簿记）
outputControl.snapshot.path                   （簿记）
outputControl.vtk.path                        （簿记）
flowProperties.porousEquilibriumSuperficial   （唯一物理键：父本缺省，腿 = True）
```
腿由 `scripts/experiments/ax_eqsup_736_leg_maker.py` 在父本文本后追加该键生成。
两腿的 `darcy=6.0e10`、`porousModel: darcy-high`、`porosity=0.4`、`collision: bgk`、
`streaming: ab`、`dt/dx`、入口 `velocity[1]=0.010` 逐键一致（G3 第二条腿断言）。

### 5.5 门测试（`tests/axisym/test_ax_porous_momentum_book.py`）

```
$ .venv\Scripts\python.exe -m pytest tests/axisym/test_ax_porous_momentum_book.py -q -m "not slow"
..........                                                               [100%]
10 passed, 1 warning in 6.27s       # 复跑一次 6.42 s；读数随机器/预热浮动
```
- **G1**（2 条）：两臂 `Σf/Σe f/Σee f`（f32 kernel）+ 源矩恒等式 + 1/ε 伪源的定量；
- **G2**（6 条）：两条车道 4 个 β 的稳态/首步/一步因子 + 本腿 β=4418.4 的刚性；
- **G3**（2 条）：570 份语料里 flag 只命中 A/B 腿、`configs/` 0 命中、活性腿
  （含 `porosity` 的配置 ≥300 份）+ 单旋钮 diff。

---

## 6. 为什么 A/B 的 45 % 不是线性应力效应（量级核算）

球内（t=100 s，A 臂）：`u ≈ 1.3e-3`、`ρ ≈ 1.13`、`β ≈ 4418`。单位体积：

```
拖曳项        ρ β u        ≈ 1.13 × 4418 × 1.3e-3 ≈ 6.5
应力差        (s−1) ρ u u  ≈ 1.5 × 1.13 × 1.7e-6 ≈ 2.9e-6
比值                       ≈ 4.4e-7
```
即使把应力差换成它的**散度**（界面带 `h=1` 格、`ΔΠ/Δx ~ 3e-6`）仍比拖曳小 5–6 个
量级。⇒ **1/ε 项不可能在线性意义下把球内速度改 45 %。** A/B 的差必然是放大的：

- t=50 s 两腿球内速度几乎相同（0.995），但温度已经差 `max 2.2e-2`
  （球内均值 7e-3 ≈ 2 K）；
- t=100 s 速度差 1.45×、温度差 2.65e-2；流体区温度**逐点相同**；
- ⇒ 分叉入口在**多孔格内的温度/局部对流**，再经 Arrhenius（`Ea/R = 17800 K`，
  2 K ≈ 8 % 速率）→ 产气 → `ρ`、`u` 的反馈；A/B 只是两种「多孔内对流」设置下
  同一放大器的两条轨迹，不是「两条等价的方程」。

这一条是本文**没有闭合**的环（需要球内速度的时间序列才能定量），见 §8。

---

## 7. 实施建议

**7.1 先定口径**（这是唯一的根问题）：在 `docs/design/` 写死「ρ 是 intrinsic 还是
superficial、u 是 seepage 还是 intrinsic」，然后让 §2.7 的五个因子一次对齐。两个候选
patch：

- **C（体积平均 / intrinsic，与 `_source` docstring 引的 Rong2010 一致）**
  - 压力梯度 ×ε：需要在均衡里让压力部分带 ε ⇒ 实际做法是**质量存储改存 `ερ`**
    （`_geq` 的 `r*ρ` → `r*ε*ρ`，`_macro_local:644` 的 `rho=max(sumG/r,EPS)` 同步改），
    代价：`_rho_phys`、化学、热源、checkpoint 全链路的密度口径都要跟着查。
  - 体积粘性项 `∇·(ε ν_eff ∇u)`（现在没有；`_mu_lu` 返回运动学 ν）。
  - 结论：物理上最自洽、工程量最大。
- **D（superficial/seepage）**
  - 去掉拖曳与体驱动力的 ε：`_flow.py:354`（`a *= eps`）、`:358`（`beta`）、
    `:359`（`gamma`）。`_source:674` 的几何项不变；`_geq` 用 flag on（s=1）。
  - 代价：3 行；后果可预测——压力驱动 `u` 从 `−∇p/(ενD_c)` 变成
    `−∇p/(νD_c)`（ε=0.4 时 **2.5× 更小**）⇒ 球内渗流更慢 ⇒ `te50` 更晚。
  - 这是**最省事且可 A/B 验证**的路线。

**7.2 不要把这个 flag 当修复**：它只动对流（§5.4）。把「A/B 证明多孔方程修好了」
写进文档是过度声称；正确说法是「对流口径 1/ε→1 在这条腿上把 `te50` 提前 4.6 s」。

**7.3 判据（建议加进 §7.4 的门）**：
- 等价性判据：`|Δte50| ≤ 0.5 s` 且 `|ΔT@100| ≤ 2 K` 视为「同一条腿」；
- 本次 A/B 的实测差 `Δte50 = 4.6 s`、`ΔT@100 = 51.5 K` ⇒ **不满足**，两臂不可互换；
- 若实施 D：预测球内 `u` 降 2.5×、`te50` 变晚。**先写预测再跑**，方向不符即判 D 方案
  的推导有错（R63：门槛来源要能被否证）。

**7.4 建议的稳态判别门（manufactured，不依赖本腿）**：周期多孔板 + ①均匀体积力
（预测 `u=F/(νD_c)`，ε 无关，四候选同值，可判「有没有把 ε 加错在重积分处」）、
②固定压差（预测 `u=−∇p/(νD_c)` 对 C/D、`2.5×` 对 A/B，一刀判别 §2.7）。

**7.5 顺带的两条**：
- `_source_mass_projection`（`_flow.py:908-918`，默认 False，仅脚本可达）：`ΣS=0` 是
  解析恒等式（G1 残差 ~1e-18），这个投影在精确算术下是 no-op；它的注释
  （`:909-913`「Eq.(9) 源携带与 dc 成比例的质量矩，会排空域内 H 总量」）与代码矛盾。
  建议改成断言而不是投影。
- `guo_half_step_velocity`（`_collision.py:59`）全仓无调用者（前次审计 flow.md §7）；
  ax 的半步已在 `_acceleration:350` 内联。

---

## 8. 未解决疑点

1. **C 还是 D**：需要一次物理口径裁定（本腿无法判别；判别实验见 §7.4）。
2. **45 % 的放大链条**：缺球内速度的时间序列。建议在 `outputControl.sampling` 加一个
   球内 `v` 探针（或把 `checkpoint.interval` 从 10000 步降到 1000 步跑 0–150 s），
   才能分辨「界面非平衡应力 → 局部对流」还是「温度 → 反应 → 产气」先动。
3. **拖曳用的 ν 与密度簿**：`β` 用 `_mu_lu`（运动学 ν_lu），而化学/热解用 `_rho_phys`
   （前次审计 §10）；多孔拖曳是否该用动力粘度 `μ=ρν` 在 `a=…/ρ` 之后其实等价
   （`βu` 是加速度量纲 ⇒ 用 ν 正确），但 `_rho_phys` 与 lattice ρ 的 2.148 比值
   （736 K）会不会通过 `a *= eps` 进入多孔区，未验。
4. **MRT + 多孔**：语料只有 1 条（`benchmarks/park3_ax/dh_uniform_probe/ax_dbg_v005_mrt.yaml`），
   `_mrt_source_moments:721-769` 走 Rong Eq.24 的 `phi[1]=rρ·6uF/eps`、`phi[7]=rρ·2(...)/eps`
   ——这些 `/eps` 与 §2.7 的口径是否一致未验（BGK 腿不经过它们）。
5. **壁面 ghost 的 ε**：`wall_geq=_geq(...,_porosity(iw,j))`（`:1001`）在 NEES 外推里
   用 ε 加权，而源项钉 1；两者在壁面处的组合误差未测（G1 只测了体源）。
6. **`te50` 两个定义并存**（§5.3），跨报告比较前必须声明口径。
7. **A/B 只覆盖 736 K / ε=0.4 / darcy-high 一条车道**（seed+expint）；默认 Padé 车道
   在 `β>2` 的 210 个 darcy-high zone 里的暴露面本次没跑（GK 只读配置）。

---

## 9. 复现

```powershell
# 门（G1/G2/G3），默认道
.venv\Scripts\python.exe -m pytest tests/axisym/test_ax_porous_momentum_book.py -q -m "not slow"
# ⇒ 10 passed in 6.27 s（复跑 6.42 s）

# numpy 车道读数表
.venv\Scripts\python.exe _tmp_porous_book_probe.py

# A/B 单旋钮证明（无需算例）
.venv\Scripts\python.exe -c "…flatten diff 两 YAML…"   # 见 G3 第二条腿
```
