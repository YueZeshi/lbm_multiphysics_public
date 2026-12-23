# ax 热解腿 736 K：Sutherland 黏度 vs 恒黏度（同树对照）——发散检查 + 与 exp/OF 对比

日期： · 机器：Windows 11 / RTX 4060 Laptop（CUDA）· 分支：`develop`（工作区读数，未绑提交）

> ** 16:00 更新（OF 参考数据换代 + 目标口径改变）**
>
> - `data/reference/park_macro_tga/**` 于 14:52 被整体替换（并行会话提交 `af311ef3`/`98234b62`/`36ae4a16`）：
>   **ofax 行 = 上游原版 pjzuk/porousGasificationFoam @ a9da3e5 / OpenFOAM-v2606 的六温度重跑**
>   （0→800 s 统一），替代 的移植构建（那个构建有两个回归：R1 产气源项冻结在
>   3.59e-11 kg/(m3 s)、R2 gas/targas 源项互换）。
> - **of3d 行仍是 旧构建 ⇒ 陈旧**；数据集 README 明令「of3d 与 ofax 不得同表比较」。
>   本报告里 of3d 的数字保留但**一律标注「旧」**，不作为结论依据。
> - **框架变了：目标是 Park 实验（exp），OpenFOAM 只是参考。** 所有 OF 数字都降级成参考列。
> - ofax 的 m0 = 4.451175e-05 kg（几何初始固相质量）⇒ **只有归一量 m/m0 可比**，绝对 kg 不可比。
> - 复算入口：`scripts/experiments/ax_multitemp_exp_target.py`（多温度记分板 + 重绘曲线）、
>   `scripts/experiments/ax_sutherland_t736_ab.py`（A/B，OF 列已按新口径标注）。
> - 脚本另修一处标签错误：OF 1 s 探针有 6 列（`T_gas_{center,mid,surface}` / `Ts_solid_{center,mid,surface}`），
>   此前 A/B 脚本把 `Ts_solid_surface_K` 充给了 TF_center/TF_surface 两行 ⇒ 现已一一对应
>   （TS_*↔Ts_solid_*、TF_*↔T_gas_*）。
> - ⚠ **更正本报告早先的一个判断**：在 15:44 的一次口头答复里我说过「误差在 688↔736 K 变号
>   （低温太慢、高温太快）」——那是**拿陈旧的 of3d 读数**比出来的。对着新 ofax + exp 重新判：
>   **没有变号，LBM 在 633–879 K 全部比实验慢**（详见 `ax_parity_legs.md` 的多温度表）。


## 一句话结论

1. **没有发散。** Sutherland 腿跑满 `endTime: 800 s`（160 000 步，MLUPS 441，墙钟 2325.6 s），
   4830 个采样值 **0 个非有限**、1882 条 `__LBM_PROGRESS__` 记录 **0 个非有限**；
   v_max 峰值 0.0745 @216.7 s 后**回落**到 0.0469，t_max 全程 ≤ 736.74 K；
   核内 ω ∈ [0.95, 1.28] 远低于 BGK 上限 1.9996，粒子内 Darcy 阻力系数 β ≤ 0.184
   远低于 Padé 翻转阈值 2（崩过的腿 β=74.6）。**换 Sutherland 不会把这条腿搞发散。**
2. **而且它对这条腿几乎是中性的。** 同树对照（同一棵树上只换黏度模型）：
   `te_Ys_090/075/050/025` = 176.2/229.7/338.6/614.6 s（恒黏度）→ 175.9/229.0/335.7/603.4 s
   （Sutherland）⇒ **差 0.2 %–1.8 %，且方向是略快**；温度场峰值差 ≤ 1.6 K。
   ⇒ 这条腿的失重速率由**固体侧热传导/化学**控制，黏度不是控制项。
3. **与实验的差距不是 Sutherland 造成的。** 归档的旧树基线（同一份配置、恒黏度、00:24–00:48 跑）
   `te_Ys_050` = 266.9 s（/exp = **1.005×**，几乎正中实验）；同树恒黏度对照是 338.6 s
   （/exp = **1.275×**）。⇒ 这 **+27 % 的变慢**来自**代码树漂移**
   （ 02:56 `d25f4a9e` 生焓分母回退 + 03:33 `31a02eaf` 密度簿收成唯一一本），
   **与黏度模型无关**。先做跨树 A/B 会把树的锅扣到黏度头上——本报告用同树对照把这一层剥掉了。
4. 顺带记下一条**同族的稳定性旁证**：另一会话的 `configs/ax_ofcp_T*_suth.yaml` 六条腿里
   T736/T831/T879 **跑完**（tmax 748.9/847.7/897.6 K，有界），T633/T688 跑到 t≈930 s 仍有界，
   T783 在 step 20667 被外部杀掉（stderr 无 traceback ⇒ 不是 NaN）。
5. **对着新 OF 参考重述差距（ 16:00）**：新 ofax（v2606）在 736 K 的
   `te_Ys_050` = 246.3 s、**比实验（265.5 s）还快 7 %**（ofax/exp = 0.928）；本腿
   `suth` = 335.7 s ⇒ **是实验的 1.264×**。⇒ **OF 已经把「早期段」做对，实验是可达标的；
   我们比 OF 还慢 36 %** ⇒ 差距是**我们自己的**，不是「参考太严」。
   多温度看（u=0.005 族，见 `ax_parity_legs.md`）：LBM/exp = 1.367（688 K）/
   1.264（736 K）/ 1.232（783 K）/ 1.118（831 K）/ 1.100（879 K）⇒ **六档全部偏慢，低温最严重**。


## ⚠ 树绑定状态（先读这一段）

| 腿 | 黏度 | 运行窗口 | 树 | 采样目录 |
|---|---|---|---|---|
| `base`（归档基线）| constant 1.5e-5 | 00:24:22 → 00:48:30 | **旧树**（`31a02eaf` 03:33 之前）| `runs/sampling_axT736_ngs_dh_nb/` |
| `suth` | Sutherland | 05:39:31 → 06:18:18 | 当前树（HEAD `9a0e7538`）| `runs/sampling_axT736_ngs_dh_nb_suth/` |
| `constctl`（同树对照）| constant 1.5e-5 | 06:22:12 → 06:48:42 | 当前树（同一棵）| `runs/sampling_axT736_ngs_dh_nb_constctl/` |

- `suth` 运行期间（06:04:49）落的 `9e2368ed`：`src/` 改动**只有注释 + 一条加载期告警**
  （`git show 9e2368ed -- src/` 逐行看过：`_chemical.py`/`_step_sources.py` 只改注释，
  `_config_loader.py` 只加「darcy-high × 显式 drag 键」告警，**不改物理**），且进程 05:39 已 import ⇒ 对本腿无效。
- 旧树 `base` 与同树 `constctl` 之间，`src/` 上**有物理改动**的提交只有两个：
  `d25f4a9e`（02:56，生焓分母回归 → 回退到格子 rho）与 `31a02eaf`（03:33，生焓伴随项改混合增量 +
  密度簿收成唯一一本）；其余（`4ca89d36`/`3eb233c9` 是 2D/3D 侧，`2ba9d092`/`9e2368ed` 是门/注释）
  对本腿无物理作用。
- 旧树那条腿的配置是**工作区副本**，01:05 才以 `c0ebd1b0` 入库；入库时的两处修正
  （`basic.name` 身份名、darcy-high 的 `dragSeedCompensation` 钉值）按 devlog 明示**不改物理**
  （有效值本来就是 true）。
- ⇒ **黏度的干净读数只能取 `constctl` vs `suth`**（同树）；`base` 只作「树漂移量级」的参照。

## 设置

| 项 | 值 |
|---|---|
| 腿（配置）| `configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml`（文件名未改；`configs/my_case.yaml` 是 `constctl` 的 gitignored 副本）|
| 黏度改动 | `flowProperties.viscosity: {type: constant, value: 1.5e-5}` → `{type: sutherland, As: 1.672120e-06, Ts: 170.672}`（As/Ts = OF `sutherlandTransport` 的常数，与同族 `configs/ax_ofcp_T*_suth.yaml` 一致）|
| 其它改动 | **只有** `basic.name` 与四个输出目录加 `_suth` 后缀（非物理改动：不覆盖基线采样 + provenance 可分辨，R64）|
| 几何 | 53×300 格，dx=1e-3 m，球 R=12.7 mm，球心 z=0.150 m；DT=5e-3 s；endTime 800 s |
| 道 | `porousModel: darcy-high`（2.5e6）+ `dragSeedCompensation: true` + `pressureEvolution: true` + `pyroMassSourceEnthalpy: false`（与基线逐字相同）|
| 采样 | 5 s 间隔，14 个 CSV（global_integral ×5、outlet_flux ×2、point ×7），161 点 |

## ⚠ 单位口径 caveat（引用本报告任何 ν 数字时必须一起引用）

ax 的独立 `type: sutherland` 分支是**运动学**口径（`src/LBM/LBM_ax/_flow.py:234-243`）：

```
nu_lu = As · T^1.5 / (T + Ts) · dt / dx²        （As 按 m²/s 原样用）
```

OF 的 `sutherlandTransport` 给的是**动力学** μ[Pa·s]，两者差一个 1/ρ_phys：

| 口径 | 736 K 的 ν | 相对恒黏度 1.5e-5 |
|---|---|---|
| 本腿（运动学，As=1.672120e-06）| 3.682e-5 m²/s | 2.457× |
| OF 动力学 μ/ρ（ρ=101325/(296.9·T)=0.4637 kg/m³）| 7.942e-5 m²/s | 5.29× |
| 恒黏度基线 | 1.5e-5 m²/s | 1× |

⇒ 本腿的 Sutherland **不是 OF 的那条 Sutherland**（736 K 处差 2.156× = T·R/P）。要「OF 等价」的
黏度得走 `type: mixture` + 每物种 `dynamic: true`（`src/LBM/config/_config_loader.py:2312-2331`），
那是另一条路（同族夹具里有未定位的 NaN），本报告不做。

## 方法：核内探针（证明这条腿的 Sutherland 分支真的活着，R70）

「改了 YAML」本身**不构成**「改了物理」：loader 的 sutherland 分支从不调用 `set_viscosity`，
主机标量 `visco` 停在构造缺省 1/6（=0.166667），banner 打出来的 `ν_LU=0.166667, τ=1.0000`
是**过期值**（`src/LBM/LBM_ax/_info.py:41`）——照它读会以为「黏度没生效」。
所以用 `scripts/experiments/ax_leg_mu_lu_probe.py` 直接调**核里的** `_mu_lu(i,j)` 读数：

```
.venv/Scripts/python.exe scripts/experiments/ax_leg_mu_lu_probe.py \
    configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml
```

| 探针格点 | 核内 T | sutherland 臂 ν_lu | 手算 As·T^1.5/(T+Ts)·dt/dx² | constant 臂 ν_lu | ω_suth | ω_const |
|---|---|---|---|---|---|---|
| 轴上（球心高度）| 305.00 K | 0.09362237 | 0.09362237（rel 4.86e-08）| 0.07500000 | 1.280628 | 1.379310 |
| 靠壁 | 736.00 K | 0.18412128 | 0.18412127（rel 5.59e-08）| 0.07500000 | 0.950242 | 1.379310 |

（exit 0，判据 PASS：核内值与手算一致、两臂确实不同、ω < BGK 上限 1.9996、β < 2。原始输出存
`tests/docs/experiments/data/ax_sutherland_T736_probe.txt`。）

Darcy 阻力系数按核里的 `beta = eps * mu_lu * coefDarcy` 组装
（`src/LBM/LBM_ax/_flow.py:587`；粒子内 ε=0.4、coefDarcy=2.5）：
sutherland **β=0.0936**（@305 K）… **0.1841**（@736 K）vs constant **β=0.0750**
—— 都远低于 Padé 翻转阈值 2（历史崩掉的腿 β=74.6，干净对照 β=1.47）。

探针脚本里踩过的三个坑（已写进脚本注释）：

1. `ti.static` 分支在**该核首次 trace** 时定死 ⇒「换主机标志后调同一个核」读到的还是旧分支
   （第一版因此**假读出**「两臂相同 ⇒ sutherland 臂是死的」）⇒ 必须用**两个不同的探针核**。
2. `ti.init()` 必须在建探针场之前，否则 `TaichiRuntimeError: Cannont create field`。
3. β 必须在**粒子内部**格点读（第一版读的是靠壁格点，拿到 coefDarcy=0 / ε=1.0）。

## 结果 1：发散检查

| 判据 | `base`（旧树，恒黏度）| `constctl`（同树，恒黏度）| `suth`（同树，Sutherland）|
|---|---|---|---|
| 跑完步数 / 终时刻 | 160 000 / 800.0 s | **160 000 / 800.0 s**（`LBM finished.`）| **160 000 / 800.005 s**（`LBM finished.`）|
| 非有限采样值 / 总数 | 0 / 4830 | **0 / 4830** | **0 / 4830** |
| 非有限 progress 记录 | 0 / 1139 | **0 / 1273** | **0 / 1882** |
| v_max 末值 | 0.0447406 | 0.0434092 | 0.0469365 |
| v_max 峰值 | 0.0557803 @ 209.8 s | 0.0707631 @ — | 0.0744652 @ 216.7 s |
| t_max 末值 / 峰值 | 739.276 / **743.939 K @ 464.0 s** | 736.508 / **736.518 K** | 736.743 / **736.743 K** |
| ω 上限余量（核内探针）| ω=1.379（上限 1.9996）| ω=1.379 | ω ∈ [0.950, 1.281]（不触限）|
| β（粒子内格点，探针）| 0.0750 | 0.0750 | 0.1841（@736 K；阈值 2）|

判读：

- **没有发散**：v_max 在 ~210 s 见顶后回落，t_max 不越界，采样与 progress 全程有限，
  无 NaN、无 traceback（stderr 只有 Taichi 的 f32←f64 精度告警）。
- **旧树基线才有放热过冲**（t_max 743.94 K，+7.9 K 过壁温）；**当前树的两条腿都没有过冲**
  （t_max ≤ 736.75 K，贴着壁温）⇒ 过冲是旧树的产物（生焓/密度记账改动之前），不是黏度造成的。
- Sutherland 腿的 v_max 峰值比同树恒黏度高 5.2 %（0.0745 vs 0.0708）：ν 大 ⇒ 黏性阻尼弱一点，
  瞬态动量大一点。**有界、且随后回落**，属受控瞬态。

## 结果 2：与 exp / OF 对比（**同树 A/B 为主**）

读数由脚本生成（R68：发表成表的读数必须脚本生成、每行可被脚本否证）：

```
.venv/Scripts/python.exe scripts/experiments/ax_sutherland_t736_ab.py \
    --base runs/sampling_axT736_ngs_dh_nb_constctl --new runs/sampling_axT736_ngs_dh_nb_suth \
    --level 736 --base-log runs/axT736_ngs_dh_nb_constctl_prod.log \
                 --new-log  runs/axT736_ngs_dh_nb_suth_prod.log
```

```
判据                         base(常黏度) new(Sutherland)         Δ  new/base   of3d(旧) ofax(v26)       exp
Y_solid<=0.90 [s]              176.2           175.9      -0.3     0.998     132.4     108.9     131.4
Y_solid<=0.75 [s]              229.7           229.0      -0.7     0.997     164.6     163.6     187.8
Y_solid<=0.50 [s]              338.6           335.7      -2.9     0.992     221.3     246.3     265.5
Y_solid<=0.25 [s]              614.6           603.4     -11.2     0.982     309.0     390.2     411.9
wood<=50%   [s]                259.4           258.4      -1.1     0.996     185.3     193.0       —
wood<=10%   [s]                438.2           432.5      -5.8     0.987     273.3     319.0       —
wood<=1%    [s]                572.8           562.8     -10.0     0.983     317.4     391.8       —
char<=90%终值 [s]                675.0           663.8     -11.2     0.983     317.1     401.7       —
char/m0 终值                    0.2191          0.2188   -0.0003     0.999    0.2124    0.2211       —
Y_solid 终值                    0.2197          0.2192   -0.0006     0.997    0.2124    0.2211    0.2110
X_end 转化率 [%]                 78.026          78.082     0.056              78.762    77.889    78.900   ← of3d(旧)/ofax(v2606)/exp
```

（`of3d(旧)` = 陈旧构建，仅留档不引用；`ofax(v26)` = 上游 v2606 重跑，是**参考**列；
`exp` = **目标**列。ofax 的 0.2211 与旧 ofax 的 0.2128 不可混用 —— 新 ofax 的 m0 口径变了，
只有归一量可比。）

与实验的比值（三条腿）：

| 判据 | exp | `base`（旧树恒黏度）| base/exp | `constctl`（同树恒黏度）| constctl/exp | `suth`（同树 Sutherland）| suth/exp |
|---|---|---|---|---|---|---|---|
| te_Ys_090 (s) | 131.4 | 167.4 | 1.274 | 176.2 | 1.341 | 175.9 | 1.339 |
| te_Ys_075 (s) | 187.8 | 203.8 | 1.085 | 229.7 | 1.223 | 229.0 | 1.219 |
| te_Ys_050 (s) | 265.5 | 266.9 | **1.005** | 338.6 | **1.275** | 335.7 | **1.264** |
| te_Ys_025 (s) | 411.9 | 396.6 | 0.963 | 614.6 | 1.492 | 603.4 | 1.465 |
| Y_solid 终值 | 0.2110（@600 s）| 0.2041 | 0.967 | 0.2197 | 1.041 | 0.2192 | 1.039 |

（OF 参考：新 ofax（v2606）te_Ys_050 = 246.3 s、te_Ys_025 = 390.2 s ⇒ 当前树的两条腿是它的
**1.36–1.38×**；而新 ofax 自己只有实验的 **0.928×** ⇒ **OF 把早期段做对了、实验是可达标的，
我们比 OF 还慢 36 %**。旧树基线是实验的 1.005×。**终值产率那行不可直接比**：exp 的 0.211 是
600 s 的值，当前树两条腿在 600 s 时 Y_solid 仍 0.2557/0.2513，800 s 才到 0.2197/0.2192 ⇒ 是
**时间截断**不是收敛。）

### 2.1 黏度效应：≤2 %（同树）

- 失重判据：`te_Ys_*` 差 0.2 %–1.8 %，且**全部是 Sutherland 更快**（0.982–0.998×）。
- 温度场：峰值差 ≤ 1.6 K（`TS_center` 730.63 → 732.13 K，`TS_surface` 735.61 → 735.71 K）。
- 终值：`Y_solid` 0.2197 → 0.2192（−0.3 %），`X_end` 78.026 % → 78.082 %（+0.06 个百分点）。
- 动力学方向与「ν 大 ⇒ 阻尼大 ⇒ 加热慢」的直觉**相反**（差 ≤1.8 %，在噪声量级内）。
  读法：**这条腿的失重速率由固体侧热传导/化学控制，黏度不是控制项**；
  连 Darcy 阻力道都没改写它（β 从 0.075 升到 0.184，若阻力道主导，反应曲线会明显变形）。
  唯一可见的黏度效应是瞬态动量（v_max 峰 +5.2 %）。

### 2.2 树漂移：+27 %（这才是与 exp 差距的来源）

同一份配置、同一份黏度（恒黏度 1.5e-5），只换代码树：

| 判据 | 旧树 `base`（00:24）| 同树 `constctl`（06:22）| 漂移 |
|---|---|---|---|
| te_Ys_090 (s) | 167.4 | 176.2 | +5.3 % |
| te_Ys_075 (s) | 203.8 | 229.7 | +12.7 % |
| te_Ys_050 (s) | 266.9 | 338.6 | **+26.8 %** |
| te_Ys_025 (s) | 396.6 | 614.6 | +55.0 % |
| t_max 峰值 | 743.94 K @464 s | 736.52 K（无过冲）| 过冲消失 |
| te_Ys_050/exp | 1.005 | 1.275 | — |

⇒ 漂移**随时间放大**（早期 5 % → 后期 55 %），形态与「热学/记账口径变了」一致，
与「黏度/阻力变了」不一致（后者应是单调缩放，不会吞掉放热过冲）。
候选提交只有两个有物理作用：`d25f4a9e`（02:56，生焓分母回归 → 回退到格子 rho）与
`31a02eaf`（03:33，生焓伴随项改混合增量 + 密度簿收成唯一一本）；**本报告没有做逐提交二分**
（见未结项）。注意 `31a02eaf` 的混合增量只作用在**生焓伴随项**上，而本腿
`pyroMassSourceEnthalpy: false` ⇒ 那一项是关的 ⇒ 更可能起作用的是**密度簿统一**
（化学按真实 ρ 记账）与 `d25f4a9e` 的反应热分母。

### 2.3 同刻轨迹（同一棵树的两条腿，t 单位 s）

```
  t[s]   Ys_base    Ys_new    wood_b    wood_n     Tsc_b     Tsc_n     Tss_b     Tss_n     dT_b     dT_n
    30    1.0000    1.0000    1.0000    1.0000    305.26    305.26    408.38    407.84   103.12   102.58
    60    1.0000    1.0000    0.9999    0.9999    315.35    315.36    482.00    481.26   166.65   165.90
   120    0.9892    0.9891    0.9806    0.9805    398.97    399.02    579.70    579.18   180.73   180.16
   180    0.8906    0.8897    0.8268    0.8255    500.85    500.93    621.36    621.28   120.52   120.35
   240    0.7209    0.7186    0.5755    0.5722    561.30    561.72    642.85    642.99    81.56    81.27
   300    0.5734    0.5693    0.3653    0.3597    580.74    581.65    680.02    680.02    99.27    98.37
   360    0.4651    0.4597    0.2202    0.2132    587.60    588.77    704.01    703.77   116.40   115.00
   420    0.3859    0.3799    0.1224    0.1155    593.82    595.27    712.34    712.31   118.52   117.05
   480    0.3278    0.3220    0.0591    0.0533    601.87    603.82    718.28    718.44   116.41   114.62
   540    0.2855    0.2803    0.0217    0.0179    613.75    616.85    723.15    723.47   109.40   106.62
   600    0.2557    0.2513    0.0040    0.0025    635.26    642.11    727.34    727.78    92.08    85.66
```

（Tsc/Tss = 球心/表面固体温度 K，dT = 表面−中心。两条腿在 t≤600 s 全程重合到 ≤6.8 K / ≤0.01 失重。）

### 2.4 峰值温度

```
峰值                              base K @ s           new K @ s        ΔK   OF 峰值 (of3d 旧 / ofax v2606)
TS_center                     730.63 @ 800        732.13 @ 800      1.50   948.9294 @ 331.0 / 846.9844 @ 420.0
TS_surface                    735.61 @ 800        735.71 @ 800      0.10   737.502 @ 331.0 / 750.4939 @ 420.0
TF_center                     730.30 @ 800        731.95 @ 800      1.64   900.4780 @ 331.0 / 821.7012 @ 420.0
TF_surface                    735.49 @ 800        735.62 @ 800      0.13   740.8270 @ 329.0 / 750.4678 @ 420.0
```

读法：

- 两条腿的峰值**都落在窗口末端（800 s）** ⇒ 800 s 对当前树**不够**，峰值是**截断值**不是真峰
  （失重曲线到 800 s 还没走完，见 `wood<=1%` 在 572.8/562.8 s 才达成）。
- **探针位置 caveat**：本配置的 `TS_surface`/`TF_surface` 探针在球的**顶极点**（r=0, z=0.162），
  不是 OF 的赤道探针（r=12.2 mm）⇒ 表面温度**不能**与 OF 的 `Ts_solid_surface_peak` 直接比；
  中心温度可比但仍受「OF 6 mm 偏心 vs 本腿球心」影响。OF 侧现在一一对应：TS_*↔`Ts_solid_*`、
  TF_*↔`T_gas_*`（此前脚本拿 `Ts_solid_surface_K` 充 TF 行，已修）。
- **本腿没有放热过冲，OF 与实验都有**（新 ofax 中心峰 847.0 K @420 s，气相中心 821.7 K @420 s；
  旧 of3d 948.9 K）⇒ 差 ~115 K 的主因是**本腿 `pyroMassSourceEnthalpy: false`（无生焓伴随项）**
  + 固相 cp/k 口径，不是黏度。Park 图 3 的数字化中心峰是 **794.40 K**。
- **OF 峰值有四个口径**（引用时必须写清用的哪个）：新 ofax `anchors.csv` 记 **847.0 K @420 s**；
  OF 提交的 1 s 探针重采样（本报告与 A/B 脚本用这个）**846.98 K @420 s**（差 0.02 K）；
  陈旧 of3d 记 **948.93 K @331 s**（旧构建 + 旧几何，不可与新 ofax 同表）；Park 图 3 数字化 **794.40 K**。
  ⇒ 峰值温度的**绝对值**不可跨源硬比；本报告只用「LBM 有/无过冲」「峰值时刻」这两个**定性**判据。

## 结果 3：`outlet_flux` 两列**不能**当质量账用（仪器自证）

脚本里加了一道自证：把出口 `cumulative` 列与域内 `global_integral` 末值比：

```
物种                                 base 域内              new 域内           base 出口累计            new 出口累计
wood                              0.000000            0.000000                 —                 —
intermediate                      0.000003            0.000002                 —                 —
char                              0.001185            0.001183                 —                 —
tar                              0.000000            0.000000            0.006386            0.006395
syngas                            0.000006            0.000004            0.001262            0.001263
  [base] tar: 出口累计/域内存量 = 7.746e+09   !! 出口累计 ≫ 域内存量 ⇒ 该列不是质量账
  [base] syngas: 出口累计/域内存量 = 2.006e+02   !! 同上
  [new]  tar: 出口累计/域内存量 = 2.083e+10   !! 同上
  [new]  syngas: 出口累计/域内存量 = 3.400e+02   !! 同上
```

⇒ 出口累计比域内存量大 2–10 个数量级，**它根本不是质量账**（CSV 里那一列的表头写着
`distribution-ledger`，同文件的「速率」列是 1e-23…1e-14 kg/s 这种量级，也对不上）。
⇒ 本报告**不从这两列下任何守恒结论**；表里那条「气账闭合率 181.3 % / 181.4 %」是
**仪器读数**，不是物理。（基线腿 61 % 早已在 `ax_T736_darcy_high_rhop.md`
登记为「gas-balance ledger does not close」；这是**全族**的问题，不是 Sutherland 引入的。）

## 结果 4：配置参数对照（park 腿 vs OF 对齐腿）——还有哪些参数没对应过去

本报告用的 yaml 是 **`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml`**
（本文件，Sutherland 版）；同树恒黏度对照腿用的是它的 gitignored 副本 `configs/my_case.yaml`
（只把 viscosity 换回 `constant` + 改 name/输出目录）。对照对象取**同族的 OF 对齐 Sutherland 腿**
`configs/ax_ofcp_T736_suth.yaml`（另一会话产的，As/Ts 与本腿同源）。

脚本：`scripts/experiments/ax_config_param_diff.py`（扁平化 dot-path 逐键对照）
原始输出：`tests/docs/experiments/data/ax_config_parity_park_vs_ofcp.txt`
⇒ 141 条路径：same 120 / different 18 / only-A 3 / only-B 0。

物理上**没对应过去**的（按影响排序）：

| # | 参数 | park 腿（本报告）| OF 对齐腿 | 影响 |
|---|---|---|---|---|
| 1 | `chemicalProperties.species.wood.thermal.{capacity,conductivity}` | 2400 / 0.25 | 1800 / 0.341 | 固体热容/导热率 ⇒ 直接决定颗粒升温速率（LBM 中心峰 732 K vs 新 ofax 847 K 的**头号嫌疑**）|
| 2 | `…species.intermediate.thermal` / `…species.char.thermal` | 1500 / 0.2 | 1054 / 0.156 | 同上（中间相/残炭）|
| 3 | `thermalPropertiesSolid.thermalDiff.value`（由上两项的混合规则算出）| 1.6534391534391535e-07 | 3.0070546737213404e-07 | 固相扩散率随之差 1.82× |
| 4 | `chemicalProperties.reactions[*].rate-constant.Ea` | 148000 / 117000 / 161000 | 147996.9 / 116402.5 / 157975.3 | 前两步差 0.002 % / 0.51 %，**成炭步差 1.88 %** ⇒ 后期失重速率 |
| 5 | `boundaryCondition.down.flow.velocity` | [0, 0.005] m/s | [0, 0.01] m/s | 入流速度 2× ⇒ 停留时间/对流换热不同 ⇒ 两条腿**不能** 1:1 比 |
| 6 | `initialCondition.solid.particle.porousModel` | `darcy-high` | `darcy` | 阻力道语义不同（β / 拖曳约定）|
| 7 | `basic.pressureEvolution` | `true` | **无此键** | OF 对齐腿**没开**显式压强/真实密度台账 ⇒ 两腿的密度簿不同源 |
| 8 | `flowProperties.gasState.referenceTemperature` | 305.0 | 无 | 参考态声明（OF 腿不声明）|
| 9 | `basic.dragSeedCompensation` | `true` | `false` | 拖曳约定钉值不同（darcy-high 道会自己派生该约定）|
| 10 | `sampling.items` | 14 项（表面探针在**顶极点** r=0, z=0.162）| 18 项，多 4 个**径向**探针 `TS_ofm`/`TF_ofm`(r=6.25 mm)、`TS_ofs`/`TF_ofs`(r=12.2 mm) | ⇒ §2.4 里「表面温度 vs OF」本来就不能直接比，**根因就在这里** |

非物理（身份/输出）：`basic.name`、四个输出目录、`outputControl.vtk.interval`（800 s vs 20 s）、
`basic.pyroVolumeProjection: false`（显式钉缺省）。

⇒ 结论：**除黏度外还有 8 处物理不一致** ⇒ 「park 腿 vs OF 对齐腿」现在**不是** 1:1 对照；
`ax_ofcp_T*_suth` 族只能当「同族换黏度模型不炸」的旁证，**不能**当 park 腿的 Sutherland 参照。
若要把 OF 口径搬进 park 腿，建议顺序：① 固相 cp/k（#1–#3）② 径向探针（#10）③ 入流速度（#5）
④ 成炭步 Ea（#4）⑤ 阻力道（#6）——每改一项单独跑一条腿并绑定提交。

## 结论与建议

1. **发散问题：否。** 换 Sutherland 不会让这条腿发散，数值上还有裕度（ω/β 离阈值都远，
   v_max 有界回落，t_max 不越界）。同族 633–879 K 的 `ax_ofcp_T*_suth` 腿也有三条跑完、两条在跑、
   无 NaN。
2. **黏度效应：中性（≤2 %）。** 同树对照下 `te_Ys_*` 差 0.2 %–1.8 %、温度差 ≤1.6 K ⇒
   **换黏度模型不改变这条腿的热解结论**。⇒ 既然用户要求换，那就换着；**但不要把
   「和 exp 的差距」记到黏度账上**。
3. **真正要追的是树漂移。** 同配置同黏度下，当前树比旧树慢 27 %（`te_Ys_050` 266.9 → 338.6 s），
   `/exp` 从 1.005 变成 1.275，而且**放热过冲消失了** ⇒ 嫌疑人是 上午那两个
   记账改动（`d25f4a9e` / `31a02eaf`），建议**逐提交二分**（本报告未做）。
4. **基线建议**：把 `constctl`（同树恒黏度，338.6 s / 1.275× exp）登记为 736 K `ngs_dh_nb` 族
   在当前树上的新基线；旧树的 266.9 s 只能当历史读数引用。
5. **800 s 不够**：当前树两条腿的峰值温度都落在窗口末端、失重也没走完 ⇒ 要出终值产率与真实峰值，
   需要 `endTime ≥ 1200 s`。
6. 若目标是**复现 OF 的 Sutherland**：必须走 `type: mixture` + 每物种 `dynamic: true`
   （ax 独立 sutherland 分支是运动学口径，736 K 处差 2.156×），本报告未做。
7. **（ 16:00 补）目标是 exp、OF 只是参考**：新 ofax（v2606）自己就是实验的
   0.90–0.95×（688–879 K），说明**实验是可达标的**；我们 1.10–1.37×（六档全慢，低温最差）⇒
   下一步不是「追 OF 的温度绝对值」，而是**把早期段对准 exp**（生焓伴随项开、固相 cp/k 搬 OF、
   α_s 改 derived、入流 0.010 m/s、 Ea 搬 OF），并在 **633–879 K 六档同时评分**。

## 文件

- 腿（配置）：`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml`
  （Sutherland 版；`configs/my_case.yaml` 是同树恒黏度对照的 gitignored 副本）
- 读数脚本：`scripts/experiments/ax_sutherland_t736_ab.py`（A/B 表 + 发散判据 + 出口列自证）
- 配置对照脚本：`scripts/experiments/ax_config_param_diff.py`（两份 yaml 的逐键 parity 表）
- 核内探针：`scripts/experiments/ax_leg_mu_lu_probe.py`
- 原始输出：`tests/docs/experiments/data/ax_sutherland_T736_ab.txt`、
  `tests/docs/experiments/data/ax_sutherland_T736_probe.txt`、
  `tests/docs/experiments/data/ax_config_parity_park_vs_ofcp.txt`
- 本地日志/采样（不入库）：`runs/axT736_ngs_dh_nb_suth_prod.log`、
  `runs/axT736_ngs_dh_nb_constctl_prod.log`、`runs/ngs_dh_nb_prod.log`、
  `runs/sampling_axT736_ngs_dh_nb{,_suth,_constctl}/`
- 相关专篇：`tests/docs/experiments/ax_ngs_dh_nb_tscan.md`（T 扫描）、
  `ax_T736_darcy_high_rhop.md`（压强台账 + 气账不闭合）、
  `docs/design/ax_nonisothermal_variable_density.md`（ax 恒黏度 vs Sutherland 的历史 A/B）

## 未结项

1. **逐提交二分**树漂移：把 736 K `ngs_dh_nb` 腿在 `d25f4a9e` / `31a02eaf` 两侧各跑一次，
   确认 +27 % 是哪个提交带来的（+26.8 % 是**树级**读数，不是逐提交归因）。
2. **在钉死的提交上重跑三条腿**（当前全是工作区读数，未绑提交）。
3. **Sutherland 腿延长 `endTime`**（≥1200 s）再取终值产率与真实峰值温度（现在两个都截断）。
4. **OF 等价黏度**（`type: mixture` + `dynamic: true`）未跑；该路径在同族夹具里有未定位的 NaN。
5. **`outlet_flux` 的 `cumulative` 列不是质量账**（全族问题）⇒ 要做气相产物收账得先修仪器。
6. **sutherland 分支缺加载期负温保护**：`T**1.5` 在外推冷区 T<0 时会 NaN（结构上本腿不可达，
   但没有守卫）⇒ 建议加一个 `_check_chemistry_T_domain` 式的加载期检查
   （`src/LBM/LBM_ax/_io.py:2720-2772` 是同类守卫的样板）。
7. ax 的 Sutherland 现有覆盖里**没有**多孔/粒子腿（β 耦合）与 advisory 的 rng[0] 路径
   （`tests/axisym/test_ax_porous_advective_guard.py:172` 用的是恒黏度）⇒ 可补。
8. **banner 过期值**：Sutherland 下 `ν_LU=0.166667, τ=1.0000`（`src/LBM/LBM_ax/_info.py:41`）
   与 `src/LBM/common/_ibm.py:216::_visco()` 都还是主机缺省 ⇒ 读日志的人会误判「黏度没生效」。
   本报告用核内探针绕开，但**日志本身该修**。
9. **与 OF 对齐腿的 parity 还差 8 项物理参数**（结果 4 的表）⇒ 要么把 OF 口径搬进 park 腿
   （建议按 #1–#3 → #10 → #5 → #4 → #6 的顺序，每项单独跑一条腿并绑提交），
   要么明确声明「park 腿不追 OF 温度绝对值」；两者都不做的话，OF 的峰值不能当验收标准。
10. **（ 16:00 新增）OF 参考数据换代后的三件事待办**：
   - 仓库里还有别的脚本并列 of3d/ofax（`ax_tscan_u01_analyze.py`、`compare_park_macro_tga_scan.py`、
     `compare_ax_T736_lbm_of_experiment.py`、`plot_ofaligned_736_peak_temperature.py`）⇒
     要么标「of3d 旧」，要么把 of3d 行从表里撤掉（README 明令不得同表）。
   - `scripts/cases/import_park_macro_tga_benchmark.py --check` 本机跑不了（需要仓根
     `park_macroTGA_benchmark/` 源目录，不在库里）⇒ 数据集自检目前**无本地读数**。
   - 新 ofax 的 `m0 = 4.451175e-05 kg` 口径：anchors.csv 里 ofax 的 m0_kg **未乘 120**
     （旧的楔形量换算），绝对质量账要重算。
