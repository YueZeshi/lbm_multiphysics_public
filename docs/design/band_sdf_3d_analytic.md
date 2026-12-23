# 3D 带沉积的解析 SDF 权重（OI-36 opt-in 提案）

> 状态：提案（未实现）。写于 2026-11-25，读数绑定 `bdbbacaa`。
> 触发项：`OI-36`（审计 §5.116.8/§5.127）；动机读数见审计 §5.127 与本文 §3。
> 一句话：3D 的球面带沉积用掩码 EDT 距离场，把剂量压在最先 1 mm；ax 用的是解析球壳积分。
> 本文给 3D 补同一条解析分支，做成 opt-in（缺省仍是掩码 ⇒ 既有读数逐位不变）。
>
> **状态更新（2026-11-25）**：参考实现 `band_cell_integrals_3d` 与门 `tests/core/test_band_sdf_3d.py`（10 腿，种回 5/4 红）已落地；
> `app.py` 的调用点与 `bandSdfMode` 键**尚未接**（3D 腿在跑，禁改行为分支）。真实帧（`runs/_chord783/ckpt/step_0060000.npz`，t = 150.0686 s）
> 实测：首 0.5 mm 份额 40.21 % → **29.81 %**、1.0–1.5 mm 8.02 % → 21.23 %、1.5–2.5 mm 0 → 6.55 %，总量不变；
> 读数与 `P-a/P-b/P-c` 预注册见审计 §5.134，落地形态见 `docs/design/acceptance_rescoping_2026-11-23.md` §8.12。

## 1 为什么现在做

审计 §5.127 用一个只读探针证明：ax 的 `bandVolumeWeighting=cell` 分支（解析壳积分）相对它自己的掩码
只动 ≤2.2 pp（前三带）+ 6 pp 尾；**跨格式差却集中在 3D 一侧**——`0.0–0.5 mm` 带 3D 40.2 % 对 ax 22.6 %，
`1.0–1.5 mm` 带 3D 8.0 % 对 ax 30.0 %（同一台仪器 `scripts/experiments/format_depth_budget.py`，
`--radius 0.0127 --bin 0.0005 --depth-max 0.004`，t=150.0686 s）。三条独立证据把差别指到 3D 的距离场量化：

1. 3D 走 `sdf_from_mask()`（`src/LBM/GEO/sdf.py:63-77`，EDT 减半格），带内判定是**格心点测试**
   `depth <= band`（`continuous_band_weights`，`src/LBM/GEO/sdf.py:128`）；`bandThickness = 1.5e-3 m`
   在 `dx = 1.0 mm` 上只 1.5 格、`0.80 mm` 上 1.875 格 ⇒ 带宽被量化到整格。
2. ax 的解析分支（`src/LBM/app.py:1703-1736`）走 `band_cell_integrals()`（`src/LBM/GEO/sdf.py:148-203`），
   对每个径向环做 `sub=8` 中点体积分，收敛到解析壳（该函数 docstring 记录过 park3 上 5353 mm³ 对 2695 mm³
   的 31.4 % 漏记）。
3. 3D 的 `TS_radiation_surface` 总吸收功率两格式**逐位相同**（审计 §5.72.2/§5.127：`Σ rad·dx² = 4.795895e-07 m²`），
   所以差别只在**落点**，不在总量。

## 2 现状的三条路径

| 格式 | 距离场 | 带内权重 | 诊断标签 |
|---|---|---|---|
| ax（`bandVolumeWeighting: cell`） | 解析球 `radius = sqrt(A/(4π))`、`z0` = 掩码体积质心 | `band_cell_integrals` 环体积分 | `volume-integral` |
| ax/2D/3D 掩码路径 | `sdf_from_mask`（EDT） | `continuous_band_weights` 格心点测试 | `cell-weighted-centre` / `solid-weighted-centre` |
| 3D（现状唯一路径） | `sdf_from_mask`（EDT） | 同上 | 同上 |

`src/LBM/app.py:1703` 的门是 `if area is not None and float(area) > 0.0 and np.ndim(s) == 2:`，
`np.ndim(s) == 2` 就是「只有 ax 能走解析分支」的原因。

## 3 解析分支一旦打开，3D 会移动多少（本文先算出来）

原型 `_tmp/band3d_proto.py`（一次性，未入库；与 `band_cell_integrals_3d` 同一算法）在**真帧**上算：
`R = 0.0127 m`、球心取 `solid` 体积加权质心、`a_s = 180 1/m`、`band = 1.5e-3 m`、`sub = 8`。

自证：`Σ fill·dx³` 对 `4/3πR³` = `8.579719e-06` 对 `8.580247e-06`（1.0 mm，相对 6.15e-5）、
`8.580283e-06`（0.80 mm，相对 4.24e-6）⇒ 三维积分器本身是精确的。

逐带份额（约定：`depth = R − |x − c|`，只在 `solid > 0 ∧ depth ≥ 0` 的格上归一）：

| 网格 | 帧 | 0.0–0.5 mm | 0.5–1.0 | 1.0–1.5 | 1.5–2.0 |
|---|---|---|---|---|---|
| 1.0 mm | `runs/_chord783/ckpt/step_0060000.npz` 解析预测 | 27.65 % | 35.57 | 27.67 | 8.98 |
| 1.0 mm | 同帧 stored（EDT 掩码） | 45.38 % | 44.81 | 9.82 | 0.00 |
| 0.80 mm | `runs/_fv783dx08c/ckpt/step_0060000.npz` 解析预测 | 28.80 % | 35.53 | 28.67 | 6.99 |
| 0.80 mm | 同帧 stored（EDT 掩码） | 43.86 % | 45.13 | 11.01 | 0.00 |

预测移动量（解析 − 掩码）：1.0 mm `−17.7 / −9.2 / +17.9 / +9.0 pp`；0.80 mm `−15.1 / −9.6 / +17.7 / +7.0 pp`。

**口径警告（必须随读）**：本表的「掩码」列用 `R − |x−c|` 定义深度，而 §5.116 发表的 40.2/39.9/8.0/0.0 用
仪器自己的掩码 EDT 深度；两者首带差约 5 pp。所以 §6 的判据只比**同一台仪器测出的差**，不比两根尺的绝对值。

## 4 提议的接口

### 4.1 新函数（`src/LBM/GEO/sdf.py`）

```python
def band_cell_integrals_3d(shape, dx, radius_m, centre, absorption_coeff,
                           band_thickness, *, sub=8):
    """Per-cell VOLUME INTEGRAL of a_s*exp(-a_s*d) over the analytic band (3D)."""
```

- `shape` = `(nx, ny, nz)`；格 `(i,j,k)` 张成 `[i·dx,(i+1)·dx]³`（立方格体积 `dx³`）；`centre` 是米制 3 元组。
- 返回 `(integral, fill)`：`integral` 是带内吸收权重（只在格内做体积分），`fill` 是格内落在球内的体积份额。
- 包围盒 = 球包围盒各向外扩一格；`sub` 每方向中点细分数，`sub=8` 已给 6e-5 的 `fill` 相对误差。
- **R88 合规**：不做「采样点整份塞给最近格」，每个采样点按体积 `dV = (dx/sub)³` 记帐，`Σ fill·dx³` 自证
  等于 `4/3πR³`（见 §3 自证行与 §6 G1）。
- 成本：包围盒 `(2R/dx+3)³` 格 × `sub³` 采样。1.0 mm 上 25³×512 ≈ 8e6 点、0.80 mm 上 31³×512 ≈ 1.5e7 点，
  numpy 双循环秒级（本轮原型 1.0/0.80 两帧合计 < 20 s）。

### 4.2 配置键（`radiationProperties.bandSdfMode`）

| 键 | 合法值 | 缺省 | 语义 |
|---|---|---|---|
| `bandSdfMode` | `mask` \| `analytic` | `mask` | `mask` = 现行为（EDT 距离场，逐位不变）；`analytic` = 解析球壳积分 |

- 只对 `bandEnergyBook: continuous` + `bandDeposition: band` 生效；其它组合出现该键 ⇒ 响亮报错（R16，点名两条出路）。
- `analytic` 但拿不到 PLIC 校准面积（`_strict_geometry_surface_sv` 返回 `None`）⇒ 响亮报错
  （文案点名 `bandSdfMode: analytic needs a PLIC-calibrated surface area`），**不静默回落**（R16）。
- 3D 的球心用 `solid` 掩码的体积加权质心（球对称 ⇒ 精确，误差 < 0.1 mm，本轮读数 26.500/26.500/150.066 mm）；
  半径优先用 PLIC 面积 `sqrt(A/(4π))`，无面积时才退回 `bandSdfModeRadius`（见下）。
- 可选逃生键 `bandSdfModeRadius` [m]：只与 `analytic` 同用，给「面积不可用但要跑」的情形；缺省 `None`。

### 4.3 改动清单（行号绑 `bdbbacaa`）

| 位置 | 改动 |
|---|---|
| `src/LBM/GEO/sdf.py`（新函数，约 +60 行） | `band_cell_integrals_3d` |
| `src/LBM/app.py:1703` | 门从 `np.ndim(s) == 2` 扩到 `np.ndim(s) in (2, 3)`，3D 走新函数、诊断标签 `volume-integral-3d` |
| `src/LBM/app.py:1967-1968` | `radiationProperties` 允许键元组加 `bandSdfMode`、`bandSdfModeRadius` |
| `src/LBM/app.py:2012-2036` | 解析 `bandSdfMode`（未知值 raise，点名 `mask`/`analytic`；非 continuous 组合 raise） |
| `src/LBM/app.py:2281-2286` | 把 `bandSdfMode=` / `bandSdfModeRadius=` 传进 `_band_sv_continuous` |
| `src/LBM/config/_config_validator.py:557-558` | 键白名单同步（schema 与 R49 的「新键三处登记」） |

## 5 门（有牙，R62）

- **G1 解析积分器自证腿（新门文件 `test_band_sdf_3d`，与 G2–G5 同文件）**：`Σ fill·dx³` 对 `4/3πR³`
  相对误差 < 1e-3（1.0 mm）与 < 1e-4（0.80 mm）；`sub=8` 对 `sub=16` 的 `integral` 逐带差 < 0.5 %；
  `R = 0.0127/dx = 1 mm` 的 `fill` 在全内格上恰为 1.0。
- **G2 `...::test_analytic_matches_the_published_shift`**：在真帧（`runs/_chord783/ckpt/step_0060000.npz`）上
  算预测表，断言 1.0 mm 的解析份额落在 `27.65/35.57/27.67/8.98 %` 的 ±1.0 pp 内，且与 stored 的差
  落在 `−17.7/−9.2/+17.9/+9.0 pp` ±1.5 pp 内（本表是本文写死的前瞻值，改算法就红）。
- **G3 `...::test_total_power_is_invariant`**：解析与掩码两条路的 `Σ sv·V` 与 `gain·A` 相等（相对 1e-9）——
  归一化后总量按构造不变，这条腿防「顺手改了 gain」。
- **G4 `...::test_default_stays_bitwise`**：`bandSdfMode` 缺省时 `TS_radiation_surface` 与 `grep` 前的
  `continuous_band_weights` 输出逐位相同（数组哈希比对），且日志 `weights=cell-weighted-centre`。
- **G5 `...::test_unknown_mode_is_loud`**：`bandSdfMode: sdf` ⇒ `ValueError` 点名 `mask`/`analytic`；
  `bandSdfMode: analytic` 且 `bandEnergyBook: zukEq22` ⇒ raise；无 PLIC 面积且无半径 ⇒ raise。
  三条 raise 各自断言文案关键词（R86 的「翻极性不删腿」）。

G1/G2 自带活性证明（读到的格数、`fill` 分母、真帧路径），空输入 ⇒ `NO TEETH` 非 0 退出。

## 6 预注册（写在任何 `analytic` 腿起跑之前）

观察量：`format_depth_budget.py --radius 0.0127 --bin 0.0005 --depth-max 0.004` 的逐带份额（同一台仪器，
掩码腿与解析腿各一次，取同刻 t = 150 s ± 0.6 s），以及 `TS_surface`/`TS_center`/`X`/50–150 s 升温率。

- **P-a（落点）**：`Δshare(analytic − mask)` 与 §3 预测（`−17.7/−9.2/+17.9/+9.0 pp`）每带差 ≤ 3.0 pp。
  某带 > 6 pp ⇒ 复刻不等价，本文 §3 表作废，必须先解释。
- **P-b（速率杠杆）**：把 mask 腿 `runs/_chord783/T783` 的 50–150 s 升温率当基线，`|Δrate|/rate ≤ 0.5 %`
  ⇒ 沉积几何不是速率杠杆（OI-36 对 `C7-R` 无价）；`≥ 1.5 %` ⇒ 是，且必须给出方向与量级；
  中间 `INCONCLUSIVE`，不许事后加权。
- **P-c（验收面）**：若 P-b 判「是」，则 `C7-R` 的 0.80 mm 追溯 PASS 必须在解析口径下**重新预注册**
  （`C7-R` 当前文本与判决不改写，见 §5.114）。
- 不许做的事：不改 `C7`/`C7-R` 的已注册文本；不用解析腿顶替掩码腿的抽查；不把 `X` 的移动当「修好了」，
  它只是把一个数值缺陷拿掉之后重读。

## 7 成本、风险与退役条件

- 建场期成本：解析积分在加载期跑一次（1.0 mm ≈ 秒级），不做每步积分。
- 逐位安全：缺省 `mask` ⇒ 走原路径；G4 是这条承诺的门。
- 已注册读数（783 K 1.0/0.80/0.66 mm 弦长腿、879 K 1.0 mm 弦长腿、`C7`/`C7-R`/`C7b` 判决）都绑定掩码口径，
  本文不移动它们；解析口径要成为**缺省**必须重跑全部判据腿并重新预注册（不在本文范围）。
- 退役条件：`bandSdfMode: analytic` 成为缺省并且判据腿在新口径下重跑、`C7`/`C7-R` 重新预注册；
  或证明 `|Δshare|` 与 `|Δrate|` 都小于噪声（则 OI-36 以「无价」关闭）。

## 8 复现本文读数

原型脚本是一次性的（`_tmp/band3d_proto.py`，被 `.gitignore` 忽略）；正式读数在 G2 的门里重建，
复现命令写在门文件的 docstring 顶部。算法参数：`R = 0.0127`、`a_s = 180`、`band = 1.5e-3`、`sub = 8`、
球心 = `solid` 体积加权质心，帧 = `runs/_chord783/ckpt/step_0060000.npz`（1.0 mm）与
`runs/_fv783dx08c/ckpt/step_0060000.npz`（0.80 mm）。