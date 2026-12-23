# ax Park 25.4 mm 木球 —— 冻结的六温度基准族（）

> **状态**：六腿运行中（13:02 起，633 K 预计约 15:45 收尾）。§3 起由
> `scripts/experiments/plot_ax_baseline_u01_tscan.py --write` 与
> `scripts/experiments/ax_baseline_u01_runner.py` 的日志生成后回填。
> 本文件是"后续迭代必须对照的基准"的说明书，不是结论稿。

## 1 这一族是什么，不是什么

**是**：把截至 已确认的"参数与账本修正"全部落地后，六温度（633/688/736/783/831/879 K）
的一次冻结计算，用来做后续格式/模型改动的对照基准（`benchmarks/park3_ax/baseline_u01/`）。

**不是**：不是"与实验吻合最好的一族"，也不是网格无关解。已知的两个天花板写在 §5。

## 2 相对 `corr_u01` 的改动（三条）

| 项 | 旧（`corr_u01`） | 新（`baseline_u01`） | 依据 |
|---|---|---|---|
| 气相黏度 | `basis: kinematic`（As 当 ν 用，实际是 OF 的 μ） | **`basis: dynamic`**（ν = μ·R·T/P0） | OF `transport sutherland` 的 As 是动力 μ；旧口径在 736/879 K 把 ν 低估 2.16/2.58×（`books.md` §2） |
| 物种扩散 | 常数 `D = 1e-5`（H2O 1.15e-4） | **`D = ν_OF(T)`**（Sc ≡ 1 的等温近似） | OF `YEqn.H` 是 `-laplacian(muEff, Yi)` ⇒ ρD = μ ⇒ Sc = 1；879 K 的 D = 1.0689e-4，旧值慢 10.7× |
| 表面发射率 | 拟合值 `0.54` | **`0.2366`** = `1 − exp(−a_s·λ)` | OF 用 P1 (`borderAs 180 1/m`, `borderL 1.5e-3 m`)；等效表面吸收率 0.2366。854 行的拟合 ε 是在错误账本上反解的，不再使用 |
| 气相热容账 | `capacityDensity: physical` + `fluidCapacityVolumetric: true` | 同（继承） | 多孔区气相容量按 `cp·ρ_g·(1−solid)`；旧"整格当气体"高估 1/ε = 2.5× |
| 固相/气相导热 | `derived` | 同（继承） | Prandtl 臂物理等价但单步 ~100× 慢，见 `docs/audit/ax_reaudit/thermal_prandtl_cost.md` |

继承的其余口径：Park M3 三反应（A/Ea/计量/ΔH 与 OF `solidReactions` 逐字一致）、固相 bulk
`k = 0.2046 / 0.0936 W/(m·K)` 与 `cp = 1800 / 1054 J/(kg·K)`（= OF 的 `K(1−ε)` 与 `Cp`，配
`rhos_ref = 630` 得 α = 1.804e-7 与 OF 逐位相同）、`darcy 6e10`（走 darcy-high 的 expint 车道）、
入口 0.010 m/s（OF `U` 的 `fixedValue (0 0 0.01)`）、NASA-7 质量基 cp、DX 1e-3、DT 2.5e-3。

## 3 六档读数

<!--RESULTS-->

## 4 与实验 / OF 的对照

<!--ANCHOR-COMPARISON-->

## 5 已知天花板（引用读数前必读）

1. **压力载体装不下产气体积**：`p_abs = P0 + k(ρ̂−1)`，`k = ρ_ref(dx/dt)²/3 = 0.0207 Pa/ρ̂ @DT 2.5e-3`，
   要装 OF 量级的 140 Pa 需 `Δρ̂ ≈ 6.8e3`，而弱可压预算 `Δρ̂ ~ 1e-2`；可表达边界
   `D_c ≲ 1.1e7 m⁻² @DX 1e-3`，本族用 6e10（超 6000×）。因此**本族的压力场不是物理压力**，
   `p2p` 读数一律不可引用（`docs/audit/ax_reaudit/lowmach_pressure_formats.md`）。
2. **分辨率未收敛**：879 K 的已有阶梯是 base(1e-3/2.5e-3) te50 106.2 s、coarse(1.5e-3/5.625e-3)
   119.2 s（+12.2 %），dt 单值 +5.9 %。所以本族的 te50 有 ~10 % 量级的离散误差；**与其他族比较时
   必须同 DX/DT**。
3. 3D/2D 不适用：本族只对 ax + AB + BGK 成立。

## 6 复现

```bash
.venv/Scripts/python.exe scripts/experiments/ax_baseline_u01_leg_maker.py --check   # 6/6 OK 幂等
.venv/Scripts/python.exe scripts/experiments/ax_baseline_u01_runner.py              # 六腿串行/并行
.venv/Scripts/python.exe scripts/experiments/plot_ax_baseline_u01_tscan.py --write # 出图 + 读数
```

日志 `runs/baseline_u01/T<K>.log`，采样 `runs/sampling_ax_T<K>_baseline_u01/`。
