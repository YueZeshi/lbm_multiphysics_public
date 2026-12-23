# 2D 经典算例对标集：圆柱/顶盖驱动/扩散/多孔/热解（； 勘误复测）

**运行脚本**：`scripts/experiments/2d_cases_benchmark.py`（分用例独立运行，
全部走 `LBM2DSolver` 公开入口，LU/dx=dt=1 除非另注）

> ⚠️ 更新范围：①Ghia 参考表勘误（旧表打乱损坏，见 §3）；
> ②腔体/圆柱在 NEE 壁面修复后代码上重测（修复内容见
> `2d_nee_wall_root_cause.md`）；③达西/扩散/热解在
> guo_shift 默认下复测。

| 算例 | 对标量 | 结果 | 判定 |
|---|---|---|---|
| 扩散（高斯斑） | D 实测/设定 | 1.051（D=0.01，48²，1500 步） | ✅ |
| 多孔 Darcy 渗流 | 线性响应 + Darcy 极限 | 阻力 ∝ dc 严格线性；纯 Darcy 偏离 **0.854/0.903/0.930**（ 源项默认翻转后重测，此前 0.67→0.84） | ✅（Brinkman 粘性偏移已量化） |
| 顶盖驱动腔 Re=100 | 竖直中线 u(y) vs 权威 Ghia 表 | **max\|Δu\|=0.041、mean=0.014**；u_min −0.201 vs −0.21090（4.7%）——修复后代码 + 勘误表（旧 5.4% 为损坏表 + 泄漏代码读数，作废） | ✅ |
| 圆柱绕流 Re=100 | Strouhal 数 | **St = 0.1583**（修复后代码 + 48k 长采样，；文献 0.164-0.166，−4.2%；旧 0.150/−9% 作废）；3×St 谐波清晰，声学模不再掩盖 | ✅ |
| 热解（lumped 反应冒烟） | 100 步有限性 + Wood 衰减方向 | finite=True，反应启动 | ✅ 冒烟级 |

## 1. 扩散（等温无流，解析：σ²(t) = σ0² + 4D·t*）

48² 周期域，高斯斑 σ0=3，`set_fluid_thermal_diff(0.01)`。直接追踪
σx²+σy²（和方差）对 t 线性拟合，斜率 = 4D：

- 实测 D = 0.01051，比值 **1.051**（残差 5% 来自边界擦碰与 f32；
  σ² 增长逐点检查严格线性，R²≈1）。
- 注：初值必须在 `init_kernel()` **之前**写入 TF.S——`_init_fluid_scalar_g`
  从当时的 S 播种 g_comp，晚写会在首个宏观恢复被抹掉（本次踩坑记录）。

## 2. 多孔 Darcy 渗流

> ⚠️ ** 同日重测**：本算例用**体积力驱动**，因此受 2D 源项权重默认
> 翻转（`guo_full_force` 默认 True，见
> `2d_force_momentum_gold.md`）影响。下表为新默认下的数值。

全域多孔通道（solid=s=0.5，`set_poro_Darcy(s, dc)`），体积力驱动：
稳态动量平衡 g = ε·ν·(dc·s)·u（ε=1−s）。

- 响应严格线性：1/u 对 dc 直线（**dc=1→u=6.878e-3**， 在
  guo_shift 默认 + NEE 壁面修复后代码下复测，比值 0.8598；
  全权重读数 6.833e-3/比值 0.8541）。
- 纯 Darcy 公式的偏离：比值 **0.8541（dc=1,H=24）→ 0.9034（dc=2）→
  0.9301（H=49）**（ 全权重读数；残余为 Brinkman 型粘性贡献，
  量级 ∝ H⁻²，属模型内行为而非缺陷）。

## 3. 顶盖驱动腔（Re=100，Ghia et al. 1982）

101² 方腔，U=0.1，ν=0.101（Re=100），10⁵ 步（≈100 个对流时间，
后半程 u 绝对变化 <1e-3 确认稳态）。

> ⚠️ ** 勘误（参考表 + 求解器双向）**：
> ① 原脚本内嵌的 Ghia 表是**打乱损坏版**（中点 u 写成 0，真值 −0.20581；
>   多行 y/u 错位），据它算出的逐点 max|Δu| 无效；测试文件里两张装饰表同样
>   与原文任何 Re 列不匹配（断言未使用，仅误导）。两处已替换为权威转录
>   （原文 Table I/II；gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219
>   与 .../caa6c6737d36a9140fbcf2ea59c78b3c）。
> ② 原测量在带 NEE 壁面质量泄漏的代码上完成（见
>   `2d_nee_wall_root_cause.md`）。下表为**修复后代码 + 权威表**。

- **修复后（）**：竖直中线 17 点权威表对比
  **max|Δu| = 0.041、mean|Δu| = 0.014**（粗网格容差 <0.05 ✅）；
  u_min = −0.201 @ y≈0.45 vs Ghia −0.21090（4.7%）。
  本轮旧数字作废：旧「u_min −0.199 vs −0.2104，偏差 5.4%」的参考值应为
  −0.21090@0.4531（−0.2104 为笔误），且为带泄漏代码的读数。
- 首轮对比失败原因留档：①域长按 n LU 计，Re 换算须用 L=n·dx（首版误当
  1 → 实际 Re=10⁴）；②Ghia 表的 u 在半高为**负**（−0.206），非 0——
  返流速度约为顶盖速度的 2 倍是本基准的著名特征。

## 4. 圆柱绕流（Re=100）：涡脱建立，St=0.158（修复后长采样定案）

第一版（180×90，阻塞比 20%）：主峰被跨向声学模 f≈c/(2W) 掩蔽
（频谱 5 峰诊断在案），无法测量——教训：圆柱基准必须低阻塞。

> ⚠️ ** 重测**（NEE 壁面/角落修复后代码，见
> `2d_nee_wall_root_cause.md`）：唯一相关改动是出口缝合角点
> 不再被每步 feq 全量重置（入口角点两种处理逐位等价）。短采样（16k）
> 读数不稳（0.1167，涡脱峰弱于声学模）；**48k 长采样定案**：

- **St = 0.1583**（dev 10k + 采样 48k，400×200，D=20，U=0.1，ν=0.02，
  阻塞比 10%）vs 文献 0.164-0.166 → **−4.2%**（旧读数 0.150/−9% 作废：
  带泄漏代码 + 采样不足）。
- 频谱形态质变：涡脱峰 |A|=3.33 绝对主导（前 5 峰：0.158/0.154/0.163/
  0.471/0.146），3×St 谐波清晰（干净涡脱标志），跨向声学模不再入前 5。
- 精确化余量：亚 bin 插值 + 阻塞比 10% 正向修正（文献有公式）可进一步
  收敛；脚本 `case_cylinder(nx=400, ny=200, D=20, steps=58000,
  t_dev=10000)` 就绪（~45 min）。

## 5. 热解：冒烟级 + 既有验证索引

lumped 反应（Wood→Char，5×5 网格）100 步：有限性通过、反应启动方向
正确。热解的定量验证已由既有工作覆盖，见：

- `tests/docs/experiments/park_v6_calibration_report.md`（Park 2010 参数校准 V6）
- `tests/docs/experiments/pyrolysis_thick_particle_2d_ax_3d.md`
  （厚颗粒热解 2D/ax/3D 对标：conv 2.11%/T_c 629K 量级）
- `examples/benchmark/05_pyrolysis/` 与 `06_park2010/` 配置算例

## 复现

```bash
.venv/Scripts/python.exe scripts/experiments/2d_cases_benchmark.py diffusion
.venv/Scripts/python.exe scripts/experiments/2d_cases_benchmark.py darcy
.venv/Scripts/python.exe scripts/experiments/2d_cases_benchmark.py cavity    # ~30 min
.venv/Scripts/python.exe scripts/experiments/2d_cases_benchmark.py cylinder  # ~20 min（定案读数用 58000 步 ~45 min）
.venv/Scripts/python.exe scripts/experiments/2d_cases_benchmark.py pyrolysis
```
