# benchmarks/vv2d — 2D 求解器论文级 V&V 套件

为论文「求解器合理性」章节设计的五个经典算例：两个**代码验证**（对解析解）、
三个**标准基准对照**（对权威数值/文献数据）。每个算例产出
`metrics/<case>.json`（指标）与 `figs/<case>.png`（dpi=200 出版级图），
全套跑完自动汇总 `RESULTS.md`。

## 算例与判据

| # | 算例 | 验证对象 | 参考基准 | 判据量 |
|---|---|---|---|---|
| 1 | Poiseuille 通道（周期 x + NEE 壁面 + 体力） | Guo 力注入 + 粘性输运 | 解析抛物线 | R²、u_max 误差 |
| 2 | 顶盖驱动方腔 Re=100（101², 10⁵ 步） | 壁面系 + 定常收敛 | Ghia, Ghia & Shin (1982) JCP 48, Table I | 竖直中线 17 点 max/mean\|Δu\|、u_min |
| 3 | 圆柱绕流 Re=100（400×200, 阻塞比 10%） | 进出口/涡脱物理 | 文献 St = 0.164–0.166 | Strouhal 数（FFT 主峰） |
| 4 | Taylor–Green 涡（周期 64²） | 粘性衰减率 | 解析 E(t)=E₀e^(−4νk²t)（k=2π/L） | 半对数斜率误差 |
| 5 | 高斯斑扩散（周期 48²） | 标量扩散系数 | σ²(t)=σ₀²+4Dt | D 实测/设定比 |

## 运行

```bash
# 全套（~40 min CPU）
.venv/Scripts/python.exe benchmarks/vv2d/run_vv_suite.py
# 单算例
.venv/Scripts/python.exe benchmarks/vv2d/run_vv_suite.py --cases cavity
```

## 当前结果（详见 RESULTS.md）

见 `RESULTS.md`（每次全套运行自动再生）。当前读数（ 口径修正
后）：Poiseuille R²=0.99996、u_max −0.004%（BGK）/ −0.05%（MRT）；顶盖腔
max|Δu|=0.041（u_min 偏差 ~3%）；圆柱 St=0.1583（文献带 −4%）；
Taylor–Green 衰减率误差 −0.05%；扩散 D 比 1.0015。

注意：cylinder 案例固定 f32——涡脱需要舍入噪声播种对称失稳，f64 下
初始场严格对称、58k 步内不起振（探针信号 ~1e-16， 实测）。

## 已知边界（论文引用时须一并说明）

- Poiseuille 面板为 BGK + MRT 双曲线（ MRT-Guo 力注入修复后
  双格式对齐，见 CONTRIBUTING.md §AA 当日条目；金判据回归在
  `tests/flow/test_force_momentum_gold.py`）。
- **Poiseuille 壁面闭合与幅值口径（）**：套件启用
  `set_nee_wall_second_order`（Guo 二阶 fneq 外推；一阶闭合在同工作点留
  −0.86% 均匀下移），u_max 误差取**拟合顶点**（H 奇数时节点最大值天然低
  1/H² = 0.277%，纯采样约定）——二者修正后 BGK −0.004% / MRT −0.05%。
  根因与 A/B：`tests/docs/experiments/2d_vv_residual_root_cause.md`。
- **Diffusion 口径修正（）**：t=0 种子改为与采样同式实测（原
  硬编码 σ0² 把总二阶矩 σx²+σy²=2σ0² 减半，拟合斜率虚高 +5%——旧读数
  1.0511 全部来自该种子 bug；求解器扩散经 Fourier 基模法交叉验证干净，
  1.003）。新读数 1.0015。
- 顶盖腔/圆柱为粗网格标定读数（101²/400×200）；网格收敛性研究见
  `tests/docs/experiments/2d_cases_benchmark.md` 与
  `2d_nee_wall_root_cause.md`。
- 热解/多物理场的真实性对标（OpenFOAM porousGasificationFoam、Park
  实验）见 `tests/docs/experiments/2d_macro_tga_of_benchmark.md`
  与 `of_macro_tga_benchmark.md`（ax 格式）——注意 2D 平面圆柱
  对球是跨几何对照，定量验证以 ax/3D 为准。
