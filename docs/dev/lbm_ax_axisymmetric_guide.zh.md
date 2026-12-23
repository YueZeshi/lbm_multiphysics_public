# LBM_ax 轴对称 LBM：理论、操作与论文案例复现指南

> 适用实现：`src/LBM/LBM_ax/` 的 `LBM2DAxialSolver`  
> 本文把“可直接使用的工程路径”和“研究级轴对称扩展”分开，避免把不同文献的几何源项混用。

## 1. 模型边界与坐标约定

`LBM_ax` 求解无旋流轴对称问题，计算平面为 `(r,z)`：`i` 是径向索引，`j` 是轴向索引，速度分量 `v[...,0]` 为径向、`v[...,1]` 为轴向。网格采用交错半格半径：

```text
r_i = (i + 1/2) * dx,   i = 0 ... nr-1
nr = int(Lx/dx) + 1
```

因此轴线位于 `r=0.5 dx` 的计算单元中心，而不是一个 `r=0` 节点；解析剖面、积分权重、有效半径必须使用同一约定。流动采用 D2Q9，温度和组分采用 D2Q5；真实三维旋流或非轴对称几何应使用 LBM3D，而不是强行套用 `LBM_ax`。

## 2. 连续方程与几何项

以轴向 `z`、径向 `r` 为例，无旋流轴对称 Navier–Stokes 方程包含圆柱坐标几何项：

```text
∂tρ + ∂z(ρu_z) + ∂r(ρu_r) = -ρu_r/r

在守恒通量写法中，轴向/径向动量方程会出现相应的几何通量项（常写作 `-ρ u_r u_z/r`、`-ρ u_r²/r`）；它们不是脱离方程形式的普适外力。

ν Δ_cyl u_z = ν(∂zz + ∂rr + r⁻¹∂r)u_z
ν Δ_cyl u_r = ν(∂zz + ∂rr + r⁻¹∂r - r⁻²)u_r
```

更稳健的离散思路是对守恒量做 `r` 加权：`Q~=rQ`，把几何散度转为守恒通量，再由轴线对称极限处理 `1/r`。不能把 Halliday、Premnath/Abraham、Reis–Phillips 等文献中的源项直接拼接；必须先固定目标 PDE、分布定义和宏观恢复，再做离散矩匹配。

当前实现使用体积（环带）分布 `G_i=r f_i`：

```text
G_eq = r · f_eq
H_eq = r · g_eq       # 标量/温度
```

流动默认 r-ratio streaming：`G_dst = G_src * r_dst/r_src`，等价于对普通 `f` 做标准笛卡尔迁移，同时保持不可压密度恢复。标量路径有独立的体积加权处理，不能用流动的开关替代。

## 3. 力项、粘度与当前实现的关键修复

当前流动碰撞是显式 BGK/MRT + Guo 力，平衡态速度未偏移，力权重为 `(1-ω/2)`。对强制 Poiseuille 流，严格推导和数值验证给出：

```text
ν_eff = c_s²/(2ω) = τ/6 = ν/2 + 1/12
```

其中标准输入关系 `τ=3ν+1/2` 会导致绝对幅度偏差。默认 `_visc_compensation=True`，使用反解：

```text
τ_collision = 6ν/ρ
```

从而用户设置的 `ν` 是实际有效粘度。MRT 的剪切松弛率在 `set_viscosity`、`set_symmetric_flow_stream`、`set_visc_compensation` 入口同步；不要在 kernel 内写共享 MRT 参数。

### 研究开关（默认不要打开）

### 3.1 实现纪律：先固定守恒形式，再做矩匹配

在代码设计中优先写成统一的加权守恒式：

```text
∂t(rq) + ∂z(r F_z) + ∂r(r F_r) = r R
```

这套形式同时适用于质量、轴向/径向动量、温度和组分，并通过轴线正则极限避免直接计算奇异的 `1/r`、`1/r²`。需要特别区分：标准 Guo 力源项满足 `Σ_i S_i=0`，只能提供动量体力，不能未经修改地承担连续方程中的几何质量项 `-ρu_r/r`。可行路线只有：

1. 使用 `r` 加权分布/守恒变量；
2. 使用质量—动量联合广义源项，并重新做 Chapman–Enskog 与矩匹配；
3. 使用特定模型的修正平衡态或几何项。

这三类方案的分布定义、宏观恢复和系数不能互相拼接。物质导数形式与守恒形式中的“动量几何项”写法也不完全相同，不能把 `-ρu_z u_r/r` 或 `-ρu_r²/r` 脱离方程形式直接当成普适外力。旋流扩展还需加入径向 `-ρu_θ²/r`、切向 `-ρu_r u_θ/r`；角动量 `ℓ=r u_θ` 通常更容易在轴线处正则化。


| API | 用途 | 当前结论 |
|---|---|---|
| `set_symmetric_flow_stream(True)` | G 纯位移实验 | Poiseuille 过阻尼、密度径向失真，不是修复 |
| `set_visc_cyl_correction(True)` | 完整圆柱粘性源 | 网格偏粗时过校正明显，不能用 magic coefficient |
| `set_cyl_boltzmann_source(True)` | 分布级度量源研究 | 研究钩子，尚未作为默认物理模型 |

## 4. 轴线和边界条件

- `face=0` 是轴线，使用 `BC_FLOW.axis`；不要把轴线当普通固壁。离散上径向速度为奇对称，标量和轴向速度为偶对称。
- `face=1` 是外壁，通常使用 `BC_FLOW.wall`；管流壁面采用 bounce-back。
- `face=2/3` 是 `z=0/L`。充分发展 Poiseuille 可使用轴向周期；入口/出口案例使用速度入口/压力出口，并避开出口附近的剖面采样。
- 温度/组分边界通过 `set_TF_BC`、`set_TS_BC`、`set_species_BC` 设置；轴线标量应为对称/零梯度。
- 温度初始化必须在 `init_simulation` 前完成：先填充 `TF_S/TS_S`，否则分布函数会从默认零值初始化，温度会塌缩到下限。

## 5. 推荐操作模板

```python
import taichi as ti
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW

ti.init(arch=ti.cpu, cpu_max_num_threads=1)
s = LBM2DAxialSolver(Lx=R, Ly=Lz, nz=nz, dx=dx, dt=dt)
s.set_viscosity(nu_phys)
s.set_BCs([BC_FLOW.axis, BC_FLOW.wall,
           BC_FLOW.periodic, BC_FLOW.periodic])
s.rho.fill(1.0)
s.ext_f[None] = ti.Vector([0.0, Fz, 0.0])
for _ in range(steps):
    s.step
```

有温度/化学时，必须在 `init_simulation` 前填充 `TF_S/TS_S`。运行后用 `get_max_v`、`get_max_T` 和场导出做收敛检查。

参数建议：`Ma<0.1`，最好 `<0.05`；不要让 `τ` 贴近 0.5；高 Re 优先 MRT、网格加密和更小驱动力。每个新案例至少做三种径向分辨率、两个 `τ` 或驱动强度，并报告质量漂移、轴线 `u_r`、剖面 L2/L∞、`U_max` 和拟合 `ν_eff`。

## 6. 经典基准与复现顺序

按「先纯流动、再耦合」的分层顺序推进，每层先立判据再跑；历史读数查 `docs/devlog/`
与 `tests/docs/experiments/`，本节只给顺序与验收口径。

### 6.1 圆管 Hagen–Poiseuille（P0，解析解可用）

- 门：`tests/axisym/strict/test_guo2009_poiseuille_acceptance.py`、`tests/axisym/strict/test_native_guo2009_poiseuille_convergence.py`
- 设置：轴线（`BC_FLOW.axis`）+ 外壁（bounce-back）+ 轴向周期，驱动力取均匀轴向体力 `Fz`。
- 理论：`u_z(r)=F_z(R²-r²)/(4ν)`。
- 本实现应使用有效半径 `R_eff≈nr+2/3`；默认补偿打开后 `ν_eff` 与目标值误差小于 1%，剖面 L2 小于 `1e-3`。

运行：

```powershell
$env:OMP_NUM_THREADS="1"; $env:TI_CPU_MULTI_THREAD="0"
python -m pytest tests/axisym/strict/test_guo2009_poiseuille_acceptance.py -m slow -q
```

### 6.2 脉动/振荡驱动（动态基准，研究项）

- 连续驱动：轴向压力梯度 `F_z(t)=Re{F̂ exp(iωt)}`，理论解由零阶 Bessel 函数组成；应比较截面速度振幅、相位和周期平均流量，而不仅是瞬时峰值。
- 实现建议：先沿用 AB、轴线/壁面、`G=r f` 和已验证的粘度补偿；把正弦外力作为时间字段逐步更新，禁止同时施加等效压力梯度和体力。
- 验收顺序：先验证 `ω→0` 收敛到 Poiseuille，再扫描 Womersley 数 `α=R√(ω/ν)`，至少使用 3 个时间分辨率和 3 个径向分辨率。该基准尚未并入默认测试套件，待解析 Bessel 解和参数映射独立复核后再实现。

### 6.3 热/化学耦合路径（论文原始参数）

- 用论文原始参数（不做校准）跑通一条可复现路径，并保存完整日志与配置。
- 原始参数、校准参数、网格和物理时间**分开记录**，校准结果不得冒充论文参数。
- 运行前确认温度场在 `init_simulation` 前填充（§4），并遵守大网格预检（`make preflight`）。

### 6.4 轴对称 ↔ 三维等价性对照

- 同一工况在 ax 与 3D 上比 `TS_surface`、转化率、char/tar/gas 产率和质量守恒。
- 已知差异：当前 ax 的固体/流体温度传热架构与 3D 不完全等价，ax 表面温度可能低于炉温；这是传热离散/边界架构问题，不能用化学速率标定掩盖。

## 7. 文献阅读与公式核对

1. Halliday–Hammond–Reis–Germano, *Lattice Boltzmann equation hydrodynamics*, Phys. Rev. E 64, 011208 (2001)：作为 LBE 水动力学、边界和动量恢复背景，而非专门轴对称原始论文。<https://pubmed.ncbi.nlm.nih.gov/11461241/>。
2. Premnath–Abraham, *Lattice Boltzmann model for axisymmetric multiphase flows*，arXiv:physics/0503160：明确的轴对称多相模型入口。<https://arxiv.org/abs/physics/0503160>。
3. Guo、Han、Wang 等，*Theory of the lattice Boltzmann equation: Lattice Boltzmann model for axisymmetric flows*，Phys. Rev. E 79(4), 046708 (2009)，DOI：<https://doi.org/10.1103/PhysRevE.79.046708>，PubMed：<https://pubmed.ncbi.nlm.nih.gov/19518381/>。

引用论文时必须核对坐标方向、分布是否做 `r` 加权、源项是否含 `(1-ω/2)`、轴线位置、壁面位置和宏观恢复。标准 Guo 源项零阶矩为零，不能未经修改地实现 `-ρu_r/r`；若目标方程需要质量源，应重新做广义源项的矩匹配。对 `G=r f` 或 `H=rT`，应按加权离散方程重推，而不是把普通 `f` 的源项原样相加。

## 8. 分层验证与验收清单

建议按三个相互独立的层次定位误差：

1. **无源静止/剪切衰减**：标定 `ν_eff`，隔离碰撞与流送；
2. **圆管 Poiseuille**：验证几何项、轴线和壁面；
3. **热/化学/多相耦合**：在前两层通过后再验证耦合项。

- [ ] 当前分支与任务匹配，工作树无意外修改（AGENTS R01）。
- [ ] Poiseuille：剖面形状、`ν_eff`、有效半径和质量守恒均通过。
- [ ] 至少一个热/化学论文路径按“原始参数”运行并保存日志。
- [ ] 原始参数、校准参数、网格和物理时间分开记录。
- [ ] AA 仅用于内存/周期性研究；壁面精度验证优先 AB。
- [ ] 几何源项先做矩匹配、轴线极限和网格收敛，再进入默认路径。

## 9. 当前代码状态与后续优化边界

当前 ax 实现已包含流动粘度补偿、MRT 松弛同步、标量边界重播种、体积流送和 AA 物种内核修复。当前最值得继续做的研究级优化是以纯位移 `H=rT` 加解析 CE 源项重建热/标量传输，并用制造解验证；现有 pure-shift 开关不能直接视为正确实现，因为实验已显示它会造成表面稀释和温度梯度反转。默认路径保持保守，避免把未经收敛验证的源项合入生产模型。
