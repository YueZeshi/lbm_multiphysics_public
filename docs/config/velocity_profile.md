# velocityProfile — 非均匀入口边界完整指南

## 📖 一句话总结

`velocityProfile` 允许你在入口边界上定义**任意速度分布形状**，无需几何打孔。支持参数化谱形和离散数组两种模式，自动适配 LBM2D/LBM3D/LBM_ax 三种求解器。

---

## 🎯 核心机制

```yaml
# 公式：v_bc(cell) = m(cell) × velocity
# 其中 m(cell) 是 multiplier 场（根据 spec 实时计算）
boundaryCondition.<face>.flow:
  type: inlet
  velocity: [0.094, 0.0, 0.0]      # SI 单位 → 自动转 lattice units
  velocityProfile: parabolic        # ← 这个键决定速度剖面形状
```

### 关键特性

- ✅ **质量通量归一化**：`parabolic` 默认保证 bulk 速度 = 声明速度
- ✅ **跨维度通用**：channel 形式（笛卡尔面）+ pipe 形式（轴对称半径）
- ✅ **零内核改动**：复用求解器已有的 `v_bc_profile[face]` 场
- ✅ **每步守卫存活**：2D 每步 `update_bc_kernel` 确保 profile 不被抹平

---

## 🧩 支持的 Profile 类型

### 1️⃣ 内置函数式（参数化生成）

```yaml
# ⭐ Parabolic (抛物线泊肃叶) - 最常用
velocityProfile: parabolic

# Uniform / Plug (平头分布) - 等于没有 profile
velocityProfile: uniform    # 或者 plug
velocityProfile: 0.5        # 或者数字（字面乘子 0.5×声明速度）
```

**channel 形式**（LBM2D/3D 笛卡尔面）：
- 坐标：节点网格 `t = j/(n-1)`，零点在墙节点
- 公式：`6t(1-t)`，均值归一化
- 适用：平行板、矩形通道入口

**pipe 形式**（LBM_ax 圆管）：
- 坐标：格心网格 `t = (i+0.5)/n = r_i/R`
- 公式：`1-t²`，环权重归一化
- 适用：圆管射流、轴向入口

### 2️⃣ Window 窗口型（缝口/喷口）

```yaml
velocityProfile:
  type: window              # 必须指定 type
  center: 0.5               # 中心位置 (0~1)，默认 0.5
  width: 0.1333             # 相对宽度 (0~1)，必填
  edge: 0.0                 # 边缘平滑度 (0=硬边，1=余弦平滑)
```

**典型用例**：
- 2mm 缝口 / 15mm 通道 = `width: 0.1333`
- 硬边喷射 = `edge: 0.0`
- 逐渐过渡 = `edge: 0.02`

### 3️⃣ 离散数组（完全自定义）

```yaml
# 一维列表 → 广播到所有切向轴
velocityProfile: [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]

# 二维嵌套列表 → 完整控制每个单元格
velocityProfile: [[0.0, 1.0], [1.0, 0.0]]

# 数值标量 → 全场常乘子
velocityProfile: 0.8        # 0.8×声明速度
```

---

## 🏭 完整配置模板

### Template 1: LBM2D 缝口射流

```yaml
# =============================================================================
# jet_2d_slot_inlet.yaml — 2D 缝口射流入口模板
# =============================================================================

basic:
  units: si
  dimension: 2
  arch: cpu

spaceControl:
  geometry: [0.120, 0.015]   # Lx=120mm, Ly=15mm 通道
  DX: 5e-4                   # 0.5mm 分辨率 → ny=30

timeControl:
  startTime: 0
  endTime: 15.0
  DT: 5e-4

flowProperties:
  eos: incompressible
  viscosity: {type: constant, value: 1.5e-5}   # ν = 15 cSt

initialCondition:
  flow:
    rho: 1.0
    velocity: [0.0, 0.0, 0.0]

boundaryCondition:
  left:  # 入口：顶帽窗型 = 缝口
    flow:
      type: inlet
      velocity: [0.094, 0.0, 0.0]      # u_slot = 0.094 m/s
      velocityProfile:
        type: window
        center: 0.5                      # 通道中面
        width: 0.1333                    # 2mm / 15mm = 0.1333
        edge: 0.0                        # 硬边喷射
      rho: 1.0
    thermalFluid: {type: none}
    thermalSolid: {type: none}
    chemical: {type: none}
  
  right:  # 出口
    flow: {type: outlet, rho: 1.0}
    thermalFluid: {type: none}
    thermalSolid: {type: none}
    chemical: {type: none}
  
  down/up:  # 上下壁面
    flow: {type: wall}
    thermalFluid: {type: none}
    thermalSolid: {type: none}
    chemical: {type: none}

outputControl:
  vtk: {interval: 1.0, path: runs/vtk_jet, clear: true}
  snapshot: {interval: 10.0, path: runs/snapshot}
  log: {interval: 1000}
```

### Template 2: LBM_ax 圆管射流

```yaml
# =============================================================================
# jet_ax_circular_pipe.yaml — 轴对称圆管入口模板
# =============================================================================

basic:
  units: si
  dimension: 2            # ax = axisymmetric 2D
  axisym: true
  arch: cpu

spaceControl:
  geometry: [0.015, 0.150]  # R=15mm, L=150mm
  DX: 5e-4                  # 30 格半径

timeControl:
  startTime: 0
  endTime: 15.0
  DT: 5e-4

flowProperties:
  eos: incompressible
  viscosity: {type: constant, value: 1.5e-5}

initialCondition:
  flow: {rho: 1.0, velocity: [0.0, 0.0]}

boundaryCondition:
  down:  # z=0 入口（ax 只有 down/up 有 profile）
    flow:
      type: inlet
      velocity: [0.0, 0.094]       # v_z = 0.094 m/s
      velocityProfile: parabolic   # ← 使用 pipe 形式的抛物线
      rho: 1.0
    thermalFluid: {type: none}
    thermalSolid: {type: none}
    chemical: {type: none}
  
  up:  # z=L 出口
    flow: {type: outlet, rho: 1.0}
    thermalFluid: {type: none}
    thermalSolid: {type: none}
    chemical: {type: none}
  
  radial:  # r=R 壁面
    flow: {type: wall}
    thermalFluid: {type: none}
    thermalSolid: {type: none}
    chemical: {type: none}

outputControl:
  vtk: {interval: 1.0, path: runs/vtk_ax_jet, clear: true}
  log: {interval: 1000}
```

### Template 3: LBM3D 矩形槽道

```yaml
# =============================================================================
# jet_3d_rectangular_slot.yaml — 3D 矩形槽道入口模板
# =============================================================================

basic:
  units: si
  dimension: 3
  arch: cpu

spaceControl:
  geometry: [0.120, 0.015, 0.015]  # Lx×Ly×Lz = 120×15×15 mm
  DX: 5e-4

timeControl:
  startTime: 0
  endTime: 15.0
  DT: 5e-4

flowProperties:
  eos: incompressible
  viscosity: {type: constant, value: 1.5e-5}

initialCondition:
  flow:
    rho: 1.0
    velocity: [0.0, 0.0, 0.0]

boundaryCondition:
  x_min:  # 入口（注意：3D face 名是 x_min/x_max/y_min/y_max/z_min/z_max）
    flow:
      type: inlet
      velocity: [0.094, 0.0, 0.0]
      velocityProfile:
        type: window
        center: 0.5           # y 方向中心
        width: 0.1333         # Ly 方向的相对宽度
        edge: 0.0
      rho: 1.0
    thermalFluid: {type: none}
    thermalSolid: {type: none}
    chemical: {type: none}
  
  x_max:  # 出口
    flow: {type: outlet, rho: 1.0}
    thermalFluid: {type: none}
    thermalSolid: {type: none}
    chemical: {type: none}
  
  y_min/y_max/z_min/z_max:  # 四周边界
    flow: {type: wall}
    thermalFluid: {type: none}
    thermalSolid: {type: none}
    chemical: {type: none}

outputControl:
  vtk: {interval: 1.0, path: runs/vtk_3d_jet, clear: true}
  log: {interval: 1000}
```

---

## 🔍 物理尺度换算速查表

| 物理量 | SI 单位 | Lattice 转换 | 备注 |
|--------|---------|--------------|------|
| 速度 | `u_si [m/s]` | `u_lu = u_si × DT/DX` | 例：0.094 m/s @ DX=DT=5e-4 → 0.094 lu |
| 粘度 | `ν [m²/s]` | `ν_lu = ν × DT/DX²` | 例：1.5e-5 @ DX=DT=5e-4 → 0.03 lu |
| Re 数 | `Re = u·D/ν` | `Re = u_lu·D_lu/ν_lu` | **无量纲不变量** |
| Ma 数 | `Ma = u/c` | `Ma_lu ≈ Ma_phys × (c_phys/c_s,lat)` | 人工可压误差 O(Ma²) |

**设计原则**：固定 `Re`（通过 `nu_lu`），调整 `DT/DX` 满足稳定性。

---

## ⚠️ 常见陷阱与解决方案

### ❌ 陷阱 1：忘记声明 units

```yaml
# 错误写法（会被读成格子单位！）
velocity: [0.094, 0.0, 0.0]
DX: 5e-4
DT: 5e-4
# → 实际速度 = 0.094 LU = 0.094 × DX/DT = 0.094 m/s ✓（巧合正确）
```

```yaml
# 正确写法（推荐）
basic:
  units: si                       # ← 显式声明 SI
flowProperties:
  viscosity: {value: 1.5e-5}      # ν = 15 cSt
initialCondition:
  flow:
    velocity: [0.094, 0.0, 0.0]   # ← SI 单位自动转 LU
```

### ❌ 陷阱 2：parabolic 对太少网格

```yaml
# n=2 时报错："at least 3 tangential cells needed"
# 原因是两端都是墙节点，中间没流格
```

**解决**：增加网格分辨率或改用 `uniform` 分布。

### ❌ 陷阱 3：window 宽度 > 通道尺寸

```yaml
width: 1.5        # 无效值！必须是 (0,1]
```

**解决**：`width` 是相对分数，最大值 1.0。

### ❌ 陷阱 4：轴对称用 channel 形式

```yaml
axisym: true
velocityProfile:
  type: window
  # 默认 kind="channel" → 错误的锚点语义！
```

**解决**：`kind` 由 loader 自动检测，但文档中要区分：
- **LBM2D/3D**: channel（节点锚定）
- **LBM_ax**: pipe（格心安定）

---

## 🧪 调试技巧

### 验证入口是否正确安装

```bash
# 运行 100 步后检查 v_bc_profile 场
python -c "
from LBM.config._case_factory import build_case
from LBM.app import run_case

cfg = build_case(dim=2, nx=240, ny=30, dx=5e-4, dt=5e-4, 
                 temperature=False, chemistry=False)
cfg['boundaryCondition']['left']['flow']['velocityProfile'] = {
    'type': 'window', 'center': 0.5, 'width': 0.1333, 'edge': 0.0
}

lb = run_case(cfg, steps=10)
import numpy as np
prof = lb.v_bc_profile[0].to_numpy[0, :, 0, 0]  # x 方向入口
print(f'mean={prof.mean:.4f}, max={prof.max:.4f}')
assert abs(prof.mean - 0.094) < 1e-3, 'Profile not installed!'
"
```

### 可视化入口分布

```python
import matplotlib.pyplot as plt

prof = lb.v_bc_profile[0].to_numpy[0, :, 0, 0]
y = np.arange(len(prof)) * cfg['DX']

plt.figure(figsize=(8, 3))
plt.plot(y*1000, prof, 'b-', linewidth=2)
plt.xlabel('y [mm]')
plt.ylabel('u_y [LU]')
plt.title('入口速度分布（2mm 缝口）')
plt.grid(True)
plt.savefig('inlet_profile.png')
```

---

## 📚 参考文献与实现细节

- **实现模块**: `src/LBM/config/_velocity_profile.py`
- **测试套件**: `tests/misc/test_velocity_profile.py` + `tests/flow/test_velocity_profile_inlet.py`
- **设计报告**: `docs/design/velocity_profile_spec.md`（待创建）
- **AGENTS 引用**: 见 CONTRIBUTING.md `velocityProfile：非均匀 / 射流型入流` 节

---

## 🆘 获取帮助

```bash
# 查看所有可用选项
lbm --help

# 验证配置语法
lbm -c your_config.yaml --check-config

# 发射 YAML 格式（清理 JSON 生成的配置）
lbm -c case.json --emit-yaml case_clean.yaml
```

---

**版本历史**：
- v: 初始实现（参数化 + 离散化，三求解器支持）
- v: 文档完善（机器可读版）
