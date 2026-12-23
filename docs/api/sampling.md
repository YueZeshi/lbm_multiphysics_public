# 采样系统 (Sampling) API

> 本文档自动提取自 [`API.md`](../API.md)。以下各节对应独立 API 模块。


## 采样系统 (Sampling)

`app.py` 内置了一个灵活的时间序列采样系统，支持在仿真运行期间定期采样物理场数据并写入 CSV 文件。
采样在 YAML 配置的 `sampling` 区块中定义，由 `setup_sampling` 和 `execute_sampling` 驱动。

### 配置格式

```yaml
sampling:
  output_dir: output/sampling   # CSV 输出目录（可选，默认 output/sampling）
  interval: 1                   # 全局默认采样间隔（秒）
  clear: true                   # 启动时清空历史采样数据（可选）
  items:                        # 采样项列表
    - { type: point, field: TF.S, location: [0.05, 0.03], interval: 0.5 }
    - { type: global_integral, field: wood.S, interval: 1.0 }
    - { type: outlet_flux, field: tar.S, interval: 1.0, face: x+ }
    - { type: source_integral, field: wood.S, interval: 1.0 }
```

### 全局字段

| 字段 | 说明 |
|------|------|
| `output_dir` | CSV 文件输出目录，默认为 `output/sampling` |
| `interval` | 所有采样项的默认采样间隔（秒），若项未指定 interval 则使用此值 |
| `clear` | 启动时是否清空 output_dir（断点续算时自动禁用） |
| `items` | 采样项列表 |

### 采样项 (Items)

每个采样项至少包含 `type` 和 `field` 两个字段。

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | 采样类型（见下方） |
| `field` | str | 是 | 场表达式（见下方） |
| `location` | list[2] | 仅 point | 物理坐标 [x, y] (m) |
| `interval` | float | 否 | 采样间隔（秒），覆盖全局默认值 |
| `face` | str | 否 | 取样面：`x-` / `x+` / `y-` / `y+` / `z-` / `z+`（仅 `inlet_flux` / `outlet_flux`）。缺省复刻历史行为：2D/3D 取 x 轴（inlet 低面 `x-`、outlet 高面 `x+`），ax 取轴向 `z-` / `z+` |

#### 采样类型 (type)

| 类型 | 输出字段 | 说明 |
|------|----------|------|
| `point` | `value` | 单点采样，`location: [x, y]` 指定物理坐标 |
| `global_integral` | `integral` | 全场积分（标量场 × 体素体积） |
| `outlet_flux` | `flux`, `cumulative` | `face` 所指定面的通量（缺省 `x+`，即 x=max），含累计量 |
| `inlet_flux` | `flux`, `cumulative` | `face` 所指定面的通量（缺省 `x-`，即 x=0，只计负 vx），含累计量 |
| `source_integral` | `rate (kg/s)`, `cumulative (kg)` | 全场化学反应源项积分，含累计量 |

> **取样面选择**：`face` 让「右进左出」「上下进出」的算例也能采到正确的面通量。轴对称（ax）算例只接受轴向面 `z-` / `z+`——径向是几何而非流动边界。取值不合法一律报错，不会静默忽略：采样器挂错面时结果里看不到任何痕迹。

#### 场表达式 (field)

| 表达式 | 示例 | 说明 |
|--------|------|------|
| 求解器直接属性 | `rho`, `TF.S`, `TS.S` | 通过 `getattr(lb, ...)` 访问 |
| 物种属性 | `wood.S`, `tar.S`, `char.S` | `{物种名}.S` → `lb.species[idx].S` |
| 嵌套属性 | `flow.viscosity` | 通过嵌套 `getattr` 解析 |

> **气相物种特殊处理**：`point` 和 `global_integral` 类型的气相物种值乘以 ρ（得到质量密度 φ = ρ·S），
> 出口/入口通量同理乘以 ρ。固相物种（如 wood.S, char.S）不乘 ρ。

### 输出文件

每个采样项生成独立的 CSV 文件：

```
{output_dir}/{field}_{type}.csv
```

| 采样类型 | CSV 列 |
|----------|--------|
| point / global_integral | `t (s)`, `{field}` |
| outlet_flux / inlet_flux | `t (s)`, `{field}_flux (kg/s)`, `{field}_cumulative (kg)` |
| source_integral | `t (s)`, `{field}_rate (kg/s)`, `{field}_cumulative (kg)` |

### 可视化

```bash
pllbm                                # 自动发现并交互浏览 CSV
pllbm -d output/sampling             # 指定目录
pllbm -s tar_S_outlet_flux,TS_S      # 只显示特定字段
pllbm -o pyrolysis_curves.png        # 保存为图片（非交互）
```

交互模式下按 `←` `→` 箭头切换文件，按 `q` 退出。

---


