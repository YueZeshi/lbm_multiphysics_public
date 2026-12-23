# 配置参考

LBM 使用 YAML 配置文件驱动仿真。以下各节对应配置文件的顶层键。

## 快速导航

| 配置节 | 文档 | 说明 |
|--------|------|------|
| `basic` | [`basic.md`](basic.md) | 维度、架构、流模式、求解器类型 |
| `module` | [`basic.md`](basic.md) | 温度、化学、多孔介质、辐射开关 |
| `flowProperties` | [`flow.md`](flow.md) | EOS、黏度模型 |
| `thermalPropertiesFluid` | [`thermal.md`](thermal.md) | 流体热扩散率、导热系数、比热容 |
| `thermalPropertiesSolid` | [`thermal.md`](thermal.md) | 固体热物性 |
| `radiationProperties` | [`thermal.md`](thermal.md) | 辐射参数 |
| `chemicalProperties` | [`chemical.md`](chemical.md) | 物种定义、反应、热力学数据 |
| `geometry` | [`geometry.md`](geometry.md) | 几何区域（多孔介质、初始条件区域） |
| `boundaryCondition` | [`bc.md`](bc.md) | 流场/温度/化学边界条件 |
| `spaceControl` | [`basic.md`](basic.md) | 网格尺寸、几何 |
| `timeControl` | [`basic.md`](basic.md) | 时间步长、起止时间 |
| `initialCondition` | [`ic.md`](ic.md) | 初始场设置 |
| `outputControl` | [`output.md`](output.md) | VTK/日志/快照/检查点输出 |
| `debugSetting` | [`output.md`](output.md) | NaN 检测调试 |

## 最小配置模板

参见 [`minimal.md`](minimal.md) —— 一个完整可运行的 2D 热解仿真模板。

---
