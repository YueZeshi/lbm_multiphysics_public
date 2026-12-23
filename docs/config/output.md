# 13. outputControl — 配置参考

> 本文档自动提取自 [`CONFIG.md`](../CONFIG.md)。

## 13. outputControl —— 输出控制

```yaml
outputControl:
  vtk:
    interval: 10              # VTK 输出间隔 (s)
    path: vtk                 # 输出文件夹相对路径
    LOD: 1                    # 细节层次（1=完整）
    clear: true               # 启动时清空历史输出
  log:
    interval: 1               # 日志输出间隔 (s)
    LOD: 1                    # 日志细节层次
  snapshot:
    interval: 100             # 快照保存间隔 (s)
    path: snapshot            # 快照文件夹路径
```

### vtk

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `interval` | float | 100 | VTK 输出间隔 (s)。实际步数 = interval / DT |
| `path` | str | "output" | 输出文件夹 |
| `LOD` | int | 1 | 输出细节层次（目前仅支持 1） |
| `clear` | bool | false | 是否在启动时清空历史输出 |

输出文件格式：`{name}_{步数}.vts` + `{name}.pvd`（ParaView 集合文件）

### log

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `interval` | float | 1 | 日志输出间隔 (s) |
| `LOD` | int | 1 | 日志细节层次 |

日志信息包括：执行时间、累计时间、MLUPS（每秒百万格子更新数）、各物理量最值。

### snapshot

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `interval` | float | 100 | 快照保存间隔 (s) |
| `path` | str | "snapshot" | 快照文件夹 |

快照保存完整的物理场状态，可用于断点续算。

---

## 14. debugSetting —— 调试设置（可选）

```yaml
debugSetting:
  interval: 10               # 合法性检查间隔 (s)
```

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `interval` | int | 10 | 合法性检查间隔 (s)。仅在 verbose=2 (debug) 时生效 |

---

