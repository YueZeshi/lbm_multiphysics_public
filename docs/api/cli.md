# CLI 命令

## 命令总览

| 命令 | 说明 |
|------|------|
| `lbm` | 运行仿真 |
| `paraLbm` | 启动 ParaView 可视化 |
| `pvLbm` | 内置 PyVista 浏览器 |
| `pllbm` | CSV 采样曲线绘图 |
| `clrlbm` | 清理缓存/输出文件 |
| `ck2yaml` | Chemkin → Cantera YAML 转换 |
| `cti2yaml` | Cantera CTI → YAML 转换 |
| `json2yaml` | 将 JSON 算例配置转换为便于查看、编辑的 YAML（默认拒绝覆盖） |
| `yaml2json` | 将 YAML 算例投影为 JSON（注释会丢失并报告） |

## 配置格式转换

```bash
json2yaml case.json case.yaml     # 转成便于人工查看和编辑的 YAML
json2yaml case.json case.yaml --force  # 确认后覆盖已有目标
```

`json2yaml` 在独立转换过程中保留源 JSON 不变，并在生成文件中写入来源信息；默认拒绝覆盖已有 YAML，避免误删用户编辑。若希望转换并直接运行，也可使用 `lbm -c case.json --emit-yaml case.yaml`。

```bash
lbm -c case.json --check-config
lbm -c case.json  # JSON -> YAML codec -> solver
```

`-c/--config` 按后缀自动识别 `.yaml`、`.yml` 或 `.json`，无需额外格式参数。JSON 通过规范 codec 转成 YAML 后交给现有校验与求解路径；YAML 继续支持。

```text
lbm -c config.yaml [-v 0|1|2] [--clear] [--solver lbm|slbm] [-k]
```

| 选项 | 说明 |
|------|------|
| `-c, --config` | 配置文件路径，自动按 `.yaml` / `.yml` / `.json` 后缀识别 (默认: `config.yaml`)。JSON 会先经规范 codec 转为 YAML 数据，再进入既有 solver 路径。 |
| `-v, --verbose` | 日志级别: 0=warning, 1=info, 2=debug |
| `--clear` | 遗留清理：扫描项目根目录逐目录询问删除 |
| `--clean` | 删除配置的输出目录（y/N 二次确认，`--yes` 跳过） |
| `--solver, -S` | 求解器: `lbm` (完整 LBM) 或 `slbm` (简化) |
| `--restart` | 从检查点恢复 (`auto`=最新, 或 `.ckpt` 路径) |
| `--check-config, -k` | 仅验证 YAML 配置 (不启动仿真) |
| `--version` | 打印版本并退出 |

## paralbm —— 启动 ParaView

```text
paraLbm [-d <data_folder>]
```

自动在指定文件夹中查找 `.pvd` 文件并用系统 ParaView 打开。
首次使用会提示输入 ParaView 可执行文件路径，保存到 `src/LBM/config.yaml`。

## pvlbm —— PyVista 浏览器

```text
pvLbm [-d <data_folder>]
```

使用内建 PyVista 查看器显示 `.pvd` 结果，无需外部软件。

## pllbm —— CSV 采样曲线绘图

```text
pllbm [-d <dir>] [-s <fields>] [-o <image.png>]
```

交互式 CSV 曲线绘图器。按 `←` `→` 切换文件，`q` 退出。

| 选项 | 说明 |
|------|------|
| `-d, --data` | CSV 文件、文件夹或 glob 模式 |
| `-s, --select` | 逗号分隔的场筛选 (如 `tar_S,wood_S`) |
| `-o, --output` | 保存图片 (非交互模式) |
| `-t, --title` | 图表标题 |

## clrlbm —— 清理生成文件

```text
clrlbm [-d cache|output] [-f]
```

| 选项 | 说明 |
|------|------|
| `-d, --data` | `cache` (pycache) 或 `output` (.vtk/.pvd) |
| `-f, --force` | 跳过确认提示 |

---

> 配置参考 → [`config/`](../config/) \
> API 参考 → [`api/`](./)
