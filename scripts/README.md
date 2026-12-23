# scripts/ — 脚本目录导航

按用途分目录；**仓库根下的 `make` 目标只依赖本目录根部的一组运营脚本与门禁脚本**。
脚本一律假定从仓库根目录运行。

## 根目录（运营入口与门禁，Makefile / CI 引用，勿随意移动）

| 脚本 | 用途 |
|---|---|
| `preflight.py` | 大网格运行前的内存/崩溃风险检查（`make preflight`） |
| `run_tests_serialized.py` | 逐模块子进程串行跑测试（全量/slow 道唯一入口） |
| `select_tests.py` | 按改动面选测试道次 |
| `pytest_lanes.py` | 道次表（fast/daily/sweep/all/every）——Makefile、runner、selector 共用的一张表 |
| `validate_physics.py` | 物理自检（报警，不是门禁） |
| `precache.py` | Taichi JIT 离线缓存预热 |
| `check_syntax.py` / `no_future_annotations.py` / `check_doc_links.py` | 常驻门禁（语法 / R17 注解 / R73 路径） |
| `verify_dependency_env.py` | 依赖环境校验 |
| `run_system_tests.py` / `system_test_matrix.py` / `merge_system_test_reports.py` | 系统测试矩阵编排与报告合并 |
| `verify_lbm3d_bc.py` | LBM3D 边界条件 JIT 验证矩阵 |
| `verify_console_backend.py` | LBM Console 后端连通性验证 |
| `detect_arch.py` | 现场探测硬件与 Taichi 后端 |
| `workspace_tmp.py` | Windows 上可用的临时目录工具 |

## 子目录

| 目录 | 内容 |
|---|---|
| `bench/` | 性能基准：三段格式每步墙钟、核函数/主机热点、JIT 成本、位级 A/B 探针 |
| `probe/` | 单机制诊断探针：轴线上/守恒/NaN 的定点测量，`peak_cmp/` 为其配套数据集 |
| `experiments/` | 受控数值实验与 oracle：解析解对照、格式 A/B、标量通量、特征值等 |
| `cases/` | 物理算例研究：运行入口 + 网格收敛 + 事后分析 |
| `theory/` | 方法论推导与数值验证（Chapman-Enskog、离散特征值、力权检验…） |
| `dev/` | 开发期常驻工具：`ti_call_arity_scan.py`（Taichi 调用元数门）、`noncode_lines.py`（注释/docstring 预算仪）、`check_comment_anchors.py`（注释锚点门）、`fuzz_lbm2d.py`、`retired_key_yaml_*.py`（退役键 YAML 手术/复核） |
| `maintenance/` | 仓库维护：`split_legacy_devlog.py`（历史日志按日拆分）、`repo_weight_report.py`、`clean_temp_files.sh` |
| `ci/` | 复杂度门禁（CC ≥ 30 新增即红） |
| `figures/` | 论文/文档图表生成（`make_figures.py`、提示词与分发客户端） |
| `design/` | 设计资产生成：离散速度集 SVG、斜投影搜索 |
| `yaml/` | 分步示例配置 |

## 约定

- 需要仓库内路径时用 `os.path.join(os.path.dirname(...), ...)` 逐层回退，不要写死盘符。
- 新增脚本先定角色：常驻工具 → 根目录 / `dev/` / `maintenance/`；测量仪器 → `bench/` / `probe/` /
  `theory/`；一次性算例与研究 → `cases/` / `experiments/`，并在文件头写清动机与结论去向
  （验收报告放 `tests/docs/experiments/`，日志放 `docs/devlog/<YYYY-MM>/`）。
- 一次性脚本也会被日期化报告引用为证据口径，删除前先确认没有报告引用它（否则报告失去可复现性）。
- 存活脚本数≈650（2026-11-01 清理后）。清理口径：**仓库内任何位置零引用的脚本直接删除**
  （Makefile/CI/tests/AGENTS/活文档/src/configs/其它脚本均不引用）。更激进的「只留常驻工具 + 门禁仪器」
  口径另轮评估，不在本轮范围。
