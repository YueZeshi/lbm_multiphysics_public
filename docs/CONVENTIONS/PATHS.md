# Path Convention — 项目路径规范指南

> 规则冲突时以仓库根 [`CONTRIBUTING.md`](../../CONTRIBUTING.md) 为准（路径条的权威定义见 R73）。
> Last updated 见 `git log -1 -- docs/CONVENTIONS/PATHS.md` ｜ 维护者：Sylvain (ZeshiYUE)

## 📍 统一规则

本项目**所有活文档、代码和配置**均使用**相对于仓库根 (`./`)** 的路径表示法。
例外只有两类：dated 报告里的机器绝对路径（须同处标注机名/日期），以及被 `.gitignore`
忽略的本地占位文件。

---

## ✅ 正确用法示例

### Markdown 文档链接（推荐）
```markdown
# Configuration Guide
See: [`docs/config/velocity_profile.md`](docs/config/velocity_profile.md)

# Scripts Reference
Usage: [`scripts/templates.py`](scripts/templates.py)

# Source Files
Module: [`src/LBM/config/_velocity_profile.py`](src/LBM/config/_velocity_profile.py)
```

### Python 代码路径（推荐）
```python
from pathlib import Path

ROOT = Path(__file__).resolve.parents[2]  # Project root
CONFIGS_DIR = ROOT / "configs"              # Relative path
```

### YAML 配置路径（推荐）
```yaml
outputControl:
  vtk: {interval: 1.0, path: "./runs/vtk_jet", clear: true}
  snapshot: {interval: 10.0, path: "./runs/snapshot"}
```

### CLI 命令（推荐）
```bash
# 从仓库内任意目录；<case> 一律换成 configs/ 下真实存在的文件名
lbm -c configs/<case>.yaml --check-config
lbm --template jet_ax_circular -o runs/my_pipe.yaml
python scripts/templates.py --template list
```

> **示例文件名必须真实存在**：写进文档前用 `Test-Path configs/<name>.yaml`（Windows）或
> `ls configs/<name>.yaml`（Unix）核对。通用写法用 `configs/<case>.yaml` 这种**占位形态**，
> 不要把某个具体算例文件写进通用说明；占位符也可以写 `configs/my_case.yaml` —— 它被
> `.gitignore` 忽略，**不要**把任何 `configs/my_case.yaml` 当入库用例引用。
> 同理，`examples/` 是代码驱动示例目录，不是 config 用例目录（AGENTS R48）。

---

## ❌ 禁止使用的形式

### 活文档 / 配置里的绝对路径（禁止）
```text
NO: D:\repos\lbm\docs\config\velocity_profile.md
NO: C:/Users/<user>/Documents/lbm/src/LBM/config/
NO: /home/<user>/projects/lbm/scripts/templates.py
```

### dated 报告里的机器绝对路径（允许，但必须标注）
`tests/docs/experiments/`、`docs/audit/` 里针对某台机器、某个 commit 的 dated 报告，为了可复核
可以写机器绝对路径，但必须在同一处标注**机名 / 日期**（如
`host=<机名>, <日期>: D:\...`），并优先给仓根相对路径。没有机名与日期的绝对路径
是不可复核的读数，等于没写。

### 测试夹具里写死本机绝对路径（违规）
测试、夹具、临时脚本里硬编码 `D:\...` / `C:\Users\...` / `/home/...` 会让其他机器与 CI 直接
失败。一律用 `Path(__file__)` 相对定位，或 `tmp_path` / `scripts/workspace_tmp.py::scratch_dir`
（AGENTS R06、R73）。

### Shell 变量引用（谨慎）
```bash
# ⚠️ Avoid in documentation (platform dependent)
export LBMDIR="/path/to/actual/repo"
$LBMDIR/docs/config/velocity_profile.md

# ✅ Better: Always use ./ prefix for clarity
./docs/config/velocity_profile.md
```

---

## 🌐 为什么使用相对路径？

| 场景 | 绝对路径问题 | 相对路径优势 |
|------|--------------|--------------|
| **跨平台** | Windows `D:\` vs Linux `/home/` | 同一套文档通吃所有 OS |
| **团队协作** | 每人本地路径不同，链接全断 | GitHub/GitLab 永远有效 |
| **文档移动** | 整个项目移到其他位置就失效 | 保持内部链接完整 |
| **CI/CD** | 构建环境路径不确定 | Docker 容器内也能跑 |
| **automation 理解** | 需要推理实际物理路径 | 直接理解相对结构 |

---

## 🛠️ 自动化检测工具

### Git Hook：仓库提供 `.githooks/pre-commit`

仓库**提供** [`.githooks/pre-commit`](../../.githooks/pre-commit)：提交前跑语法检查 + 核心快测
（阻塞），ruff 与物理自检只告警不阻塞。它**默认未安装**——当前 `.git/hooks/pre-commit` 不存在，
`git config core.hooksPath` 为空。安装：

```bash
make hooks                              # 推荐：把 core.hooksPath 设为 .githooks
git config core.hooksPath .githooks     # 等价的手工命令
```

安装后用 `git config --get core.hooksPath` 应输出 `.githooks`。

- **不要**手写 `.git/hooks/pre-commit`：它不被 git 跟踪、换机即丢，还会和 `.githooks/pre-commit`
  形成两份真相。
- 现有 hook **不含**绝对路径检查；提交前用 `git diff --cached` 自查改动面，绝对路径按上面三条
  口径判断。

---

## 📝 Migration Guide (如果已有绝对路径)

### Option 1: Manual Fix (Best for small projects)
逐条搜索替换（替换前确认上下文，不要全局盲替）：
- `D:\<旧仓库>\` → `./` 或直接去掉前缀
- `D:/<旧仓库>/` → `./` 或直接去掉前缀
- `/absolute/path/to/lbm/` → `../` 或 `./`（取决于引用处的位置）
- 测试/夹具里的本机绝对路径 → `Path(__file__)` / `tmp_path`

### Option 2: IDE Batch Replace (VS Code example)
1. Open Search/Replace: `Ctrl+Shift+H`
2. Enable regex mode: `.*` button
3. Find: `(?:^|[\\/])[A-Za-z]:[\\/][^\s"']*[\\/]lbm[\\/]`
4. Replace: `./`
5. Preview all matches → 逐条确认 → Replace All

> dated 报告（`tests/docs/experiments/`、`docs/audit/`）**不套用**上面两步：那份绝对路径是
> 某台机器某天的读数，改写它等于篡改证据；只允许在文件头加指路横幅/勘误（AGENTS R72）。

---

## ✨ Best Practices Checklist

When writing documentation:

- [ ] All links are relative: `./docs/file.md` or just `docs/file.md`
- [ ] No hardcoded home directories: `/home/user/...` ❌
- [ ] No Windows drive letters: `C:\Users\...` ❌（dated 报告须标机名/日期）
- [ ] 示例 config 文件名真实存在；占位符只用 `configs/my_case.yaml`（gitignore）
- [ ] Script imports use `__file__` or package structure ✅
- [ ] YAML output paths are relative to run location ✅
- [ ] Examples assume execution from project root ✅
- [ ] 测试/夹具没有本机绝对路径 ✅

**Remember**: If a link works when you `cd` into the project root, it's correct!

---

## 🆘 Quick Fixes

### Issue: Link broken after moving files

**Symptom**: `[404 Not Found](link-to-file.md)`

**Fix**: Check if file actually moved relative to document location:
```markdown
# Before (file at same level):
See: [`README.md`](README.md) ✅

# After moving doc to subfolder:
See: [`README.md`](../../README.md)
```

### Issue: Script path errors

**Symptom**: `ModuleNotFoundError: No module named 'LBM'`

**Fix**: 用仓库唯一安装入口重建环境（不要用 `pip install -e .`）：

```bash
make setup          # = uv sync + 依赖自检，产出的 .venv 与 uv.lock 一致
lbm -c configs/<case>.yaml   # 单算例入口是 CLI 本身，不是 make 目标
```

**禁** `pip install -e .`：它绕过 `uv.lock`，会造出 uv 看不见的包、留下漂移的 venv（AGENTS §2、
R09）。也**不要**手工 export `PYTHONPATH` 去绕——先跑 `make setup`；`make <target>` 已正确解析解释器。

---

**This convention ensures our codebase is portable across platforms and easy for both humans and tools to navigate!**

Last updated 见 `git log -1 -- docs/CONVENTIONS/PATHS.md`

Author: Sylvain (ZeshiYUE)
