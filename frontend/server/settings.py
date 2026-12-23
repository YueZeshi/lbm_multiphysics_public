"""LBM Console — server configuration.

Everything the server needs to locate the solver repo. The frontend is a
*separate* process from the solver: it never imports Taichi into its own
runtime unless explicitly asked (see `services/bridge.py`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# frontend/  ->  repo root
REPO_ROOT = Path(__file__).resolve().parents[2]

# Solver source tree (read-only from the frontend's point of view).
SRC_DIR = REPO_ROOT / "src"
LBM_PACKAGE_DIR = SRC_DIR / "LBM"

# Documentation tree that backs the in-app User Guide.
DOCS_DIR = REPO_ROOT / "docs"

# Where generated cases / run artefacts live. Overridable via env so the
# frontend can be pointed at a scratch disk on a compute node.
_DEFAULT_WORKSPACE = Path(
    os.environ.get("LBM_CONSOLE_WORKSPACE", REPO_ROOT / "frontend" / "workspace")
)
# 多工作区注册表固定存放在默认工作区（切换后仍能找到锚点）。
REGISTRY_FILE = _DEFAULT_WORKSPACE / "workspaces.json"
ENV_WORKSPACE = os.environ.get("LBM_CONSOLE_WORKSPACE")

# 运行时可切换：所有引用方都通过 settings.<NAME> 属性动态读取，
# set_workspace() 原地改写后即刻生效，无需重启。
WORKSPACE_DIR = _DEFAULT_WORKSPACE.resolve()

CASES_DIR = WORKSPACE_DIR / "cases"
RUNS_DIR = WORKSPACE_DIR / "runs"
STL_DIR = WORKSPACE_DIR / "stl"


def set_workspace(path: str | Path) -> Path:
    """Switch the active workspace at runtime (cases/runs/stl pointers)."""
    global WORKSPACE_DIR, CASES_DIR, RUNS_DIR, STL_DIR
    WORKSPACE_DIR = Path(path).resolve()
    CASES_DIR = WORKSPACE_DIR / "cases"
    RUNS_DIR = WORKSPACE_DIR / "runs"
    STL_DIR = WORKSPACE_DIR / "stl"
    for _d in (WORKSPACE_DIR, CASES_DIR, RUNS_DIR, STL_DIR):
        _d.mkdir(parents=True, exist_ok=True)
    return WORKSPACE_DIR


def load_registry() -> dict:
    """{"workspaces": [path, ...], "active": path | null} — fixed anchor file."""
    if REGISTRY_FILE.exists():
        try:
            data = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if not isinstance(data.get("workspaces"), list):
                    data["workspaces"] = []
                # 条目必须是字符串路径：手工编辑过的注册表里一个数字就会让
                # 列表页在 Path(3) 上炸开，而这里过滤掉比下游逐个防御便宜。
                data["workspaces"] = [w for w in data["workspaces"] if isinstance(w, str) and w]
                if data.get("active") is not None and not isinstance(data.get("active"), str):
                    data["active"] = None
                return data
        except (OSError, ValueError):
            pass
    return {"workspaces": [str(_DEFAULT_WORKSPACE.resolve())], "active": None}


def save_registry(data: dict) -> None:
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# 启动时：无显式 env 则采用注册表里记忆的活动工作区
try:
    if not ENV_WORKSPACE:
        _reg = load_registry()
        _active = _reg.get("active")
        if _active and Path(_active).exists():
            set_workspace(_active)
        else:
            for _d in (WORKSPACE_DIR, CASES_DIR, RUNS_DIR, STL_DIR):
                _d.mkdir(parents=True, exist_ok=True)
    else:
        for _d in (WORKSPACE_DIR, CASES_DIR, RUNS_DIR, STL_DIR):
            _d.mkdir(parents=True, exist_ok=True)
except OSError:
    pass

# Invocation used to launch a run. Two supported shapes:
#   "module"  ->  [sys.executable, "-m", "cli", ...]   (no install required)
#   "console" ->  ["lbm", ...]                          (installed entry point)
SOLVER_LAUNCH_MODE = os.environ.get("LBM_CONSOLE_LAUNCH", "module")

# Extra args always appended to every solver invocation.
# 默认不再带任何参数（P1-20，2026-10-24）：旧默认 `--skip-preflight` 让
# 生产运行绕过求解器的崩溃风险预检，而 cli.py 自己的帮助文本都标着
# "not recommended"——runs.py 里「600 万格双开压崩」的风险叙事与这个默认值
# 直接矛盾。求解器内稳后可经 LBM_CONSOLE_SOLVER_ARGS 显式追加（运维决策，
# 不是代码默认值）。
SOLVER_EXTRA_ARGS: list[str] = [
    a for a in os.environ.get("LBM_CONSOLE_SOLVER_ARGS", "").split() if a
]

API_PREFIX = "/api"

# ── 版本号：唯一真值 = web/package.json ──────────────────────────
# 整改前 main.py 写 "0.1.0"、web/package.json 写 "0.8.0-beta.1"、状态栏
# 再读构建期注入的 __APP_VERSION__ —— 三处两个值，验收时对不上就是事故预备役。
_WEB_PACKAGE = REPO_ROOT / "frontend" / "web" / "package.json"
APP_VERSION = "0.0.0"
try:
    APP_VERSION = str(json.loads(_WEB_PACKAGE.read_text(encoding="utf-8")).get("version", "0.0.0"))
except (OSError, ValueError):
    pass  # 前端未 checkout 时退化为 0.0.0，不阻塞后端启动

# ── CORS / 同源白名单 ────────────────────────────────────────────
# 写死在 main.py 里意味着「改 dev 端口要改代码」。开发服务器端口 + 生产
# 同源（后端自己托管 dist）两种情形都在这里表达。
def _cors_origins() -> list[str]:
    raw = os.environ.get(
        "LBM_CONSOLE_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    )
    return [o.strip() for o in raw.split(",") if o.strip()]


CORS_ORIGINS = _cors_origins()

# 允许跨站写请求的额外来源（例如把控制台前端挂到别的端口/主机上时用）。
# 默认空：本机工具不该默认接受任意站点的 POST/DELETE。
def _csrf_extra_origins() -> list[str]:
    raw = os.environ.get("LBM_CONSOLE_CSRF_ORIGINS", "")
    return [o.strip() for o in raw.split(",") if o.strip()]


CSRF_ALLOWED_ORIGINS = _csrf_extra_origins()

# Docs that should not show up in the User Guide tree.
DOC_EXCLUDE_DIRS = {"figures", "_rejected", "archive"}

# ── 仓库根命名空间 ────────────────────────────────────────────────
# docs/ 里的交叉引用大量指向仓库根（README/PROJECT/DESIGN/AGENTS、
# tests/docs/experiments/…、scripts/README…）。这些文件不在 DOCS_DIR 下，
# 若不暴露，站内链接会「点了没反应」。故以 `repo/<仓库根相对路径>` 为 id
# 提供第二命名空间；docs/ 自身仍由 DOCS_DIR 覆盖（避免同一文件两个 id）。
DOC_REPO_PREFIX = "repo"

# 下列顶层目录永不进入仓库根命名空间（构建产物 / 工作区临时树）。
DOC_REPO_EXCLUDE_DIRS = {
    "docs", "node_modules", "dist", "build", "__pycache__", "_tmp", "tmp",
}

# 进入左侧导航的仓库根文档（其余仓库文档仅可通过正文链接访问）。
# 只列**基准**文件：`CONTRIBUTING.md` 这份条目在中文界面下会自动落到
# `CONTRIBUTING.zh.md`（见 services/doc_index 的「语言变体」）。同时列 `.zh.md`
# 只会让导航出现同一文档的两个条目。
DOC_REPO_NAV = [
    "README.md",
    "PROJECT.md",
    "DESIGN.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "USER.md",
    "scripts/README.md",
]


def ensure_dirs() -> None:
    for _d in (WORKSPACE_DIR, CASES_DIR, RUNS_DIR, STL_DIR):
        _d.mkdir(parents=True, exist_ok=True)
