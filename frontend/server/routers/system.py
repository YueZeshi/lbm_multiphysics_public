"""Host capability probe.

The UI used to display hard-coded placeholders ("RTX 4090", "i9-13900K",
"87 %", "6.2 GB") which were pure fiction and mislead the operator. This
router reports what the machine actually has, and returns ``null`` for
anything it cannot detect, so the UI can show 「未检测到」 instead of lying.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import settings

router = APIRouter(prefix="/system", tags=["system"])
log = logging.getLogger("lbm_console.system")


class WorkspaceRequest(BaseModel):
    path: str


def _abs_workspace_path(raw: str, field: str = "path") -> Path:
    """工作区路径入参：**先判绝对性再 resolve**。

    ``Path("x").resolve()`` 会把相对路径变成「服务进程 CWD 下的 x」，于是
    旧代码的 ``is_absolute()`` 守卫永远不触发——实测传 "relative/path" 在
    仓库根建了目录、传 "" 直接把仓库根注册成工作区。
    """
    text = str(raw or "").strip()
    if not text:
        raise HTTPException(422, {"message": f"{field} 不能为空", "errors": [f"{field} is empty"]})
    if not os.path.isabs(text):
        raise HTTPException(
            422,
            {"message": f"{field} 必须是绝对路径", "errors": [f"{field} must be absolute, got {text!r}"]},
        )
    try:
        return Path(text).resolve()
    except (OSError, ValueError) as exc:
        raise HTTPException(
            422, {"message": f"{field} 无法解析", "errors": [f"{field} cannot be resolved: {exc}"]}
        ) from exc


def _case_items(ws: str | Path) -> list[dict]:
    """{id, name, dimension, axisym} per case recorded in a workspace's index."""
    idx = Path(ws) / "cases" / "index.json"
    if not idx.exists():
        return []
    try:
        data = json.loads(idx.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("workspace index unreadable, listing no cases: %s (%s)", idx, exc)
        return []
    if not isinstance(data, dict):
        log.warning("workspace index top level is %s, expected object: %s",
                    type(data).__name__, idx)
        return []
    out = []
    for cid, meta in data.items():
        if not isinstance(meta, dict):
            log.warning("skipping malformed case index entry %r in %s", cid, idx)
            continue
        try:
            dimension = int(meta.get("dimension", 3))
        except (TypeError, ValueError):
            dimension = 3
        out.append(
            {
                "id": cid,
                "name": str(meta.get("name") or cid),
                "dimension": dimension,
                "axisym": bool(meta.get("axisym", False)),
            }
        )
    out.sort(key=lambda x: x["name"])
    return out


def _count_cases(ws: str | Path) -> int:
    return len(_case_items(ws))


def _ws_list() -> dict:
    reg = settings.load_registry()
    active = str(settings.WORKSPACE_DIR)
    items = []
    for p in reg["workspaces"]:
        pth = Path(p)
        items.append(
            {
                "path": str(pth),
                "name": pth.name or str(pth),
                "cases": _count_cases(pth),
                "case_items": _case_items(pth),
                "active": str(pth.resolve()) == active,
                # 换机迁移后注册表里可能残留失效路径：标注出来供 UI 提示/清理
                "missing": not pth.exists(),
            }
        )
    if not any(i["active"] for i in items):
        items.insert(
            0,
            {
                "path": active,
                "name": Path(active).name,
                "cases": _count_cases(active),
                "case_items": _case_items(active),
                "active": True,
                "missing": False,
            },
        )
    return {"active": active, "workspaces": items}


@router.get("/workspaces/browse")
def browse_dirs(path: str | None = None):
    """Server-side directory listing for the workspace folder picker.

    ``path`` empty → list filesystem roots (drives on Windows). Otherwise list
    the subdirectories of ``path``. Directories the OS refuses to read are
    simply omitted.
    """
    import os

    home = os.path.expanduser("~")
    if not path:
        if os.name == "nt":
            roots = []
            for c in range(ord("A"), ord("Z") + 1):
                drive = f"{chr(c)}:\\"
                if Path(drive).exists():
                    roots.append({"name": drive, "path": drive})
            return {"path": "", "parent": None, "dirs": roots, "home": home}
        dirs = [
            {"name": d, "path": str(Path("/") / d)}
            for d in sorted(os.listdir("/"))
            if Path("/", d).is_dir() and not d.startswith(".")
        ]
        return {"path": "/", "parent": None, "dirs": dirs, "home": home}
    try:
        p = Path(path)
        if not p.exists():
            raise HTTPException(404, {"message": f"路径 {p} 不存在", "errors": [f"path {p} does not exist"]})
        if p.is_file():
            p = p.parent
        dirs = []
        for d in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if d.is_dir() and not d.name.startswith("."):
                dirs.append({"name": d.name, "path": str(d)})
    except HTTPException:
        raise
    except (ValueError, OSError) as exc:
        # 权限拒绝/路径过长/NUL 字节/卷不存在：列不出来就说列不出来，
        # 别让人对着 500 猜。
        raise HTTPException(
            400, {"message": "无法列出该目录", "errors": [f"cannot list {path!r}: {exc}"]}
        ) from exc
    parent = str(p.parent) if p.parent != p else None
    return {"path": str(p), "parent": parent, "dirs": dirs, "home": home}


@router.get("/workspaces")
def list_workspaces():
    """Known workspaces (registry) with per-workspace case counts."""
    return _ws_list()


@router.post("/workspaces/add")
def add_workspace(req: WorkspaceRequest):
    p = _abs_workspace_path(req.path)
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise HTTPException(
            422, {"message": f"无法创建工作区 {p}", "errors": [f"cannot create workspace {p}: {exc}"]}
        ) from exc
    reg = settings.load_registry()
    if str(p) not in reg["workspaces"]:
        reg["workspaces"].append(str(p))
        settings.save_registry(reg)
    return _ws_list()


@router.post("/workspaces/switch")
def switch_workspace(req: WorkspaceRequest):
    p = _abs_workspace_path(req.path)
    if not p.exists():
        raise HTTPException(404, {"message": f"工作区 {p} 不存在", "errors": [f"workspace {p} does not exist"]})
    reg = settings.load_registry()
    if str(p) not in reg["workspaces"]:
        reg["workspaces"].append(str(p))
    reg["active"] = str(p)
    settings.save_registry(reg)
    try:
        settings.set_workspace(p)
    except OSError as exc:
        raise HTTPException(
            422, {"message": f"无法切换到工作区 {p}", "errors": [f"cannot switch to workspace {p}: {exc}"]}
        ) from exc
    return _ws_list()


@router.post("/workspaces/remove")
def remove_workspace(req: WorkspaceRequest):
    p = _abs_workspace_path(req.path)
    if str(p) == str(settings.WORKSPACE_DIR):
        raise HTTPException(
            400, {"message": "不能移除当前活动的工作区", "errors": ["cannot remove the active workspace"]}
        )
    if settings.ENV_WORKSPACE and Path(settings.ENV_WORKSPACE).resolve() == p:
        raise HTTPException(
            400,
            {
                "message": "不能移除环境变量锁定的默认工作区",
                "errors": ["cannot remove the env-pinned default workspace"],
            },
        )
    reg = settings.load_registry()
    reg["workspaces"] = [w for w in reg["workspaces"] if _safe_resolve(w) != p]
    if reg.get("active") and _safe_resolve(reg["active"]) == p:
        reg["active"] = None
    settings.save_registry(reg)
    return _ws_list()


def _safe_resolve(value: str) -> Path:
    """注册表里的历史路径可能畸形（NUL 字节等），解析不了就原样比字符串。"""
    try:
        return Path(value).resolve()
    except (OSError, ValueError):
        return Path(str(value))

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _run(cmd: list[str], timeout: float = 3.0) -> str:
    try:
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=_NO_WINDOW,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        return ""
    return ""


def _num(s: str) -> float | None:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _cpu_name() -> str:
    """Prefer the friendly marketing name ("Intel(R) Core(TM) i7-10700").

    ``platform.processor()`` only yields "Intel64 Family 6 Model 165 …", so
    wmic is tried first and the raw string is kept as a fallback.
    """
    out = _run(["wmic", "cpu", "get", "name"], timeout=2.0)
    for line in out.splitlines():
        line = line.strip()
        if line and line.lower() != "name":
            return line
    # wmic is deprecated/removed on Windows 11 — fall back to CIM.
    out = _run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_Processor).Name"],
        timeout=4.0,
    )
    for line in out.splitlines():
        line = line.strip()
        if line:
            return line
    return platform.processor() or platform.machine() or "unknown"


def _ram_total_mb() -> float | None:
    if os.name == "nt":  # GlobalMemoryStatusEx — no subprocess, no wmic deprecation
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / 1048576, 1)
        except Exception:
            pass
    out = _run(["wmic", "computersystem", "get", "totalphysicalmemory"], timeout=2.0)
    for line in out.splitlines():
        line = line.strip()
        if line and line.lower() != "totalphysicalmemory" and line.isdigit():
            return round(int(line) / 1048576, 1)
    try:
        pages = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")  # type: ignore[attr-defined]
        return round(pages / 1048576, 1)
    except Exception:
        return None


def _gpus() -> list[dict[str, Any]]:
    """Real GPU inventory. Empty list == no NVIDIA GPU detected (be honest).

    Deliberately ``nvidia-smi`` only — no Python-side probing, which on Windows
    can block for 10 s+ and stall the UI. The project does not depend on torch
    (see docs/dev/dependency-envelope.md), so there is no framework to ask.
    """
    gpus: list[dict[str, Any]] = []
    smi = shutil.which("nvidia-smi")
    if not smi:
        return gpus
    out = _run(
        [smi, "--query-gpu=index,name,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        timeout=2.0,
    )
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and parts[1]:
            gpus.append(
                {
                    "index": int(parts[0]) if parts[0].isdigit() else len(gpus),
                    "name": parts[1],
                    "memory_total_mb": _num(parts[2]),
                    "utilization_pct": _num(parts[3]),
                    "source": "nvidia-smi",
                }
            )
    return gpus


# Probing shells out to nvidia-smi/wmic — cache briefly so UI polling is free.
_CACHE: tuple[float, dict[str, Any]] | None = None
_CACHE_TTL = 300.0


@router.get("/info")
def system_info(refresh: bool = False) -> dict[str, Any]:
    global _CACHE
    import time

    now = time.time()
    if not refresh and _CACHE and now - _CACHE[0] < _CACHE_TTL:
        return _CACHE[1]

    gpus = _gpus()
    payload = {
        "host": platform.node(),
        "platform": f"{platform.system()} {platform.release()}",
        "cpu": {
            "name": _cpu_name(),
            "cores": os.cpu_count(),
        },
        "memory_total_mb": _ram_total_mb(),
        "gpus": gpus,
        "gpu_count": len(gpus),
        # True only when a real accelerator was found — drives the UI badge.
        "accelerator": bool(gpus),
        "taichi_installed": importlib.util.find_spec("taichi") is not None,
        "detector": "nvidia-smi" if shutil.which("nvidia-smi") else "none",
    }
    _CACHE = (now, payload)
    return payload
