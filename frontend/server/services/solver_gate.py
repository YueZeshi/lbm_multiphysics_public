"""求解器可达性 —— 唯一允许把 ``LBM`` 拉进进程的闸门。

``bridge`` 的全部降级能力都建立在这里：import 失败不抛异常，只记
``_LAST_IMPORT_ERROR`` 并把 ``solver_available()`` 置 False，于是求解器
内部坏掉时 Web 应用照常起来（Console 能脱机跑是设计前提）。

日志名沿用 ``lbm_console.bridge``：拆分只是挪代码，不改运维侧的过滤规则。
"""
from __future__ import annotations

import importlib
import logging
import sys
from typing import Any

from .. import settings

log = logging.getLogger("lbm_console.bridge")

_SOLVER_AVAILABLE: bool | None = None
_LAST_IMPORT_ERROR: str | None = None

# ────────────────────────────────────────────────────────────────
# Import plumbing
# ────────────────────────────────────────────────────────────────
def _ensure_on_path() -> None:
    src = str(settings.SRC_DIR)
    if src not in sys.path:
        sys.path.insert(0, src)


def solver_available() -> bool:
    """Cheap probe: can we import the case factory (no Taichi JIT)?"""
    global _SOLVER_AVAILABLE, _LAST_IMPORT_ERROR
    if _SOLVER_AVAILABLE is None:
        _ensure_on_path()
        try:
            importlib.import_module("LBM.config._case_factory")
            _SOLVER_AVAILABLE = True
        except Exception as exc:  # pragma: no cover - depends on env
            _LAST_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
            _SOLVER_AVAILABLE = False
            log.warning("Solver package unavailable: %s", _LAST_IMPORT_ERROR)
    return _SOLVER_AVAILABLE


def solver_health() -> dict[str, Any]:
    return {
        "available": solver_available(),
        "src_dir": str(settings.SRC_DIR),
        "package_dir": str(settings.LBM_PACKAGE_DIR),
        "error": _LAST_IMPORT_ERROR,
        "launch_mode": settings.SOLVER_LAUNCH_MODE,
        "extra_args": settings.SOLVER_EXTRA_ARGS,
    }


def _case_factory():
    _ensure_on_path()
    return importlib.import_module("LBM.config._case_factory")


def _codec():
    """The config codec module, or None when the solver is not importable.

    Console 的设计前提是**能脱机跑**（前端不必先装好求解器），所以 codec
    取不到时 `load_yaml` / `dump_yaml` 各自退回本模块的本地引擎，而不是
    抛 ImportError。取到时它们走的是与 CLI 完全同一个 codec。

    2026-10-14 新增：读、写、build 三条路此前各自持有一份 ruamel 引擎，
    于是「Console 写出的 YAML 也遵守 codec 的浮点口径」这条性质不成立。
    """
    try:
        _ensure_on_path()
        return importlib.import_module("LBM.config._config_codec")
    except Exception as exc:  # pragma: no cover - depends on env
        log.warning("config codec unavailable, using local YAML engine: %s", exc)
        return None

