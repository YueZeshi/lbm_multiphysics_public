"""checkpoint/restart 工具。

被 LBM2D/LBM3D/LBM_ax 的 ``_io.py``（保存/加载/查找）与 CLI ``--restart auto`` 共用。
"""

import logging
import os
import re

import numpy as np

logger = logging.getLogger(__name__)

_STEP_RE = re.compile(r"^step_(\d+)\.npz$")


def atomic_savez(path, **data):
    """把 ``**data`` 压缩写到 ``path``：先写同目录 ``{path}.tmp.npz`` 再 ``os.replace``。

    原子可见：任何时刻目录里要么是旧档要么是新档，不会留下半截 checkpoint。
    """
    tmp = path + ".tmp.npz"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **data)
    os.replace(tmp, path)
    return path


def find_latest_checkpoint(directory, log=None):
    """在 ``directory`` 下找最新可读的 ``.npz`` checkpoint，找不到返回 None。

    按文件名里的 ``step_%07d`` 取最新，不看 mtime（拷贝/同步会改写它）；截断
    文件打 warning 后退回上一个可读档，``*.tmp.npz`` 一律排除。
    """
    if not os.path.isdir(directory):
        return None
    files = [
        f for f in os.listdir(directory)
        if f.endswith(".npz") and not f.endswith(".tmp.npz")
    ]
    if not files:
        return None

    # 按文件名中的 step 排序：mtime 会被拷贝/同步改写，不可靠
    step_files = sorted(
        (f for f in files if _STEP_RE.match(f)),
        key=lambda f: int(_STEP_RE.match(f).group(1)),
        reverse=True,
    )
    other_files = sorted(
        (f for f in files if not _STEP_RE.match(f)),
        key=lambda f: os.path.getmtime(os.path.join(directory, f)),
        reverse=True,
    )
    ordered = step_files + other_files

    log = log or logger
    for name in ordered:
        full = os.path.join(directory, name)
        try:
            ckpt = np.load(full, allow_pickle=False)
        except Exception as e:
            log.warning("Skipping unreadable checkpoint %s: %s", full, e)
            continue
        try:
            ckpt.close()
        except Exception:
            pass
        return full
    log.warning("No readable checkpoint found in %s (%d candidates)", directory, len(files))
    return None


def validate_ckpt_shapes(ckpt, expectations, path=""):
    """校验 checkpoint 各场的形状与当前网格一致，不一致即 ValueError 并列差异。

    ``expectations`` 是 ``{场名: 期望形状}``；缺的场跳过，由各 section loader 自查。
    """
    mismatches = []
    for key, expected in expectations.items():
        if key not in ckpt:
            continue
        actual = tuple(np.asarray(ckpt[key]).shape)
        if actual != tuple(expected):
            mismatches.append((key, actual, tuple(expected)))
    if mismatches:
        lines = "\n".join(
            f"  {k}: checkpoint{a} != solver{e}" for k, a, e in mismatches
        )
        raise ValueError(
            "Checkpoint does not match the current solver configuration"
            + (f": {path}" if path else "")
            + ".\nMismatched fields:\n" + lines
            + "\nThe grid size or module flags in the config differ from the "
              "run that wrote this checkpoint."
        )
