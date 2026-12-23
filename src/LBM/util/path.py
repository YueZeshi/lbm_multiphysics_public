"""path.py — project-root lookup + deletion helpers.

``root_path()`` walks up from ``start`` (default: this file) to the directory
holding ``pyproject.toml``; ``safe_rmtree()`` is the guarded deletion helper.
"""

import os
import shutil


def find_project_root(start=None):
    """Return the absolute project root (the directory holding pyproject.toml).

    `start` defaults to this file's directory; ValueError past 20 parent levels.
    """
    if start is None:
        start = os.path.dirname(os.path.abspath(__file__))
    current = start
    for _ in range(20):
        if os.path.exists(os.path.join(current, "pyproject.toml")):
            return current
        current = os.path.dirname(current)
    raise ValueError(
        f"pyproject.toml not found within 20 levels of {start}. "
        "Run scripts from inside the project tree."
    )


root_path = find_project_root  # backward-compat alias


def safe_rmtree(path, logger=None, *, what="output directory") -> bool:
    """Remove a directory tree; a refused deletion returns False, never aborts.

    ``ignore_errors=True`` swallows only ``Exception``, so a host deletion guard
    that signals "blocked" with ``SystemExit`` would kill the run before step 1.
    Clearing stale output is best-effort -- the caller overwrites every file it
    writes -- so it must never abort a simulation. Returns True when the path is
    gone (or was already absent), False when refused; ``KeyboardInterrupt``
    still propagates so Ctrl-C works.
    """
    try:
        shutil.rmtree(path, ignore_errors=True)
    except KeyboardInterrupt:
        raise
    except BaseException:  # SystemExit from a deletion guard — see docstring
        if logger is not None:
            logger.warning(
                "%s not removed: %s — the deletion was blocked by the host "
                "guard; continuing anyway (files written by this run overwrite "
                "their previous versions, but unrelated leftovers may remain)",
                what,
                path,
            )
        return False
    return True
