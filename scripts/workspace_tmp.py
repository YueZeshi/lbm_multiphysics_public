"""workspace_tmp.py -- scratch directories that are actually usable on Windows.

Why this module exists
----------------------
``tempfile.mkdtemp()`` and ``tempfile.TemporaryDirectory()`` create their
directory with ``os.mkdir(path, 0o700)``.  On this machine that produces a
directory which cannot subsequently be written to, listed, or removed --
``PermissionError [WinError 5]`` on every one of those, including ``rmdir``.
pytest's ``TempPathFactory`` does the same thing for ``--basetemp``.

So every call to ``tempfile.mkdtemp`` leaves litter.  Measured on: 11 unusable directories had accumulated under ``_tmp/``, four of
them from the standing toolchain in ``scripts/`` (``orphan_scan_*`` from
merge_orphan_call_scan, and similar from the other three callers).

This module creates the same kind of directory with DEFAULT permissions, under
the workspace instead of ``%TEMP%``.  Same contract as ``mkdtemp`` -- returns a
fresh directory you own; the caller owns the lifetime.

Usage
-----
    from workspace_tmp import scratch_dir, scratch_file

    d = scratch_dir("orphan_scan")            # _tmp/wstmp/orphan_scan
    f = scratch_file("probe", suffix=".csv")   # _tmp/wstmp/probe/probe.csv

``tests/workspace_tmp.py`` is the sibling for the pytest side: it overrides
``tmp_path`` / ``tmp_path_factory`` and redirects TMPDIR/TEMP/TMP.  Both avoid
0o700 for the same reason; they are separate because one has to be importable
before pytest builds its fixtures and the other must be importable by scripts
that run without pytest.

Not removed here: directories already poisoned by an earlier 0o700 mkdir.  They
cannot be deleted from inside a normal session -- ``takeown`` is refused too --
so ``scripts/clean_unusable_temp_dirs.py`` prints the commands that do work and
needs an elevated shell.
"""
from __future__ import annotations

import shutil
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT = _REPO_ROOT / "_tmp" / "wstmp"


def _safe(name: str) -> str:
    """Keep a component short and path-safe (pytest ids and prefixes can be long)."""
    out = [c if (c.isalnum() or c in "._-") else "_" for c in name]
    return "".join(out)[:80] or "scratch"


def scratch_dir(name: str = "scratch", *, fresh: bool = True) -> Path:
    """A writable, listable, removable directory inside the workspace.

    Parameters
    ----------
    name:
        Logical name, used as the directory name (sanitised and truncated).
    fresh:
        Remove an existing directory of the same name first (default).  This is
        the ``mkdtemp`` "you get a new one" behaviour; pass ``False`` to add to
        an existing scratch area.
    """
    path = ROOT / _safe(name)
    if fresh:
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def scratch_file(name: str, suffix: str = "", *, fresh: bool = True) -> Path:
    """Like :func:`scratch_dir` but returns a file path inside a fresh directory."""
    d = scratch_dir(name, fresh=fresh)
    return d / f"{_safe(name)}{suffix}"


def ensure_root() -> Path:
    """Make sure the workspace scratch root exists and is usable."""
    ROOT.mkdir(parents=True, exist_ok=True)
    return ROOT