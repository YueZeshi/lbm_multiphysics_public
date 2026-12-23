"""Redirect EVERY test temp path into the workspace, and off mode-0o700 dirs.

Why this file exists (the whole story in one place)
---------------------------------------------------
Two long-standing red families in this repo turned out to be ONE bug, found by
measurement on:

    os.mkdir(path, mode=0o700)  ->  the directory is created and is then
                                   UNUSABLE: writing into it, listing it and
                                   removing it all raise PermissionError
                                   [WinError 5].
    os.mkdir(path, mode=0o777)  ->  works.
    os.mkdir(path)              ->  works.

Both families hardcode 0o700:

* pytest's ``TempPathFactory`` creates ``--basetemp`` with mode 0o700, so
  pointing ``--basetemp`` at the workspace does NOT fix anything -- it just
  moves the unusable directory.  Measured: ``--basetemp=_tmp/pyt2`` still
  errors, and the resulting directory could not even be deleted afterwards.
* ``tempfile.mkdtemp()`` also uses 0o700, which is why every ``tmp_path`` leg
  and every direct ``tempfile`` call failed *inside* ``%TEMP%``.

So the fix is not "put it in the current folder" -- it is "do not use
0o700-created directories".  The workspace-relative location is still right and
is what this file does; the mode is the part that was actually broken.

What it provides
----------------
* ``TMPDIR`` / ``TEMP`` / ``TMP`` point into the workspace, so anything that
  only READS a temp path lands there too.
* ``tmp_path`` and ``tmp_path_factory`` are overridden with workspace-local
  implementations that create directories with default permissions.  Overriding
  these by name in conftest is the supported way to replace them.
* ``_scratch_dir`` / ``_scratch_file`` for test bodies that would otherwise
  call ``tempfile.mkdtemp`` themselves (which would reintroduce 0o700).

Scope note: tests that shell out to a subprocess which calls ``tempfile``
directly (e.g. ``merge_orphan_call_scan``) inherit the redirected env, but the
subprocess will still create its own 0o700 directory.  Those need the helper
imported on their side; this file cannot reach into a subprocess's mkdir mode.
That residual is registered, not hidden.

Cost: ``_tmp/pytest`` is recreated per test, so a whole-suite run leaves more
behind than pytest's own numbered dirs would.  It is gitignored.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
# NOTE the name, deliberately not "pytest": an earlier experiment pointed
# --basetemp at _tmp/pytest, and pytest creates that directory with mode
# 0o700 -- so _tmp/pytest is now itself unusable and CANNOT be deleted
# (PermissionError on rmtree AND on a plain rmdir).  A fresh name is
# mandatory.  Do not "tidy" this back to _tmp/pytest.
_TMP_ROOT = _REPO_ROOT / "_tmp" / "wstmp"

# ── %TEMP% is access-denied on this machine, and anything that resolves it must
# land in the workspace instead.  Set at import time: tempfile caches
# gettempdir() on first use, so a fixture would be too late.
_TMP_ROOT.mkdir(parents=True, exist_ok=True)
for _var in ("TMPDIR", "TEMP", "TMP"):
    os.environ[_var] = str(_TMP_ROOT)


def _safe_name(node_name: str) -> str:
    """pytest node names contain ``[``/``]``/``/``; keep them path-safe."""
    out = []
    for ch in node_name:
        out.append(ch if (ch.isalnum() or ch in "._-") else "_")
    # Windows MAX_PATH: keep each component short and unique enough
    return "".join(out)[:80] or "unnamed"


_MAX_REROLL = 50


def _force_rmtree(path: Path) -> None:
    """Remove ``path`` even when it holds read-only files (Windows git leftovers).

    ``shutil.rmtree(ignore_errors=True)`` gives up at the first read-only file, so a ``.git``
    left behind by a test that ran git in its tmp dir survives every rerun -- the name space
    then fills up (``<name>1`` ... ``<name>50``) until the *fixture* raises "could not get a
    clean tmp dir", which reads like a test failure.  Clearing the bit and retrying the exact
    operation is what a manual ``Remove-Item -Force -Recurse`` does; the errors that survive
    even that (a live handle) are still swallowed, and ``_fresh_dir`` keeps its loud exit.
    """
    def _retry(func, target, _exc):
        try:
            os.chmod(target, 0o777)
            func(target)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_retry)
    else:                                   # pragma: no cover - repo runs 3.12
        shutil.rmtree(path, onerror=_retry)


def _fresh_dir(base: Path) -> Path:
    """Create ``base`` (or ``base0``, ``base1``...) and return it, guaranteed empty.

    Why this is not just ``mkdir(exist_ok=False)``: the old form was
    ``rmtree(ignore_errors=True)`` then ``mkdir(exist_ok=False)``, and on Windows
    those two lines contradict each other.  ``rmtree`` silently fails on a dir
    something still holds open -- a ``.git`` left behind by a test that ran git in
    its own tmp dir is the case that bit this on -- and the swallowed
    error then turned the very next rerun of the *same* test into
    ``FileExistsError`` in **fixture setup**.  That is the exact failure class this
    module exists to kill: an environment error wearing the clothes of a test
    failure, on rerun, with the first run having been clean.

    ``exist_ok=True`` is not the fix: a half-cleaned leftover means legs reading
    ``listdir`` would see the previous run's files, i.e. a wrong *verdict* instead
    of a loud error.  So: try to reclaim the name, and if it cannot be reclaimed,
    take a fresh one.
    """
    path = base
    for roll in range(_MAX_REROLL):
        _force_rmtree(path)
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            if path.exists():          # cleanup blocked -> next name, never reuse
                path = base.with_name(f"{base.name}{roll + 1}")
            # otherwise it vanished between the two calls; retry same name
    raise RuntimeError(
        f"could not get a clean tmp dir under {base} after {_MAX_REROLL} tries -- "
        "something is holding these directories open; do not read the leftovers as "
        "test results")


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Path:
    """Workspace-local replacement for pytest's ``tmp_path``.

    Pytest's own implementation creates the directory with mode 0o700, which on
    this machine produces a directory that cannot be written to, listed or
    removed.  Same contract otherwise: per-test directory, unique per test id.
    """
    path = _fresh_dir(_TMP_ROOT / _safe_name(request.node.name))
    yield path
    # NOT cleaned up on success: several legs read their own output afterwards,
    # and an unreadable leftover is worse than a readable one.


class _WorkspaceTmpPathFactory:
    """Drop-in for pytest's ``tmp_path_factory`` (mktemp / getbasetemp).

    Session-lived to match upstream's scope: a module-scoped fixture is allowed
    to request it.  Per-call uniqueness comes from the ``mktemp`` counter, not
    from the fixture scope, so nothing is lost by widening the scope.
    """

    def __init__(self, name: str = "session") -> None:
        self._root = _TMP_ROOT / (name + "-factory")
        shutil.rmtree(self._root, ignore_errors=True)
        self._root.mkdir(parents=True, exist_ok=True)
        self._n = 0

    def getbasetemp(self) -> Path:
        return self._root

    def mktemp(self, basename: str, numbered: bool = True) -> Path:
        self._n += 1
        # Same rerun hazard as the ``tmp_path`` fixture: if the session root could
        # not be reclaimed (rmtree below ``_root`` failing silently), a leftover
        # ``<basename><n>`` from an earlier session would make mkdir raise here.
        return _fresh_dir(self._root / _safe_name(f"{basename}{self._n}"))


@pytest.fixture(scope="session")
def tmp_path_factory() -> _WorkspaceTmpPathFactory:
    # session scope, like pytest's own -- see the class docstring
    return _WorkspaceTmpPathFactory()


# ── Helpers for test bodies that would otherwise call tempfile themselves ----


def scratch_dir(name: str = "scratch") -> Path:
    """A writable, LISTABLE, REMOVABLE directory inside the workspace.

    Use instead of ``tempfile.mkdtemp()``.  Returns the path; the caller owns
    the lifetime.
    """
    path = _TMP_ROOT / "scratch" / _safe_name(name)
    path.mkdir(parents=True, exist_ok=True)
    return path


def scratch_file(name: str, suffix: str = "") -> Path:
    """Like :func:`scratch_dir` but returns a file path inside a fresh dir."""
    d = _TMP_ROOT / "scratch" / _safe_name(name)
    d.mkdir(parents=True, exist_ok=True)
    return d / (f"{_safe_name(name)}{suffix}")
