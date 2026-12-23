"""The one place for the three things every test module used to re-invent.

Before this module the same six lines were retyped in 48 test modules, in **15
different spellings** of the same intent:

    REPO = Path(__file__).resolve().parents[2]      # or ROOT, or _REPO,
    sys.path.insert(0, str(REPO / "src"))           # or "src", or ../src, or
                                                    # os.path.join(...)
    ti.init(arch=ti.cpu, cpu_max_num_threads=1)     # or default_fp=f64, ...

Two of those spellings were silently wrong rather than merely noisy:

* ``sys.path.insert(0, "src")`` is **cwd-relative**.  It happens to work when
  pytest is launched from the repo root and quietly stops working anywhere else
  (``cd tests && pytest``, an IDE runner, ``--rootdir``), which is the sort of
  failure that gets misdiagnosed as "the import is missing".
* ``Path(__file__).resolve().parents[2]`` assumes the file sits exactly one
  directory below ``tests/``.  Move the module into ``tests/core/deep/`` and the
  repo root silently becomes ``tests/``.

So: paths and the Taichi policy come from here, and a test module that needs
``scripts/experiments`` on the path writes ``add_path("scripts", "experiments")``
instead of re-deriving it from ``__file__``.

What this module deliberately does NOT do
-----------------------------------------
It does not touch ``ti.init`` at the 219 existing call sites.  Those calls often
carry a deliberate runtime choice (``default_fp=ti.f64``, ``offline_cache=False``,
``cpu_max_num_threads=1`` for bitwise fixtures) and rewriting them would change
numerics at the last bit in ways no gate here could attribute.  ``init_taichi``
only supplies the *house* defaults for new code and for ``conftest.py``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ── Repo layout ────────────────────────────────────────────────────────────
# Derived from this file, which is always `tests/harness.py` — one hop to
# `tests/`, two to the repo root.  Everything else is joined from REPO, so a
# module's own depth no longer matters.
REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
TESTS = REPO / "tests"
SCRIPTS = REPO / "scripts"
EXPERIMENTS = SCRIPTS / "experiments"
CONFIGS = REPO / "configs"


# ── Thread cap ─────────────────────────────────────────────────────────────
# Taichi's CPU backend allocates per-thread arenas and its reduction order
# depends on the thread count, which is this repo's documented source of
# last-bit jitter in bitwise fixtures (also why `run_tests_serialized.py` runs
# one module per process).  `setdefault` so a caller that knows better wins.
# These must be set before `import taichi`; conftest imports this module first,
# which is what makes that true for every test module.
_THREAD_CAP = {
    "TI_SKIP_VERSION_CHECK": "ON",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
    "PYTEST_XDIST_WORKER_COUNT": "1",
}
for _k, _v in _THREAD_CAP.items():
    os.environ.setdefault(_k, _v)
del _k, _v


def add_path(*parts: str) -> Path:
    """Put ``REPO/parts...`` on ``sys.path`` and return it (idempotent, absolute).

    ``add_path()`` with no arguments is the repo root.  Idempotent on purpose: a
    module can call it unconditionally, and repeated calls do not grow sys.path
    (which the old ``sys.path.insert`` idiom did, 48 times over).
    """
    target = (REPO.joinpath(*parts) if parts else REPO).resolve()
    entry = str(target)
    if entry not in sys.path:
        sys.path.insert(0, entry)
    return target


def init_taichi(**overrides) -> None:
    """Initialize Taichi on the house policy: CPU, one thread, no debug.

    The single thread is not a preference — see `_THREAD_CAP`.  Callers that
    genuinely need another runtime (f64 kernels, offline cache off, a fixed
    random seed) pass it through and own the consequence; the point of this
    function is that "the default" is stated once instead of 20 times.
    """
    import taichi as ti

    cfg: dict[str, object] = {
        "arch": ti.cpu,
        "cpu_max_num_threads": 1,
        "debug": False,
    }
    cfg.update(overrides)
    ti.init(**cfg)


__all__ = [
    "REPO", "SRC", "TESTS", "SCRIPTS", "EXPERIMENTS", "CONFIGS",
    "add_path", "init_taichi",
]
