"""Console-only test bootstrap.

Runs outside the solver pytest suite (pyproject ``testpaths = ["tests"]``) —
execute explicitly with ``.venvpython -m pytest frontend/server/tests``.
Puts ``frontend/`` on sys.path and redirects the console workspace to a
scratch directory before any ``server`` module is imported.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parents[2]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

# Must happen before server.settings is first imported anywhere.
_WORKSPACE = Path(tempfile.mkdtemp(prefix="lbm_console_ws_"))
os.environ["LBM_CONSOLE_WORKSPACE"] = str(_WORKSPACE)
