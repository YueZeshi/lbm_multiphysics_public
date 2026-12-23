"""The repo venv must not carry a launcher from another checkout.

Role:
    .venv/Scripts/lbm.exe was copied in from a different checkout (D:/yzs/lbm): its embedded
    __main__.py shebang points at that tree s python and it does from cli import run, so
    lbm -c configs/x.yaml silently ran ANOTHER repo - one which happened to hold a merge
    leftover, so every leg died with SyntaxError in D:/yzs/lbm/src/LBM/LBM_ax/_step_sources.py.
    The editable .pth next to it points at THIS repo, so python src/cli.py is correct and
    run_segmented.py has always used it.  This guard keeps the two from being confused again.

Callers:
    make test-fast (skips when .venv is absent).  Audit 5.221.5, hazard note in AGENTS 2.
"""

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENV = ROOT / ".venv"
EXE = VENV / "Scripts" / "lbm.exe"


def _launcher_source(path):
    with zipfile.ZipFile(path) as z:
        return z.read("__main__.py").decode("utf-8", "replace")


def test_lbm_exe_points_at_this_repo():
    if not EXE.is_file():
        import pytest
        pytest.skip("no .venv launcher in this checkout")
    src = _launcher_source(EXE)
    m = re.search(r"^#!(.+)$", src, re.MULTILINE)
    assert m, "launcher has no shebang; cannot tell which interpreter it uses"
    interp = Path(m.group(1).strip())
    here = (VENV / "Scripts" / "python.exe").resolve()
    assert interp.name.lower().startswith("python"), interp
    assert interp.parent.parent.resolve() == VENV.resolve(), (
        "lbm.exe was built for another checkout: " + str(interp)
        + "; use .venv/Scripts/python.exe src/cli.py -c <cfg> (audit 5.221.5)")
    assert here.exists(), here


def test_editable_path_is_this_repo():
    """The .pth next to the broken launcher is the reason python works while lbm.exe does not."""
    pths = sorted((VENV / "Lib" / "site-packages").glob("__editable__*.pth")) if VENV.is_dir() else []
    if not pths:
        import pytest
        pytest.skip("no editable install in this checkout")
    targets = [p.read_text(encoding="utf-8").strip() for p in pths]
    assert any(Path(t).resolve() == (ROOT / "src").resolve() for t in targets), targets
