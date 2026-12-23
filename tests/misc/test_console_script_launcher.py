"""Role: unit gates for scripts/dev/console_script_launcher.py (launcher provenance).

Callers: pytest (default lane).  The real launcher is machine state, so these legs
use synthetic trampoline images; the last leg only reports, never fails, when the
venv is absent.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "console_script_launcher", _REPO / "scripts" / "dev" / "console_script_launcher.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_mod = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("console_script_launcher", _mod)
_SPEC.loader.exec_module(_mod)

shebang_of = _mod.shebang_of
venv_root_of = _mod.venv_root_of
diagnose = _mod.diagnose


def _trampoline(interp: str) -> bytes:
    return b"uv trampoline\x00__main__.py#!" + interp.encode() + b"\x00more\x00"


def test_shebang_is_found_after_the_main_marker() -> None:
    raw = _trampoline(r"D:\yzs\lbm\.venv\Scripts\python.exe")
    assert shebang_of(raw) == r"D:\yzs\lbm\.venv\Scripts\python.exe"


def test_no_shebang_is_reported_as_none() -> None:
    assert shebang_of(b"plain executable with no marker") is None


def test_venv_root_from_scripts_and_bin() -> None:
    assert venv_root_of(r"D:\repo\.venv\Scripts\python.exe") == Path(r"D:\repo\.venv")
    assert venv_root_of("/home/u/repo/.venv/bin/python") == Path("/home/u/repo/.venv")


def test_foreign_trampoline_is_flagged(tmp_path: Path) -> None:
    venv = tmp_path / "own" / ".venv"
    exe = venv / "Scripts" / "lbm.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(_trampoline(str(tmp_path / "other" / ".venv" / "Scripts" / "python.exe")))
    ok, msg = diagnose(exe, venv)
    assert ok is False
    assert "FOREIGN" in msg


def test_own_trampoline_passes(tmp_path: Path) -> None:
    venv = tmp_path / ".venv"
    exe = venv / "Scripts" / "lbm.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(_trampoline(str(venv / "Scripts" / "python.exe")))
    ok, msg = diagnose(exe, venv)
    assert ok is True
    assert "this checkout" in msg


def test_missing_launcher_has_no_teeth(tmp_path: Path) -> None:
    ok, msg = diagnose(tmp_path / "lbm.exe", tmp_path)
    assert ok is False
    assert "no teeth" in msg


@pytest.mark.parametrize("name", ["lbm.exe", "pytest.exe"])
def test_real_venv_launcher_reports_provenance(name: str) -> None:
    """Informational: never fails, but prints where the machine's launcher really goes."""

    venv = Path(sys.executable).parent.parent
    exe = venv / "Scripts" / name
    if not exe.exists():
        pytest.skip(f"{exe} absent")
    ok, msg = diagnose(exe, venv)
    print(f"\n[launcher] {'PASS' if ok else 'FAIL'} {msg}")
