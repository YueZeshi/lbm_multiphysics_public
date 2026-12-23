"""Gate for scripts/dev/solvers_running.py (process-table parsing and the single-leg verdict)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "dev" / "solvers_running.py"


def _load():
    spec = importlib.util.spec_from_file_location("solvers_running", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(pid: int, parent: int, cfg: str) -> dict:
    return {"ProcessId": pid, "ParentProcessId": parent,
            "CommandLine": f'"python.exe" -m cli -c {cfg} --config-only'}


def test_one_leg_is_ok(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    mod = _load()
    monkeypatch.setattr(
        mod, "_rows", lambda: [_row(100, 1, "a.yaml"), _row(101, 100, "a.yaml")]
    )
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "launcher" in out and "worker" in out and "OK: one leg only" in out


def test_two_legs_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load()
    monkeypatch.setattr(
        mod, "_rows", lambda: [_row(100, 1, "a.yaml"), _row(200, 1, "b.yaml")]
    )
    assert mod.main() == 1


def test_no_leg_is_ok(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    mod = _load()
    monkeypatch.setattr(mod, "_rows", lambda: [])
    assert mod.main() == 0
    assert "no solver leg is running" in capsys.readouterr().out
