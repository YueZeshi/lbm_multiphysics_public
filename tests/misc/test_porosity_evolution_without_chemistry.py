"""Gate for the chemistry-off porosity-evolution guard.

`module.chemistry: false` + `initialCondition.solid.particle.porosityEvolution: true`
crashes the 3D loader (`porosityEvolution: no FIX species tagged is_solid=True`) while ax
silently proceeds, so the combination must be refused at validation, naming both keys.
"""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "park6_3d_2026-11-01" / "parity" / "T783_park6_3d_probe150s_judge.yaml"


def _check(config: dict, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "cli", "-c", str(path), "--check-config"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=300,
    )


def _base() -> dict:
    return yaml.safe_load(BASE.read_text(encoding="utf-8"))


def test_refuses_porosity_evolution_without_chemistry(tmp_path: Path) -> None:
    config = copy.deepcopy(_base())
    config["module"]["chemistry"] = False
    config["initialCondition"]["solid"]["particle"]["porosityEvolution"] = True
    res = _check(config, tmp_path)
    out = res.stdout + res.stderr
    assert res.returncode != 0, out
    assert "porosityEvolution" in out, out
    assert "is_solid" in out or "chemistry" in out, out


def test_accepts_with_chemistry_on(tmp_path: Path) -> None:
    config = copy.deepcopy(_base())
    config["initialCondition"]["solid"]["particle"]["porosityEvolution"] = True
    res = _check(config, tmp_path)
    out = res.stdout + res.stderr
    assert "porosityEvolution" not in out or "no FIX species" not in out, out
