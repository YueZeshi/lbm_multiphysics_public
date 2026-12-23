"""Gates for scripts/experiments/exp_energy_history.py (audit 5.238).

Role:
    Prove the frame energy integral uses the correct axisymmetric volume element and the configured
    temperature band, and that the sampler reader skips the banner and header lines.
Callers:
    pytest (fast lane).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "scripts" / "experiments" / "exp_energy_history.py"


def _load():
    spec = importlib.util.spec_from_file_location("exp_energy_history", TOOL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["exp_energy_history"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_volume_element_matches_cylinder(tmp_path: Path) -> None:
    mod = _load()
    nx, nz, dx = 12, 20, 1.0e-3
    frame = tmp_path / "step_0001000.npz"
    ts_norm = np.full((nx, nz), 0.10)
    wood = np.full((nx, nz), 630.0)
    np.savez(frame, t=np.array(31.25), TS_S=ts_norm, specie_wood_S=wood)
    t, tavg, energy, cap = mod.solid_energy(frame, dx, 250.0, 2300.0)
    t_phys = 250.0 + 2050.0 * 0.10
    volume = np.pi * (nx * dx) ** 2 * (nz * dx)
    assert t == pytest.approx(31.25)
    assert tavg == pytest.approx(t_phys, rel=1e-9)
    assert energy == pytest.approx(630.0 * 1800.0 * (t_phys - 305.0) * volume, rel=1e-6)
    assert cap == pytest.approx(630.0 * 1800.0 * volume, rel=1e-6)


def test_temperature_band_is_used(tmp_path: Path) -> None:
    mod = _load()
    frame = tmp_path / "step_0002000.npz"
    grid = np.full((4, 4), 0.5)
    np.savez(frame, t=np.array(1.0), TS_S=grid, specie_char_S=np.full((4, 4), 100.0))
    _, tavg_a, _, _ = mod.solid_energy(frame, 1.0e-3, 250.0, 2300.0)
    _, tavg_b, _, _ = mod.solid_energy(frame, 1.0e-3, 0.0, 2000.0)
    assert tavg_a == pytest.approx(1275.0, rel=1e-9)
    assert tavg_b == pytest.approx(1000.0, rel=1e-9)


def test_capacity_does_not_count_fluid_species(tmp_path: Path) -> None:
    mod = _load()
    frame = tmp_path / "step_0003000.npz"
    np.savez(frame, t=np.array(2.0), TS_S=np.full((4, 4), 0.1),
             specie_wood_S=np.full((4, 4), 300.0), specie_tar_S=np.full((4, 4), 5.0))
    _, _, _, cap_a = mod.solid_energy(frame, 1.0e-3, 250.0, 2300.0)
    np.savez(frame, t=np.array(2.0), TS_S=np.full((4, 4), 0.1),
             specie_wood_S=np.full((4, 4), 300.0))
    _, _, _, cap_b = mod.solid_energy(frame, 1.0e-3, 250.0, 2300.0)
    assert cap_a == pytest.approx(cap_b, rel=1e-12)


def test_reader_skips_banner_and_header(tmp_path: Path) -> None:
    mod = _load()
    p = tmp_path / "probe.csv"
    p.write_text("# banner,\"x\"\nt (s),TS (K)\n0,300\n1,310\n", encoding="utf-8")
    t, v = mod.read_cols(p, 2)
    assert list(t) == [0.0, 1.0]
    assert list(v) == [300.0, 310.0]


def test_reader_without_rows_is_loud(tmp_path: Path) -> None:
    mod = _load()
    p = tmp_path / "empty.csv"
    p.write_text("# banner only\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        mod.read_cols(p, 2)
    assert "NO TEETH" in str(exc.value)


def test_frame_without_species_is_loud(tmp_path: Path) -> None:
    mod = _load()
    frame = tmp_path / "step_0004000.npz"
    np.savez(frame, t=np.array(3.0), TS_S=np.full((4, 4), 0.1))
    with pytest.raises(SystemExit) as exc:
        mod.solid_energy(frame, 1.0e-3, 250.0, 2300.0)
    assert "NO TEETH" in str(exc.value)
