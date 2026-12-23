"""Role: guard the surface-shell energy instrument (solid_shell_energy.py, audit 5.243).

Callers: make test-fast; the shell-energy side of audit 5.243. Legs are synthetic: a uniform cube whose
shell energy is arithmetic, an axisymmetric dvol factor, and the two NO TEETH paths.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import solid_shell_energy as sse  # noqa: E402


def _frame(path, shape, t, temp_k, names=("wood",)):
    ts = (np.asarray(temp_k, dtype=float) - 250.0) / (2300.0 - 250.0)
    payload = {"t": np.asarray(t), "TS_S": ts}
    for name in names:
        payload["specie_%s_S" % name] = np.ones(shape)
    np.savez(path, **payload)


def test_uniform_cube_shell_energy_is_arithmetic(tmp_path):
    shape = (4, 4, 4)
    _frame(tmp_path / "step_0000000.npz", shape, 0.0, np.full(shape, 500.0))
    t, temp, cap = sse.load(tmp_path / "step_0000000.npz", 250.0, 2300.0)
    assert t == 0.0
    assert float(temp[0, 0, 0]) == pytest.approx(500.0)
    dist, dvol = sse.geometry(shape, 1.0, [2.0, 2.0, 2.0], False)
    shell = (3.0 - dist >= 0.0) & (3.0 - dist <= 3.0)
    assert shell.all(), "a 3 m shell around a 4 m cube must hold every cell"
    e = float(np.sum(cap[shell] * (temp[shell] - sse.SOURCE_T) * dvol[shell]))
    assert e == pytest.approx(1800.0 * 195.0 * 64.0)


def test_axisym_volume_element_carries_the_radius(tmp_path):
    shape = (2, 1, 2)
    _frame(tmp_path / "step_0000000.npz", shape, 0.0, np.full(shape, 500.0))
    _, _, _ = sse.load(tmp_path / "step_0000000.npz", 250.0, 2300.0)
    _, dvol = sse.geometry(shape, 1.0, [0.0, 0.0], True)
    assert float(dvol[0, 0, 0]) == pytest.approx(2.0 * np.pi * 0.5)
    assert float(dvol[1, 0, 0]) == pytest.approx(2.0 * np.pi * 1.5)


def test_frame_without_species_is_no_teeth(tmp_path):
    shape = (2, 2, 2)
    np.savez(tmp_path / "step_0000000.npz", t=np.asarray(0.0),
             TS_S=np.zeros(shape))
    with pytest.raises(SystemExit) as exc:
        sse.load(tmp_path / "step_0000000.npz", 250.0, 2300.0)
    assert exc.value.code == 2


def test_too_few_frames_is_no_teeth(tmp_path, capsys):
    rc = sse.main(["--leg", str(tmp_path)])
    assert rc == 2
    assert "NO TEETH" in capsys.readouterr().out


def test_empty_shell_is_no_teeth(tmp_path, capsys):
    shape = (2, 2, 2)
    for k in range(3):
        _frame(tmp_path / ("step_%07d.npz" % (k * 1000)), shape, float(k), np.full(shape, 500.0))
    rc = sse.main(["--leg", str(tmp_path), "--dx", "1.0", "--radius", "0.0005",
                   "--shell", "0.0001", "--centre", "1.0,1.0,1.0"])
    assert rc == 2
    assert "NO TEETH" in capsys.readouterr().out
