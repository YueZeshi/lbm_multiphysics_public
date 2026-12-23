"""Role: guard the combination judge (cp_judge.py, design 8.76.26).

Callers: make test-fast. Legs are synthetic CSVs and frames in tmp_path: an exact match must pass all four
criteria, a parent that differs in the first window must fail C-P3, and a single frame must be NO TEETH.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import cp_judge as cj  # noqa: E402


def _curve(path, surface, centre=None):
    rows = ["# t, Ts, Tc"]
    for i, s in enumerate(surface):
        c = centre[i] if centre is not None else s
        rows.append("%g,%g,%g" % (i, s, c))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _leg(directory, surface, centre=None):
    directory.mkdir()
    for name, values in (("TS_surface_point.csv", surface), ("TS_center_point.csv", centre or surface)):
        rows = ['#,"banner"', "t (s),value (K)"]
        for i, v in enumerate(values):
            rows.append("%g,%g" % (i, v))
        (directory / name).write_text("\n".join(rows) + "\n", encoding="utf-8")


def _frames(directory, fraction):
    directory.mkdir()
    shape = (2, 2, 2)
    for t, wood in ((0.0, 1.0), (150.0, fraction)):
        payload = {"t": np.asarray(t),
                   "specie_wood_S": np.full(shape, wood),
                   "specie_intermediate_S": np.zeros(shape),
                   "specie_char_S": np.zeros(shape)}
        np.savez(directory / ("step_%07d.npz" % int(t * 100)), **payload)


def test_exact_match_passes_all_four(tmp_path, capsys):
    exp = tmp_path / "exp.csv"
    surface = [300.0 + 10.0 * i for i in range(151)]
    _curve(exp, surface)
    leg = tmp_path / "leg"
    parent = tmp_path / "parent"
    _leg(leg, surface)
    _leg(parent, surface)
    frames = tmp_path / "ckpt"
    _frames(frames, 0.4613)
    rc = cj.main(["--leg", "combo=%s" % leg, "--parent", str(parent),
                  "--frames", str(frames), "--exp", str(exp)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "C-P1" in out and "C-P2" in out and "C-P3" in out and "C-P4" in out
    assert "ALL PASS" in out


def test_parent_five_kelvin_colder_fails_the_first_window(tmp_path, capsys):
    exp = tmp_path / "exp.csv"
    surface = [300.0 + 10.0 * i for i in range(151)]
    _curve(exp, surface)
    leg = tmp_path / "leg"
    parent = tmp_path / "parent"
    _leg(leg, surface)
    cooler = [v - (5.0 if i < 15 else 0.0) for i, v in enumerate(surface)]
    _leg(parent, cooler)
    frames = tmp_path / "ckpt"
    _frames(frames, 0.4613)
    cj.main(["--leg", "combo=%s" % leg, "--parent", str(parent),
             "--frames", str(frames), "--exp", str(exp)])
    out = capsys.readouterr().out
    line = [ln for ln in out.splitlines() if ln.startswith("C-P3")][0]
    assert "FAIL" in line, "a 5 K colder parent must fail the 1 K tolerance"
    assert "NOT MET" in out


def test_single_frame_is_no_teeth(tmp_path):
    exp = tmp_path / "exp.csv"
    surface = [300.0 + 10.0 * i for i in range(151)]
    _curve(exp, surface)
    leg = tmp_path / "leg"
    parent = tmp_path / "parent"
    _leg(leg, surface)
    _leg(parent, surface)
    frames = tmp_path / "ckpt"
    frames.mkdir()
    np.savez(frames / "step_0000000.npz", t=np.asarray(0.0),
             specie_wood_S=np.ones((2, 2, 2)),
             specie_intermediate_S=np.zeros((2, 2, 2)),
             specie_char_S=np.zeros((2, 2, 2)))
    with pytest.raises(SystemExit):
        cj.main(["--leg", "combo=%s" % leg, "--parent", str(parent),
                 "--frames", str(frames), "--exp", str(exp)])
