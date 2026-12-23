"""Gate: the park6 probes decode the checkpoint temperature with the band the configs actually use.

Role: park6_shell_profile.TRANGE was hard-coded to (250, 2050) while both park6 twins run
normalize.Trange = [250, 2300]; every probe that imported the helper then under-reported each
temperature difference by 1800/2050 = 0.878, and a wall cell stamped at 783 K read back as exactly
718 K.  This gate reads the band out of the two parity configs and refuses to let the constant drift
away from them again.
Callers: pytest, fast lane (YAML + arithmetic only, no Taichi, no solver).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts", "experiments")

import park6_shell_profile as profile  # noqa: E402

TWINS = (
    REPO / "configs" / "park6_3d_2026-11-01" / "parity" / "T783_park6_3d_probe150s_judge.yaml",
    REPO / "configs" / "park6_ax_dar1e7_2026-11-02" / "T783_park6_dar1e7_probe150s_eqdepth.yaml",
)


def _band(path, block):
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return [float(v) for v in cfg[block]["normalize"]["Trange"]]


def test_the_probe_band_is_the_band_the_configs_declare():
    assert TWINS[0].exists() and TWINS[1].exists()
    for path in TWINS:
        assert _band(path, "thermalPropertiesFluid") == [250.0, 2300.0], path.name
        assert _band(path, "thermalPropertiesSolid") == [250.0, 2300.0], path.name
        assert tuple(_band(path, "thermalPropertiesFluid")) == profile.TRANGE, path.name


def test_a_cell_stamped_at_the_wall_temperature_reads_back_as_the_wall_temperature():
    wall_k = 783.0
    s_wall = (wall_k - profile.TRANGE[0]) / (profile.TRANGE[1] - profile.TRANGE[0])
    assert s_wall == pytest.approx(0.26, abs=1e-12)
    assert profile.temperature(s_wall) == pytest.approx(wall_k, abs=1e-9)


def test_the_old_1800_scale_would_read_the_same_cell_65_k_low():
    s_wall = 0.26
    old = 250.0 + s_wall * 1800.0
    assert old == pytest.approx(718.0, abs=1e-9)
    assert profile.temperature(s_wall) - old == pytest.approx(65.0, abs=1e-9)
