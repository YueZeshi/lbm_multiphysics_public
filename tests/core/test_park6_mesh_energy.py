"""The ax mesh-energy probe must keep reporting a reversal as a reversal.

Audit 5.24: ax at 0.8 / 0.9 / 1.0 mm stores 488.730 / 598.064 / 565.738 J at t = 25 s with an
identical capacity inventory (spread 9.6e-8), so the 0.9 mm bump is an energy-input effect that
exists before chemistry.  These legs pin the shape of that reading so a later "smoothing" of the
tool cannot quietly turn the reversal into a trend.
"""


from tests.harness import add_path

add_path("scripts", "experiments")

import park6_mesh_energy as me  # noqa: E402

# t = 25 s, measured (scripts/experiments/park6_mesh_energy.py).
AT_25 = [
    {"label": "ax:1.0mm", "dx": 1.0e-3, "t": 25.0007, "E": 565.738, "C_tot": 9.73000,
     "V_solid": 5.1481e-06, "Ts_bar": 363.14},
    {"label": "ax:0.9mm", "dx": 9.0e-4, "t": 25.0007, "E": 598.064, "C_tot": 9.73000,
     "V_solid": 5.1481e-06, "Ts_bar": 366.47},
    {"label": "ax:0.8mm", "dx": 8.0e-4, "t": 25.0007, "E": 488.730, "C_tot": 9.73000,
     "V_solid": 5.1481e-06, "Ts_bar": 355.23},
]
# t = 150 s, measured: the 0.9 mm leg has converted more, so its capacity is lower.
AT_150 = [
    {"label": "ax:1.0mm", "dx": 1.0e-3, "t": 150.0686, "E": 2457.506, "C_tot": 9.36663,
     "V_solid": 4.9864e-06, "Ts_bar": 567.37},
    {"label": "ax:0.9mm", "dx": 9.0e-4, "t": 150.0686, "E": 2457.622, "C_tot": 9.16735,
     "V_solid": 4.8924e-06, "Ts_bar": 573.08},
    {"label": "ax:0.8mm", "dx": 8.0e-4, "t": 150.0686, "E": 2319.546, "C_tot": 9.61123,
     "V_solid": 5.0975e-06, "Ts_bar": 546.34},
]


def test_the_25s_energy_reverses_before_any_chemistry():
    """The middle leg stores more energy than both neighbours while capacity is identical."""
    hit = me.reversal(AT_25, "E")
    assert hit is not None
    _, d_left, d_right = hit
    assert abs(d_left - 32.326) < 0.01, d_left
    assert abs(d_right - 109.334) < 0.01, d_right
    assert me.capacity_spread(AT_25) < me.CAP_REL_TOL


def test_the_150s_capacity_is_no_longer_identical():
    """By 150 s the 0.9 mm leg has consumed more solid, so Ts_bar reverses while E does not."""
    assert me.capacity_spread(AT_150) > me.CAP_REL_TOL
    assert me.reversal(AT_150, "E") is None
    assert me.reversal(AT_150, "Ts_bar") is not None


def test_a_monotonic_series_is_not_reported_as_a_reversal():
    """A real trend must not be dressed up as a reversal (the guard has to cut both ways)."""
    rising = [dict(r, E=100.0 + 50.0 * i) for i, r in enumerate(AT_25)]
    assert me.reversal(rising, "E") is None
    falling = [dict(r, Ts_bar=400.0 - 20.0 * i) for i, r in enumerate(AT_25)]
    assert me.reversal(falling, "Ts_bar") is None


def test_a_sub_floor_wobble_is_not_a_reversal():
    """Rounding noise must not manufacture a reversal (0.02 K is below the 0.05 K floor)."""
    wobble = [dict(r, Ts_bar=360.0) for r in AT_25]
    wobble[1]["Ts_bar"] = 360.02
    assert me.reversal(wobble, "Ts_bar") is None


def test_a_checkpoint_time_answers_the_nearest_round_request():
    """Checkpoint times are f32 (150.0686), so equality would silently drop every sample."""
    assert me.matches(150.0686, 150.0)
    assert me.matches(25.0007, 25.0)
    assert not me.matches(125.0442, 150.0)


def test_the_table_prints_the_two_columns_that_carry_the_argument():
    text = me.format_table(AT_25)
    assert text.splitlines()[0].split() == ["leg", "dx[mm]", "E[J]", "C_tot", "V_solid", "Ts_bar"]
    assert "ax:0.9mm" in text and "598.064" in text and "9.73000" in text


# Radiation off, measured (scripts/experiments/park6_mesh_energy.py --leg nr...): the reversal
# survives and is larger relative to the input, so radiation is not the carrier.
AT_25_NORAD = [
    {"label": "nr1.0", "dx": 1.0e-3, "t": 25.0007, "E": 318.800, "C_tot": 9.73000,
     "V_solid": 5.1481e-06, "Ts_bar": 337.76},
    {"label": "nr0.9", "dx": 9.0e-4, "t": 25.0007, "E": 355.831, "C_tot": 9.73000,
     "V_solid": 5.1481e-06, "Ts_bar": 341.57},
    {"label": "nr0.8", "dx": 8.0e-4, "t": 25.0007, "E": 243.399, "C_tot": 9.73000,
     "V_solid": 5.1481e-06, "Ts_bar": 330.02},
]


def test_the_reversal_survives_with_radiation_off():
    """Radiation-off still reverses (+37.032 J, +112.432 J) and gains share: not the carrier."""
    hit = me.reversal(AT_25_NORAD, "E")
    assert hit is not None
    _, d_left, d_right = hit
    assert abs(d_left - 37.031) < 0.01, d_left
    assert abs(d_right - 112.432) < 0.01, d_right
    # Radiation contributes E_on - E_off per leg: the 0.9 leg gains the least of it, so the
    # radiative channel actually opposes the reversal instead of producing it.
    rad = [on["E"] - off["E"] for on, off in zip(AT_25, AT_25_NORAD)]
    assert all(200.0 < r < 300.0 for r in rad), rad
    assert rad[1] < rad[0], rad
