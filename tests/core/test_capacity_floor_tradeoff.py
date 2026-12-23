'''Gates for the capacity floor that makes the conservative solid conduction operator affordable.

Role:
    Pins the three claims audit 5.51 rests on: the floor only raises cells that sit below it;
    the substep count follows the explicit stability limit 6*k/(C*dx^2)*dt <= 1 / 1.1; a floored
    face leaks exactly A*q*(C_i/C_eff_i - C_j/C_eff_j) and nothing else, so the enthalpy the
    floored arm conserves is sum(C_eff*T) while the physical book sees only that leak. The real
    leg leg (3D 1.0 mm, worst cell C = 38 J/(m3 K)) is where 89 substeps turn into 3 at
    f = 1e-3, which is the number the implementation has to live with.

Callers:
    pytest tests/core/test_capacity_floor_tradeoff.py
    pytest -m slow tests/core/test_capacity_floor_tradeoff.py
'''

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts", "experiments")

import capacity_floor_tradeoff as cf  # noqa: E402

LEG_3D = REPO / 'runs' / '_dens' / 'T783_3d5s' / 'ckpt' / 'step_0002000.npz'
LEG_AX = REPO / 'runs' / '_dens' / 'T783_ax5s' / 'ckpt' / 'step_0002000.npz'


def _leg(shape=(2, 1, 1), dx=1.0, temp=None, cap=None, k=None, active=None):
    n = int(np.prod(shape))
    temp = np.full(shape, 400.0) if temp is None else np.asarray(temp, dtype=np.float64)
    cap = np.ones(shape) if cap is None else np.asarray(cap, dtype=np.float64)
    k = np.ones(shape) if k is None else np.asarray(k, dtype=np.float64)
    active = np.ones(shape, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    return {'label': 'syn', 'dx': dx, 'fmt': '3d', 't': 0.0, 'temp': temp,
            'cap': cap, 'k': k, 'active': active, 'cells': n}


def test_the_floor_only_raises_cells_below_it_and_is_monotone():
    cap = np.array([1.0e2, 1.0e6, 5.0e4])
    ref = 1.0e6
    same = cf.floor_capacity(cap, ref, 0.0)
    assert np.array_equal(same, cap)
    low = cf.floor_capacity(cap, ref, 0.01)
    assert low[0] == pytest.approx(1.0e4)
    assert low[1] == pytest.approx(1.0e6)
    assert low[2] == pytest.approx(5.0e4)
    raised = [int((cf.floor_capacity(cap, ref, f) > cap * (1.0 + 1e-12)).sum())
              for f in cf.FACTORS]
    assert raised == sorted(raised), raised
    assert raised[0] == 0 and raised[-1] == 2, raised


def test_substeps_follow_the_explicit_stability_limit():
    leg = _leg()
    got = cf.substeps_for(leg['cap'], leg['k'], leg['active'], leg['dx'], dt=1.0)
    assert got == 7, got
    tiny = cf.substeps_for(leg['cap'], leg['k'], leg['active'], leg['dx'], dt=1.0e-4)
    assert tiny == 1, tiny
    stiff = _leg(cap=np.full((2, 1, 1), 0.1), shape=(2, 1, 1))
    assert cf.substeps_for(stiff['cap'], stiff['k'], stiff['active'], 1.0, dt=1.0) == 66
    floored = cf.floor_capacity(stiff['cap'], 1.0, 10.0)
    assert floored[0, 0, 0] == pytest.approx(10.0)
    assert cf.substeps_for(floored, stiff['k'], stiff['active'], 1.0, dt=1.0) == 1


def test_a_floored_face_leaks_exactly_the_capacity_ratio():
    leg = _leg(temp=[[[400.0]], [[500.0]]], cap=[[[10.0]], [[1000.0]]],
              k=[[[1.0]], [[1.0]]], shape=(2, 1, 1))
    exact, leak_exact = cf.rate_floored(leg, leg['temp'], leg['cap'])
    assert leak_exact == pytest.approx(0.0, abs=1e-12)
    assert exact[0, 0, 0] == pytest.approx(10.0)
    assert exact[1, 0, 0] == pytest.approx(-0.1)
    assert float((leg['cap'] * exact).sum()) == pytest.approx(0.0, abs=1e-9)
    floored = cf.floor_capacity(leg['cap'], 1000.0, 0.1)
    assert floored[0, 0, 0] == pytest.approx(100.0)
    rate, leak = cf.rate_floored(leg, leg['temp'], floored)
    assert rate[0, 0, 0] == pytest.approx(1.0)
    assert leak == pytest.approx(-90.0)
    physical = float((leg['cap'] * rate).sum())
    assert physical == pytest.approx(leak), (physical, leak)
    conserved = float((floored * rate).sum())
    assert conserved == pytest.approx(0.0, abs=1e-9)


def test_the_floored_arm_conserves_the_floored_enthalpy_over_many_steps():
    leg = _leg(temp=[[[400.0]], [[500.0]]], cap=[[[10.0]], [[1000.0]]],
              k=[[[1.0]], [[1.0]]], shape=(2, 1, 1))
    floored = cf.floor_capacity(leg['cap'], 1000.0, 0.1)
    e0 = cf.energy_with(leg, leg['temp'], floored)
    temp, leak = cf.run_arm(leg, floored, 400, 1, dt=1.0e-4)
    e1 = cf.energy_with(leg, temp, floored)
    assert abs(e1 - e0) <= 1.0e-9 * max(abs(e0), 1.0)
    assert leak != 0.0


def test_no_legs_names_the_missing_argument(capsys):
    assert cf.main([]) == 2
    out = capsys.readouterr().out
    assert 'NO TEETH' in out and '--leg' in out


@pytest.mark.skipif(not LEG_AX.exists(), reason='ax dense 5 s leg not on disk')
def test_the_ax_leg_needs_no_substeps_and_the_floor_stays_cheap():
    row = cf.probe(cf.cd.load_leg('ax=%s:%s:ax' % (LEG_AX, '0.001')), 250)
    assert row['base_sub'] == 1
    first = row['rows'][0]
    assert first['n_sub'] == 1 and first['dv_max_all'] == 0.0
    last = row['rows'][-1]
    assert last['floored'] > 0, 'the floor at 10 % of C_max must raise at least one cell'
    assert last['leak'] == pytest.approx(last['e_phys'], abs=1e-9)
    assert last['dv_max_all'] < 5.0, last


@pytest.mark.slow
@pytest.mark.skipif(not LEG_3D.exists(), reason='3D dense 5 s leg not on disk')
def test_the_3d_worst_cell_pays_89_substeps_and_a_floor_buys_them_back():
    leg = cf.cd.load_leg('3d=%s:%s:3d' % (LEG_3D, '0.001'))
    row = cf.probe(leg, 1, factors=(0.0, 1.0e-3, 3.0e-3), heavy_share=0.1)
    assert row['base_sub'] == 89, row['base_sub']
    got = [r['n_sub'] for r in row['rows']]
    assert got == [89, 3, 1], got
    assert row['rows'][0]['dv_max_all'] == 0.0
    cheap = row['rows'][2]
    assert cheap['floored'] > 100, cheap
    assert cheap['dv_max_heavy'] < 0.1, cheap
    assert abs(cheap['leak']) < 1.0e-3, cheap
