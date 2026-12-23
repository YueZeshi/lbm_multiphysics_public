'''Gates for pricing the conservative conduction fix over a whole leg (audit 5.52).

Role:
    Pins the two face identities the leg pricing rests on. The temperature form moves
    A*flux_D*(C_i - C_j) of unbooked energy across a face, so a zero-capacity-contrast field
    costs nothing and a two-cell step costs exactly that product. The floored conservative
    form leaves A*flux_k*(C_i/Ceff_i - C_j/Ceff_j): zero when the floor is off, growing with the
    floor factor (the floor creates the residual it trades for fewer substeps), and different
    when --floor-k scales the conductivity by the same factor. Also pins the NO TEETH exits.

Callers:
    pytest tests/core/test_conservative_conduction_pricing.py
'''

from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import conservative_conduction_pricing as cp  # noqa: E402


def _leg(shape=(2, 1, 1), dx=1.0, temp=None, cap=None, k=None, active=None, ds=None):
    temp = np.full(shape, 400.0) if temp is None else np.asarray(temp, dtype=np.float64)
    cap = np.ones(shape) if cap is None else np.asarray(cap, dtype=np.float64)
    k = np.ones(shape) if k is None else np.asarray(k, dtype=np.float64)
    active = np.ones(shape, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    ds = np.zeros(shape) if ds is None else np.asarray(ds, dtype=np.float64)
    return {'label': 'syn', 'dx': dx, 'fmt': '3d', 't': 0.0, 'temp': temp,
            'cap': cap, 'k': k, 'active': active, 'ds': ds}


def test_the_temperature_form_moves_exactly_the_capacity_mismatch():
    leg = _leg(temp=[[[500.0]], [[400.0]]], cap=[[[10.0]], [[1000.0]]])
    eff, raised, _ = cp.floored_cap(leg, 0.0), None, None
    eff, raised = eff
    drift, leak = cp.scan(leg, eff)
    # one interior face, A = dx^2, gap = -100 K, harmonic mean of D = k/C on both sides
    d_lo, d_hi = 1.0 / 10.0, 1.0 / 1000.0
    coef = 2.0 * d_lo * d_hi / (d_lo + d_hi)
    expected = 1.0 * (coef * (-100.0) / 1.0) * (10.0 - 1000.0)
    assert drift == pytest.approx(expected, rel=1e-12)
    assert drift != 0.0
    assert leak == 0.0


def test_a_floored_face_leaks_exactly_the_capacity_ratio():
    leg = _leg(temp=[[[500.0]], [[400.0]]], cap=[[[10.0]], [[1000.0]]])
    eff, raised = cp.floored_cap(leg, 0.1)   # ref = 1000 -> eff = [100, 1000]
    assert raised.tolist() == [[[True]], [[False]]]
    assert eff.ravel().tolist() == [100.0, 1000.0]
    _, leak = cp.scan(leg, eff)
    flux = 2.0 * 1.0 * 1.0 / (1.0 + 1.0) * (-100.0) / 1.0
    assert leak == pytest.approx(flux * (10.0 / 100.0 - 1.0), rel=1e-12)
    assert leak > 0.0


def test_a_uniform_capacity_field_costs_nothing():
    rng = np.random.default_rng(7)
    shape = (4, 4, 4)
    temp = 400.0 + 100.0 * rng.random(shape)
    leg = _leg(shape=shape, temp=temp, cap=np.full(shape, 630.0 * 1800.0),
               k=np.full(shape, 0.2), active=np.ones(shape, dtype=bool))
    eff, _ = cp.floored_cap(leg, 3.0e-3)
    drift, leak = cp.scan(leg, eff)
    assert drift == pytest.approx(0.0, abs=1e-9)
    assert leak == pytest.approx(0.0, abs=1e-9)


def test_the_residual_is_zero_without_the_floor_and_nonzero_with_it():
    rng = np.random.default_rng(11)
    shape = (4, 4, 4)
    temp = 400.0 + 100.0 * rng.random(shape)
    cap = 10.0 ** rng.uniform(0.0, 6.0, shape)
    cap[0, 0, 0] = 1.0
    leg = _leg(shape=shape, temp=temp, cap=cap, k=np.full(shape, 0.2),
               active=np.ones(shape, dtype=bool))
    leaks = []
    for factor in (0.0, 1.0e-4, 1.0e-3, 1.0e-2):
        eff, _ = cp.floored_cap(leg, factor)
        _, leak = cp.scan(leg, eff)
        leaks.append(abs(leak))
    # The residual is not monotone in the floor factor: a higher floor pulls more cells up to a
    # common level, which can cancel part of the mismatch. Pin only what the pricing uses -- no
    # floor reproduces the exact conservative form (zero residual), any floor makes it inexact.
    assert leaks[0] == 0.0
    for leak in leaks[1:]:
        assert leak > 0.0


def test_flooring_the_conductivity_too_changes_the_residual():
    leg = _leg(temp=[[[500.0]], [[400.0]]], cap=[[[10.0]], [[1000.0]]])
    eff, _ = cp.floored_cap(leg, 0.1)
    _, leak_c = cp.scan(leg, eff)
    k_eff = leg["k"] * eff / np.maximum(leg["cap"], cp.SMALL)
    _, leak_k = cp.scan(leg, eff, k_eff)
    assert leak_c == pytest.approx(90.0, rel=1e-12)
    assert leak_k == pytest.approx(163.63636363636363, rel=1e-9)
    assert abs(leak_k) > abs(leak_c)


def test_split_spec_reads_the_trailing_format_token():
    assert cp.split_spec("ax=runs/x/ckpt:0.001:ax") == ("ax", "runs/x/ckpt", 0.001, "ax")
    assert cp.split_spec("d=runs/x/ckpt:0.0008") == ("d", "runs/x/ckpt", 0.0008, "3d")


def test_no_legs_names_the_missing_argument(capsys):
    assert cp.main([]) == 2
    out = capsys.readouterr().out
    assert "NO TEETH" in out
    assert "--leg" in out


def test_a_leg_without_frame_pairs_is_no_teeth(tmp_path):
    with pytest.raises(SystemExit) as info:
        cp.probe("empty", str(tmp_path), 0.001, "3d", 3.0e-3, False)
    assert "NO TEETH" in str(info.value)
