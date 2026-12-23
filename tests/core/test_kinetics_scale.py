"""Role: pin the magnitudes of the park6 kinetic set as configured, so the arithmetic
published in audit 5.249 (k1 = 4.7 /s at 826 K, 0.097 /s at 700 K, 9.6e-5 /s at 550 K)
cannot drift with later config edits.

Callers: pytest only.
"""

import io
import math

import pytest
import yaml

CFG = "configs/park6_3d_2026-11-01/parity/T879_r9_ax150_band1p0_p20p4.yaml"
R_GAS = 8.314462618
EXPECT = {
    "R1_wood_to_tar": (1.08e10, 148000.0, 80000.0),
    "R2_wood_to_syngas": (4.38e9, 152700.0, 80000.0),
    "R3_wood_to_intermediate": (3.75e6, 111700.0, 80000.0),
    "R4_intermediate_to_char": (1.38e10, 161000.0, -300000.0),
    "R5_tar_to_char": (1.0e5, 108000.0, -42000.0),
    "R6_tar_to_syngas": (4.28e6, 108000.0, -42000.0),
    "D0_drying": (13.6, 24100.0, 2260000.0),
}


def _reactions():
    d = yaml.safe_load(io.open(CFG, encoding="utf-8"))
    rxns = d["chemicalProperties"]["reactions"]
    assert isinstance(rxns, list) and len(rxns) >= 7, "config must list the park6 set + drying"
    return {r["name"]: r for r in rxns}


def test_config_carries_the_published_constants():
    got = _reactions()
    for name, (A, Ea, dH) in EXPECT.items():
        assert name in got, name
        rc = got[name]["rate-constant"]
        assert rc["A"] == pytest.approx(A, rel=1e-12), name
        assert rc["Ea"] == pytest.approx(Ea, rel=1e-12), name
        assert rc["b"] == 0.0, name
        assert got[name]["deltaH"] == pytest.approx(dH, rel=1e-12), name


def _k(A, Ea, T):
    return A * math.exp(-Ea / (R_GAS * T))


def test_surface_temperature_rate_is_of_order_one_per_second():
    got = _reactions()
    k1 = _k(1.08e10, 148000.0, 826.0)
    assert 4.5 < k1 < 4.9, k1
    total = k1
    for name in ("R2_wood_to_syngas", "R3_wood_to_intermediate"):
        rc = got[name]["rate-constant"]
        total += _k(rc["A"], rc["Ea"], 826.0)
    t90 = -math.log(0.1) / total
    assert t90 < 2.0, t90


def test_core_radius_rate_is_negligible():
    k1 = _k(1.08e10, 148000.0, 550.0)
    assert 5e-5 < k1 < 2e-4, k1
    assert _k(1.08e10, 148000.0, 700.0) == pytest.approx(0.097, abs=3e-3)


def test_the_three_wood_sinks_sum_to_the_700k_rate():
    got = _reactions()
    total = 0.0
    for name in ("R1_wood_to_tar", "R2_wood_to_syngas", "R3_wood_to_intermediate"):
        rc = got[name]["rate-constant"]
        total += _k(rc["A"], rc["Ea"], 700.0)
    assert total == pytest.approx(0.132, abs=0.004), total


def test_integer_rate_constant_is_coerced_to_float():
    """A YAML A written as an int (4_320_000_000) must not reach Taichi as i32."""
    from LBM.config._config_loader import _load_input_reactions

    class _FakeLb:
        def __init__(self):
            self.calls = []

        def add_reaction(self, equation, A, Ea, b, **kw):
            self.calls.append((equation, A, Ea, b))

    lb = _FakeLb()
    _load_input_reactions(
        {
            "reactions": [
                {
                    "name": "big",
                    "equation": "wood => tar",
                    "rate-constant": {"A": 4320000000, "b": 0, "Ea": 148000},
                    "deltaH": 80000.0,
                    "unit": "mass-based",
                    "kinetics": "mass-based",
                }
            ]
        },
        lb,
        type("L", (), {"info": staticmethod(lambda *a, **k: None)})(),
    )
    assert len(lb.calls) == 1, lb.calls
    _, A, Ea, b = lb.calls[0]
    assert isinstance(A, float) and A == 4320000000.0, (type(A), A)
    assert isinstance(Ea, float) and isinstance(b, float), (type(Ea), type(b))
