"""Gate for the exchange-saturation book (audit 5.55).

The probe decides how much of the 3D/ax "booked exchange" difference is the analytic
saturation factor and how much is cancellation between solid-hotter and gas-hotter cells,
so its wiring (which cells are gated, which sign counts, how net and gross are formed) is
pinned here with hand-built frames.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "experiments" / "exchange_saturation_book.py"
AX_1MM = REPO / "runs" / "_axprobe" / "T783_ax150_eqdepth" / "ckpt"
TD_1MM = REPO / "runs" / "park6_six" / "T783_3d150" / "ckpt"
V_REF, V_SCALE = 250.0, 2050.0


@pytest.fixture(scope="module")
def fx():
    spec = importlib.util.spec_from_file_location("exchange_saturation_book", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _frame(tf_k, ts_k, solid=0.5, rhos=630.0, rho=1.0, surf=1.0, coef=1.0,
           rad=0.0, emit=0.0, tamb=300.0, t=0.0):
    """One synthetic checkpoint in the raw shape cb.load() returns (arrays of (n,1,1))."""
    def arr(v):
        return np.array(v, dtype=np.float64).reshape(-1, 1, 1)
    return {"t": t, "TF_S": arr([(v - V_REF) / V_SCALE for v in np.atleast_1d(tf_k)]),
            "TS_S": arr([(v - V_REF) / V_SCALE for v in np.atleast_1d(ts_k)]),
            "solid": arr(np.atleast_1d(solid)), "rhos": arr(np.atleast_1d(rhos)),
            "rho": arr(np.atleast_1d(rho)), "TS_radiation_surface": arr(np.atleast_1d(rad)),
            "TS_emissivity": arr(np.atleast_1d(emit)), "TS_Tambient": arr(np.atleast_1d(tamb)),
            "TS_exchangeSurface": arr(np.atleast_1d(surf)),
            "TS_exchangeCoef": arr(np.atleast_1d(coef)),
            "wood": None, "intermediate": None, "char": None, "moisture": None}


def test_ratio_branches_are_the_solver_ones(fx):
    """Small a uses the Taylor branch; large a decays like 1/a."""
    tiny = fx.ratio_of(np.array([1e-5]))[0]
    assert abs(tiny - (1 - 0.5e-5 + (1e-5) ** 2 / 6.0)) < 1e-15
    big = fx.ratio_of(np.array([2.0]))[0]
    assert abs(big - (1 - np.exp(-2.0)) / 2.0) < 1e-12
    assert fx.ratio_of(np.array([50.0]))[0] < 0.03


def test_only_gated_cells_exchange_and_the_sign_follows_gas_minus_solid(fx):
    """solid=1, rhos=0 and gas-colder cells must all behave as declared."""
    hot = fx.frame_terms(_frame([500.0], [400.0]), 1.0)
    cold = fx.frame_terms(_frame([400.0], [500.0]), 1.0)
    assert hot["q"] > 0.0 and cold["q"] < 0.0
    # odd in dT, but the capacities are temperature dependent, so the magnitudes agree to ~1e-3
    assert abs(hot["q"] + cold["q"]) < 1e-3 * abs(hot["q"])
    assert fx.frame_terms(_frame([500.0], [400.0], solid=1.0), 1.0)["q"] == 0.0
    assert fx.frame_terms(_frame([500.0], [400.0], rhos=0.0), 1.0)["q"] == 0.0


def test_the_saturation_loss_is_what_the_exponential_holds_back(fx):
    """limit - delivered must be non-negative and grow with the exchange coefficient."""
    small = fx.frame_terms(_frame([500.0], [400.0], coef=1.0), 1.0)
    large = fx.frame_terms(_frame([500.0], [400.0], coef=1.0e7), 1.0)
    for row in (small, large):
        assert row["q_lin"] >= row["q"] >= 0.0
    frac_small = 1.0 - small["q"] / small["q_lin"]
    frac_large = 1.0 - large["q"] / large["q_lin"]
    assert frac_large > 0.9 > frac_small


def test_net_and_gross_part_company_when_cells_disagree(fx):
    """Two cells, one gas-hotter and one solid-hotter: net is a residual of the gross flow."""
    same = fx.frame_terms(_frame([500.0, 500.0], [400.0, 400.0]), 1.0)
    mixed = fx.frame_terms(_frame([500.0, 380.0], [400.0, 420.0]), 1.0)
    assert abs(same["q"] - same["q_abs"]) < 1e-9          # no cancellation
    assert mixed["q"] < mixed["q_abs"] - 1e-9             # cancellation
    assert mixed["warm_cells"] == 1 and same["warm_cells"] == 0


def test_radiation_is_linear_in_emissivity_and_signed_by_the_gap(fx):
    """Radiation algebra is eps*sigma*(S/dx)*(Tamb^4 - Ts^4); the probe must reproduce it."""
    f = fx.frame_terms(_frame([500.0], [400.0], rad=1.0, emit=0.5, tamb=300.0), 1.0)
    expected = 0.5 * 5.67e-8 * 1.0 * (300.0 ** 4 - 400.0 ** 4)
    assert abs(f["rad"] - expected) < 1e-9


def test_net_gross_is_zero_when_the_two_cells_cancel(fx):
    """Equal and opposite cells: the net is zero while the gross doubles."""
    one = fx.frame_terms(_frame([500.0], [400.0]), 1.0)
    pair = fx.frame_terms(_frame([500.0, 420.0], [400.0, 520.0]), 1.0)
    assert abs(pair["q"]) < 1e-2 * one["q"]          # near-perfect cancellation
    assert abs(pair["q_abs"] - 2.0 * one["q"]) < 1e-2 * one["q"]


def test_split_spec_survives_a_windows_drive_letter(fx):
    """The --leg parser must not eat the D: of an absolute path."""
    label, root, dx, fmt = fx.split_spec(r"ax=D:\tmp\run:0.0008:ax")
    assert label == "ax" and dx == 0.0008 and fmt == "ax"
    assert str(root).endswith("run")
    assert fx.split_spec("3d=runs/x:0.001")[3] == "3d"


def test_missing_arguments_are_no_teeth(fx, capsys):
    assert fx.main([]) == 2
    assert "NO TEETH" in capsys.readouterr().out


@pytest.mark.skipif(not (AX_1MM.is_dir() and TD_1MM.is_dir()), reason="archived 1.0 mm legs absent")
def test_the_real_pair_reproduces_the_audit_numbers(fx):
    """The archived 1.0 mm pair must still read 0.710 booked, 0.746 limit, 89.2/73.1 net/gross."""
    ax = fx.leg("ax=" + str(AX_1MM) + ":0.001:ax")
    td = fx.leg("3d=" + str(TD_1MM) + ":0.001:3d")
    text = chr(10).join(fx.report([ax, td]))
    assert "3D/ax booked 0.710" in text and "limit 0.746" in text, text
    assert "net/gross  89.2 %" in text and "net/gross  73.1 %" in text, text
    assert "5263 of 10138 gate cells solid-hotter" in text, text
    assert "net/gross  61.7 %" in text, text
    assert "intensity   1.342 W per h*V" in text, text


AX_879 = REPO / "runs" / "_axprobe" / "T879_ax150_satbook" / "ckpt"
TD_879 = REPO / "runs" / "park6_long" / "T879_3d300"


@pytest.mark.slow
@pytest.mark.skipif(not (AX_879.is_dir() and TD_879.is_dir()), reason="879 K book legs absent")
def test_the_879_k_pair_flips_the_structure(fx):
    """At 879 K both formats have the solid hotter over most of the contact area (audit 5.56)."""
    ax = fx.leg("ax879=" + str(AX_879) + ":0.001:ax", (0.0, 151.0))
    td = fx.leg("3d879=" + str(TD_879) + ":0.001:3d", (0.0, 151.0))
    text = chr(10).join(fx.report([ax, td]))
    assert "167 of 278 gate cells solid-hotter, carrying  71.0 % of h*V" in text, text
    assert "8183 of 10138 gate cells solid-hotter, carrying  78.4 % of h*V" in text, text
    assert "intensity   5.205" in text and "intensity   4.034" in text, text
