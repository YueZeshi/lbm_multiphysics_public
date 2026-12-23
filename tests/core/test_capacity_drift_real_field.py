"""Gates for the real-field capacity-drift probe (audit 5.50, AGENTS L23).

Role:
    Pins the algebra of scripts/experiments/capacity_drift_on_real_field.py: the temperature-form
    scalar operator moves T and therefore cannot conserve sum(C*T) when C varies, while the
    conservative face-flux form does; the per-face identity that predicts the drift is exact; and
    on a real park6 checkpoint the temperature form invents several joules per simulated second.

Callers:
    make test-fast (the synthetic legs); pytest -m slow adds nothing here, the real-field leg is
    skipped when the dense 5 s campaign legs are not on disk.
"""

from __future__ import annotations

import importlib.util
import math
import pathlib

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "capacity_drift_on_real_field.py"
AX_CKPT = REPO / "runs" / "_dens" / "T783_ax5s" / "ckpt" / "step_0002000.npz"


def _probe():
    spec = importlib.util.spec_from_file_location("capacity_drift_real_field", PROBE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _leg(cold_dense=True, ratio=10.0, n=8, dx=1e-3, k=0.2, t_hot=345.0, t_cold=305.0):
    """Linear temperature ramp along axis 0, a capacity step halfway along the same axis."""
    x = np.arange(n, dtype=np.float64)
    temp = np.broadcast_to((t_cold + (t_hot - t_cold) * x / (n - 1))[:, None, None], (n, 1, 1)).copy()
    dense = 1.0e6
    light = dense / ratio
    cold_side = x < n // 2
    if cold_dense:
        cap = np.where(cold_side, dense, light)[:, None, None]
    else:
        cap = np.where(cold_side, light, dense)[:, None, None]
    return {
        "label": "synthetic",
        "dx": dx,
        "fmt": "3d",
        "t": 0.0,
        "temp": temp,
        "cap": np.broadcast_to(cap, temp.shape).copy(),
        "k": np.full(temp.shape, k),
        "active": np.ones(temp.shape, dtype=bool),
    }


def test_face_identity_predicts_the_energy_the_temperature_form_invents():
    mod = _probe()
    leg = _leg()
    rate, face_rate, _ = mod.rate_of(leg, leg["temp"], "temp")
    vol, _areas = mod.geometry(leg, leg["temp"])
    direct = float((leg["cap"] * (mod.DT * rate) * vol).sum())
    assert abs(direct - mod.DT * face_rate) <= 1e-12 * max(abs(direct), 1.0)
    assert direct > 0.0, "cold side dense must invent energy, got " + repr(direct)


def test_the_mirror_image_invents_the_opposite_amount():
    mod = _probe()
    a = _leg(cold_dense=True)
    b = _leg(cold_dense=False)
    _r, fa, _ = mod.rate_of(a, a["temp"], "temp")
    _r, fb, _ = mod.rate_of(b, b["temp"], "temp")
    assert fa > 0.0 and fb < 0.0
    assert abs(fa + fb) <= 1e-9 * max(abs(fa), 1.0)


def test_the_conservative_form_moves_no_energy():
    mod = _probe()
    row = mod.probe(_leg(), 40)
    assert abs(row["fv"]["drift"]) <= 1e-10 * abs(row["e0"])
    assert abs(row["temp"]["drift"]) > 1e-6


def test_substeps_needed_is_the_explicit_stability_limit_rounded_up():
    mod = _probe()
    leg = _leg(ratio=100.0, dx=1e-4)
    d_max = float((leg["k"] / leg["cap"]).max())
    expect = max(1, int(math.ceil(6.0 * d_max * mod.DT / leg["dx"] ** 2 * 1.1)))
    assert mod.substeps_needed(leg) == expect
    assert expect > 10, "the fixture must be stiff enough to exercise the sub-stepping"


@pytest.mark.skipif(not AX_CKPT.exists(), reason="dense 5 s ax leg not on disk")
def test_the_real_park6_field_invents_joules_it_never_booked():
    mod = _probe()
    leg = mod.load_leg(f"ax={AX_CKPT}:0.001:ax")
    row = mod.probe(leg, 200)
    secs = row["steps"] * row["dt"]
    rate = row["temp"]["drift"] / secs
    assert rate > 2.0, f"temperature form only invents {rate:.3f} J/s"
    assert abs(row["fv"]["drift"]) <= 1e-9
    ident = row["temp"]["ident_total"] / secs
    assert abs(ident - rate) <= 1e-9 * abs(rate), f"identity {ident:.6f} vs drift {rate:.6f} J/s"
    share = 100.0 * row["temp"]["face_big"] / row["temp"]["face_rate"]
    assert share > 60.0, f"only {share:.1f} % of the drift rides on the >2x faces"
    assert row["dv"]["max"] > 3.0, f"temp-vs-fv only differs by {row['dv']['max']:.2f} K"
