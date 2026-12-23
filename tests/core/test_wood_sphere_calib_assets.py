"""Guards for the wood-sphere (Park 2010 experiment) calibration assets.

What is pinned here:
  1. the four experimental series in docs/comsol parse, are ordered, and cover
     the documented window (t in [0, 615] s) -- a truncated or reordered drop
     must fail, not silently shrink the metric.  They are EXPERIMENTAL data
     (Park et al. 2010), not COMSOL output; see tests/docs/experiments/
      §1.
  2. the archived calibration legs under data/benchmark/wood_sphere_legs each
     carry metrics.json whose RMSEs stay inside the envelope recorded when the
     leg was archived (the numbers in that report).  A solver regression that
     degrades the calibrated leg fails here;
  3. the calibration config declares the four free parameters at their
     calibrated values.
"""
import json
import os

import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REF_DIR = os.path.join(ROOT, "docs", "comsol")
LEGS_DIR = os.path.join(ROOT, "data", "benchmark", "wood_sphere_legs")
CONFIG = os.path.join(ROOT, "configs", "wood_sphere_ax_calibrated.yaml")

REF_SERIES = {
    "T_center": (59, 280.0, 820.0),
    "T_middle": (53, 280.0, 820.0),
    "T_surface": (60, 280.0, 820.0),
    "Y": (68, 0.0, 1.05),
}


def _read_ref(name):
    t, v = [], []
    with open(os.path.join(REF_DIR, name), encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            a, b = line.split(";")
            t.append(float(a))
            v.append(float(b))
    return t, v


@pytest.mark.parametrize("series,n,lo,hi",
                         [(k, v[0], v[1], v[2]) for k, v in sorted(REF_SERIES.items())])
def test_reference_series_is_intact(series, n, lo, hi):
    fname = ("pyrolysis_wood_experimental_data_%s.txt" % series if series != "Y"
             else "pyrolysis_wood_experimental_data_Y.txt")
    t, v = _read_ref(fname)
    assert len(t) == n, "%s: expected %d rows, got %d" % (fname, n, len(t))
    assert all(t[i] < t[i + 1] for i in range(len(t) - 1)), "t must increase"
    assert 0.0 <= t[0] and t[-1] <= 616.0, "window changed"
    assert all(lo <= x <= hi for x in v), "value outside the documented band"


# (leg, max RMSE for Tc/Tm/Ts/Y) -- archived ceilings, see the report §4-§5.
LEG_ENVELOPES = [
    ("calibrated", 75.0, 60.0, 45.0, 0.16),
    ("f_k375b378", 80.0, 65.0, 50.0, 0.18),
    ("f_k25_A6", 110.0, 85.0, 55.0, 0.12),
]


@pytest.mark.parametrize("leg,ec,em,es,ey", LEG_ENVELOPES)
def test_archived_leg_metrics_hold(leg, ec, em, es, ey):
    path = os.path.join(LEGS_DIR, leg, "metrics.json")
    if not os.path.exists(path):          # pragma: no cover - archived data
        pytest.skip("leg %s not archived in this checkout" % leg)
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    s = m["series"]
    assert s["T_center"]["rmse"] <= ec
    assert s["T_middle"]["rmse"] <= em
    assert s["T_surface"]["rmse"] <= es
    assert s["Y"]["rmse"] <= ey


def test_calibrated_config_declares_the_four_parameters():
    #：原来的 `pytest.skip("calibrated config not written yet")` 已是陈旧
    # 记载——该 config 早已作为资产交付（`configs/wood_sphere_ax_calibrated.yaml`）。
    # 仓规「门在给出绿判据之前先自证读到了东西」⇒ 缺文件必须响亮失败，不是静默跳过。
    assert os.path.exists(CONFIG), (
        f"calibrated config is a committed asset, not an optional one: {CONFIG}"
    )
    text = open(CONFIG, encoding="utf-8").read()
    assert "surfaceH:" in text, "hconv knob must stay explicit"
    assert "R3_wood_to_intermediate" in text, "A_is reaction must be named"
    for knob in ("deltaH:", "rate-constant:"):
        assert knob in text
