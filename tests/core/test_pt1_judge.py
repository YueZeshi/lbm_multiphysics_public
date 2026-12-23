"""P-T1 judge teeth: the 3D transfer judge must recompute its prediction and fire its falsifiers.

Role:
    Guards scripts/experiments/pt1_judge.py: the registered prediction must equal
    BASE_3D + INC_AX (not a copy), the three falsifiers (A surface, B mass, C centre) must
    fire on out-of-band inputs and stay silent at the registered prediction point, and the
    probe reader must skip the banner/header and reach NO TEETH on an empty CSV.
Callers:
    make test-fast / make test-affected.
"""

import importlib.util
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
JUDGE = ROOT / "scripts" / "experiments" / "pt1_judge.py"


def _load():
    spec = importlib.util.spec_from_file_location("pt1_judge", JUDGE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pt1_judge"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def judge():
    assert JUDGE.exists(), "pt1_judge.py disappeared"
    return _load()


def test_prediction_is_recomputed_not_copied(judge):
    """The prediction must follow from BASE_3D + INC_AX (design 8.76.48.2)."""
    pred = judge.predict()
    assert set(pred) == {"surface", "centre", "m", "x"}
    assert pred["surface"] == pytest.approx(836.178, abs=1e-6)
    assert pred["centre"] == pytest.approx(526.606, abs=1e-6)
    assert pred["m"] == pytest.approx(0.49132, abs=1e-9)
    assert pred["x"] == pytest.approx(63.85, abs=1e-6)
    # the registered bands and the anchor set must agree with the design numbers
    assert judge.BAND_PRED == {"surface": 12.0, "centre": 10.0, "m": 0.02, "x": 3.0}
    assert judge.ANCHOR == {"surface": 826.000, "centre": 530.000, "m": 0.4613, "x": 85.628}
    assert judge.FALSIFIER == {"A": 15.0, "B": 0.44, "C": 12.0}


def test_falsifiers_silent_at_the_registered_point(judge):
    pred = judge.predict()
    verdict, fired, rows = judge.judge(pred["surface"], pred["centre"], pred["m"], pred["x"])
    assert fired == []
    assert verdict == "CONFIRMED"
    assert len(rows) == 4
    assert all(not hit for *_, hit in rows)


def test_falsifier_A_fires_on_a_hot_surface(judge):
    pred = judge.predict()
    verdict, fired, _ = judge.judge(pred["surface"] + 16.0, pred["centre"], pred["m"], pred["x"])
    assert fired == ["A"]
    assert verdict == "NOT-TRANSFERABLE(A)"


def test_falsifier_B_fires_on_a_frozen_drying_chain(judge):
    pred = judge.predict()
    verdict, fired, _ = judge.judge(pred["surface"], pred["centre"], 0.43, pred["x"])
    assert fired == ["B"]
    assert verdict == "NOT-TRANSFERABLE(B)"


def test_falsifier_C_fires_on_a_moved_centre(judge):
    pred = judge.predict()
    verdict, fired, _ = judge.judge(pred["surface"], pred["centre"] + 13.0, pred["m"], pred["x"])
    assert fired == ["C"]
    assert verdict == "NOT-TRANSFERABLE(C)"


def test_probe_reader_skips_banner_and_header(judge, tmp_path):
    p = tmp_path / "TS_surface_point.csv"
    p.write_text(
        "# banner line\n"
        "t (s),TS_surface (K)\n"
        "0.000000e+00,3.050000e+02\n"
        "1.000000e+00,3.900000e+02\n"
        "1.500000e+02,8.267340e+02\n",
        encoding="utf-8",
    )
    rows = judge.read_probe(str(p))
    assert rows == [(0.0, 305.0), (1.0, 390.0), (150.0, 826.734)]
    got = judge.at(rows)
    assert got is not None and got[0] == pytest.approx(150.0)
    assert got[1] == pytest.approx(826.734)


def test_probe_reader_without_the_target_time_returns_none(judge, tmp_path):
    p = tmp_path / "TS_surface_point.csv"
    p.write_text("# banner\n t, T\n0,305\n10,510\n", encoding="utf-8")
    rows = judge.read_probe(str(p))
    assert judge.at(rows) is None


def test_missing_probe_is_no_teeth(judge, tmp_path):
    with pytest.raises(SystemExit) as exc:
        judge.read_probe(str(tmp_path / "nope.csv"))
    assert exc.value.code == 2


def test_empty_probe_is_no_teeth(judge, tmp_path):
    p = tmp_path / "x.csv"
    io.open(p, "w", encoding="utf-8").write("# banner only\n")
    with pytest.raises(SystemExit) as exc:
        judge.read_probe(str(p))
    assert exc.value.code == 2


def test_judge_source_keeps_its_verdict_words():
    src = JUDGE.read_text(encoding="utf-8")
    for token in ("NO TEETH", "CONFIRMED", "NOT-TRANSFERABLE", "design 8.76.48"):
        assert token in src, "judge lost %r" % token


def test_main_prints_every_row_without_crashing(judge, tmp_path, monkeypatch, capsys):
    """End-to-end gate for the reporting path: a full table must print all four rows.

    Regression: the row loop once carried a "del names" line, so main() raised
    UnboundLocalError on the second row and printed only surface/centre before dying.
    """
    leg = tmp_path / "leg"
    (leg / "T879").mkdir(parents=True)
    for name, val in (("TS_surface_point.csv", 836.178), ("TS_center_point.csv", 526.606)):
        (leg / "T879" / name).write_text(
            "# banner\nt (s),value\n150.0,%r\n" % val, encoding="utf-8")

    class _FakeHist:
        pass

    hist = [(0.0, None, {"wood": 1.0, "char": 0.0}), (150.0, None, {"wood": 0.365, "char": 0.5})]
    monkeypatch.setattr(judge.smh, "history", lambda leg, dx, fmt: hist)
    code = judge.main(["--leg", str(leg), "--dx", "0.001", "--fmt", "3d"])
    out = capsys.readouterr().out
    for label in ("surface 150 s", "centre 150 s", "m/m0", "X_wood"):
        assert label in out, "%s missing from the table" % label
    assert "VERDICT: CONFIRMED" in out
    assert code == 0
