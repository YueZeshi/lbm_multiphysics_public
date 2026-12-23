"""The arm judges must keep their teeth and their sign convention.

Role:
    Guards scripts/experiments/k2_judge.py, wz_judge.py and ga2_judge.py: all must print the
    d = ours - reference sign line, must reach NO TEETH when a frame is missing,
    must keep the base-reproduction check that proved the instrument on co05
    (k2: mixture ratio band 1.8-2.2; wz: the 546.28 K pore-gas shell of audit
    5.177 within 1 K), and must emit a mechanical verdict word.
Callers:
    make test-fast / make test-affected; the judges themselves are run by the
    operator against run data that is not in the repo.
"""

from pathlib import Path

import pytest

JUDGES = {
    "k2_judge.py": ("1.8 <= ratio <= 2.2", "SUPPORTED", "NO TEETH"),
    "wz_judge.py": ("GAS_SHELL_CO05", "CONFIRMED", "NO TEETH"),
    "ga2_judge.py": ("ANCHOR_D = (25.40, 31.20, -12.38)", "FAIL-BY-TIMING", "NO TEETH"),
    "kr_judge.py": ("K_RATIO = 1.667", "ADOPTABLE", "NO TEETH"),
    "dh_judge.py": ("REF_CHAR_PCT = 14.348", "ISOLATED", "NO TEETH"),
    "r9_judge.py": ("BASE_SURF = 799.055", "CONFIRMED", "NO TEETH"),
    "kdh_judge.py": ("REF_X_MASS_PP = 42.53", "ADOPTABLE", "NO TEETH"),
}


def _source(name):
    path = Path(__file__).resolve().parents[2] / "scripts" / "experiments" / name
    assert path.exists(), "judge %s disappeared" % name
    return path.read_text(encoding="utf-8")


def test_judge_teeth_scan_reads_files():
    """Activity leg: a scan over zero files is NO TEETH, not a pass."""
    found = [n for n in JUDGES if _source(n)]
    assert len(found) == len(JUDGES) >= 2


@pytest.mark.parametrize("name", sorted(JUDGES))
def test_judge_has_sign_convention(name):
    src = _source(name)
    assert "d = ours - reference" in src, "%s lost the sign line" % name
    assert "DELTA = arm - base" in src, "%s lost the delta convention" % name


@pytest.mark.parametrize("name", sorted(JUDGES))
def test_judge_has_teeth_and_verdict(name):
    src = _source(name)
    anchor, verdict, no_teeth = JUDGES[name]
    assert "no_teeth(" in src, "%s cannot reach NO TEETH" % name
    assert anchor in src, "%s lost its base-reproduction anchor %r" % (name, anchor)
    assert verdict in src, "%s lost the %s verdict word" % (name, verdict)


def test_ga2_saturation_threshold_matches_design():
    """The 31.2 K saturation line is pre-registered text, not a knob in the tool."""
    src = _source("ga2_judge.py")
    doc = (Path(__file__).resolve().parents[2] / "docs" / "design"
           / "acceptance_rescoping_2026-11-23.md").read_text(encoding="utf-8")
    assert "+31.2" in doc, "design 8.56.7 lost the saturation line"
    assert "31.2," in src, "ga2_judge drifted from the 31.2 K line"
    assert "--d50-pass" in src, "ga2_judge lost the pass threshold"


def test_wz_shell_constant_matches_audit():
    """The 546.28 K of audit 5.177 is the instrument baseline; it must not drift."""
    src = _source("wz_judge.py")
    assert "GAS_SHELL_CO05 = 546.28" in src
    assert "--shell-tol" in src


def test_kr_ratio_matches_the_reference_conductivities():
    """KR is a parity arm: its k ratio must come from the reference file, not a fit."""
    src = _source("kr_judge.py")
    assert '"wood": 0.341' in src and '"intermediate": 0.156' in src
    assert '"wood": 0.2046' in src and '"intermediate": 0.0936' in src
    doc = (Path(__file__).resolve().parents[2] / "docs" / "of"
           / "of_reference_case_parameters.yaml").read_text(encoding="utf-8")
    assert "K: 0.341" in doc, "reference wood conductivity drifted from 0.341"
    assert "K: 0.156" in doc, "reference char conductivity drifted from 0.156"

def test_kr_x_anchor_is_the_solid_mass_x_not_the_wood_conversion():
    """Two quantities share the letter X: 42.53 % solid mass loss vs 56.88 % wood conversion.

    kr_judge once judged its X_mass against the wood conversion and reported a spurious
    PASS on the most diagnostic number (audit 5.200.3).  The anchor must stay the solid
    mass figure, it must be derivable from the reference table, and the tool must print
    both so a reader cannot pick the flattering one.
    """
    kr = _source("kr_judge.py")
    cb = _source("cb_judge.py")
    assert "REF_X_MASS_PP" in cb and "0.574698" in cb, (
        "cb_judge lost the derivable X_mass anchor (1 - m_total_m0 = 1 - 0.574698)")
    assert "REF_X_MASS_PP" in kr, "kr_judge stopped importing the X_mass anchor"
    assert "REF_X_WOOD = 56.88" in kr, "kr_judge lost the informational wood-conversion line"
    assert "Xmass" in kr, "kr_judge stopped labelling its X as the solid mass loss"
    judged = [l for l in kr.splitlines() if "x_mass" in l and "REF_X_WOOD" in l]
    assert not judged, "kr_judge judges x_mass against the wood conversion again: %r" % judged[:1]


def test_dh_char_anchor_is_the_reference_char_sum():
    """DH-P4 compares char against the reference char1 + char at 150 s, not a guess."""
    import csv

    root = Path(__file__).resolve().parents[2]
    path = root / "data" / "reference" / "park_macro_tga" / "783K" / "of3d" / "mass_yields.csv"
    rows = [r for r in csv.reader(path.open(encoding="utf-8")) if r and not r[0].startswith("#")]
    at150 = [r for r in rows if abs(float(r[0]) - 150.0) < 1e-9]
    assert at150, "reference has no 150 s row"
    char_pct = 100.0 * (float(at150[0][7]) + float(at150[0][8]))
    assert abs(char_pct - 14.348) < 0.01, char_pct
    assert "REF_CHAR_PCT = 14.348" in _source("dh_judge.py")


def test_r9_reference_anchors_come_from_the_ofax_csv():
    """8.77.6 makes ofax the primary 879 K column: its 150 s probes must be the CSV's."""
    import csv

    root = Path(__file__).resolve().parents[2]
    path = root / "data" / "reference" / "park_macro_tga" / "879K" / "ofax" / "temperature_probes_1s.csv"
    rows = [r for r in csv.reader(path.open(encoding="utf-8")) if r and not r[0].startswith("#")]
    at150 = [r for r in rows if abs(float(r[0]) - 150.0) < 1e-9]
    assert at150, "ofax 879 K reference has no 150 s row"
    row = at150[0]
    src = _source("r9_judge.py")
    for value, column in ((574.3128, 4), (594.5360, 5), (666.2246, 6)):
        assert abs(float(row[column]) - value) < 1e-4, (column, row[column])
        assert f"{value}" in src, f"r9_judge lost the {value} anchor"

    of3d = root / "data" / "reference" / "park_macro_tga" / "879K" / "of3d" / "temperature_probes_1s.csv"
    rows = [r for r in csv.reader(of3d.open(encoding="utf-8")) if r and not r[0].startswith("#")]
    row = [r for r in rows if abs(float(r[0]) - 150.0) < 1e-9][0]
    assert abs(float(row[6]) - 887.5574) < 1e-4, row[6]
    assert abs(float(row[4]) - 597.3964) < 1e-4, row[4]
    assert "887.5574" in src and "597.3964" in src, "r9_judge lost the of3d 150 s anchors"


def test_kdh_criteria_match_the_design_table():
    """8.78.3 pins the five bands and the three KR baselines the judge compares against."""
    src = _source("kdh_judge.py")
    for token in ("SURF_BAND = 30.0", "CENTRE_BAND = 10.0", "XMASS_PP = 3.0",
                  "EARLY_BAND = 30.0", "GRAD_BAND = 30.0",
                  "KR_CENTRE_D = 67.70", "KR_X_D = 13.76", "KR_GRAD_D = -72.02"):
        assert token in src, token
    design = (Path(__file__).resolve().parents[2] / "docs" / "design"
              / "acceptance_rescoping_2026-11-23.md").read_text(encoding="utf-8")
    design = design.replace("\u2212", "-")
    for token in ("+67.70", "+13.76", "-72.02", "KDH-P5"):
        assert token in design, token
