"""Tests for the reference data module (data/reference/__init__.py).

Validates that experimental reference data can be loaded, compared against
simulation results, and produces correct comparison tables.
"""

import json
from pathlib import Path

# Ensure data/ is on the path for the reference module
# test_reference_data.py lives at tests/core/ -> parents[2] = project root
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
from tests.harness import add_path

add_path("data")

import pytest

pytestmark = pytest.mark.regression

try:
    from reference import (
        compare_to_reference,
        list_datasets,
        load_park2010_yields,
        load_park_macro_tga_anchors,
        print_comparison_table,
    )
except ImportError:
    # Guard collection-time failure — this test is @regression, only runs explicitly
    pass

# =============================================================================
# Park 2010 Reference Data Loading
# =============================================================================


class TestLoadPark2010Yields:
    """Test loading of Park 2010 experimental yield reference data."""

    def test_load_returns_dict(self):
        """Loading should return a non-empty dict."""
        data = load_park2010_yields()
        assert isinstance(data, dict)
        assert len(data) > 0, "Reference data should not be empty"

    def test_expected_temperatures(self):
        """Should contain all 6 standard Park 2010 temperatures."""
        data = load_park2010_yields()
        expected_temps = {638, 688, 736, 783, 831, 879}
        actual_temps = set(data.keys())
        assert actual_temps == expected_temps, (
            f"Missing temperatures: {expected_temps - actual_temps}"
        )

    def test_mass_fractions_sum_to_one(self):
        """char + tar + gas mass fractions should approximately sum to 1.0."""
        data = load_park2010_yields()
        for temp_k, yields in data.items():
            total = yields["char_mf"] + yields["tar_mf"] + yields["gas_mf"]
            assert abs(total - 1.0) < 0.02, f"T={temp_k}K: char+tar+gas={total:.4f}, expected ~1.0"

    def test_mass_fractions_in_valid_range(self):
        """All mass fractions should be in [0, 1]."""
        data = load_park2010_yields()
        for temp_k, yields in data.items():
            for key in ["char_mf", "tar_mf", "gas_mf"]:
                val = yields[key]
                assert 0.0 <= val <= 1.0, f"T={temp_k}K: {key}={val} outside [0, 1]"

    def test_expected_trend(self):
        """Char yield should decrease with temperature; gas yield should increase."""
        data = load_park2010_yields()
        temps = sorted(data.keys())
        char_yields = [data[t]["char_mf"] for t in temps]
        gas_yields = [data[t]["gas_mf"] for t in temps]
        # Char decreases monotonically
        assert all(char_yields[i] >= char_yields[i + 1] for i in range(len(temps) - 1)), (
            f"Char yields should decrease with temperature: {char_yields}"
        )
        # Gas increases monotonically
        assert all(gas_yields[i] <= gas_yields[i + 1] for i in range(len(temps) - 1)), (
            f"Gas yields should increase with temperature: {gas_yields}"
        )

    def test_has_source_field(self):
        """Each entry should have a 'source' field documenting origin."""
        data = load_park2010_yields()
        for temp_k, yields in data.items():
            assert "source" in yields, f"T={temp_k}K: missing 'source' field"
            assert isinstance(yields["source"], str)
            assert len(yields["source"]) > 0

    def test_values_match_known_reference(self):
        """Values should match known digitized reference at a key temperature."""
        data = load_park2010_yields()
        # 638K is the lowest temperature — well-characterized
        yields_638 = data[638]
        assert abs(yields_638["char_mf"] - 0.31) < 0.02
        assert abs(yields_638["tar_mf"] - 0.47) < 0.02
        assert abs(yields_638["gas_mf"] - 0.22) < 0.02


# =============================================================================
# Dataset Listing
# =============================================================================


class TestListDatasets:
    """Test dataset listing functionality."""

    def test_list_returns_dict(self):
        """Should return a dict with dataset names."""
        datasets = list_datasets()
        assert isinstance(datasets, dict)
        assert "park2010" in datasets

    def test_park2010_temperatures(self):
        """park2010 dataset should list all 6 temperatures."""
        datasets = list_datasets()
        assert datasets["park2010"] == [638, 688, 736, 783, 831, 879]


# =============================================================================
# Park macro-TGA Anchor Table (OpenFOAM + experiment, 6 furnace levels)
# =============================================================================


class TestLoadParkMacroTgaAnchors:
    """Six-temperature anchors distilled to data/reference/park_macro_tga/."""

    LEVELS = [633, 688, 736, 783, 831, 879]
    SOURCES = ["experiment", "of3d", "ofax"]

    def test_every_level_and_source_present(self):
        anchors = load_park_macro_tga_anchors()
        assert len(anchors) == len(self.LEVELS) * len(self.SOURCES)
        assert {k[0] for k in anchors} == set(self.LEVELS)
        assert {k[1] for k in anchors} == set(self.SOURCES)

    def test_list_datasets_registers_it(self):
        assert list_datasets()["park_macro_tga"] == self.LEVELS

    def test_filters_narrow_the_keys(self):
        assert set(load_park_macro_tga_anchors(688)) == {
            (688, s) for s in self.SOURCES
        }
        assert set(load_park_macro_tga_anchors(688, "of3d")) == {(688, "of3d")}

    def test_absent_column_is_none_not_zero(self):
        """experiment has no wood/char breakdown: blank must not read as 'instant'.

        Zero would silently pass as te=0 s against an LBM run.
        """
        exp = load_park_macro_tga_anchors(688, "experiment")[(688, "experiment")]
        assert exp["te_wood_010"] is None
        assert exp["char_m0_end"] is None
        assert exp["te_Ys_050"] == pytest.approx(366.3, abs=0.5)

    def test_688k_of3d_matches_independently_measured_anchors(self):
        """Pinned to scripts/cases/of_macro_tga_anchors.py (full3D run) and REPORT §3.1."""
        d = load_park_macro_tga_anchors(688, "of3d")[(688, "of3d")]
        assert d["te_wood_010"] == pytest.approx(369.7, abs=0.1)  # analyze_macro_sep 判据
        assert d["te_Ys_050"] == pytest.approx(320.0, abs=0.2)
        assert d["char_m0_end"] == pytest.approx(0.2302, abs=1e-3)

    def test_axisymmetric_simplification_holds(self):
        """RETIRED CLAIM, kept as a gate (AGENTS R86): ofax and of3d are different builds.

        The old body asserted "ofax / of3d terminal residue within 2 % at every
        level" (REPORT §3.1, ax-vs-3D simplification).  That comparison was
        valid only while both columns came from the same build.  Commit
        1384df92 replaced the ofax column with a rerun of the upstream solver
        (pjzuk/porousGasificationFoam @ a9da3e5, OpenFOAM-v2606, endTime
        unified to 800 s, m0 = 4.451175e-05 kg) and kept of3d on the 2026-09
        build (m0 = 5.42606e-03 kg, per-level endTimes 1500/1200/800/600/600/
        500 s).  The ratio is now 1.44 at 633 K and +3.4…+5.9 % elsewhere, and
        the data itself says the two columns must not be compared
        (README banner "of3d 与 ofax 不得同表比较", manifest caveat "不得混用").

        So this leg now pins what is still true and load-bearing:
          1. provenance: the ofax column is the uniform-800 s upstream rerun,
             the of3d column is the archived 2026-09 build — a silent re-import
             of either one under the old identity fails here;
          2. the non-comparability is declared next to the data (manifest +
             README), not just in this file;
          3. ofax still reproduces Park's experiment at the benchmark level
             (688 K terminal-residue ratio 1.7 % measured, 5 % ceiling — R63)
             and terminal residue still falls monotonically with furnace T.
        """
        anchors = load_park_macro_tga_anchors()
        for lv in self.LEVELS:
            ofax = anchors[(lv, "ofax")]
            assert ofax["t_end_s"] == pytest.approx(800.0)
            assert ofax["m0_kg"] == pytest.approx(4.451175e-05, rel=1e-3)
            of3d = anchors[(lv, "of3d")]
            assert of3d["m0_kg"] == pytest.approx(5.42606e-03, rel=1e-3)
        assert [anchors[(lv, "of3d")]["t_end_s"] for lv in self.LEVELS] == [
            1500.0, 1200.0, 800.0, 600.0, 600.0, 500.0,
        ]

        ref_dir = DATA_DIR / "reference" / "park_macro_tga"
        manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
        assert "不得混用" in " ".join(manifest["caveats"])
        assert "不得同表比较" in (ref_dir / "README.md").read_text(encoding="utf-8")

        # 688 K is the level with the full Park record on both sides.
        experiment = anchors[(688, "experiment")]
        assert anchors[(688, "ofax")]["y_solid_end"] / experiment["y_solid_end"] == (
            pytest.approx(1.0, abs=0.05)
        )
        # The 2026-10-22 rerun uses one uniform endTime, so it must be monotone.
        ofax_series = [anchors[(lv, "ofax")]["y_solid_end"] for lv in self.LEVELS]
        assert all(a > b for a, b in zip(ofax_series, ofax_series[1:])), ofax_series
        # Park's own runs do NOT stop together: 783 K/831 K quit at 320 s while
        # the residue is still falling, which is why their terminal values are
        # "只可作参考" (manifest caveat) and are excluded from any trend read.
        assert [anchors[(lv, "experiment")]["t_end_s"] for lv in self.LEVELS] == [
            1000.0, 1000.0, 600.0, 320.0, 320.0, 360.0,
        ]

    def test_centre_temperature_overshoot_is_recorded(self):
        """The OF model's centre overshoot (>> furnace T) is a known solver trait;

        future temperature-field benchmarking must see it in the data, so pin it.
        """
        d = load_park_macro_tga_anchors(688, "of3d")[(688, "of3d")]
        assert d["Ts_center_peak_K"] > 688.0 + 200.0
        assert 400.0 < d["Ts_center_peak_t_s"] < 500.0
        # Park's own experiment overshoots too, but far less
        e = load_park_macro_tga_anchors(688, "experiment")[(688, "experiment")]
        assert e["Ts_center_peak_K"] == pytest.approx(722.0, abs=1.0)


# =============================================================================
# Comparison Functionality
# =============================================================================


class TestCompareToReference:
    """Test comparison against reference data."""

    def test_exact_match(self):
        """Perfect match should produce zero error."""
        ref = load_park2010_yields()
        # Use reference values as "simulation" results for exact match
        sim = {
            t: {"char_mf": d["char_mf"], "tar_mf": d["tar_mf"], "gas_mf": d["gas_mf"]}
            for t, d in ref.items()
        }
        comparisons = compare_to_reference(sim)
        for c in comparisons:
            assert abs(c["char_err"]) < 1e-10, f"T={c['temp_k']}K: char error should be ~0"
            assert abs(c["tar_err"]) < 1e-10
            assert abs(c["gas_err"]) < 1e-10

    def test_known_offset(self):
        """Systematic offset should produce correct errors."""
        sim = {
            638: {"char_mf": 0.41, "tar_mf": 0.37, "gas_mf": 0.22},
            688: {"char_mf": 0.37, "tar_mf": 0.39, "gas_mf": 0.24},
        }
        comparisons = compare_to_reference(sim)
        for c in comparisons:
            # Char: sim = ref + 0.10
            assert abs(c["char_err"] - 0.10) < 1e-10, f"T={c['temp_k']}K: expected char error +0.10"
            # Tar: sim = ref - 0.10
            assert abs(c["tar_err"] + 0.10) < 1e-10, f"T={c['temp_k']}K: expected tar error -0.10"

    def test_missing_temperature_skipped(self):
        """Temperatures not in reference should be silently skipped."""
        sim = {
            999: {"char_mf": 0.0, "tar_mf": 0.0, "gas_mf": 1.0},
        }
        comparisons = compare_to_reference(sim)
        assert len(comparisons) == 0, "Unknown temperature should produce no comparisons"

    def test_partial_overlap(self):
        """Partially overlapping temperatures should only compare matched ones."""
        sim = {
            638: {"char_mf": 0.31, "tar_mf": 0.47, "gas_mf": 0.22},
            999: {"char_mf": 0.0, "tar_mf": 0.0, "gas_mf": 1.0},
        }
        comparisons = compare_to_reference(sim)
        assert len(comparisons) == 1
        assert comparisons[0]["temp_k"] == 638

    def test_missing_fields_default_zero(self):
        """Missing yield fields default to 0, producing negative errors."""
        sim = {
            638: {"char_mf": 0.31},  # missing tar_mf, gas_mf
        }
        comparisons = compare_to_reference(sim)
        # Missing fields default to 0 via .get(key, 0)
        assert comparisons[0]["tar_err"] == -comparisons[0]["tar_ref"]
        assert comparisons[0]["gas_err"] == -comparisons[0]["gas_ref"]
        # char should be exact match
        assert comparisons[0]["char_err"] == 0.0

    def test_invalid_dataset_raises(self):
        """Unknown dataset name should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown dataset"):
            compare_to_reference({}, dataset="nonexistent")


# =============================================================================
# Table Formatting
# =============================================================================


class TestPrintComparisonTable:
    """Test the comparison table formatting."""

    def test_output_is_string(self):
        """Should return a formatted string."""
        comparisons = [
            {
                "temp_k": 633,
                "char_ref": 0.31,
                "char_sim": 0.35,
                "char_err": 0.04,
                "tar_ref": 0.47,
                "tar_sim": 0.45,
                "tar_err": -0.02,
                "gas_ref": 0.22,
                "gas_sim": 0.20,
                "gas_err": -0.02,
            }
        ]
        output = print_comparison_table(comparisons)
        assert isinstance(output, str)
        assert len(output) > 0

    def test_contains_header(self):
        """Should contain column headers."""
        comparisons = [
            {
                "temp_k": 633,
                "char_ref": 0.31,
                "char_sim": 0.35,
                "char_err": 0.04,
                "tar_ref": 0.47,
                "tar_sim": 0.45,
                "tar_err": -0.02,
                "gas_ref": 0.22,
                "gas_sim": 0.20,
                "gas_err": -0.02,
            }
        ]
        output = print_comparison_table(comparisons)
        assert "T(K)" in output
        assert "Char_ref" in output
        assert "Tar_ref" in output
        assert "Gas_ref" in output

    def test_contains_rmse(self):
        """Multiple comparisons should produce RMSE row."""
        comparisons = [
            {
                "temp_k": 633,
                "char_ref": 0.31,
                "char_sim": 0.35,
                "char_err": 0.04,
                "tar_ref": 0.47,
                "tar_sim": 0.45,
                "tar_err": -0.02,
                "gas_ref": 0.22,
                "gas_sim": 0.20,
                "gas_err": -0.02,
            },
            {
                "temp_k": 683,
                "char_ref": 0.27,
                "char_sim": 0.31,
                "char_err": 0.04,
                "tar_ref": 0.49,
                "tar_sim": 0.47,
                "tar_err": -0.02,
                "gas_ref": 0.24,
                "gas_sim": 0.22,
                "gas_err": -0.02,
            },
        ]
        output = print_comparison_table(comparisons)
        assert "RMSE" in output

    def test_single_entry_no_rmse(self):
        """Single comparison should still have RMSE row (n=1 RMSE = abs error)."""
        comparisons = [
            {
                "temp_k": 633,
                "char_ref": 0.31,
                "char_sim": 0.35,
                "char_err": 0.04,
                "tar_ref": 0.47,
                "tar_sim": 0.45,
                "tar_err": -0.02,
                "gas_ref": 0.22,
                "gas_sim": 0.20,
                "gas_err": -0.02,
            }
        ]
        output = print_comparison_table(comparisons)
        assert "RMSE" in output
        # RMSE should equal abs error for single entry
        assert "0.0400" in output  # char RMSE = |0.04|

    def test_contains_reference_citation(self):
        """Should include Park 2010 citation."""
        comparisons = [
            {
                "temp_k": 633,
                "char_ref": 0.31,
                "char_sim": 0.35,
                "char_err": 0.04,
                "tar_ref": 0.47,
                "tar_sim": 0.45,
                "tar_err": -0.02,
                "gas_ref": 0.22,
                "gas_sim": 0.20,
                "gas_err": -0.02,
            }
        ]
        output = print_comparison_table(comparisons)
        assert "Park" in output
        assert "Combustion and Flame" in output


# =============================================================================
# End-to-End: Compare simulated yields
# =============================================================================


class TestEndToEndComparison:
    """Integration test: load reference → compare with known data → format."""

    def test_full_pipeline(self):
        """Complete pipeline: load, compare, format."""
        # Load reference
        ref = load_park2010_yields()
        assert len(ref) == 6

        # Create simulated results that roughly match at low temp, drift at high
        sim = {
            t: {
                "char_mf": ref[t]["char_mf"] + 0.02,  # slight overprediction
                "tar_mf": ref[t]["tar_mf"] - 0.01,  # slight underprediction
                "gas_mf": ref[t]["gas_mf"] - 0.01,  # slight underprediction
            }
            for t in ref
        }

        # Compare
        comparisons = compare_to_reference(sim)
        assert len(comparisons) == 6

        # Verify errors: char should be ~+0.02, tar/gas ~-0.01
        for c in comparisons:
            assert abs(c["char_err"] - 0.02) < 1e-10
            assert abs(c["tar_err"] + 0.01) < 1e-10
            assert abs(c["gas_err"] + 0.01) < 1e-10

        # Format
        output = print_comparison_table(comparisons)
        assert isinstance(output, str)
        assert "0.0200" in output  # char error formatted
        assert str(comparisons[0]["temp_k"]) in output

        # RMSE should be 0.02 for char (all errors = 0.02)
        assert "0.0200" in output
