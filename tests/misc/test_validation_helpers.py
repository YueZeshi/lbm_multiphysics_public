"""Contract of the shared validation helpers in LBM.util.validation.

The message shapes are load-bearing: tests/core/test_config_loader.py and
tests/misc/test_config_robustness.py assert on them.
"""

import numpy as np
import pytest

from LBM.util.validation import (
    require_bool,
    require_choice,
    require_fraction_on_active,
    require_mapping,
    require_number,
    require_path,
    require_temperature_segments,
    require_unit_interval,
    require_zero_net_reaction,
)


def test_require_path_names_the_deepest_missing_key():
    cfg = {"spaceControl": {"DX": 1e-3}}
    assert require_path(cfg, "spaceControl.DX") == 1e-3
    with pytest.raises(ValueError, match="spaceControl.geometry missing"):
        require_path(cfg, "spaceControl.geometry")
    with pytest.raises(ValueError, match="timeControl missing"):
        require_path(cfg, "timeControl.DT")
    with pytest.raises(ValueError, match="module missing"):
        require_path(cfg, "module")


def test_require_number_rejects_bool_and_non_finite():
    assert require_number("spaceControl.DX", 2) == 2.0
    with pytest.raises(ValueError, match="spaceControl.DX must be a number"):
        require_number("spaceControl.DX", "1e-3")
    with pytest.raises(ValueError, match="must be a number"):
        require_number("spaceControl.DX", True)
    with pytest.raises(ValueError, match="must be finite"):
        require_number("spaceControl.DX", float("nan"))
    with pytest.raises(ValueError, match="must be a positive"):
        require_number("spaceControl.DX", 0.0, positive=True)


def test_require_choice_names_the_valid_set():
    assert require_choice("basic.flowFormat", "strict", ("strict",)) == "strict"
    with pytest.raises(ValueError, match="expected: strict \\| guo2009"):
        require_choice("basic.flowFormat", "plain", ("strict", "guo2009"))


def test_require_unit_interval_names_the_field():
    assert require_unit_interval("porosity distribution", np.array([0.0, 1.0])) is not None
    with pytest.raises(ValueError, match=r"porosity distribution must be in \[0, 1\]"):
        require_unit_interval("porosity distribution", np.array([0.2, 1.1]))


def test_require_fraction_on_active_ignores_solid_cells():
    eps = np.array([0.5, 0.0])  # 0 is legal on a solid cell
    require_fraction_on_active("porous eps", "eps", eps, np.array([True, False]))
    with pytest.raises(ValueError, match="0<eps<=1 on active cells"):
        require_fraction_on_active("porous eps", "eps", np.array([0.0, 0.5]), np.array([True, False]))
    with pytest.raises(ValueError, match="0<eps<=1 on active cells"):
        require_fraction_on_active("porous eps", "eps", np.array([np.nan, 0.5]), np.array([True, False]))


def test_require_temperature_segments_rejects_empty_reordered_and_long():
    assert require_temperature_segments([(1.0, 300.0)]) == 1
    with pytest.raises(ValueError, match="segments must not be empty"):
        require_temperature_segments([])
    with pytest.raises(ValueError, match="strictly increasing"):
        require_temperature_segments([(2.0, 300.0), (1.0, 320.0)])
    with pytest.raises(ValueError, match="At most 16 segments"):
        require_temperature_segments([(float(i), 300.0) for i in range(17)])


def test_require_bool_and_mapping_are_strict():
    assert require_bool("basic.ibm", True) is True
    with pytest.raises(ValueError, match="must be a bool"):
        require_bool("basic.ibm", 1)
    assert require_mapping("basic", {"dimension": 2}) == {"dimension": 2}
    with pytest.raises(ValueError, match="must be a mapping"):
        require_mapping("basic", [("dimension", 2)])


def test_require_zero_net_reaction_passes_only_the_balanced_case():
    require_zero_net_reaction("mass_fraction inertSpecie", (0.0, 0.0))
    with pytest.raises(ValueError, match="must have zero net reaction coefficient"):
        require_zero_net_reaction("mass_fraction inertSpecie", (0.0, 1e-3))
