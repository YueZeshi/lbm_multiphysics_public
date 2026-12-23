"""Config/loader robustness regressions found by the 2D randomized case fuzzer.

Companion to ``scripts/dev/fuzz_lbm2d.py``.  The fuzz campaign (seed 11, 44
randomized 2D cases) surfaced a family of *silent* configuration failures: a
value that the loader could not interpret was not reported, it just changed the
simulation quietly.  Each test below pins one of those findings.

Everything here is pure Python (``config_validation`` marker) — the loader paths
are exercised with a stub solver that records the calls, so no Taichi kernel
compilation is needed.

Findings pinned :

1. unknown ``boundaryCondition.<face>.flow.type`` was ignored entirely and the
   face kept the constructor default — ``type: wal`` ran as a wall with
   ``u_max ~ 7e-9`` and zero warnings;
2. ``type: inlet_flowrate`` without ``flowrate`` raised ``KeyError: 'flowrate'``;
3. a missing face / missing ``flow`` raised a bare ``KeyError``;
4. ``timeControl.DT: 0`` raised ``ZeroDivisionError: float division by zero``
   deep inside ``load_time_and_output_control``;
5. ``spaceControl.DX: 0`` / ``-1e-3`` / a one-entry ``geometry`` list crashed;
6. ``basic.name: "../x"`` was accepted and used to build output paths;
7. non-positive / non-finite ``flowProperties.viscosity`` produced **no**
   diagnostic at all (the ω upper-bound guard only catches small ν).

Second campaign (same day, after the first fixes landed) added three more:

8. ``basic.precision: f128`` (or any unknown token) resolved to **f32** through
   an ``else`` branch in the loader, with no warning on either path — the user
   asked for double precision and silently got single;
9. ``module.chemistry: true`` without a ``chemicalProperties`` section was
   dropped by the loader with a bare ``return`` — chemistry was disabled in
   silence while the module flag still said it was on;
10. the harness could not tell the two apart from a *legitimate* normalization
    (``streaming``/``collision`` unknowns fall back **with** ``logger.warning``),
    so the invalid-case classifier now requires a warning before it accepts a
    run-through as normalized.
"""

from __future__ import annotations

import logging

import pytest

from LBM.app import _guard_clear_output_dir
from LBM.config._case_factory import build_case
from LBM.config._config_loader import (
    _load_flow_bc,
    load_basic_config,
    load_space_config,
    load_thermal_properties,
    load_time_config,
)
from LBM.config._config_validator import (
    _validate_basic_section,
    _validate_boundary_conditions,
    _validate_module_sections,
)
from LBM.util.flag import BC_FLOW, FLOW_BC_TYPES, normalize_precision

pytestmark = pytest.mark.config_validation

LOG = logging.getLogger("test_config_robustness")


class _StubSolver:
    """Records BC setter calls; stands in for LBM2DSolver in loader tests."""

    def __init__(self, axisymmetric: bool = False):
        self.calls: list[tuple] = []
        self.species_diffusion_form = "concentration"
        if axisymmetric:
            self.r_field = object()  # marks the LBM_ax format for _is_ax

    def _rec(self, name, *args):
        self.calls.append((name, *args))

    def set_BC(self, i, bc):
        self._rec("set_BC", i, bc)

    def set_v_BC_value(self, i, v):
        self._rec("set_v_BC_value", i, list(v))

    def set_rho_BC_value(self, i, rho):
        self._rec("set_rho_BC_value", i, rho)

    def set_flow_BC_value(self, i, f):
        self._rec("set_flow_BC_value", i, f)

    def set_uconv_BC_value(self, i, u):
        self._rec("set_uconv_BC_value", i, u)


# ═══════════════════════════════════════════════════════════════════
# 1-3 — boundary conditions must never degrade silently
# ═══════════════════════════════════════════════════════════════════


class TestFlowBoundaryTypes:
    def test_unknown_flow_type_is_rejected(self):
        """`wal`/`inelt` used to become a wall with no message at all."""
        lb = _StubSolver()
        with pytest.raises(ValueError, match="not a valid flow boundary type"):
            _load_flow_bc(0, {"type": "wal"}, lb, "left")
        assert lb.calls == [], "rejected BC must not touch the solver"

    def test_missing_flow_type_is_rejected(self):
        lb = _StubSolver()
        with pytest.raises(ValueError, match=r"flow\.type is missing"):
            _load_flow_bc(0, {"velocity": [0.01, 0, 0]}, lb, "left")

    def test_flow_must_be_mapping(self):
        lb = _StubSolver()
        with pytest.raises(ValueError, match="must be a mapping"):
            _load_flow_bc(0, "inlet", lb, "left")

    def test_inlet_without_velocity_is_rejected(self):
        lb = _StubSolver()
        with pytest.raises(ValueError, match=r"flow\.velocity is required"):
            _load_flow_bc(0, {"type": "inlet"}, lb, "left")

    def test_inlet_flowrate_without_value_is_rejected(self):
        """Previously `KeyError: 'flowrate'` — a dict key, not a face name."""
        lb = _StubSolver()
        with pytest.raises(ValueError, match=r"flow\.flowrate is required"):
            _load_flow_bc(0, {"type": "inlet_flowrate"}, lb, "left")

    def test_axis_type_rejected_for_cartesian(self):
        lb = _StubSolver()
        with pytest.raises(ValueError, match="axisymmetric solver"):
            _load_flow_bc(0, {"type": "axis"}, lb, "left")

    def test_axis_type_accepted_for_axisym(self):
        lb = _StubSolver(axisymmetric=True)
        _load_flow_bc(0, {"type": "axis"}, lb, "left")
        assert lb.calls == [("set_BC", 0, BC_FLOW.axis)]

    @pytest.mark.parametrize("btype", FLOW_BC_TYPES)
    def test_every_advertised_type_is_implemented(self, btype):
        """The validator's valid set must be expressible by the loader."""
        lb = _StubSolver(axisymmetric=(btype == "axis"))
        payload = {"type": btype}
        if btype == "inlet":
            payload["velocity"] = [0.01, 0.0, 0.0]
        elif btype == "inlet_flowrate":
            payload["flowrate"] = 1e-3
        elif btype in ("outlet", "outlet_pressure", "outlet_convective"):
            payload["rho"] = 1.0
        _load_flow_bc(1, payload, lb, "down")
        assert lb.calls, f"{btype!r} produced no solver call"


class TestValidatorAgreesWithLoader:
    def _bc(self, left_type: str) -> dict:
        return {
            "left": {"flow": {"type": left_type}},
            "right": {"flow": {"type": "wall"}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }

    def test_unknown_type_is_an_error_not_a_warning(self):
        err, warn = [], []
        _validate_boundary_conditions(self._bc("quantum"), 2, err, warn)
        assert any("flow.type" in e for e in err)
        assert not any("flow.type" in w for w in warn)

    def test_axis_type_is_recognized(self):
        """configs/vv_creeping_sphere_ax.yaml uses it and must not be flagged."""
        err, warn = [], []
        _validate_boundary_conditions(self._bc("axis"), 2, err, warn)
        assert not any("flow.type" in e for e in err + warn)


# ═══════════════════════════════════════════════════════════════════
# 4-5 — space/time control values the solver divides by
# ═══════════════════════════════════════════════════════════════════


def _cfg(**overrides) -> dict:
    base = {
        "basic": {"dimension": 2, "name": "case"},
        "spaceControl": {"geometry": [1e-3, 8e-3], "DX": 1e-4},
        "timeControl": {"startTime": 0, "endTime": 1e-3, "DT": 1e-6},
    }
    base.update(overrides)
    return base


class TestSpaceControl:
    @pytest.mark.parametrize("dx", [0.0, -1e-3, float("nan"), float("inf")])
    def test_non_positive_dx_rejected(self, dx):
        with pytest.raises(ValueError, match="spaceControl.DX must be a positive"):
            load_space_config(_cfg(spaceControl={"geometry": [1e-3, 8e-3], "DX": dx}), LOG)

    def test_non_numeric_dx_rejected(self):
        with pytest.raises(ValueError, match="spaceControl.DX must be a number"):
            load_space_config(_cfg(spaceControl={"geometry": [1e-3, 8e-3], "DX": "1e-4"}), LOG)

    def test_single_entry_geometry_rejected(self):
        """`geometry: [Lx]` used to raise IndexError on geometry[1]."""
        with pytest.raises(ValueError, match="at least"):
            load_space_config(_cfg(spaceControl={"geometry": [1e-3], "DX": 1e-4}), LOG)

    def test_string_geometry_rejected(self):
        with pytest.raises(ValueError, match="must be a list of physical extents"):
            load_space_config(_cfg(spaceControl={"geometry": "abc", "DX": 1e-4}), LOG)

    @pytest.mark.parametrize("length", [0.0, -1e-3])
    def test_non_positive_extent_rejected(self, length):
        with pytest.raises(ValueError, match="positive finite length"):
            load_space_config(
                _cfg(spaceControl={"geometry": [length, 8e-3], "DX": 1e-4}), LOG
            )

    def test_valid_config_round_trips(self):
        assert load_space_config(_cfg(), LOG) == (1e-3, 8e-3, 1, 1e-4)


class TestTimeControl:
    @pytest.mark.parametrize("dt", [0.0, -1e-5, float("nan")])
    def test_non_positive_dt_rejected(self, dt):
        """`DT: 0` used to surface as ZeroDivisionError in output control."""
        with pytest.raises(ValueError, match="timeControl.DT must be a positive"):
            load_time_config(_cfg(timeControl={"DT": dt}), LOG)

    def test_missing_dt_rejected(self):
        with pytest.raises(ValueError, match="timeControl.DT missing"):
            load_time_config(_cfg(timeControl={"startTime": 0}), LOG)

    def test_valid_dt_returned(self):
        assert load_time_config(_cfg(), LOG) == pytest.approx(1e-6)


# ═══════════════════════════════════════════════════════════════════
# 6 — basic.name is used to build file paths
# ═══════════════════════════════════════════════════════════════════


class TestBasicName:
    @pytest.mark.parametrize("name", ["../escape", "a/b", "a\\b", "", "  ", None, 7])
    def test_unsafe_name_rejected(self, name):
        cfg = _cfg(basic={"dimension": 2, "name": name})
        with pytest.raises(ValueError, match="basic.name"):
            load_basic_config(cfg, LOG)

    def test_safe_name_accepted(self):
        cfg = _cfg(basic={"dimension": 2, "name": "poiseuille_2d"})
        dim, arch, name, *_ = load_basic_config(cfg, LOG)
        assert (dim, name) == (2, "poiseuille_2d")


class TestClearOutputDirGuard:
    @pytest.mark.parametrize("path", ["..", "../out", "a/../../b", ".", ""])
    def test_escaping_clear_path_rejected(self, path):
        with pytest.raises(ValueError, match="outside the run directory"):
            _guard_clear_output_dir(path)

    @pytest.mark.parametrize("path", ["vtk", "out/vtk_2d", "./vtk"])
    def test_relative_subdirectory_allowed(self, path):
        import os

        got = _guard_clear_output_dir(path)
        assert not got.startswith("..") and got not in ("", ".")
        assert os.path.isabs(os.path.abspath(got))


# ═══════════════════════════════════════════════════════════════════
# 7 — viscosity reaching the collision operator
# ═══════════════════════════════════════════════════════════════════


class TestViscosityGuard:
    @pytest.mark.parametrize("mu", [-1e-4, 0.0, float("nan"), "fast", None, True])
    def test_unsafe_viscosity_rejected(self, mu):
        from LBM.common._shared_io import SharedIOMixin

        with pytest.raises(ValueError, match="viscosity"):
            SharedIOMixin._checked_constant_viscosity(mu, "flowProperties.viscosity")

    def test_positive_viscosity_passes_through(self):
        from LBM.common._shared_io import SharedIOMixin

        assert SharedIOMixin._checked_constant_viscosity(1e-4) == pytest.approx(1e-4)


# ═══════════════════════════════════════════════════════════════════
# Factory: must be able to express what the validator demands
# ═══════════════════════════════════════════════════════════════════


class TestCaseFactoryExpressiveness:
    def test_unknown_bc_type_rejected_at_build_time(self):
        with pytest.raises(ValueError, match="not a valid flow boundary type"):
            build_case(dim=2, nx=8, ny=4, bc={"left": "wal"})

    def test_inlet_flowrate_is_expressible(self):
        cfg = build_case(dim=2, nx=8, ny=4,
                         bc={"left": "inlet_flowrate", "right": "outlet",
                             "down": "wall", "up": "wall"})
        assert cfg["boundaryCondition"]["left"]["flow"]["flowrate"] == pytest.approx(0.01)

    def test_outlet_convective_is_expressible(self):
        cfg = build_case(dim=2, nx=8, ny=4,
                         bc={"left": "inlet", "right": "outlet_convective",
                             "down": "wall", "up": "wall"})
        assert "uconv" in cfg["boundaryCondition"]["right"]["flow"]

    @pytest.mark.parametrize("btype", FLOW_BC_TYPES)
    def test_factory_output_passes_validation(self, btype):
        """Whatever the factory emits for a type must satisfy the validator."""
        if btype == "axis":
            pytest.skip("axis is axisym-only; not a Cartesian factory default")
        faces = ["left", "right", "down", "up"]
        bc = {f: "wall" for f in faces}
        bc["left"] = btype
        if btype == "periodic":
            bc["right"] = "periodic"
        cfg = build_case(dim=2, nx=8, ny=4, bc=bc)
        err, warn = [], []
        _validate_boundary_conditions(cfg["boundaryCondition"], 2, err, warn)
        assert not [e for e in err if "flow" in e], err


# ═══════════════════════════════════════════════════════════════════
# 8 — basic.precision must not silently degrade to f32
# ═══════════════════════════════════════════════════════════════════


class TestPrecisionGuard:
    """``precision: f128`` used to run a full f32 simulation, silently."""

    @pytest.mark.parametrize("token,expected", [
        ("f64", "f64"), ("double", "f64"), ("float64", "f64"),
        ("F64", "f64"), ("  double  ", "f64"),
        ("f32", "f32"), ("float32", "f32"), ("single", "f32"), ("F32", "f32"),
    ])
    def test_declared_aliases_normalize(self, token, expected):
        assert normalize_precision(token) == expected

    @pytest.mark.parametrize("token", [
        "f128", "float128", "fp64", "half", "", "  ", "banana", None, 64, True,
    ])
    def test_unknown_token_rejected(self, token):
        with pytest.raises(ValueError, match="not a supported precision"):
            normalize_precision(token)

    @pytest.mark.parametrize("token", ["f128", "banana"])
    def test_loader_rejects_unknown_precision(self, token):
        """The loader is the consumption point — it must refuse, not fall back."""
        cfg = _cfg(basic={"dimension": 2, "name": "case", "precision": token})
        with pytest.raises(ValueError, match="not a supported precision"):
            load_basic_config(cfg, LOG)

    @pytest.mark.parametrize("token", ["f32", "float32", "f64", "double"])
    def test_loader_accepts_declared_precisions(self, token):
        cfg = _cfg(basic={"dimension": 2, "name": "case", "precision": token})
        assert load_basic_config(cfg, LOG)[0] == 2

    def test_loader_defaults_to_f32_when_absent(self):
        cfg = _cfg(basic={"dimension": 2, "name": "case"})
        assert load_basic_config(cfg, LOG)[0] == 2

    def test_validator_flags_unknown_precision(self):
        err, warn = [], []
        _validate_basic_section(
            _cfg(basic={"dimension": 2, "name": "case", "precision": "f128"}),
            err, warn,
        )
        assert any("basic.precision" in e for e in err), err

    @pytest.mark.parametrize("token", ["f32", "single", "f64", "double"])
    def test_validator_accepts_declared_precisions(self, token):
        err, warn = [], []
        _validate_basic_section(
            _cfg(basic={"dimension": 2, "name": "case", "precision": token}),
            err, warn,
        )
        assert not [e for e in err if "precision" in e], err

    def test_preflight_estimator_never_raises_and_never_underestimates(self):
        """preflight is an estimator: unknown → assume the larger (8-byte) type."""
        from LBM.run.preflight import _parse_config

        known = _parse_config({"basic": {"dimension": 2, "precision": "f32"}})
        unknown = _parse_config({"basic": {"dimension": 2, "precision": "f128"}})
        assert known["precision_bytes"] == 4
        assert unknown["precision_bytes"] == 8


# ═══════════════════════════════════════════════════════════════════
# 9 — module.chemistry=true requires chemicalProperties
# ═══════════════════════════════════════════════════════════════════


class TestChemistryRequiresProperties:
    """Enabling chemistry without a chemistry section disabled it in silence."""

    def _cfg(self):
        cfg = build_case(dim=2, nx=8, ny=4, chemistry=True)
        assert cfg["module"]["chemistry"] is True
        return cfg

    def test_factory_emits_the_section_it_enables(self):
        """Guards the precondition of every other test in this class."""
        assert "chemicalProperties" in self._cfg()

    def test_loader_rejects_chemistry_without_properties(self):
        from LBM.config._config_loader import load_chemical_properties

        cfg = self._cfg()
        del cfg["chemicalProperties"]
        with pytest.raises(ValueError, match="chemicalProperties"):
            load_chemical_properties(cfg, _StubSolver(), True, False, LOG)

    def test_loader_rejects_non_mapping_properties(self):
        """``chemicalProperties: cantera.yaml`` used to die with AttributeError."""
        from LBM.config._config_loader import load_chemical_properties

        cfg = self._cfg()
        cfg["chemicalProperties"] = "cantera.yaml"
        with pytest.raises(ValueError, match="must be a mapping"):
            load_chemical_properties(cfg, _StubSolver(), True, False, LOG)

    def test_diffusion_form_rejects_non_mapping_properties(self):
        """Same guard on the checker path (validate_config calls this first)."""
        from LBM.config._species_diffusion import species_diffusion_form

        with pytest.raises(ValueError, match="must be a mapping"):
            species_diffusion_form({"chemicalProperties": ["N2", "O2"]})

    def test_loader_still_accepts_a_complete_chemistry_config(self):
        """The working path must survive the new guard."""
        from unittest.mock import MagicMock

        from LBM.config._config_loader import load_chemical_properties

        load_chemical_properties(self._cfg(), MagicMock(), True, False, LOG)

    def test_loader_ignores_missing_section_when_chemistry_is_off(self):
        from LBM.config._config_loader import load_chemical_properties

        cfg = build_case(dim=2, nx=8, ny=4)
        assert "chemicalProperties" not in cfg
        load_chemical_properties(cfg, _StubSolver(), False, False, LOG)

    def test_validator_flags_chemistry_without_properties(self):
        cfg = self._cfg()
        del cfg["chemicalProperties"]
        err, warn = [], []
        _validate_module_sections(cfg, cfg["module"], err, warn)
        assert any("chemicalProperties" in e for e in err), err

    def test_validator_accepts_the_factory_chemistry_config(self):
        cfg = self._cfg()
        err, warn = [], []
        _validate_module_sections(cfg, cfg["module"], err, warn)
        assert not [e for e in err if "chemicalProperties" in e], err


# ═══════════════════════════════════════════════════════════════════
# 10 — module.temperature=true requires the thermal sections
# ═══════════════════════════════════════════════════════════════════


class TestThermalRequiresProperties:
    """Validator demanded the sections; the loaders used to return in silence.

    Found by ``fuzz_lbm2d.py run --matrix`` : the same silent
    degradation as ``chemistry``, one module over — ``temperature: true`` with
    the sections deleted ran a full thermal case on constructor defaults while
    ``--check-config`` reported an error.  Two paths, one verdict.
    """

    def _cfg(self):
        cfg = build_case(dim=2, nx=8, ny=4, temperature=True)
        assert cfg["module"]["temperature"] is True
        return cfg

    def test_factory_emits_both_sections(self):
        cfg = self._cfg()
        assert "thermalPropertiesFluid" in cfg
        assert "thermalPropertiesSolid" in cfg

    @pytest.mark.parametrize("section", [
        "thermalPropertiesFluid", "thermalPropertiesSolid",
    ])
    def test_loader_rejects_missing_section(self, section):
        """MagicMock absorbs the *other* loader's setter calls (the fluid section
        is loaded first, so removing only the solid one still reaches the
        solid guard)."""
        from unittest.mock import MagicMock

        cfg = self._cfg()
        del cfg[section]
        with pytest.raises(ValueError, match=section):
            load_thermal_properties(cfg, MagicMock(), True, LOG)

    def test_loader_still_accepts_a_complete_thermal_config(self):
        """The working path must survive the new guard."""
        from unittest.mock import MagicMock

        load_thermal_properties(self._cfg(), MagicMock(), True, LOG)

    def test_loader_ignores_missing_sections_when_temperature_is_off(self):
        cfg = build_case(dim=2, nx=8, ny=4)
        assert "thermalPropertiesFluid" not in cfg
        load_thermal_properties(cfg, _StubSolver(), False, LOG)

    @pytest.mark.parametrize("section", [
        "thermalPropertiesFluid", "thermalPropertiesSolid",
    ])
    def test_validator_reports_the_same_combination(self, section):
        cfg = self._cfg()
        del cfg[section]
        err, warn = [], []
        _validate_module_sections(cfg, cfg["module"], err, warn)
        assert any(section in e for e in err), err
