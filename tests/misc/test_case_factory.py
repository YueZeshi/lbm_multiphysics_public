"""Tests for the programmatic case factory (LBM.config._case_factory).

Pure Python — no Taichi, no solver construction, no JIT. Verifies that
build_case() produces validator-clean configs for the supported combinations
and that write_case() round-trips.

The config-driven testing convention (preferred over imperative solver
scripts): build a config with build_case(), run it via LBM.app.run_case(), then
assert on the returned solver. See test_config_driven_run.py for the run side.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

from LBM.config._case_factory import build_case, write_case


def _validate(cfg, dim):
    from LBM.config._config_validator import validate_config

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = validate_config(cfg, dim=dim)
    return rc, buf.getvalue()


class TestBuildCaseValidation:
    """Scaffolded configs pass the same validator the CLI uses."""

    def test_2d_flow_valid(self):
        cfg = build_case(dim=2, nx=200, ny=50, name="p", viscosity=1e-4)
        rc, _ = _validate(cfg, 2)
        assert rc == 0

    def test_3d_flow_valid(self):
        cfg = build_case(dim=3, nx=20, ny=16, nz=12, name="v3d")
        rc, _ = _validate(cfg, 3)
        assert rc == 0

    def test_full_multiphysics_valid(self):
        cfg = build_case(
            dim=2, nx=100, ny=100, name="full",
            temperature=True, chemistry=True,
            geometry={"wood": {"type": "cylinder", "center": [0.05, 0.05, 0],
                               "radius": 0.01, "height": 0.005}},
        )
        rc, _ = _validate(cfg, 2)
        assert rc == 0

    def test_radiation_with_temperature_valid(self):
        cfg = build_case(dim=2, nx=80, ny=40, temperature=True, radiation=True)
        rc, _ = _validate(cfg, 2)
        assert rc == 0


class TestBuildCaseShape:
    """Structural invariants of the generated config."""

    def test_geometry_from_cells_and_dx(self):
        cfg = build_case(dim=2, nx=200, ny=50, dx=1e-3)
        assert cfg["spaceControl"]["geometry"] == [0.2, 0.05]

    def test_3d_geometry_includes_z(self):
        cfg = build_case(dim=3, nx=20, ny=16, nz=12, dx=0.01)
        assert cfg["spaceControl"]["geometry"] == [0.2, 0.16, 0.12]

    def test_velocities_always_three_component(self):
        cfg = build_case(dim=2, nx=50, ny=50, inlet_velocity=[0.05, 0.0])
        inlet = cfg["boundaryCondition"]["left"]["flow"]
        assert inlet["velocity"] == [0.05, 0.0, 0.0]
        assert cfg["initialCondition"]["flow"]["velocity"] == [0.0, 0.0, 0.0]

    def test_custom_bc(self):
        cfg = build_case(dim=2, nx=50, ny=50,
                         bc={"left": "periodic", "right": "periodic",
                             "down": "wall", "up": "wall"})
        assert cfg["boundaryCondition"]["left"]["flow"]["type"] == "periodic"
        # non-inlet faces carry no velocity
        assert "velocity" not in cfg["boundaryCondition"]["left"]["flow"]

    def test_body_force(self):
        cfg = build_case(dim=2, nx=50, ny=50, body_force=[1e-4, 0.0])
        assert cfg["flowProperties"]["bodyForce"]["x"] == 1e-4

    def test_invalid_args_rejected(self):
        import pytest

        with pytest.raises(ValueError):
            build_case(dim=4)
        with pytest.raises(ValueError):
            build_case(dim=2, nx=50, ny=50, nz=4)  # 2D must have nz=1
        with pytest.raises(ValueError):
            build_case(dim=2, streaming="nope")


class TestWriteCase:
    """write_case round-trips through the YAML parser."""

    def test_write_round_trip(self, tmp_path):
        import ruamel.yaml

        cfg = build_case(dim=2, nx=50, ny=50, name="rt")
        path = write_case(cfg, str(tmp_path / "rt.yaml"))
        p = Path(path)
        assert p.exists()
        loaded = ruamel.yaml.YAML().load(p.read_text(encoding="utf-8"))
        assert loaded["spaceControl"]["geometry"] == cfg["spaceControl"]["geometry"]
        assert loaded["basic"]["name"] == "rt"

    def test_write_creates_parent_dirs(self, tmp_path):
        cfg = build_case(dim=2, nx=10, ny=10)
        path = write_case(cfg, str(tmp_path / "a" / "b" / "c.yaml"))
        assert Path(path).exists()


class TestBuildCaseRadiationSection:
    """radiation=True 必须真的辐射：module 开关 + radiationProperties 段一起给。"""

    def test_radiation_emits_default_section(self):
        cfg = build_case(dim=2, nx=40, ny=20, temperature=True, radiation=True)
        rad = cfg["radiationProperties"]
        assert rad["type"] == "mean_temp"
        assert rad["Tambient"] == 300.0
        assert cfg["module"]["radiation"] is True

    def test_radiation_custom_section_passthrough(self):
        section = {"type": "mean_temp", "Tambient": 879.0, "surfaceSV": 13}
        cfg = build_case(dim=2, nx=40, ny=20, temperature=True, radiation=True,
                         radiation_properties=section)
        assert cfg["radiationProperties"]["surfaceSV"] == 13
        assert cfg["radiationProperties"]["Tambient"] == 879.0

    def test_radiation_false_with_section_rejected(self):
        import pytest

        with pytest.raises(ValueError, match="radiation=False"):
            build_case(dim=2, nx=40, ny=20,
                       radiation_properties={"type": "mean_temp"})

    def test_radiation_section_validated(self):
        cfg = build_case(dim=2, nx=40, ny=20, temperature=True, radiation=True)
        rc, _ = _validate(cfg, 2)
        assert rc == 0


class TestBuildCaseSteadyState:
    def test_steady_state_passthrough(self):
        ss = {"enabled": True, "checkInterval": 0.1,
              "velocityTolerance": 1e-6, "temperatureTolerance": 0.01}
        cfg = build_case(dim=2, nx=40, ny=20, steady_state=ss)
        assert cfg["steadyState"]["enabled"] is True
        assert cfg["steadyState"]["checkInterval"] == 0.1

    def test_no_steady_state_by_default(self):
        cfg = build_case(dim=2, nx=40, ny=20)
        assert "steadyState" not in cfg


class TestBuildCaseEosSpelling:
    """The factory declares the canonical `compressible` spelling .

    WHY: ``build_case`` feeds every programmatic case, and ``write_case`` writes
    YAML that ships in ``examples/``.  A legacy spelling here would make every
    generated run log the loader's legacy-alias warning -- and that warning is
    the only signal that the shipped corpus is drifting back to the removed
    name.  Pin the factory at the source (the enum default) instead of pinning
    the log, and keep an activity leg so the warning check cannot pass on a
    loader that never warns at all.
    """

    _BASE = {"viscosity": {"type": "constant", "value": 1e-4}}

    class _Stub:
        """The surface `load_flow_properties` touches on a non-axial solver."""

        def __init__(self):
            self.eos = None
            self.visco = None

        def set_viscosity(self, value):
            self.visco = value

    def _load(self, flow_props):
        import logging

        from LBM.config._config_loader import load_flow_properties

        recs = []

        class _H(logging.Handler):
            def emit(self, record):
                recs.append(record.getMessage())

        logger = logging.getLogger("test_case_factory_eos")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        for h in list(logger.handlers):
            logger.removeHandler(h)
        logger.addHandler(_H())
        lb = self._Stub()
        load_flow_properties({"flowProperties": flow_props}, lb, logger)
        return lb, recs

    def test_generated_config_declares_canonical_eos(self):
        for cfg in (
            build_case(dim=2, nx=8, ny=8),
            build_case(dim=3, nx=8, ny=8, nz=8),
            build_case(dim=2, nx=8, ny=8, temperature=True, chemistry=True),
        ):
            assert cfg["flowProperties"]["eos"] == "compressible"

    def test_generated_config_loads_without_a_legacy_warning(self):
        cfg = build_case(dim=2, nx=8, ny=8)
        lb, recs = self._load(dict(cfg["flowProperties"]))
        assert lb.eos.name == "COMPRESSIBLE"
        assert [r for r in recs if "legacy spelling" in r] == []

    def test_the_legacy_leg_is_still_loud(self):
        """Activity leg: a legacy spelling must still be accepted *and* named."""
        lb, recs = self._load({**self._BASE, "eos": "weakly_compressible"})
        assert lb.eos.name == "COMPRESSIBLE"
        assert [r for r in recs if "legacy spelling" in r], recs
