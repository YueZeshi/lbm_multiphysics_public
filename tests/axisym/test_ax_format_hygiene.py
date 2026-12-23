"""Format-hygiene gates for the axisymmetric solver .

Every gate here pins a no-silent-degradation rule that the audit found was
only convention: out-of-range enum knobs must fail loudly instead of running
the `ti.static(...) else` branch forever, and dead code/docstring mismatches
must not resurrect.
"""
import logging

import numpy as np
import pytest

pytest.importorskip("taichi")

from LBM.util.flag import (  # noqa: E402
    COLLISION_MODEL,
    FLUID_STATE_EQUATION,
    STREAMING_MODEL,
)

pytestmark = pytest.mark.slow

_NR, _NZ = 8, 8


def ti_init_quiet():
    import taichi as ti

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=False)


def _apply_flow_properties(flow_properties):
    """Build a bare ax solver and push `flow_properties` through the loader."""
    from LBM.config._config_loader import load_flow_properties
    from LBM.LBM_ax import LBM2DAxialSolver

    ti_init_quiet()
    s = LBM2DAxialSolver(Lx=float(_NR), Ly=float(_NZ), nz=_NZ, dx=1.0,
                         dt=1.0, isChemical=True)
    load_flow_properties(
        {"flowProperties": {
            "viscosity": {"type": "constant", "value": 0.01},
            **flow_properties,
        }},
        s, logging.getLogger("test_hygiene"),
    )
    return s


def _solver(**kw):
    import taichi as ti

    from LBM.LBM_ax import LBM2DAxialSolver

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=False)
    return LBM2DAxialSolver(Lx=float(_NR), Ly=float(_NZ), nz=_NZ, dx=1.0,
                            dt=1.0, **kw)


class TestEnumValidation:
    def test_invalid_collision_model_raises_at_construction(self):
        """An out-of-range collision integer used to silently run BGK forever
        (the kernels dispatch `if ti.static(MRT) ... else <BGK>`)."""
        with pytest.raises(ValueError, match="collision model"):
            _solver(collision_model=2)

    def test_valid_collision_ints_are_coerced_to_the_enum(self):
        s = _solver(collision_model=1)
        assert s.collision_model.name == "MRT"

    def test_unknown_streaming_raises_at_step_not_silent_ab(self):
        """ET reached the step() else branch and silently ran AB."""
        s = _solver(streaming_model=STREAMING_MODEL.ET)
        s.flow.init_flow_strict()
        s.set_time_lattice(1.0)
        with pytest.raises(NotImplementedError, match="streaming model"):
            s.step()

    def test_info_displays_enum_names(self):
        s = _solver()
        assert "Streaming: AB" in s.description()
        assert "SLBM" not in [l for l in s.description().splitlines()
                              if "Streaming" in l][0]


class TestFlowFormatMatrix:
    """Format-selector removal gates (the selector itself is gone)."""

    def test_bare_slbm_carries_no_strict_residue(self):
        """The constructor used to leave `_strict_flow=True` on SLBM, which
        made the checkpoint format tag lie and the config-loader drho hint
        chain recommend the strict-AB key on an SLBM solver.

        The private flag is now a read-only property: it is derived from
        ``streaming_model``, so it cannot carry a stale residue at all.
        """
        s = _solver(streaming_model=STREAMING_MODEL.SLBM)
        assert s.strict_flow is False
        with pytest.raises(AttributeError):
            s._strict_flow  # the backing field is deleted, not just hidden

    def test_plain_flow_is_gone_and_says_so(self):
        """The plain-f Zhou (2008) format was removed.

        `set_plain_flow` survives only as a raising stub: a script that still
        reaches for it must learn WHY it stopped working, rather than either
        getting an AttributeError or — far worse — silently running strict and
        reporting numbers under a label that no longer describes the scheme.
        """
        s = _solver()
        assert not hasattr(s, "_plain_flow"), (
            "the plain format is removed; the flag must not come back")
        for call in (s.set_plain_flow, s.set_zhou2008_flow):
            with pytest.raises(ValueError, match="removed"):
                call(True)
            # the message must name the sole surviving format and tell the
            # caller to delete the call, not just say "removed"
            with pytest.raises(ValueError, match="exactly one format"):
                call(True)
        with pytest.raises(ValueError, match="removed"):
            s.set_plain_flow(False)

    def test_config_loader_accepts_slbm_without_flowformat(self, caplog):
        """`axisym + streaming: slbm` has no format-selector call any more: the
        constructor derives ``strict_flow = False`` from the streaming model,
        and the loader must take that same bare path."""
        from LBM.config._config_loader import initialize_lbm_solver

        ti_init_quiet()
        from LBM.LBM_ax import LBM2DAxialSolver

        logger = logging.getLogger("test_hygiene")
        with caplog.at_level(logging.INFO, logger="test_hygiene"):
            lb = initialize_lbm_solver(
                LBM2DAxialSolver, 8.0, 8.0, 1, 1.0, 1.0, "t",
                False, False, False, False,
                STREAMING_MODEL.SLBM, COLLISION_MODEL.BGK, logger,
            )
        assert lb.strict_flow is False
        assert any("SLBM" in r.message for r in caplog.records)

    def test_the_removed_flowformat_key_raises_by_name(self):
        """R86 flip: this leg used to pin the "not combinable with SLBM" guard
        (an explicit ``flowFormat`` on an SLBM solver must raise).  With the key
        deleted, EVERY config that still carries it must die by name — the
        loader must reach the removal block instead of the unknown-key warning.
        """
        from LBM.config._config_loader import load_basic_config

        with pytest.raises(ValueError) as excinfo:
            load_basic_config(
                {"basic": {"name": "t", "dimension": 2, "arch": "cpu",
                           "flowFormat": "strict"}},
                logging.getLogger("test_hygiene"))
        msg = str(excinfo.value)
        assert "basic.flowFormat was removed" in msg, msg
        assert "Delete the basic.flowFormat key from the config." in msg, msg
        # and it is the removal block, not the unknown-key path: that path only
        # warns, so a warning-only outcome would have no exception at all.

    @pytest.mark.parametrize("value", ["guo2009", "legacy", False, 1])
    def test_removed_flowformat_rejects_every_value(self, value):
        """Even a falsy/non-string value must hit the removal block (the old
        falsy guard silently defaulted, which is exactly the silent downgrade
        the removal exists to prevent)."""
        from LBM.config._config_loader import load_basic_config

        with pytest.raises(ValueError, match=r"basic\.flowFormat was removed"):
            load_basic_config(
                {"basic": {"name": "t", "dimension": 2, "arch": "cpu",
                           "flowFormat": value}},
                logging.getLogger("test_hygiene"))

    def test_unknown_eos_value_raises_not_prefix_matched(self):
        """`eos: idealfoo` used to startswith-match into the compressible branch."""
        with pytest.raises(ValueError, match="Unknown EOS"):
            _apply_flow_properties({"eos": "idealfoo"})

    def test_eos_compressible_is_canonical_and_ideal_gas_still_loads(self):
        """ rename: the flag pair is compressible | incompressible.

        `ideal_gas` is a legacy YAML spelling: it must keep loading (gitignored
        per-machine configs exist) and must land on the SAME enum member, so a
        rename can never split into two different flags.
        """
        canon = _apply_flow_properties({"eos": "compressible"})
        assert canon.eos == FLUID_STATE_EQUATION.COMPRESSIBLE
        legacy = _apply_flow_properties({"eos": "ideal_gas"})
        assert legacy.eos == FLUID_STATE_EQUATION.COMPRESSIBLE
        assert legacy.eos is canon.eos

    def test_legacy_eos_spelling_warns_once(self, caplog):
        """A renamed-but-accepted spelling is named, not silently translated."""
        caplog.set_level(logging.WARNING)
        _apply_flow_properties({"eos": "weakly_compressible"})
        hits = [r for r in caplog.records if "legacy spelling" in r.getMessage()]
        assert hits, "the legacy spelling must be named in the log"


    def test_vdw_on_ax_raises_naming_the_solver(self):
        with pytest.raises(ValueError, match="not implemented on"):
            _apply_flow_properties({"eos": "vdw", "vdw": {"a": 1.0, "b": 1.0}})

    def test_checkpoint_rejects_cross_format_population_semantics(self):
        """strict stores G = r*f, the removed plain format stored plain f — the
        on-disk tag must still refuse a cross-format import.

        The tag is deliberately KEPT on disk (R43) so old archives are readable
        and refusing, not silently reinterpreted. Both halves of the gate are
        pinned (repo rule: a raise leg needs its same-family accept leg): a
        plain-tagged archive into a strict solver raises, and a strict-tagged
        archive loads. The writer's tag mapping is checked first so the two
        legs cannot both drift.
        """
        s_strict = _solver()
        tag_strict = 1 if s_strict.strict_flow else 0
        assert tag_strict == 1, "the strict solver must tag its own archives 1"

        def _archive(flow_format_tag, scalar_mode=20):
            """An npz-shaped mapping holding every key read before the gate."""
            return {
                "tLattice": np.array([0]),
                "aa_layout": np.array([0], dtype=np.int8),
                "scalar_stream_mode": np.array([scalar_mode], dtype=np.int8),
                "flow_format": np.array([flow_format_tag], dtype=np.int8),
                "even_step": s_strict.even_step.to_numpy(),
                "t": s_strict.t.to_numpy(),
            }

        # reject leg: 2 = a plain-era (plain f) archive.  The format is gone, so
        # this is no longer a "wrong format, pick another" mismatch — the
        # populations carry a meaning the code can no longer produce or read,
        # and the message has to say the format was removed.
        with pytest.raises(ValueError) as excinfo:
            s_strict._ckpt_load_metadata(_archive(2))
        msg = str(excinfo.value)
        assert "removed" in msg and "plain-f Zhou (2008)" in msg, msg

        # reject leg: a scalar stream mode other than 20 written by the retired
        # zoo — the tag survives on disk, the mode does not.
        with pytest.raises(ValueError) as excinfo:
            s_strict._ckpt_load_metadata(_archive(1, scalar_mode=16))
        msg = str(excinfo.value)
        assert "retired scalar stream mode" in msg and "16" in msg, msg

        # accept leg: the matching tag loads and restores the metadata
        s_strict._ckpt_load_metadata(_archive(1))
        assert int(s_strict.tLattice) == 0

    def test_checkpoint_strict_tag_cannot_enter_an_slbm_solver(self):
        """SLBM stores no directional populations, so a strict-tagged archive
        is unloadable regardless of what the file says about itself."""
        s_slbm = _solver(streaming_model=STREAMING_MODEL.SLBM)
        assert s_slbm.strict_flow is False
        archive = {
            "tLattice": np.array([0]),
            "aa_layout": np.array([0], dtype=np.int8),
            "scalar_stream_mode": np.array([20], dtype=np.int8),
            "flow_format": np.array([1], dtype=np.int8),
            "even_step": s_slbm.even_step.to_numpy(),
            "t": s_slbm.t.to_numpy(),
        }
        with pytest.raises(ValueError, match="but this solver is SLBM"):
            s_slbm._ckpt_load_metadata(archive)

    def test_check_valid_accepts_strict_with_directed_z_face(self):
        """The contract that used to be plain's only — axial-periodic z faces —
        is the strict path's too: the Zou-He directed-face closure is wired, so
        a driven duct is a legal strict config (it was plain that had to be
        rejected here)."""
        s = _solver()  # ctor default is already strict
        assert s.strict_flow is True
        s.bc = [0, 3, 1, 2]  # axis, wall, inlet, outlet (directed!)
        s.check_valid()  # must NOT raise


class TestConfigSilentDegradation:
    """Loader/app gates: wrong configs must fail loudly, correct ones byte-
    identically (Phase 3 of the hygiene pass)."""

    def _logger(self):
        return logging.getLogger("test_hygiene")

    def test_basic_section_unknown_key_warns(self, caplog):
        """`axiym: true` (typo) used to silently run the CARTESIAN 2D solver:
        the unknown basic key now warns by name."""
        from LBM.config._config_loader import load_basic_config

        cfg = {"basic": {"name": "t", "dimension": 2, "axiym": True,
                         "arch": "cpu"}}
        with caplog.at_level(logging.WARNING, logger="test_hygiene"):
            load_basic_config(cfg, self._logger())
        assert any("axiym" in r.message and "NOT running what you think"
                   in r.message for r in caplog.records)

    def test_basic_section_known_keys_stay_silent(self, caplog):
        from LBM.config._config_loader import load_basic_config

        cfg = {"basic": {"name": "t", "dimension": 2, "axisym": True,
                         "author": "x", "date": "2026-09", "arch": "cpu"}}
        with caplog.at_level(logging.WARNING, logger="test_hygiene"):
            load_basic_config(cfg, self._logger())
        assert not [r for r in caplog.records
                    if "not a recognized basic-section key" in r.message]

    def test_basic_section_units_key_stays_silent(self, caplog):
        """`basic.units` IS consumed — it must not be reported as inert.

        The SI-first migration  writes `units: si` into 153
        configs and `yaml_units()` reads it at every driver parse point, but the
        key was missing from `_BASIC_KEYS`, so each of those runs was told
        "It has NO effect — the solver is NOT running what you think" while the
        loader was in fact converting its inlet velocities.  Found from a test fixture that printed the warning.  Both legal
        values are covered (the accept half of the rule "a raise leg needs its
        accept leg"), and the reading side is asserted, not just the silence.
        """
        from LBM.config._config_loader import load_basic_config, yaml_units

        for value in ("si", "lattice"):
            cfg = {"basic": {"name": "t", "dimension": 2, "arch": "cpu",
                             "units": value}}
            with caplog.at_level(logging.WARNING, logger="test_hygiene"):
                load_basic_config(cfg, self._logger())
            assert not [r for r in caplog.records
                        if "not a recognized basic-section key" in r.message], value
            assert yaml_units(cfg) == value, value
        # and the default stays the historical lattice semantics
        assert yaml_units({"basic": {}}) == "lattice"

    def test_unknown_streaming_value_raises(self):
        """The fallback used to depend on the machine (aa on cuda, ab else)."""
        from LBM.config._config_loader import load_basic_config

        with pytest.raises(ValueError, match="unrecognized"):
            load_basic_config({"basic": {"name": "t", "dimension": 2,
                                         "streaming": "ab1"}},
                              self._logger())

    def test_unknown_collision_value_raises(self):
        from LBM.config._config_loader import load_basic_config

        with pytest.raises(ValueError, match="unrecognized"):
            load_basic_config({"basic": {"name": "t", "dimension": 2,
                                         "collision": "bgkk"}},
                              self._logger())

    def test_species_conductivity_unknown_type_raises(self):
        """The thermo/diff/viscosity loaders all raised; conductivity used to
        silently drop the section."""
        s = _solver(isChemical=True)
        from LBM.config._config_loader import _load_specie_conductivity

        with pytest.raises(ValueError, match="conductivity.type"):
            _load_specie_conductivity("A", {"type": "constante"}, s,
                                      self._logger())

    def test_ax_set_specie_rejects_nonpositive_molemass(self):
        s = _solver(isChemical=True)
        # The src message names the physical quantity as ``molar_mass`` (the
        # legacy key/attr spelling ``molemass`` was renamed); pin the loud name
        # the caller actually sees.
        with pytest.raises(ValueError, match="molar_mass"):
            s.set_specie("A", False, 0.0)

    def test_ax_set_specie_bc_rejects_bad_face_and_unknown_name(self):
        s = _solver(isChemical=True)
        s.set_specie("A", False, 1.0)
        with pytest.raises(ValueError, match="face"):
            s.set_specie_BC("A", 4, 1)
        with pytest.raises(ValueError, match="unknown species"):
            s.set_specie_BC("B", 3, 1)

    def test_ax_set_specie_diff_rejects_negative(self):
        s = _solver(isChemical=True)
        s.set_specie("A", False, 1.0)
        with pytest.raises(ValueError, match="diffusivity"):
            s.set_specie_diff("A", -0.1)

    def test_species_state_typo_raises_not_skips(self):
        """A typo'd state used to SKIP the species registration with only a
        warning; the case then ran without it."""
        from LBM.config._config_loader import _load_input_species

        s = _solver(isChemical=True)
        with pytest.raises(ValueError, match="state"):
            _load_input_species(
                {"species": {"A": {"state": "fluid1", "molemass": 28.0}}},
                s, False, self._logger())

    def test_darcy_high_on_ax_is_admitted_and_arms_the_stable_lane(self):
        """ax implements darcy-high : the config path must ARM it.

        This leg used to assert a refusal ("not implemented on").  It now pins
        the opposite contract, and pins the reason ax needs its own meaning for
        the key: ax dispatches its drag on two FLAGS, not on ``poro_model``, so
        a loader that only set the model id would run the default Pade lane
        (reflecting past beta = 2) while reporting itself as darcy-high.
        """
        from LBM.config._config_loader import load_porous_config
        from LBM.util.flag import PORO_MODEL

        s = _solver()
        s.poro_model = PORO_MODEL.DARCY
        load_porous_config({"porousMedia": {"model": "darcy-high", "darcy": 1.0}},
                           s, self._logger())
        assert s.poro_model == PORO_MODEL.DARCY_HIGH
        assert s._drag_seed_compensation is True, (
            "darcy-high did not arm the A22 derived drag velocity — the run "
            "would silently use the default lane"
        )
        assert s._drag_exact_expint is True, (
            "darcy-high did not arm the exact integrator — the run would "
            "silently use the reflecting Pade lane past beta = 2"
        )

    def test_darcy_high_setter_arms_the_same_lane_as_the_config_path(self):
        """API and config paths must end in the identical lane (no half-arm)."""
        from LBM.LBM_ax import LBM2DAxialSolver
        from LBM.util.flag import COLLISION_MODEL, PORO_MODEL, STREAMING_MODEL

        s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                             isPoro=True,
                             streaming_model=STREAMING_MODEL.AB,
                             collision_model=COLLISION_MODEL.BGK)
        import numpy as np
        s.set_poro_Darcy_high(np.full(s.solid.shape, 0.5, dtype=np.float32), 2.0)
        assert s.poro_model == PORO_MODEL.DARCY_HIGH
        assert (s._drag_seed_compensation, s._drag_exact_expint) == (True, True)
        # coefficient semantics are inherited from set_poro_Darcy (dx**2 scaling
        # of the physical m^-2 input), so a config that only swaps the model
        # keeps them.
        assert float(s.coefDarcy.to_numpy().max()) == pytest.approx(
            2.0 * 0.5, rel=1e-6
        )

    def test_darcy_high_rejects_paths_where_the_lane_cannot_act(self):
        """SLBM / plain (Zhou2008) have no drag solve: reject by name.

        SLBM stores no populations; plain uses exact halfway bounce-back with
        no Darcy solve.  On those paths the two flags would silently no-op, so
        the setter refuses (no-silent-degradation) instead of reporting a lane
        it cannot deliver.  Zhou2008 is in fact refused one level EARLIER, at
        the format switch (it has no porous drag at all) — that stronger gate is
        pinned here too, so neither layer can rot unnoticed.
        """
        import numpy as np

        from LBM.LBM_ax import LBM2DAxialSolver
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

        slbm = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                                isPoro=True,
                                streaming_model=STREAMING_MODEL.SLBM,
                                collision_model=COLLISION_MODEL.BGK)
        with pytest.raises(NotImplementedError, match="set_poro_Darcy_high"):
            slbm.set_poro_Darcy_high(
                np.full(slbm.solid.shape, 0.5, dtype=np.float32), 1.0)

        plain = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                                 isPoro=True,
                                 streaming_model=STREAMING_MODEL.AB,
                                 collision_model=COLLISION_MODEL.BGK)
        # The format switch is gone entirely: the constructor is strict by
        # construction, so there is no longer a "switch to plain then hit the
        # porous guard" path. What survives is the raising tombstone, and it
        # must name the removal and the sole surviving format.
        assert plain.strict_flow is True
        with pytest.raises(ValueError) as excinfo:
            plain.set_plain_flow(True)
        msg = str(excinfo.value)
        assert "removed" in msg and "exactly one format" in msg, msg

    def test_darcy_high_rejects_axis_drag_physical(self):
        """A22-b guard: the two velocity conventions must never both be armed."""
        import numpy as np

        from LBM.LBM_ax import LBM2DAxialSolver
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

        s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                             isPoro=True,
                             streaming_model=STREAMING_MODEL.AB,
                             collision_model=COLLISION_MODEL.BGK)
        s.set_axis_drag_physical(True)
        with pytest.raises(ValueError, match="axisDragPhysical"):
            s.set_poro_Darcy_high(np.full(s.solid.shape, 0.5, dtype=np.float32), 1.0)

    @pytest.mark.parametrize("key,value", [
        ("cylCorrection", -0.5), ("cylCorrection", 0.5), ("cylCorrection", 1.0),
        ("coolEnhance", 1.0), ("coolEnhance", 5.0),
    ])
    def test_retired_calibrated_knobs_are_rejected_by_name(self, key, value):
        """The two calibrated multipliers are gone from the kernel, so the keys
        must be rejected for EVERY value -- including the neutral ones (1.0 / 0.0):
        accepting `cylCorrection: 0` would keep a dead knob alive and let a leg
        look configured while nothing reads it."""
        from LBM.config._config_loader import load_radiation_properties

        s = _solver()
        with pytest.raises(ValueError, match=key):
            load_radiation_properties(
                {"radiationProperties": {
                    "model": "mean_temp",
                    key: value,
                    "emissivity": 0.9, "exchangeCoef": 10.0,
                    "Tamb": 300.0, "Tmax": 2000.0}},
                s, True, self._logger())

    def _therm_ic(self, thermal):

        from LBM.app import _load_thermal_ic

        ti_init_quiet()
        from LBM.LBM_ax import LBM2DAxialSolver

        s = LBM2DAxialSolver(Lx=8.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                             isThermal=True)
        _load_thermal_ic({"thermal": thermal}, s, self._logger())
        return s

    def test_thermal_ic_empty_raises(self):
        with pytest.raises(ValueError, match="needs a temperature"):
            self._therm_ic({"comment": "no temperature keys"})

    def test_thermal_ic_tf_only_raises(self):
        """TF alone used to silently initialize TS at 0 K (negative
        normalized)."""
        with pytest.raises(ValueError, match="0 K"):
            self._therm_ic({"TF": 700.0})

    def test_thermal_ic_ts_only_raises(self):
        """The guard is symmetric — the mirror of the TF leg above."""
        with pytest.raises(ValueError, match="0 K"):
            self._therm_ic({"TS": 700.0})

    def test_thermal_ic_both_tf_and_ts_still_work(self):
        """The fully-specified per-field entry must load (merged-develop fix).

        The first version of the guard raised whenever `T` was absent, so
        `thermal: {TF: 873, TS: 700}` — the shape
        `configs/ax_strict_conservation.yaml` (the strict conservation ledger
        fixture) uses — died at `_load_initial()` even though it is a correct
        config.  Hygiene's rule is that only *wrong* configurations get
        louder; this leg pins the accept half of that contract, which neither
        of the two raise legs above could catch.
        """
        s = self._therm_ic({"TF": 873.0, "TS": 700.0})
        tf = s.TF.S.to_numpy()
        ts = s.TS.S.to_numpy()
        assert abs(float(tf.mean()) - float(s.TF.get_normalized_value(873.0))) < 1e-6
        assert abs(float(ts.mean()) - float(s.TS.get_normalized_value(700.0))) < 1e-6

    def test_thermal_ic_uniform_t_still_works(self):
        s = self._therm_ic({"T": 700.0})
        tf = s.TF.S.to_numpy()
        assert abs(float(tf.mean()) - float(s.TF.get_normalized_value(700.0))) < 1e-6
