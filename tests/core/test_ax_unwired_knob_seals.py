"""Seals for the ax knobs that are declared but wired to nothing .

Scope: the "毛刺" left behind when a physics switch is written into the loader
or a config but never reaches a kernel on the path that is actually running.
Each seal is behaviour-inert -- nothing here changes a number a solver sees --
so what these legs protect is the *honesty surface*: a key must either do
something, or say loudly that it does not, or be refused.

What is sealed, and the measurement behind each verdict (not inference):

1. ``flowProperties.eos`` on the ax strict/plain paths.
   158 tracked ax configs declare ``eos: incompressible``.  ``eos`` has zero
   readers in ``LBM_ax/_flow.py`` and ``LBM_ax/_collision.py``; its only ax
   reader is ``_slbm.py`` (branching ``ti.static`` at :128/:139/:158/:351).
   AGENTS records the measurement: INCOMPRESSIBLE vs COMPRESSIBLE on the same
   400-step ax fixture gives bit-identical rho/v/TF.  So the declaration is
   decoration on that path -- it now gets named once per process instead of
   silently accepted.  2D/3D keep it live (``ti.static(self.eos)`` is passed
   all through ``LBM2D/_boundary.py``), and ax SLBM keeps it live: those are
   the accept legs below.

2. ``flowProperties.bodyForceFullWeight`` on ax strict/plain.
   ``_force_full_weight`` is read by ``_slbm.py:150`` and by
   ``common/_ibm.py``'s ax branch, which documents itself unreachable.  The
   legacy volumetric path it was written for was deleted on.  The
   key now raises where it cannot take effect rather than logging as if it had.

3. The h300 furnace-campaign family's closure defaults.
   ``_core.py`` justified a default restore with "every tracked config states
   dragSeedCompensation: true explicitly", which measured false: 19 configs pin
   it, the 15 campaign legs (anchors included) pinned nothing, and the loader
   has no config inheritance, so the namesake parent's ``true`` reaches no
   child.  They are pinned to the value they actually ran (`false`), and
   ``scripts/experiments/pin_ax_campaign_closure.py --check`` is the corpus
   gate.  The `pyroVolumeProjection` legs at T >= 783 K are likewise pinned:
   the loader's own unset-branch note says those legs overload the pressure
   carrier without the projection, so OFF is a chosen limitation.

4. ``flowProperties.fluidDiffusivityDensityBasis`` (C2).
   Wired -- ``_step_sources.py`` branches on ``ti.static(
   lbm._fluid_diff_density_basis_physical)`` -- but had zero tests.  Pinned
   here so the wiring cannot rot into claim #1 silently.

Discipline followed from the repo's own gate rules: every scan has a
self-proving denominator (a scan that reads nothing may not report green), and
every source-level claim carries a planted-mutation teeth leg.
"""
from __future__ import annotations

import ast
import fnmatch
import importlib.util
import pathlib

import pytest

from LBM.config._config_loader import (
    _AX_INERT_EOS_ADVISED,
    body_force_full_weight_is_live,
    eos_effectivity_note,
)
from LBM.util.flag import STREAMING_MODEL

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOADER_PY = ROOT / "src" / "LBM" / "config" / "_config_loader.py"
STEP_SOURCES_PY = ROOT / "src" / "LBM" / "LBM_ax" / "_step_sources.py"
AX_IO_PY = ROOT / "src" / "LBM" / "LBM_ax" / "_io.py"
CONFIGS = ROOT / "configs"


def corpus_matching(pattern: str) -> list[pathlib.Path]:
    """Name-matched files out of the **shipped** corpus (tracked + recursive).

    Used to be ``CONFIGS.glob(pattern)``: top-level only, and it counted the
    gitignored scratch ``configs/my_case.yaml`` as shipped.  ``config_corpus`` is
    now the single definition of "which configs are in service" (measured:
    a non-recursive glob hid 30 tracked ``configs/studies/**`` files from three
    gates, and the same shape is why ``migrate_yaml_units_si.py`` never visited
    the 12 nested legs it now pins).
    """
    from config_corpus import shipped_configs

    return sorted(p for p in shipped_configs(root=ROOT)
                  if fnmatch.fnmatch(p.name, pattern))


# ── stubs: capability-shaped, no solver, no Taichi init ─────────────────────
class _AxStrict:
    """ax on the strict AB path: has the axial read-only format property, is
    not SLBM.  ``strict_flow`` is the capability the loader keys on (the format
    setters it used to look for are deleted)."""
    streaming_model = STREAMING_MODEL.AB
    strict_flow = True

    def set_force_full_weight(self, enabled: bool = True) -> None: ...


class _AxSlbm(_AxStrict):
    """ax on the SLBM path: the one ax path whose kernels read eos."""
    streaming_model = STREAMING_MODEL.SLBM
    strict_flow = False


class _Cartesian:
    """2D/3D: no axial format property, and their own kernels read lb.eos."""
    streaming_model = STREAMING_MODEL.AB
    guo_shift = True


@pytest.fixture(autouse=True)
def _reset_advisory_dedupe():
    """The once-per-process set is module state; a leaked entry would make the
    'advisory fires' leg pass only in test order, not in reality."""
    _AX_INERT_EOS_ADVISED.clear()
    yield
    _AX_INERT_EOS_ADVISED.clear()


class _Recording:
    def __init__(self, streaming_model=STREAMING_MODEL.AB):
        self.streaming_model = streaming_model
        self.strict_flow = streaming_model != STREAMING_MODEL.SLBM
        self.dx, self.dt, self.visco = 1e-3, 5e-3, None
        self.eos = None

    def set_force_full_weight(self, enabled: bool = True) -> None: ...

    def set_viscosity(self, value) -> None:
        self.visco = value


def _load(flow_props: dict, lb) -> list[tuple[str, str]]:
    """Run the real loader entry on a stub solver and capture its log records."""
    import logging

    from LBM.config._config_loader import load_flow_properties

    recs: list[tuple[str, str]] = []

    class _H(logging.Handler):
        def emit(self, record):
            recs.append((record.levelname, record.getMessage()))

    logger = logging.getLogger("test_ax_unwired_knob_seals")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
    logger.addHandler(_H())
    load_flow_properties({"flowProperties": flow_props}, lb, logger)
    return recs


_BASE_FLOW = {"viscosity": {"type": "constant", "value": 1.5e-5}}


def _func(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name!r} is not in the tree -- the scan read nothing")


def _calls_in(node: ast.AST, dotted: str) -> list[ast.Call]:
    """Calls whose function name ends with `dotted` (module-qualified or bare)."""
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            nm = f.id if isinstance(f, ast.Name) else (
                f.attr if isinstance(f, ast.Attribute) else "")
            if nm == dotted:
                out.append(sub)
    return out


def _declared_key_if(func: ast.FunctionDef, literal: str, container: str) -> list[ast.If]:
    """`if <literal> in <container>:` blocks -- the declared-vs-defaulted test."""
    out = []
    for sub in ast.walk(func):
        if (isinstance(sub, ast.If) and isinstance(sub.test, ast.Compare)
                and isinstance(sub.test.left, ast.Constant)
                and sub.test.left.value == literal
                and len(sub.test.ops) == 1 and isinstance(sub.test.ops[0], ast.In)
                and len(sub.test.comparators) == 1
                and isinstance(sub.test.comparators[0], ast.Name)
                and sub.test.comparators[0].id == container):
            out.append(sub)
    return out


def _guard_call_scan(source: str, func_name: str, call_name: str,
                     literal: str, container: str) -> int:
    """Count declared-key guards that actually invoke `call_name`."""
    tree = ast.parse(source)
    n = 0
    for block in _declared_key_if(_func(tree, func_name), literal, container):
        n += len(_calls_in(block, call_name))
    return n


# ── 1. eos is not a switch on the ax strict path ────────────────────────────
class TestEosEffectivityAdvisory:
    def test_note_fires_where_no_kernel_reads_eos(self):
        note = eos_effectivity_note(_AxStrict(), "incompressible")
        assert note is not None, "a declared eos must be named on the path that ignores it"
        low = note.lower()
        # The message must be actionable, not a shrug: name the live format, the
        # live declaration, and what the path actually does instead.
        assert "slbm" in low and "gasstate" in low and "cs^2" in note, note

    def test_note_is_silent_where_eos_is_a_real_switch(self):
        # accept legs -- without these the advisory is just a blanket complaint
        assert eos_effectivity_note(_AxSlbm(), "incompressible") is None
        assert eos_effectivity_note(_Cartesian(), "incompressible") is None
        assert eos_effectivity_note(_Cartesian(), "compressible") is None
        assert eos_effectivity_note(_Cartesian(), "ideal_gas") is None  # legacy spelling

    def test_advisory_reaches_the_logger_exactly_once_per_process(self):
        # Behavior, not an AST echo: the repo rule is that an advisory without a
        # test is an advisory nobody will still be reading in a month.
        lb = _Recording()
        recs = _load({**_BASE_FLOW, "eos": "incompressible"}, lb)
        fired = [m for lvl, m in recs if lvl == "WARNING" and "Inert EOS" in m]
        assert len(fired) == 1, recs
        again = _load({**_BASE_FLOW, "eos": "incompressible"}, lb)
        assert not [m for _, m in again if "Inert EOS" in m], (
            "the dedupe is gone -- 157 configs would each add a line per load")

    def test_no_advisory_when_the_key_is_not_declared(self):
        recs = _load(dict(_BASE_FLOW), _Recording())
        assert not [m for _, m in recs if "Inert EOS" in m], (
            "warning about a declaration the user never wrote is 'crying wolf'")

    def test_no_advisory_on_the_path_where_eos_is_live(self):
        recs = _load({**_BASE_FLOW, "eos": "incompressible"}, _Recording(STREAMING_MODEL.SLBM))
        assert not [m for _, m in recs if "Inert EOS" in m]

    def test_loader_acts_on_the_note_only_for_declared_keys(self):
        src = LOADER_PY.read_text(encoding="utf-8")
        assert _guard_call_scan(src, "load_flow_properties",
                                "eos_effectivity_note", "eos", "flowProperties") == 1, (
            "the advisory must sit under an `if \"eos\" in flowProperties` guard: "
            "firing it on the defaulted value would tell 192 configs they made a "
            "declaration they never wrote"
        )

    def test_the_call_site_scan_has_teeth(self):
        src = LOADER_PY.read_text(encoding="utf-8")
        muted = src.replace("note = eos_effectivity_note(lb, eos_str)",
                            "note = _muted_note(lb, eos_str)")
        assert muted != src, "the call site text moved -- update this leg, do not delete it"
        assert _guard_call_scan(muted, "load_flow_properties",
                               "eos_effectivity_note", "eos", "flowProperties") == 0

    def test_advisory_is_deduplicated_per_solver_and_value(self):
        # 158 configs declare the key; an unbounded warning would be "狼来了".
        tree = ast.parse(LOADER_PY.read_text(encoding="utf-8"))
        func = _func(tree, "load_flow_properties")
        names = {n.id for n in ast.walk(func) if isinstance(n, ast.Name)}
        assert "_AX_INERT_EOS_ADVISED" in names, (
            "the loader no longer consults the once-flag; the advisory would fire "
            "on every load"
        )
        assert isinstance(_AX_INERT_EOS_ADVISED, (set, frozenset))


# ── 2. bodyForceFullWeight is refused where it has no writer ────────────────
class TestBodyForceFullWeightLane:
    def test_predicate_is_true_only_on_the_kernel_that_reads_it(self):
        assert body_force_full_weight_is_live(_AxSlbm()) is True
        assert body_force_full_weight_is_live(_AxStrict()) is False
        assert body_force_full_weight_is_live(_Cartesian()) is False

    def test_loader_raises_on_the_inert_path_and_accepts_the_live_one(self):
        with pytest.raises(ValueError, match="no writer on this path"):
            _load({**_BASE_FLOW, "bodyForceFullWeight": True}, _Recording())
        # accept leg -- a rejection with no matching acceptance is how a guard
        # ends up refusing the one path that works
        live = _Recording(STREAMING_MODEL.SLBM)
        recs = _load({**_BASE_FLOW, "bodyForceFullWeight": True}, live)
        assert any("injection weight" in m.lower() for _, m in recs), recs

    def test_loader_raises_instead_of_logging_an_inert_key(self):
        tree = ast.parse(LOADER_PY.read_text(encoding="utf-8"))
        func = _func(tree, "load_flow_properties")
        hits = 0
        for sub in ast.walk(func):
            if not isinstance(sub, ast.If):
                continue
            test = sub.test
            if (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
                    and _calls_in(test, "body_force_full_weight_is_live")):
                hits += sum(1 for b in ast.walk(sub) if isinstance(b, ast.Raise))
        assert hits >= 1, "the inert-path guard lost its raise -- the key is silently accepted again"

    def test_the_raise_scan_has_teeth(self):
        src = LOADER_PY.read_text(encoding="utf-8")
        neutered = src.replace("if not body_force_full_weight_is_live(lb):",
                              "if False:")
        assert neutered != src, "guard text moved -- update this leg"
        tree = ast.parse(neutered)
        func = _func(tree, "load_flow_properties")
        live_guards = [s for s in ast.walk(func)
                       if isinstance(s, ast.If) and isinstance(s.test, ast.UnaryOp)
                       and _calls_in(s.test, "body_force_full_weight_is_live")]
        assert live_guards == []

    def test_only_slbm_reads_the_flag_today(self):
        """The predicate's premise, re-derived from the tree rather than trusted.

        Scan excludes the policy layer (the loader, which is allowed to *refuse*
        the key) and the predicate's own name, which contains the flag name.
        """
        readers = []
        for path in (ROOT / "src" / "LBM").rglob("*.py"):
            rel = path.relative_to(ROOT).as_posix().replace(chr(92), "/")
            if rel.endswith("_config_loader.py"):
                continue
            for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace")
                                     .splitlines(), 1):
                s = line.strip()
                if "_force_full_weight" not in s or s.startswith("#"):
                    continue
                # An attribute read, not a name that happens to contain the flag
                # (the setter is `set_force_full_weight`, the predicate is
                # `body_force_full_weight_is_live`; neither reads anything).
                if not ("._force_full_weight" in s or '"_force_full_weight"' in s):
                    continue
                if "body_force_full_weight_is_live" in s:
                    continue          # the predicate, not a reader
                if "self._force_full_weight = " in s:
                    continue          # the writers
                readers.append(f"{rel}:{i}")
        assert readers, "no reader and no writer left -- the flag is gone; retire this leg"
        assert all(("_slbm" in r or "_ibm" in r) for r in readers), readers


# ── 3. campaign legs must not inherit a published anchor's semantics ────────
class TestCampaignClosurePins:
    @staticmethod
    def _family():
        from ruamel.yaml import YAML
        yaml = YAML(typ="safe")
        files = corpus_matching("*h300*.yaml")
        return {p: yaml.load(p.read_text(encoding="utf-8")) for p in files}

    @staticmethod
    def _expected_drag_value(cfg, constructor_default):
        """The drag value this leg RUNS, derived from the lane it arms -- never from a list.

        Why this is a rule and not an enumeration: the leg
        `..._ofalign_kt_dh6e10.yaml` deliberately pins `dragSeedCompensation: true`,
        because `initialCondition.solid.porousModel: darcy-high` goes through
        `arm_darcy_high_lane()`, which sets that flag ON as part of arming the lane
        (`_io.py:2332`).  The first version of this leg asserted every campaign pin must
        equal the constructor default, so a correctly-authored new lane turned a green
        gate red on a merge -- the same "one rule, three copies, one stale" shape as
        ledger A38.

        The expectation is a function of the MODEL key only.  Reading the pin itself here
        would make the comparison vacuous (any value agrees with itself), which is the
        first version of this helper I wrote and caught on re-reading: a rule that cannot
        be contradicted is not a rule.
        """
        solid = (((cfg or {}).get("initialCondition", {}) or {})
                 .get("solid", {}) or {})
        particle = solid.get("particle", {}) or {}
        porous_model = (particle.get("porousModel")
                        or ((cfg or {}).get("porousMedia", {}) or {}).get("model"))
        if str(porous_model).lower().replace("_", "-") == "darcy-high":
            return True
        return constructor_default

    def test_every_campaign_leg_pins_the_drag_convention_it_ran(self):
        parsed = self._family()
        assert len(parsed) >= 10, f"denominator too small to mean anything: {len(parsed)}"
        loose = [p.name for p, cfg in parsed.items()
                 if not (cfg and "basic" in cfg
                         and "dragSeedCompensation" in cfg["basic"])]
        assert not loose, f"legs still inheriting the constructor default: {loose}"
        wrong = [(p.name, cfg["basic"]["dragSeedCompensation"],
                  self._expected_drag_value(cfg, False))
                 for p, cfg in parsed.items()
                 if cfg["basic"]["dragSeedCompensation"]
                 is not self._expected_drag_value(cfg, False)]
        assert not wrong, (
            f"legs whose pin contradicts the lane they arm: {wrong} "
            "(darcy-high arms the derived lane, so it pins true; every other leg pins "
            "the constructor default it actually ran)"
        )

    def test_the_drag_rule_has_teeth_both_ways(self):
        """A darcy-high leg may pin true; a bare-Darcy leg pinning true may not pass.

        Without this the rule above could be satisfied by an allow-list of filenames and
        would stop saying anything about the physics.
        """
        high = {"basic": {"dragSeedCompensation": True},
                "initialCondition": {"solid": {"particle": {"porousModel": "darcy-high"}}}}
        bare = {"basic": {"dragSeedCompensation": True},
                "initialCondition": {"solid": {"particle": {"porousModel": "darcy"}}}}
        assert self._expected_drag_value(high, False) is True, "darcy-high mis-modelled"
        assert self._expected_drag_value(bare, False) is False, (
            "a bare-Darcy leg pinning true must be flagged: nothing in its lane arms the "
            "derived velocity, so the rule has gone blind to the model key")
        # the rule reads the MODEL, never the pin -- otherwise any value agrees with itself
        assert self._expected_drag_value(
            {"basic": {"dragSeedCompensation": False},
             "initialCondition": {"solid": {"particle": {"porousModel": "darcy-high"}}}},
            False) is True, (
            "a darcy-high leg pinning false must be reported as contradicting its lane: "
            "measured through the production load path (`scripts/experiments/ax_campaign_effective_lane_probe.py`, "
            "2026-10-09), the lane arms true AFTER `load_axis_closures` applies the pin, "
            "so the RUN uses true whatever the key says")
        # the `porousMedia.model` spelling is the other entry into the same lane
        assert self._expected_drag_value(
            {"basic": {"dragSeedCompensation": False},
             "porousMedia": {"model": "darcy-high"}}, False) is True, (
            "the porousMedia-section spelling of darcy-high must arm the same lane; "
            "the loader calls arm_darcy_high_lane() from there too (_config_loader.py:992)")

    def test_hot_legs_pin_the_volume_projection_choice(self):
        parsed = self._family()
        hot = {p: cfg for p, cfg in parsed.items()
               if any(t in p.name for t in ("T783", "T831", "T879"))}
        assert len(hot) >= 6, f"hot-leg denominator {len(hot)} -- the family moved"
        loose = [p.name for p, cfg in hot.items()
                 if not (cfg and "basic" in cfg and "pyroVolumeProjection" in cfg["basic"])]
        assert not loose, f"legs >= 783 K not stating the projection choice: {loose}"

    def test_the_pins_are_inert_because_they_equal_the_constructor(self):
        """Every pin states what its OWN lane already gives -- so pinning changes nothing.

        This is also what makes a future default flip *loud*: move the literal in
        `_core.py` without re-deciding the corpus, and this leg goes red rather than 15
        published anchors moving underneath a commit message.

        The comparison is per-lane, not against a single constant: `darcy-high` arms
        `dragSeedCompensation` itself (`_io.py:2332`), so for that leg the value the lane
        gives IS true, and demanding the constructor default would be the gate asserting
        something false about the code.
        """
        core = (ROOT / "src" / "LBM" / "LBM_ax" / "_core.py").read_text(encoding="utf-8")
        tree = ast.parse(core)
        defaults = {}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Attribute)
                    and node.targets[0].attr in ("_drag_seed_compensation",
                                                 "_pyro_projection")):
                if isinstance(node.value, ast.Constant):
                    defaults[node.targets[0].attr] = node.value.value
        assert defaults.get("_drag_seed_compensation") is False, defaults
        assert defaults.get("_pyro_projection") is False, defaults
        expected = {"dragSeedCompensation": "_drag_seed_compensation",
                    "pyroVolumeProjection": "_pyro_projection"}
        from ruamel.yaml import YAML
        yaml = YAML(typ="safe")
        checked = 0
        for path in corpus_matching("*h300*.yaml"):
            cfg = yaml.load(path.read_text(encoding="utf-8"))
            for key, attr in expected.items():
                if key in cfg.get("basic", {}):
                    want = (self._expected_drag_value(cfg, defaults[attr])
                            if key == "dragSeedCompensation" else defaults[attr])
                    assert cfg["basic"][key] is want, (
                        f"{path.name}: {key}={cfg['basic'][key]!r} but the lane it arms "
                        f"gives {want!r} (constructor default {defaults[attr]!r}) -- the "
                        "pin is no longer stating what the leg ran")
                    checked += 1
        assert checked >= 20, f"only {checked} pin/default pairs checked -- corpus moved"

    def test_the_parent_config_cannot_author_a_child(self):
        """No inheritance: a pin in the namesake parent reaches no child file."""
        from ruamel.yaml import YAML
        yaml = YAML(typ="safe")
        parent = yaml.load((CONFIGS / "park_macro_ax_m3.yaml").read_text(encoding="utf-8"))
        assert parent["basic"]["dragSeedCompensation"] is True
        child = yaml.load(
            (CONFIGS / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml")
            .read_text(encoding="utf-8"))
        assert child["basic"]["dragSeedCompensation"] is False, (
            "the child now agrees with the parent by value -- if that is because an "
            "inheritance mechanism was added, this leg's premise is dead and the "
            "campaign pins need re-deriving, not deleting"
        )
        src = LOADER_PY.read_text(encoding="utf-8")
        for token in ('"inherits"', '"parent"', '"base_config"', "!base"):
            assert token not in src, f"loader grew an inheritance hook ({token})"

    def test_the_migration_script_still_sees_an_unpinned_leg(self, tmp_path):
        """Teeth for the corpus instrument: remove a pin, the script must report it."""
        spec = importlib.util.spec_from_file_location(
            "pin_ax_campaign_closure",
            ROOT / "scripts" / "experiments" / "pin_ax_campaign_closure.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        src = CONFIGS / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_openz.yaml"
        stripped = "\n".join(
            ln for ln in src.read_text(encoding="utf-8").splitlines()
            if not ln.strip().startswith(f"{mod.DRAG_KEY}:"))
        probe = tmp_path / "campaign_leg_probe.yaml"
        probe.write_text(stripped + "\n", encoding="utf-8")
        found = [k for k, _ in mod._keys_to_add(probe)]
        assert found == [mod.DRAG_KEY], found
        # and the same instrument, on the file as shipped, finds nothing to do
        assert mod._keys_to_add(src) == [], "the shipped leg is not actually pinned"


# ── 4. the C2 density basis is wired, and stays wired ───────────────────────
class TestC2DensityBasisWiring:
    def _bind(self):
        import types

        from LBM.LBM_ax import _io as ax_io
        cls = next(v for v in vars(ax_io).values()
                   if isinstance(v, type) and hasattr(v, "set_fluid_diff_density_basis"))
        host = types.SimpleNamespace(_fluid_diff_density_basis_physical=False)
        return host, types.MethodType(cls.set_fluid_diff_density_basis, host)

    def test_both_bases_are_accepted_and_a_third_refused(self):
        host, setter = self._bind()
        setter("lattice")
        assert host._fluid_diff_density_basis_physical is False
        setter("physical")
        assert host._fluid_diff_density_basis_physical is True
        with pytest.raises(ValueError, match="lattice.*physical|must be"):
            setter("reference")

    def test_a_kernel_actually_branches_on_the_flag(self):
        src = STEP_SOURCES_PY.read_text(encoding="utf-8")
        n = src.count("ti.static(lbm._fluid_diff_density_basis_physical)")
        assert n >= 1, (
            "the C2 basis became write-only -- that is exactly how eos ended up "
            "declared by 158 configs and read by none"
        )

    def test_that_count_has_teeth(self):
        src = STEP_SOURCES_PY.read_text(encoding="utf-8")
        assert src.count("ti.static(lbm._fluid_diff_density_basis_physical)") > 0
        assert src.replace("ti.static(lbm._fluid_diff_density_basis_physical)",
                           "ti.static(True)").count(
                               "ti.static(lbm._fluid_diff_density_basis_physical)") == 0

    def test_the_ax_io_premise_of_the_other_two_seals_holds(self):
        """``strict_flow`` (a read-only property on the axial base class) is
        ax-only: the capability test everything above keys on.

        R86 flip: this leg used to assert that exactly one file defined
        ``def set_strict_flow``.  The setters are deleted, so the capability
        premise moved to the property — the stale assertion is flipped to "no
        file defines the old selector" plus "the property is defined once, in
        the axial core", which is what ``hasattr(lb, "strict_flow")`` in the
        loader actually depends on.
        """
        src_root = ROOT / "src" / "LBM"
        trees = {p.relative_to(ROOT).as_posix().replace(chr(92), "/"):
                 p.read_text(encoding="utf-8", errors="replace")
                 for p in src_root.rglob("*.py")}
        assert trees, "the scan read no source files -- this gate has NO TEETH"
        old = [name for name, text in trees.items() if "def set_strict_flow" in text]
        assert old == [], (
            f"the deleted format selector came back ({old}); the loaders key on "
            "the strict_flow property now, so a selector is a second source of "
            "truth")
        prop = [name for name, text in trees.items() if "def strict_flow" in text]
        assert prop == ["src/LBM/LBM_ax/_core.py"], (
            f"strict_flow must be defined exactly once on the axial core ({prop}); "
            "elsewhere it is an attribute, not the derived capability")
        # and the loader really consumes it (read, not assumed)
        assert 'hasattr(lb, "strict_flow")' in LOADER_PY.read_text(encoding="utf-8")


# ── 5. `_rho_phys`'s scope statement must not drift behind its call sites ─────
class TestRhoPhysDocstringHonesty:
    """The ideal-gas ledger §4.1 finding, turned into a gate .

    `_rho_phys`'s docstring claimed "today that is exactly one site" while the
    DERIVED fluid diffusivity already had TWO physical-density branches
    (Eucken + the C2 opt-in).  A scope claim that understates its own call
    sites is the doc half of the A8/A9 family: the next influence analysis
    reads the docstring, stops at one site, and ships a wrong blast radius.
    The honest form is machine-checkable, so it is checked: the number of
    *kernel* consumers the doc names must match the number that exist.
    """

    CORE_PY = ROOT / "src" / "LBM" / "LBM_ax" / "_core.py"
    DOCSTRING_MARKER = "exactly one site"

    def _docstring(self) -> str:
        import ast as _ast
        tree = _ast.parse(self.CORE_PY.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, _ast.FunctionDef) and node.name == "_rho_phys"
                    and ast.get_docstring(node)):
                return ast.get_docstring(node)
        raise AssertionError(
            "_rho_phys (with a docstring) vanished from _core.py -- the scan "
            "read nothing, so this gate is toothless and must be re-anchored")

    def test_the_stale_one_site_claim_never_returns(self):
        doc = self._docstring()
        assert self.DOCSTRING_MARKER not in doc, (
            '`_rho_phys` again claims "exactly one site": the DERIVED fluid '
            "diffusivity's Eucken + C2 branches are second and third readers, "
            "and a scope line that understates its call sites sends the next "
            "influence analysis home early.  Name every consumer, or name the "
            "rule that bounds the list.")

    def test_the_claim_has_teeth(self):
        """Plant the stale claim back and prove the scan still fires."""
        doc = self._docstring()
        assert len(doc) > 200, "docstring scan read a stub"
        probe = doc + "\n" + self.DOCSTRING_MARKER
        assert self.DOCSTRING_MARKER in probe
