"""Contract for ``initialCondition.solid.porousModel`` (three-way).

Audit S4 made an unknown porous-model spelling raise, because a typo used to
apply zero flow resistance with no message.  That guard was too wide: it also
caught the *absent* key, so every pre- config declaring a porous zone
by porosity alone stopped loading at all -- `compare_3d_pyrolysis.yaml` was one
of them (it showed up as a census error, not as a physics failure).

The contract now distinguishes the three cases, and this gate keeps them
distinguishable:

* absent  -> loads, and warns that the zone has void fraction but no resistance;
* one of darcy | darcy-high | darcyForchheimer -> dispatches to a setter;
* `ergun` -> raises (its branch used to be `pass`: naming a model and getting no
  drag is exactly the shape audit S4 exists to catch; the real Ergun law lives
  on the `porousMedia` section as PORO_MODEL.ERGUN == SPHERICAL);
* any other spelling -> raises.

Repo rule behind it: "a raise leg must come with an accept leg", otherwise a
guard written as "accept only the complete specification" is really "reject the
partial one" -- the same mistake recorded for the thermal-IC band guard.

Second contract in this file ( R16): the darcy-high drag lane ARMS
the drag-seed compensation itself, so an explicit ``basic.dragSeedCompensation:
false`` disagrees with the lane and must not pass without a word.  It must not
RAISE either: the shipped corpus relies on the combination (54 tracked legs
carry a darcy-high model together with an explicit ``false``) to reproduce the
pre- archived digits.  So the loader warns -- naming both keys, the
effective convention and the way out -- and the gate below pins that warning
and the semantics it describes.
"""
from __future__ import annotations

import ast
import logging
import pathlib

from LBM.config._config_loader import load_axis_closures, load_porous_config
from LBM.util.flag import PORO_MODEL, STREAMING_MODEL

ROOT = pathlib.Path(__file__).resolve().parents[2]
APP_PY = ROOT / "src" / "LBM" / "app.py"
LOADER_PY = ROOT / "src" / "LBM" / "config" / "_config_loader.py"
RUNNER_PY = ROOT / "src" / "LBM" / "run" / "runner.py"

KNOWN = ("darcy", "darcy-high", "darcyForchheimer")


def _func(source: str, name: str) -> ast.FunctionDef:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is not in app.py -- the scan read nothing")


def _str_comparisons(func: ast.FunctionDef) -> dict[str, list[str]]:
    """Map `porousModel == "<lit>"` / `is None` onto the branch kind."""
    out: dict[str, list[str]] = {}
    for node in ast.walk(func):
        if not isinstance(node, ast.If):
            continue
        t = node.test
        lit = None
        if (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name)
                and t.left.id == "porousModel" and len(t.ops) == 1):
            if isinstance(t.ops[0], ast.Eq) and isinstance(t.comparators[0], ast.Constant):
                lit = str(t.comparators[0].value)
            elif isinstance(t.ops[0], ast.Is) and t.comparators[0].value is None:
                lit = "None"
        if lit is None:
            continue
        kinds = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Raise):
                kinds.add("raise")
            elif isinstance(sub, ast.Call):
                fn = sub.func
                attr = getattr(fn, "attr", "")
                if attr.startswith("set_"):
                    kinds.add("setter")
                elif attr in ("warning", "info", "error"):
                    kinds.add(attr)
        out.setdefault(lit, []).extend(sorted(kinds))
    return out


def test_absent_key_loads_and_warns():
    source = APP_PY.read_text(encoding="utf-8")
    branches = _str_comparisons(_func(source, "_load_poro_solid"))
    assert "None" in branches, (
        "the absent-porousModel branch is gone -> configs that declare only a "
        "porosity fail to load again (compare_3d_pyrolysis regression)")
    assert "warning" in branches["None"], branches["None"]
    assert "raise" not in branches["None"], branches["None"]


def test_every_named_model_dispatches_to_a_setter():
    source = APP_PY.read_text(encoding="utf-8")
    branches = _str_comparisons(_func(source, "_load_poro_solid"))
    for model in KNOWN:
        assert model in branches, f"{model} lost its branch"
        assert "setter" in branches[model], (model, branches[model])


def test_ergun_now_refuses_instead_of_applying_nothing():
    """`porousModel: ergun` must be a loud refusal, never a silent `pass`.

    Its branch used to be `pass`, i.e. name a drag law, get none, get no
    message -- while the corpus uses zero of this spelling (measured: darcy 281,
    darcy-high 1, absent 1), so refusing costs nothing and stops the key from
    reading as if it worked.
    """
    source = APP_PY.read_text(encoding="utf-8")
    branches = _str_comparisons(_func(source, "_load_poro_solid"))
    assert "ergun" in branches, "the ergun branch disappeared entirely"
    assert "raise" in branches["ergun"], branches["ergun"]
    assert "setter" not in branches["ergun"], branches["ergun"]
    assert "porousMedia" in source, (
        "the refusal must point at where the Ergun law actually lives")


def test_unknown_spelling_still_raises():
    source = APP_PY.read_text(encoding="utf-8")
    func = _func(source, "_load_poro_solid")
    tail_raises = [n for n in ast.walk(func) if isinstance(n, ast.Raise)]
    msgs = [" ".join(str(getattr(x, "value", "")) for x in ast.walk(n))
            for n in tail_raises]
    assert any("darcy" in m for m in msgs), (
        "the S4 guard is gone: a typo would silently mean zero resistance again")


def test_the_branch_scan_has_teeth():
    """Seed the regression back in: deleting the None branch must be caught."""
    source = APP_PY.read_text(encoding="utf-8")
    stripped = source.replace('    if porousModel is None:',
                              '    if porousModel == "__never__":')
    assert stripped != source, "the branch text moved -- update this leg"
    branches = _str_comparisons(_func(stripped, "_load_poro_solid"))
    assert "None" not in branches, "the scan cannot see the branch it is guarding"


# ── darcy-high drag lane vs basic.dragSeedCompensation (R16) ────
#
# The darcy-high drag lane ARMS the drag-seed compensation itself:
# load_porous_config -> arm_darcy_high_lane -> set_drag_seed_compensation(True)
# (LBM_ax/_io.py).  TWO config keys declare that lane and they arm it at
# DIFFERENT runner stages (MEASURED on this tree, pinned by the source-level
# order leg below):
#
#   porousMedia.model: darcy-high
#       -> armed at run/runner.py:294 (load_porous_config), BEFORE the basic
#          keys are applied (:315 load_axis_closures) => THE PIN WINS => the
#          lane runs the BARE (seed-polarized) drag convention.
#   initialCondition.solid.<zone>.porousModel: darcy-high
#       -> armed at run/runner.py:389 (load_initial_conditions ->
#          _load_solid_ic -> set_poro_Darcy_high), AFTER the basic keys are
#          applied => THE LANE WINS => the DERIVED convention runs and the
#          explicit pin is discarded.
#
# The combination is LEGAL -- the shipped corpus relies on it to reproduce the
# pre- archived digits -- so the loader must NOT refuse it.  It must
# not be silent either (R16): the loader warns, naming both keys, the effective
# convention and the way out.


class _AxLikeSolver:
    """ax-shaped stand-in for the loader path -- no Taichi, no kernel.

    Only the surface the two loader stages touch is modelled: the porous
    model arm (`load_porous_config`) and the ax-only drag setters.  The
    PRESENCE of `set_pyro_mass_source` is what marks the solver as
    axisymmetric for `load_axis_closures`.
    """

    def __init__(self) -> None:
        self.streaming_model = STREAMING_MODEL.AB
        self.poro_model = PORO_MODEL.SPHERICAL
        self.strict_flow = False
        self.drag_seed_compensation = None
        self.lane_armed = False

    # -- ax-only setters: their PRESENCE is the ax marker for the loader --
    def set_pyro_mass_source(self, enabled: bool = True) -> None:
        self._pyro_mass_source = enabled

    def set_drag_seed_compensation(self, enabled: bool = True) -> None:
        self.drag_seed_compensation = enabled

    def set_drag_exact_integrator(self, enabled: bool = True) -> None:
        self._drag_exact_expint = enabled

    def set_poro_Darcy_high(self, *args, **kwargs) -> None:
        """Presence marker only -- the loader checks hasattr, never calls it."""

    def arm_darcy_high_lane(self) -> None:
        """Mirror `LBM_ax/_io.py::arm_darcy_high_lane`: it arms the seed hook."""
        self.lane_armed = True
        self.poro_model = PORO_MODEL.DARCY_HIGH
        self.set_drag_seed_compensation(True)


def _load(porous_model=None, drag_seed=None, ic_porous_model=None):
    """Run the two loader stages in the runner's order (run/runner.py)."""
    lb = _AxLikeSolver()
    cfg = {"basic": {}}
    if porous_model is not None:
        cfg["porousMedia"] = {"model": porous_model}
    if ic_porous_model is not None:
        cfg["initialCondition"] = {
            "solid": {
                "particle": {"type": "poro", "porousModel": ic_porous_model},
            },
        }
    if drag_seed is not None:
        cfg["basic"]["dragSeedCompensation"] = drag_seed
    logger = logging.getLogger("lbm.test")
    load_porous_config(cfg, lb, logger)
    load_axis_closures(cfg, lb, logger)
    return lb


def _conflict_warnings(caplog) -> list[str]:
    """The conflict warnings that name the conflicting keys."""
    out = []
    for record in caplog.records:
        msg = record.getMessage()
        if ("basic.dragSeedCompensation" in msg
                and "darcy-high" in msg
                and "CONFLICTS" in msg):
            out.append(msg)
    return out


def test_darcy_high_with_an_explicit_false_warns_and_the_pin_wins(caplog):
    """The conflict must be LOUD, and the semantics must stay pinned.

    Teeth: without the warning the operator cannot see that the explicit pin
    overrides the lane's own arming -- a silent downgrade of the drag
    convention, which R16 forbids.
    """
    caplog.set_level(logging.WARNING, logger="lbm.test")
    lb = _load("darcy-high", False)
    warnings = _conflict_warnings(caplog)
    assert warnings, (
        "no conflict warning was emitted for darcy-high + "
        f"dragSeedCompensation: false (records: "
        f"{[r.getMessage() for r in caplog.records]})")
    msg = warnings[0]
    assert "basic.dragSeedCompensation" in msg, msg
    assert "porousMedia.model" in msg, msg
    assert "darcy-high" in msg, msg
    # the effective convention and the way out are named
    assert "BARE" in msg, msg
    assert "true" in msg, msg
    # the PIN wins over the lane's own arming => bare convention
    assert lb.lane_armed is True
    assert lb.drag_seed_compensation is False


def test_darcy_high_with_true_is_accepted(caplog):
    """The corpus combo (`dragSeedCompensation: true` + `darcy-high`) loads."""
    caplog.set_level(logging.WARNING, logger="lbm.test")
    lb = _load("darcy-high", True)
    assert lb.lane_armed is True
    assert lb.drag_seed_compensation is True
    assert not _conflict_warnings(caplog), _conflict_warnings(caplog)


def test_darcy_high_with_the_key_absent_is_accepted(caplog):
    """The key is OPTIONAL: absent, the lane's own arming stands."""
    caplog.set_level(logging.WARNING, logger="lbm.test")
    lb = _load("darcy-high", None)
    assert lb.lane_armed is True
    assert lb.drag_seed_compensation is True
    assert not _conflict_warnings(caplog), _conflict_warnings(caplog)


def test_false_stays_legal_for_a_model_that_does_not_arm_the_lane(caplog):
    """`darcy` does not arm the drag lane, so `false` is still a legal key."""
    caplog.set_level(logging.WARNING, logger="lbm.test")
    lb = _load("darcy", False)
    assert lb.lane_armed is False
    assert lb.drag_seed_compensation is False
    # the GENERIC warning still fires; the darcy-high conflict one does not
    assert not _conflict_warnings(caplog), _conflict_warnings(caplog)
    generic = [r.getMessage() for r in caplog.records
               if "basic.dragSeedCompensation: false pins the bare drag" in r.getMessage()]
    assert generic, [r.getMessage() for r in caplog.records]


def test_ic_declared_darcy_high_with_an_explicit_false_warns_that_the_lane_wins(caplog):
    """The `initialCondition` twin arms the lane LATER => the pin is discarded.

    Same conflict, opposite outcome: the loader stage applies the explicit pin,
    but the initial-condition fill arms the darcy-high lane afterwards
    (run/runner.py:389), so the DERIVED convention runs in the end.  The
    warning must say so -- otherwise the operator reads the pin as effective.
    """
    caplog.set_level(logging.WARNING, logger="lbm.test")
    lb = _load(None, False, ic_porous_model="darcy-high")
    warnings = _conflict_warnings(caplog)
    assert warnings, (
        "no conflict warning was emitted for the initialCondition-declared "
        f"darcy-high (records: {[r.getMessage() for r in caplog.records]})")
    msg = warnings[0]
    assert "basic.dragSeedCompensation" in msg, msg
    assert "initialCondition.solid.particle.porousModel" in msg, msg
    assert "DERIVED" in msg, msg
    assert "DISCARDED" in msg, msg
    # at the loader stage the lane is not armed yet and the pin is applied
    assert lb.lane_armed is False
    assert lb.drag_seed_compensation is False


def _runner_stage_order(source: str) -> list[str]:
    """The three loader stages, in the order the runner applies them."""
    stages: dict[str, int] = {}
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("load_porous_config", "load_axis_closures",
                                     "load_initial_conditions")):
            stages.setdefault(node.func.id, node.lineno)
    return [name for name, _ in sorted(stages.items(), key=lambda kv: kv[1])]


def test_the_runner_order_the_warning_claims_is_pinned():
    """The warning names the runner stages; the tree must still agree.

    `porousMedia.model` arms the lane at load_porous_config, the explicit pin
    is applied at load_axis_closures, and the initial-condition fill arms it
    again at load_initial_conditions.  If the runner ever reorders those
    stages, the effective convention in the warning changes with them.
    """
    source = RUNNER_PY.read_text(encoding="utf-8")
    order = _runner_stage_order(source)
    assert order == ["load_porous_config", "load_axis_closures",
                     "load_initial_conditions"], order


def test_the_runner_order_scan_has_teeth():
    """Seed the regression back in: swapping two stages must be caught."""
    source = RUNNER_PY.read_text(encoding="utf-8")
    swapped = source.replace("load_porous_config(cfg, lb, log)", "@@A@@", 1)
    swapped = swapped.replace("load_axis_closures(cfg, lb, log)",
                              "load_porous_config(cfg, lb, log)", 1)
    swapped = swapped.replace("@@A@@", "load_axis_closures(cfg, lb, log)", 1)
    assert swapped != source, "the call text moved -- update this leg"
    assert _runner_stage_order(swapped) != ["load_porous_config",
                                            "load_axis_closures",
                                            "load_initial_conditions"], (
        "the scan cannot see the order it is guarding")


def _call_text(call: ast.Call) -> str:
    """Every string literal inside a call's arguments (f-strings included)."""
    parts = []
    for arg in call.args:
        for node in ast.walk(arg):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                parts.append(node.value)
    return " ".join(parts)


def _is_logger_warning(call: ast.Call) -> bool:
    func = call.func
    return (isinstance(func, ast.Attribute)
            and func.attr == "warning"
            and isinstance(func.value, ast.Name)
            and func.value.id == "logger")


def _conflict_guard_warnings(source: str) -> list[str]:
    """Conflict warnings inside `load_axis_closures` naming the keys.

    Only a warning that is GUARDED by the darcy-high lane test counts: a
    warning that mentions both keys but sits under another condition is not
    the guard this gate is about.  The guard is the lane test itself
    (`lane_keys or lane_armed`, where `lane_armed` is the
    `PORO_MODEL.DARCY_HIGH` comparison).
    """
    tree = ast.parse(source)
    func = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "load_axis_closures":
            func = node
            break
    assert func is not None, "load_axis_closures is gone -- the scan read nothing"
    out: list[str] = []

    def visit(node, guards: list[str]) -> None:
        if isinstance(node, ast.Call) and _is_logger_warning(node):
            msg = _call_text(node)
            if ("basic.dragSeedCompensation" in msg
                    and "darcy-high" in msg
                    and any("lane" in g.lower() or "darcy_high" in g.lower()
                            for g in guards)):
                out.append(msg)
            return
        if isinstance(node, ast.If):
            # the guard chain is the `If` TEST; its body is guarded by it,
            # its `else` branch is not.
            test_src = ast.unparse(node.test)
            visit(node.test, guards)
            for stmt in node.body:
                visit(stmt, guards + [test_src])
            for stmt in node.orelse:
                visit(stmt, guards)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, guards)

    visit(func, [])
    return out


def test_the_conflict_warning_lives_in_the_loader():
    source = LOADER_PY.read_text(encoding="utf-8")
    msgs = _conflict_guard_warnings(source)
    assert len(msgs) == 1, (
        f"expected exactly one darcy-high/dragSeedCompensation warning in "
        f"load_axis_closures, found {len(msgs)}: {msgs}")
    assert "false" in msgs[0] and "true" in msgs[0], msgs[0]


def test_the_conflict_guard_scan_has_teeth():
    """Seed the regression back in: un-arming the guard must be caught."""
    source = LOADER_PY.read_text(encoding="utf-8")
    stripped = source.replace(
        "if lane_keys or lane_armed:",
        "if False:",
    )
    assert stripped != source, "the guard text moved -- update this leg"
    assert _conflict_guard_warnings(stripped) == [], (
        "the scan cannot see the guard it is guarding")
