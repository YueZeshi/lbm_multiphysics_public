"""The ax AA lane must not be able to go quiet without anyone noticing.

Role:
    Guard for the strict axisymmetric single-array (AA) test lane.  Pins the
    measured leg inventory of that lane, states which legs the DEFAULT lane
    actually collects, and forbids the two mechanisms by which this lane
    previously stopped being read.

Callers:
    pytest (default lane; zero JIT and zero solver construction -- note the
    suite's root conftest imports Taichi, so process startup is not
    Taichi-free); ``_gbk_print_scan.py`` when this file is edited.

Both mechanisms below are measured facts about this repository, not
hypotheticals:

1. **Blanket skip.**  At HEAD  8 of this lane's 9 modules carried
   ``pytestmark = pytest.mark.skip("WIP: ax ...")`` -- one of them in the list
   form ``pytestmark = [pytest.mark.slow, pytest.mark.skip(...)]`` -- so a
   full-lane run read a healthy-looking "3 passed / 17 skipped" (derived: a
   module-level skip marks every leg of that module, and 20 - 3 oracle = 17).
   A skip is not a green reading -- and a module-level skip is invisible to
   every static gate in the repo (compileall, ruff and the other AST gates all
   pass it).

2. **Slow-lane drift.**  ``pyproject.toml`` sets ``addopts = "-m 'not slow'"``.
   A module that gains ``pytestmark = pytest.mark.slow`` stops being collected
   by the default lane; ``pytest <module>.py`` then prints
   "no tests collected (N deselected)" and exits 5, which is easy to record as a
   pass when the output is piped.  11 of the 20 legs below are in that category,
   i.e. the majority of this lane is invisible to a plain default-lane run.

Both are cases where "the lane is quiet" and "the lane is green" look identical.

Measured inventory ( this tree, one process per module)::

    .venv/Scripts/python.exe -m pytest tests/axisym/strict/<mod>.py \\
        -m "slow or not slow" --collect-only -q

reads 9 modules / 18 legs: 3 collected by the default lane, 15 slow-marked, and
3 of those 15 additionally sweep-marked -- so the daily slow lane
(``make test-slow`` = ``-m "slow and not sweep"``) runs 12 of the 18.  The
tables below
are that reading, not a derivation from the source; if a leg is added, moved
between lanes or removed, this gate must be updated in the same commit and the
new reading recorded here.

2026-12-07 (user ruling "删减物理覆盖"): ``test_guo2009_aa_single_buffer_taichi``
lost its two BGK legs (``test_guo2009_aa_dual_buffer`` measures the same fixture
at atol=1e-6 over more fields), and ``dual_buffer`` / ``single_buffer_restart`` /
``single_buffer_taichi`` moved to the slow lane; ``thermal_convergence`` joined
``single_buffer_convergence`` in the sweep lane.  The 2026-10-07 counts are kept
in the assertion messages as history, not as the current inventory.

Not covered here (dated register,; deliberately NOT asserted):
    The same superseded ruling ("only AB+BGK is supported") still
    parks AA/MRT/SLBM legs in 18 further modules under ``tests/axisym``:
    ``strict/``{axis_closure_parity, mrt, mrt_bgk_limit, mrt_convergence,
    passive_species, poiseuille_acceptance, porous_darcy,
    porous_four_format_parity, porous_long_time_diagnostic,
    porous_mrt_bgk_limit, porous_mrt_brinkman, wall_mass_projection,
    rong2010_forchheimer_four_format}.py, plus {test_ax_aa_scalar_closure,
    test_ax_config_path, test_ax_exchange_scalar,
    test_ax_species_transport_conservation, test_smoke_ax_drho}.py -- including
    ``test_ax_aa_scalar_closure.py``, which is AA by name but not by this glob.
    This gate does not freeze that list on purpose: those modules mix the
    ruling's parks with sanctioned loud skips (e.g. "git unavailable" in
    ``test_ax_tau_rho_independence.py``), so asserting on the raw skip set would
    be mostly false reds -- the mistake CONTRIBUTING.md records for the P4 switch
    census.  Un-parking them is the next lane of work (SLBM first), and each
    must be measured before it is un-parked, exactly as the 9 modules here were.

The scanners are written over *source text* rather than over paths so that the
two-way probes below can feed them synthetic code -- including the case that
broke earlier hand-written checks twice: ``pytest.mark.skip`` appearing in
prose.  A docstring or comment mentioning the marker is NOT a skip.
"""

from __future__ import annotations

import ast
import pathlib

# --------------------------------------------------------------------------
# Root location: marker walk, never parents[N].
#
# A fixed `parents[N]` silently points at the wrong directory when a file moves,
# and -- paid for once already -- a one-shot script sitting at a worktree ROOT
# resolved `parents[2]` to the MAIN checkout and rewrote test files in another
# session's tree.  A wrong root does not fail loudly; it reads (or edits) the
# wrong repository.
# --------------------------------------------------------------------------


def _repo_root() -> pathlib.Path:
    here = pathlib.Path(__file__).resolve()
    for cand in (here.parent, *here.parents):
        if (cand / "pyproject.toml").is_file():
            return cand
    raise RuntimeError("no pyproject.toml above %s" % here)


_AA_DIR = _repo_root() / "tests" / "axisym" / "strict"
_GLOB = "test_guo2009_aa_*.py"

# Measured with --collect-only -q, (see module docstring).
_EXPECTED_LEGS = {
    "test_guo2009_aa_dual_buffer": 1,
    "test_guo2009_aa_reaction": 2,
    "test_guo2009_aa_reaction_restart": 1,
    "test_guo2009_aa_single_buffer_convergence": 4,
    "test_guo2009_aa_single_buffer_oracle": 3,
    "test_guo2009_aa_single_buffer_restart": 1,
    "test_guo2009_aa_single_buffer_taichi": 2,
    "test_guo2009_aa_thermal": 2,
    "test_guo2009_aa_thermal_convergence": 2,
}

# Modules carrying `pytestmark = pytest.mark.slow` => NOT collected by the
# default lane.  Frozen so that moving a module into this set is a deliberate,
# reviewed act rather than a silent loss of coverage.
_EXPECTED_SLOW = frozenset({
    "test_guo2009_aa_dual_buffer",
    "test_guo2009_aa_reaction",
    "test_guo2009_aa_reaction_restart",
    "test_guo2009_aa_single_buffer_convergence",
    "test_guo2009_aa_single_buffer_restart",
    "test_guo2009_aa_single_buffer_taichi",
    "test_guo2009_aa_thermal",
    "test_guo2009_aa_thermal_convergence",
})


# --------------------------------------------------------------------------
# AST helpers
# --------------------------------------------------------------------------


def _dotted(node: ast.AST) -> str:
    """Dotted name of an expression, or '' if it is not a plain name chain."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _is_pytest_marker(call: ast.Call, marker: str) -> bool:
    return _dotted(call.func) in ("pytest.mark.%s" % marker,
                                  "mark.%s" % marker)


def unconditional_skip_calls(src: str) -> list[tuple[int, str]]:
    """(lineno, dotted-name) of every unconditional skip call in *src*.

    Covers both ``pytest.mark.skip(...)`` (a module/function-level park) and a
    bare ``pytest.skip(...)`` inside a test body (a runtime park).  Comments and
    docstrings cannot reach this function: they are not Call nodes.
    """
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        if _is_pytest_marker(node, "skip") or name == "pytest.skip":
            found.append((node.lineno, name))
    return found


def non_strict_xfail_calls(src: str) -> list[int]:
    """Line numbers of ``pytest.mark.xfail(...)`` calls lacking ``strict=True``.

    A non-strict xfail is a park with no retirement trigger: when the leg starts
    passing, pytest reports XPASS without failing, so the park survives its own
    reason.  Strict xfail is the repository's chosen parking mechanism.
    """
    bad: list[int] = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and _is_pytest_marker(node, "xfail"):
            strict = [kw for kw in node.keywords if kw.arg == "strict"]
            if not strict or not (isinstance(strict[0].value, ast.Constant)
                                  and strict[0].value.value is True):
                bad.append(node.lineno)
    return bad


def module_level_slow(src: str) -> bool:
    """True if module-level ``pytestmark`` marks the module slow."""
    for node in ast.parse(src).body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "pytestmark"
                   for t in node.targets):
            continue
        for sub in ast.walk(node.value):
            if isinstance(sub, ast.Attribute) and sub.attr == "slow":
                return True
    return False


def sweep_marked(src: str) -> bool:
    """True if *src* mentions ``pytest.mark.sweep`` (as a call or a bare value).

    ``make test-slow`` runs ``-m "slow and not sweep"``, so a sweep-marked leg
    leaves the daily lane while still being run by ``make test-sweep`` and
    ``make test-all`` -- a park that is skipped by the daily lane but never
    invisible.  The marker is matched as an Attribute, not a Call, because this
    lane stores it in a variable (``_TAU_125_LANE = pytest.mark.sweep``).
    """
    return any(_dotted(n) == "pytest.mark.sweep" for n in ast.walk(ast.parse(src)))


def _parametrize_count(dec: ast.expr) -> int | None:
    """Number of cases a single ``parametrize`` decorator contributes."""
    if not isinstance(dec, ast.Call):
        return None
    if not _dotted(dec.func).endswith("parametrize"):
        return None
    values: ast.expr | None = dec.args[1] if len(dec.args) > 1 else None
    if values is None:
        values = next((kw.value for kw in dec.keywords
                       if kw.arg == "argvalues"), None)
    if isinstance(values, (ast.List, ast.Tuple)):
        return len(values.elts)
    return None


def _count_test_functions(nodes: list[ast.stmt]) -> int:
    total = 0
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("test_"):
                continue
            n = 1
            for dec in node.decorator_list:
                got = _parametrize_count(dec)
                if got is not None:
                    n *= got
            total += n
        elif isinstance(node, ast.ClassDef):
            total += _count_test_functions(node.body)
    return total


def counted_legs(src: str) -> int:
    """Leg count as the parametrize decorators expand, in one module."""
    return _count_test_functions(ast.parse(src).body)


# --------------------------------------------------------------------------
# Reading the lane
# --------------------------------------------------------------------------


def _aa_sources() -> dict[str, str]:
    paths = sorted(_AA_DIR.glob(_GLOB))
    # A gate that reads nothing must not report green.
    assert paths, ("has NO TEETH: no %s under %s" % (_GLOB, _AA_DIR))
    return {p.stem: p.read_text(encoding="utf-8") for p in paths}


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------


def test_no_aa_module_carries_an_unconditional_skip():
    """A skip in this lane is a silent loss of the only AA coverage there is."""
    sources = _aa_sources()
    offenders = {name: unconditional_skip_calls(src)
                 for name, src in sources.items()}
    offenders = {k: v for k, v in offenders.items() if v}
    assert not offenders, (
        "unconditional skip(s) in the ax AA lane: %s.  A skip is not a green "
        "reading -- if the leg fails, pin the failure with "
        "pytest.mark.xfail(strict=True, reason=<the measurement>), which runs "
        "the code every time and reports the day it starts passing." % offenders)


def test_every_aa_park_has_a_retirement_trigger():
    """Parks must be strict xfail, so they cannot outlive their reason."""
    sources = _aa_sources()
    offenders = {name: non_strict_xfail_calls(src)
                 for name, src in sources.items()}
    offenders = {k: v for k, v in offenders.items() if v}
    assert not offenders, (
        "non-strict xfail (no strict=True) in the ax AA lane: %s.  A non-strict "
        "xfail reports XPASS instead of failing, so the park survives its own "
        "reason." % offenders)


def test_the_aa_lane_inventory_is_the_measured_one():
    """Legs per module, and the fast/slow lane split, must be the reading."""
    sources = _aa_sources()
    assert set(sources) == set(_EXPECTED_LEGS), (
        "ax AA lane module set changed: unexpected=%s missing=%s"
        % (sorted(set(sources) - set(_EXPECTED_LEGS)),
           sorted(set(_EXPECTED_LEGS) - set(sources))))

    counts = {name: counted_legs(src) for name, src in sources.items()}
    assert counts == _EXPECTED_LEGS, (
        "ax AA lane leg counts changed: measured(2026-10-07)=%s now=%s. "
        "Re-run --collect-only -q on both lanes and update BOTH this gate and "
        "the tables in its docstring in the same commit."
        % (_EXPECTED_LEGS, counts))

    slow = {name for name, src in sources.items() if module_level_slow(src)}
    assert slow == set(_EXPECTED_SLOW), (
        "ax AA lane slow-marked set changed: unexpected=%s missing=%s. "
        "pyproject.toml addopts is '-m not slow', so a module entering this set "
        "stops being collected by the default lane and its legs become "
        "invisible to a plain run -- that must be deliberate."
        % (sorted(slow - set(_EXPECTED_SLOW)),
           sorted(set(_EXPECTED_SLOW) - slow)))

    total = sum(counts.values())
    fast = total - sum(counts[n] for n in slow)
    assert (total, fast) == (18, 3), (
        "ax AA lane read as %d legs (%d fast-lane, %d slow-lane), expected "
        "18 total (3 fast, 15 slow)" % (total, fast, total - fast))

    sweep = {name for name, src in sources.items() if sweep_marked(src)}
    assert sweep == {"test_guo2009_aa_single_buffer_convergence",
                     "test_guo2009_aa_thermal_convergence"}, (
        "ax AA lane sweep-marked set changed: got %s, expected exactly "
        "{'test_guo2009_aa_single_buffer_convergence'}.  `make test-slow` runs "
        "\"-m 'slow and not sweep'\", so a module entering this set stops being "
        "run by the daily lane; `make test-sweep` and `make test-all` still run "
        "it." % sorted(sweep))


# --------------------------------------------------------------------------
# Two-way probes: the scanners must fire on the real thing and stay quiet on
# prose.  Hand-written greps for exactly these markers produced false positives
# on docstrings twice in this repository, so the negative direction is a test.
# --------------------------------------------------------------------------

_PROSE = '''
"""A module whose prose mentions pytest.mark.skip and pytest.mark.xfail."""
# pytestmark = pytest.mark.skip("commented out")
# The old blanket pytest.mark.skip(...) is gone; xfail without strict too.


def test_ok():
    """Docstring naming pytest.mark.skip(reason=...) as history."""
    assert True
'''

_REAL_BLANKET_SKIP = '''
import pytest

pytestmark = pytest.mark.skip(reason="WIP")


def test_x():
    assert True
'''

_REAL_RUNTIME_SKIP = '''
import pytest


def test_x():
    pytest.skip("not ready")
'''

_LOOSE_XFAIL = '''
import pytest

MARK = pytest.mark.xfail(reason="parked")
'''

_STRICT_XFAIL = '''
import pytest

MARK = pytest.mark.xfail(strict=True, reason="parked")
'''

_PARAMETRIZED = '''
import pytest


@pytest.mark.parametrize("a", [1, 2, 3])
def test_a(a):
    assert a


@pytest.mark.parametrize("a", [1, 2])
@pytest.mark.parametrize("b", [1, 2, 3])
def test_b(a, b):
    assert a and b


class TestGroup:
    @pytest.mark.parametrize("a", [1, pytest.param(2, marks=None)])
    def test_c(self, a):
        assert a
'''


def test_probe_scanner_is_blind_to_prose_and_deaf_to_nothing():
    """Both directions: prose is silent, real parks are caught."""
    assert unconditional_skip_calls(_PROSE) == []
    assert non_strict_xfail_calls(_PROSE) == []
    assert module_level_slow(_PROSE) is False

    assert unconditional_skip_calls(_REAL_BLANKET_SKIP) == [
        (4, "pytest.mark.skip")]
    assert unconditional_skip_calls(_REAL_RUNTIME_SKIP) == [
        (6, "pytest.skip")]
    assert module_level_slow(
        "import pytest\npytestmark = pytest.mark.slow\n") is True

    assert non_strict_xfail_calls(_LOOSE_XFAIL) == [4]
    assert non_strict_xfail_calls(_STRICT_XFAIL) == []

    # sweep is stored as a bare Attribute in this lane, so it must be detected
    # without a call -- while prose naming it stays invisible.
    assert sweep_marked("MARK = pytest.mark.sweep\n") is True
    assert sweep_marked('"""mentions pytest.mark.sweep only."""\n') is False


def test_probe_leg_counter_expands_parametrize():
    """The counter must agree with what pytest collects, not just count defs."""
    # test_a: 3 cases; test_b: 2 x 3 = 6; TestGroup.test_c: 2 cases.
    assert counted_legs(_PARAMETRIZED) == 11
    assert counted_legs("def test_plain():\n    assert True\n") == 1
    assert counted_legs("def helper():\n    return 1\n") == 0
