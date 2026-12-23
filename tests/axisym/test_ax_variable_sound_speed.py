"""``flowProperties.variableSoundSpeed`` (TDW) on LBM_ax: RETIRED, gates for the retirement.

User ruling: "TDW 已退役 请删档". The key is NAME-REJECTED on every format, and the
temperature-dependent D2Q9 weight book that carried it

    w0 = 1 - 5*theta/9,   w1 = theta/9,   w2 = theta/36,   theta = T/TRef,   cs^2 = theta/3

was DELETED from the solver on the develop branch: ``_flow.py`` / ``_collision.py`` / ``_core.py`` /
``_evolution.py`` no longer contain the armed branches, the ``_vs_on`` / ``_vs_T_ref`` compile-time
switch or the ``vs_theta_at`` / ``w9_of`` helpers, and every reader (macro recovery, source
projection, gas injection, seeding, raw-velocity recovery) is back on the fixed textbook weights.

WHY THIS MODULE IS A POLARITY FLIP, NOT A DELETION (AGENTS R86). The old gate measured a feature;
the feature is gone, so the assertions now measure the RETIREMENT: the key raises by name, the armed
machinery is absent from the source tree, the default path still runs on textbook weights, and no
shipped config or experiment instrument can re-arm it. The three design/status records under
``tests/docs/experiments/`` (``ax_variable_sound_speed_design_2026-10-09.md``,
``ax_variable_sound_speed_design_2026-10-10.md``, ``ax_variable_sound_speed_status_2026-10-09.md``)
stay in the repository, each bannered as a historical record; this module is not their replacement
and does not restate their numbers.

POINTER, NOT DATE (update 2026-11-01). The loader tombstone and the historical banners stopped
carrying a retirement DATE in the banner-cleanup pass (R72): the raise now ends with a pointer to
the CURRENT record, ``docs/TDW_retired.md``. This gate follows that contract -- the raise must name
the key and say it has NO legal value, the pointer must resolve, and the three dated records must
still exist with a retirement banner. A gate that kept demanding a date would be asserting a field
the repository deliberately removed.

WHY THE DEFAULT PATH IS UNCHANGED. Every armed site had the shape

    if ti.static(<switch>): <TDW arithmetic> else: <the previous arithmetic>

and the loader set the switch only when the key was present, so the ``else`` bodies ARE the default
path. The deletion removed the armed branches and kept the ``else`` statements verbatim (the
deleted ``_w9(theta)`` delegator returned ``lbm.w9[k]`` exactly, the source weight divided by
``theta = 1.0`` is exactly the textbook ``w (1 + 3 e.u)``, and ``_geq``'s ``theta`` parameter was
always 1.0 on the default path, so every kept expression evaluates to the same float); the A/B
evidence is in ``internal_reports/tdw_removal_report.md``.
"""

import ast
import pathlib
import sys

import numpy as np
import pytest
import taichi as ti

from LBM.app import run_case
from LBM.config._case_factory import build_case

pytestmark = [pytest.mark.scalar]

_RETIRED_POINTER = "docs/TDW_retired.md"
_RECORD_1009 = "ax_variable_sound_speed_design_2026-10-09.md"
_RECORD_1010 = "ax_variable_sound_speed_design_2026-10-10.md"
_STATUS_1009 = "ax_variable_sound_speed_status_2026-10-09.md"
_RECORDS = (_RECORD_1009, _RECORD_1010, _STATUS_1009)

_HERE = pathlib.Path(__file__).resolve()
_ROOT = _HERE.parents[2]
_SRC = _ROOT / "src" / "LBM"
_AX_FILES = ("_core.py", "_flow.py", "_collision.py", "_evolution.py")
_ARMED_TOKENS = ("_vs_on", "_vs_T_ref", "vs_theta_at", "w9_of")

_AX_BC = {"left": "symmetric", "right": "wall", "up": "periodic", "down": "periodic"}


@pytest.fixture(autouse=True)
def _serial_env(monkeypatch):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TI_CPU_MULTI_THREAD", "0")
    original_init = ti.init

    def serial_init(*args, **kwargs):
        kwargs["cpu_max_num_threads"] = 1
        original_init(*args, **kwargs)

    monkeypatch.setattr(ti, "init", serial_init)


def _cfg():
    cfg = build_case(
        dim=2, axisym=True, nx=16, ny=32, arch="cpu",
        bc=_AX_BC, body_force=[0.0, 0.0, 0.0],
        temperature=True, precision="f64",
    )
    cfg["initialCondition"]["thermal"]["T"] = 480.0
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    cfg["outputControl"]["log"]["interval"] = 1e9
    return cfg


@pytest.mark.parametrize(
    "value",
    [
        {"TRef": 500.0},
        {"TRef": 341.25, "relaxation": "nu"},
        {},                      # malformed on purpose: the retirement must not depend on the value
        500.0,                   # not even a mapping
        True,
    ],
    ids=["mapping", "mapping_with_relaxation", "empty_mapping", "scalar", "bool"],
)
def test_the_retired_key_is_refused_by_name_for_any_value(value):
    """Every value raises, and the message says which key, which ruling, which record.

    The retirement is unconditional: the loader used to branch on the VALUE's shape (mapping? has
    TRef? inside the window?), and a gate that only feeds it one shape would pass even if half of
    that validation tree survived as dead code. So the parametrisation drives the key's whole value
    domain, including shapes the old loader rejected for OTHER reasons -- "retired" must win.
    """
    cfg = _cfg()
    cfg["flowProperties"]["variableSoundSpeed"] = value
    with pytest.raises(ValueError) as exc:
        run_case(cfg, steps=0)
    msg = str(exc.value)
    for token in ("variableSoundSpeed", "retired", "NO legal value"):
        assert token in msg, (
            f"the retirement raise must name the key and say it has no legal value ({token!r} "
            f"missing); a generic unknown-key warning would be a dead end. Message:\n{msg}")
    assert _RETIRED_POINTER in msg, (
        "the raise has to point at the CURRENT record that holds the design and the measured "
        f"readings ({_RETIRED_POINTER}); otherwise the only pointer is this test. Message:\n{msg}")


def test_the_named_historical_records_exist_and_carry_the_banner():
    """The pointer in the raise must resolve, and the records must say they are historical (R72).

    Two halves. The CURRENT pointer ``docs/TDW_retired.md`` must exist and carry the refusal text.
    The three dated design/status records must exist and each banner must say "retired" + "this is
    a historical record" + name the key. Since the banner-cleanup pass the banners no longer carry a
    retirement DATE, so a date assertion here would be measuring a deliberately removed field.
    """
    pointer = _ROOT / _RETIRED_POINTER
    assert pointer.is_file(), f"the raise points at a record that does not exist: {pointer}"
    pointer_text = pointer.read_text(encoding="utf-8-sig")
    for token in ("variableSoundSpeed", "retired", "NO legal value"):
        assert token in pointer_text, (
            f"the current record is missing the refusal contract ({token!r}): {pointer}")

    exp = _ROOT / "tests" / "docs" / "experiments"
    for name in _RECORDS:
        p = exp / name
        assert p.exists(), f"the retirement banner's target is missing: {p}"
        head = p.read_text(encoding="utf-8-sig")[:4000]
        for token in ("退役横幅", "历史记录", "variableSoundSpeed"):
            assert token in head, (
                f"{name} is a historical record whose banner must carry {token!r}; without it the "
                "file reads as a live description of deleted code")


def test_the_armed_machinery_is_absent_from_the_solver_sources():
    """The switch, its field and its two helpers must be GONE, not merely unreachable.

    This is the leg that fails if a future change resurrects the feature by copying one of the
    deleted files out of git history: the tokens are searched in the four modules that used to
    carry them, and the scan has TEETH -- it also reads a file that provably still contains a
    tombstone mention (the loader), so a scan that silently read nothing cannot pass.
    """
    files = sorted((_SRC / "LBM_ax").glob("*.py"))
    names = {p.name for p in files}
    assert len(files) >= 8, f"source scan collapsed to {len(files)} files -- the gate is blind"
    for required in _AX_FILES:
        assert required in names, f"{required} missing from the ax package; the map is stale"

    hits = {}
    for p in files:
        text = p.read_text(encoding="utf-8-sig")
        found = [t for t in _ARMED_TOKENS if t in text]
        if found:
            hits[p.name] = found
    assert not hits, (
        f"retired TDW machinery still present in the ax sources: {hits} -- the feature is retired, "
        "so these names may only survive in the loader's tombstone raise and the historical records")

    loader = (_SRC / "config" / "_config_loader.py").read_text(encoding="utf-8-sig")
    assert ("variableSoundSpeed" in loader and "NO legal value" in loader
            and _RETIRED_POINTER in loader), (
        "teeth leg: the loader tombstone is the one place the name must survive -- if this fails "
        "the scan above is reading the wrong tree or the raw text is not being read")


def test_no_compile_time_branch_still_dispatch_on_the_retired_switch():
    """AST leg: no ``ti.static(...)`` anywhere in ``src/LBM`` may test the retired switch.

    A textual scan catches the names; this leg catches a branch that was renamed but still
    dispatches, and it PROVES it parsed the modules it claims to check (non-empty file list).
    """
    offenders = []
    parsed = 0
    for p in sorted(_SRC.rglob("*.py")):
        if p.name.startswith("__"):
            continue
        tree = ast.parse(p.read_text(encoding="utf-8-sig"))
        parsed += 1
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            fname = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if fname != "static":
                continue
            arg_text = " ".join(ast.unparse(a) for a in node.args)
            if any(t in arg_text for t in _ARMED_TOKENS):
                offenders.append(f"{p.relative_to(_ROOT)}: ti.static({arg_text})")
    assert parsed >= 40, f"AST scan parsed only {parsed} files -- the gate is blind"
    assert not offenders, (
        "a compile-time branch still tests the retired TDW switch: " + "; ".join(offenders))


@pytest.mark.slow
def test_the_keyless_default_path_runs_on_textbook_weights():
    """Default path: the textbook weight table and no macroscopic flow from a uniform T field.

    With TDW deleted the seeds, the equilibrium and the injection all read ``w9`` literally, so the
    stored weights must be the plain D2Q9 table and a uniform temperature field must not drive flow.
    The residual is NOT machine zero on this fixture and never was: the pre-edit HEAD tree
    (``e54886ec``) measured the same 1.65e-9 after one step with the identical fixture, i.e. it is
    the streaming/BC seed transient, not a TDW remnant -- the bitwise 200-step A/B in
    ``scripts/experiments/tdw_removal_bitwise_probe.py`` is the strong claim and reads identical.
    """
    lb = run_case(_cfg(), steps=0)
    w9 = np.asarray(lb.w9.to_numpy(), dtype=np.float64)
    expected = np.array([4.0 / 9.0] + [1.0 / 9.0] * 4 + [1.0 / 36.0] * 4)
    assert np.array_equal(w9.astype(np.float32), expected.astype(np.float32)), (
        f"the D2Q9 weight table is no longer the textbook one: {w9}")

    lb.TF_S.fill(lb.TF.get_normalized_value(480.0))
    lb.TS_S.fill(lb.TS.get_normalized_value(480.0))
    lb.init_kernel()
    lb.step()
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    umax = float(np.abs(v).max())
    print(f"RETIRED_TDW default path, uniform T=480 K, one step: |v|max = {umax:.3e} "
          "(pre-edit HEAD e54886ec: 1.654e-09)")
    assert np.isfinite(v).all(), "the keyless default path went non-finite"
    assert umax < 1e-7, (
        f"a uniform temperature field produced macroscopic flow ({umax:.3e}) -- something still "
        "makes the equilibrium temperature-dependent (the pre-edit transient floor is 1.65e-9)")


def test_no_shipped_config_declares_the_retired_key():
    """The corpus口径 is the shared one (R51): ``git ls-files configs`` + YAML parse target list."""
    sys.path.insert(0, str(_HERE.parents[1]))
    from config_corpus import shipped_configs  # noqa: PLC0415

    cfgs = list(shipped_configs())
    assert len(cfgs) >= 150, f"corpus read collapsed to {len(cfgs)} -- the check below is blind"
    declaring = [str(p) for p in cfgs
                 if "variableSoundSpeed" in p.read_text(encoding="utf-8-sig")]
    assert not declaring, (
        f"{len(declaring)} shipped config(s) declare the retired key, e.g. {declaring[:3]} -- they "
        "now fail at load, which is either an intentional re-archive event or a broken retirement; "
        "do not quietly un-retire the loader raise to make them load")


def test_no_experiment_instrument_arms_the_retired_key():
    """The TDW probes are deleted with the feature; a survivor that still writes the key is a trap.

    Instruments are not covered by the config corpus (they build the key from a dict), so they get
    their own scan -- including a teeth reading (file count) so an empty directory cannot pass.
    """
    scripts = sorted((_ROOT / "scripts" / "experiments").glob("*.py"))
    assert len(scripts) >= 50, (
        f"instrument scan collapsed to {len(scripts)} files -- either the directory moved or the "
        "gate is blind")
    hits = [str(p.relative_to(_ROOT)) for p in scripts
            if "variableSoundSpeed" in p.read_text(encoding="utf-8-sig")]
    assert not hits, (
        f"experiment instrument(s) still arm the retired TDW key: {hits} -- delete the instrument "
        "(it is a pure TDW probe) or strip the arming block if it has a non-TDW purpose")
