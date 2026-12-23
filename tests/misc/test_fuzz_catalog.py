"""Catalog and driver invariants for the 2D fuzz harness.

``scripts/dev/fuzz_lbm2d.py`` is a dev tool, but the campaign it drives is now
part of the robustness story (``--matrix`` is the regression mode), and a broken
catalog entry — duplicated name, unknown ``expect``, patch path that does not
exist — silently weakens the campaign instead of failing.  These tests pin the
harness itself.  Pure Python: ``_spawn`` is stubbed, so no Taichi and no
subprocesses.

Motivation : a refactor of the driver left the random branch
referencing an unbound ``specs`` local while ``--matrix`` kept working — the
failure only surfaced when someone ran the random mode by hand.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "fuzz_lbm2d_tool", REPO / "scripts" / "dev" / "fuzz_lbm2d.py"
)
assert _SPEC is not None and _SPEC.loader is not None
fuzz = importlib.util.module_from_spec(_SPEC)
sys.modules["fuzz_lbm2d_tool"] = fuzz
_SPEC.loader.exec_module(fuzz)

pytestmark = pytest.mark.config_validation

KNOWN_EXPECT = {"reject", "reject-or-normalize", "any"}


# ── catalog ────────────────────────────────────────────────────────


def test_mutation_names_are_unique():
    names = [m[0] for m in fuzz.MUTATIONS]
    assert len(names) == len(set(names)), "duplicated mutation name"


def test_expect_values_are_known():
    """``classify`` only understands these three; a typo would silently pass."""
    assert {m[1] for m in fuzz.MUTATIONS} <= KNOWN_EXPECT


@pytest.mark.parametrize("name,expect,ops", fuzz.MUTATIONS,
                         ids=[m[0] for m in fuzz.MUTATIONS])
def test_every_mutation_builds_a_case(name, expect, ops):
    """A patch path whose intermediate key is missing must fail here, loudly."""
    cfg = fuzz.build_config(fuzz._matrix_spec(name, expect, ops))
    assert isinstance(cfg, dict) and "basic" in cfg


def test_matrix_requires_one_self_contained_patch_set():
    """Each matrix entry is applied to the same base, so every patch must be
    self-contained (it may not rely on the random sampler's module choice)."""
    for name, expect, ops in fuzz.MUTATIONS:
        assert ops, name
        assert all(op[0] in ("set", "del") and op[1] for op in ops), name


# ── classifier semantics ───────────────────────────────────────────


def _res(verdict, expect, **kw):
    return {"verdict": verdict, "expect": expect, **kw}


def test_valid_class_only_accepts_a_clean_run():
    assert fuzz.classify("valid", _res("OK", "run")) == "PASS"
    assert fuzz.classify("valid", _res("NAN", "run")).startswith("FAIL")


def test_reject_expectation_flags_a_silent_acceptance():
    assert fuzz.classify("invalid", _res("OK", "reject")) == "FAIL:SILENT_ACCEPT"


def test_normalization_requires_a_logged_warning():
    """Running through is only acceptable if the fallback was announced."""
    quiet = fuzz.classify("invalid", _res("OK", "reject-or-normalize",
                                          log_warnings=0))
    loud = fuzz.classify("invalid", _res("OK", "reject-or-normalize",
                                         log_warnings=1))
    assert quiet == "FAIL:SILENT_ACCEPT"
    assert loud == "PASS:NORMALIZED"


def test_any_expectation_accepts_a_run_through():
    assert fuzz.classify("invalid", _res("OK", "any")) == "PASS:ACCEPTED"


def test_explicit_rejection_is_a_pass_but_bare_keyerror_is_not():
    assert fuzz.classify("invalid", _res("CRASH_PY", "reject",
                                         exc_type="ValueError")) == "PASS:REJECTED"
    assert fuzz.classify("invalid", _res("CRASH_PY", "reject",
                                         exc_type="KeyError")) == "FAIL:DIAG_LESS(KeyError)"


@pytest.mark.parametrize("verdict", ["HARD_CRASH", "TIMEOUT", "NAN"])
def test_segfault_timeout_and_nan_always_fail(verdict):
    assert fuzz.classify("invalid", _res(verdict, "reject")) == f"FAIL:{verdict}"


# ── driver wiring ──────────────────────────────────────────────────


class _Args:
    seed = 1
    n = 3
    n_invalid = 1
    steps = 1
    timeout = 1.0
    skip_existing = False
    matrix = False

    def __init__(self, out):
        self.out = str(out)


def _stub_spawn(calls):
    """Verdict consistent with each case's class: valid runs, invalid is refused."""
    def _spawn(case_path, timeout):
        calls.append(case_path)
        spec = json.loads(Path(case_path).read_text(encoding="utf-8"))
        if spec.get("class") == "valid":
            return {"verdict": "OK", "exc_type": "", "exc_msg": "", "elapsed": 0.0,
                    "log_errors": 0, "log_warnings": 0, "step": 1}
        return {"verdict": "CRASH_PY", "exc_type": "ValueError",
                "exc_msg": "stub refusal", "elapsed": 0.0,
                "log_errors": 0, "log_warnings": 0, "step": -1}
    return _spawn


def test_cmd_run_builds_specs_in_both_modes(monkeypatch, tmp_path):
    """Regression: the random branch must still initialize and fill ``specs``."""
    calls: list = []
    monkeypatch.setattr(fuzz, "_spawn", _stub_spawn(calls))

    args = _Args(tmp_path / "random")
    assert fuzz.cmd_run(args) == 0
    assert len(calls) == args.n, "random mode must run --n cases"

    args.matrix = True
    before = len(calls)
    assert fuzz.cmd_run(args) == 0
    assert len(calls) - before == len(fuzz.MUTATIONS), (
        "matrix mode must run exactly one case per catalog entry"
    )
