"""Serialized-runner batching gate: batch only Taichi-free modules, keep identity.

The full fast lane has ~600 modules; one Python+pytest process per module spends
most of its wall time on startup for gates that never touch Taichi. Batching
those modules is a pure execution optimisation 鈥?pytest node IDs must stay
byte-identical, so failures are still attributable to the original module.

This module pins the *planning* pieces without launching pytest (R62: teeth come
from module files whose markers are actually read, plus a JUnit fixture whose
classname must map back to the right module).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.harness import add_path

_REPO = Path(__file__).resolve().parents[2]
add_path("scripts")

import run_tests_serialized as rts  # noqa: E402
import serial_plan as rsp  # noqa: E402


def _mods(tmp_path: Path, spec: list[tuple[str, str]]) -> list[Path]:
    out = []
    for name, body in spec:
        p = tmp_path / f"test_{name}.py"
        p.write_text(body, encoding="utf-8")
        out.append(p)
    return out


def test_static_detection_reads_markers_not_guesses(tmp_path):
    static, taichi, init, solver, gone = _mods(tmp_path, [
        ("plain", "import pathlib\n\ndef test_x():\n    assert True\n"),
        ("ti_field", "import taichi as ti\n\ndef test_x():\n    ti.field(ti.i32, shape=1)\n"),
        ("ti_init", "def test_x():\n    ti.init(arch=ti.cpu)\n"),
        ("solver", "def test_x():\n    s = LBM3DSolver()\n"),
        ("gone", "def test_x():\n    pass\n"),
    ])
    quoted = _mods(tmp_path, [
        ("quoted", 'SRC = "ti.init(arch=ti.cpu)"\n'
                   'def test_x():\n    assert "ti.kernel" in SRC\n'),
    ])[0]
    gone.unlink()  # unreadable 鈬?isolated, never silently trusted
    assert rsp.is_static_module(static) is True
    assert rsp.is_static_module(quoted) is True, "quoted kernel text must not waste a launch"
    for m in (taichi, init, solver, gone):
        assert rsp.is_static_module(m) is False


def test_plan_batches_preserves_every_module_and_isolates_taichi(tmp_path):
    mods = _mods(tmp_path, [
        ("s1", "def test_a(): pass\n"),
        ("t1", "ti.init(arch=ti.cpu)\ndef test_b(): pass\n"),
        ("s2", "def test_c(): pass\n"),
        ("s3", "def test_d(): pass\n"),
        ("s4", "def test_e(): pass\n"),
        ("t2", "@ti.kernel\ndef f(): pass\n\ndef test_f(): pass\n"),
        ("s5", "def test_g(): pass\n"),
    ])
    batches = rsp.plan_batches(mods, batch_size=2)
    flat = [m for b in batches for m in b]
    assert flat == mods, "order / membership must be unchanged"
    assert all(len(b) <= 2 for b in batches)
    assert any(b == [mods[1]] for b in batches), "taichi module must stand alone"
    assert any(b == [mods[5]] for b in batches)
    assert not any(len(b) > 1 and any(not rsp.is_static_module(m) for m in b)
                   for b in batches), "no Taichi module may share a process"


def test_batch_size_one_reproduces_one_module_per_process(tmp_path):
    mods = _mods(tmp_path, [(f"s{i}", "def test_x(): pass\n") for i in range(5)])
    batches = rsp.plan_batches(mods, batch_size=1)
    assert batches == [[m] for m in mods]


def test_junit_attribution_survives_test_classes_and_failures(tmp_path):
    mods = _mods(tmp_path, [
        ("alpha", "def test_ok(): pass\n"),
        ("beta", "class TestB:\n    def test_bad(self): pass\n"),
    ])
    xml = tmp_path / "junit.xml"
    xml.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="pytest">'
        f'<testcase classname="{rts.module_classname(mods[0])}" '
        'name="test_ok" time="0.5" />'
        f'<testcase classname="{rts.module_classname(mods[1])}.TestB" '
        'name="test_bad" time="1.25"><failure message="boom" /></testcase>'
        '</testsuite></testsuites>', encoding="utf-8")
    got = rts.parse_junit(xml, mods)
    a = got[str(mods[0].relative_to(_REPO))]
    b = got[str(mods[1].relative_to(_REPO))]
    assert (a["tests"], a["failures"], a["seconds"]) == (1, 0, pytest.approx(0.5))
    assert (b["tests"], b["failures"], b["seconds"]) == (1, 1, pytest.approx(1.25))


def test_collect_output_parses_node_ids_only():
    text = (
        "tests/core/test_a.py::test_x PASSED\n"
        "tests/amr/test_b.py::TestC::test_y PASSED\n"
        "  warnings summary:\n    tests/core/test_a.py:12: warn\n"
        "3790/4745 tests collected (955 deselected) in 15.07s\n"
    )
    assert rsp.parse_collect_output(text) == {
        "tests/core/test_a.py", "tests/amr/test_b.py",
    }


def test_failed_collect_pass_never_filters_modules(monkeypatch):
    """A broken collect pass must fall back to all modules, not drop coverage."""
    class Broken:
        returncode = 2
        stdout = ""
        stderr = "collection error"

    monkeypatch.setattr(rts.subprocess, "run", lambda *a, **k: Broken())
    assert rsp.collect_selected_modules(["tests"], "not slow", "") is None


def test_real_tree_has_a_batching_opportunity():
    """Teeth: the actual suite must contain static modules worth batching."""
    modules, missing = rts.plan_modules(["tests"])
    assert not missing
    static = [m for m in modules if rsp.is_static_module(m)]
    assert len(static) > 100, "classifier went blind 鈥?investigate, do not batch"
    # R94: AMR tests construct solvers through helper factories whose names a
    # constructor whitelist cannot see; batching them caused an access violation.
    amr = rts.plan_modules(["tests/amr"])[0]
    assert amr and all(not rsp.is_static_module(m) for m in amr), \
        "an AMR module was classified static 鈥?that reintroduces the multi-solver crash"
    batches = rsp.plan_batches(modules, 8)
    assert len(batches) < len(modules), "batching must actually reduce processes"

def test_auto_jobs_is_conservative_when_facts_are_missing():
    """Unknown cores mean 1; unknown RAM caps at 2 -- never invent capacity."""
    jobs, reasons = rsp.auto_jobs(None, None, 0, False)
    assert jobs == 1
    assert any(r.startswith("cpu unknown") for r in reasons)


def test_auto_jobs_respects_thermal_and_busy_gpu():
    """R92: BLOCK pins 1, WARN caps 2, a busy GPU pins 1."""
    assert rsp.auto_jobs(16, 32.0, 2, False)[0] == 1
    assert rsp.auto_jobs(16, 32.0, 1, False)[0] <= 2
    assert rsp.auto_jobs(16, 32.0, 0, True)[0] == 1


def test_auto_jobs_is_monotone_and_capped():
    prev = 0
    for cores in (2, 4, 8, 16, 64):
        j = rsp.auto_jobs(cores, 64.0, 0, False, hard_cap=4)[0]
        assert prev <= j <= 4, (cores, j)
        prev = j
    # RAM is a real cap, not decoration: 3 GB free cannot support 4 workers.
    assert rsp.auto_jobs(64, 3.0, 0, False)[0] == 2


def test_resolve_jobs_passes_explicit_numbers():
    jobs, reasons = rsp.resolve_jobs("3")
    assert jobs == 3 and reasons == ["explicit -j 3"]
