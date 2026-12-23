"""test_slow_lane_red_classifier.py — the lane-red classifier must classify and must read real logs.

`scripts/experiments/slow_lane_red_classifier.py` exists because a strict
``xfail`` that *passes* is reported by pytest exactly like a genuine assertion
failure (``FAILED <nodeid>``), so a lane log alone cannot say whether a red is a
stale gate polarity or a solver problem.

These legs pin the two ways it went wrong / could go wrong while it was written:

1. **the log encoding**: the lane logs are written by a background-job capture as
   **UTF-16LE with a BOM**.  Reading those bytes as UTF-8 gave mojibake, zero
   ``FAILED`` matches, and the tool reported "NO TEETH" on a log that plainly
   contained reds.  A synthetic UTF-16 log is therefore part of the fixture.
2. **the teeth**: a log with no ``FAILED`` line must exit non-zero instead of
   printing a reassuring empty table.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "slow_lane_red_classifier.py"

_MODULE_SOURCE = """\
import pytest


@pytest.mark.xfail(strict=True, reason="A22: pinned defect")
def test_stale():
    assert True


class TestGroup:
    pytestmark = pytest.mark.xfail(strict=False, reason="legacy pin")

    def test_soft(self):
        assert True


def test_real():
    assert False
"""


def _load():
    spec = importlib.util.spec_from_file_location("slow_lane_red_classifier", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tree(tmp_path: pathlib.Path) -> pathlib.Path:
    tree = tmp_path / "tree"
    (tree / "tests").mkdir(parents=True)
    (tree / "tests" / "test_x.py").write_text(_MODULE_SOURCE, encoding="utf-8")
    return tree


@pytest.mark.parametrize("encoding", ["utf-16", "utf-8"])
def test_it_classifies_every_family_from_a_real_log(tmp_path, capsys, encoding):
    mod = _load()
    tree = _tree(tmp_path)
    log = tmp_path / "lane.log"
    payload = (
        "FAILED tests/test_x.py::test_stale\n"
        "FAILED tests/test_x.py::TestGroup::test_soft\n"
        "FAILED tests/test_x.py::test_real\n"
        "FAILED tests/test_missing.py::test_x\n"
    )
    log.write_bytes(payload.encode(encoding))
    assert mod.main([str(log), "--tree", str(tree)]) == 0
    out = capsys.readouterr().out
    assert "XPASS(strict)=1" in out, out
    # the class-level pytestmark applies to the method without its own decorator
    assert "XPASS=1" in out, out
    assert "ASSERTION=1" in out, out
    # a missing module must not be silently dropped from the ledger
    assert "UNRESOLVED=1" in out, out


def test_a_log_with_no_failed_line_is_not_a_green_reading(tmp_path, capsys):
    mod = _load()
    log = tmp_path / "lane.log"
    log.write_text("38 passed, 1 warning in 12.00s\n", encoding="utf-8")
    assert mod.main([str(log), "--tree", str(tmp_path)]) == 1
    assert "NO TEETH" in capsys.readouterr().out


def test_the_tools_own_self_test_passes():
    """The classifier's teeth must be provable without a lane run."""
    assert _load().main(["--self-test"]) == 0
