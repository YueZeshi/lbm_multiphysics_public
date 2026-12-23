"""The validation harness must have teeth before it judges DEM output.

Role:
    Run ``tests/dem/_selftest.py``: hand-computed oracle values, accept/reject
    legs of every metric and the static scanner. Works without ``DEM``.
Callers:
    pytest (fast lane), tests/dem/run_benchmarks.py via gate_harness
"""

from tests.dem._gates import format_report, gate_harness
from tests.dem._pytest_support import run_gate
from tests.dem._selftest import CHECKS, failures, run


def test_harness_self_tests_pass():
    rows = run()
    bad = failures(rows)
    assert not bad, bad
    assert len(rows) == len(CHECKS) >= 10


def test_harness_gate_is_green_and_counts_rows():
    report = run_gate(gate_harness)
    assert report["status"] == "PASS", format_report(report)
    assert report["metrics"]["n"] >= 10
    assert report["metrics"]["failed"] == []
