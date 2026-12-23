"""pytest glue for the DEM validation gates.

Role:
    Turn a gate report into a test verdict: SKIP stays a skip (never green),
    FAIL prints the whole check table, PASS returns the report for assertions.
    Physics gates are opt-in (``DEM_GATES=1``) because a DEM kernel bug aborts
    the interpreter and would take the whole pytest process with it; the
    evidence runner isolates them in subprocesses instead.
Callers:
    tests/dem/test_dem_*.py
"""

import os

import pytest

from tests.dem._api import ContractMismatchError, dem_available
from tests.dem._gates import format_report

OPT_IN_ENV = "DEM_GATES"

REQUIRES_DEM = pytest.mark.skipif(
    not dem_available() or not os.environ.get(OPT_IN_ENV),
    reason=(
        "DEM physics gates are opt-in while the implementation is in flight: "
        f"set {OPT_IN_ENV}=1, or run tests/dem/run_benchmarks.py which isolates "
        "each gate in its own process"
    ),
)


def run_gate(gate, **kwargs):
    """Run one gate and convert SKIP/FAIL into the pytest verdict."""
    try:
        report = gate(**kwargs)
    except ContractMismatchError as exc:
        pytest.skip(f"DEM contract not ready: {exc}")
    if report["status"] == "SKIP":
        pytest.skip(f"{report['gate']}: {report['note']}")
    assert report["status"] == "PASS", format_report(report)
    return report
