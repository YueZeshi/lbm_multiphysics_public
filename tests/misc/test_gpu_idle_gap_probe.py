"""Gate for the GPU idle-gap probe's pure classification helpers.

Role:
    Prove the settle-achievability verdict and the WDDM stale-PID filter are
    correct without touching a GPU. The probe itself is a read-only
    measurement; these helpers make its decisions testable.

Callers:
    make test-fast (misc suite); scripts/experiments/gpu_idle_gap_probe.py.
"""
import importlib.util
import pathlib

import pytest

_MOD = pathlib.Path(__file__).resolve().parents[2] / "scripts/experiments/gpu_idle_gap_probe.py"
_spec = importlib.util.spec_from_file_location("gpu_idle_gap_probe", _MOD)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def test_parse_compute_pids_filters_stale_and_blank():
    # --query-compute-apps=pid emits one PID per line; WDDM stale entries
    # are literal "[N/A]" and must not count as a live compute process.
    csv = "1234\n[N/A]\n\n5678\n [N/A] \n9999\n"
    assert probe.parse_compute_pids(csv) == ["1234", "5678", "9999"]


def test_parse_compute_pids_empty_is_no_compute():
    assert probe.parse_compute_pids("") == []
    assert probe.parse_compute_pids("  \n [N/A] \n") == []


@pytest.mark.parametrize("longest,threshold,expected", [
    (0.0, 60.0, False),          # the external-ramp case: never idle
    (59.9, 60.0, False),         # just short of the gate
    (60.0, 60.0, True),          # exactly at the gate
    (75.0, 60.0, True),          # comfortably open
    (100.0, 0.0, False),         # a zero/invalid threshold cannot be "achieved"
    (None, 60.0, False),         # no samples -> cannot claim achievable
])
def test_settle_achievable_boundaries(longest, threshold, expected):
    assert probe.settle_achievable(longest, threshold) is expected
