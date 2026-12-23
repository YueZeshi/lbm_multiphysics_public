"""test_runner_diagnostics.py — unit tests for runner diagnostic helpers.

Covers audit item 2' (bare `except Exception: pass` → warning + breaker):
`_read_center_temperature` must warn on failure, break after
`_TEMP_DIAG_MAX_CONSECUTIVE_FAILS` consecutive failures, and reset the
streak on success.
"""

import logging

import pytest

from LBM.run import runner
from LBM.run.runner import _read_center_temperature


class _FakeField:
    """Mimics lb.TF.S — raises on access to simulate a diagnostic failure."""

    def __init__(self, fail=True, ndim=2):
        self._fail = fail
        self.shape = (8, 8, 1) if ndim == 3 else (8, 8)

    def __getitem__(self, idx):
        if self._fail:
            raise RuntimeError("field read failed")
        return 0.5


class _FakeLB:
    def __init__(self, fail=True):
        self.nx, self.ny = 8, 8
        self.TF = type("TF", (), {})()
        self.TF.S = _FakeField(fail=fail)
        if not fail:
            self.TF.get_physical_value = lambda x: x * 300.0


@pytest.fixture(autouse=True)
def _reset_breaker():
    runner._TEMP_DIAG_FAIL_STREAK = 0
    yield
    runner._TEMP_DIAG_FAIL_STREAK = 0


def test_failure_warns_and_counts(caplog):
    lb = _FakeLB(fail=True)
    with caplog.at_level(logging.WARNING):
        assert _read_center_temperature(lb, logging.getLogger("t")) is None
    assert runner._TEMP_DIAG_FAIL_STREAK == 1
    assert any("温度诊断失败" in r.message for r in caplog.records)


def test_breaker_after_consecutive_failures(caplog):
    lb = _FakeLB(fail=True)
    logger = logging.getLogger("t")
    with caplog.at_level(logging.WARNING):
        for _ in range(runner._TEMP_DIAG_MAX_CONSECUTIVE_FAILS):
            assert _read_center_temperature(lb, logger) is None
    assert any("熔断" in r.message for r in caplog.records)
    # Tripped breaker: no further attempts, no new records
    n_records = len(caplog.records)
    assert _read_center_temperature(lb, logger) is None
    assert len(caplog.records) == n_records


def test_success_resets_streak(caplog):
    logger = logging.getLogger("t")
    bad = _FakeLB(fail=True)
    with caplog.at_level(logging.WARNING):
        assert _read_center_temperature(bad, logger) is None
    assert runner._TEMP_DIAG_FAIL_STREAK == 1
    good = _FakeLB(fail=False)
    assert _read_center_temperature(good, logger) == pytest.approx(150.0)
    assert runner._TEMP_DIAG_FAIL_STREAK == 0
