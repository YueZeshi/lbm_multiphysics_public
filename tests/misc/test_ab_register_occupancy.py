"""Gate the 2D AB register/occupancy reading is truthful and has teeth.

R62/R68: a reading must be reproducible from a persisted source and the
judge must be able to go red on a mutated input.
"""
import json
from pathlib import Path

import pytest

from tests.harness import add_path

REPO = Path(__file__).resolve().parents[2]
add_path("scripts", "experiments")
import ab_register_occupancy as ro  # noqa: E402

VERDICT = REPO / ro.OUT
PROFILE = REPO / ro.PROFILE


def test_stored_verdict_is_truthful():
    d = json.loads(VERDICT.read_text(encoding="utf-8"))
    assert d["verdict"] == ro.assess(d["kernels"])["verdict"]
    assert d["verdict"] == "REGS_NOT_LIMITER"
    assert d["max_regs_core"] < ro.REGS_LIMIT
    assert d["all_zero_shared_core"] is True
    core = [k for k in d["kernels"] if k["name"].startswith(ro.CORE_PREFIX)]
    assert len(core) >= 2  # collision + macro both present (activity leg)
    assert d["thermal"] == "PASS"


def test_profile_source_exists_and_has_trace():
    p = json.loads(PROFILE.read_text(encoding="utf-8"))
    assert p["instrumented"] is True
    assert len(p["raw_trace"]) > 200
    assert p["grid"]["cells"] > 100000


def test_teeth_on_high_register_mutation():
    # A core kernel suddenly using >REGS_LIMIT registers must flip the verdict.
    d = json.loads(VERDICT.read_text(encoding="utf-8"))
    k = next(k for k in d["kernels"] if k["name"].startswith(ro.CORE_PREFIX))
    k["regs"] = ro.REGS_LIMIT + 8
    assert ro.assess(d["kernels"])["verdict"] == "REGS_WORTH_AUDIT"


def test_teeth_on_nonzero_shared_mutation():
    d = json.loads(VERDICT.read_text(encoding="utf-8"))
    k = next(k for k in d["kernels"] if k["name"].startswith(ro.CORE_PREFIX))
    k["shared_bytes"] = 4096
    assert ro.assess(d["kernels"])["verdict"] == "REGS_WORTH_AUDIT"


def test_teeth_on_missing_core_kernels():
    with pytest.raises(ro.TeethError):
        ro.assess({"snode_writer_10_kernel_0_serial": {"name": "snode_writer_10", "regs": 8,
                   "shared_bytes": 0, "grid": 1, "block": 1, "blocks_per_sm": 24}})
