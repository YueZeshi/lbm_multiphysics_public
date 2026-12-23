"""Tests for the memory/crash-risk preflight detector (LBM.run.preflight).

These are pure-Python tests — no Taichi, no solver construction, no JIT. They
exercise the estimator and verdict logic against synthetic MemorySnapshots so
the verdict thresholds are pinned and regressions are caught cheaply.
"""
from __future__ import annotations

from LBM.run.preflight import (
    MemorySnapshot,
    Verdict,
    assess,
    assess_case,
    estimate_fields,
    read_meminfo,
)

_GB = 1024**3


def _snap(
    committed_gb: float = 2.5,
    avail_gb: float = 2.0,
    limit_gb: float = 6.0,
    total_gb: float = 3.8,
    swap_gb: float = 4.0,
    wslconfig_ok: bool = True,
) -> MemorySnapshot:
    return MemorySnapshot(
        mem_total_b=int(total_gb * _GB),
        mem_available_b=int(avail_gb * _GB),
        commit_limit_b=int(limit_gb * _GB),
        committed_as_b=int(committed_gb * _GB),
        swap_total_b=int(swap_gb * _GB),
        wslconfig_memory_ok=wslconfig_ok,
    )


# ── estimator ──────────────────────────────────────────────────────────


def test_estimate_2d_f32_matches_documented_bytes():
    # 176 B/cell f32 2D (CONTRIBUTING.md table), f64 doubles it.
    est = estimate_fields(2, 10, 10, 1, precision_bytes=4)
    assert est.bytes_per_cell == 176
    assert est.field_bytes == 100 * 176
    est64 = estimate_fields(2, 10, 10, 1, precision_bytes=8)
    assert est64.bytes_per_cell == 352


def test_estimate_3d_f32_matches_documented_bytes():
    # 336 B/cell f32 3D (CONTRIBUTING.md table).
    est = estimate_fields(3, 100, 40, 40, precision_bytes=4)
    assert est.bytes_per_cell == 336
    assert est.field_bytes == 160_000 * 336


def test_estimate_3d_modules_increase_footprint():
    base = estimate_fields(3, 20, 20, 20, precision_bytes=4)
    full = estimate_fields(
        3, 20, 20, 20, thermal=True, porous=True, n_species=3, precision_bytes=4,
    )
    assert full.bytes_per_cell > base.bytes_per_cell
    assert full.field_bytes > base.field_bytes


def test_estimate_jit_budget_is_dimension_dependent():
    e2 = estimate_fields(2, 10, 10, 1)
    e3 = estimate_fields(3, 10, 10, 10)
    assert e3.jit_budget_bytes > e2.jit_budget_bytes


# ── verdicts ───────────────────────────────────────────────────────────


def test_small_2d_on_healthy_vm_is_pass():
    res = assess(dim=2, nx=100, ny=40, snapshot=_snap(committed_gb=2.5, limit_gb=6.0))
    assert res.verdict == Verdict.PASS
    assert res.exit_code == 0


def test_huge_3d_grid_is_block():
    res = assess(dim=3, nx=400, ny=300, nz=300, snapshot=_snap())
    assert res.verdict == Verdict.BLOCK
    assert res.exit_code == 2


def test_field_allocation_exceeding_memavailable_is_block():
    # ~10 GB field allocation on a VM with only 1 GB available -> must block.
    res = assess(
        dim=3, nx=1500, ny=1500, nz=1500,
        snapshot=_snap(committed_gb=0.1, avail_gb=1.0, limit_gb=8.0),
    )
    assert res.verdict == Verdict.BLOCK
    assert any("MemAvailable" in r for r in res.reasons)


def test_heavily_committed_vm_warns():
    # VM at 3.8/6.0 GB committed: small 2D case projects to ~4.4GB (>70% WARN)
    # but stays under the 92% BLOCK line.
    res = assess(dim=2, nx=100, ny=40, snapshot=_snap(committed_gb=3.8, limit_gb=6.0))
    assert res.verdict == Verdict.WARN
    assert res.exit_code == 1


def test_near_dead_vm_blocks_even_small_case():
    # At 5.0/6.0 GB committed, even a small 2D case pushes past 92% -> block.
    res = assess(dim=2, nx=100, ny=40, snapshot=_snap(committed_gb=5.0, limit_gb=6.0))
    assert res.verdict == Verdict.BLOCK
    assert res.exit_code == 2


def test_unset_wslconfig_cap_warns():
    res = assess(
        dim=2, nx=100, ny=40,
        snapshot=_snap(wslconfig_ok=False),
    )
    assert res.verdict == Verdict.WARN
    assert any("wslconfig" in r for r in res.reasons)


def test_snapshot_parsing_from_real_proc():
    snap = read_meminfo()
    if snap is not None:  # only runs on Linux; skipped elsewhere
        assert snap.mem_total_b > 0
        assert snap.commit_limit_b >= snap.committed_as_b
        assert snap.headroom_b >= 0


# ── yaml case assessment ──────────────────────────────────────────────


def test_assess_case_parses_dimension_modules_precision():
    cfg = {
        "basic": {"dimension": 3, "precision": "f64"},
        "spaceControl": {"geometry": [0.2, 0.2, 0.2], "DX": 0.01},  # 20^3
        "module": {"temperature": True, "porous_media": True, "chemistry": True},
        "chemicalProperties": {"species": ["A", "B", "C"]},
    }
    res = assess_case(cfg, snapshot=_snap())
    # f64 doubles per-cell bytes; 20^3 cells with modules
    assert res.estimate.cells == 8000
    assert res.estimate.bytes_per_cell % 8 == 0  # f64 -> even multiple of 8
    # small f64 grid on healthy VM should still be safe
    assert res.verdict in (Verdict.PASS, Verdict.WARN)


def test_assess_case_without_geometry_does_not_crash():
    cfg = {"basic": {"dimension": 2}}
    res = assess_case(cfg, snapshot=_snap())
    assert res.estimate.cells >= 1  # defaults to nx=0 -> 1 cell, no crash


def test_assess_case_invalid_dim_falls_back_to_2d():
    cfg = {"basic": {"dimension": 9}}
    res = assess_case(cfg, snapshot=_snap())
    assert res.estimate.bytes_per_cell == 176  # defaulted to 2D
