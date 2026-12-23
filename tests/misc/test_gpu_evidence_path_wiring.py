"""Gate: the trust readout consumes CLEAN evidence, not the retired queued chain.

Role:
    Three fold paths were once duplicated as literals in the chain collector,
    the readout and the NEE job's --out; a drift made the readout report PENDING
    after ~72 h of measuring. Those queued jobs were retired: clean GPU_ONSITE
    evidence (2026-12-07) was measured directly and the readout was repointed at
    it, while chain_pending_gpu_abs.py still holds the stale 2026-12-06 paths.
    This gate flips the old polarity (R86): the readout MUST NOT equal the
    retired chain paths and MUST point at the clean files. A regression back to
    the queued paths -- or a stale clean path -- is caught. Pure stdlib, no GPU.

Callers:
    make test-fast (misc suite); consolidated gate set.
"""
import importlib.util
import json
import pathlib

_REPO = pathlib.Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, _REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


readout = _load("gpu_speedup_readout", "scripts/experiments/gpu_speedup_readout.py")
chain = _load("chain_pending_gpu_abs", "scripts/experiments/chain_pending_gpu_abs.py")

# Clean, authoritative evidence the readout was repointed at (commit dadf79c9c).
CLEAN = {
    "nee_sync_merge": "tests/docs/experiments/launch_merge_nee_sync_gpu_ab_2d_1024x512_v7_2026-12-07.json",
    "slbm_sync_fold": "tests/docs/experiments/merge_gpu_ab_slbm_fold_gpu_2026-12-07.json",
    "ax_swap_fold": "tests/docs/experiments/ax_swap_fold_gpu_ab_2d_512x128_clean_2026-12-07.json",
}


def _rel(p):
    return str(pathlib.Path(p).relative_to(_REPO)).replace("\\", "/")


def retired_paths():
    return [_rel(chain.BARRIER), chain.SLBM_OUT, chain.AX_OUT]


def wiring_mismatches(items, clean=CLEAN):
    """Keys whose readout path is stale or points back at the retired chain."""
    retired = retired_paths()
    bad = []
    for k, want in clean.items():
        got = items[k][0]
        if got != want or got in retired:
            bad.append(k)
    return bad


def test_readout_uses_clean_not_retired_chain():
    assert wiring_mismatches(readout.ITEMS) == []


def test_gate_has_teeth_on_path_drift():
    drifted = {k: (v[0], v[1]) for k, v in readout.ITEMS.items()}
    drifted["slbm_sync_fold"] = (retired_paths()[1], "merge")
    assert "slbm_sync_fold" in wiring_mismatches(drifted)


def test_clean_files_carry_gpu_onsite_verdict():
    """The repointed paths exist and self-report GPU_ONSITE_EVIDENCE (R68/R87)."""
    for k, rel in CLEAN.items():
        data = json.loads((_REPO / rel).read_text(encoding="utf-8"))
        assert data.get("verdict") == "GPU_ONSITE_EVIDENCE", (k, rel)
