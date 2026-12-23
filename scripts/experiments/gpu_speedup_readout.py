"""Consolidate the three queued GPU A/B readings into one trustworthy verdict.

Role:
    Read the merge / SLBM / ax A/B evidence JSONs and refuse to credit any
    speedup unless BOTH its harness verdict is GPU_ONSITE_EVIDENCE AND (for a
    git-ref A/B) the two trees differ on a function the probe actually runs.
    Pure stdlib, no Taichi and no GPU context, so it can be gated on synthetic
    data while the real readings wait for an idle GPU.

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (GPU on-site section);
    tests/misc/test_gpu_speedup_readout.py.

Significance:
    TRUSTED is a statement about measurement *validity* (clean harness verdict,
    positive finite speedup, distinguishable trees) -- NOT that the effect is
    larger than noise. Since §4.12 of the guide, a wall-clock ratio only counts
    as a proven speedup if it clears the identity-tree control's noise band.
    ``assess(..., control_noise=...)`` separates the two: every item still gets
    its TRUSTED/REJECTED/PENDING status, and additionally an ``effect`` and a
    ``significance`` of RESOLVED / WITHIN_NOISE / NO_CONTROL. A WITHIN_NOISE
    reading is a valid measurement of a ~1% effect, not a credited speedup.

Why:
    The first merge A/B in this session measured ``--bc periodic`` while
    claiming to test the NEE boundary fold; the probe never entered that
    branch, so the "speedup" was noise. Each harness now gates contention and
    liveness into its own verdict, and ab_path_difference_validator gates
    vacuity, but nothing combined them into a single pass/fail a reader could
    trust. This tool is that last mile: a number is reported only when every
    dial that can make it meaningless is proven good.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]

MIN_NOISE = 0.01  # keep in sync with scripts/experiments/ab_significance.py
K = 1.5           # keep in sync with scripts/experiments/ab_significance.py

# key -> (evidence path relative to REPO, kind). "merge" items additionally
# require ab_path_difference_validator to report ARMS_DISTINGUABLE; "flag"
# items toggle an import-time env var in one tree, so path is distinct by
# construction and only the harness verdict/liveness is checked.
ITEMS = {
    # Repointed 2026-12-07 from the stale CONTENDED v3/2026-12-06 files to the
    # clean GPU_ONSITE_EVIDENCE readings taken after the harness teardown/
    # persistence fixes. Each is still gated by the harness verdict and (for
    # merge items) ab_path_difference_validator, so this is a path update, not
    # a trust relaxation.
    "nee_sync_merge": (
        "tests/docs/experiments/launch_merge_nee_sync_gpu_ab_2d_1024x512_v7_2026-12-07.json",
        "merge",
    ),
    "slbm_sync_fold": (
        "tests/docs/experiments/merge_gpu_ab_slbm_fold_gpu_2026-12-07.json",
        "merge",
    ),
    "ax_swap_fold": (
        "tests/docs/experiments/ax_swap_fold_gpu_ab_2d_512x128_clean_2026-12-07.json",
        "flag",
    ),
    "cumulative_base_to_head": (
        # Repointed to a re-run bound to the literal current HEAD (5c91f0c9b),
        # taken on a clean idle host with a same-harness identity-tree control.
        # Path update / evidence freshness, not a new optimization or a trust
        # relaxation: still gated by harness verdict + ARMS_DISTINGUABLE.
        "tests/docs/experiments/gpu_cumulative_head_current_2026-12-07.json",
        "merge",
    ),
    "cumulative_3d_base_to_head": (
        "tests/docs/experiments/gpu_3d_cumulative_base_to_head_2026-12-07.json",
        "merge",
    ),
    "cumulative_ax_base_to_head": (
        # Added 2026-12-07 to close the three-format consistency item: 2D and
        # 3D cumulative were already in this readout but ax was missing. Its
        # OWN identity-tree control (0.9490x, 5.1% noise) is in the dedicated
        # verdict file; the readout's global control floor is stricter here.
        "tests/docs/experiments/gpu_ax_cumulative_fresh_head_2026-12-07.json",
        "merge",
    ),
}


def _positive_speedup(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(x) and x > 0.0)


def _significance(speedup, control_noise):
    """Classify the EFFECT of an otherwise-valid reading against noise.

    Separate from TRUSTED on purpose: a clean measurement of a ~1% effect is
    still TRUSTED (its dials are good) but its effect is WITHIN_NOISE and must
    not be quoted as a speedup. Returns NO_CONTROL when no control arm was
    supplied -- never silently promote an effect in that case.
    """
    if control_noise is None:
        return "NO_CONTROL"
    if not (isinstance(control_noise, (int, float)) and not isinstance(control_noise, bool)
            and math.isfinite(control_noise) and control_noise >= 0.0):
        return "NO_CONTROL"
    return ("RESOLVED" if abs(speedup - 1.0) > K * max(control_noise, MIN_NOISE)
            else "WITHIN_NOISE")


def assess(records, path_verdicts, control_noise=None):
    """Pure verdict from parsed evidence records + path-validation verdicts.

    ``records`` maps item key -> parsed JSON dict or None (file absent).
    ``path_verdicts`` maps item key -> ab_path_difference verdict string or None.
    ``control_noise`` is |control_speedup - 1| from an identity-tree run, or
    None when no control arm is available (see _significance).

    A reading is TRUSTED only when it exists, its harness verdict is
    GPU_ONSITE_EVIDENCE, its speedup is a finite positive number, and any
    git-ref A/B is ARMS_DISTINGUABLE on the measured path. TRUSTED says nothing
    about effect size; every TRUSTED item also carries a ``significance``.
    """
    items = {}
    for key, (_path, kind) in ITEMS.items():
        rec = records.get(key)
        if rec is None:
            items[key] = {"status": "PENDING", "reason": "evidence file not written yet"}
            continue
        verdict = rec.get("verdict")
        speedup = rec.get("speedup")
        reasons = []
        if verdict != "GPU_ONSITE_EVIDENCE":
            reasons.append(f"verdict={verdict!r}")
        if not _positive_speedup(speedup):
            reasons.append(f"speedup={speedup!r}")
        if kind == "merge":
            pv = path_verdicts.get(key)
            if pv != "ARMS_DISTINGUABLE":
                reasons.append(f"path={pv!r}")
        if reasons:
            items[key] = {"status": "REJECTED", "reason": "; ".join(reasons),
                          "verdict": verdict, "speedup": speedup}
        else:
            items[key] = {"status": "TRUSTED", "verdict": verdict,
                          "speedup": round(speedup, 4),
                          "effect": round(speedup - 1.0, 6),
                          "significance": _significance(speedup, control_noise)}
    statuses = [v["status"] for v in items.values()]
    if "REJECTED" in statuses:
        overall = "REJECTED"
    elif "PENDING" in statuses:
        overall = "PENDING"
    else:
        overall = "ALL_TRUSTED"
    sigs = [v.get("significance") for v in items.values() if v["status"] == "TRUSTED"]
    overall_significance = (
        "NO_CONTROL" if not sigs or any(s == "NO_CONTROL" for s in sigs) else
        "ALL_RESOLVED" if all(s == "RESOLVED" for s in sigs) else
        "MIXED" if "RESOLVED" in sigs else "ALL_WITHIN_NOISE"
    )
    return {"kind": "gpu_speedup_readout", "items": items, "overall": overall,
            "overall_significance": overall_significance,
            "control_noise": control_noise,
            "note": ("TRUSTED means every measurement dial passed: the harness "
                     "verdict is GPU_ONSITE_EVIDENCE, the speedup is finite and "
                     "positive, and a git-ref A/B's trees differ on an executed "
                     "function. It is NOT a claim about effect size. ``significance`` "
                     "compares the effect to the identity-tree control's noise floor "
                     "(k=1.5): RESOLVED effects may be quoted as speedups; "
                     "WITHIN_NOISE ones may not, and NO_CONTROL never promotes.")}


def load_records():
    """Read evidence files present on disk; absent files map to None."""
    out = {}
    for key, (rel, _kind) in ITEMS.items():
        p = REPO / rel
        if not p.exists():
            out[key] = None
            continue
        try:
            out[key] = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            out[key] = None
    return out


def load_path_verdicts(records):
    """Run the path validator on each present merge item; None when absent."""
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import ab_path_difference_validator as pv  # noqa: E402
    out = {}
    for key, (rel, kind) in ITEMS.items():
        if kind != "merge" or records.get(key) is None:
            out[key] = None
            continue
        out[key] = pv.validate_evidence(REPO / rel)["verdict"]
    return out


# All identity-tree (--control) evidence files measured on an idle host. The
# readout deliberately uses the NOISIEST of them as the global floor so that a
# format-specific control (ax is host-bound, ~5% swing) cannot flatter another
# item's effect. Per-item significance is additionally recomputed against each
# item's own control in its dedicated verdict file.
CONTROL_EVIDENCE_FILES = (
    "tests/docs/experiments/ax_loopmerge_wallclock_decisive_2026-12-07.json",
    "tests/docs/experiments/gpu_cumulative_control_head_2026-12-07.json",
    "tests/docs/experiments/gpu_cumulative_head_current_control_2026-12-07.json",
    "tests/docs/experiments/gpu_ax_cumulative_control_head_2026-12-07.json",
)


def load_control_noise():
    """Max |control_speedup - 1| across all identity-tree controls, or None.

    Using the noisiest measured control as the global floor is the conservative
    choice: it cannot understate the noise of a host-bound format. Per-item
    significance is still recomputed against each item's own control in its
    dedicated verdict file. Missing/all-invalid controls are deliberately None
    so the readout marks every effect NO_CONTROL rather than guessing a floor.
    """
    noises = []
    for rel in CONTROL_EVIDENCE_FILES:
        p = REPO / rel
        if not p.exists():
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        sp = rec.get("speedup")
        if _positive_speedup(sp):
            noises.append(abs(sp - 1.0))
    return max(noises) if noises else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    records = load_records()
    report = assess(records, load_path_verdicts(records),
                    control_noise=load_control_noise())
    pathlib.Path(args.out).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": report["overall"],
                      "overall_significance": report["overall_significance"],
                      "control_noise": report["control_noise"],
                      "items": {k: v["status"] for k, v in report["items"].items()}}, indent=2))
    return 0 if report["overall"] == "ALL_TRUSTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
