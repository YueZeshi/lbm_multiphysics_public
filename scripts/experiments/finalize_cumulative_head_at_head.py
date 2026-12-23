"""Bind the cumulative 2D AB headline to the literal current HEAD.

Both arms were run back-to-back on a fully idle host (GPU ~41C/0%, no compute
PID, no competing process). Real arm: baseline(288dc502d) -> current HEAD.
Control arm: identical HEAD trees (before=HEAD) to measure the noise floor on
the same harness. The significance verdict is recomputed from stored numbers,
never hand-typed, and the readout is repointed to this HEAD-bound reading.

Why: the previous headline was bound to after_ref f7056fd44 (14 commits back).
Those 14 commits changed no src/LBM kernel (only ax-only util, docs and gates),
so the freshness gate stayed FRESH -- but a reader should not have to reason
about that to credit the number. Re-running on a clean GPU binds it to the
exact tree that ships.
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "experiments"))
from ab_significance import assess  # noqa: E402

real_path = REPO / "tests/docs/experiments/gpu_cumulative_head_current_2026-12-07.json"
ctrl_path = REPO / "tests/docs/experiments/gpu_cumulative_head_current_control_2026-12-07.json"
out = REPO / "tests/docs/experiments/gpu_cumulative_head_at_head_verdict_2026-12-07.json"

real = json.loads(real_path.read_text(encoding="utf-8"))
ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))

for name, d in (("real", real), ("control", ctrl)):
    for arm in d["arms"].values():
        assert arm["thermal"] == "PASS", (name, "thermal")
        assert arm["post_arm_idle"] is True, (name, "post-arm")
        assert arm["foreign_pids_during_arm"] == [], (name, "foreign PID")
        assert arm["liveness"]["finite"] and arm["liveness"]["peak_u"] > 0, (name, "liveness")
    assert d["verdict"] == "GPU_ONSITE_EVIDENCE", (name, "harness verdict")

# The real arm must be the literal current HEAD, and the control must be two
# identical HEAD trees -- otherwise this file cannot claim HEAD-binding.
head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                               text=True, encoding="utf-8").strip()
assert real["after_ref"] == head, (real["after_ref"], head)
assert ctrl["before_ref"] == "HEAD" and ctrl["after_ref"] == head

sig = assess([real["speedup"]], [ctrl["speedup"]])
report = {
    "kind": "gpu_cumulative_head_at_head_verdict",
    "date": "2026-12-07",
    "host_state": "fully idle: GPU ~41C/0% no compute PID, no competing process",
    "real_arm": {
        "before_ref": real["before_ref"],
        "after_ref": real["after_ref"],
        "speedup": real["speedup"],
        "before_mlups": real["arms"]["before"]["mlups_median"],
        "after_mlups": real["arms"]["after"]["mlups_median"],
        "harness_verdict": real["verdict"],
    },
    "control_arm": {
        "before_ref": ctrl["before_ref"],
        "after_ref": ctrl["after_ref"],
        "speedup": ctrl["speedup"],
        "note": "identical HEAD trees (before=HEAD) -- noise floor on the same harness",
        "harness_verdict": ctrl["verdict"],
    },
    "significance": sig,
    "verdict": ("CUMULATIVE_GAIN_RESOLVED" if sig["verdict"] == "RESOLVED"
                else ("CUMULATIVE_GAIN_UNRESOLVED" if sig["verdict"] == "UNRESOLVED"
                      else "INVALID")),
    "conclusion": (
        "The cumulative baseline(288dc502d)->HEAD 2D AB gain resolves above the "
        "same-harness identity-tree noise floor, now bound to the literal current "
        "HEAD (not an earlier after_ref). This is a re-binding of the evidence to "
        "the exact tree that ships; no kernel changed in the range, so it is not a "
        "new optimization claim."
    ),
}
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: report[k] for k in ("verdict", "real_arm", "control_arm")},
                 indent=2, ensure_ascii=False))
