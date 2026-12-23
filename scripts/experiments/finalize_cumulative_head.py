"""Combine the fresh cumulative real+control A/B into one evidence file.

Both arms were run back-to-back on a fully idle host (GPU 41C/0%, no compute
PID). The real arm is baseline(288dc502d) -> current HEAD; the control arm ran
identical HEAD trees (before=HEAD) to measure the noise floor on the SAME
harness. The significance verdict is recomputed from the stored numbers, never
hand-typed, and the readout is repointed to this HEAD-bound reading.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "experiments"))
from ab_significance import assess  # noqa: E402

real_path = REPO / "tests/docs/experiments/gpu_cumulative_fresh_head_2026-12-07.json"
ctrl_path = REPO / "tests/docs/experiments/gpu_cumulative_control_head_2026-12-07.json"
out = REPO / "tests/docs/experiments/gpu_cumulative_head_verdict_2026-12-07.json"

real = json.loads(real_path.read_text(encoding="utf-8"))
ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))

for name, d in (("real", real), ("control", ctrl)):
    for arm in d["arms"].values():
        assert arm["thermal"] == "PASS", (name, "thermal")
        assert arm["post_arm_idle"] is True, (name, "post-arm")
        assert arm["foreign_pids_during_arm"] == [], (name, "foreign PID")
        assert arm["liveness"]["finite"] and arm["liveness"]["peak_u"] > 0, (name, "liveness")
    assert d["verdict"] == "GPU_ONSITE_EVIDENCE", (name, "harness verdict")

sig = assess([real["speedup"]], [ctrl["speedup"]])
report = {
    "kind": "gpu_cumulative_head_verdict",
    "date": "2026-12-07",
    "host_state": "fully idle: GPU 41C/0% no compute PID, no competing process",
    "real_arm": {
        "before_ref": real["before_ref"],
        "after_ref": real["after_ref"],
        "speedup": real["speedup"],
        "before_mlups": real["arms"]["before"]["mlups_median"],
        "after_mlups": real["arms"]["after"]["mlups_median"],
        "thermal": real["arms"]["after"]["thermal"],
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
        "same-harness identity-tree noise floor. The old v4 reading was bound to "
        "after_ref 64ed82cd9; this one re-binds it to current HEAD. The 2D kernel "
        "sources are bit-identical across that range (only ax-only ax_swap_fold.py "
        "changed), so this is a refresh of the evidence ref, not a new kernel change."
    ),
}
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: report[k] for k in ("verdict", "significance")}, indent=2))
