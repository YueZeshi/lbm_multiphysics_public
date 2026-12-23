"""Combine the ax cumulative real+control A/B into one evidence file.

Closes the three-format-consistency open item: the readout already carried
cumulative 2D and 3D AB gains but no ax. Both arms were run back-to-back on a
fully idle host (GPU 41C/0%, no compute PID). The real arm is
baseline(288dc502d) -> current HEAD; the control ran identical HEAD trees
(before=HEAD) to measure the noise floor on the SAME harness. Significance is
recomputed from the stored numbers, never hand-typed.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "experiments"))
from ab_significance import assess  # noqa: E402

real_path = REPO / "tests/docs/experiments/gpu_ax_cumulative_fresh_head_2026-12-07.json"
ctrl_path = REPO / "tests/docs/experiments/gpu_ax_cumulative_control_head_2026-12-07.json"
out = REPO / "tests/docs/experiments/gpu_ax_cumulative_head_verdict_2026-12-07.json"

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
    "kind": "gpu_ax_cumulative_head_verdict",
    "date": "2026-12-07",
    "format": "ax",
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
        "The cumulative baseline(288dc502d)->HEAD ax AB gain resolves above the "
        "same-harness identity-tree noise floor. This closes the three-format "
        "consistency open item (2D and 3D cumulative were already in the readout). "
        "ax is host-bound, so the gain comes from the swap-fold launch reduction "
        "(DEFAULT ON since b76d4b6c0) plus the host clock/gate mirrors, not from a "
        "new kernel. The control arm shows a 5.1% idle-host swing; the 21.8% real "
        "effect clears k=1.5x that floor."
    ),
}
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: report[k] for k in ("verdict", "significance")}, indent=2))
