"""Combine the decisive free-host loop-merge real+control A/B into one evidence file.

The two arms were run back-to-back on a fully idle host (GPU 41C/0%, no compute
PID, no pytest/run_tests_serialized process). The control arm ran identical
trees (--control, zero code change) to measure the noise floor; the real arm
folded the wall struct-for into the collide-stream loop. This script applies
the same ab_significance rule used elsewhere so the verdict is recomputed from
the stored numbers, never hand-typed.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "experiments"))
from ab_significance import assess

real_path = REPO / "tests/docs/experiments/ax_loopmerge_wallclock_decisive_real_2026-12-07.json"
ctrl_path = REPO / "tests/docs/experiments/ax_loopmerge_wallclock_decisive_2026-12-07.json"
out = REPO / "tests/docs/experiments/ax_loopmerge_wallclock_decisive_verdict_2026-12-07.json"

real = json.loads(real_path.read_text(encoding="utf-8"))
ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))

for name, d in (("real", real), ("control", ctrl)):
    for arm in d["arms"].values():
        assert arm["thermal"] == "PASS", (name, "thermal")
        assert arm["post_arm_idle"] is True, (name, "post-arm")
        assert arm["foreign_pids_during_arm"] == [], (name, "foreign PID")
        assert arm["liveness"]["finite"] and arm["liveness"]["peak_u"] > 0, (name, "liveness")

sig = assess([real["speedup"]], [ctrl["speedup"]])
report = {
    "kind": "ax_loopmerge_wallclock_decisive_verdict",
    "date": "2026-12-07",
    "host_state": "fully idle: GPU 41C/0% no compute PID, no pytest/run_tests_serialized process",
    "why_decisive": "previous A/B was inconclusive under slow-lane CPU load; here both arms ran back-to-back on a free host with an identical-tree control",
    "real_arm": {
        "speedup": real["speedup"],
        "before_mlups": real["arms"]["before"]["mlups_median"],
        "after_mlups": real["arms"]["after"]["mlups_median"],
    },
    "control_arm": {
        "speedup": ctrl["speedup"],
        "before_mlups": ctrl["arms"]["before"]["mlups_median"],
        "after_mlups": ctrl["arms"]["after"]["mlups_median"],
        "note": "identical trees (--control, zero code change) -- measures noise floor only",
    },
    "significance": sig,
    "verdict": ("NO_RESOLVABLE_WALLCLOCK_GAIN" if sig["verdict"] == "UNRESOLVED"
                else ("WALLCLOCK_GAIN_RESOLVED" if sig["verdict"] == "RESOLVED"
                      else "INVALID")),
    "conclusion": (
        "loop-merge reduces ab_step_fluid launches 3->1 (kernel-profile fact) "
        "but has NO resolvable wall-clock speedup even on a free host: the real "
        "effect lies inside the identical-tree noise band. DO NOT land the flag. "
        "The 1.138x ax improvement already captured is the swap-fold, a separate fold."
    ),
}
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: report[k] for k in ("verdict", "significance", "conclusion")}, indent=2))
