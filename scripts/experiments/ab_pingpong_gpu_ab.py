"""A/B the opt-in AB ping-pong step against the fused default on a real GPU.

Role:
    Runs the shipped step-perf probe twice -- once with ``LBM_AB_PINGPONG``
    unset (fused macro kernel, one launch) and once with it set (alternating
    buffers, copy kernel gone) -- and writes the ratio as evidence.
Callers:
    docs/dev/gpu-optimization-iteration-guide.md (section 4.9)
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "bench" / "lbm_step_perf_probe.py"


def run_arm(env_value, args, out_path):
    env = dict(os.environ)
    env.pop("LBM_AB_PINGPONG", None)
    env.pop("LBM_AB_PINGPONG_COPY", None)
    if env_value is not None:
        env["LBM_AB_PINGPONG"] = env_value
    cmd = [sys.executable, str(PROBE), "--format", args.format, "--arch", args.arch,
           "--nx", str(args.nx), "--ny", str(args.ny), "--streaming", args.streaming,
           "--steps", str(args.steps), "--warmup", str(args.warmup),
           "--repeats", str(args.repeats), "--out", str(out_path)]
    if args.seed_gradient:
        cmd.append("--seed-gradient")
    proc = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=args.arm_timeout)
    if proc.returncode != 0:
        raise SystemExit(f"arm {env_value!r} failed ({proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return json.loads(Path(out_path).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="2d", choices=["2d"])
    ap.add_argument("--arch", default="cuda")
    ap.add_argument("--nx", type=int, default=1024)
    ap.add_argument("--ny", type=int, default=512)
    ap.add_argument("--streaming", default="ab")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed-gradient", action="store_true")
    ap.add_argument("--arm-timeout", type=int, default=1800)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="pp_ab_", dir=str(REPO / "_tmp")))
    arms = {}
    for label, value in (("fused", None), ("pingpong", "1")):
        data = run_arm(value, args, tmp / f"{label}.json")
        arms[label] = {
            "mlups_median": data["mlups_median"],
            "thermal": data.get("thermal", {}).get("verdict"),
        }
    base = arms["fused"]["mlups_median"]
    new = arms["pingpong"]["mlups_median"]
    verdict = "GPU_ONSITE_EVIDENCE" if base > 0 else "NO_TEETH"
    report = {
        "kind": "ab_pingpong_gpu_ab",
        "format": args.format,
        "arch_requested": args.arch,
        "grid": [args.nx, args.ny],
        "streaming": args.streaming,
        "steps": args.steps,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "arms": {k: {"mlups_median": v["mlups_median"], "thermal": v["thermal"]} for k, v in arms.items()},
        "speedup": new / base if base else None,
        "verdict": verdict,
        "note": ("fused = shipped default (macro sum + write-back in one kernel); "
                 "pingpong = LBM_AB_PINGPONG=1 (alternating buffers, write-back kernel skipped). "
                 "Both arms keep identical macro codegen, so their arithmetic is comparable."),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("grid", "arms", "speedup", "verdict")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
