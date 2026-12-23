"""A/B the default-on ax swap-fold against the legacy (=0) path on a real GPU.

Role:
    Runs the step-perf probe twice on the SAME tree -- once with
    ``LBM_AX_SWAP_FOLD=0`` (baseline: ab_macro_from_G + standalone swap flow
    copy) and once with it ``=1`` (folded into ab_macro_from_G, swap flow copy
    gone) -- and writes the speedup as evidence. No worktree is needed: the
    difference is an import-time env flag, not a source-tree delta.

    Both arms set the flag explicitly: the fold is DEFAULT ON now, so an unset
    var would make both arms folded and collapse the comparison. The "0" arm
    is the documented opt-out back to the pre-change two-kernel path (R85).

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (ax swap-fold section)

Gating (same discipline as merge_gpu_ab.py, R59/R92):
    Each arm waits for a sustained idle GPU, watchdogs foreign CUDA PIDs during
    the arm, and rechecks idle afterwards. A contended/WARN arm never counts.
    The probe's ax fixture is pure flow (isThermal/isChemical False), which is
    exactly where the fold's ``not AX_SWAP_FOLD or thermal or chemistry`` guard
    is live -- so the two arms exercise a real code difference (R64).
"""
import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys

# Works both as `python scripts/experiments/ax_swap_fold_gpu_ab.py` (sys.path[0]
# = scripts/experiments) and as `from scripts.experiments import ...` via pytest
# (repo root already present). Ensure the repo root is importable in both.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.experiments.merge_gpu_ab import (  # noqa: E402
    PROBE_REL,
    PY,
    REPO,
    GpuWatch,
    arm_is_live,
    post_arm_idle,
    wait_idle,
)


def run_arm(fold_on, args, out_path):
    """Run one probe arm with the fold env flag on/off; return (data, foreign, pid).

    The pid is returned so the caller can run the teardown-tolerant
    ``post_arm_idle`` check: this env uses a uv-shim python whose CUDA child
    outlives ``communicate()`` for a moment, and a single plain ``gpu_idle``
    check would latch that transient row as contention (same bug as the one
    fixed in merge_gpu_ab.py).
    """
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    # Both arms set the flag explicitly: default is now ON, so leaving it unset
    # would fold both arms and collapse the A/B (R85).
    env["LBM_AX_SWAP_FOLD"] = "1" if fold_on else "0"
    cmd = [str(PY), str(REPO / PROBE_REL),
           "--format", "ax", "--arch", args.arch,
           "--nx", str(args.nx), "--ny", str(args.ny),
           "--streaming", args.streaming,
           "--steps", str(args.steps), "--warmup", str(args.warmup),
           "--repeats", str(args.repeats), "--out", str(out_path)]
    if args.seed_gradient:
        cmd.append("--seed-gradient")
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace")
    with GpuWatch(own_pid=proc.pid, poll=args.watch_poll) as watch:
        out, err = proc.communicate(timeout=args.arm_timeout)
    if proc.returncode != 0:
        raise SystemExit(f"probe failed ({proc.returncode}, fold_on={fold_on}):\n{out[-2000:]}\n{err[-2000:]}")
    data = json.loads(pathlib.Path(out_path).read_text(encoding="utf-8"))
    return data, sorted(watch.foreign_pids), proc.pid


def build_report(arms, args, after_ref):
    """Pure function: turn the two arm dicts into a verdict-bearing report."""
    base = arms["shipped"]["mlups_median"]
    new = arms["folded"]["mlups_median"]
    valid = (bool(base and new)
             and arms["shipped"]["thermal"] == "PASS"
             and arms["folded"]["thermal"] == "PASS"
             and arms["shipped"]["post_arm_idle"]
             and arms["folded"]["post_arm_idle"]
             and not arms["shipped"]["foreign_pids_during_arm"]
             and not arms["folded"]["foreign_pids_during_arm"]
             and arm_is_live(arms["shipped"], args.seed_gradient)
             and arm_is_live(arms["folded"], args.seed_gradient))
    return {
        "kind": "ax_swap_fold_gpu_ab",
        "after_ref": after_ref,
        "format": "ax", "arch": args.arch,
        "grid": [args.nx, args.ny],
        "streaming": args.streaming,
        "steps": args.steps, "warmup": args.warmup, "repeats": args.repeats,
        "arms": arms,
        "speedup": new / base if base else None,
        "verdict": "GPU_ONSITE_EVIDENCE" if valid else "CONTENDED_OR_INVALID",
        "note": ("baseline = LBM_AX_SWAP_FOLD=0 (swap copies G_buffer->G_comp); "
                 "folded = LBM_AX_SWAP_FOLD=1 (copy folded into ab_macro_from_G, swap "
                 "flow copy skipped; also the new default when unset). Same tree, same "
                 "probe, import-time flag only. "
                 "Pure-flow ax fixture so the fold guard is live. Contention/WARN/"
                 "foreign PID / non-finite or rest field (peak_u == 0 under "
                 "--seed-gradient) invalidate the arm (R70)."),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cuda")
    ap.add_argument("--nx", type=int, default=512)
    ap.add_argument("--ny", type=int, default=128)
    ap.add_argument("--streaming", default="ab", choices=["ab", "aa", "slbm"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed-gradient", action="store_true")
    ap.add_argument("--idle-wait", type=int, default=420)
    ap.add_argument("--poll", type=int, default=5)
    ap.add_argument("--settle-seconds", type=float, default=0.0)
    ap.add_argument("--watch-poll", type=float, default=2.0)
    ap.add_argument("--arm-timeout", type=int, default=1800)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tmpdir = REPO / "_tmp" / "ax_fold_ab"
    tmpdir.mkdir(exist_ok=True)
    arms = {}
    for label, fold_on in (("shipped", False), ("folded", True)):
        wait_idle(args.idle_wait, args.poll, settle=args.settle_seconds)
        data, foreign, probe_pid = run_arm(fold_on, args, tmpdir / f"{label}.json")
        still_idle = post_arm_idle(probe_pid)
        ms = [m["ms_per_step"] for m in data.get("measurements", []) if "ms_per_step" in m]
        arms[label] = {
            "mlups_median": data.get("mlups_median"),
            "ms_per_step_median": (round(statistics.median(ms), 4)
                                   if ms else data.get("ms_per_step_median")),
            "thermal": (data.get("thermal") or {}).get("verdict"),
            "arch": data.get("arch_resolved"),
            "post_arm_idle": still_idle,
            "foreign_pids_during_arm": foreign,
            "liveness": data.get("liveness"),
        }
    after_ref = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                               cwd=str(REPO), capture_output=True, text=True,
                               encoding="utf-8").stdout.strip()
    report = build_report(arms, args, after_ref)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("grid", "arms", "speedup", "verdict")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
