"""Fire the two pending GPU speedups after the queued NEE A/B finishes.

Role:
    Wait for the queued NEE A/B evidence JSON (the barrier) AND for its shared
    worktree to be released, then run the SLBM-fold and ax-fold A/B harnesses
    one at a time through their existing gated entry points. Never overlaps
    with the NEE job: it creates no GPU context while waiting (pure file/git
    polling), and each arm's own idle/settle/GpuWatch gates still apply.

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (GPU on-site section)

Why a barrier:
    merge_gpu_ab.py owns a FIXED worktree path (_tmp/wt-merge-before). The NEE
    job writes its JSON before releasing that worktree in `finally`, so the
    barrier is (JSON exists AND worktree not registered). Starting earlier
    would clobber the NEE job's before-tree mid-measurement.
"""
import argparse
import json
import pathlib
import subprocess
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
PY = REPO / ".venv" / "Scripts" / "python.exe"
BARRIER = REPO / "tests/docs/experiments/launch_merge_nee_sync_gpu_ab_2d_1024x512_v3_2026-12-06.json"
WORKTREE = REPO / "_tmp" / "wt-merge-before"

SLBM_BEFORE = "364e47dd7"  # dd9d87b85^ -- the SLBM u-sync fold
SLBM_OUT = "tests/docs/experiments/merge_gpu_ab_slbm_fold_gpu_2026-12-06.json"
AX_OUT = "tests/docs/experiments/ax_swap_fold_gpu_ab_2d_512x128_2026-12-06.json"


def worktree_registered():
    r = subprocess.run(["git", "worktree", "list"], cwd=str(REPO),
                       capture_output=True, text=True, encoding="utf-8")
    return "wt-merge-before" in (r.stdout or "")


def barrier_ready():
    return BARRIER.exists() and not worktree_registered()


def slbm_cmd(args):
    return [str(PY), str(REPO / "scripts/experiments/merge_gpu_ab.py"),
            "--before", SLBM_BEFORE, "--format", "2d", "--arch", "cuda",
            "--nx", str(args.nx), "--ny", str(args.ny),
            "--streaming", "slbm", "--bc", "periodic",
            "--steps", str(args.steps), "--warmup", str(args.warmup),
            "--repeats", str(args.repeats), "--seed-gradient",
            "--idle-wait", str(args.idle_wait), "--poll", "10",
            "--settle-seconds", "60", "--watch-poll", "2",
            "--out", str(REPO / SLBM_OUT)]


def ax_cmd(args):
    return [str(PY), str(REPO / "scripts/experiments/ax_swap_fold_gpu_ab.py"),
            "--arch", "cuda", "--nx", "512", "--ny", "128", "--streaming", "ab",
            "--steps", str(args.steps), "--warmup", str(args.warmup),
            "--repeats", str(args.repeats), "--seed-gradient",
            "--idle-wait", str(args.idle_wait), "--poll", "10",
            "--settle-seconds", "60", "--watch-poll", "2",
            "--out", str(REPO / AX_OUT)]


def run_one(cmd, label):
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    tail = (r.stdout + r.stderr)[-1500:]
    return {"label": label, "argv": cmd, "exit_code": r.returncode, "tail": tail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=1024)
    ap.add_argument("--ny", type=int, default=512)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--idle-wait", type=int, default=72000)
    ap.add_argument("--barrier-poll", type=int, default=60,
                    help="seconds between barrier checks (no GPU context)")
    ap.add_argument("--barrier-timeout", type=int, default=22 * 3600)
    ap.add_argument("--out", default="tests/docs/experiments/pending_gpu_abs_chain_2026-12-06.json")
    args = ap.parse_args()

    t0 = time.time()
    while not barrier_ready():
        if time.time() - t0 > args.barrier_timeout:
            raise SystemExit("barrier not ready within timeout; NEE job did not finish")
        time.sleep(args.barrier_poll)

    results = [run_one(slbm_cmd(args), "slbm_fold"),
               run_one(ax_cmd(args), "ax_swap_fold")]
    report = {
        "kind": "pending_gpu_abs_chain",
        "barrier": str(BARRIER.relative_to(REPO)),
        "slbm_before": SLBM_BEFORE,
        "results": results,
        "note": ("sequenced after the NEE A/B JSON and worktree release; "
                 "each arm carries its own thermal/idle/GpuWatch/liveness gates"),
    }
    pathlib.Path(REPO / args.out).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"results": [(r["label"], r["exit_code"]) for r in results]}, indent=2))


if __name__ == "__main__":
    main()
