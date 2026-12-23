"""Wall-clock GPU A/B for the ax ``ab_step_fluid`` two-loop -> one-loop merge.

Role:
    Decisive speedup evidence for the loop-merge candidate. ``before`` is a
    verbatim ``git archive HEAD src``; ``after`` is the same tree with ONLY the
    halfway outer-wall struct-for folded into the main loop behind ``if i==iw``
    (the exact transform proved CPU-bitwise-safe in ax_loopmerge_bitwise_ab.py
    and solid-wall-safe in ax_loopmerge_solid_wall_ab.py). Both arms force
    ``LBM_AX_SWAP_FOLD=0`` so the swap-fold flag cannot confound the reading.

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (ax launch section)
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import merge_gpu_ab as harness  # noqa: E402,N812  (idle gate / GpuWatch / run_arm / verdict)


def extract_src(ref, dest):
    dest.mkdir(parents=True, exist_ok=True)
    data = subprocess.check_output(["git", "-C", str(REPO), "archive", ref, "src"])
    with tarfile.open(fileobj=__import__("io").BytesIO(data)) as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)


def transform_after(src_root):
    """Re-indent ab_step_fluid's wall block under `if i == iw` (verbatim body)."""
    p = src_root / "src" / "LBM" / "LBM_ax" / "_flow.py"
    lines = p.read_text(encoding="utf-8").split("\n")
    start = next(i for i, l in enumerate(lines) if l.strip() == "def ab_step_fluid(self):")
    main_for = next(i for i in range(start, len(lines)) if lines[i] == "        for i, j in self.LBM.rho:")
    wall_for = next(i for i in range(main_for, len(lines)) if lines[i] == "        for j in range(self.LBM.nz):")
    end = next(i for i in range(wall_for, len(lines)) if lines[i].strip() == "@ti.kernel")
    iw_line = next(i for i in range(wall_for - 10, wall_for) if lines[i] == "        iw = self.LBM.nr - 1")
    head = lines[start:main_for + 1]
    main_body = lines[main_for + 1:iw_line]
    wall_block = lines[iw_line:end]
    merged = []
    for l in wall_block:
        if l == "        for j in range(self.LBM.nz):":
            merged.append("            if i == iw:")
        elif l == "":
            merged.append(l)
        elif l.startswith("        "):
            merged.append("    " + l)
        else:
            merged.append(l)
    new = head + main_body + merged
    p.write_text("\n".join(lines[:start] + new + lines[end:]), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="HEAD", help="git ref for the verbatim before tree")
    ap.add_argument("--format", default="ax")
    ap.add_argument("--arch", default="cuda")
    ap.add_argument("--nx", type=int, default=512)
    ap.add_argument("--ny", type=int, default=128)
    ap.add_argument("--nz", type=int, default=0)
    ap.add_argument("--bc", default="periodic")
    ap.add_argument("--streaming", default="ab")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed-gradient", action="store_true", default=True)
    ap.add_argument("--idle-wait", type=int, default=420)
    ap.add_argument("--poll", type=int, default=5)
    ap.add_argument("--settle-seconds", type=float, default=0.0)
    ap.add_argument("--watch-poll", type=float, default=2.0)
    ap.add_argument("--arm-timeout", type=int, default=1800)
    ap.add_argument("--out", required=True)
    ap.add_argument("--control", action="store_true",
                    help="skip the loop-merge transform so both arms are identical "
                         "(noise-floor control: speedup should be ~1.0)")
    args = ap.parse_args()

    # Isolate the loop-merge from the swap-fold flag for both arms.
    os.environ["LBM_AX_SWAP_FOLD"] = "0"
    after_ref = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                               cwd=str(REPO), capture_output=True, text=True,
                               encoding="utf-8").stdout.strip()

    with tempfile.TemporaryDirectory(prefix="lm_gpu_ab_") as td:
        before = pathlib.Path(td) / "before"
        after = pathlib.Path(td) / "after"
        extract_src(args.before, before)
        extract_src(args.before, after)
        if not args.control:
            transform_after(after)
        # Probe --out must live under REPO: the probe calls os.path.relpath(out,
        # REPO) at the end, which raises if the two are on different drives.
        tmpout = REPO / "_tmp" / "loopmerge_ab"
        tmpout.mkdir(parents=True, exist_ok=True)

        arms = {}
        for label, root in (("before", before), ("after", after)):
            harness.wait_idle(args.idle_wait, args.poll, settle=args.settle_seconds)
            data, foreign, probe_pid, foreign_cmds = harness.run_arm(
                root, args, tmpout / f"{label}.json")
            import statistics
            ms = [m["ms_per_step"] for m in data.get("measurements", [])
                  if "ms_per_step" in m]
            arms[label] = {
                "mlups_median": data.get("mlups_median"),
                "ms_per_step_median": (round(statistics.median(ms), 4)
                                       if ms else data.get("ms_per_step_median")),
                "thermal": (data.get("thermal") or {}).get("verdict"),
                "arch": data.get("arch_resolved"),
                "post_arm_idle": harness.post_arm_idle(probe_pid),
                "foreign_pids_during_arm": foreign,
                "foreign_cmdlines_during_arm": foreign_cmds,
                "liveness": data.get("liveness"),
            }

        report = harness.build_report(arms, args, after_ref)
        report["kind"] = "ax_loopmerge_gpu_ab"
        report["swap_fold_flag"] = "0"
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: report[k] for k in
                          ("grid", "streaming", "arms", "speedup", "verdict")}, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
