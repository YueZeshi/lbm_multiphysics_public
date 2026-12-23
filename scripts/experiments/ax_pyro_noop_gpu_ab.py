"""Wall-clock GPU A/B for skipping the pure-flow pyro no-op kernel.

In pure flow (no temperature/chemistry/pyro projection), drho is provably
identically zero, so `pyro_inject_and_reset_scalar_G` (0.015 ms/step, 8% of
kernel time) reads and writes zero and never injects -- a structural no-op that
still launches every step because `_pyro_mass_source_strict=True` by default.

Role:
    Decisive wall-clock evidence for skipping that no-op launch. ``before`` is a
    verbatim ``git archive HEAD src``; ``after`` is the same tree with the single
    constructor default ``_pyro_mass_source_strict = True`` -> False, which
    (temperature=chemistry=False, no pyro projection) statically compiles the
    whole pyro block out of ``_step_ab``. Both arms force ``LBM_AX_SWAP_FOLD=0``
    so the swap-fold flag cannot confound the reading. The transform is a pure
    measurement device; a real implementation would gate it semantically.
    Use ``--control`` (skip the transform) to measure the host noise floor.

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (ax launch section)
"""
import argparse
import io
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
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)


def transform_after(src_root):
    """Flip the single constructor default that enables the pure-flow pyro block."""
    p = src_root / "src" / "LBM" / "LBM_ax" / "_core.py"
    text = p.read_text(encoding="utf-8")
    old = "self._pyro_mass_source_strict = True"
    assert text.count(old) == 1, ("pyro default not unique", text.count(old))
    p.write_text(text.replace(old, "self._pyro_mass_source_strict = False"), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="HEAD")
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
                    help="skip the transform so both arms are identical (noise-floor control)")
    args = ap.parse_args()

    os.environ["LBM_AX_SWAP_FOLD"] = "0"  # isolate from the swap-fold flag
    import statistics

    with tempfile.TemporaryDirectory(prefix="pyro_noop_ab_") as td:
        before = pathlib.Path(td) / "before"
        after = pathlib.Path(td) / "after"
        extract_src(args.before, before)
        extract_src(args.before, after)
        if not args.control:
            transform_after(after)
        # Probe --out must live under REPO (probe calls os.path.relpath(out, REPO)).
        tmpout = REPO / "_tmp" / "pyro_noop_ab"
        tmpout.mkdir(parents=True, exist_ok=True)

        arms = {}
        for label, root in (("before", before), ("after", after)):
            harness.wait_idle(args.idle_wait, args.poll, settle=args.settle_seconds)
            data, foreign, probe_pid, foreign_cmds = harness.run_arm(
                root, args, tmpout / f"{label}.json")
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

        report = harness.build_report(arms, args, args.before)
        report["kind"] = "ax_pyro_noop_wallclock_ab"
        report["swap_fold_flag"] = "0"
        report["control"] = bool(args.control)
        report["note"] = (
            "before=verbatim HEAD; after=single _pyro_mass_source_strict True->False "
            "default (pure-flow pyro block statically compiled out, structurally "
            "bit-identical since drho==0). Both arms LBM_AX_SWAP_FOLD=0. "
            "--control makes both arms identical (host noise floor)."
        )
        pathlib.Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: report[k] for k in
                          ("speedup", "verdict", "control")}, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
