"""Tree-to-tree field-hash A/B across the develop merge (2026-12-07).

Role:
    Prove that merging origin/develop (the AMR additions + runner refactors +
    the GPU-optimization commits) into our local tree did NOT change any
    solver field.  The before arm is the pre-merge tree (merge-base =
    ``0809686eb``); the after arm is the current HEAD.  Six deterministic CPU
    cases cover 2D / 3D / ax and two streaming modes via the shared
    ``parity_mirror_probe.py``.  A divergence would mean the merge shifted
    shipped numerics and must be investigated before push (R65/R69/R72).

Callers:
    tests/misc/test_merge_numeric_bitwise_ab.py
    docs/devlog/2026-12/2026-12-07.md (merge verification anchor)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "parity_mirror_probe.py"
OUT = (REPO / "tests" / "docs" / "experiments" /
       "merge_numeric_bitwise_ab_2026-12-07.json")
SCRATCH = REPO / "_tmp" / "merge_numeric_ab"
BEFORE_REF = "0809686eb"          # merge-base = local HEAD before fast-forward
AFTER_REF = "605261ebd"           # merged develop tip
CASES = ("2d-aa", "2d-slbm", "3d-aa", "ax-ab", "ax-aa", "ax-slbm")


def extract_src(ref: str, dest: Path) -> Path:
    """git archive <ref> src -> dest/src (self-contained, no worktree)."""
    if (dest / "src" / "LBM" / "__init__.py").exists():
        return dest / "src"
    dest.mkdir(parents=True, exist_ok=True)
    tar = subprocess.Popen(
        ["git", "archive", ref, "src"], cwd=REPO, stdout=subprocess.PIPE)
    with tarfile.open(fileobj=tar.stdout, mode="r|") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:  # Python < 3.12 has no filter kwarg
            tf.extractall(dest)
    tar.wait()
    if tar.returncode != 0:
        raise RuntimeError(f"git archive {ref} failed")
    return dest / "src"


def run_probe(src: Path, case: str) -> str:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src)
    env["TI_CPU_MULTI_THREAD"] = "0"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    proc = subprocess.run(
        [sys.executable, str(PROBE), case], env=env, capture_output=True,
        text=True, encoding="utf-8", cwd=str(REPO),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"probe {case} src={src} failed:\n{proc.stdout}\n{proc.stderr}")
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == case:
            return parts[1]
    raise RuntimeError(f"probe {case} emitted no hash: {proc.stdout}")


def build_report(before: dict, after: dict) -> dict:
    """Pure verdict builder: refuse an empty/partial A/B or any hash mismatch."""
    verdict = "BITWISE_IDENTICAL"
    per_case = {}
    if set(before) != set(CASES) or set(after) != set(CASES):
        verdict = "NO"
    for case in CASES:
        b, a = before.get(case), after.get(case)
        ok = bool(b) and bool(a) and b == a
        per_case[case] = {"before": b, "after": a, "bitwise_equal": ok}
        if not ok:
            verdict = "NO"
    return {
        "kind": "merge_numeric_bitwise_ab",
        "date": "2026-12-07",
        "before_ref": BEFORE_REF,
        "after_ref": AFTER_REF,
        "cases": list(CASES),
        "per_case": per_case,
        "verdict": verdict,
        "note": ("Before tree via git archive of the merge-base; after tree = "
                 "current HEAD.  Six CPU cases (2D/3D/ax, two streaming modes) "
                 "via parity_mirror_probe.py.  src/LBM diff across the merge "
                 "is 7 NEW AMR files only (no existing solver kernel touched), "
                 "so shipped numerics must stay bit-identical.  R65/R69/R72."),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    bsrc = extract_src(BEFORE_REF, SCRATCH / f"src_{BEFORE_REF}")
    before, after = {}, {}
    for case in CASES:
        before[case] = run_probe(bsrc, case)
        after[case] = run_probe(REPO / "src", case)
    report = build_report(before, after)
    Path(args.out).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"verdict={report['verdict']} -> {args.out}")
    return 0 if report["verdict"] == "BITWISE_IDENTICAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
