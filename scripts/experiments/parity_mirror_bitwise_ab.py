"""Tree-to-tree bitwise A/B for the default-ON parity/even-step host mirrors.

Role:
    Prove that moving the AA/ET step parity (5c5678bdc, 2D+3D) and the ax
    clock/phase/counter gates (ef7965ebd) from per-step device read-modify-write
    to a Python host mirror did not change any field.  These are default-ON:
    a divergence would silently shift every run.  Uses self-contained
    ``git archive <ref> src`` before trees (R69), no persistent worktree.

Callers:
    tests/misc/test_parity_mirror_bitwise_ab.py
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
OUT = REPO / "tests" / "docs" / "experiments" / "parity_mirror_bitwise_ab_2026-12-06.json"
SCRATCH = REPO / "_tmp" / "parity_mirror_ab"
# 2D/3D parity mirror parent; ax mirror parent is 5c5678bdc (the mirror itself).
CASES = {
    "2d-aa": "63f9f814b", "2d-slbm": "63f9f814b", "3d-aa": "63f9f814b",
    "ax-ab": "5c5678bdc", "ax-aa": "5c5678bdc", "ax-slbm": "5c5678bdc",
}
# Devlog-recorded hashes from the original pre/post tree A/B (2026-12-05).
RECORDED = {
    "2d-aa": "63d418907c2a5a2c4332fcd62d72a2bfb77a702d8e6b50b17da3c0172751d0ad",
    "2d-slbm": "9c22e6cab934d8a152e39c53a71e45dc0738ff67d261a2b72f9a508d82e9990a",
    "3d-aa": "a33b63c04317e547d476750c5db1f0193cda32c68285995765609c5388e9fc76",
    "ax-ab": "6c3d0f0ca7305410", "ax-aa": "326f04e573a1470a",
    "ax-slbm": "20e554d8a9f7e88b",
}


def extract_src(ref: str, dest: Path) -> Path:
    """git archive <ref> src -> dest/src. Returns the src dir."""
    if (dest / "src" / "LBM" / "__init__.py").exists():
        return dest / "src"
    dest.mkdir(parents=True, exist_ok=True)
    tar = subprocess.Popen(
        ["git", "archive", ref, "src"], cwd=REPO, stdout=subprocess.PIPE)
    with tarfile.open(fileobj=tar.stdout, mode="r|") as tf:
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
        raise RuntimeError(f"probe {case} src={src} failed:\n{proc.stdout}\n{proc.stderr}")
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == case:
            return parts[1]
    raise RuntimeError(f"probe {case} emitted no hash: {proc.stdout}")


def build_report(before: dict, after: dict, recorded: dict) -> dict:
    """Pure verdict builder: refuses empty/partial A/B or a hash mismatch."""
    cases = set(CASES)
    verdict = "BITWISE_IDENTICAL"
    per_case = {}
    if set(before) != cases or set(after) != cases or set(recorded) != cases:
        verdict = "NO"
    for case in cases:
        b, a, rec = before.get(case), after.get(case), recorded.get(case)
        # devlog recorded ax hashes as 16-char prefixes; 2D/3D as full SHA.
        ok = bool(b) and bool(a) and b == a and (rec is None or a.startswith(rec))
        per_case[case] = {"before": b, "after": a, "recorded": rec,
                          "bitwise_equal": ok}
        if not ok:
            verdict = "NO"
    return {
        "kind": "parity_mirror_bitwise_ab",
        "date": "2026-12-06",
        "changes": ["5c5678bdc perf(host): 2D/3D AA/ET parity on host mirror",
                    "ef7965ebd perf(ax): clock/phase/counter on host mirror"],
        "before_refs": CASES, "cases": sorted(cases),
        "per_case": per_case, "verdict": verdict,
        "note": ("Before trees via git archive, after tree = current HEAD. "
                 "recorded = hashes from the original 2026-12-05 A/B; current "
                 "tree must reproduce them. CPU, deterministic, default-ON path."),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    before, after = {}, {}
    for case, ref in CASES.items():
        bsrc = extract_src(ref, SCRATCH / f"src_{ref}")
        before[case] = run_probe(bsrc, case)
        after[case] = run_probe(REPO / "src", case)
    report = build_report(before, after, RECORDED)
    Path(args.out).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"verdict={report['verdict']} -> {args.out}")
    return 0 if report["verdict"] == "BITWISE_IDENTICAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
