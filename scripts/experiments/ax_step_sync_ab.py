"""GPU A/B: ax `_step_ab` with its per-step `ti.sync()` calls (before) vs without (after).

`ti.sync()` only orders work; it cannot change arithmetic. On a GPU stream the kernels are
already ordered, so every sync that is not followed by a host read of device state is pure
stall. This script strips the sync lines inside `_step_ab` for the "before" arm (the current
code) and leaves the real file untouched for the "after" arm, measuring both with the step
probe. Files are restored byte-for-byte and verified by SHA-256.

Usage (GPU free):
  python scripts/experiments/ax_step_sync_ab.py --nx 512 --ny 128 --steps 200 --warmup 50 \
      --out tests/docs/experiments/gpu_onsite_ax_512x128_step_sync_ab_2026-12-05.json
"""

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
EVO = REPO / "src" / "LBM" / "LBM_ax" / "_evolution.py"
SYNC_RE = re.compile(r"^\s*ti\.sync\(\).*$")


def strip_syncs_in_step_ab(text: str) -> tuple[str, int]:
    lines = text.splitlines(keepends=True)
    start = next(i for i, ln in enumerate(lines) if ln.startswith("    def _step_ab(self):"))
    end = next(i for i, ln in enumerate(lines) if i > start and ln.startswith("    def solid_fv_step("))
    removed = 0
    out = []
    for i, ln in enumerate(lines):
        if start < i < end and SYNC_RE.match(ln):
            removed += 1
            indent = len(ln) - len(ln.lstrip())
            nxt = next((n for n in lines[i + 1:end] if n.strip()), "")
            if nxt and (len(nxt) - len(nxt.lstrip())) <= indent:
                out.append(" " * indent + "pass\n")  # keep a non-empty block body
            continue
        out.append(ln)
    return "".join(out), removed


def run_probe(args, out: pathlib.Path) -> dict:
    cmd = [
        sys.executable, str(REPO / "scripts" / "bench" / "lbm_step_perf_probe.py"),
        "--format", "ax", "--arch", "cuda",
        "--nx", str(args.nx), "--ny", str(args.ny), "--streaming", "ab", "--seed-gradient",
        "--steps", str(args.steps), "--warmup", str(args.warmup), "--repeats", str(args.repeats),
        "--out", str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit(f"probe failed ({proc.returncode}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=512)
    ap.add_argument("--ny", type=int, default=128)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    before_json = out.with_name(out.stem + "_arm_before.json")
    after_json = out.with_name(out.stem + "_arm_after.json")
    original = EVO.read_text(encoding="utf-8")
    digest = hashlib.sha256(original.encode("utf-8")).hexdigest()
    cells = args.nx * args.ny

    mutated, removed = strip_syncs_in_step_ab(original)
    if removed == 0:
        raise SystemExit("mutation found no sync lines — the script would measure nothing")

    print(f"[ab] before: {removed} syncs inside _step_ab (current code)", flush=True)
    EVO.write_text(original, encoding="utf-8", newline="\n")
    before = run_probe(args, before_json)

    print("[ab] after: syncs stripped", flush=True)
    EVO.write_text(mutated, encoding="utf-8", newline="\n")
    try:
        after = run_probe(args, after_json)
    finally:
        EVO.write_text(original, encoding="utf-8", newline="\n")
    if hashlib.sha256(EVO.read_bytes()).hexdigest() != digest:
        raise SystemExit("restore FAILED")

    verdict = {
        "kind": "ax_step_sync_ab",
        "file": "src/LBM/LBM_ax/_evolution.py",
        "syncs_removed": removed,
        "grid": [args.nx, args.ny], "cells": cells,
        "steps": args.steps, "warmup": args.warmup, "repeats": args.repeats,
        "arms": {
            "before_with_syncs": {"mlups_median": float(before["mlups_median"]),
                                  "ms_per_step": cells / (float(before["mlups_median"]) * 1e3),
                                  "thermal": before.get("thermal", {}).get("verdict")},
            "after_no_syncs": {"mlups_median": float(after["mlups_median"]),
                               "ms_per_step": cells / (float(after["mlups_median"]) * 1e3),
                               "thermal": after.get("thermal", {}).get("verdict")},
        },
    }
    verdict["speedup_x"] = verdict["arms"]["after_no_syncs"]["mlups_median"] / \
        verdict["arms"]["before_with_syncs"]["mlups_median"]
    verdict["verdict"] = "GPU_ONSITE_EVIDENCE"
    out.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    before_json.unlink(missing_ok=True)
    after_json.unlink(missing_ok=True)
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
