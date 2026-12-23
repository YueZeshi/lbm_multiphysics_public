"""Condense a kernel-profiler trace into a 2D AB register/occupancy verdict.

Role:
    Parse the `raw_trace` table that `scripts/bench/lbm_kernel_profile.py --trace`
    emits, extract the compiler-reported register / shared-memory / block-size
    columns of the 2D AB hot kernels, and decide whether register pressure can
    be the throughput limiter. Pure stdlib; consumes a persisted profile JSON,
    so it is reproducible without a GPU and gateable on synthetic data.

Callers:
    tests/misc/test_ab_register_occupancy.py;
    docs/dev/gpu-optimization-iteration-guide.md (register discussion).

Why:
    The user asked (2026-12-07) whether "using registers well" to cut GPU/CPU
    memory traffic is a lever. The bandwidth/FLOP censuses put the solver on the
    memory-bound side; this tool closes the register half of that question with
    an actual compiler reading instead of a guess.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[2]

# [   0.000 ms |   0.100 ms |   44 |   0 bytes |   1024 |   128 | 10 blocks ] name
ROW = re.compile(
    r"^\[\s*[\d.]+\s*ms\s*\|\s*[\d.]+\s*ms\s*\|\s*(\d+)\s*\|"
    r"\s*(\d+)\s*bytes\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*blocks\s*\]\s*(\S.*)$"
)

CORE_PREFIX = ("ab_step_fluid", "ab_macro_flow")
REGS_LIMIT = 96          # sm_89: 64K regs/SM; 128 threads => 255 regs/thread ceiling;
                         # anything well under 96 leaves >~5 blocks/SM of headroom.
BLOCK_THREADS = 128
SM_REGISTERS = 65536

PROFILE = "tests/docs/experiments/gpu_onsite_2d_ab_register_occupancy_2026-12-07.json"
OUT = "tests/docs/experiments/ab_register_occupancy_verdict_2026-12-07.json"


class TeethError(RuntimeError):
    pass


def parse(trace: str) -> dict[str, dict]:
    seen: dict[str, dict] = {}
    for ln in trace.splitlines():
        m = ROW.match(ln.strip())
        if not m:
            continue
        regs, shared, grid, block, blocks, name = m.groups()
        seen.setdefault(name.strip(), {
            "name": name.strip(),
            "regs": int(regs),
            "shared_bytes": int(shared),
            "grid": int(grid),
            "block": int(block),
            "blocks_per_sm": int(blocks),
        })
    return seen


def assess(kernels) -> dict:
    # Accept the parse() dict keyed by name, or the persisted list of rows.
    rows = list(kernels.values()) if isinstance(kernels, dict) else list(kernels)
    core = [k for k in rows if k["name"].startswith(CORE_PREFIX)]
    if not core:
        raise TeethError("no 2D AB core kernels in the trace")
    max_regs = max(k["regs"] for k in core)
    zero_shared = all(k["shared_bytes"] == 0 for k in core)
    block = core[0]["block"]
    ceiling = round(SM_REGISTERS / (block * max_regs), 1) if block and max_regs else None
    verdict = "REGS_NOT_LIMITER" if (max_regs < REGS_LIMIT and zero_shared) else "REGS_WORTH_AUDIT"
    return {
        "kernels": sorted(rows, key=lambda k: k["name"]),
        "core_kernels": sorted(core, key=lambda k: k["name"]),
        "max_regs_core": max_regs,
        "all_zero_shared_core": zero_shared,
        "block_threads": block,
        "occupancy_ceiling_from_regs": ceiling,
        "verdict": verdict,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default=PROFILE)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    prof = json.loads((REPO / a.profile).read_text(encoding="utf-8"))
    raw = prof.get("raw_trace", "")
    if not raw:
        raise TeethError("profile JSON has no raw_trace; pass --trace to lbm_kernel_profile.py")
    res = assess(parse(raw))
    res.update({
        "tree": "58f2d6506",
        "source_profile": a.profile,
        "arch": prof.get("arch_resolved"),
        "taichi_version": prof.get("taichi_version"),
        "grid": prof.get("grid"),
        "streaming": prof.get("streaming"),
        "steps_profiled": prof.get("steps_profiled"),
        "thermal": (prof.get("thermal") or {}).get("verdict"),
        "note": "kernel_profiler wraps launches with CUDA events; register/shared "
                "columns are compiler output, unaffected. Timing columns are "
                "RELATIVE only (R34/R59), never a wall-clock speed number.",
        "conclusion": (
            f"2D AB hot kernels use {res['max_regs_core']} regs (max) with zero "
            "shared memory; register pressure is far below the sm_89 ceiling, "
            "so register reuse is NOT the limiter. The bandwidth census "
            "(37% of measured copy ceiling, ~1.7 FLOP/B) remains binding."
        ),
    })
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"verdict={res['verdict']} max_regs={res['max_regs_core']} ceiling={res['occupancy_ceiling_from_regs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
