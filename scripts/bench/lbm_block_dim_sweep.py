"""Role: optional on-site GPU sweep driver for the LBM `block_dim` knob (2D/3D/ax).
Callers: human operators on a machine with a real GPU (run manually; CI never calls this).

Runs `scripts/bench/lbm_step_perf_probe.py` once per requested `LBM_GPU_BLOCK_DIM`
in independent subprocess arms (the knob is read at import time), then writes one
combined JSON with raw MLUPS medians and hardware/thermal provenance.

It never invents GPU numbers: if the resolved backend is not CUDA/GPU, the verdict
is CPU_ONLY_NOT_GPU_EVIDENCE and the report says so explicitly (CONTRIBUTING.md R59).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "scripts" / "bench" / "lbm_step_perf_probe.py"
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
}


def parse_dims(raw: str) -> list[int]:
    dims = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f"block dim must be an integer: {token!r}") from error
        if value < 0 or value > 1024:
            raise argparse.ArgumentTypeError(f"block dim out of range 0..1024: {value}")
        dims.append(value)
    if not dims:
        raise argparse.ArgumentTypeError("no block dims given")
    return dims


def run_arm(dim: int, args: argparse.Namespace, scratch: Path) -> dict:
    out = scratch / f"probe_{dim}.json"
    env = os.environ.copy()
    env.update(THREAD_ENV)
    env["LBM_GPU_BLOCK_DIM"] = str(dim)
    env["LBM_STEP_SYNC_INTERVAL"] = str(args.sync_interval)
    command = [
        sys.executable,
        "-X",
        "utf8",
        str(PROBE),
        "--format",
        args.format,
        "--arch",
        args.arch,
        "--nx",
        str(args.nx),
        "--ny",
        str(args.ny),
        "--nz",
        str(args.nz),
        "--streaming",
        args.streaming,
        "--steps",
        str(args.steps),
        "--warmup",
        str(args.warmup),
        "--repeats",
        str(args.repeats),
        *(["--seed-gradient"] if args.seed_gradient else []),
        "--out",
        str(out),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=args.arm_timeout,
        check=False,
    )
    result: dict = {
        "block_dim": dim,
        "exit_code": completed.returncode,
        "stdout": completed.stdout.strip()[-2000:],
        "stderr": completed.stderr.strip()[-2000:],
    }
    if out.exists():
        result["probe"] = json.loads(out.read_text(encoding="utf-8"))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", default="2d", choices=["2d", "3d", "ax"])
    parser.add_argument("--arch", default="cuda", help="taichi backend passed to the probe")
    parser.add_argument("--nx", type=int, default=256)
    parser.add_argument("--ny", type=int, default=64)
    parser.add_argument("--nz", type=int, default=64, help="3D only; ignored by 2D/ax")
    parser.add_argument("--seed-gradient", action="store_true", help="seed nonzero velocity before timing")
    parser.add_argument("--streaming", default="ab", choices=["ab", "aa", "et", "slbm"])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--block-dims", type=parse_dims, default=parse_dims("0,32,64,128,256"))
    parser.add_argument(
        "--sync-interval",
        type=int,
        default=1,
        help="LBM_STEP_SYNC_INTERVAL (1=historical per-step sync; 0=none)",
    )
    parser.add_argument("--arm-timeout", type=int, default=1800, help="seconds per arm")
    parser.add_argument("--out", required=True, help="combined JSON destination")
    args = parser.parse_args()
    if not 0 <= args.sync_interval <= 100000:
        parser.error("--sync-interval must be in 0..100000")

    scratch = ROOT / "_tmp" / "block_dim_sweep"
    scratch.mkdir(parents=True, exist_ok=True)
    arms = []
    for dim in args.block_dims:
        arms.append(run_arm(dim, args, scratch))

    successful = [
        arm
        for arm in arms
        if arm.get("exit_code") == 0 and "probe" in arm
    ]
    resolved = {str(arm["probe"].get("arch_resolved")) for arm in successful}
    gpu_backends = {"Arch.cuda", "Arch.gpu", "Arch.vulkan"}
    is_gpu_evidence = bool(resolved & gpu_backends)
    verdict = "GPU_ONSITE_EVIDENCE" if is_gpu_evidence and successful else "CPU_ONLY_NOT_GPU_EVIDENCE"

    table = []
    for arm in successful:
        probe = arm["probe"]
        thermal = probe.get("thermal") or {}
        measurements = probe.get("measurements") or []
        ms_values = [row["ms_per_step"] for row in measurements if "ms_per_step" in row]
        table.append(
            {
                "block_dim": arm["block_dim"],
                "mlups_median": probe.get("mlups_median"),
                "mlups_min": probe.get("mlups_min"),
                "mlups_max": probe.get("mlups_max"),
                "ms_per_step_median": round(statistics.median(ms_values), 4) if ms_values else None,
                "thermal_verdict": thermal.get("verdict") if isinstance(thermal, dict) else None,
                "gpu_temp_c": thermal.get("gpu_temp_c") if isinstance(thermal, dict) else None,
                "cpu_temp_c": thermal.get("cpu_temp_c") if isinstance(thermal, dict) else None,
                "arch_resolved": probe.get("arch_resolved"),
            }
        )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "lbm_block_dim_gpu_sweep",
        "format": args.format,
        "arch_requested": args.arch,
        "arch_resolved": sorted(resolved),
        "gpu_available_on_host": is_gpu_evidence,
        "grid": [args.nx, args.ny] if args.format != "3d" else [args.nx, args.ny, args.nz],
        "streaming": args.streaming,
        "seed_gradient": bool(args.seed_gradient),
        "step_sync_interval": args.sync_interval,
        "steps_per_repeat": args.steps,
        "warmup_steps": args.warmup,
        "repeats": args.repeats,
        "arms": arms,
        "table": table,
        "verdict": verdict,
        "note": (
            "Raw medians only; do not compare across machines or extrapolate from CPU. "
            "R92: if thermal verdict is WARN/BLOCK, stop and cool down before another arm."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"verdict={verdict} arms={len(successful)}/{len(arms)} evidence={out}")
    for row in table:
        print(
            f"  block_dim={row['block_dim']} MLUPS={row['mlups_median']} "
            f"thermal={row['thermal_verdict']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
