"""Role: backend micro-benchmark for the Park3 ax case (15.9k cells): single-thread CPU vs Taichi multithread CPU vs CUDA.

Callers: run by hand on demand, e.g.

    .venv/Scripts/python.exe scripts/experiments/arch_bench_park6.py --steps 4000

Reads ``configs/park6_ofaligned_2026-10-29/T879_park6.yaml`` and derives
throw-away configs under ``configs/arch_bench_2026-10-30/`` that differ only in
``basic.arch`` and run window. ``--steps`` is converted using the case ``dt``
(``0.0025 s``); otherwise ``--end-time`` selects the physical window. Each
variant runs ``src/cli.py`` in a fresh process. Recorded wall/step includes CLI
startup and initialization, and is not a kernel-only throughput measurement.

The CUDA variants run in separate processes.  The first recorded pass includes
startup and compilation overhead; a later pass may benefit from Taichi's disk
cache, but cache reuse is not assumed by this script.
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "park6_ofaligned_2026-10-29" / "T879_park6.yaml"
CONFIG_DIR = ROOT / "configs" / "arch_bench_2026-10-30"
OUT = ROOT / "tests" / "docs" / "experiments" / "arch_bench_2026-10-30"
RUNS = ROOT / "runs" / "arch_bench_2026-10-30"
SRC = ROOT / "src"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"

# name -> (arch value, extra env for the child process, note)
VARIANTS = [
    ("cpu1", "cpu", {"TI_CPU_MAX_NUM_THREADS": "1", "TI_CPU_MULTI_THREAD": "0"}, "single thread"),
    ("cpuall", "cpu", {"TI_CPU_MAX_NUM_THREADS": "", "TI_CPU_MULTI_THREAD": "1"}, "Taichi multithread enabled"),
    ("cuda", "cuda", {"TI_CPU_MAX_NUM_THREADS": "", "TI_CPU_MULTI_THREAD": "0"}, "GPU, first pass"),
    ("cuda_warm", "cuda", {"TI_CPU_MAX_NUM_THREADS": "", "TI_CPU_MULTI_THREAD": "0"}, "GPU, later pass"),
]

BASE_ENV = {
    "PYTHONPATH": str(SRC),
    "PYTHONIOENCODING": "utf-8",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"expected exactly one occurrence of {old!r}, found {count}")
    return text.replace(old, new)


def build_configs(end_time: float) -> list[tuple[str, Path]]:
    base = BASE.read_text(encoding="utf-8")
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    built = []
    for name, arch, _env, _note in VARIANTS:
        text = replace_once(base, "  arch: cpu\n", f"  arch: {arch}\n")
        text = replace_once(text, "  endTime: 500.0\n", f"  endTime: {end_time}\n")
        text = text.replace(
            "runs/park6_ofaligned_2026-10-29/park6_T879",
            f"runs/arch_bench_2026-10-30/{name}",
        )
        text = replace_once(text, "  interval: 10.0\n", "  interval: 2.0\n")
        path = CONFIG_DIR / f"T879_{name}.yaml"
        path.write_text(text, encoding="utf-8")
        built.append((name, path))
    return built


def run_variant(name: str, config: Path, env_extra: dict[str, str]) -> dict:
    """Call the CLI once; returncode and expected step count determine success."""
    run_dir = RUNS / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    env = dict(os.environ)
    env.update(BASE_ENV)
    for key, value in env_extra.items():
        if value == "":
            env.pop(key, None)
        else:
            env[key] = value
    cmd = [str(PYTHON), "-u", "-X", "utf8", str(SRC / "cli.py"), "-c", str(config)]
    started = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
    wall = time.time() - started
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    steps = 0
    for line in tail.splitlines():
        if line.startswith("__LBM_PROGRESS__"):
            payload = json.loads(line.split("__LBM_PROGRESS__", 1)[1])
            steps = max(steps, int(payload["step"]))
    dt = float(
        next(
            line.split(":", 1)[1].strip()
            for line in config.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("dt:")
        )
    )
    expected_steps = int(round(float(config.read_text(encoding="utf-8").split("  endTime: ", 1)[1].splitlines()[0]) / dt))
    record = {
        "variant": name,
        "arch": next(item[1] for item in VARIANTS if item[0] == name),
        "note": next(item[3] for item in VARIANTS if item[0] == name),
        "returncode": proc.returncode,
        "wall_seconds": wall,
        "steps": steps,
        "expected_steps": expected_steps,
        "ms_per_step": (wall * 1000.0 / steps) if steps else None,
        "log": str(log_path.relative_to(ROOT)),
    }
    if proc.returncode != 0 or steps != expected_steps:
        raise RuntimeError(
            f"benchmark {name} incomplete: rc={proc.returncode}, steps={steps}, "
            f"expected={expected_steps}; see {log_path}"
        )
    print(f"[bench] {name}: rc={proc.returncode} wall={wall:.1f}s steps={steps} "
          f"ms/step={record['ms_per_step']}")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Park3 ax CPU/CUDA backends")
    parser.add_argument("--end-time", type=float, default=10.0, help="physical run window in seconds (default: 10)")
    parser.add_argument("--steps", type=int, help="run window in solver steps (overrides --end-time)")
    parser.add_argument("--only", help="comma-separated variant names")
    args = parser.parse_args(argv)
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.end_time <= 0:
        parser.error("--end-time must be positive")
    end_time = args.steps * 0.0025 if args.steps is not None else args.end_time
    only = [item.strip() for item in args.only.split(",") if item.strip()] if args.only else None
    unknown = set(only or ()) - {item[0] for item in VARIANTS}
    if unknown:
        parser.error(f"unknown --only variant(s): {', '.join(sorted(unknown))}")
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    configs = build_configs(end_time)
    if only is not None:
        configs = [item for item in configs if item[0] in only]
    if not configs:
        parser.error("no benchmark variants selected")
    records = []
    for (name, config) in configs:
        env_extra = next(item[2] for item in VARIANTS if item[0] == name)
        records.append(run_variant(name, config, env_extra))
    payload = {
        "base_config": str(BASE.relative_to(ROOT)),
        "window_s": end_time,
        "steps_per_window": int(round(end_time / 0.0025)),
        "variants": records,
    }
    output = OUT / f"bench_{end_time:g}s.json"
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[bench] wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
