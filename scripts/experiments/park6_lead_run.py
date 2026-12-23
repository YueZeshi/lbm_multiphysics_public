"""Role:    Run the remaining park6 scan legs in an isolated output root.

Callers: hand-invoked from a shell / background job during the 2026-10-30
         six-temperature scan when another concurrent session was writing the shared
         run directory.

Why isolated: the shared ``runs/park6_ofaligned_2026-10-29/`` tree is being
written by a second controller (duplicate ``run_park6_ofaligned.py`` pairs).
Two solvers appending to the same CSVs corrupt the series, so this runner
clones the generated configs with a private ``runs/`` root and keeps its own
evidence directory.  Nothing about the physics changes: the clone is the same
text-surgical config with only the ``runs/`` prefix rewritten.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_CONFIGS = ROOT / "configs" / "park6_ofaligned_2026-10-29"
OUT_CONFIGS = ROOT / "configs" / "park6_lead_2026-10-30"
RUNS_ROOT = "runs/park6_lead_2026-10-30"
SHARED_RUNS = "runs/park6_ofaligned_2026-10-29"
EVID = ROOT / "tests" / "docs" / "experiments" / "park6_lead_2026-10-30"
CLI = ROOT / "src" / "cli.py"

ENV = dict(os.environ)
ENV.update(
    PYTHONPATH=str(ROOT / "src"),
    PYTHONIOENCODING="utf-8",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
    TI_CPU_MULTI_THREAD="0",
    TI_CPU_MAX_NUM_THREADS="1",
)


def clone_config(temp: str) -> Path:
    src = SRC_CONFIGS / f"T{temp}_park6.yaml"
    text = src.read_text(encoding="utf-8")
    n = text.count(SHARED_RUNS)
    if n == 0:
        raise RuntimeError(f"{src} carries no {SHARED_RUNS!r} token")
    OUT_CONFIGS.mkdir(parents=True, exist_ok=True)
    dst = OUT_CONFIGS / f"T{temp}_park6.yaml"
    dst.write_text(text.replace(SHARED_RUNS, RUNS_ROOT), encoding="utf-8", newline="\n")
    return dst


def main() -> int:
    temps = sys.argv[1:] or ["783", "831"]
    EVID.mkdir(parents=True, exist_ok=True)
    for temp in temps:
        exit_path = EVID / f"T{temp}_park6_exit.json"
        if exit_path.exists():
            prior = json.loads(exit_path.read_text(encoding="utf-8"))
            if prior.get("returncode") == 0:
                print(f"[lead] T{temp} already done, skipping", flush=True)
                continue
        cfg = clone_config(temp)
        log_path = EVID / f"T{temp}_park6.log"
        print(f"[lead] T{temp}: {cfg} -> {log_path}", flush=True)
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                [sys.executable, "-u", "-X", "utf8", str(CLI), "-c", str(cfg)],
                cwd=str(ROOT),
                env=ENV,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
            )
        wall = time.time() - t0
        payload = {
            "leg": "park6",
            "temp": temp,
            "config": str(cfg.relative_to(ROOT)).replace("\\", "/"),
            "source": "current checkout src (no pin); isolated runs root",
            "started_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "returncode": proc.returncode,
            "wall_seconds": round(wall, 3),
        }
        exit_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[lead] T{temp} rc={proc.returncode} wall={wall:.1f}s", flush=True)
        if proc.returncode != 0:
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
