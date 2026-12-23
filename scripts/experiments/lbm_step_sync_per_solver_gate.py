"""Role: prove the opt-in step-sync ticker is per solver, not process-global.

Callers: human reviewers / CI via .venv python; reads the two LBM step dispatchers
and the ticker class, writes one JSON evidence file under tests/docs/experiments/.
No solver kernels are launched here: Taichi 1.7.x can crash when several solvers
share one process (CONTRIBUTING.md R60), so interleaving is tested on the ticker class
and the solver wiring is checked statically.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = REPO / "tests" / "docs" / "experiments" / "step_sync_per_solver_gate_2026-12-05.json"
CALL = "self._step_sync_ticker.due(STEP_SYNC_INTERVAL)"
STEPPERS = (
    REPO / "src" / "LBM" / "LBM2D" / "_evolution.py",
    REPO / "src" / "LBM" / "LBM3D" / "_evolution.py",
)


def main() -> int:
    from LBM.util.sync_policy import STEP_SYNC_INTERVAL, StepSyncTicker  # noqa: E402

    if STEP_SYNC_INTERVAL != 2:
        raise SystemExit(f"LBM_STEP_SYNC_INTERVAL must be 2 for this gate, got {STEP_SYNC_INTERVAL}")
    a, b = StepSyncTicker(), StepSyncTicker()
    pa: list[bool] = []
    pb: list[bool] = []
    for _ in range(4):
        pa.append(a.due(2))
        pb.append(b.due(2))
    expected = [True, False, True, False]
    if pa != expected or pb != expected:
        raise SystemExit(f"tickers are not independent: A={pa} B={pb}, expected {expected}")
    wiring = {}
    for path in STEPPERS:
        text = path.read_text(encoding="utf-8")
        count = text.count(CALL)
        if count != 1:
            raise SystemExit(f"{path}: expected 1 call to per-solver ticker, found {count}")
        wiring[str(path.relative_to(REPO))] = count
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
        text=True, encoding="utf-8", check=True,
    ).stdout.strip()
    report = {
        "verdict": "PASS",
        "commit": commit,
        "interval": STEP_SYNC_INTERVAL,
        "ticker_a": pa,
        "ticker_b": pb,
        "wiring": wiring,
        "checks": 2 + len(STEPPERS),
        "note": "CPU-only wiring gate; no GPU benefit claim (R59).",
    }
    EVIDENCE.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"verdict=PASS commit={commit} tickers=independent wiring={len(wiring)} evidence={EVIDENCE.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
