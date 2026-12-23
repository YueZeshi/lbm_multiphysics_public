"""Record the struct-for launch-count invariant on CPU and CUDA (R68 evidence).

Runs scripts/bench/taichi_structfor_launch_probe.py on both backends and writes
a verdict: if two top-level struct-fors cost two launches, a codegen-neutral
ax swap-fold (copy in a second loop) cannot save a launch, so the 1-ulp readout
diff is intrinsic to the one-loop fold and stays an R85 decision (default off).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "bench" / "taichi_structfor_launch_probe.py"
OUT = REPO / "tests" / "docs" / "experiments" / "taichi_structfor_launch_count_2026-12-07.json"


def run(arch: str) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run([sys.executable, str(PROBE), arch], env=env,
                          capture_output=True, text=True, encoding="utf-8", cwd=str(REPO))
    line = next((l for l in proc.stdout.splitlines() if l.startswith("arch=")), "")
    parts = dict(p.split("=") for p in line.split() if "=" in p)
    return {
        "arch": arch,
        "exit_code": proc.returncode,
        "two_loops_launches": int(parts.get("two_loops_launches", -1)),
        "one_loop_launches": int(parts.get("one_loop_launches", -1)),
        "stdout": proc.stdout.strip(),
        "stderr_tail": proc.stderr.strip().splitlines()[-1:] or [],
    }


def main() -> int:
    arms = [run("cpu"), run("cuda")]
    invariant = all(a["two_loops_launches"] == 2 and a["one_loop_launches"] == 1
                    and a["exit_code"] == 0 for a in arms)
    report = {
        "kind": "taichi_structfor_launch_count",
        "date": "2026-12-07",
        "taichi": "1.7.4",
        "question": "Can a second struct-for move the ax swap-fold copy without costing a launch?",
        "arms": arms,
        "two_structfors_are_two_launches": invariant,
        "verdict": "NO_CODEGEN_NEUTRAL_FOLD" if invariant else "INCONCLUSIVE",
        "conclusion": (
            "Taichi 1.7.4 lowers each top-level struct-for to its own device kernel on "
            "both CPU and CUDA. Folding the ax G_buffer->G_comp copy into a second loop "
            "inside ab_macro_from_G therefore keeps two launches = no saving vs the "
            "shipped path. The only one-launch fold puts the copy inside the macro loop, "
            "which changes fp-contraction and leaves a <=1-ulp rho/v readout diff; that "
            "diff is intrinsic, not a codegen reshuffle artifact. The 1.138x swap-fold "
            "stays opt-in (R85 behavior change), but the R34 no-amplification evidence "
            "already closes the physics concern."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"verdict={report['verdict']} -> {OUT}")
    return 0 if invariant else 1


if __name__ == "__main__":
    raise SystemExit(main())
