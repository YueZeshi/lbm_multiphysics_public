from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one Darcy sensitivity case with NaN early stop.")
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = args.config.resolve()
    log_path = config.with_suffix(".run.log")
    proc = subprocess.Popen(
        [sys.executable, "-m", "cli", "--config", str(config), "--skip-preflight"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    saw_nan = False
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            if "[NANCHECK" in line and "NaN/Inf" in line:
                saw_nan = True
                proc.terminate()
                break
        if saw_nan:
            proc.wait(timeout=20)
        else:
            proc.wait()
    if saw_nan:
        print(f"EARLY_STOP_NAN log={log_path}")
        return 3
    print(f"CASE_EXIT={proc.returncode} log={log_path}")
    return proc.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
