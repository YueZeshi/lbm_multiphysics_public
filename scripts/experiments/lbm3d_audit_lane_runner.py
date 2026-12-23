"""LBM3D 审计面的道次驱动器：按文件串行跑指定 3D 模块（每文件一个子进程）。

报告 §28.8 的「更正前 / 更正后」两列就是用它生成的。

用法（repo 根，Windows 原生；AGENTS 的串行 + 单线程环境变量在脚本内部注入）：

    PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/lbm3d_audit_lane_runner.py baseline
    PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/lbm3d_audit_lane_runner.py after

- `baseline`：审计前的现状记录（含未改的门限值）
- `after`    ：更正后的复核

判据道次 = `-m "slow or not slow"`（两条道次全收）。失败模块自动重跑一次
（AGENTS：本机 Taichi/DLL 偶发访问违例，失败先原样重跑再判真失败）。日志写到
`_tmp/audit3d_<tag>.log`；判决数字已全部抄进报告，日志只是再生素材。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FILES = [
    "tests/core/test_lbm3d_audit_regressions.py",
    "tests/flow/test_3d_drho_velocity_limiter.py",
    "tests/flow/test_lbm3d_conservation_gates.py",
    "tests/flow/test_lbm3d.py",
    "tests/flow/test_validation_poiseuille_3d.py",
    "tests/flow/test_lbm3d_gas_phase_reaction.py",
    "tests/flow/test_lbm3d_vv_ladder.py",
    "tests/flow/test_lbm3d_darcy_high.py",
]

ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
}


def run(rel: str, no_retry: bool) -> tuple[int, str]:
    env = {**os.environ, **ENV}
    cmd = [
        str(ROOT / ".venv" / "Scripts" / "python.exe"),
        "-m",
        "pytest",
        rel,
        "-q",
        "--tb=short",
        "-m",
        "slow or not slow",
    ]
    out: list[str] = []
    rc = None
    for attempt in (1, 2):
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
        rc = proc.returncode
        tail = "\n".join(proc.stdout.strip().splitlines()[-25:])
        out.append(f"--- {rel} attempt {attempt}: exit {rc}\n{tail}")
        if rc in (0, 5) or no_retry:
            break
    return rc, "\n".join(out)


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    no_retry = "--no-retry" in sys.argv
    log_dir = ROOT / "_tmp"
    log_dir.mkdir(exist_ok=True)
    log = log_dir / f"audit3d_{tag}.log"
    failures = 0
    with log.open("w", encoding="utf-8") as fh:
        for rel in FILES:
            rc, body = run(rel, no_retry)
            failures += rc not in (0, 5)
            fh.write(body + "\n")
            fh.flush()
            print(f"{rel}: exit {rc}", flush=True)
    print(f"log -> {log}  failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
