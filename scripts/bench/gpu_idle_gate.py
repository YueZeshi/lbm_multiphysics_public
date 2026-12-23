"""GPU 空闲门：等卡空闲再跑一条短腿，避免与其他会话的长跑互相污染/互相等死。

Role:
    同机可能有别的长跑会话（例如 packed-bed 分段跑，段前要求「无 foreign CUDA
    进程、util<20%、温度<75 °C」，等待超过 600 s 会中止它的整轮）。本工具先轮询
    `nvidia-smi` 直到满足空闲阈值，再用当前解释器执行给定命令；它自己**不 import
    Taichi、不建 CUDA 上下文**，所以等待期间不会占卡。
Callers:
    命令行包装（GPU 优化迭代的短基准/短剖析），例如
    `python scripts/bench/gpu_idle_gate.py -- python scripts/bench/lbm_kernel_profile.py ...`。
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time


def _num(text: str) -> float | None:
    try:
        return float(text.strip())
    except (TypeError, ValueError):
        return None


def gpu_state() -> dict:
    if shutil.which("nvidia-smi") is None:
        return {"available": False}
    try:
        pids = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, encoding="utf-8", timeout=15, check=True,
        ).stdout
        util = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", timeout=15, check=True,
        ).stdout
        temp = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", timeout=15, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return {"available": False}
    compute = [line.strip() for line in pids.splitlines() if line.strip()]
    return {
        "available": True,
        "compute_pids": compute,
        "util_pct": _num(util.splitlines()[0]) if util.splitlines() else None,
        "temp_c": _num(temp.splitlines()[0]) if temp.splitlines() else None,
    }


def wait_idle(max_seconds: float, util_max: float, temp_max: float, poll: float) -> dict:
    deadline = time.monotonic() + max_seconds
    while True:
        state = gpu_state()
        busy = (
            not state.get("available")
            or bool(state.get("compute_pids"))
            or (state.get("util_pct") or 0.0) >= util_max
            or (state.get("temp_c") or 0.0) >= temp_max
        )
        if not busy:
            return state
        if time.monotonic() >= deadline:
            raise SystemExit(f"GPU stayed busy for {max_seconds:g} s: {state}")
        time.sleep(poll)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-wait-seconds", type=float, default=420.0)
    p.add_argument("--util-max", type=float, default=20.0)
    p.add_argument("--temp-max", type=float, default=75.0)
    p.add_argument("--poll-seconds", type=float, default=3.0)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        p.error("missing command after --")
    state = wait_idle(a.max_wait_seconds, a.util_max, a.temp_max, a.poll_seconds)
    print(
        f"[gpu_idle_gate] idle: temp={state.get('temp_c')} util={state.get('util_pct')} "
        f"compute_pids={state.get('compute_pids')}",
        flush=True,
    )
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
