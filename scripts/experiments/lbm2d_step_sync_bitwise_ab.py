"""LBM2D 每步 ti.sync() 旋钮的位级 A/B 门（CPU 后端，R69 / R70）。

Role:
    两个独立进程分别以 LBM_STEP_SYNC_INTERVAL=1/0 跑同一 LBM2D 算例，对
    rho / v / f_comp[0..8] 逐位比对；两臂必须在有梯度的场上都活着（R70），
    防止「两臂都没跑」被误读成逐位相同。证据写入 tests/docs/experiments/。
Callers:
    命令行手工运行；改动 _evolution.py:step() 的同步节奏后必跑。
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "src")
ARMS = (1, 0)


def run_arm(interval, nx, ny, steps):
    """一臂的实际工作：环境变量必须在 import LBM 之前设定。"""
    os.environ["LBM_STEP_SYNC_INTERVAL"] = str(interval)
    if SRC not in sys.path:
        sys.path.insert(0, SRC)

    import taichi as ti

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import STREAMING_MODEL
    from LBM.util.sync_policy import STEP_SYNC_INTERVAL

    ti.init(
        arch=ti.cpu,
        default_fp=ti.f32,
        offline_cache=True,
        advanced_optimization=True,
    )
    lb = LBM2DSolver(
        X=nx * 1.0e-3,
        Y=ny * 1.0e-3,
        dx=1.0e-3,
        dt=1.0e-3,
        streaming_model=STREAMING_MODEL.AB,
    )
    lb.init_simulation()

    @ti.kernel
    def seed(v: ti.template(), nxi: ti.i32, nyi: ti.i32):
        for j in range(nyi):
            for i in range(nxi):
                v[i, j, 0][0] = 0.02 * (i + 1) / nxi
                v[i, j, 0][1] = 0.005 * (j + 1) / nyi

    seed(lb.v, nx, ny)
    for _ in range(steps):
        lb.step()

    arrays = [a.to_numpy() for a in (lb.rho, lb.v, *lb.f_comp)]
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(a.tobytes())
    vel = arrays[1]
    peak = float(max(abs(float(vel[:, :, 0].max())), abs(float(vel[:, :, 0].min()))))
    return {
        "interval": STEP_SYNC_INTERVAL,
        "sha256": digest.hexdigest(),
        "peak_u": peak,
        "finite": bool(all(bool(np.isfinite(a).all()) for a in arrays)),
        "fields": len(arrays),
    }


def spawn_arm(interval, nx, ny, steps):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            os.path.abspath(__file__),
            "--arm-only",
            str(interval),
            "--nx",
            str(nx),
            "--ny",
            str(ny),
            "--steps",
            str(steps),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=REPO,
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"arm interval={interval} failed: {proc.stderr[-2000:]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("GATE_JSON=")]
    if len(lines) != 1:
        raise RuntimeError(f"arm interval={interval}: expected 1 GATE_JSON, got {len(lines)}")
    return json.loads(lines[0][len("GATE_JSON=") :])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nx", type=int, default=64)
    p.add_argument("--ny", type=int, default=32)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--out", default=None)
    p.add_argument("--arm-only", type=int, default=None, help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.arm_only is not None:
        print("GATE_JSON=" + json.dumps(run_arm(a.arm_only, a.nx, a.ny, a.steps)))
        return 0

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=REPO,
        check=True,
    ).stdout.strip()
    results = [spawn_arm(value, a.nx, a.ny, a.steps) for value in ARMS]

    # R70：两臂都必须在有梯度的场上有非零速度且全有限，否则门没有牙。
    if any(r["peak_u"] < 1.0e-4 or not r["finite"] or r["fields"] != 11 for r in results):
        print("NO TEETH: an arm has no live gradient / non-finite / wrong field count")
        print(json.dumps(results, ensure_ascii=False))
        return 2

    identical = len({r["sha256"] for r in results}) == 1
    report = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gate": "lbm2d_step_sync_bitwise_ab",
        "commit": commit,
        "grid": {"nx": a.nx, "ny": a.ny},
        "steps": a.steps,
        "arms": results,
        "bitwise_identical": identical,
        "verdict": "PASS" if identical else "FAIL",
        "note": "CPU backend proves arithmetic invariance only, not a GPU speedup.",
    }
    out = a.out or os.path.join(
        REPO,
        "tests",
        "docs",
        "experiments",
        "lbm2d_step_sync_bitwise_ab_" + datetime.now().strftime("%Y%m%d") + ".json",
    )
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(
        f"verdict={report['verdict']} commit={commit} "
        f"hashes={[r['sha256'][:12] for r in results]} "
        f"peaks={[r['peak_u'] for r in results]}"
    )
    print(f"evidence: {os.path.relpath(out, REPO)}")
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
