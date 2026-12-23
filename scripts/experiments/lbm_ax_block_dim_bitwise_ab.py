"""LBM_ax block_dim 旋钮位级 A/B 门（CPU 后端，R69 / R70）。

Role:
     在两个独立进程里分别以 LBM_GPU_BLOCK_DIM=0/64 跑同一轴对称算例，逐位比对
     rho / v / G_comp[0..8]（G_i = r·f_i）；同时证明两臂都活在有梯度的场（R70），
     避免「两臂都没跑」被误读成「逐位相同」。写入 tests/docs/experiments/ 的 JSON 证据并绑定 commit。
Callers:
     命令行手工运行；改动 LBM_ax 的 kernel 启动配置后必跑（与 2D 门同一模板）。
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
ARMS = (0, 64)


def run_arm(block_dim, nr, nz, steps):
    """一臂的实际工作：环境变量必须在 import LBM 之前设定。"""
    os.environ["LBM_GPU_BLOCK_DIM"] = str(block_dim)
    if SRC not in sys.path:
        sys.path.insert(0, SRC)

    import taichi as ti

    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    from LBM.util.gpu_block_config import GPU_BLOCK_DIM

    ti.init(
        arch=ti.cpu,
        default_fp=ti.f32,
        offline_cache=True,
        advanced_optimization=True,
    )
    dx = 1.0e-3
    lb = LBM2DAxialSolver(
        Lx=nr * dx,
        Ly=nz * dx,
        nz=nz,
        dx=dx,
        dt=dx,
        isThermal=False,
        isChemical=False,
        isPoro=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    # Directed z faces drive a real through-flow (R70): seeding v alone is dead,
    # because ax recovers v from G every step.
    lb.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
    lb.set_BCs(lb.bc)
    lb.set_v_BC_value(2, [0.0, 0.01, 0.0])
    lb.set_rho_BC_value(2, 1.0)
    lb.set_rho_BC_value(3, 1.0)
    lb.set_rho_unity()
    lb.init_kernel()
    for _ in range(steps):
        lb.step()

    arrays = [a.to_numpy() for a in (lb.rho, lb.v, lb.G_comp)]
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(a.tobytes())
    vel = arrays[1]
    peak = float(max(abs(float(vel[:, :, 0].max())), abs(float(vel[:, :, 0].min()))))
    return {
        "block_dim": GPU_BLOCK_DIM,
        "sha256": digest.hexdigest(),
        "peak_u": peak,
        "finite": bool(all(bool(np.isfinite(a).all()) for a in arrays)),
        "fields": len(arrays),
    }


def spawn_arm(block_dim, nr, nz, steps):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            os.path.abspath(__file__),
            "--arm-only",
            str(block_dim),
            "--nr",
            str(nr),
            "--nz",
            str(nz),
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
        raise RuntimeError(f"arm block_dim={block_dim} failed: {proc.stderr[-3000:]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("GATE_JSON=")]
    if len(lines) != 1:
        raise RuntimeError(f"arm block_dim={block_dim}: expected 1 GATE_JSON, got {len(lines)}")
    return json.loads(lines[0][len("GATE_JSON=") :])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nr", type=int, default=16)
    p.add_argument("--nz", type=int, default=16)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--out", default=None)
    p.add_argument("--arm-only", type=int, default=None, help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.arm_only is not None:
        print("GATE_JSON=" + json.dumps(run_arm(a.arm_only, a.nr, a.nz, a.steps)))
        return 0

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=REPO,
        check=True,
    ).stdout.strip()
    results = [spawn_arm(bd, a.nr, a.nz, a.steps) for bd in ARMS]

    # R70：两臂都必须在有梯度的场上有非零速度且全有限，否则门没有牙。
    if any(r["peak_u"] < 1.0e-4 or not r["finite"] or r["fields"] != 3 for r in results):
        print("NO TEETH: an arm has no live gradient / non-finite / wrong field count")
        print(json.dumps(results, ensure_ascii=False))
        return 2

    identical = len({r["sha256"] for r in results}) == 1
    report = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gate": "lbm_ax_block_dim_bitwise_ab",
        "commit": commit,
        "grid": {"nr": a.nr, "nz": a.nz},
        "steps": a.steps,
        "arms": results,
        "bitwise_identical": identical,
        "verdict": "PASS" if identical else "FAIL",
    }
    out = a.out or os.path.join(
        REPO,
        "tests",
        "docs",
        "experiments",
        "lbm_ax_block_dim_bitwise_ab_" + datetime.now().strftime("%Y%m%d") + ".json",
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
