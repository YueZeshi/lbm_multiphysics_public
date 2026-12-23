"""LBM3D block_dim 旋钮位级 A/B 门（CPU 后端，R69 / R70）。

Role:
     两个独立进程分别以 LBM_GPU_BLOCK_DIM=0/64 跑同一 3D 算例（--streaming slbm/ab/aa），逐位比对
     rho / v / _rho_pre / _v_pre；同时证明两臂都活在有梯度的场（R70），避免
     「两臂都没跑」被误读成「逐位相同」。写入 tests/docs/experiments/ 并绑定 commit。
Callers:
     命令行手工运行；改动 LBM3D 任一 kernel 启动配置后必跑。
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


def run_arm(block_dim, n, steps, streaming):
    os.environ["LBM_GPU_BLOCK_DIM"] = str(block_dim)
    if SRC not in sys.path:
        sys.path.insert(0, SRC)

    import taichi as ti

    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import STREAMING_MODEL
    from LBM.util.gpu_block_config import GPU_BLOCK_DIM

    ti.init(
        arch=ti.cpu,
        default_fp=ti.f32,
        offline_cache=True,
        advanced_optimization=True,
    )
    dx = 1.0e-3
    lb = LBM3DSolver(
        X=n * dx,
        Y=n * dx,
        Z=n * dx,
        dx=dx,
        dt=dx,
        streaming_model=STREAMING_MODEL[streaming.upper()],
    )
    lb.init_simulation()

    @ti.kernel
    def seed(v: ti.template(), ni: ti.i32):
        for k in range(ni):
            for j in range(ni):
                for i in range(ni):
                    v[i, j, k][0] = 0.02 * (i + 1) / ni
                    v[i, j, k][1] = 0.01 * (j + 1) / ni
                    v[i, j, k][2] = 0.005 * (k + 1) / ni

    seed(lb.v, n)
    if streaming.lower() != "slbm":
        # AB/AA 的 v 在每步从分布函数恢复；只在 v 上播种会在第一步被抹掉（NO TEETH）。
        # 改为在分布函数的静止分量上播种密度梯度，驱动真实的流送/碰撞序列。
        @ti.kernel
        def seed_f(f: ti.template(), ni: ti.i32):
            for k in range(ni):
                for j in range(ni):
                    for i in range(ni):
                        f[i, j, k] = 1.0 + 0.02 * (i + 1) / ni

        seed_f(lb.f_comp[0], n)
    for _ in range(steps):
        lb.step()

    if streaming.lower() == "slbm":
        watched = (lb.rho, lb.v, lb.slbm._rho_pre, lb.slbm._v_pre)
    elif streaming.lower() == "ab":
        watched = (lb.rho, lb.v, *lb.f_comp, *lb.F_comp)
    else:
        watched = (lb.rho, lb.v, *lb.f_comp)
    arrays = [a.to_numpy() for a in watched]
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(a.tobytes())
    vel = arrays[1]
    peak = float(max(abs(float(vel[:, :, :, 0].max())), abs(float(vel[:, :, :, 0].min()))))
    rho_dev = float(max(abs(float(arrays[0].max() - 1.0)), abs(float(arrays[0].min() - 1.0))))
    return {
        "block_dim": GPU_BLOCK_DIM,
        "sha256": digest.hexdigest(),
        "peak_u": peak,
        "rho_dev": rho_dev,
        "finite": bool(all(bool(np.isfinite(a).all()) for a in arrays)),
        "fields": len(arrays),
    }


def spawn_arm(block_dim, n, steps, streaming):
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
            "--n",
            str(n),
            "--steps",
            str(steps),
            "--streaming",
            streaming,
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
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--streaming", choices=("slbm", "ab", "aa"), default="slbm")
    p.add_argument("--out", default=None)
    p.add_argument("--arm-only", type=int, default=None, help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.arm_only is not None:
        print("GATE_JSON=" + json.dumps(run_arm(a.arm_only, a.n, a.steps, a.streaming)))
        return 0

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=REPO,
        check=True,
    ).stdout.strip()
    results = [spawn_arm(bd, a.n, a.steps, a.streaming) for bd in ARMS]
    expected_fields = {"slbm": 4, "ab": 40, "aa": 21}[a.streaming]

    if any(
        (r["peak_u"] < 1.0e-4 and r["rho_dev"] < 1.0e-3)
        or not r["finite"]
        or r["fields"] != expected_fields
        for r in results
    ):
        print("NO TEETH: an arm has no live gradient / non-finite / wrong field count")
        print(json.dumps(results, ensure_ascii=False))
        return 2

    identical = len({r["sha256"] for r in results}) == 1
    report = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gate": f"lbm3d_{a.streaming}_block_dim_bitwise_ab",
        "commit": commit,
        "streaming": a.streaming,
        "grid": {"n": a.n},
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
        "lbm3d_"
        + a.streaming
        + "_block_dim_bitwise_ab_"
        + datetime.now().strftime("%Y%m%d")
        + ".json",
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
