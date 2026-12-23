"""LBM2D block_dim 旋钮位级 A/B 门（CPU 后端，R69 / R70）。

Role:
    在两个独立进程里分别以 LBM_GPU_BLOCK_DIM=0/64 跑同一 LBM2D 算例，逐位比对
    rho / v / f_comp[0..8]；同时证明两臂都活在有梯度的场（R70），避免「两臂都没跑」
    被误读成「逐位相同」。写入 tests/docs/experiments/ 的 JSON 证据并绑定 commit。
Callers:
    命令行手工运行；改动 _flow.py / _evolution.py 的 kernel 启动配置后必跑。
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


_STREAMING = {"ab": "AB", "aa": "AA", "et": "ET"}


def run_arm(block_dim, nx, ny, steps, streaming="ab"):
    """一臂的实际工作：环境变量必须在 import LBM 之前设定。"""
    os.environ["LBM_GPU_BLOCK_DIM"] = str(block_dim)
    if SRC not in sys.path:
        sys.path.insert(0, SRC)

    import taichi as ti

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import STREAMING_MODEL
    from LBM.util.gpu_block_config import GPU_BLOCK_DIM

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
        streaming_model=getattr(STREAMING_MODEL, _STREAMING[streaming]),
    )
    lb.init_simulation()

    @ti.kernel
    def seed(v: ti.template(), nxi: ti.i32, nyi: ti.i32):
        for j in range(nyi):
            for i in range(nxi):
                v[i, j, 0][0] = 0.02 * (i + 1) / nxi
                v[i, j, 0][1] = 0.005 * (j + 1) / nyi

    seed(lb.v, nx, ny)
    if streaming != "ab":
        # AA/ET recover v from the populations every step, so a v-only seed is
        # erased before it can leave a gradient (R70 would then read a vacuous
        # "identical").  Perturb two off-rest populations with a linear profile.
        @ti.kernel
        def seed_populations(f1: ti.template(), f3: ti.template(),
                             nxi: ti.i32, nyi: ti.i32):
            for j in range(nyi):
                for i in range(nxi):
                    f1[i, j] += 0.01 * (i + 1) / nxi
                    f3[i, j] += 0.005 * (j + 1) / nyi

        seed_populations(lb.f_comp[1], lb.f_comp[3], nx, ny)
    for _ in range(steps):
        lb.step()

    arrays = [a.to_numpy() for a in (lb.rho, lb.v, *lb.f_comp)]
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


def spawn_arm(block_dim, nx, ny, steps, streaming):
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
            "--nx",
            str(nx),
            "--ny",
            str(ny),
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
        raise RuntimeError(f"arm block_dim={block_dim} failed: {proc.stderr[-2000:]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("GATE_JSON=")]
    if len(lines) != 1:
        raise RuntimeError(f"arm block_dim={block_dim}: expected 1 GATE_JSON, got {len(lines)}")
    return json.loads(lines[0][len("GATE_JSON=") :])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nx", type=int, default=64)
    p.add_argument("--ny", type=int, default=32)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--streaming", choices=sorted(_STREAMING), default="ab")
    p.add_argument("--out", default=None)
    p.add_argument("--arm-only", type=int, default=None, help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.arm_only is not None:
        print(
            "GATE_JSON="
            + json.dumps(run_arm(a.arm_only, a.nx, a.ny, a.steps, a.streaming))
        )
        return 0

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=REPO,
        check=True,
    ).stdout.strip()
    results = [spawn_arm(bd, a.nx, a.ny, a.steps, a.streaming) for bd in ARMS]

    # R70：两臂都必须在有梯度的场上有非零速度且全有限，否则门没有牙。
    if any(r["peak_u"] < 1.0e-4 or not r["finite"] or r["fields"] != 11 for r in results):
        print("NO TEETH: an arm has no live gradient / non-finite / wrong field count")
        print(json.dumps(results, ensure_ascii=False))
        return 2

    identical = len({r["sha256"] for r in results}) == 1
    report = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gate": "lbm2d_block_dim_bitwise_ab",
        "commit": commit,
        "streaming": a.streaming,
        "grid": {"nx": a.nx, "ny": a.ny},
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
        "lbm2d_block_dim_bitwise_ab_"
        + a.streaming
        + "_"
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
