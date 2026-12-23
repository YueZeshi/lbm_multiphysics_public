"""Restart fidelity A/B on a real (hot, chemistry-active) checkpoint (README 8.91).

Role:
    Answers one question with measurement instead of hope: does resuming a 3D leg from a
    checkpoint reproduce the run that never stopped? Long legs on this laptop are cut by the
    thermal watchdog every ~18 s of physical time, so segmentation is the only way to reach
    150 s; that makes restart fidelity a load-bearing assumption.

Callers:
    operators (scripts/experiments/), README 8.91, devlog e-2026-11-21-04.

Method:
    From one archived frame, run N steps in one go (arm A) and N/2 + N/2 steps in two
    (arm B), then compare every array present in both checkpoints. Two numbers are printed
    per family: the *activity* of the seed (how far the field moved from the seed in arm A)
    and the *mismatch* between arms. Activity is the anti-blindness leg (R70): an all-zero
    mismatch with an all-zero activity proves nothing.

Exit codes:
    0 faithful (mismatch <= tol, at least one family active), 1 mismatch, 2 NO TEETH
    (a run produced no frame, or nothing moved at all).

Usage:
    python scripts/experiments/restart_split_check.py --seed runs/<leg>/ckpt/step_0040000.npz \
        --config _tmp/hot_probe_base.yaml --steps 200 --workdir runs/_restart_probe/auto
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CLI = REPO / "src" / "cli.py"
FAMILIES = ("rho", "v", "drho", "solid", "TS_S", "TF_S", "f_", "F_", "specie_")


def _derive(base_text, name, end_time, out_dir, dt_time):
    """Rewrite a copy of the base config: name, endTime, output dir, ckpt cadence."""
    text = base_text.replace("runs/park6_six/T783_3d150", out_dir)
    text = re.sub(r"(?m)^(  name:\s*)\S+\s*$", lambda m: m.group(1) + name, text, count=1)
    text = re.sub(r"(?m)^(  endTime:\s*)\S+\s*$", lambda m: m.group(1) + repr(end_time),
                  text, count=1)
    lines = text.splitlines()
    ckpt_line = next(i for i, ln in enumerate(lines)
                     if ln.strip().startswith("path:") and "/ckpt" in ln)
    interval = next(k for k in range(ckpt_line, -1, -1)
                    if lines[k].strip().startswith("interval:"))
    indent = lines[interval][: len(lines[interval]) - len(lines[interval].lstrip())]
    lines[interval] = f"{indent}interval: {dt_time}"
    return "\n".join(lines) + "\n"


def _run(cfg_path, log_path):
    cmd = [sys.executable, str(CLI), "-c", str(cfg_path), "--restart", "auto"]
    with log_path.open("ab") as fh:
        return subprocess.run(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT).returncode


def _newest(ckpt_dir):
    frames = sorted(Path(ckpt_dir).glob("step_*.npz"))
    return frames[-1] if frames else None


def _load(path):
    with np.load(path) as data:
        return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}


def _rel(a, b, floor=1e-30):
    if a.shape != b.shape:
        return float("inf")
    scale = max(float(np.abs(a).max()), floor)
    return float(np.abs(a - b).max()) / scale


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", required=True, help="checkpoint frame to start both arms from")
    ap.add_argument("--config", required=True, help="base yaml; output paths get rewritten")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--workdir", default="runs/_restart_probe/auto")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--activity-tol", type=float, default=1e-6)
    args = ap.parse_args(argv)

    seed = Path(args.seed)
    if not seed.is_file():
        print(f"NO TEETH: seed frame missing: {seed}")
        return 2
    seed_state = _load(seed)
    t_seed = float(seed_state["tLattice"][0])
    dt = 0.0025
    span = args.steps * dt
    work = Path(args.workdir)
    base_text = Path(args.config).read_text(encoding="utf-8")

    arms = {
        "a": [("full", t_seed + span)],
        "b": [("half", t_seed + span / 2.0), ("full", t_seed + span)],
    }
    for arm, stages in arms.items():
        ckpt_dir = work / arm / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for old in ckpt_dir.glob("step_*.npz"):
            old.unlink()
        shutil.copy2(seed, ckpt_dir / seed.name)
        for stage, end_time in stages:
            cfg = work / f"{arm}_{stage}.yaml"
            cfg.write_text(
                _derive(base_text, f"restart_probe_{arm}_{stage}", end_time,
                        str(work / arm), dt * 4),
                encoding="utf-8", newline="\n")
            rc = _run(cfg, work / f"{arm}_{stage}.log")
            newest = _newest(ckpt_dir)
            if newest is None or newest == seed:
                print(f"NO TEETH: arm {arm} stage {stage} wrote no frame (rc={rc}); see {cfg}.log")
                return 2
            print(f"arm {arm} stage {stage}: rc={rc} newest={newest.name}")

    a_last = _newest(work / "a" / "ckpt")
    b_last = _newest(work / "b" / "ckpt")
    if a_last is None or b_last is None:
        print("NO TEETH: one arm produced no checkpoint")
        return 2
    a_state = _load(a_last)
    b_state = _load(b_last)

    common = sorted(set(a_state) & set(b_state))
    if not common:
        print("NO TEETH: the two arms share no arrays")
        return 2
    print(f"seed={seed.name} t={t_seed:.4f} s, span={span:.4f} s, common keys={len(common)}")

    worst = 0.0
    worst_key = ""
    active = 0.0
    for key in common:
        mismatch = _rel(a_state[key], b_state[key])
        if mismatch > worst:
            worst, worst_key = mismatch, key
        if any(key.startswith(f) for f in FAMILIES):
            active = max(active, _rel(seed_state[key], a_state[key]))
    print(f"activity (seed -> arm A): {active:.3e}   worst arm A vs B: {worst:.3e} ({worst_key})")

    if active < args.activity_tol:
        print("NO TEETH: nothing moved in this window, the A/B is a tautology")
        return 2
    if worst > args.tol:
        print(f"FAIL: restart is not faithful, {worst_key} differs by {worst:.3e}")
        return 1
    print("PASS: restart is faithful on this leg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
