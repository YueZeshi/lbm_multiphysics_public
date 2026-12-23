"""Run the six lbm3D park6 temperature legs serially, one subprocess per leg.

Role:
    Campaign launcher for the 3D-vs-ax pyrolysis comparison.  Each leg is a
    separate process because one process must not hold two Taichi solvers.

Callers: manual (documented in ``tests/docs/experiments/park6_3d_2026-11-01/``).

Behaviour:

* legs come from ``configs/park6_3d_2026-11-01/T{T}_park6_3d.yaml``;
* ``--end S`` runs a COMMON window: each leg is rewritten (text surgery, R50) to
  ``timeControl.endTime = S`` and its run root moves to
  ``runs/park6_3d_2026-11-01_<tag>/`` so a later full-length rerun cannot
  overwrite it; the variant config lands in ``configs/park6_3d_2026-11-01/variants/``;
* a leg whose ``<EVID>/T{T}_park6_3d<tag>_exit.json`` already records
  returncode 0 is skipped unless ``--force``;
* stdout/stderr go to ``<EVID>/logs/T{T}_park6_3d<tag>.log`` (utf-8, R08);
* one ``manifest_3d<tag>.json`` records per-leg wall time, returncode and config.

Threading: ``--threads 1`` (default) keeps the repo's test-lane pin
(``OMP_NUM_THREADS=1`` + ``TI_CPU_MULTI_THREAD=0``); ``--threads N>1`` is the
production setting (docs/devlog/2026-10/2026-10-19.md:111-112 measured 7x going
from the pin to ``OMP_NUM_THREADS=8``), and Taichi's CPU backend takes its pool
size from ``TI_CPU_MAX_NUM_THREADS``.

Usage::

    python scripts/experiments/run_park6_3d_campaign.py --dry-run --end 200 --tag w200 --threads 16
    python scripts/experiments/run_park6_3d_campaign.py --end 200 --tag w200 --threads 16
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEMPS = (633, 688, 736, 783, 831, 879)
CFG_DIR = REPO / "configs" / "park6_3d_2026-11-01"
EVID = REPO / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01"
CLI = REPO / "src" / "cli.py"
PY = REPO / ".venv" / "Scripts" / "python.exe"
if not PY.is_file():  # POSIX checkout
    PY = REPO / ".venv" / "bin" / "python"

RUN_ROOT = "runs/park6_3d_2026-11-01"


def thread_env(threads: int) -> dict[str, str]:
    """Environment for one leg; ``threads=1`` reproduces the pinned test lane."""
    n = str(threads)
    env = {
        "OMP_NUM_THREADS": n,
        "MKL_NUM_THREADS": n,
        "OPENBLAS_NUM_THREADS": n,
        "NUMEXPR_NUM_THREADS": n,
        "VECLIB_MAXIMUM_THREADS": n,
        "TI_CPU_MAX_NUM_THREADS": n,
    }
    if threads == 1:
        env["TI_CPU_MULTI_THREAD"] = "0"
    return env


def variant_config(
    temp: int,
    end: float | None,
    tag: str,
    arch: str | None = None,
    darcy: float | None = None,
) -> Path:
    """Return the leg config path, writing a window variant when --end/--tag/--arch given.

    ``--darcy`` rewrites the single ``darcy:`` scalar (initialCondition.solid.particle)
    so the 3D legs can be run inside the porous-drag stability envelope measured for
    this solver (docs/devlog/2026-10/2026-10-19.md, "darcy-high 高 D_c 发散：体积源无出口");
    ax runs the same 6e10 value with its decoupled pressure arm, which 3D does not have.
    """
    base = CFG_DIR / f"T{temp}_park6_3d.yaml"
    if end is None and not tag and darcy is None:
        return base
    text = base.read_text(encoding="utf-8")
    if darcy is not None:
        text, n = re.subn(
            r"(?m)^(\s*darcy:\s*)\S+\s*$", rf"\g<1>{darcy:.6g}", text, count=1
        )
        if n != 1:
            raise RuntimeError(f"{base}: could not rewrite darcy (matched {n})")
    if arch is not None:
        text, n = re.subn(r"(?m)^(\s*arch:\s*)\S+\s*$", rf"\g<1>{arch}", text, count=1)
        if n != 1:
            raise RuntimeError(f"{base}: could not rewrite basic.arch (matched {n})")
    if end is not None:
        text, n = re.subn(
            r"(?m)^(\s*endTime:\s*)[0-9.eE+-]+", rf"\g<1>{end}", text, count=1
        )
        if n != 1:
            raise RuntimeError(f"{base}: could not rewrite endTime (matched {n})")
    if tag:
        old_root = f"{RUN_ROOT}/park6_T{temp}_3d"
        new_root = f"{RUN_ROOT}_{tag}/park6_T{temp}_3d"
        if old_root not in text:
            raise RuntimeError(f"{base}: run root {old_root} not found")
        text = text.replace(old_root, new_root)
        text, n = re.subn(
            rf"(?m)^(\s*name:\s*park3_T{temp}_park6_3d)$",
            rf"\g<1>_{tag}",
            text,
            count=1,
        )
        if n != 1:
            raise RuntimeError(f"{base}: could not rewrite basic.name (matched {n})")
    out_dir = CFG_DIR / "variants"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_end{end:g}" if end is not None else ""
    suffix += f"_dar{('%g' % darcy).replace('+', '')}" if darcy is not None else ""
    suffix += f"_{tag}" if tag else ""
    out = out_dir / f"T{temp}_park6_3d{suffix}.yaml"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--temps", type=int, nargs="*", default=list(TEMPS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--end", type=float, default=None, help="common window [s]")
    ap.add_argument("--tag", default="", help="run-root / evidence suffix (e.g. w200)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument(
        "--arch",
        choices=("cpu", "gpu", "cuda", "vulkan"),
        default=None,
        help="rewrite basic.arch for the leg (default: keep the twin's value)",
    )
    ap.add_argument(
        "--stop-on-fail",
        action="store_true",
        help="abort the campaign after the first non-zero leg",
    )
    ap.add_argument(
        "--darcy",
        type=float,
        default=None,
        help="rewrite initialCondition.solid.particle.darcy (3D porous-drag envelope)",
    )
    args = ap.parse_args()

    (EVID / "logs").mkdir(parents=True, exist_ok=True)
    manifest_path = EVID / f"manifest_3d{args.tag}.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"legs": [], "end": args.end, "tag": args.tag, "threads": args.threads}
    )
    manifest.setdefault("end", args.end)
    manifest.setdefault("tag", args.tag)
    manifest.setdefault("threads", args.threads)
    manifest_by_leg = {(leg["temp"], leg["config"]): leg for leg in manifest["legs"]}

    env = os.environ.copy()
    env.pop("TI_CPU_MULTI_THREAD", None)
    env.update(thread_env(max(1, args.threads)))

    def done(temp: int) -> bool:
        path = EVID / f"T{temp}_park6_3d{args.tag}_exit.json"
        if not path.is_file():
            return False
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
            return int(rec["returncode"]) == 0
        except (ValueError, KeyError):
            return False

    for temp in args.temps:
        cfg = variant_config(temp, args.end, args.tag, args.arch, args.darcy)
        if done(temp) and not args.force:
            print(f"T{temp}: already complete (exit 0), skipping")
            continue
        log_path = EVID / "logs" / f"T{temp}_park6_3d{args.tag}.log"
        print(
            f"T{temp}: running {cfg.relative_to(REPO)} threads={args.threads} "
            f"→ {log_path.relative_to(REPO)}"
        )
        if args.dry_run:
            continue
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(
                [str(PY), "-X", "utf8", str(CLI), "-c", str(cfg)],
                cwd=str(REPO),
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                text=True,
            )
        wall = time.time() - t0
        record = {
            "temp": temp,
            "config": str(cfg.relative_to(REPO)),
            "end": args.end,
            "threads": args.threads,
            "arch": args.arch,
            "darcy": args.darcy,
            "returncode": proc.returncode,
            "wall_seconds": round(wall, 1),
            "log": str(log_path.relative_to(REPO)),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (EVID / f"T{temp}_park6_3d{args.tag}_exit.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        manifest_by_leg[(temp, record["config"])] = record
        manifest["legs"] = list(manifest_by_leg.values())
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"T{temp}: rc={proc.returncode} wall={wall:.0f}s")
        if proc.returncode != 0 and args.stop_on_fail:
            print("stopping after first non-zero leg")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
