"""Run the ax park6 legs with the 3D campaign's reduced Darcy coefficient.

Role:
    Matched-reference launcher: the 3D twins cannot carry the ax campaign's
    ``darcy-high`` 6e10 (no volume-displacement arm in 3D; the injected pyrolysis
    volume has no outlet and the density book collapses -- see
    ``tests/docs/experiments/park6_3d_2026-11-01/README.md`` §4.5), so the 3D
    campaign runs ``darcy = 1e7``.  This script builds the SAME window and the
    SAME reduced coefficient on the ax side, so the headline 3D-vs-ax rows can be
    read against a drag-matched reference instead of only against the 6e10
    campaign.

Callers: manual (documented in ``tests/docs/experiments/park6_3d_2026-11-01/``).

Behaviour:

* source legs: ``configs/park6_ofaligned_2026-10-29/T{T}_park6.yaml``;
* text surgery only (R50): ``darcy`` -> 1e7, ``endTime`` -> ``--end``, sampling
  interval -> 1 s, run root -> ``runs/park6_ax_2026-11-02_dar1e7/``,
  ``basic.name`` gets ``_dar1e7``;
* one serial subprocess per leg (one Taichi solver per process), stdout to
  ``<EVID>/logs/ax_T{T}_dar1e7.log``, exit json ``ax_T{T}_dar1e7_exit.json``.

Usage::

    python scripts/experiments/run_park6_ax_dar1e7.py --dry-run
    python scripts/experiments/run_park6_ax_dar1e7.py --end 50 --force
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
SRC_DIR = REPO / "configs" / "park6_ofaligned_2026-10-29"
CFG_DIR = REPO / "configs" / "park6_ax_dar1e7_2026-11-02"
EVID = REPO / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01"
CLI = REPO / "src" / "cli.py"
PY = REPO / ".venv" / "Scripts" / "python.exe"
if not PY.is_file():  # POSIX checkout
    PY = REPO / ".venv" / "bin" / "python"

RUN_ROOT = "runs/park6_ax_2026-11-02_dar1e7"
DARCY = 1.0e7


def _sub1(pattern: str, repl: str, text: str, what: str, path: Path) -> str:
    text, n = re.subn(pattern, repl, text, count=1)
    if n != 1:
        raise RuntimeError(f"{path}: could not rewrite {what} (matched {n})")
    return text


def variant_config(temp: int, end: float, radial: float = 0.053, tag: str = "") -> Path:
    """Return the leg config path with darcy/endTime/run-root rewritten (text surgery).

    ``radial`` shrinks/grows the axisymmetric domain's outer radius. The 3D twin is a
    53x53x300 mm box with the sphere at its centre, i.e. a 13.8 mm lateral gap; the
    original ax cylinder is r in [0, 53] mm, a 40.3 mm gap. Passing ``radial=0.0265``
    builds the enclosure-matched ax arm, which is the only apples-to-apples geometry
    reference for the 3D box.
    """
    src = SRC_DIR / f"T{temp}_park6.yaml"
    text = src.read_text(encoding="utf-8")
    text = _sub1(r"(?m)^(\s*darcy:\s*)\S+\s*$", rf"\g<1>{DARCY!r}", text, "darcy", src)
    text = _sub1(r"(?m)^(\s*endTime:\s*)[0-9.eE+-]+", rf"\g<1>{end}", text, "endTime", src)
    text = _sub1(
        r"(?m)^(\s*name:\s*park3_T\d+_park6)$",
        rf"\g<1>_dar1e7_e{end:g}{tag}",
        text,
        "basic.name",
        src,
    )
    if abs(radial - 0.053) > 1e-12:
        text = _sub1(r"(?m)^  - 0\.053$", f"  - {radial!r}", text,
                     "spaceControl.geometry radial extent", src)
    old_root = f"runs/park6_ofaligned_2026-10-29/park6_T{temp}"
    new_root = f"{RUN_ROOT}{tag}/park6_T{temp}"
    if old_root not in text:
        raise RuntimeError(f"{src}: run root {old_root} not found")
    text = text.replace(old_root, new_root)
    # sampling: 10 s -> 1 s (50 s window), outlet_flux keeps its 5 s cadence
    text = _sub1(r"(?m)^(sampling:\n(?:.*\n)*?\s*interval:\s*)10\.?0?\s*$",
                 r"\g<1>1.0", text, "sampling.interval", src)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    out = CFG_DIR / f"T{temp}_park6_dar1e7_e{end:g}{tag}.yaml"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--temps", type=int, nargs="*", default=list(TEMPS))
    ap.add_argument("--end", type=float, default=50.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--radial-extent", type=float, default=0.053,
                    help="axisymmetric domain outer radius [m]; 0.0265 = the 3D box's "
                         "13.8 mm lateral gap (enclosure-matched arm)")
    ap.add_argument("--tag", default="", help="suffix for config/run-root/log/exit-json")
    args = ap.parse_args()

    (EVID / "logs").mkdir(parents=True, exist_ok=True)
    manifest_path = EVID / "manifest_ax_dar1e7.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"kind": "ax-matched darcy=1e7", "darcy": DARCY, "end": args.end, "legs": []}
    )
    by_leg = {(leg["temp"], leg["config"]): leg for leg in manifest["legs"]}

    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1", "TI_CPU_MULTI_THREAD": "0"})

    for temp in args.temps:
        cfg = variant_config(temp, args.end, args.radial_extent, args.tag)
        exit_path = EVID / f"ax_T{temp}_dar1e7{args.tag}_exit.json"
        if exit_path.is_file() and not args.force:
            try:
                if int(json.loads(exit_path.read_text(encoding="utf-8"))["returncode"]) == 0:
                    print(f"T{temp}: already complete, skipping")
                    continue
            except (ValueError, KeyError):
                pass
        log_path = EVID / "logs" / f"ax_T{temp}_dar1e7{args.tag}.log"
        print(f"T{temp}: running {cfg.relative_to(REPO)}")
        if args.dry_run:
            continue
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(
                [str(PY), "-X", "utf8", str(CLI), "-c", str(cfg)],
                cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT,
                encoding="utf-8", text=True,
            )
        rec = {
            "temp": temp,
            "config": str(cfg.relative_to(REPO)),
            "darcy": DARCY,
            "radial_extent": args.radial_extent,
            "end": args.end,
            "returncode": proc.returncode,
            "wall_seconds": round(time.time() - t0, 1),
            "log": str(log_path.relative_to(REPO)),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        exit_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        by_leg[(temp, rec["config"])] = rec
        manifest["legs"] = list(by_leg.values())
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"T{temp}: rc={rec['returncode']} wall={rec['wall_seconds']:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
