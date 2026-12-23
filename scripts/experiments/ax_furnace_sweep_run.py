"""Run the whole ax furnace-temperature family, one leg per process, then collect.

Why one process per leg: this repository records that accumulating ~9 Taichi
solver objects in one process dies with an access violation at kernel launch, and
that the offline_cache lock then fights any second Taichi process. The sweep legs
differ only in the furnace temperature and their endTime (each is set to the
report's t_match for that temperature, not to a common horizon), so a loop that
forks per leg is both the safe and the faithful arrangement.

Usage:
    $env:PYTHONPATH='src'
    .venv/Scripts/python.exe scripts/experiments/ax_furnace_sweep_run.py
    .venv/Scripts/python.exe scripts/experiments/ax_furnace_sweep_run.py --only 688
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# (label, config file). The 688 flagship + the five temperature legs of the same
# _ofalign_kt family; the sweep report compares exactly these six.
LEGS = [
    ("688", "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"),
    ("633", "park_macro_ax_m3_T633_asphere_dry_ofgeom_h300_kt.yaml"),
    ("736", "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt.yaml"),
    ("783", "park_macro_ax_m3_T783_asphere_dry_ofgeom_h300_kt.yaml"),
    ("831", "park_macro_ax_m3_T831_asphere_dry_ofgeom_h300_kt.yaml"),
    ("879", "park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_kt.yaml"),
]

OUT = ROOT / "_viz_flow_attribution" / "sweep"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def run_leg(label: str, cfg_name: str) -> dict:
    cfg = ROOT / "configs" / cfg_name
    log = OUT / f"leg_{label}.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    # One thread per process: the legs are sequential, and the repo's guidance is
    # to serialise Taichi rather than oversubscribe.
    env["OMP_NUM_THREADS"] = "4"
    t0 = time.perf_counter()
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(
            [PY, "-m", "cli", "-c", str(cfg)],
            cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT,
            text=True,
        )
    dt = time.perf_counter() - t0
    tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-6:]
    print(f"[sweep] {label}: rc={proc.returncode} in {dt / 60:.1f} min "
          f"-> {log.name}")
    for ln in tail:
        print(f"          {ln}")
    return {"label": label, "config": cfg_name, "rc": proc.returncode,
            "minutes": dt / 60.0, "log": str(log.relative_to(ROOT))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of temperature labels, e.g. --only 688 879")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    legs = [x for x in LEGS if args.only is None or x[0] in args.only]
    print(f"[sweep] {len(legs)} leg(s), one process each")
    results = []
    for label, cfg in legs:
        results.append(run_leg(label, cfg))
        # settle between legs: the Taichi offline_cache lock is process-wide
        time.sleep(2.0)

    print()
    print("[sweep] summary")
    print(f"{'leg':>5s} {'rc':>4s} {'min':>7s}  config")
    for r in results:
        print(f"{r['label']:>5s} {r['rc']:>4d} {r['minutes']:>7.1f}  {r['config']}")
    bad = [r for r in results if r["rc"] != 0]
    if bad:
        print(f"\n[sweep] {len(bad)} leg(s) returned non-zero: "
              f"{[r['label'] for r in bad]}")
        return 1
    print("\n[sweep] all legs finished rc=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
