#!/usr/bin/env python
"""Drive the ax h300 furnace-temperature sweep against the Park/OF benchmark.

Six furnace levels x two emissivity branches, each leg a 1200 s run of
`park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign` with the furnace value
pushed into the three places it is declared (radial wall TF, inlet TF, radiation
Tambient).  Leaving one of them behind silently runs a mixed furnace, which is
the same class of defect as the family's `Trange`/`surfaceSV` silent fallbacks —
so the override set is a single constant here rather than something the caller
assembles by hand.

Legs go through `ax_thermochem_leg_matrix.py` in a **subprocess per leg** (one
solver per process; the repo's discipline for ax legs, and it keeps the shared
Taichi offline cache to a single compiled variant since only BC *values* change
across levels).  Tags and override lists are recorded in the child's JSON, so a
completed sweep is re-readable without re-running anything.

    PYTHONPATH=src .venv/Scripts/python.exe \
        scripts/experiments/ax_h300_temp_sweep.py --jobs 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "scripts" / "experiments" / "ax_thermochem_leg_matrix.py"
BASE_CFG = ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml"
PY = ROOT / ".venv" / "Scripts" / "python.exe"

LEVELS = (633.0, 688.0, 736.0, 783.0, 831.0, 879.0)

# Park Table 7 / Eq.15 surface-emissivity ramp: eps_w = 0.7 below 450 K,
# ec = 0.92 above 550 K.  The family ships a flat 0.6, which §25.5 records as
# having no cited source.
EQ15 = "0.7 + 0.22*min(max((T-450)/100,0),1)"


def furnace_overrides(t_kelvin: float) -> list[str]:
    """Every place the furnace temperature is declared in this config."""
    t = f"{t_kelvin:.1f}"
    return [
        f"boundaryCondition.right.thermalFluid.value={t}",
        f"boundaryCondition.down.thermalFluid.value={t}",
        f"radiationProperties.Tambient={t}",
    ]


def tag_for(t_kelvin: float, branch: str) -> str:
    return f"h300T{t_kelvin:.0f}{branch}"


def legs(levels, branches, extra=None):
    extra = list(extra or [])
    out = []
    for t in levels:
        for b in branches:
            ov = furnace_overrides(t)
            # `eq15post` is the as-shipped configuration: 23d07934 moved the
            # Eq.15 emissivity ramp into the BASE config, so the explicit
            # override is now a no-op kept for provenance (the recorded override
            # list then says exactly what the leg ran).  It exists so a leg run
            # after that commit does not silently shadow the archived `base`
            # legs, which are the same tags under the old flat-0.6 emissivity.
            if b in ("eq15", "eq15post"):
                ov = ov + [f"initialCondition.solid.particle.emissivityUdf={EQ15}"]
            # `--extra` carries whole-laboratory overrides (e.g. the porous
            # model + Darcy coefficient) so a variant sweep reuses this driver
            # instead of being hand-launched leg by leg.
            ov = ov + list(extra)
            out.append((tag_for(t, b), t, ov))
    return out


def run_leg(tag: str, overrides: list[str], seconds: float, sample: float,
            force: bool) -> dict:
    out_json = ROOT / "_tmp" / f"leg_{tag}.json"
    if out_json.exists() and not force:
        return {"tag": tag, "status": "cached",
                "anchors": json.loads(out_json.read_text(encoding="utf-8"))["anchors"]}
    cmd = [str(PY), str(MATRIX), "--config", str(BASE_CFG), "--tag", tag,
           "--seconds", str(seconds), "--sample-every", str(sample)]
    for ov in overrides:
        cmd += ["--set", ov]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    wall = time.time() - t0
    (ROOT / "_tmp" / f"sweep_{tag}.log").write_text(
        f"$ {' '.join(cmd)}\n\nEXIT={proc.returncode}  wall={wall:.1f}s\n\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr[-4000:]}\n",
        encoding="utf-8")
    if proc.returncode != 0 or not out_json.exists():
        return {"tag": tag, "status": f"FAILED(exit={proc.returncode})", "wall_s": wall,
                "tail": proc.stdout[-500:] + proc.stderr[-800:]}
    rec = json.loads(out_json.read_text(encoding="utf-8"))
    rec["wall_s"] = round(wall, 1)
    return {"tag": tag, "status": "ok", "wall_s": round(wall, 1),
            "seconds": rec["seconds"], "overrides": rec["overrides"],
            "anchors": rec["anchors"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=float, nargs="*", default=list(LEVELS))
    ap.add_argument("--branches", nargs="*", default=["base", "eq15"],
                    choices=["base", "eq15", "eq15post", "darcyhigh"],
                    help="`darcyhigh` is the as-shipped config too; pair it with "
                         "--extra porousModel=darcy-high --extra darcy=<D_c> so "
                         "the leg tag says which drag lane and coefficient ran")
    ap.add_argument("--seconds", type=float, default=1200.0)
    ap.add_argument("--sample-every", type=float, default=2.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--extra", nargs="*", action="extend", default=[],
                    metavar="KEY=VALUE",
                    help="whole-laboratory config overrides applied to every leg "
                         "(dotted keys, YAML-parsed values), e.g. "
                         "--extra initialCondition.solid.particle.porousModel=darcy-high "
                         "--extra initialCondition.solid.particle.darcy=6.0e10. "
                         "`extend` matters: a repeated flag ACCUMULATES here, "
                         "a plain nargs='*' would keep only the last one and the "
                         "leg would silently fall back to the default drag lane.")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    todo = legs(args.levels, args.branches, args.extra)
    if args.dry_run:
        for tag, _, ov in todo:
            print(f"{tag:18s} {' '.join('--set ' + o for o in ov)}")
        return 0

    (ROOT / "_tmp").mkdir(exist_ok=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(run_leg, tag, ov, args.seconds, args.sample_every, args.force): tag
                for tag, _, ov in todo}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            a = r.get("anchors") or {}
            print(f"[{time.strftime('%H:%M:%S')}] {r['status']:>9s} {r['tag']:18s} "
                  f"te10={a.get('te10_s')} te50={a.get('te50_s')} "
                  f"char={a.get('char_final_kg')}", flush=True)
            results.append(r)

    path = ROOT / "_tmp" / "sweep_h300_results.json"
    prev = []
    if path.exists():
        prev = [r for r in json.loads(path.read_text(encoding="utf-8"))
                if r["tag"] not in {x["tag"] for x in results}]
    path.write_text(json.dumps(prev + results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {path}  ({len(results)} legs this call)")
    bad = [r["tag"] for r in results if r["status"] != "ok" and r["status"] != "cached"]
    if bad:
        print("FAILED:", ", ".join(bad), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
