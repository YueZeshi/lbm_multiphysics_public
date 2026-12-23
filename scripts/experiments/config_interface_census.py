"""config_interface_census.py -- every config vs TODAY's loader interface.

Bulk-editing 185 yaml files is only safe once "what is wrong" is a measured
census rather than a hunch, and only if the classes are separated by whether
fixing them CHANGES PHYSICS.  This script does the read-only half.

What it reports per config
-------------------------
  HARD  keys the loader now REJECTS (``pyroMassSourceCap`` / ``pyroMassSourceTCalib``
        retired; ``flowFormat`` / ``scalarStreamMode`` removed) -- the config
        cannot load at all.
  KEY   keys outside the registered ``basic`` set -- warned, possible typos.
  PIN   chemistry + flow on, but ``pyroMassSource``/``pyroMassSourceEnthalpy``
        not pinned.  Since A19 the strict defaults are ON, so an archived leg
        that predates A19 silently changes physics if re-run today.
  ARCH  ``arch: gpu`` on a machine with no dGPU -- a RUNTIME knob, not a physics
        one (the loader's own note: "same yaml in different machines need
        different arch"), and ``cli --arch`` already overrides it, so this class
        is reported, never bulk-edited.
  SNAP  ``snapshot.enabled: true`` -- the legacy resume path.  Every config has
        a ``snapshot:`` block and NOT ONE sets ``enabled``, so the block only
        carries a path and is inert; only the ``enabled: true`` case is an
        action item.

Usage
-----
    python scripts/experiments/config_interface_census.py            # table
    python scripts/experiments/config_interface_census.py --json out.json
    python scripts/experiments/config_interface_census.py --class PIN --verbose
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

# mirrors _config_loader._BASIC_KEYS (retired names included on purpose: they
# are RECOGNISED so their presence raises the migration message instead of the
# generic unknown-key warning)
BASIC_KEYS = {
    "dimension", "arch", "name", "author", "date", "type", "precision",
    "streaming", "collision", "solver_type", "axisym",
    "pyroMassSource", "pyroMassSourceCap",
    "pyroMassSourceTCalib", "pyroMassSourceEnthalpy", "pyroVolumeProjection",
    "pyroVolumeProjectionIters", "pyroVolumeProjectionDemand", "pyroVolumeExpansion",
    "dragSeedCompensation", "darcyExactIntegrator",
    "wallMassProjection", "scalarOutflowIncomingOnly", "ibm", "units",
}
RETIRED = {
    "pyroMassSourceCap": "retired 2026-09-28 (hidden throttle on the mass source)",
    "pyroMassSourceTCalib": "retired 2026-10-02 (fitted T scaling of the source)",
    "flowFormat": "removed (strict Guo 2009 is the only axisymmetric format)",
    "scalarStreamMode": "removed (per-link exchange, mode 20, is the only closure)",
}


def modules(cfg) -> dict:
    return cfg.get("module") or {}


def audit(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        cfg = YAML(typ="safe").load(fh)
    basic = cfg.get("basic") or {}
    out = {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
           "name": basic.get("name"), "hard": [], "key": [], "pin": [],
           "arch": basic.get("arch"), "snap": False}
    for k in basic:
        if k not in BASIC_KEYS:
            out["key"].append(k)
    for k in RETIRED:
        if k in basic:
            out["hard"].append(f"{k}: {RETIRED[k]}")
    m = modules(cfg)
    if m.get("chemistry") and m.get("flow"):
        if "pyroMassSource" not in basic:
            out["pin"].append("pyroMassSource")
        if "pyroMassSourceEnthalpy" not in basic:
            out["pin"].append("pyroMassSourceEnthalpy")
    oc = cfg.get("outputControl") or {}
    snap = oc.get("snapshot")
    out["snap"] = bool(isinstance(snap, dict) and snap.get("enabled"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--class", dest="cls", default=None,
                    choices=["HARD", "KEY", "PIN", "ARCH", "SNAP"])
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    files = sorted(CONFIGS.rglob("*.yaml"))
    rows = []
    bad = []
    for p in files:
        try:
            rows.append(audit(p))
        except Exception as exc:                      # unparseable = HARD
            rows.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"),
                         "name": None, "hard": [f"YAML PARSE: {exc}"],
                         "key": [], "pin": [], "arch": None,
                         "snap": False})
            bad.append(p)

    counts = {"HARD": 0, "KEY": 0, "PIN": 0, "ARCH": 0, "SNAP": 0}
    for r in rows:
        counts["HARD"] += bool(r["hard"])
        counts["KEY"] += bool(r["key"])
        counts["PIN"] += bool(r["pin"])
        counts["ARCH"] += str(r["arch"]).lower() == "gpu"
        counts["SNAP"] += bool(r["snap"])

    print(f"configs scanned: {len(rows)}   (unparseable: {len(bad)})")
    print(f"  HARD  cannot load / retired key : {counts['HARD']}")
    print(f"  KEY   unregistered basic key    : {counts['KEY']}")
    print(f"  PIN   pyrolysis source unpinned : {counts['PIN']}")
    print(f"  ARCH  arch=gpu (no dGPU here)   : {counts['ARCH']}")
    print(f"  SNAP  snapshot.enabled=true        : {counts['SNAP']}")

    if args.cls:
        print()
        for r in rows:
            val = {"HARD": r["hard"], "KEY": r["key"], "PIN": r["pin"],
                   "ARCH": ["arch=gpu"] if str(r["arch"]).lower() == "gpu" else [],
                   "SNAP": ["snapshot.enabled=true"] if r["snap"] else []}[args.cls]
            if val:
                print(f"  {r['path']:<62s} {'; '.join(map(str, val))}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"counts": counts, "n": len(rows), "rows": rows},
            indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
