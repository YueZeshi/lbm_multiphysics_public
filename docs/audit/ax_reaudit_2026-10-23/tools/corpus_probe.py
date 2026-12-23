"""Targeted corpus queries for the dead-format audit (YAML parse, no grep).

Reads every config from ``git ls-files configs`` and reports:
  * the 3 configs that arm basic.pyroVolumeProjection
  * configs declaring keys the current loader refuses (retired keys)
  * dimension/axisym of each of the above, so format scoping is visible
"""
import subprocess
import sys
from pathlib import Path

import yaml

files = subprocess.run(
    ["git", "ls-files", "configs"], capture_output=True, text=True, encoding="utf-8"
).stdout.split()
print("config files:", len(files))


def flatten(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            yield from flatten(v, p)
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, d


RETIRED = {
    "flowProperties.thermalPressure",
    "flowProperties.variableSoundSpeed",
    "thermalPropertiesSolid.solidCp",
    "thermalPropertiesSolid.solidCond",
    "basic.stefanFlow",
    "basic.stefanFlowVelocity",
    "basic.pyroMassSourceCap",
    "basic.pyroMassSourceTCalib",
    "radiationProperties.cylFluxClosure",
    "radiationProperties.coolEnhance",
    "radiationProperties.cylCorrection",
    "basic.flowFormat",  # only if plain/legacy/zhou2008 value
}

hits = {k: [] for k in RETIRED}
pyro_true = []
source_density = []
capacity_ref = []
eq_split = []

for f in files:
    try:
        cfg = yaml.safe_load(Path(f).read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        print("PARSE FAIL", f, e)
        continue
    if not isinstance(cfg, dict):
        continue
    flat = dict(flatten(cfg))
    for k, v in flat.items():
        # strip list indexes for matching (initialCondition.solid[3].x)
        base = "".join(ch for ch in k if not ch.isdigit())
        base = base.replace("[]", "")
        if base in RETIRED:
            hits[base].append((f, v))
    basic = cfg.get("basic") or {}
    if basic.get("pyroVolumeProjection"):
        pyro_true.append((f, basic.get("dimension"), basic.get("axisym"),
                          basic.get("pyroVolumeProjectionDemand"),
                          basic.get("pyroVolumeProjectionIters")))
    gs = (cfg.get("flowProperties") or {}).get("gasState") or {}
    if isinstance(gs, dict) and gs.get("sourceDensity"):
        source_density.append((f, gs.get("sourceDensity"), gs.get("sourceTRef")))
    ts = cfg.get("thermalPropertiesSolid") or {}
    if isinstance(ts, dict) and ts.get("capacityReference"):
        capacity_ref.append(f)
    fp = cfg.get("flowProperties") or {}
    if isinstance(fp, dict) and fp.get("eqSplit"):
        eq_split.append((f, fp.get("eqSplit"), fp.get("eqRefDensity")))

print("\n== pyroVolumeProjection truthy ==")
for row in pyro_true:
    print(" ", row)
print("count:", len(pyro_true))
print("\n== gasState.sourceDensity ==")
for row in source_density:
    print(" ", row)
print("\n== capacityReference ==", capacity_ref)
print("\n== eqSplit ==", eq_split)
print("\n== retired-key declarations (files) ==")
for k, rows in hits.items():
    vals = {}
    for f, v in rows:
        if k == "basic.flowFormat":
            v = str(v).lower()
            if v in ("strict", "guo2009"):
                continue
        vals[v] = vals.get(v, 0) + 1
    print(f" {k}: files={len(rows)} values={vals}")
    for f, v in rows[:3]:
        print("    e.g.", f, "=", v)
