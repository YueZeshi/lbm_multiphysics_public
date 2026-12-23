"""Census of selected config keys over ALL tracked YAML, grouped by top-level dir.

Locates where a key that the fresh configs/benchmarks probe did not find actually
lives (e.g. variableSoundSpeed / solidCp), so the report's corpus caliber is
exact. YAML-parse only.
"""
import collections
import subprocess
from pathlib import Path

import yaml

out = subprocess.run(
    ["git", "ls-files"], capture_output=True, text=True, encoding="utf-8"
).stdout.split()
yaml_files = [f for f in out if f.endswith((".yaml", ".yml"))]
print("tracked yaml:", len(yaml_files))

KEYS = (
    "thermalPressure", "variableSoundSpeed", "eqSplit", "eqRefDensity",
    "capacityReference", "solidCp", "solidCond", "solidK", "derivedK",
    "pyroVolumeProjection", "pyroVolumeProjectionMobility", "sourceDensity",
    "sourceTRef", "stefanFlow", "pyroMassSourceCap", "pyroMassSourceTCalib",
    "radiationSurfaceAreaMode", "bodyForceFullWeight",
    "porousEquilibriumSuperficial", "exportControl", "exportInterval",
    "flowFormat", "dragSeedCompensation", "wallMassProjection",
    "darcyExactIntegrator", "fluidCapacityVolumetric", "deposition",
    "surfaceAreaMode", "absorptionCoeff", "LOD",
)

# key -> top-level dir -> list of files
hits = {k: collections.defaultdict(list) for k in KEYS}
values = {k: collections.Counter() for k in KEYS}


def walk(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            p = f"{path}.{k}" if path else str(k)
            yield from walk(v, p)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, node


for f in yaml_files:
    try:
        cfg = yaml.safe_load(Path(f).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        continue
    if not isinstance(cfg, dict):
        continue
    top = f.split("/")[0]
    seen = set()
    for path, val in walk(cfg):
        key = path.split(".")[-1]
        key = "".join(ch for ch in key if not ch.isdigit())
        if key in hits and key not in seen:
            seen.add(key)
            hits[key][top].append(f)
            values[key][str(val)[:40]] += 1

for k in KEYS:
    per = {d: len(v) for d, v in hits[k].items()}
    if not per:
        print(f"{k}: ZERO in every tracked yaml")
        continue
    print(f"{k}: {per}  values={dict(values[k].most_common(8))}")
    for d, v in hits[k].items():
        print("   ", d, "->", v[0])
