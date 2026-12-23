"""Targeted corpus queries, split by corpus root (configs/ vs benchmarks/).

YAML-parse only (no grep). For each corpus root print:
  * file count (tracked, .yaml/.yml)
  * retired-key declaration counts (files) with up to 3 example paths
  * dtype/format of the interesting switch families
"""
import subprocess
from pathlib import Path

import yaml

ROOTS = ("configs", "benchmarks")

print("== tracked yaml counts ==")
tracked = {}
for root in ROOTS:
    out = subprocess.run(
        ["git", "ls-files", root], capture_output=True, text=True, encoding="utf-8"
    ).stdout.split()
    yml = [f for f in out if f.endswith((".yaml", ".yml"))]
    tracked[root] = yml
    print(f"  {root}: all={len(out)} yaml={len(yml)}")


def walk(node, path=""):
    """Yield (dotted-path-with-index, value) for every leaf."""
    if isinstance(node, dict):
        for k, v in node.items():
            p = f"{path}.{k}" if path else str(k)
            yield from walk(v, p)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, node


def key_of(path):
    """last key segment, digits/index stripped: a.b[3].c -> c"""
    seg = path.split(".")[-1]
    seg = "".join(ch for ch in seg if not ch.isdigit())
    return seg


WATCH = [
    "thermalPressure", "variableSoundSpeed", "eqSplit", "eqRefDensity",
    "capacityReference", "solidCp", "solidCond", "solidK", "derivedK",
    "pyroVolumeProjection", "pyroVolumeProjectionIters",
    "pyroVolumeProjectionDemand", "pyroVolumeProjectionMobility",
    "pyroVolumeProjectionExpansion", "pyroVolumeProjectionRelaxation",
    "pyroMassSource", "pyroMassSourceEnthalpy", "pyroMassSourceCap",
    "pyroMassSourceTCalib", "stefanFlow", "stefanFlowVelocity",
    "dragSeedCompensation", "wallMassProjection", "darcyExactIntegrator",
    "scalarOutflowIncomingOnly", "porousEquilibriumSuperficial",
    "bodyForceFullWeight", "fluidDiffusivityDensityBasis",
    "fluidCapacityVolumetric", "pressureEvolution", "pressureSourceMomentum",
    "flowFormat", "streaming", "collision", "eos", "units", "axisym",
    "dimension", "ibm", "sourceDensity", "sourceTRef",
    "surfaceAreaMode", "radiationSurfaceAreaMode", "absorptionCoeff",
    "deposition", "bandThickness", "bandAbsorption", "surfaceSV",
    "fluidExchangeSurface", "exchangeSurface", "emissivityUdf",
    "porosityEvolution", "darcyUdf", "surfaceConvection",
    "surfaceAreaSamplesPerCell", "openZScalarBC", "openZScalarSecondOrder",
    "velocityProfile", "diffusionForm", "checkpoint", "sampling",
    "exportControl", "exportInterval", "LOD", "log", "vtk", "snapshot",
]

for root in ROOTS:
    counts = {}
    examples = {}
    values = {}
    dims = {}
    for f in tracked[root]:
        try:
            cfg = yaml.safe_load(Path(f).read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print("PARSE FAIL", f, type(e).__name__)
            continue
        if not isinstance(cfg, dict):
            continue
        basic = cfg.get("basic") or {}
        seen = set()
        for path, val in walk(cfg):
            k = key_of(path)
            if k in WATCH and k not in seen:
                seen.add(k)
                counts[k] = counts.get(k, 0) + 1
                examples.setdefault(k, []).append(f)
                if isinstance(val, (str, int, float, bool)) and len(values.get(k, {})) < 12:
                    values.setdefault(k, {})
                    values[k][str(val)] = values[k].get(str(val), 0) + 1
                if k in ("pyroVolumeProjection", "variableSoundSpeed", "eqSplit",
                         "capacityReference", "sourceDensity", "thermalPressure",
                         "dragSeedCompensation"):
                    dims.setdefault(k, []).append(
                        (f, basic.get("dimension"), basic.get("axisym"), val))
    print(f"\n===== {root} =====")
    for k in WATCH:
        if k in counts:
            print(f"  {k}: files={counts[k]} values={values.get(k)} "
                  f"ex={examples[k][0]}")
    print("\n  -- format-scoped declarations --")
    for k, rows in dims.items():
        print(f"  [{k}]")
        for row in rows[:8]:
            print("    ", row)
