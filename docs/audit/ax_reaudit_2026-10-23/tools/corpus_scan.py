"""Corpus reachability scan: parse git-tracked configs + benchmarks YAML.

Usage: python corpus_scan.py [--full]
Outputs TSV: dotted path, #files, #occurrences
and a watch section: leaf key, #files, value distribution.
"""
import subprocess
from collections import Counter, defaultdict

import ruamel.yaml

WATCH = [
    "flowFormat", "scalarStreamMode", "thermalPressure", "variableSoundSpeed",
    "eqSplit", "eqRefDensity", "gasState", "sourceDensity", "sourceTRef",
    "capacityReference", "pyroVolumeProjection", "pyroVolumeProjectionIters",
    "pyroVolumeProjectionDemand", "pyroVolumeExpansion",
    "pyroVolumeProjectionMobility", "pyroVolumeProjectionRelaxation",
    "dragSeedCompensation", "darcyExactIntegrator", "wallMassProjection",
    "scalarOutflowIncomingOnly", "stefanFlow", "stefanFlowVelocity",
    "pressureEvolution", "pressureSourceMomentum", "fluidCapacityVolumetric",
    "surfaceAreaMode", "radiationSurfaceAreaMode", "volumetricSV",
    "analyticSphere", "strictGeometry", "axialCylinderShell",
    "absorptionCoeff", "absorptionLayerThickness", "deposition", "bandThickness",
    "bandAbsorption", "cylFluxClosure", "porousEquilibriumSuperficial",
    "fluidDiffusivityDensityBasis", "bodyForceFullWeight",
    "porosityEvolution", "darcyUdf", "emissivityUdf", "refreshBackend",
    "refreshInterval", "surfaceConvection", "surfaceNu", "surfaceCharLength",
    "exchangeSurface", "surfaceSV", "fluidExchangeSurface",
    "radiationSurfaceAreaFraction", "surfaceAreaFraction",
    "radiationSurfaceAreaSamplesPerCell", "surfaceAreaSamplesPerCell",
    "streaming", "collision", "eos", "vdw", "ibm", "axisym", "units",
    "openZScalarBC", "openZScalarSecondOrder", "porousModel", "porousMedia",
    "velocityProfile", "skipSolid", "skipPorous", "velocityField",
    "massFractionFromSpecies", "speciesFromMassFraction", "diffusionForm",
    "heatCapK", "subcycle", "thermalDiff", "shapeFactor", "derivedK", "solidK",
    "Trange", "type", "dz", "NR", "projection", "demand",
]
WATCHSET = set(WATCH)


def short(v):
    s = repr(v)
    if len(s) > 60:
        s = s[:57] + "..."
    return s


def git_files():
    out = subprocess.run(
        ["git", "ls-files", "configs", "benchmarks"],
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    return [p.strip() for p in out.splitlines() if p.strip()]


hits = Counter()
files = defaultdict(set)
watch_vals = defaultdict(Counter)
watch_files = defaultdict(set)
failed = []
parsed = 0


def walk(node, path, cur_file):
    if isinstance(node, dict):
        for k, v in node.items():
            keyp = ".".join(path + [str(k)])
            hits[keyp] += 1
            files[keyp].add(cur_file)
            if str(k) in WATCHSET:
                watch_vals[str(k)][short(v)] += 1
                watch_files[str(k)].add(cur_file)
            walk(v, path + [str(k)], cur_file)
    elif isinstance(node, list):
        for v in node:
            walk(v, path + ["[]"], cur_file)


yaml = ruamel.yaml.YAML(typ="safe")
for f in git_files():
    if not f.lower().endswith((".yaml", ".yml", ".json")):
        continue
    try:
        with open(f, encoding="utf-8") as fh:
            data = yaml.load(fh)
    except Exception as e:
        failed.append((f, str(e).splitlines()[0]))
        continue
    if data is None:
        continue
    parsed += 1
    walk(data, [], f)

print(f"# parsed_files\t{parsed}")
print(f"# failed_files\t{len(failed)}")
for f, e in failed:
    print(f"# FAIL\t{f}\t{e}")
print("# PATH\tfiles\toccurrences")
for p, c in sorted(hits.items()):
    print(f"{p}\t{len(files[p])}\t{c}")
print("\n# WATCH\tfiles\toccurrences\tvalues(value:count)")
for leaf in WATCH:
    n_files = len(watch_files[leaf])
    occ = sum(watch_vals[leaf].values())
    vals = "; ".join(f"{v}:{n}" for v, n in watch_vals[leaf].most_common(8))
    print(f"{leaf}\t{n_files}\t{occ}\t{vals}")
