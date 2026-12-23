"""flow-audit reachability scan: which ax flow branches are reachable from the
shipped YAML corpus (configs/ + benchmarks/)?

Rule R51: corpus = `git ls-files configs` (+ benchmarks/), YAML-parsed values, not
text grep.  We additionally report untracked on-disk YAML separately.

Output: per-knob counts over the whole corpus and over the ax subset, plus the
dotted paths where each leaf actually lives, plus a few structural dumps.
"""

import subprocess
import sys
from pathlib import Path

import ruamel.yaml

ROOT = Path(__file__).resolve().parents[4]
YAML = ruamel.yaml.YAML(typ="safe")


def tracked(pattern):
    out = subprocess.run(
        ["git", "ls-files", pattern], cwd=ROOT, capture_output=True, text=True
    )
    return [ROOT / p for p in out.stdout.splitlines() if p.lower().endswith((".yaml", ".yml"))]


def flatten(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, node


LEAVES = [
    "dimension", "axisym", "streaming", "collision", "flowFormat", "ibm", "units",
    "porous_media", "temperature", "chemistry", "radiation",
    "eos", "bodyForce", "bodyForceFullWeight", "eqSplit", "eqRefDensity", "gasState",
    "sourceDensity", "sourceTRef", "thermalPressure", "variableSoundSpeed",
    "velocityProfile", "porousEquilibriumSuperficial",
    "porousModel", "model", "darcy", "forchheimer", "porosity", "porosityEvolution",
    "dragSeedCompensation", "darcyExactIntegrator", "wallMassProjection",
    "openZScalarBC", "openZScalarSecondOrder", "pyroVolumeProjection",
    "pyroMassSource", "pyroMassSourceEnthalpy", "wallModel", "axisBc",
    "capacityReference", "scalarStreamMode",
]
# leaves that are noisy structural containers -> skip when they are dicts
LEAF_NAMES = set(LEAVES)


def load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return YAML.load(fh)
    except Exception as exc:  # noqa: BLE001 - report, do not crash the census
        print(f"PARSE-FAIL {path.relative_to(ROOT)}: {exc}", file=sys.stderr)
        return None


def main():
    tracked_cfg = tracked("configs")
    tracked_bench = tracked("benchmarks")
    disk_cfg = sorted(p for p in ROOT.glob("configs/**/*.yaml") if p.is_file())
    disk_bench = sorted(p for p in ROOT.glob("benchmarks/**/*.yaml") if p.is_file())
    print("== corpus size ==")
    print(f"tracked configs/      : {len(tracked_cfg)}")
    print(f"tracked benchmarks/   : {len(tracked_bench)}")
    print(f"on-disk configs/      : {len(disk_cfg)}")
    print(f"on-disk benchmarks/   : {len(disk_bench)}")

    files = tracked_cfg + tracked_bench
    recs = []
    for path in files:
        cfg = load(path)
        if cfg is None:
            continue
        flat = dict(flatten(cfg))
        rec = {"path": path.relative_to(ROOT).as_posix(), "flat": flat}
        rec["ax"] = (
            flat.get("basic.dimension") == 2
            and flat.get("basic.axisym") is True
        )
        rec["ax2d"] = flat.get("basic.dimension") == 2
        rec["axisym"] = flat.get("basic.axisym")
        recs.append(rec)

    ax = [r for r in recs if r["ax"]]
    print(f"parsed files          : {len(recs)}")
    print(f"ax subset (dim2+axisym): {len(ax)}")
    print(f"dim2 but not axisym   : {sum(1 for r in recs if r['ax2d'] and not r['ax'])}")

    # ---- knob presence, whole corpus and ax subset ----
    def count(name, subset):
        hit = []
        for r in subset:
            keys = [k for k in r["flat"] if k.split(".")[-1].split("[")[0] == name]
            if keys:
                hit.append((r["path"], keys[0], r["flat"][keys[0]]))
        return hit

    print("\n== knob presence (tracked corpus) ==")
    print(f"{'knob':32s} {'all':>4s} {'ax':>4s}  example dotted path / values")
    for name in LEAVES:
        ha, hx = count(name, recs), count(name, ax)
        ex = ha[0][1] if ha else "-"
        vals = sorted({str(v[2]) for v in hx})[:6]
        print(f"{name:32s} {len(ha):4d} {len(hx):4d}  {ex}  {vals}")

    # ---- ax-only value distributions for the flow-relevant keys ----
    print("\n== ax subset: value distribution ==")
    for key in ("basic.streaming", "basic.collision", "basic.units",
                "module.porous_media", "module.temperature", "flowProperties.eos",
                "flowProperties.bodyForceFullWeight", "basic.dragSeedCompensation",
                "basic.darcyExactIntegrator", "basic.wallMassProjection", "basic.ibm",
                "porousMedia.model", "flowProperties.eqSplit", "flowProperties.gasState.sourceDensity"):
        vals = {}
        for r in ax:
            if key in r["flat"]:
                vals[str(r["flat"][key])] = vals.get(str(r["flat"][key]), 0) + 1
            elif key.startswith("basic.") and key in ("basic.streaming", "basic.dragSeedCompensation",
                                                      "basic.darcyExactIntegrator", "basic.wallMassProjection"):
                vals["<absent>"] = vals.get("<absent>", 0) + 1
        if vals:
            print(f"{key:42s} {dict(sorted(vals.items(), key=lambda kv: -kv[1]))}")

    # ---- which ax files touch porous cobble ----
    print("\n== ax configs with module.porous_media present ==")
    poro = [r for r in ax if "module.porous_media" in r["flat"]]
    print(f"count: {len(poro)}  values: {sorted({str(r['flat']['module.porous_media']) for r in poro})}")
    for r in poro[:10]:
        print("   ", r["path"])

    # ---- which ax files declare an IBM body ----
    print("\n== ax configs with basic.ibm ==")
    ibm = [r for r in ax if "basic.ibm" in r["flat"]]
    print(f"count: {len(ibm)}")
    for r in ibm:
        print(f"   {r['path']}  ibm={r['flat']['basic.ibm']}")

    # ---- solid-zone porousModel ----
    print("\n== ax configs with initialCondition.solid.<zone>.porousModel ==")
    for r in ax:
        zones = sorted({k.split(".")[2] for k in r["flat"]
                        if k.startswith("initialCondition.solid.") and k.split(".")[-1] == "porousModel"})
        if zones:
            print(f"   {r['path']}  zones={zones}  models={[r['flat'][f'initialCondition.solid.{z}.porousModel'] for z in zones]}")

    # ---- structural dumps for the first ax config ----
    if ax:
        r = ax[0]
        print(f"\n== structural dump: {r['path']} ==")
        for k in sorted(r["flat"]):
            if k.startswith(("boundaryCondition", "initialCondition.solid", "geometry", "flowProperties")):
                print(f"   {k} = {r['flat'][k]}")


if __name__ == "__main__":
    main()
