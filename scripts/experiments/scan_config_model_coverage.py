"""Which config files can reach the code that the ax -> 2D/3D migration changed?

The three migrated fixes all sit on paths that a *model selection* has to reach:

  #5  ``Specie`` MRO (mirror of LBM3D audit H1) -- species whose diffusivity is
      not ``constant`` used to resolve ``diff_coefficient`` on the model-free
      ``ScalarField`` and silently run at whatever ``_D_phys`` the last setter
      left behind (``set_specie_diff_Schmidt`` never touches it, so: zero).
  #6  scalar MRT flux moments (mirror of LBM3D audit H3) -- ``mrt_collide_D2Q5``
      relaxed m1/m2 with the rate baked once at ``_init_mrt_rates()`` instead of
      the cell's own ``1/tau``.  Only reachable under ``collision: mrt``.
  #7  ``thermalPropertiesSolid.shapeFactor`` -- one name, two storages; the
      gas-solid exchange term multiplied by a permanently-1.0 twin.  Now 2D-only
      with an explicit ``NotImplementedError`` from the shared mixin elsewhere.

So the neutrality question is answerable from the corpus: count the configs that
select each of those paths.  A bucket that is empty means no archived number in
``configs/`` can move, and the bit-level work only has to cover the non-empty
ones (which #6 additionally handles by making CONSTANT fields keep the baked
table through ``_mrt_local_flux_rate``).

This walks the YAML structurally rather than grepping, because ``type:`` is
overloaded across BC, output, geometry and property sections in these files -- a
text search counts 446 ``type: none`` and calls that diffusivity coverage.

Usage
-----
    python scripts/experiments/scan_config_model_coverage.py
    python scripts/experiments/scan_config_model_coverage.py --list
"""
from __future__ import annotations

import argparse
import collections
import pathlib
import sys

import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]
CORPORA = ("configs", "examples", "src/LBM/config")
SKIP_DIRS = {".git", ".venv", "_tmp", "tmp", "result", "node_modules", "dist", "build"}

# property section -> the model types that are NOT the constant/side-channel one
SENSITIVE = {
    "thermalDiff": {"Prandtl", "derived", "polynomial", "mixture"},
    "diffusivity": {"Schmidt", "polynomial", "mixture"},
    "conductivity": {"polynomial", "mixture"},
    "capacity": {"polynomial", "NASA7", "mixture"},
}


def yaml_files() -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for corpus in CORPORA:
        root = REPO / corpus
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.y*ml")):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            out.append(p)
    return out


def walk(node: object, prefix: str = "") -> list[tuple[str, object]]:
    """(path, value) for every mapping value in the document."""
    out: list[tuple[str, object]] = []
    if isinstance(node, dict):
        for k, v in node.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            out.append((path, v))
            out += walk(v, path)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out += walk(v, f"{prefix}[{i}]")
    return out


def classify(path: pathlib.Path) -> dict[str, list[str]]:
    rel = str(path.relative_to(REPO)).replace("\\", "/")
    try:
        docs = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
    except Exception as exc:  # noqa: BLE001 - corpus scan must not die on one file
        return {"unparsable": [f"{rel}: {type(exc).__name__}"]}
    found: dict[str, list[str]] = {}
    model_hits = 0
    is_mrt = False
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        basic = doc.get("basic") or {}
        dims = f"dim={basic.get('dimension')}"
        if basic.get("axisym"):
            dims += "+axisym"
        collision = str(basic.get("collision", "bgk")).lower()
        flat = walk(doc)
        # #7: shapeFactor written by the loader for any thermal-solid case
        for p, v in flat:
            if p.endswith(".shapeFactor") and isinstance(v, (int, float)) and v != 1.0:
                found.setdefault("shape_factor", []).append(f"{rel} [{dims}] {p}={v}")
        # model selection for the scalars
        for p, v in flat:
            leaf = p.rsplit(".", 1)[-1]
            if leaf in SENSITIVE and isinstance(v, dict):
                t = str(v.get("type", ""))
                if t in SENSITIVE[leaf]:
                    model_hits += 1
                    tag = "species_model" if p.startswith("chemicalProperties") else "thermal_model"
                    if leaf in ("conductivity", "capacity"):
                        tag = "property_model"
                    found.setdefault(tag, []).append(f"{rel} [{dims}/{collision}] {p}.type={t}")
        if collision == "mrt":
            is_mrt = True
            found.setdefault("mrt", []).append(f"{rel} [{dims}]")
    # #6's blast radius is the intersection: MRT *and* a non-CONSTANT property
    if is_mrt and model_hits:
        found.setdefault("mrt_and_nonconstant", []).append(rel)
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Count configs that reach the migrated code paths.")
    ap.add_argument("--list", action="store_true", help="print every hit, not just counts")
    args = ap.parse_args(argv)

    files = yaml_files()
    buckets: dict[str, list[str]] = collections.defaultdict(list)
    for f in files:
        for tag, hits in classify(f).items():
            buckets[tag] += hits

    print(f"{len(files)} config file(s) scanned under {', '.join(CORPORA)}")
    print("(scratch trees _tmp/ and tmp/ excluded)")
    print()
    order = [
        "shape_factor",
        "species_model",
        "thermal_model",
        "property_model",
        "mrt",
        "mrt_and_nonconstant",
        "unparsable",
    ]
    for tag in order:
        hits = buckets.get(tag, [])
        print(f"{tag:20s} {len(hits):4d} hit(s)")
        if args.list:
            for h in sorted(set(hits)):
                print(f"    {h}")
    print()
    print("What each bucket means for the migration (read the counts, not this prose):")
    print("  shape_factor       : >0 means a config passes a non-unity factor to")
    print("                       set_solid_shape_factor; 0 => the new 3D/ax")
    print("                       NotImplementedError has no tracked trigger, so")
    print("                       the fix can only change behaviour for new cases.")
    print("  species_model      : >0 means a species diffusivity was silently")
    print("                       dropped (#5) in that config before this tree.")
    print("  thermal_model      : TF/TS non-CONSTANT models.  Under BGK these were")
    print("                       already honoured per cell, so this bucket is")
    print("                       neutral for #6 on its own.")
    print("  property_model     : conductivity/capacity non-CONSTANT (same reading).")
    print("  mrt                : configs that reach mrt_collide_D2Q5 at all.")
    print("  mrt_and_nonconstant: the intersection -- the only configs whose")
    print("                       archived numbers #6 can move.  It is 0 iff every")
    print("                       MRT leg is CONSTANT, which is what makes the")
    print("                       bit-reproducible-CONSTANT branch sufficient.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
