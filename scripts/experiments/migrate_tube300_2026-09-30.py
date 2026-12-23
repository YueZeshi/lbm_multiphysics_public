"""Migrate every particle-pyrolysis case to the 300 mm tube (user ruling): axial extent -> 0.300 m, particle sphere centered at z = 0.150,
sampling point locations moved to the particle center.  ruamel round-trip
preserves comments/ordering.  Idempotent."""
import glob

from ruamel.yaml import YAML

yaml = YAML()
yaml.preserve_quotes = True
yaml.width = 4096

TUBE = 0.300
ZC = 0.150

changed, skipped = [], []
for path in sorted(glob.glob("configs/*.yaml")):
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if "wood_particle" not in text:
        continue
    cfg = yaml.load(text)
    basic = cfg.get("basic") or {}
    dim = int(basic.get("dimension", 2))
    ax_sym = bool(basic.get("axisym", False))
    sc = cfg.get("spaceControl") or {}
    geo = sc.get("geometry")
    if geo is None:
        skipped.append((path, "no geometry"))
        continue
    geo = list(geo)
    old_geo = list(geo)
    geo[-1] = TUBE                                   # axial is the last entry
    sc["geometry"] = geo

    geom = cfg.get("geometry") or {}
    wp = geom.get("wood_particle")
    center_note = ""
    if wp is not None and wp.get("center") is not None:
        c = list(wp["center"])
        old_c = list(c)
        # GEO/_volume_fraction.py:286 — ax reads z from center[1] (second
        # entry, dead third); Cartesian reads the last entry as z.
        c[1 if (ax_sym or dim == 2) else 2] = ZC
        wp["center"] = c
        center_note = f"center {old_c}->{c}"

    moved = []
    smp = cfg.get("sampling") or {}
    for item in smp.get("items") or []:
        loc = item.get("location")
        if loc is not None:
            loc[-1] = ZC
            moved.append(list(loc))

    with open(path, "w", encoding="utf-8", newline="") as fh:
        yaml.dump(cfg, fh)
    changed.append((path, f"geo {old_geo}->{geo} {center_note} "
                          f"probes->{moved[:1]}{'…' if len(moved) > 1 else ''}"))

for path, note in changed:
    print(f"MIGRATED {path}: {note}")
for path, why in skipped:
    print(f"SKIPPED  {path}: {why}")
print(f"\n{len(changed)} migrated, {len(skipped)} skipped")
