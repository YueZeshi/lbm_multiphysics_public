# -*- coding: utf-8 -*-
"""Build the six-temperature P7-caliber family from the T* kt configs.

Per level (633/688/736/783/831/879): take configs/park_macro_ax_m3_T<level>_..._kt.yaml
(688 falls back to the 688 kt base), apply the P7a deltas:
  1. porousModel: darcy -> darcy-high ; darcy: 2.5e6 -> 6.0e10
  2. thermalPropertiesSolid.thermalDiff: constant -> derived
  3. TS_surface/TF_surface probes -> [0, 0.1627]
  4. output paths -> *_p7fam
Each level keeps its own DT family (cold 5e-3 / hot 1.5e-3, per campaign §3) and
endTime (1500/1200/800/600/600/500).
"""
from pathlib import Path

ROOT = Path(r"D:\yzs\lbm\configs")
LEVELS = [633, 688, 736, 783, 831, 879]

HEADER = """# ============================================================================
# P7 family leg : P7a caliber at furnace level {lvl} K.
# Base = park_macro_ax_m3_T{lvl}_asphere_dry_ofgeom_h300_kt (campaign family,
# single knob = furnace setpoints). P7a deltas applied:
#   1. porousModel: darcy -> darcy-high ; darcy: 2.5e6 -> 6.0e10 (Zuk D_c)
#   2. thermalPropertiesSolid.thermalDiff: constant 1.6534e-7 -> derived
#      (skeletal mixture caliber, b40ab751: the constant ran 1.67x fast)
#   3. TS_surface/TF_surface probes moved to the sphere top [0, 0.1627]
# Anchors target: data/reference/park_macro_tga/anchors.csv level {lvl} K.
# ============================================================================

"""

for lvl in LEVELS:
    if lvl == 688:
        src = ROOT / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
    else:
        src = ROOT / f"park_macro_ax_m3_T{lvl}_asphere_dry_ofgeom_h300_kt.yaml"
    t = src.read_text(encoding="utf-8")

    t = HEADER.format(lvl=lvl) + t

    # name
    old_name = src.stem.replace("park_macro_ax_m3_", "")
    t = t.replace(
        f"  name: {src.stem}",
        f"  name: {src.stem}_p7fam")

    # lane + coefficient
    old_poro = """    porousModel: darcy
"""
    assert old_poro in t, f"porousModel block not found in {src.name}"
    t = t.replace(old_poro, """    porousModel: darcy-high     # P7 family: stable large-Darcy lane
""", 1)
    old_dc = "      darcy: 2.5e6"
    assert old_dc in t, f"darcy value not found in {src.name}"
    t = t.replace(old_dc, "      darcy: 6.0e10             # P7 family: Zuk Table D_c", 1)

    # solid alpha
    old_td = """  thermalDiff:
    type: constant
    value: 1.6534391534391534e-07 # 参考值（wood 锚定）；传输容量走 mixture
"""
    if old_td not in t:
        # T-family files may have the same block without the trailing comment
        old_td = """  thermalDiff:
    type: constant
    value: 1.6534391534391534e-07
"""
    assert old_td in t, f"solid thermalDiff block not found in {src.name}"
    t = t.replace(old_td, """  thermalDiff:
    type: derived               # P7 family: skeletal mixture caliber (k/(rho*cp))
""", 1)

    # probes: T-family files use [0.0, 0.162] (near-sphere-top already);
    # 688 kt base uses [0.0, 0.15]. Normalize both to 0.1627 (25.7.2 caliber).
    import re as _re
    pat_ts = r"(name: TS_surface\n    location: \[0\.0, )0\.1[56]\d*\]"
    pat_tf = r"(name: TF_surface\n    location: \[0\.0, )0\.1[56]\d*\]"
    t, n1 = _re.subn(pat_ts, r"\g<1>0.1627]   # P7 family: sphere-top full-solid cell", t)
    t, n2 = _re.subn(pat_tf, r"\g<1>0.1627]   # P7 family: sphere-top", t)
    assert n1 == 1 and n2 == 1, f"probe patch counts {n1}/{n2} on {src.name}"

    # outputs — with MANDATORY hit-count assertions (the 10-08 overwrite incident:
    # three silent path-substitution misses in one day; every replace must prove
    # it fired exactly once or the generator aborts before writing).
    # Path basenames are DISCOVERED from the source file (the old guess
    # 'vtk_' + stem-minus-prefix produced 'vtk_T633...' but the real files say
    # 'vtk_axT633...' — that exact miss caused the sampling-dir overwrite).
    import re as _re2
    vtk_old = _re2.search(r"path: (vtk_\S+)", t).group(1)
    ckpt_old = _re2.search(r"path: (ckpt_\S+)", t).group(1)
    snap_old = _re2.search(r"path: (snap_\S+)", t).group(1)
    samp_old = _re2.search(r"output_dir: (sampling_\S+)", t).group(1)
    subs = [
        (f"    path: {vtk_old}", f"    path: vtk_p7fam_T{lvl}"),
        (f"    path: {ckpt_old}", f"    path: ckpt_p7fam_T{lvl}"),
        (f"    path: {snap_old}", f"    path: snap_p7fam_T{lvl}.yaml"),
        (f"  output_dir: {samp_old}", f"  output_dir: sampling_p7fam_T{lvl}"),
    ]
    for old, new in subs:
        n = t.count(old)
        assert n == 1, (f"path substitution hit {n}x (need exactly 1) on "
                        f"{src.name}: {old!r} — fix the prefix derivation, "
                        f"do NOT write the config")
        t = t.replace(old, new, 1)
    # name too
    old_name = f"  name: {src.stem}"
    n = t.count(old_name)
    assert n == 1, f"name substitution hit {n}x on {src.name}"
    t = t.replace(old_name, f"  name: {src.stem}_p7fam", 1)

    dst = ROOT / f"park_macro_ax_m3_T{lvl}_asphere_dry_ofgeom_h300_kt_p7fam.yaml"
    dst.write_text(t, encoding="utf-8")
    print("wrote", dst.name)
