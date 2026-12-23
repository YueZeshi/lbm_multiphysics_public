#!/usr/bin/env python
"""Park Eq.15 emissivity propagation (user ruling: 反射率全部修复成文献值).

Why this is not a find-and-replace

The repository carried TWO unfaithful emissivity mechanisms at once:

* a scalar `emissivity: 0.6` on 124 particle zones -- `4c9c4ad9` already judged it
  "no cited source, implicitly compensated the too-fast heating" and fixed the
  PARENT config to 0.9, but the correction never propagated to the child legs
  (AGENTS §25.5).  28 more zones carry that half-fix (0.9).
* `emissivityUdf: "0.6 + 0.32*..."` on 52 zones -- a Park-*shaped* ramp anchored on
  the same unsourced 0.6, i.e. the compensation baked into the ramp itself.

Park's statement (Table 7 + Eq.15) is eps = 0.7 below 450 K rising linearly to
eps_c = 0.92 above 550 K.  That single expression is what this script installs.
The consequence is not cosmetic: at these legs' surface temperatures (550-700 K) it
is a x1.53 change of the radiative coupling, and the h300 six-temperature sweep
( §7) already measured it -- te10 -13/-14 %
(toward OpenFOAM) while T_eff goes +2.7...+5.4 K hotter (yield away from both OF and
Park).  Faithfulness first, so the archived numbers get re-run rather than defended.

Three buckets, decided by the RADIATION CALIBER rather than by the value

A.  ax, surface-deposit口径 (surfaceAreaMode analyticSphere | strictGeometry |
    volumetricSV | absent/auto) -- Park Eq.14 is a surface flux and eps multiplies it
    directly.  The ax kernel evaluates eps(T) at the point of use
    (`LBM_ax/_step_sources.py::_emissivity_local`), so the UDF alone is enough and the
    stale scalar must go (keeping both invites a reader to think 0.6 still applies).
A2. 2D/3D, same口径 -- these refresh the `TS.emissivity` FIELD each step and the
    refresh only rewrites cells the scalar already seeded > 0 (that mask IS the
    surface-deposition mask).  Deleting the scalar there would leave eps = 0 and
    switch radiation off silently, so the seed stays: `emissivity: 0.7` (eps_w, a
    faithful value, not a dummy) alongside the ramp.  The shared path now raises if
    the UDF is armed on an unseeded field -- gate: tests/core/test_emissivity_udf_seed_guard.py.
B.  Zuk border-layer口径 (`radiationProperties.absorptionLayerThickness`) -- Eq.20
    uses ONE a_s for emission and absorption, so Kirchhoff already folded eps into a_s
    (the `_bl_e1_dry` legs ship 1.0 for exactly this reason).  Installing the ramp here
    counts eps twice => eps = 1.0, scalar, no UDF.

Out of scope on purpose: the `thin_layer_tube` family's wall / plate / plug / wool /
biomass zones and the `sample` zones of dc6e4 / dc6e6 / park_micro_tga -- different
materials (steel tube, ceramic plate, insulation wool) with plausible declared values,
not the unsourced 0.6 placeholder.  Rewriting those to a wood/char law would itself be
unphysical; they are listed in the report instead.

TEXT SURGERY, not ruamel round-trip: `migrate_yaml_units_si.py` chose this for the same
reason -- a YAML round-tripper reflows `key      :` alignment AND silently drops comment
blocks attached to a deleted key (measured here: 2 files lost non-emissivity comments and
2 re-wrapped an `author:` scalar).  Only the emissivity lines of one zone are touched.

Idempotent; prints a plan by default, writes only with --apply.

    .venv/Scripts/python.exe scripts/experiments/migrate_emissivity_park_eq15.py
    .venv/Scripts/python.exe scripts/experiments/migrate_emissivity_park_eq15.py --apply
"""
from __future__ import annotations

import argparse
import glob
import pathlib
import re

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]

# Park Table 7 (eps_w 0.7 / eps_c 0.92) + Eq.15's linear 450->550 K ramp.
EQ15 = "0.7 + 0.22*min(max((T-450)/100,0),1)"
SEEDED_EPS_W = 0.7
BORDER_EPS = 1.0
SURFACE_MODES = ("analyticSphere", "strictGeometry", "volumetricSV", None)

NOTE_A = "# Park Table 7 + Eq.15: eps 0.7 (Ts<450K) -> 0.92 (Ts>550K); was an" \
         " unsourced 0.6 / a 0.6-anchored ramp"
NOTE_A2_SEED = "# seed for the 2D/3D TS.emissivity field refresh (eps_w, Park Table 7)"
NOTE_B = "# Zuk Eq.20 uses one a_s for emission AND absorption => Kirchhoff folded eps" \
         " into a_s; literal reproduction is eps = 1.0"

KEY_RE = re.compile(r"^(\s*)(emissivity|emissivityUdf)\s*:(.*)$")


def particle_zone(cfg):
    solid = (cfg.get("initialCondition") or {}).get("solid")
    if not isinstance(solid, dict):
        return None
    zone = solid.get("particle")
    return zone if isinstance(zone, dict) else None


def classify(cfg) -> tuple[str | None, str]:
    """Which treatment this config needs, from the parsed data (never from text)."""
    rad = cfg.get("radiationProperties") or {}
    if not isinstance(rad, dict) or not rad:
        return None, "no radiationProperties section"
    zone = particle_zone(cfg)
    if zone is None:
        return None, "no particle zone"
    has_scalar, has_udf = "emissivity" in zone, "emissivityUdf" in zone
    is_ax = bool((cfg.get("basic") or {}).get("axisym"))
    if "absorptionLayerThickness" in rad:
        if has_udf:
            return "B", "border-layer口径 carrying a surface ramp (counts eps twice)"
        if has_scalar and float(zone["emissivity"]) != BORDER_EPS:
            return "B", f"border-layer口径 with eps={zone['emissivity']}"
        return None, "border-layer already eps=1.0"
    mode = rad.get("surfaceAreaMode")
    if mode not in SURFACE_MODES:
        return None, f"unhandled surfaceAreaMode={mode!r}"
    if has_udf and str(zone["emissivityUdf"]).strip() == EQ15 and (
            not has_scalar or (not is_ax and float(zone["emissivity"]) == SEEDED_EPS_W)):
        return None, "already Eq.15"
    if has_udf or has_scalar:
        return ("A" if is_ax else "A2"), (
            f"udf={str(zone['emissivityUdf'])[:30]!r}" if has_udf
            else f"scalar eps={zone.get('emissivity')}")
    if (cfg.get("module") or {}).get("radiation"):
        return ("C" if is_ax else "C2"), "radiation armed, eps inherited from the library default"
    return None, "radiation off and no eps declared"


def other_zone_names(cfg) -> list[str]:
    solid = (cfg.get("initialCondition") or {}).get("solid")
    if not isinstance(solid, dict):
        return []
    return sorted(z for z, s in solid.items()
                  if isinstance(s, dict) and z != "particle"
                  and ("emissivity" in s or "emissivityUdf" in s))


def particle_block(lines: list[str]) -> tuple[int, int, int] | None:
    """(start, end, indent) of the `particle:` mapping under initialCondition.solid.

    Matches the key exactly (geometry zones are named `wood_particle`, so an
    endswith/`in` test would grab the wrong block).
    """
    for i, ln in enumerate(lines):
        m = re.match(r"^(\s*)particle\s*:\s*$", ln)
        if not m:
            continue
        ind = len(m.group(1))
        j = i + 1
        while j < len(lines):
            s = lines[j]
            if s.strip() and not s.lstrip().startswith("#"):
                cur = len(s) - len(s.lstrip())
                if cur <= ind:
                    break
            j += 1
        return i, j, ind
    return None


def edit(path: pathlib.Path, bucket: str) -> int:
    """Rewrite only the particle zone's emissivity lines.  Returns the number of
    key lines replaced."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    blk = particle_block(lines)
    if blk is None:
        raise AssertionError(f"{path.name}: classified but has no particle: block")
    start, end, _ind = blk
    key_idx = [k for k in range(start, end) if KEY_RE.match(lines[k])]
    if not key_idx:
        raise AssertionError(f"{path.name}: bucket {bucket} but no emissivity key in block")
    indent = len(lines[key_idx[0]]) - len(lines[key_idx[0]].lstrip())
    pad = " " * indent

    if bucket == "B":
        new = [f"{pad}emissivity: {BORDER_EPS}\n", f"{pad}{NOTE_B}\n"]
    elif bucket == "A2":
        new = [f"{pad}emissivityUdf: \"{EQ15}\"\n", f"{pad}{NOTE_A}\n",
               f"{pad}emissivity: {SEEDED_EPS_W}\n", f"{pad}{NOTE_A2_SEED}\n"]
    else:  # A
        new = [f"{pad}emissivityUdf: \"{EQ15}\"\n", f"{pad}{NOTE_A}\n"]

    # Replace ONLY the key lines.  Comment blocks stay exactly where they are --
    # they may document other keys in the same zone, and a round-tripper that
    # deletes the key also deletes the comment attached to it (measured).
    first, drop = key_idx[0], set(key_idx)
    keep = [ln for k, ln in enumerate(lines) if not (first <= k < end and k in drop)]
    out = keep[:first] + new + keep[first:]
    path.write_text("".join(out), encoding="utf-8")
    return len(drop)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    paths = sorted(glob.glob(str(ROOT / "configs" / "**" / "*.yaml"), recursive=True))
    buckets = ("A", "A2", "B", "C", "C2")
    plan: dict[str, list[pathlib.Path]] = {b: [] for b in buckets}
    reasons: dict[pathlib.Path, str] = {}
    untouched: list[tuple[str, str]] = []
    other_zones: set[str] = set()
    failed: list[tuple[str, str]] = []

    for path in paths:
        p = pathlib.Path(path)
        try:
            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception as e:
            failed.append((p.name, str(e).splitlines()[0]))
            continue
        if not isinstance(cfg, dict):
            continue
        bucket, reason = classify(cfg)
        other_zones.update(other_zone_names(cfg))
        if bucket is None:
            untouched.append((p.name, reason))
        else:
            plan[bucket].append(p)
            reasons[p] = reason

    print(f"configs scanned                         : {len(paths)}")
    print(f"bucket A   ax  -> Eq.15 ramp            : {len(plan['A'])}")
    print(f"bucket A2  2D/3D -> ramp + eps_w seed   : {len(plan['A2'])}")
    print(f"bucket B   border-layer -> eps = 1.0    : {len(plan['B'])}")
    print(f"bucket C/C2 eps undeclared (radiation on): "
          f"{len(plan['C']) + len(plan['C2'])}")
    print(f"untouched                               : {len(untouched)}")
    if failed:
        print(f"PARSE FAILURES (never touched)          : {len(failed)}")
        for name, err in failed:
            print(f"    {name}: {err}")
    print(f"other-material zones with their own eps (OUT OF SCOPE): {sorted(other_zones)}")
    if args.verbose:
        for b in buckets:
            for p in plan[b]:
                print(f"  [{b}] {p.name}: {reasons[p]}")
    if plan["C"] or plan["C2"]:
        print("\nbucket C needs an INSERT (these zones carry no emissivity key at all);"
              " this script edits existing keys only -- handle C explicitly.")
        return 2
    if not args.apply:
        print("\ndry run -- nothing written.  Re-run with --apply.")
        return 0

    total = 0
    for b in buckets:
        for p in plan[b]:
            total += edit(p, b)
    print(f"\napplied: {sum(len(v) for v in plan.values())} files, "
          f"{total} emissivity key lines replaced")

    residual = []
    for path in paths:
        p = pathlib.Path(path)
        try:
            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(cfg, dict):
            b, _ = classify(cfg)
            if b is not None:
                residual.append((p.name, b))
    print(f"convergence check (re-classify): {len(residual)} residual"
          + (f" -> {residual[:5]}" if residual else "  OK"))
    return 1 if residual else 0


if __name__ == "__main__":
    raise SystemExit(main())
