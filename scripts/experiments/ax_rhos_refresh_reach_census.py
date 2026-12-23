"""ax_rhos_refresh_reach_census.py -- STATIC blast radius of the rhos reach fix.

The fix seeds `_evo_mask` with the solid envelope whenever a config declares no
evolution zone, so `rhos` starts tracking Σ(solid FIX) on EVERY such leg.  The
arm is safe only where a solid species exists: the kernel's `rho_sol` loop is
`sum over sp_fix_is_solid[k]`, and a config with a porous solid but no
`type: solid` species would have `rho_sol == 0` on every cell -- i.e.
`self.rhos[i, j] = 0` inside the envelope, and the three solid-side heat books
(LTNE exchange / reaction heat / birth enthalpy) divide by `cp·rhos`.  That is
the A4/A9 "a declared key that silently does nothing" family pointed the other
way, and it must be REFUSED loudly, not run.

This census therefore splits the ax corpus into three buckets and prints the
count that actually matters: configs that the newly-armed refresh would now
touch, and among them any that have no solid species to sum.  Zero JIT, pure
YAML -- no solver is constructed.
"""
import sys
from pathlib import Path

try:
    from ruamel.yaml import YAML
except ImportError:  # pragma: no cover
    print("ruamel.yaml missing")
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs"


def _solid_specie_names(cfg):
    spp = ((cfg.get("chemicalProperties") or {}).get("species")) or {}
    out = []
    if isinstance(spp, dict):
        for name, entry in spp.items():
            if not isinstance(entry, dict):
                continue
            if entry.get("state", entry.get("type")) == "solid":
                out.append(name)
    return out


def _declares_evolution_zone(cfg):
    sol = (cfg.get("initialCondition") or {}).get("solid") or {}
    for v in (sol.get("particle") or {}).values() if isinstance(sol.get("particle"), dict) else []:
        if isinstance(v, dict):
            if v.get("porosityEvolution") or v.get("darcyUdf"):
                return True
    return False


def _is_ax(cfg):
    basic = cfg.get("basic") or {}
    if basic.get("dimension") == 2 and basic.get("arch", "cpu") == "cpu":
        pass
    return str(basic.get("name", "")).startswith(("ax", "ofax", "of3d")) or \
        (cfg.get("meta") or {}).get("format") == "ax"


def _module_flags(cfg):
    mod = cfg.get("module") or {}
    return (bool(mod.get("temperature")), bool(mod.get("radiation")),
            bool(mod.get("chemistry")))


def _is_ax(cfg):
    basic = cfg.get("basic") or {}
    if basic.get("axisym") is True:
        return True
    if basic.get("axisym") is False:
        return False
    return False  # 3D slabs carry axisym=None/False


def main() -> int:
    n_cfg = n_solid_geom = n_newly_armed = n_no_solid_specie = 0
    risky = []
    risky_thermal_ax = []
    newly = []
    for path in sorted(CFG.glob("*.yaml")):
        try:
            cfg = YAML(typ="safe").load(open(path, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(cfg, dict):
            continue
        sol = (cfg.get("initialCondition") or {}).get("solid")
        if not isinstance(sol, dict) or not sol:
            continue
        n_cfg += 1
        if sol.get("zone") or sol.get("particle"):
            n_solid_geom += 1
        if _declares_evolution_zone(cfg):
            continue  # already scoped: the fix no-ops there
        newly.append(path.name)
        n_newly_armed += 1
        if not _solid_specie_names(cfg):
            n_no_solid_specie += 1
            thermal, _rad, _chem = _module_flags(cfg)
            ax = _is_ax(cfg)
            if ax and thermal:
                # THE only shape where the no-solid-specie guard actually
                # changes an outcome: rhos is seeded (temperature is on) and
                # there is nothing to sum back.
                risky_thermal_ax.append(path.name)
            else:
                risky.append(path.name)

    print(f"configs declaring initialCondition.solid : {n_cfg}")
    print(f"  ... with a solid section               : {n_solid_geom}")
    print(f"  declaring NO evolution zone (newly armed by the fix): {n_newly_armed}")
    print(f"  ... AND carrying at least one `type: solid` specie  : {n_newly_armed - n_no_solid_specie}")
    print(f"  ... AND carrying NO solid specie                    : {n_no_solid_specie}")
    print(f"      of those, ax+temperature (the guard actually bites): "
          f"{len(risky_thermal_ax)}")
    for name in risky_thermal_ax:
        print(f"   BITE: {name}")
    print(f"      of those, inert for the guard (temperature/3D)   : {len(risky)}")
    for name in risky:
        print(f"   inert: {name}")
    print("CENSUS DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
