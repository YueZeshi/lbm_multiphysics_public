"""Apply the PHYSICALLY CORRECT drying product to the biomass-pyrolysis configs.

WHAT IS WRONG TODAY.  Every one of the 66 configs carrying a `moisture => X` drying step routes
the evaporated water into an EXISTING gas species instead of into water vapour:

    59 configs : moisture => N2        (the Park macro-TGA family)
     7 configs : moisture => syngas    (the micro-TGA family)

N2 is also what those configs declare as `chemicalProperties.inertSpecie`.  A species declared
inert must have a zero net reaction coefficient, so for the 59 the drying step makes the
inert declaration false -- which is exactly what the mass-fraction guard refuses
(`config/_species_diffusion.py::_parse_inert_net_coefficient`).  Physically the water simply has
to leave as water: same molar mass on both sides (M = 18), and the reaction's own enthalpy is
already the latent heat of vaporisation (deltaH = 2 260 000 J/kg), so only the PRODUCT is wrong.

WHAT THIS DOES (line-level, comment-preserving -- these configs are hand-written and a YAML
round-trip would destroy every comment):

  1. `equation: moisture => N2|syngas`  ->  `equation: moisture => H2O`
  2. a new fluid species entry is inserted immediately AFTER the `moisture:` species block
     (which is the LAST species entry in all 66 files, so the insertion point is uniform):

        H2O:
          type: fluid
          molemass: 18
          diffusitivity:
            type: constant
            value: 1.15e-4

     The diffusivity is physical, not the family's 1e-5 placeholder: H2O-N2 by
     Fuller-Schettler-Giddings at the family's furnace temperature (T = 688 K, p = 1 atm),
     Sigma_v(H2O) = 12.7, Sigma_v(N2) = 17.9, M_AB = 21.95:

         D = 0.00143*T^1.75 / (p * sqrt(M_AB) * (Sigma_vA^(1/3) + Sigma_vB^(1/3))^2)
           = 0.00143 * 688^1.75 / (1 * 4.685 * 24.49) = 1.15 cm^2/s = 1.15e-4 m^2/s

     (An independent route -- the 300 K literature value 2.6e-5 scaled as T^1.75 -- gives
     1.1e-4, so the two agree.)  The tail/syngas entries' 1e-5 is left alone: for molecules of
     M ~ 100 that is the right order, whereas N2's own 1e-5 is low against its ~6e-5
     self-diffusion.  That inconsistency is registered, not silently swept.

  3. VERIFICATION, per file and before anything is written: reload the patched text, assert the
     drying product is H2O, the H2O species exists, and -- the point of the whole exercise --
     that `chemicalProperties.inertSpecie` appears in NO reaction equation.  Then ask the real
     loader (`config._species_diffusion.species_diffusion_form`) whether the file would ACCEPT
     `diffusionForm: mass_fraction`; the check happens on an in-memory copy of the dict and the
     form is never written back.

DRY LEGS ARE BIT-INERT: their moisture initial condition is 0.0, so the drying reaction never
fires and only the species inventory (and the ledger's species list) changes.  Proven by
canary, not argued -- see .
WET LEGS DO MOVE (that is the fix): their water now transports as water.

CHECKPOINT CONSEQUENCE (registered): the species COUNT changes (7 -> 8 in most files), and
checkpoints store species by name (`_io.py: data[f"specie_{name}_S"]`), so a restart from a
pre-fix checkpoint of a patched config is a different species set -- re-run instead of restarting.

Usage:
    python scripts/experiments/apply_drying_product_fix.py --check      # report only
    python scripts/experiments/apply_drying_product_fix.py --apply      # patch in place
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

DRY_EQUATION = re.compile(r"^\s*moisture\s*=>\s*(N2|syngas)\s*$")
ANY_DRY_LINE = re.compile(r"^(\s*)equation:\s*moisture\s*=>\s*(N2|syngas)\s*$", re.M)
MOIST_BLOCK = re.compile(r"^    moisture:\n(?:^      .*\n)+", re.M)

H2O_BLOCK = """    H2O:                        #: 干燥产物 = 水汽自己的组分（不再倒进 N2/syngas）.
      type: fluid
      molemass: 18              # 与固相 moisture 同为 18 ⇒ 质量 1:1，潜热仍由 D0 的 deltaH 承担.
      diffusitivity:
        type: constant
        value: 1.15e-4          # Fuller-Schettler-Giddings, H2O-N2 @688 K/1 atm.
"""


def _drying_reaction_names(txt: str) -> list[str]:
    """Names of reactions whose equation is exactly a moisture drying step.

    Parsed from YAML, NOT from a text regex: a comment or a docstring line that merely LOOKS
    like a drying reaction must not be patched (the first version of this tool did exactly
    that on `configs/studies/biomass_gasifier_2d.yaml`, whose reactions are gasifier chemistry
    while an unrelated line mentioned the drying step -- caught by the post-patch verification).
    """
    import yaml

    cfg = yaml.safe_load(txt) or {}
    chem = cfg.get("chemicalProperties") or {}
    names = []
    for idx, r in enumerate(chem.get("reactions") or []):
        if DRY_EQUATION.match(str(r.get("equation", ""))):
            names.append(str(r.get("name") or f"#{idx}"))
    return names


def patch_text(txt: str) -> tuple[str, str]:
    """Return (new_text, action) where action is 'patched(...)' | 'already' | 'no-drying'."""
    names = _drying_reaction_names(txt)
    if not names:
        return txt, "no-drying"
    out = txt
    changed = []
    for name in names:
        # locate THIS reaction's block in the text: from `- name: <name>` to the next `- name:`
        anchor = re.search(rf"^(\s*)- name:\s*{re.escape(name)}\s*$", out, re.M)
        if anchor is None:
            raise ValueError(f"reaction {name!r} found in YAML but not in text")
        tail = out[anchor.end():]
        nxt = re.search(r"^\s*- name:", tail, re.M)
        end = anchor.end() + (nxt.start() if nxt else len(tail))
        block = out[anchor.end():end]
        new_block, n = ANY_DRY_LINE.subn(
            lambda m: f"{m.group(1)}equation: moisture => H2O", block)
        if n == 0:
            raise ValueError(f"reaction {name!r}: drying equation not found inside its own block")
        out = out[: anchor.end()] + new_block + out[end:]
        changed.append(name)

    if "H2O" not in (yaml_species := _species_keys(out)):
        if not MOIST_BLOCK.search(out):
            raise ValueError("moisture species block not found where expected")
        out = MOIST_BLOCK.sub(lambda m: m.group(0) + H2O_BLOCK, out, count=1)
    return out, f"patched({'+'.join(changed)}; H2O {'present' if 'H2O' in yaml_species else 'added'})"


def _species_keys(txt: str) -> set[str]:
    import yaml

    chem = ((yaml.safe_load(txt) or {}).get("chemicalProperties") or {})
    return set((chem.get("species") or {}).keys())


def verify(text: str, path: Path) -> str:
    """Reload the patched text and check the contract.  Returns a one-line verdict."""
    import yaml

    cfg = yaml.safe_load(text)
    chem = cfg.get("chemicalProperties") or {}
    eqs = [r.get("equation", "") for r in (chem.get("reactions") or [])]
    assert any("moisture => H2O" in e for e in eqs), f"{path}: drying product is not H2O"
    assert "H2O" in (chem.get("species") or {}), f"{path}: H2O species missing"
    inert = chem.get("inertSpecie")
    assert inert, f"{path}: no inertSpecie declared"
    assert not any(inert in e for e in eqs), f"{path}: inertSpecie {inert!r} still reacts"

    from LBM.config._species_diffusion import species_diffusion_form

    probe = {**cfg, "chemicalProperties": {**chem, "diffusionForm": "mass_fraction"}}
    try:
        got = species_diffusion_form(probe)
    except Exception as exc:                      # cantera-typed configs, or a real refusal
        return f"inert={inert} OK, mass_fraction probe: {type(exc).__name__}"
    return f"inert={inert} OK, mass_fraction accepted as {got!r}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write the patches (default: report only)")
    ap.add_argument("--check", action="store_true", help="explicit report-only mode (the default)")
    args = ap.parse_args()

    files = sorted(Path("configs").rglob("*.yaml"))
    hit = 0
    for p in files:
        txt = p.read_text(encoding="utf-8")
        new, action = patch_text(txt)
        if action == "no-drying":
            continue
        hit += 1
        verdict = verify(new, p)
        print(f"{action:<24} {str(p):<70} {verdict}")
        if args.apply and action.startswith("patched"):
            p.write_text(new, encoding="utf-8")
    print(f"\n[scan] {hit} configs carry a drying step (scanned {len(files)} yaml files)")
    if hit == 0:
        print("[scan] NO TEETH: no drying step found -- refusing to report success")
        return 1
    print("[scan] " + ("APPLIED" if args.apply else "dry run (--check); nothing written"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
