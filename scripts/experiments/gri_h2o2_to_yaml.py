"""Convert the GRI-Mech 3.0 H2/O2 submechanism (cantera h2o2.yaml) into the
LBM app's chemicalProperties YAML fragment (NASA7 species + elementary
reactions), and save it next to the dev2d suite.

Conversions:
- Ea: cal/mol -> J/mol (x4184, file units block says cal/mol)
- A:  file concentrations mol/cm^3 -> SI mol/m^3: A_SI = A_ck * 1e6^(1-n)
      with n = sum of reactant stoichiometric coefficients (order)
- three-body "… + M" replaced by the explicit N2 chaperon (N2 efficiency
  1.0 by definition of the default; valid for N2-dominated mixtures)
- falloff reaction (2 OH (+M)) dropped: no pressure dependence in the engine
- forward direction only (<=> modeled as =>): documented irreversible
  approximation; the reverse branch is neglected (flame-T oxidation is
  forward-dominated; equilibrium composition will read slightly rich in
  products/T)
- all reactions emitted with kinetics: elementary and NO deltaH key
  (fixDH=False -> reaction heat from the NASA7 species enthalpies)

Usage:
    python scripts/experiments/gri_h2o2_to_yaml.py /tmp/h2o2.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

import ruamel.yaml

REPO = Path(__file__).resolve().parents[2]
CAL2J = 4.184  # cal/mol -> J/mol (GRI file units: activation-energy cal/mol)
KEEP = ["H2", "H", "O", "O2", "OH", "H2O", "HO2", "H2O2", "N2"]


def order_of(equation_reactants: str) -> int:
    n = 0
    for term in equation_reactants.split("+"):
        parts = term.strip().split()
        n += int(float(parts[0])) if len(parts) == 2 else 1
    return n


def main(src: str) -> None:
    yp = ruamel.yaml.YAML(typ="safe")
    with open(src, encoding="utf-8") as f:
        mech = yp.load(f)

    out_species = []
    mmass = {"H2": 2.016, "H": 1.008, "O": 15.999, "O2": 31.998,
             "OH": 17.007, "H2O": 18.015, "HO2": 33.006, "H2O2": 34.014,
             "N2": 28.014}
    for sp in mech["species"]:
        if sp["name"] not in KEEP:
            continue
        thermo = sp["thermo"]
        out_species.append({
            sp["name"]: {
                "type": "fluid",
                "molemass": mmass[sp["name"]],
                "diffusitivity": {"type": "constant", "value": 1e-4},
                "thermodynamic": {
                    "type": "NASA7",
                    "Trange": thermo["temperature-ranges"],
                    "data": thermo["data"],
                },
            }
        })

    out_reactions = []
    dropped = []
    for rx in mech["reactions"]:
        eq = rx["equation"]
        if "M" in eq.split() or "(+M)" in eq:
            if rx.get("type") == "falloff":
                dropped.append(eq + " (falloff: no pressure dependence)")
                continue
            # explicit N2 chaperon, both sides (token-safe: no species
            # in this mechanism contains a standalone "M" token)
            eq = " ".join("N2" if p in ("M", "(+M)") else p for p in eq.split())
        side = eq.replace("<=>", "=>").split("=>")
        tokens = {t.strip().split()[-1] for side_ in side for t in side_.split("+")}
        if not tokens <= set(KEEP):
            dropped.append(eq + f" (species outside KEEP: {sorted(tokens - set(KEEP))})")
            continue
        rc = rx["rate-constant"]
        n = order_of(eq.split("<=>")[0].split("=>")[0])
        out_reactions.append({
            "equation": eq.replace("<=>", "=>"),
            "rate-constant": {
                "A": float(rc["A"]) * 1e6 ** (1 - n),
                "b": float(rc.get("b", 0.0)),
                "Ea": float(rc.get("Ea", 0.0)) * CAL2J,
            },
            "kinetics": "elementary",
        })

    fragment = {
        "chemicalProperties": {
            "type": "input",
            "diffusionForm": "concentration",
            "inertSpecie": "N2",
            "species": {k: v for s in out_species for k, v in s.items()},
            "reactions": out_reactions,
        },
        "_meta": {
            "source": "GRI-Mech 3.0 H2/O2 submechanism (cantera h2o2.yaml, ck2yaml)",
            "conversions": "Ea cal/mol->J/mol; A (cm3/mol)^(n-1)/s -> (m3/mol)^(n-1)/s",
            "dropped": dropped,
            "approximations": [
                "three-body M -> explicit N2 chaperon (efficiency 1.0)",
                "forward direction only (irreversible approximation)",
            ],
        },
    }

    dst = REPO / "benchmarks" / "dev2d" / "h2o2_gri_mech.yaml"
    yw = ruamel.yaml.YAML()
    yw.default_flow_style = None
    yw.indent(mapping=2, sequence=4, offset=2)
    with open(dst, "w", encoding="utf-8") as f:
        yw.dump(fragment, f)
    print(f"species: {len(out_species)}, reactions: {len(out_reactions)}"
          f", dropped: {len(dropped)} -> {dst}")
    for d in dropped:
        print(f"  dropped: {d}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/h2o2.yaml")
