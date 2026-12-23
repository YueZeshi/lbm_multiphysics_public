"""Role:    Compare the Arrhenius rates of the two reaction networks used in the
         Park3 six-temperature scan (model-3 aligned vs Park 2010 Table 10).

Callers: hand-invoked; feeds tests/docs/experiments/park6_tscan_2026-10-30.

Why:    provide a transparent calculation of the supplied Arrhenius parameters;
         these input-rate comparisons do not explain cross-temperature solver results.
         Pure Arrhenius arithmetic, no solver involved.
"""

import json
from pathlib import Path

R_GAS = 8.314441
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests/docs/experiments/park6_tscan_2026-10-30" / "kinetics_compare.json"

TEMPS = (633.0, 688.0, 736.0, 783.0, 831.0, 879.0)

# Park 2010 Table 10 (published A), mol/m^3/s Arrhenius with T in K.
PARK6 = {
    "R1_wood_to_tar": (1.08e10, 148000.0),
    "R2_wood_to_syngas": (4.38e9, 152700.0),
    "R3_wood_to_intermediate": (3.75e6, 111700.0),
    "R4_intermediate_to_char": (1.38e10, 161000.0),
    "R5_tar_to_char": (1.0e5, 108000.0),
    "R6_tar_to_syngas": (4.28e6, 108000.0),
}

# OF-aligned model-3 (Ta = Ea/R rounded by the OF deck), used as the baseline.
MODEL3 = {
    "M1_wood_to_tar": (2.0e10, 147997.0498),
    "M2_wood_to_intermediate": (2.51e7, 116402.174),
    "M3_intermediate_to_char_syngas": (1.38e10, 157974.379),
}


def rate(constants, temp):
    return sum(a * 2.718281828459045 ** (-ea / (R_GAS * temp)) for a, ea in constants.values())


def wood_rate(block):
    return {name: (a, ea) for name, (a, ea) in block.items() if "wood" in name}


def main():
    rows = []
    for temp in TEMPS:
        park6_wood = wood_rate(PARK6)
        m3_wood = wood_rate(MODEL3)
        row = {
            "furnace_K": temp,
            "park6_wood_1_s": rate(park6_wood, temp),
            "m3_wood_1_s": rate(m3_wood, temp),
            "ratio_park6_over_m3": rate(park6_wood, temp) / rate(m3_wood, temp),
            "park6_intermediate_1_s": rate({"R4": PARK6["R4_intermediate_to_char"]}, temp),
            "m3_intermediate_1_s": rate(
                {"M3": MODEL3["M3_intermediate_to_char_syngas"]}, temp
            ),
            "park6_tar_1_s": rate(
                {"R5": PARK6["R5_tar_to_char"], "R6": PARK6["R6_tar_to_syngas"]}, temp
            ),
        }
        row["ratio_intermediate_park6_over_m3"] = (
            row["park6_intermediate_1_s"] / row["m3_intermediate_1_s"]
        )
        rows.append(row)

    payload = {
        "note": (
            "Arrhenius rates at the furnace temperature only; not the pellet temperature. "
            "Wood rate sums every reaction consuming wood."
        ),
        "R_gas": R_GAS,
        "park6": {k: {"A": v[0], "Ea": v[1]} for k, v in PARK6.items()},
        "model3": {k: {"A": v[0], "Ea": v[1]} for k, v in MODEL3.items()},
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "| T [K] | park6 wood k [1/s] | model-3 wood k [1/s] | park6/model-3 | "
        "park6 intermediate k [1/s] | model-3 intermediate k [1/s] | park6 tar k [1/s] |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['furnace_K']:.0f} | {row['park6_wood_1_s']:.3e} | "
            f"{row['m3_wood_1_s']:.3e} | {row['ratio_park6_over_m3']:.2f} | "
            f"{row['park6_intermediate_1_s']:.3e} | {row['m3_intermediate_1_s']:.3e} | "
            f"{row['park6_tar_1_s']:.3e} |"
        )
    md = OUT.with_suffix(".md")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[kinetics] wrote {OUT}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
