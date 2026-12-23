"""Why char/m0 is sensitive: the branching average over the heating ramp.

THE NETWORK (688 K config)
    M1  wood => tar                          A=2.0e10  Ea=148 kJ   -> 0 % char
    M2  wood => intermediate                 A=2.51e7  Ea=117 kJ
    M3  intermediate => 0.65 char + 0.35 syngas

`char/m0 = f(M2) * 0.65`, and f(M2) = k2/(k1+k2) is EXPONENTIAL in T with
(Ea1 - Ea2) = 31 kJ/mol in the numerator -- so LOW temperature strongly favours
char:

    T = 500 K : k1 = 6.8e-6  k2 = 1.48e-5  f(M2) = 0.685 -> char 0.445
    T = 688 K : k1 = 0.1126  k2 = 0.0328  f(M2) = 0.226 -> char 0.147

The measured 0.2041 corresponds to f(M2) = 0.314, i.e. a WEIGHTED AVERAGE over
the whole heating ramp, and the weight sits mostly in the 500-600 K window.

So the char yield is governed by how long the particle DWELLS in 500-600 K, not
by its peak temperature.  A slower ramp there yields more char.

This script prints that table so the number quoted in the plan can be checked
rather than taken on trust.

Usage:
    python char_yield_sensitivity.py
"""

import math

R = 8.314462618
NETWORK = [("M1 wood=>tar", 2.0e10, 148000.0), ("M2 wood=>inter", 2.51e7, 117000.0)]
M3_CHAR = 0.65


def main() -> int:
    print(f"{'T (K)':>7}{'k1 (1/s)':>13}{'k2 (1/s)':>13}{'f(M2)':>9}{'char/m0 if all at T':>20}")
    print("-" * 62)
    for t in (400, 450, 500, 550, 600, 650, 688, 750, 879):
        k1 = NETWORK[0][1] * math.exp(-NETWORK[0][2] / (R * t))
        k2 = NETWORK[1][1] * math.exp(-NETWORK[1][2] / (R * t))
        f2 = k2 / (k1 + k2) if (k1 + k2) else float("nan")
        print(f"{t:7d}{k1:13.4e}{k2:13.4e}{f2:9.4f}{f2 * M3_CHAR:20.4f}")
    print()
    print("measured (this tree, 688 K, 1200 s) : char/m0 = 0.2041")
    print("  -> implies an EFFECTIVE f(M2) = 0.2041/0.65 = 0.314, i.e. a blend of")
    print("     the whole ramp, not any single temperature.")
    print()
    print("OF-ax target: char/m0 = 0.2301 -> effective f(M2) = 0.354")
    print("  -> 13 % relative more M2, which at 7.88e-3 /K is worth ~15 K of")
    print("     effective temperature (docs/.../numerical_guard_triage_plan")
    print("     section 3.36), or equivalently more dwell time in 500-600 K.")
    print()
    print("=> the lever is the HEATING RAMP, not the peak temperature and not")
    print("   the exchange magnitude (7.6 s is right for a fine-pore particle).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
