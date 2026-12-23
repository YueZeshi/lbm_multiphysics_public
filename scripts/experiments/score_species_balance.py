"""Full species balance from the four production ledgers + the inventories.

The question: is char leaving the domain?

    For every species the network only CONVERTS, so over the window

        produced(s) = (consumed by later steps) + (inventory at the end)
                     + (anything that LEFT through a face)

    For the volatiles the "left" term is measured directly (outlet_flux
    cumulative).  For char there is no outlet sampler, so if char advects it
    shows up as produced - inventory with no matching export.

Reported per species:
    produced      cumulative source (kg)
    inventory      in-domain at the end (kg)
    exported       outlet cumulative (kg), volatiles only
    unaccounted    produced - inventory - exported   (kg)

`unaccounted` should be ~0 for a closed system; a growing positive value for
char would mean char is being carried out with the gas.

Usage:
    python score_species_balance.py <sampling_dir>
"""

import os
import sys

import numpy as np

VOLATILES = ("tar", "syngas")


def series(d, name, col=1):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None, None
    t, v = [], []
    with open(p, encoding="utf-8") as fh:
        for ln in fh:
            parts = ln.strip().split(",")
            if len(parts) <= col:
                continue
            try:
                t.append(float(parts[0]))
                v.append(float(parts[col]))
            except ValueError:
                continue
    return (np.array(t), np.array(v)) if t else (None, None)


def main() -> int:
    d = sys.argv[1]
    _t, wood = series(d, "wood_S_global_integral.csv")
    if wood is None:
        print("wood inventory missing -- wrong directory?")
        return 1
    m0 = float(wood[0])

    print(f"species balance, {d}")
    print(f"initial wood charge m0 = {m0:.6e} kg\n")
    print(
        f"{'species':<14}{'produced':>14}{'inventory':>14}{'exported':>14}"
        f"{'unaccounted':>14}{'  as % of m0':>14}"
    )
    print("-" * 84)

    rows = []
    for sp in ("intermediate", "char", "tar", "syngas"):
        _t, prod = series(d, f"{sp}_produced_source_integral.csv", col=2)
        _t, inv = series(d, f"{sp}_S_global_integral.csv")
        if prod is None or inv is None:
            print(f"{sp:<14}  (ledger or inventory missing)")
            continue
        exp = 0.0
        if sp in VOLATILES:
            _t, e = series(d, f"{sp}_outlet_outlet_flux.csv", col=2)
            exp = float(e[-1]) if e is not None else 0.0
        un = float(prod[-1]) - float(inv[-1]) - exp
        rows.append((sp, un))
        print(
            f"{sp:<14}{float(prod[-1]):14.4e}{float(inv[-1]):14.4e}"
            f"{exp:14.4e}{un:14.4e}{un / m0 * 100:13.2f}%"
        )

    print()
    print("--- the closing question: does char escape? ---")
    char_un = dict(rows).get("char")
    if char_un is None:
        print("char ledger missing -- cannot answer")
        return 1
    print(f"char produced - in-domain = {char_un:+.4e} kg ({char_un / m0 * 100:+.3f} % of m0)")
    print()
    print("Reading: a value near zero means nothing left -- char is a porous")
    print("         matrix species and stays.  A value comparable to the whole")
    print("         char inventory (~20 % of m0) would mean char is being")
    print("         swept out with the gas, which would make the in-domain")
    print("         char/m0 anchor systematically low at EVERY leg.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
