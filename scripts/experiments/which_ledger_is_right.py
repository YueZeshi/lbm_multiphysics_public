"""Which production ledger is right? Cross-check against mass conservation.

CONFLICT (found in round 28)
----------------------------
    char produced        = 1.1038e-03 kg
    intermediate produced = 7.6769e-07 kg

char's ONLY source is M3, whose reactant is intermediate at 1 : 0.65.  So if
intermediate truly produced only 7.7e-7 kg, M3 could have made at most
5.0e-7 kg of char -- 1400x less than measured.

THE INDEPENDENT CHECK (no ledger involved)
------------------------------------------
Total wood consumed = m0 - wood(end).  Wood leaves only through M1 (-> tar) and
M2 (-> intermediate), so

    wood_via_M2 = m0 - wood(end) - wood_via_M1
    expected intermediate produced = wood_via_M2
    expected char produced        = 0.65 * wood_via_M2

and tar's ledger gives wood_via_M1 = tar produced (M1 is 1:1).  Comparing that
against the two ledgers decides which one is broken without asking either.

Usage:
    python which_ledger_is_right.py <sampling_dir>
"""

import os
import sys

M3_CHAR = 0.65


def series(d, name, col=1):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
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
    return (t, v) if t else None


def val(d, name, col=1):
    got = series(d, name, col)
    return float(got[1][-1]) if got else None


def first(d, name, col=1):
    """First sample -- the INITIAL value.

    Separate from `val` on purpose: the initial wood charge is the t=0 sample,
    and taking [-1] for both it and the end value silently yields
    "wood consumed = 0" and then a negative wood_via_M2.  That is the same
    index slip this session has already made twice.
    """
    got = series(d, name, col)
    return float(got[1][0]) if got else None


def main() -> int:
    d = sys.argv[1]
    m0 = first(d, "wood_S_global_integral.csv")
    wood_end = val(d, "wood_S_global_integral.csv")
    tar_prod = val(d, "tar_produced_source_integral.csv", col=2)
    int_prod = val(d, "intermediate_produced_source_integral.csv", col=2)
    char_prod = val(d, "char_produced_source_integral.csv", col=2)
    char_inv = val(d, "char_S_global_integral.csv")

    print(f"{d}\n")
    print(f"  initial wood m0      = {m0:.6e} kg")
    print(f"  wood at end         = {wood_end:.6e} kg")
    print(f"  wood consumed       = {m0 - wood_end:.6e} kg")
    print(f"  tar produced        = {tar_prod:.6e} kg   (M1 is 1:1, so this IS wood_via_M1)")
    print()
    via_m2 = (m0 - wood_end) - tar_prod
    print(f"  => wood via M2      = {via_m2:.6e} kg")
    print(f"  => expected intermediate produced = {via_m2:.6e} kg")
    print(
        f"     measured intermediate ledger  = {int_prod:.6e} kg   ratio = {int_prod / via_m2:.5f}"
    )
    print()
    exp_char = M3_CHAR * via_m2
    print(f"  => expected char produced        = {exp_char:.6e} kg")
    print(
        f"     measured char ledger          = {char_prod:.6e} kg"
        f"   ratio = {char_prod / exp_char:.5f}"
    )
    print(f"     (char inventory in domain     = {char_inv:.6e} kg)")
    print()
    ok_char = abs(char_prod / exp_char - 1.0) < 0.05
    ok_int = abs(int_prod / via_m2 - 1.0) < 0.05
    print(f"char ledger        : {'CONSISTENT with conservation' if ok_char else 'INCONSISTENT'}")
    print(f"intermediate ledger: {'CONSISTENT with conservation' if ok_int else 'INCONSISTENT'}")
    print()
    if ok_char and not ok_int:
        print("=> the INTERMEDIATE ledger is the broken one.  Do not cite it.")
        print("   Note: round 27's 'char does not escape' verdict used only the")
        print("   char ledger and the char inventory, so it is UNAFFECTED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
