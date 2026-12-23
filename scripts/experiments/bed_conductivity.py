"""Price the packed-bed effective conductivity from mixing models, not from a fit.

Role:
    Given the intrinsic solid conductivities of the park6 bed (wood 0.2046,
    intermediate/char 0.0936 W/m/K) and a gas conductivity, evaluate the standard
    packed-bed mixing models plus the in-pore radiation term, so the K2 arm's
    k x 2 can be compared with a physically derived k_eff before it is called
    parity (design 8.59.4, falsification leg B). Prints the ratio of every model
    to the conductivity the solver currently uses (mass-weighted solid mixture,
    src/LBM/LBM3D/_thermal.py:86-97, which carries no porosity factor).
Callers:
    operator (acceptance work, audit 5.185); imported by nothing.
"""

import argparse

SIGMA = 5.670374419e-8


def maxwell(k_s, k_g, eps):
    """Dilute spheres of solid in continuous gas (Maxwell / Clausius-Mossotti)."""
    beta = (1.0 - eps) / 1.0
    num = k_s + 2.0 * k_g + 2.0 * beta * (k_s - k_g)
    den = k_s + 2.0 * k_g - beta * (k_s - k_g)
    return k_g * num / den


def rosseland(k_g, eps, dp, T, emissivity):
    """In-pore radiation, Bauer/Schotte form (open pores, optically thick)."""
    return 4.0 * emissivity * SIGMA * dp * T ** 3.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--k-solid", type=float, nargs="+", default=[0.2046, 0.0936],
                    help="intrinsic solid conductivities (wood, char)")
    ap.add_argument("--k-gas", type=float, default=0.045,
                    help="pore gas conductivity at the temperature of interest (N2 ~0.045 W/m/K at 600 K)")
    ap.add_argument("--porosity", type=float, default=0.4, help="bed porosity eps (park6: 0.4)")
    ap.add_argument("--dp", type=float, default=1.0e-3, help="particle diameter (m)")
    ap.add_argument("--emissivity", type=float, default=0.9)
    ap.add_argument("--temp", type=float, nargs="+", default=[500.0, 700.0, 900.0])
    args = ap.parse_args(argv)
    eps = args.porosity
    print("bed: porosity %.2f, solid fraction %.2f, dp %.1f mm, gas k %.4f W/m/K"
          % (eps, 1.0 - eps, args.dp * 1e3, args.k_gas))
    print("")
    header = "%-22s" % "model"
    for k_s in args.k_solid:
        header += " | k_s=%.4f" % k_s
    print(header)
    rows = []
    for k_s in args.k_solid:
        par = (1.0 - eps) * k_s + eps * args.k_gas
        ser = 1.0 / ((1.0 - eps) / k_s + eps / args.k_gas)
        geo = k_s ** (1.0 - eps) * args.k_gas ** eps
        mx = maxwell(k_s, args.k_gas, eps)
        rows.append({"k_s": k_s, "parallel": par, "series": ser, "geometric": geo, "maxwell": mx})
    for key in ("parallel", "series", "geometric", "maxwell"):
        line = "%-22s" % key
        for row in rows:
            line += " | %.4f (x%.2f)" % (row[key], row[key] / row["k_s"])
        print(line)
    print("")
    print("in-pore radiation (Bauer/Schotte 4 eps sigma dp T^3) added to Maxwell:")
    for T in args.temp:
        line = "  T = %4.0f K" % T
        for row in rows:
            kr = rosseland(args.k_gas, eps, args.dp, T, args.emissivity)
            tot = row["maxwell"] + kr
            line += " | %.4f (x%.2f, rad %.4f)" % (tot, tot / row["k_s"], kr)
        print(line)
    print("")
    print("reference in-pore radiation with the Rosseland operator of this code "
          "(32 sigma dp T^3 / (9 (1-eps))):")
    for T in args.temp:
        line = "  T = %4.0f K" % T
        for row in rows:
            kr = 32.0 * SIGMA * args.dp * T ** 3.0 / (9.0 * (1.0 - eps))
            line += " | %.4f (x%.2f)" % (kr, kr / row["k_s"])
        print(line)
    print("")
    print("NOTE: the solver's mixture carries no porosity factor, so 'x' above is the factor a")
    print("parity arm would need on top of the current solid mixture; nothing here is fitted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
