"""What does moving the SOLID diffusivity away from the BGK edge cost?

Round 9 measured that the production legs sit with omega = 1.9901 / 1.9970 --
0.49 % / 0.15 % from the omega < 2 edge -- and that the slab RMS rises by
1.19-1.20x relative to a validated reference rung.  The obvious lever is to
move d_lu away from zero with DT / DX^2.  This script prices that lever and
shows the conflict it runs into.

THE CONFLICT (arithmetic, not opinion)
--------------------------------------
`d_lu = alpha * DT / DX^2` is the SAME expression for both scalar fields, and
the two alphas differ by ~3 orders of magnitude on this case:

    solid  alpha_s = 1.653e-7 m2/s   (wood, kappa/(rho cp))
    fluid  alpha_f = 1.14e-4 m2/s    (879 K, the fitted kappa(T)/(rho cp))

so a factor k in DT/DX^2 buys the solid a factor k in d_lu_s AND the fluid a
factor k in d_lu_f.  But they want OPPOSITE things:

  * the solid wants d_lu_s NOT TINY  (omega must stay off the omega<2 edge);
  * the fluid wants d_lu_f <= ~0.25   (the explicit window; beyond it the
    radial-FV operator needs m = ceil(4 d_lu_f) substeps, i.e. cost).

There is therefore no (DT, DX) that fixes both.  This table prices what each
candidate actually buys and costs.

CAVEAT (stated, not hidden)
---------------------------
The round-9 ladder measured 1.19-1.20x, but the FIXTURE's own reference rung
already reads RMS 0.057 on the production-scale geometry (vs 0.012-0.025 on the
validated L=48/Fo=0.1 geometry).  The ladder therefore does NOT yet separate
"production-d_lu transport error" from "fixture discretisation error".  Treat
1.20x as an upper bound until the validated geometry is run at production d_lu
(2.8e5 steps).

Usage:
    python solid_diffusivity_options.py [config.yaml]
"""

import math
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT = os.path.join(
    REPO, "configs", "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
)
WINDOW_S = 400.0
EDGES = (0.01, 0.005, 0.001)  # candidate target d_lu for the solid


def fluid_alpha(cfg, T):
    """alpha_f(T) from the declared kappa polynomial / (rho * cp)."""
    tf = cfg["thermalPropertiesFluid"]
    c = tf["conductivity"]["data"]
    kappa = 0.0
    for coef in reversed(c):
        kappa = kappa * T + float(coef)
    rho = float(cfg["initialCondition"]["flow"]["rho"])
    cp = float(tf["capacity"]["value"])
    return kappa / (rho * cp)


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    alpha_s = float(cfg["thermalPropertiesSolid"]["thermalDiff"]["value"])
    a_f688 = fluid_alpha(cfg, 688.0)
    a_f879 = fluid_alpha(cfg, 879.0)
    L_r = float(cfg["spaceControl"]["geometry"][0])
    L_z = float(cfg["spaceControl"]["geometry"][1])
    dx0 = float(cfg["spaceControl"]["DX"])
    dt0 = float(cfg["timeControl"]["DT"])

    print(f"alpha_solid = {alpha_s:.4e} m2/s")
    print(f"alpha_fluid  = {a_f688:.4e} (688 K) / {a_f879:.4e} (879 K) m2/s")
    print(f"ratio fluid/solid = {a_f688 / alpha_s:.0f}x")
    print(f"shipped: DX = {dx0:g}, DT = {dt0:g}   window {WINDOW_S:g} s")
    print()
    print(
        f"{'target':>9} {'DT':>9} {'DX':>9} {'d_lu_s':>10} {'omega_s':>9}"
        f"{'margin%':>9} {'d_lu_f':>9} {'substeps m':>11}"
        f"{'cells':>10} {'steps':>9}"
    )
    print("SOLID wants d_lu_s not tiny; FLUID wants d_lu_f <= ~0.25")
    print()
    print("shipped, for reference:")
    _row("shipped", alpha_s, a_f688, dt0, dx0, L_r, L_z, WINDOW_S)
    print()
    for target in EDGES:
        # choose DX = shipped and solve DT, then DX doubled / halved with DT fixed
        dt_need = target * dx0**2 / alpha_s
        for label, dx, dt in (
            ("DX fixed", dx0, dt_need),
            ("DT fixed", math.sqrt(alpha_s * dt0 / target), dt0),
        ):
            _row(f"{target:g}", alpha_s, a_f688, dt, dx, L_r, L_z, WINDOW_S, label)
        print()


def _row(tag, alpha_s, a_f, dt, dx, L_r, L_z, window, label=""):
    d_s = alpha_s * dt / dx**2
    d_f = a_f * dt / dx**2
    omega = 1.0 / (3.0 * d_s + 0.5)
    margin = 100.0 * (2.0 - omega) / 2.0
    m = max(1, math.ceil(4.0 * d_f))
    cells = (int(round(L_r / dx)) + 1) * int(round(L_z / dx))
    steps = int(round(window / dt))
    print(
        f"{tag:>9} {dt:9.2e} {dx:9.2e} {d_s:10.3e} {omega:9.5f}"
        f"{margin:9.2f} {d_f:9.3e} {m:11d} {cells:10d} {steps:9d}"
        + (f"   [{label}]" if label else "")
    )


if __name__ == "__main__":
    raise SystemExit(main())
