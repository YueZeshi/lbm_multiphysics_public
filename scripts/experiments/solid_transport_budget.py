"""What does `thermalDiff: constant` freeze, and how far is it from the mixture?

Reads the shipped kt-family config and prints, without running anything:

* the alpha each declared solid species implies from `solidCond`/`solidCp`;
* the alpha the kernel actually runs (`thermalDiff: constant`);
* the resulting lattice diffusivity and BGK rate at both production DT, i.e.
  how far the relaxation sits from the omega < 2 edge.

Usage:
    python solid_transport_budget.py [config.yaml]
"""

import os
import sys

import yaml

DEFAULT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "configs",
    "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml",
)


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    ts = cfg["thermalPropertiesSolid"]
    cp = ts.get("solidCp") or {}
    cond = ts.get("solidCond") or {}
    tdiff = ts["thermalDiff"]
    rho = float(cfg["initialCondition"]["solid"]["particle"]["rho"])
    dx = float(cfg["spaceControl"]["DX"])

    print(f"config: {os.path.basename(path)}")
    print(f"  solidCp      : {cp}")
    print(f"  solidCond    : {cond}")
    print(f"  thermalDiff  : {tdiff}")
    print(f"  conductivity : {ts['conductivity']}    capacity : {ts['capacity']}")
    print(f"  apparent solid rho = {rho:g} kg/m3")
    print()
    print("alpha_s implied by the DECLARED mixture properties:")
    vals = {}
    for sp in cp:
        k = float(cond[sp])
        c = float(cp[sp])
        a = k / (rho * c)
        vals[sp] = a
        print(f"  {sp:<13} k={k:5.2f}  cp={c:6.0f}  ->  alpha = {a:.4e} m2/s")
    lo, hi = min(vals.values()), max(vals.values())
    print(f"  spread wood -> char = {hi / lo:.3f}x")
    print()
    frozen = float(tdiff["value"])
    print("what the kernel actually runs:")
    print(f"  thermalDiff constant = {frozen:.6e} m2/s")
    print(f"  equals the wood value ({lo:.6e})? {abs(frozen - lo) < 1e-12}")
    print(f"  => the composition-weighted kappa buys at most a {hi / lo:.2f}x")
    print("     change in solid conduction, and it is switched off")
    print()
    print("BGK rate at both production step sizes:")
    for dt, tag in ((5.0e-3, "688 K leg"), (1.5e-3, "879 K leg")):
        d_lu = frozen * dt / dx**2
        omega = 1.0 / (3.0 * d_lu + 0.5)
        print(
            f"  {tag}: DT={dt:.1e}  d_lu={d_lu:.4e}  omega={omega:.4f}"
            f"   margin to the omega<2 edge: {100 * (2.0 - omega) / 2.0:.2f} %"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
