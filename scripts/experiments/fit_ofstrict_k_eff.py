"""Role: Refit the lattice-basis k_eff polynomial for the OF-strict variant leg of
the Park3 macro-TGA 736 K case (``benchmarks/park3_ax/ofstrict_/
ax_T736_park3_ofstrict.yaml``), whose only closable gap vs the OF case dict is the
reference pressure: the porousGasificationFoam case runs at p = 100000 Pa
(``docs/of/of_reference_case_parameters.yaml`` field_0.p), while every archived leg
uses the repo's 1-atm convention 101325 Pa.

Callers: manual, one shot::

    .venv/Scripts/python.exe scripts/experiments/fit_ofstrict_k_eff.py

Why a refit is needed
---------------------
``flowProperties.gasState.referencePressure`` (P0) is consumed by the density map
``rho_phys = rho_lat * P0/(R_s*T)`` (``src/LBM/LBM_ax/_core.py``), the mass-source
conversion ``rho_mix = P0/(R_mix*T)`` (``_flow.py``) and the pressure ledger.  The
lattice-basis conductivity encodes OF's alpha as
``k_eff(T) = kappa_Eucken(T) * T / (P0/R_s)``, so P0 and the polynomial are
coupled: changing P0 without refitting k_eff would leave alpha off by the same
1.3 %.  cp(T) (NASA7 mass fit) and mu(T) (Sutherland) are P0-independent.

The math below is imported verbatim from the generator that produced the archived
oflatt legs (``create_park_macro_m3_tscan_ofphysical.py``); the only change is
``RHO_REF_DENSITY_K``.  Step 1 of the run re-derives the archived coefficients as a
self-test: if it does not reproduce oflatt's numbers bit-for-close, the refit is
not trustworthy.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN_PATH = ROOT / "scripts/experiments/create_park_macro_m3_tscan_ofphysical.py"

# oflatt's archived conductivity polynomial (ascending), benchmarks/park3_ax/
# tscan_oflatt_/ax_T736_park3_oflatt.yaml thermalPropertiesFluid.
ARCHIVED_KEFF = [
    -1.14611747e-02,
    9.00465750e-05,
    6.17128503e-08,
    1.33123168e-10,
    -5.10434158e-14,
]
# oflatt's archived capacity polynomial (P0-independent NASA7 mass fit).
ARCHIVED_CP = [
    9.79055784e+02,
    4.17968779e-01,
    -1.17629258e-03,
    1.67441578e-06,
    -7.25639922e-10,
]

OF_P0 = 100000.0       # porousGasificationFoam case dict (field_0.p)
REPO_P0 = 101325.0     # the archived 1-atm convention


def load_generator():
    spec = importlib.util.spec_from_file_location("ofphys_gen", GEN_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    gen = load_generator()
    print(f"R_specific = {gen.R_SPECIFIC:.6f} J/(kg K)  (M_N2 = {gen.M_N2} kg/mol)")
    print(f"fit range [{gen.FIT_LO:g}, {gen.FIT_HI:g}] K, degree 4\n")

    # -- step 0: cp is P0-independent; re-derive it and cross-check oflatt -------
    cp_coef, cp_err = gen.fit_poly(gen.cp_mass, "cp_mass (NASA7 N2)")
    cp_gap = max(abs(a - b) / abs(b) for a, b in zip(cp_coef, ARCHIVED_CP))
    print(f"  vs oflatt archived cp: max rel coef gap {cp_gap:.2e} (0 = identical)\n")

    # -- step 1: self-test -- reproduce oflatt's k_eff at the archived P0 -------
    # The generator fits k_eff over TRANGE_FLUID = [305, 950] (the physical band),
    # NOT the default [250, 1000] -- oflatt's header records the 0.33 % band error
    # vs 1.02 % over [250, 1000].  cp is an exact degree-4 piece (NASA7 single
    # segment over the whole fit range), so its default range is fine.
    gen.RHO_REF_DENSITY_K = REPO_P0 / gen.R_SPECIFIC
    keff_old, err_old = gen.fit_poly(
        gen.kappa_eff_lattice, "k_eff @P0=101325", lo=gen.TRANGE_FLUID[0], hi=gen.TRANGE_FLUID[1]
    )
    gap = max(abs(a - b) / abs(b) for a, b in zip(keff_old, ARCHIVED_KEFF))
    print(f"  vs oflatt archived k_eff: max rel coef gap {gap:.2e}")
    if gap > 1.0e-6:
        raise SystemExit("SELF-TEST FAILED: archived coefficients not reproduced")
    print("  SELF-TEST OK: generator math reproduces the archived leg\n")

    # -- step 2: refit at the OF case pressure -----------------------------------
    gen.RHO_REF_DENSITY_K = OF_P0 / gen.R_SPECIFIC
    keff_new, err_new = gen.fit_poly(
        gen.kappa_eff_lattice, "k_eff @P0=100000", lo=gen.TRANGE_FLUID[0], hi=gen.TRANGE_FLUID[1]
    )
    ratio = REPO_P0 / OF_P0
    print(f"  expected uniform scale vs archived: x{ratio:.6f}")
    scale_gap = max(abs(a - b * ratio) / abs(b * ratio) for a, b in zip(keff_new, ARCHIVED_KEFF))
    print(f"  new vs archived*ratio: max rel gap {scale_gap:.2e}\n")

    # -- step 3: physical spot checks ------------------------------------------
    import numpy as np

    print("spot checks (T in K; alpha_OF = kappa/(rho_phys*cp), rho_phys = (P0/Rs)/T):")
    for T in (305.0, 736.0, 879.0, 950.0):
        Ta = np.array([T])
        kappa = float(gen.kappa_eucken(Ta)[0])
        cp = float(gen.cp_mass(Ta)[0])
        mu = float(gen.mu_sutherland(Ta)[0])
        alpha_of = kappa / ((OF_P0 / gen.R_SPECIFIC / T) * cp)
        k_eff_fit = float(np.polyval(keff_new[::-1], Ta)[0])
        k_eff_exact = float(gen.kappa_eff_lattice(Ta)[0])
        print(
            f"  T={T:6.1f}  mu={mu:.4e} Pa s  cp={cp:7.1f}  kappa={kappa:.5f}  "
            f"alpha_OF={alpha_of:.4e} m2/s  k_eff fit/exact={k_eff_fit:.6e}/{k_eff_exact:.6e}"
        )

    print("\nYAML block for the new leg (ascending, %.8e):")
    print("  conductivity:")
    print("    type: polynomial")
    print("    data:")
    for c in keff_new:
        print(f"    - {c:.8e}")
    print("  capacity:")
    print("    type: polynomial")
    print("    data:")
    for c in cp_coef:
        print(f"    - {c:.8e}")
    print(f"\nfit errors: k_eff {err_new:.4%}, cp {cp_err:.4%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
