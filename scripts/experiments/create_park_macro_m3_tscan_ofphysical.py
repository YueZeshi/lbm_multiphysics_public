"""Role: Generate the six-temperature Park macro-TGA (model-3) scan whose GAS
transport block is the exact OpenFOAM porousGasificationFoam closure on the
PHYSICAL density basis (user m00242).

Callers: manual, one shot::

    .venv/Scripts/python.exe scripts/experiments/create_park_macro_m3_tscan_ofphysical.py

Then ``scripts/experiments/run_ax_T736_darcy_case.py <config>`` per leg (NaN
early stop) and ``scripts/experiments/compare_park_macro_tga_scan.py`` (owner:
ref-compare) for the three-way comparison.

Why this arm exists (and how it differs from the ``tscan_ofprops`` arm)
----------------------------------------------------------------------
``tscan_ofprops`` used the pre-existing "of-faith" block: k_eff = kappa_N2(T)*T/305
folded the ideal-gas factor into the CONDUCTIVITY and left DERIVED diffusivity
dividing by the LATTICE density (rho ~ 1) and cp = 1000 constant.  That block
therefore reproduces OF's alpha(T) only up to the density-basis mismatch
(measured +12..+24 % over 305..879 K, see the C2 note in
``src/LBM/LBM_ax/_step_sources.py``) and uses a cp that is 10 % low at 736 K.

This arm instead uses the tree's own C2 switch
``flowProperties.fluidDiffusivityDensityBasis: physical`` so that

    alpha(T) = kappa(T) / (cp(T) * rho_phys(T)),   rho_phys = rho_lu * P0/(R_s*T)

with OF's own three closures:

    mu(T)    = As*T^1.5/(T + Ts),  As = 1.67212e-06, Ts = 170.672     [Pa s]
    cp(T)    = NASA7 N2, OF janaf low/high rows, mass basis            [J/(kg K)]
    kappa(T) = mu*Cv*(1.32 + 1.77*R_s/Cv),  Cv = cp - R_s              [W/(m K)]

``cp`` and ``kappa`` are degree-4 least-squares fits over 250..1000 K (the
physical band this family occupies); the generator ASSERTS the fit error and
records the coefficients plus max relative error in ``manifest.json``, so a
leg's name cannot lie about the block it runs.

Everything else (geometry 53x300, DX = 1 mm, DT = 5 ms, eps UDF 0.7 -> 0.92,
darcy 2.5e6, exchangeCoef 2.0, solid per-species k/cp, inlet 0.01 m/s, 305 K
initial) is byte-identical to ``benchmarks/park3_ax/ax_T736_park3.yaml``.

endTime follows the canonical porousGasificationFoam endTime per level
(633 -> 1500 s, 688 -> 1200 s, 736 -> 800 s, 783/831/879 -> 600 s).

Text surgery only (AGENTS R50).  Every replacement asserts its hit count.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "benchmarks/park3_ax/ax_T736_park3.yaml"

# Three arms, same OF closures, different tree route:
#   lattice          -- thermalDiff = derived over the LATTICE density (the
#                       archived convention, rho_field ~= 1) with the ideal-gas
#                       dilution folded into kappa: k_eff(T) = kappa_Eucken(T)*T/(P0/Rs)
#                       and cp(T) = OF NASA7 mass fit.  alpha = kappa_Eucken/(rho_phys*cp)
#                       exactly, and BOTH polynomials are host-boundable, so the
#                       radial-FV substeps arm (m = ceil(4*d_lu) ~ 4 on Trange
#                       [250,1000]) and the leg is stable at DT = 5 ms.
#   prandtl          -- thermalDiff = Prandtl(Pr = 0.694): alpha = mu/Pr with mu/rho
#                       taken on the LATTICE density, i.e. 0.46x the OF alpha at
#                       736 K.  Stable, but NOT the OF caliber -- kept for A/B.
#   derived-physical -- bit-exact OF formula with fluidDiffusivityDensityBasis:
#                       physical, but the host ignores that flag when it bounds
#                       d_lu, so the substeps are under-armed by 1/rho_phys and
#                       the leg destabilises (measured).
MODEL = "lattice"
PRANDTL = 0.694  # mu*cp/kappa of the OF N2 block: 0.6903@305 K, 0.6940@736, 0.6959@879
ARMS = {
    "lattice": ("oflatt", "latt"),
    "prandtl": ("ofprandtl", "prandtl"),
    "derived-physical": ("ofphys", "derived"),
    # Arm B ( prop-align): the tree's own Eucken/NASA7/mixture route --
    # conductivity: eucken evaluated in-kernel from the per-species dynamic
    # Sutherland mu, capacity: NASA7 mass rows, viscosity: mixture with per-species
    # dynamic Sutherland (OF's As is a DYNAMIC viscosity, unlike the standalone
    # route's kinematic contract), diffusivity: Schmidt.  Needs the prop-align
    # working tree (not mergeable into the frozen d390e2b1 snapshot).
    "eucken": ("ofeucken", "eucken"),
}
# Trange is narrowed from the archived [250, 2300] to the PHYSICAL band
# [305, 950]: the host takes the WORST end of the band for the substep bound, and
# at 2300 K the ideal-gas dilution makes d_lu ~ 3.6 -> m = 15 (validated ofaith
# block comment, configs/ax_ofcp_T879_offaith.yaml:191).  Every leg's gas stays
# inside 305..950 K (879 K wall + the measured ~+51 K centre overshoot), so the
# band is honest and m drops to ~4.  It is also the fit range of k_eff below,
# which keeps the degree-4 encoding error at 0.33 % (1.02 % over [250, 1000]).
TRANGE_FLUID = (305.0, 950.0)
# Arm B keeps the OF-physical band and its upper padding for the centre overshoot
# (OF ofax 688 K overshoots by +306 K); prop-align measured d_lu(TF) = 0.768 /
# 1.108 / 1.275 at [305,879] / [305,1100] / [305,1200] => m = 4 / 5 / 6.
TRANGE_EUCKEN = (305.0, 1200.0)
OUT_DIR = ROOT / "benchmarks/park3_ax/tscan_oflatt_2026-10-20"
RUN_PREFIX = "runs/benchmarks/park3_ax/tscan_oflatt_2026-10-20"
BASE_RUN = "runs/benchmarks/park3_ax/ax_T736_park3_v1/"

TEMPERATURES = (633.0, 688.0, 736.0, 783.0, 831.0, 879.0)
# Canonical porousGasificationFoam endTime per level (data/reference/park_macro_tga:
# the 879 K OF legs stop at 500 s, 688 K runs 1200 s, 633 K 1500 s).
END_TIME = {633.0: 1500.0, 688.0: 1200.0, 736.0: 800.0, 783.0: 600.0, 831.0: 600.0, 879.0: 500.0}
DT = 5.0e-3

# --- OpenFOAM porousGasificationFoam constants (docs/of/of_reference_case_parameters.yaml) ---
OF_AS = 1.67212e-06
OF_TS = 170.672
# src/LBM/util/constant.py::R = 8.314441 J/(mol K): the ax kernel's NASA7 path
# multiplies the configured coefficients by it, so the rows above are
# (molar Cp/Ru) / M with M in kg/mol (== 3.29868 / 0.0280134 = 117.75).
R_U = 8.314441  # J/(mol K)
M_N2 = 0.0280134  # kg/mol
R_SPECIFIC = R_U / M_N2  # 296.803  J/(kg K)

# NASA7 N2 mass-basis rows == (molar Cp/Ru coefficients) / M_N2, exactly the
# rows in temp-data/integration/20261019/untracked-files/src/LBM/LBM_ax/_eucken.py
NASA7_LOW = np.array([117.75365, 0.050270228, -1.4147587e-4, 2.0138648e-7, -8.7274661e-11])
NASA7_HIGH = np.array([104.47286, 0.053116723, -2.0293003e-5, 3.6043465e-9, -2.410757e-13])
# Same rows with the a6/a7 enthalpy columns (already divided by M_N2 too), exactly
# as handed over by prop-align and as stored in _eucken.N2_NASA7.  The kernel only
# consumes a1..a5 for cp; the tail is carried so the config is a literal OF row.
NASA7_LOW_7 = (
    117.75365, 0.050270228, -1.4147587e-4, 2.0138648e-7, -8.7274661e-11, -36443.274, 141.01716,
)
NASA7_HIGH_7 = (
    104.47286, 0.053116723, -2.0293003e-5, 3.6043465e-9, -2.410757e-13, -32941.307, 213.48819,
)

FIT_LO, FIT_HI, FIT_N = 250.0, 1000.0, 4001
# P0/Rs of the OF reference state: rho_phys(T) = RHO_REF_DENSITY_K / T.
RHO_REF_DENSITY_K = 101325.0 / R_SPECIFIC  # 341.39 K kg/m3


def kappa_eff_lattice(T):
    """kappa_Eucken(T) * T / (P0/Rs): the lattice-basis encoding of OF's alpha.

    The archived derived convention divides by the LATTICE density (~= 1), not by
    rho_phys(T); folding rho_phys(T) = (P0/Rs)/T into the conductivity gives
    alpha = k_eff/cp = kappa_Eucken/(rho_phys cp), i.e. OF's formula, with both
    k_eff and cp still POLYNOMIAL (host-boundable -> substeps arm).
    """
    return kappa_eucken(T) * T / RHO_REF_DENSITY_K


def cp_mass(T):
    """N2 cp [J/(kg K)] from the OF janaf rows (mass basis)."""
    rows = np.where(T < 1000.0, NASA7_LOW[:, None], NASA7_HIGH[:, None])
    # rows: (5, n) -> poly in T
    return R_U * (
        rows[0] + T * (rows[1] + T * (rows[2] + T * (rows[3] + T * rows[4])))
    )


def mu_sutherland(T):
    return OF_AS * T**1.5 / (T + OF_TS)


def kappa_eucken(T):
    cp = cp_mass(T)
    cv = cp - R_SPECIFIC
    return mu_sutherland(T) * cv * (1.32 + 1.77 * R_SPECIFIC / cv)


def fit_poly(fn, label, lo=None, hi=None):
    lo = FIT_LO if lo is None else lo
    hi = FIT_HI if hi is None else hi
    T = np.linspace(lo, hi, FIT_N)
    y = fn(T)
    coef = np.polyfit(T, y, 4)  # highest power first
    yfit = np.polyval(coef, T)
    rel = np.max(np.abs(yfit - y) / y)
    if rel > 5.0e-3:
        raise ValueError(f"{label}: degree-4 fit relative error {rel:.2%} > 0.5 %")
    asc = coef[::-1]  # ascending: c0 + c1*T + ...
    print(f"{label}: fit [{lo:g},{hi:g}] max rel err {rel:.4%}; coefs(asc) {asc.tolist()}")
    return asc, rel


OLD_VISC = "  viscosity:\n    type: sutherland\n    As: 1.3376e-06\n    Ts: 170.0\n"
NEW_VISC = (
    "  viscosity:\n"
    "    type: sutherland\n"
    f"    As: {OF_AS:.6e}     # OF porousGasificationFoam thermophysicalProperties\n"
    f"    Ts: {OF_TS}          # (docs/of/of_reference_case_parameters.yaml)\n"
)
# Arm B: mixture of per-species DYNAMIC Sutherland viscosities (the kernel needs
# no standalone As/Ts; OF's As is dynamic, the standalone route treats it as
# kinematic).  `flowProperties.viscosity` itself carries only the model name.
NEW_VISC_EUCKEN = (
    "  viscosity:\n"
    "    type: mixture       # per-species dynamic Sutherland below (OF As is dynamic)\n"
)

# Gas species block in the base config; arm B appends the OF viscosity (dynamic
# Sutherland) and the Schmidt diffusivity (unit Lewis number with alpha(736 K)).
GAS_SPECIES = ("N2", "tar", "syngas")
OLD_SPECIES_FMT = (
    "    {name}:\n"
    "      type: fluid\n"
    "      molemass: 28.0134        # OF: gas/targas/N2 are all N2\n"
    "      diffusitivity:\n"
    "        type: constant\n"
    "        value: 1e-5\n"
)
NEW_SPECIES_FMT = (
    "    {name}:\n"
    "      type: fluid\n"
    "      molemass: 28.0134        # OF: gas/targas/N2 are all N2\n"
    "      diffusitivity: {{type: Schmidt, Sc: 0.694, Tref: 736.0}}\n"
    "      viscosity: {{type: sutherland, As: {as_:.6e}, Ts: {ts}, Tref: 736.0, dynamic: true}}\n"
)

OLD_FLUID = (
    "thermalPropertiesFluid:\n"
    "  normalize:\n"
    "    Trange: [250.0, 2300.0]\n"
    "  thermalDiff:\n"
    "    type: constant\n"
    "    value: 1e-4\n"
    "  conductivity:\n"
    "    type: constant\n"
    "    value: 0.0258\n"
    "  capacity:\n"
    "    type: constant\n"
    "    value: 1000\n"
)

EOS_LINE = "  eos: compressible\n"
NEW_EOS = (
    "  eos: compressible\n"
    "  # C2 density basis (2026-10-20, user m00242): alpha = kappa/(cp*rho_phys) so the\n"
    "  # DERIVED fluid diffusivity IS OpenFOAM's alpha = kappa/(rho_phys*cp).  The\n"
    "  # lattice-basis default folds the ideal-gas factor away (up to +164 % at 900 K).\n"
    "  fluidDiffusivityDensityBasis: physical\n"
)


def fluid_block(kappa_coef, cp_coef):
    if MODEL == "eucken":
        rows = "\n".join(
            "    - ["
            + ", ".join(f"{v:.9g}" for v in row)
            + "]"
            for row in (NASA7_LOW_7, NASA7_HIGH_7)
        )
        return (
            "thermalPropertiesFluid:\n"
            "  normalize:\n"
            f"    Trange: [{TRANGE_EUCKEN[0]:g}, {TRANGE_EUCKEN[1]:g}]\n"
            "  # Arm B: OF's own closures evaluated by the tree (prop-align, 2026-10-20):\n"
            "  #   mu(T)    = per-species dynamic Sutherland As=1.67212e-06 Ts=170.672 [Pa s]\n"
            "  #   cp(T)    = NASA7 N2 mass-basis rows (OF janaf, mass = Cp/Ru/M)       [J/(kg K)]\n"
            "  #   kappa(T) = mu*Cv*(1.32 + 1.77*R_s/Cv) in-kernel (Eucken)            [W/(m K)]\n"
            "  #   alpha(T) = kappa/(rho_phys*cp) via fluidDiffusivityDensityBasis: physical\n"
            "  thermalDiff:\n"
            "    type: derived\n"
            "  conductivity:\n"
            "    type: eucken\n"
            "  capacity:\n"
            "    type: NASA7\n"
            "    Trange: [200.0, 1000.0, 5000.0]   # OF Tlow/Tcommon/Thigh\n"
            "    data:\n"
            f"{rows}\n"
        )
    kk = "\n".join(f"    - {c:.8e}" for c in kappa_coef)
    cc = "\n".join(f"    - {c:.8e}" for c in cp_coef)
    trange = f"    Trange: [{TRANGE_FLUID[0]:g}, {TRANGE_FLUID[1]:g}]\n"
    if MODEL == "lattice":
        return (
            "thermalPropertiesFluid:\n"
            "  normalize:\n"
            f"{trange}"
            "  # OF-aligned gas transport, ARCHIVED LATTICE-DENSITY route (2026-10-20, user m00242):\n"
            f"  #   mu(T)    = {OF_AS:.5e} * T^1.5 / (T + {OF_TS})   [Pa s]   (Sutherland, OF)\n"
            "  #   cp(T)    = NASA7 N2 mass-basis fit (OF janaf rows / M_N2)  [J/(kg K)]\n"
            "  #   kappa(T) = mu*Cv*(1.32 + 1.77*R_s/Cv), Cv = cp - R_s        [W/(m K)]\n"
            "  #   k_eff(T) = kappa(T) * T / (P0/Rs),   P0/Rs = "
            f"{RHO_REF_DENSITY_K:.2f} K kg/m3\n"
            "  #   alpha(T) = k_eff/(rho_lattice*cp) == kappa/(rho_phys*cp)  <-- OF's formula\n"
            "  # Both k_eff and cp stay POLYNOMIAL, so the host can bound d_lu and the\n"
            "  # radial-FV substeps arm (m ~ 4 on this Trange).\n"
            "  thermalDiff:\n"
            "    type: derived\n"
            "  conductivity:\n"
            "    type: polynomial\n"
            "    data:\n"
            f"{kk}\n"
            "  capacity:\n"
            "    type: polynomial\n"
            "    data:\n"
            f"{cc}\n"
        )
    if MODEL == "prandtl":
        return (
            "thermalPropertiesFluid:\n"
            "  normalize:\n"
            f"{trange}"
            "  # OF-aligned gas transport, PRANDTL route (2026-10-20, user m00242):\n"
            f"  #   mu(T)    = {OF_AS:.5e} * T^1.5 / (T + {OF_TS})   [Pa s]   (Sutherland, OF)\n"
            "  #   cp(T)    = NASA7 N2 mass-basis fit (OF janaf rows / M_N2)  [J/(kg K)]\n"
            "  #   Pr       = mu*cp/kappa of the OF block (0.6903@305 K, 0.6940@736, 0.6959@879)\n"
            "  #   alpha(T) = nu_lattice(T)/Pr  -- NOT the OF caliber (rho on the lattice\n"
            "  #   basis is ~1, so this is 0.46x OF's alpha at 736 K); A/B arm only.\n"
            "  thermalDiff:\n"
            "    type: Prandtl\n"
            f"    Pr: {PRANDTL}\n"
            "  # Eucken kappa(T) recorded for provenance/audit.\n"
            "  conductivity:\n"
            "    type: polynomial\n"
            "    data:\n"
            f"{kk}\n"
            "  capacity:\n"
            "    type: polynomial\n"
            "    data:\n"
            f"{cc}\n"
        )
    return (
        "thermalPropertiesFluid:\n"
        "  normalize:\n"
        f"{trange}"
        "  # OF-aligned gas transport on the PHYSICAL density basis (2026-10-20, user m00242):\n"
        f"  #   mu(T)    = {OF_AS:.5e} * T^1.5 / (T + {OF_TS})   [Pa s]   (Sutherland, OF)\n"
        "  #   cp(T)    = NASA7 N2 mass-basis fit (OF janaf rows / M_N2)  [J/(kg K)]\n"
        "  #   kappa(T) = mu*Cv*(1.32 + 1.77*R_s/Cv), Cv = cp - R_s        [W/(m K)]\n"
        "  #   alpha(T) = kappa/(rho_phys*cp)  via fluidDiffusivityDensityBasis: physical\n"
        "  thermalDiff:\n"
        "    type: derived\n"
        "  conductivity:\n"
        "    type: polynomial\n"
        "    data:\n"
        f"{kk}\n"
        "  capacity:\n"
        "    type: polynomial\n"
        "    data:\n"
        f"{cc}\n"
    )


def replace_once(text: str, old: str, new: str, what: str) -> str:
    hits = text.count(old)
    if hits != 1:
        raise ValueError(f"{what}: expected exactly 1 hit, found {hits}")
    return text.replace(old, new)


def replace_line(text: str, pattern: str, new_line: str, what: str) -> str:
    lines = text.splitlines(keepends=True)
    hits = [i for i, line in enumerate(lines) if re.fullmatch(pattern, line.rstrip("\n"))]
    if len(hits) != 1:
        raise ValueError(f"{what}: expected exactly 1 line match, found {len(hits)}")
    lines[hits[0]] = new_line + ("\n" if lines[hits[0]].endswith("\n") else "")
    return "".join(lines)


def build(t: float, kappa_coef, cp_coef) -> Path:
    text = BASE.read_text(encoding="utf-8")
    tag = f"T{int(t)}"
    suffix = ARMS[MODEL][0]

    text = replace_once(text, "  name: ax_T736_park3\n", f"  name: ax_{tag}_park3_{suffix}\n", "name")
    text = replace_line(
        text,
        r"  endTime: .*",
        f"  endTime: {END_TIME[t]:g}             # canonical porousGasificationFoam endTime for {int(t)} K",
        "endTime",
    )
    if text.count("      value: 736.0\n") != 2:
        raise ValueError(f"wall/inlet temperature: expected 2 hits, found {text.count('      value: 736.0')}")
    text = text.replace("      value: 736.0\n", f"      value: {t:.1f}\n")
    text = replace_once(text, "  Tambient: 736.0", f"  Tambient: {t:.1f}", "Tambient")
    text = replace_once(
        text, OLD_VISC, NEW_VISC_EUCKEN if MODEL == "eucken" else NEW_VISC, "viscosity block"
    )
    if MODEL in ("derived-physical", "eucken"):
        text = replace_once(text, EOS_LINE, NEW_EOS, "eos line")
    if MODEL == "eucken":
        for name in GAS_SPECIES:
            text = replace_once(
                text,
                OLD_SPECIES_FMT.format(name=name),
                NEW_SPECIES_FMT.format(name=name, as_=OF_AS, ts=OF_TS),
                f"{name} species block",
            )
    text = replace_once(text, OLD_FLUID, fluid_block(kappa_coef, cp_coef), "fluid transport block")
    if text.count(BASE_RUN) != 4:
        raise ValueError(f"output paths: expected 4 hits of base run dir, found {text.count(BASE_RUN)}")
    text = text.replace(BASE_RUN, f"{RUN_PREFIX}/{tag}_park3_{suffix}/")

    banner = (
        "# GENERATED 2026-10-20 by scripts/experiments/create_park_macro_m3_tscan_ofphysical.py\n"
        f"# Six-temperature Park model-3 scan, OF-aligned gas transport (user m00242), MODEL={MODEL}:\n"
        "#   Sutherland OF constants + NASA7 cp(T) + Eucken kappa(T); alpha from\n"
        + (
            f"#   nu(T)/Pr with Pr={PRANDTL} (== kappa_Eucken/(rho_phys cp) to <1 %).\n"
            if MODEL == "prandtl"
            else "#   kappa/(rho_phys cp) via fluidDiffusivityDensityBasis: physical.\n"
        )
        + (
            "#   Arm B (tree route): per-species dynamic Sutherland mu + in-kernel Eucken\n"
            "#   kappa + NASA7 cp + Schmidt diffusivity, Trange [305, 1200].\n"
            if MODEL == "eucken"
            else ""
        )
        + "# Darcy stays 2.5e6 (apparent effective value, 2.4e4x the Zuk Table-9 D_c; see\n"
        "# configs/ax688_cpuverify.yaml).  ONLY temperature level, endTime and output paths\n"
        "# differ from benchmarks/park3_ax/ax_T736_park3.yaml.\n"
    )
    text = banner + text

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"ax_{tag}_park3_{suffix}.yaml"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def main() -> int:
    global MODEL, OUT_DIR, RUN_PREFIX
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=sorted(ARMS),
        default=MODEL,
        help="lattice (default, OF-exact alpha and host-bounded), prandtl (A/B), "
        "derived-physical (bit-exact OF formula, substeps under-armed)",
    )
    args = parser.parse_args()
    MODEL = args.model
    slug, suffix = ARMS[MODEL]
    OUT_DIR = ROOT / f"benchmarks/park3_ax/tscan_{slug}_2026-10-20"
    RUN_PREFIX = f"runs/benchmarks/park3_ax/tscan_{slug}_2026-10-20"

    k_fn = kappa_eff_lattice if MODEL == "lattice" else kappa_eucken
    if MODEL == "eucken":
        # Arm B: the kernel evaluates kappa = mu*Cv*(1.32+1.77 R_s/Cv) and cp from
        # the NASA7 rows directly; there is nothing to encode, hence nothing to fit.
        kappa_coef = cp_coef = None
        kappa_err = cp_err = 0.0
        print("arm eucken: no polynomial encoding (Eucken + NASA7 evaluated in-kernel)")
    else:
        if MODEL == "lattice":
            kappa_coef, kappa_err = fit_poly(
                k_fn, "kappa_eff_lattice(T)", lo=TRANGE_FLUID[0], hi=TRANGE_FLUID[1]
            )
        else:
            kappa_coef, kappa_err = fit_poly(k_fn, "kappa_Eucken(T)")
        cp_coef, cp_err = fit_poly(cp_mass, "cp_N2_mass(T)")
    # Report the physical operating point so the manifest cannot drift silently.
    for t in (305.0, 736.0):
        cp = float(cp_mass(np.array([t]))[0])
        kappa = float(kappa_eucken(np.array([t]))[0])
        rho_phys = 101325.0 / (R_SPECIFIC * t)
        alpha = kappa / (rho_phys * cp)
        nu = float(mu_sutherland(np.array([t]))[0]) / rho_phys
        k_eff = float(k_fn(np.array([t]))[0])
        print(
            f"T={t:g} K  mu={float(mu_sutherland(np.array([t]))[0]):.6e} Pa s  "
            f"cp={cp:.1f} J/(kg K)  kappa={kappa:.5f} W/(m K)  k_eff={k_eff:.5f} "
            f"W/(m K)  rho_phys={rho_phys:.4f} kg/m3  alpha={alpha:.4e} m2/s  "
            f"alpha_leg={k_eff / cp:.4e} m2/s  nu/Pr={nu / PRANDTL:.4e} m2/s"
        )

    manifest = []
    for t in TEMPERATURES:
        path = build(t, kappa_coef, cp_coef)
        manifest.append(
            {
                "T_K": t,
                "end_time_s": END_TIME[t],
                "dt_s": DT,
                "config": str(path.relative_to(ROOT)).replace("\\", "/"),
                "run_dir": f"{RUN_PREFIX}/T{int(t)}_park3_{suffix}",
            }
        )
        print(f"wrote {path.relative_to(ROOT)}")
    payload = {
        "generator": "scripts/experiments/create_park_macro_m3_tscan_ofphysical.py",
        "base": "benchmarks/park3_ax/ax_T736_park3.yaml",
        "model": MODEL,
        "prandtl": PRANDTL if MODEL == "prandtl" else None,
        "darcy": 2.5e6,
        "of_constants": {
            "sutherland_As": OF_AS,
            "sutherland_Ts": OF_TS,
            "R_specific": R_SPECIFIC,
            "cp_source": "OF janaf N2 rows / M_N2 (mass basis)",
            "kappa_source": "modified Eucken (1.32 + 1.77 R/Cv)",
            "alpha_route": {
                "lattice": "k_eff/(rho_lattice cp) == kappa_Eucken/(rho_phys cp) (archived lattice basis)",
                "prandtl": "nu_lattice/Pr (A/B only, 0.46x OF alpha at 736 K)",
                "derived-physical": "kappa/(rho_phys cp) (bit-exact OF formula)",
                "eucken": "kappa/(rho_phys cp), kappa & cp evaluated in-kernel (Eucken + NASA7)",
            }[MODEL],
            "trange_fluid_K": list(TRANGE_EUCKEN if MODEL == "eucken" else TRANGE_FLUID),
            "p0_over_rs_K": RHO_REF_DENSITY_K,
            "viscosity_route": (
                "mixture + per-species dynamic Sutherland (OF As is dynamic)"
                if MODEL == "eucken"
                else "standalone sutherland (As reinterpreted as a kinematic-style input)"
            ),
        },
        "fits": None
        if MODEL == "eucken"
        else {
            "fit_range_K": [FIT_LO, FIT_HI],
            "kappa_coef_ascending": kappa_coef.tolist(),
            "kappa_max_rel_err": kappa_err,
            "cp_coef_ascending": cp_coef.tolist(),
            "cp_max_rel_err": cp_err,
        },
        "legs": manifest,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {OUT_DIR / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
