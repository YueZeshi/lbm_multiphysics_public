"""Fit the 3D twin's fluid-conductivity polynomial to the ax Eucken kappa(T).

Role:
    Host-side arithmetic that reproduces the ax Eucken conductivity law for the park6
    carrier gas and re-books it for the 2D/3D ``POLYNOMIAL`` conductivity arm.

    ax (``src/LBM/LBM_ax/_step_sources.py:496-500``) evaluates

        cp(T) = R_u * (a1 + a2 T + a3 T^2 + a4 T^3 + a5 T^4)      [NASA7, mass basis]
        Cv(T) = cp(T) - R_s
        mu(T) = As * T^1.5 / (T + Ts)                              [Sutherland, dynamic]
        k(T)  = mu(T) * Cv(T) * (1.32 + 1.77 * R_s / Cv(T))

    and combines it with the PHYSICAL gas density ``rho_g = P0 / (R_s T)``:

        alpha_SI(T) = k(T) / (rho_g(T) * cp(T))

    2D/3D have no Eucken arm; their DERIVED diffusivity is
    ``D = kappa / (rho_lattice * cp)`` (``src/LBM/common/_thermal_base.py:16-34``) with
    ``rho_lattice ~ 1`` for the resting carrier.  Matching alpha_SI therefore requires

        kappa_poly(T) = k(T) / rho_g(T) = k(T) * R_s * T / P0.

    The script fits a quartic to that target on the campaign's working band
    (305-900 K), reports the fit error, and writes the coefficients for
    ``build_park6_3d.py``.

Callers:
    scripts/experiments/build_park6_3d.py (imports ``fit_for_leg``),
    tests/docs/experiments/park6_3d_2026-11-01/ (evidence JSON).

Units: T [K], mu [Pa s], cp [J/(kg K)], k [W/(m K)], P0 [Pa], R_s [J/(kg K)].
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
SRC_DIR = REPO / "configs" / "park6_ofaligned_2026-10-29"
P0_DEFAULT = 100000.0  # ax gasState.referencePressure of the park6 campaign
R_UNIVERSAL = 8.314441
M_N2 = 28.0134e-3
EUCKEN_C1, EUCKEN_C2 = 1.32, 1.77
FIT_BAND = (305.0, 900.0)


def fluid_gas_refs(cfg: dict) -> dict:
    """Return (As, Ts, R_s, P0, nasa ranges, nasa rows) from an ax leg config."""
    visc = cfg["flowProperties"]["viscosity"]
    nasa = cfg["thermalPropertiesFluid"]["capacity"]
    gas_state = cfg["flowProperties"].get("gasState", {})
    return {
        "As": float(visc["As"]),
        "Ts": float(visc["Ts"]),
        "R_s": R_UNIVERSAL / M_N2,
        "P0": float(gas_state.get("referencePressure", P0_DEFAULT)),
        "ranges": [float(x) for x in nasa["Trange"]],
        "rows": [[float(c) for c in row] for row in nasa["data"]],
    }


def _cp_mass(T: float, refs: dict) -> float:
    t_lo, t_mid, _t_hi = refs["ranges"]
    if not (t_lo <= T <= refs["ranges"][2]):
        raise ValueError(f"T={T:g} K outside NASA7 band {refs['ranges']}")
    row = refs["rows"][0] if T < t_mid else refs["rows"][1]
    poly = row[0] + T * (row[1] + T * (row[2] + T * (row[3] + T * row[4])))
    return R_UNIVERSAL * poly


def eucken_k(T: float, refs: dict) -> float:
    """ax corrected-Eucken conductivity k(T) [W/(m K)]."""
    mu = refs["As"] * T**1.5 / (T + refs["Ts"])
    cp = _cp_mass(T, refs)
    cv = cp - refs["R_s"]
    return mu * cv * (EUCKEN_C1 + EUCKEN_C2 * refs["R_s"] / cv)


def lattice_k(T: float, refs: dict) -> float:
    """kappa the 2D/3D lattice book needs so that alpha matches ax's physical alpha."""
    rho_g = refs["P0"] / (refs["R_s"] * T)
    return eucken_k(T, refs) / rho_g


def fit_for_leg(cfg: dict, band: tuple[float, float] = FIT_BAND) -> dict:
    """Quartic fit of ``lattice_k(T)`` on ``band``; returns coeffs + fit diagnostics."""
    refs = fluid_gas_refs(cfg)
    temps = np.linspace(band[0], band[1], 241)
    target = np.array([lattice_k(float(T), refs) for T in temps])
    coeffs = np.polyfit(temps, target, 4)[::-1]  # highest power first -> c0..c4
    fitted = [float(coeffs[0] + T * (coeffs[1] + T * (coeffs[2] + T * (coeffs[3] + T * coeffs[4]))))
              for T in temps]
    rel = np.abs(np.array(fitted) - target) / target
    return {
        "band": list(band),
        "coeffs": [float(c) for c in coeffs],
        "max_rel_err": float(rel.max()),
        "kappa_lattice": {f"{t:g}": lattice_k(t, refs) for t in (305.0, 600.0, 900.0)},
        "kappa_physical": {f"{t:g}": eucken_k(t, refs) for t in (305.0, 600.0, 900.0)},
        "rho_g": {f"{t:g}": refs["P0"] / (refs["R_s"] * t) for t in (305.0, 600.0, 900.0)},
        "P0": refs["P0"],
        "R_s": refs["R_s"],
    }


def main() -> int:
    out = {}
    for t_leg in (633, 688, 736, 783, 831, 879):
        cfg = yaml.safe_load((SRC_DIR / f"T{t_leg}_park6.yaml").read_text(encoding="utf-8"))
        out[str(t_leg)] = fit_for_leg(cfg)
    dest = REPO / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01" / "conductivity_fit.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    leg = out["879"]
    print(f"T879 fit band {leg['band']} max_rel_err={leg['max_rel_err']:.3e}")
    print("coeffs =", [round(c, 8) for c in leg["coeffs"]])
    for T in ("305", "600", "900"):
        print(f"  T={T}: k_phys={leg['kappa_physical'][T]:.5f} W/mK, "
              f"rho_g={leg['rho_g'][T]:.4f}, k_lattice={leg['kappa_lattice'][T]:.5f}")
    print(f"wrote {dest.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
