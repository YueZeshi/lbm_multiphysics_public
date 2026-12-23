"""Static checks of the claims made about the Park3 model terms.

Role:
    Answer, from the archived t=0 field and the archived sampling series, the
    parts of the model-term review that need no new solver run: the band
    radiation book (total power, spatial concentration, per-cell temperature
    rate), the solid capacity/diffusivity book identity, the size of the
    born-gas enthalpy term, and the local-gas-property scope.
Callers:
    Invoked directly with the repository virtualenv Python:
    .venv/Scripts/python.exe scripts/experiments/park3_model_term_static_checks.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / 'runs/park3_ofaligned_2026-10-28/ckpt_T879/step_0000000.npz'
SAMPLE = ROOT / 'runs/park3_ofaligned_2026-10-28/T879'
OUT = ROOT / 'tests/docs/experiments/park3_modelterm_probe_2026-10-28'

SIGMA = 5.670374419e-8
DX = 0.001
R_PELLET = 0.0127
T_AMB = 879.0
T_REF_SOLID = 250.0
SCALE_SOLID = 2050.0  # thermalPropertiesSolid.normalize.Trange = [250, 2300]
# Solid properties as written in configs/park3_ofaligned_2026-10-28/T879.yaml:107-148.
CP_WOOD, K_WOOD = 1800.0, 0.2046
CP_CHAR, K_CHAR = 1054.0, 0.0936
CP_INTER = 1054.0
RHO_INTRINSIC, EPS0 = 1050.0, 0.4
RHO_APP = RHO_INTRINSIC * (1.0 - EPS0)  # 630 kg/m3, initial apparent density
# OF v2606 originals: data/reference/of_case_macroTGA_879K/constant__thermophysicalProperties
K_OF_WOOD, K_OF_CHAR = 0.341, 0.156
CP_OF_WOOD, CP_OF_CHAR = 1800.0, 1054.0
RHO_OF_MATRIX = 1050.0
P_OF_RAD_20S = 301.4 / 20.0  # 301.4 J in 20 s from reports/§7.25 ledger
DT = 0.0025
H_EXCHANGE = 2.0
SAV = 1.0e5


def read_series(name: str):
    path = SAMPLE / name
    rows = [line.split(',') for line in path.read_text(encoding='utf-8').splitlines()
            if line and not line.startswith(('#', 't ('))]
    return np.array([[float(x) for x in row] for row in rows])


def ideal_gas_cp_n2(T: float) -> float:
    """N2 cp from the NASA7 rows in the aligned config (mass basis, J/kg/K).

    The rows are molar Cp/Ru divided by M in kg/kmol, so the mass-basis value is
    ``cp = sum(a_i T^i) * Ru / 1000`` (src/LBM/LBM_ax/_eucken.py:65-66).
    """
    low = [117.75364646919, 0.050270227819544, -0.00014147586512169,
           2.0138647932775e-07, -8.7274661412039e-11]
    high = [104.47285941728, 0.053116722711274, -2.0293002634454e-05,
            3.604346491322e-09, -2.4107569948667e-13]
    coef = low if T < 1000.0 else high
    cp_over_ru_per_m = sum(coef[i] * T ** i for i in range(5))
    return cp_over_ru_per_m * 8314.46261815324 / 1000.0


def radiation_book(ckpt: Path) -> dict:
    z = np.load(ckpt)
    nx, nr = z['solid'].shape
    r = (np.arange(nx) + 0.5) * DX
    vol = (2.0 * math.pi * r * DX * DX)[:, None] * np.ones((1, nr))
    solid = z['solid'].astype(np.float64)
    rhos = z['rhos'].astype(np.float64)
    emiss = z['TS_emissivity'].astype(np.float64)
    sv = z['TS_radiation_surface'].astype(np.float64) / DX  # 1/m
    Ts = T_REF_SOLID + z['TS_S'].astype(np.float64) * SCALE_SOLID
    dT4 = T_AMB ** 4 - Ts ** 4
    rad = np.where(rhos > 0.0, emiss * SIGMA * sv * dT4, 0.0)  # W/m3
    power = rad * vol
    total = float(power.sum())
    band = sv > 0.0
    gain_area = float((sv * vol).sum())  # m2, equals gain * A for the band book
    a_sphere = 4.0 * math.pi * R_PELLET ** 2
    cut = band & (solid < 0.99 * np.abs(solid).max())
    dTdt = np.zeros_like(rad)
    nz = band & (rhos > 0.0)
    dTdt[nz] = rad[nz] / (CP_WOOD * rhos[nz])
    band_dTdt = dTdt[band]
    shares = np.sort(power[band] / total)[::-1]
    cell_mass = rhos * vol
    band_mass = float(cell_mass[band].sum())
    cut_mass_share = float(cell_mass[cut].sum() / band_mass)
    return {
        'cells_with_band_source': int(band.sum()),
        'band_source_integral_m2': gain_area,
        'sphere_area_m2': a_sphere,
        'gain_from_integral': gain_area / a_sphere,
        'total_power_t0_W': total,
        'of_reference_power_W': P_OF_RAD_20S,
        'ratio_to_of': total / P_OF_RAD_20S,
        'blackbody_bound_W': SIGMA * a_sphere * dT4[band].max(),
        'cut_cell_power_share': float(power[cut].sum() / total),
        'cut_cell_mass_share': cut_mass_share,
        'cut_cell_power_over_mass_share': float(power[cut].sum() / total) / cut_mass_share,
        'cut_cell_count': int(cut.sum()),
        'largest_single_cell_share': float(shares[0]),
        'top5_share': float(shares[:5].sum()),
        'dTdt_K_per_s_min': float(band_dTdt.min()),
        'dTdt_K_per_s_median': float(np.median(band_dTdt)),
        'dTdt_K_per_s_max': float(band_dTdt.max()),
        'dTdt_max_over_median': float(band_dTdt.max() / np.median(band_dTdt)),
        'max_dT_per_step_K': float(band_dTdt.max() * DT),
        'band_temperature_spread_K_t0': float(Ts[band].max() - Ts[band].min()),
    }


def solid_book() -> dict:
    d_wood = K_WOOD / (CP_WOOD * RHO_APP)
    d_char = K_CHAR / (CP_CHAR * RHO_APP)
    d_of_wood = K_OF_WOOD * (1 - EPS0) / (CP_OF_WOOD * RHO_OF_MATRIX * (1 - EPS0))
    d_of_char = K_OF_CHAR * (1 - EPS0) / (CP_OF_CHAR * RHO_OF_MATRIX * (1 - EPS0))
    return {
        'D_wood_m2_s': d_wood,
        'D_char_m2_s': d_char,
        'D_of_wood_m2_s': d_of_wood,
        'D_of_char_m2_s': d_of_char,
        'rel_diff_wood': abs(d_wood - d_of_wood) / d_of_wood,
        'rel_diff_char': abs(d_char - d_of_char) / d_of_char,
        'alpha_if_instantaneous_rhos_t0_over_alpha_book': 1.0,
        'note': 'D = k/(cp*rhos_ref); k = 0.6*K_OF and rhos_ref = 630 = 1050*0.6 cancel exactly',
    }


def capacity_evolution() -> dict:
    wood = read_series('wood_S_global_integral.csv')
    inter = read_series('intermediate_S_global_integral.csv')
    char = read_series('char_S_global_integral.csv')
    t = wood[:, 0]
    mass = wood[:, 1] + inter[:, 1] + char[:, 1]
    m0 = mass[0]
    ratio = mass / m0
    idx_half = int(np.argmax(ratio < 0.5)) if np.any(ratio < 0.5) else -1
    dm = np.gradient(mass, t)
    ts = read_series('TS_center_point.csv')
    ts_k = ts[:, 1]
    T_at = np.interp(t, ts[:, 0], ts_k)
    # Energy rate that the ddt(rho*cp*T) form carries as T*d(rho*cp)/dt but the
    # LBM dT-form drops: T * cp * |dm/dt|, global (whole pellet).
    transient_rate = T_at * CP_WOOD * np.abs(dm)
    # Sensible heating rate of the whole pellet, for scale.
    sensible_rate = np.abs(CP_WOOD * np.gradient(mass * T_at, t))
    return {
        't_half_mass_s': float(t[idx_half]) if idx_half >= 0 else None,
        'mass_ratio_final': float(ratio[-1]),
        'alpha_inst_over_book_final': float(1.0 / ratio[-1]),
        'rho_cp_ratio_final': float(ratio[-1]),
        'peak_transient_rate_W': float(transient_rate.max()),
        'mean_transient_rate_W': float(transient_rate.mean()),
        'peak_sensible_rate_W': float(sensible_rate.max()),
        'centre_temperature_final_K': float(ts_k[-1]),
    }


def born_gas_enthalpy() -> dict:
    wood = read_series('wood_S_global_integral.csv')
    inter = read_series('intermediate_S_global_integral.csv')
    char = read_series('char_S_global_integral.csv')
    t = wood[:, 0]
    mass = wood[:, 1] + inter[:, 1] + char[:, 1]
    dmdt = -np.gradient(mass, t)
    ts = read_series('TS_center_point.csv')
    tf = read_series('TF_center_point.csv')
    ts_k = np.interp(t, ts[:, 0], ts[:, 1])
    tf_k = np.interp(t, tf[:, 0], tf[:, 1])
    cp_g = np.array([ideal_gas_cp_n2(max(T, 300.0)) for T in tf_k])
    heat_up_gas = float(np.trapezoid(dmdt * cp_g * (ts_k - tf_k), t))
    return {
        'born_mass_kg': float(mass[0] - mass[-1]),
        'cp_gas_range_J_per_kgK': [float(cp_g.min()), float(cp_g.max())],
        'max_TS_minus_TF_K': float((ts_k - tf_k).max()),
        'integral_heatUpGas_J_final_time': heat_up_gas,
        'final_time_s': float(t[-1]),
    }


def local_gas_scope() -> dict:
    mu_ratio = ((879.0 / 305.0) ** 1.5) * ((305.0 + 170.672) / (879.0 + 170.672))
    d_ratio = (879.0 / 305.0) ** 1.75
    rho_305 = 100000.0 / (296.8 * 305.0)
    rho_879 = 100000.0 / (296.8 * 879.0)
    cp_305 = ideal_gas_cp_n2(305.0)
    cp_879 = ideal_gas_cp_n2(879.0)
    tau_305 = rho_305 * cp_305 / (H_EXCHANGE * SAV)
    tau_879 = rho_879 * cp_879 / (H_EXCHANGE * SAV)
    return {
        'sutherland_mu_ratio_879_over_305': mu_ratio,
        'species_D_ratio_if_T_power_1p75': d_ratio,
        'gas_exchange_time_constant_s_305': tau_305,
        'gas_exchange_time_constant_s_879': tau_879,
        'note': ('aligned config already carries local mu(T) (Sutherland), local k_g(T) '
                 '(eucken from mu and NASA7 cp), NASA7 cp(T) and compressible rho(p,T); '
                 'the fixed-per-temperature input left is the species diffusivity '
                 '1.08306182872e-4 m2/s'),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        'radiation_book_t0': radiation_book(CKPT),
        'solid_book': solid_book(),
        'capacity_evolution_879': capacity_evolution(),
        'born_gas_enthalpy_879': born_gas_enthalpy(),
        'local_gas_scope': local_gas_scope(),
    }
    (OUT / 'static_checks.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for key, value in result.items():
        print(key)
        for k2, v2 in value.items():
            print(f'  {k2}: {v2}')
    print(f'\nwritten: {(OUT / "static_checks.json").relative_to(ROOT)}')


if __name__ == '__main__':
    main()
