#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Non-isothermal coupling scale table for the ax pyrolysis family.

Role: decision instrument for the "temperature -> flow" coupling question.  It
answers, from a production config plus (optionally) an archived sampling dir,
how big each *missing* variable-density term is, so that the fix order is set by
numbers rather than by narrative.

Callers: manual judgement runs (this file prints the table); the paired gate
``tests/misc/test_ax_nonisothermal_scales.py`` runs the pure functions with
synthetic inputs and tampering probes.  Nothing here imports Taichi.

Why this exists : the ax strict flow kernels never read the thermal
field (see ``ax_thermal_flow_coupling_census.py`` for the structural proof), so
the gas density is a purely mechanical variable.  The OpenFOAM reference
(Zuk 2022, porousGasificationFoam) writes continuity/momentum with rho_f and an
explicit ``d p / p0 = 1.6e-4`` in its bed case -- i.e. low-Mach variable density:
the *thermodynamic* pressure is uniform and rho_f = p0/(R T) is slaved to the
temperature.  This table sizes what that costs us to omit.

Subcommands
-----------
ladder    property ladder rho_g(T), mu(T), nu(T), alpha(T) vs the declared
          constant viscosity -- what the hot pore gas actually is.
budget    divergence budget in m^3/s: imposed throughput vs pyrolysis gas
          production vs thermal expansion (measured heating rate from archive).
buoyancy  Gr / Ra / Re and Gr/Re^2 for the annulus, per furnace temperature:
          is a buoyancy term needed at all, and would Boussinesq be valid.
acoustic  lattice sound speed vs physical, and the delta-rho the lattice can
          carry vs the delta-rho the temperature demands: why the density must
          be split into thermodynamic + fluctuation instead of just "let rho
          follow 1/T" in the weakly-compressible field.
all       the four above plus the ranked verdict.

Conventions and provenance are printed with every table; every number is either
read from the config, read from the archive, or computed from a stated formula.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# gas data (stated, not fitted)
# ---------------------------------------------------------------------------
# Sutherland form used by the solver: mu = As * T**1.5 / (T + Ts)   [Pa s]
# The solver's own defaults (LBM2D/_core.py:579, LBM3D/_core.py:154) reproduce
# N2/air to a few percent over 300-900 K; they are used here unchanged so the
# table measures OUR model's intent, not a literature curve.
SUTHERLAND_DEFAULT = (1.6e-6, 170.0)
R_UNIVERSAL = 8.314462618          # J/mol/K
P_ATM = 101325.0                   # Pa -- the datum the lattice does not carry
G_EARTH = 9.81                     # m/s^2


def mu_sutherland(T, As=SUTHERLAND_DEFAULT[0], Ts=SUTHERLAND_DEFAULT[1]):
    """Dynamic viscosity [Pa s] in the solver's own Sutherland form."""
    return As * T ** 1.5 / (T + Ts)


def rho_ideal(T, p=P_ATM, molemass=28.0):
    """Ideal-gas density [kg/m3] at the thermodynamic pressure p.

    ``molemass`` is in g/mol, the config's ``chemicalProperties.species.*.molemass``
    convention (the loader divides by 1000 on the way to the solver).
    """
    return p / ((R_UNIVERSAL / (molemass * 1e-3)) * T)


def nu_gas(T, p=P_ATM, molemass=28.0):
    """Kinematic viscosity [m2/s] = mu/rho of the same ideal gas."""
    return mu_sutherland(T) / rho_ideal(T, p, molemass)


def k_from_poly(coeffs, T):
    """Evaluate the config's conductivity polynomial (Horner, config order)."""
    out = 0.0
    for c in reversed(list(coeffs)):
        out = out * T + c
    return out


def property_ladder(temperatures, nu_declared, molemass=28.0, kappa_poly=None,
                    cp=1000.0):
    """Return the ladder rows: rho_g, mu, nu and their ratios to the declared value.

    ``nu_declared`` is ``flowProperties.viscosity.value`` -- the solver treats it
    as a *kinematic* viscosity and holds it constant (set_viscosity stores
    visco = nu*dt/dx^2 and every ax kernel reads that scalar).
    """
    rows = []
    for T in temperatures:
        mu = mu_sutherland(T)
        rho = rho_ideal(T, molemass=molemass)
        nu = mu / rho
        row = {
            "T": T,
            "mu_Pa_s": mu,
            "rho_kg_m3": rho,
            "nu_m2_s": nu,
            "nu_over_declared": nu / nu_declared,
            "rho_over_rho305": rho / rho_ideal(305.0, molemass=molemass),
        }
        if kappa_poly is not None:
            # The ofalign_kt family folds the ideal-gas dilution into the declared
            # conductivity polynomial: kappa_eff(T) = kappa_N2(T) * T/305, so that
            # the kernel's DERIVED branch -- which divides by the *lattice* density,
            # pinned near 1 because nothing links rho to T -- returns the physical
            # alpha.  Report both sides of that hack.
            kappa_eff = k_from_poly(kappa_poly, T)
            row["alpha_kernel_m2_s"] = kappa_eff / cp
            row["alpha_true_m2_s"] = kappa_eff / (T / 305.0) / (rho * cp)
            row["alpha_kernel_over_true"] = row["alpha_kernel_m2_s"] / row["alpha_true_m2_s"]
        rows.append(row)
    return rows


def divergence_budget(pipe_radius, tube_length, pellet_radius, inlet_velocity,
                      gas_temperatures_K, tau_heat_s, mass_loss_rate_kg_s,
                      T_gas_local):
    """Volumetric source strengths [m3/s] competing for the same outflow.

    imposed   = U_in * pi R_pipe^2
    expansion = V_gas * ln(T_final/T_initial) / tau_heat
                (isobaric ideal gas: dV/V = dT/T, integrated)
    product   = m_dot / rho_g(T_local)
                (the pyrolysis gas the model DOES inject, in its own units)
    """
    imposed = inlet_velocity * math.pi * pipe_radius ** 2
    v_pellet = 4.0 / 3.0 * math.pi * pellet_radius ** 3
    v_void = math.pi * pipe_radius ** 2 * tube_length - v_pellet
    ratio = max(gas_temperatures_K) / min(gas_temperatures_K)
    expansion = v_void * math.log(ratio) / tau_heat_s if tau_heat_s > 0 else float("nan")
    product = mass_loss_rate_kg_s / rho_ideal(T_gas_local)
    return {"imposed_m3_s": imposed, "expansion_m3_s": expansion,
            "product_m3_s": product, "void_volume_m3": v_void,
            "ln_T_ratio": math.log(ratio)}


def buoyancy_scales(characteristic_length, delta_T, T_mean, velocity):
    """Gr, Ra, Re and the mixed-convection discriminator Gr/Re^2.

    beta_T = 1/T for an ideal gas (that identity is exactly why Boussinesq's
    "constant beta" is only the linearisation of the variable-density form).
    """
    nu = nu_gas(T_mean)
    alpha = nu / 0.71                     # Pr ~ 0.71 for N2, stated
    beta_T = 1.0 / T_mean
    Gr = G_EARTH * beta_T * delta_T * characteristic_length ** 3 / nu ** 2
    Re = velocity * characteristic_length / nu if velocity > 0 else float("nan")
    return {"nu_m2_s": nu, "Gr": Gr, "Ra": Gr * 0.71, "Re": Re,
            "Gr_over_Re2": Gr / Re ** 2 if velocity > 0 else float("inf"),
            "delta_rho_over_rho": 1.0 - 1.0 / (1.0 + delta_T / T_mean)}


def acoustic_limit(dx, dt, cs_lattice=math.sqrt(1.0 / 3.0), T=688.0,
                   molemass=28.0):
    """Lattice vs physical pressure capacity: why rho(T) cannot live in G.

    c_phys_lattice = cs_lu * dx/dt is the speed at which a density disturbance
    propagates in the model; the real isothermal sound speed of N2 sets the
    pressure datum.  Their ratio is how much too "soft" the lattice is as a
    pressure carrier, i.e. how large delta-rho must be to carry a given delta-p.
    """
    c_lat = cs_lattice * dx / dt
    R_spec = R_UNIVERSAL / (molemass * 1e-3)
    c_iso = math.sqrt(R_spec * T)
    # Pressure capacity is a modulus, so the inflation is the SQUARED speed ratio:
    # dp_lu = dp_phys * dt^2/(rho_ref dx^2) and p_lu = cs_lu^2 rho_lu, while
    # dp/p|phys = dp/(rho R T).  Same quantity AGENTS records as "压强容量差 ~1.5e7".
    capacity_ratio = (c_iso / c_lat) ** 2
    rho = rho_ideal(T, molemass=molemass)
    dp_over_p = 1.6e-4                    # Zuk 2022 Sec.5.6 measured bed value
    return {"c_lattice_m_s": c_lat, "c_physical_isothermal_m_s": c_iso,
            "capacity_ratio": capacity_ratio,
            "dp_over_p_reference": dp_over_p,
            "drho_over_rho_lattice_for_reference_dp": dp_over_p * capacity_ratio,
            "drho_over_rho_demanded_by_T": 1.0 - rho / rho_ideal(305.0, molemass=molemass)}


# ---------------------------------------------------------------------------
# config / archive readers (no Taichi, no solver)
# ---------------------------------------------------------------------------
def read_config(path):
    import yaml
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def config_numbers(cfg):
    """Pull the numbers this instrument needs; raise loudly if a key is missing."""
    def req(section, *keys):
        node = cfg.get(section)
        if node is None:
            raise KeyError(f"config has no '{section}' section")
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                raise KeyError(f"config missing {section}.{k}")
            node = node[k]
        return node

    dx = req("spaceControl", "DX")
    dt = req("timeControl", "DT")
    geom = cfg["spaceControl"]["geometry"]
    nu = req("flowProperties", "viscosity")
    if isinstance(nu, dict):
        if str(nu.get("type", "constant")).lower() != "constant":
            raise KeyError("this table reads a constant declared viscosity")
        nu_val = float(nu["value"])
    else:
        nu_val = float(nu)
    sc = cfg.get("thermalPropertiesFluid", {}).get("normalize", {}).get("Trange")
    cap = cfg.get("thermalPropertiesFluid", {}).get("capacity", {}).get("value", 1000.0)
    kappa_poly = cfg.get("thermalPropertiesFluid", {}).get("conductivity", {}).get("data")
    inlet = cfg["boundaryCondition"]["down"]["flow"].get("velocity", [0, 0, 0])
    u_in = abs(float(inlet[1] if len(inlet) > 1 else 0.0))
    # spaceControl.geometry is [Lx, Ly] (ax: radial extent, axial extent) -- a flat
    # pair of floats in this family, and a list of such pairs in multi-zone configs.
    if isinstance(geom[0], (list, tuple)):
        pipe_r, tube_l = float(geom[0][0]), float(geom[0][1])
    else:
        pipe_r, tube_l = float(geom[0]), float(geom[1])
    pellet = cfg["geometry"]["wood_particle"]
    pellet_r = float(pellet["radius"])
    molemass = float(cfg["chemicalProperties"]["species"]["N2"]["molemass"])
    return {"dx": dx, "dt": dt, "nu_declared": nu_val, "pipe_r": pipe_r,
            "tube_l": tube_l, "pellet_r": pellet_r, "u_in": u_in,
            "Trange": sc, "cp": float(cap), "kappa_poly": kappa_poly,
            "molemass": molemass}


def read_point_csv(path):
    """Return (t, values) from a sampler point CSV (2-column, one comment line)."""
    t, v = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        rows = [ln for ln in fh if not ln.startswith("#")]
    rdr = csv.reader(rows)
    header = next(rdr)
    for row in rdr:
        if not row or row[0].strip() == "":
            continue
        try:
            t.append(float(row[0]))
            v.append(float(row[1]))
        except (TypeError, ValueError):
            continue
    return t, v, header


def heating_time(t, v, T_start, T_end):
    """Elapsed time to go from T_start to T_end in a sampled trajectory (s)."""
    first = None
    last = None
    for ti, vi in zip(t, v):
        if first is None:
            first = (ti, vi)
        last = (ti, vi)
    if first is None:
        raise ValueError("empty CSV")
    if v[0] > T_end:
        raise ValueError("series never starts below T_end -- cannot measure heating")
    idx = [i for i, vi in enumerate(v) if vi >= T_end]
    if not idx:
        return float("nan"), (first[1], last[1])
    i_end = idx[0]
    t_end = t[i_end]
    # time spent heating from within 5 K of the start value
    i0 = 0
    for i, vi in enumerate(v):
        if vi >= T_start + 5.0:
            i0 = i
            break
    dt_heat = t_end - t[i0]
    return dt_heat, (v[i0], v[i_end])


def mass_loss_rate(t, m_series):
    """Peak 10 s-secant |dm/dt| [kg/s] from a global-integral loss series."""
    best = 0.0
    best_t = float("nan")
    w = 10.0
    for i, ti in enumerate(t):
        j = None
        for k in range(i + 1, len(t)):
            if t[k] - ti <= w:
                j = k
            else:
                break
        if j is None or j <= i:
            continue
        rate = abs(m_series[j] - m_series[i]) / (t[j] - t[i])
        if rate > best:
            best, best_t = rate, ti
    return best, best_t


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def fmt(x, nd=3):
    if x is None:
        return "  --  "
    if isinstance(x, float) and (math.isnan(x)):
        return "  nan "
    return f"{x:.{nd}g}"


def table_ladder(nums, temps=None):
    if temps is None:
        temps = [305.0, 400.0, 500.0, 600.0, 688.0, 879.0, 1000.0]
    rows = property_ladder(temps, nums["nu_declared"], molemass=nums["molemass"],
                           kappa_poly=nums["kappa_poly"], cp=nums["cp"])
    print("== property ladder (ideal gas N2 at p = 101325 Pa, solver Sutherland) ==")
    print(f"  declared flowProperties.viscosity (kinematic, held constant) = "
          f"{nums['nu_declared']:.3g} m2/s")
    hdr = f"  {'T[K]':>6} {'rho[kg/m3]':>11} {'mu[Pa.s]':>10} {'nu[m2/s]':>10} "
    hdr += f"{'nu/declared':>12} {'mu/mu305':>9} {'rho/rho305':>11}"
    if nums["kappa_poly"]:
        hdr += f" {'alpha_kern':>11} {'alpha_true':>11} {'kern/true':>10}"
    print(hdr)
    for r in rows:
        line = (f"  {r['T']:>6.0f} {r['rho_kg_m3']:>11.4f} {r['mu_Pa_s']:>10.3e} "
                f"{r['nu_m2_s']:>10.3e} {r['nu_over_declared']:>12.2f} "
                f"{r['mu_Pa_s'] / mu_sutherland(305.0):>9.3f} "
                f"{r['rho_over_rho305']:>11.3f}")
        if "alpha_kernel_m2_s" in r:
            line += (f" {r['alpha_kernel_m2_s']:>11.3e} "
                     f"{r['alpha_true_m2_s']:>11.3e} "
                     f"{r['alpha_kernel_over_true']:>10.3f}")
        print(line)
    hot = rows[-1]
    print(f"  -> nu at the hot end is {hot['nu_over_declared']:.1f}x the declared value;")
    print(f"     the Darcy resistance lives on MU (terminal velocity ~ 1/mu), and mu is "
          f"{hot['mu_Pa_s'] / mu_sutherland(305.0):.2f}x the cold value.")
    if nums["kappa_poly"]:
        print("     alpha_kern is what the kernel uses (rho_lu=1); alpha_true undoes the")
        print("     T/305 fold -- their ratio is the accuracy of that caliber hack, and it")
        print("     does nothing for drag, capacity or the divergence constraint.")
    return rows


def table_budget(nums, sampling_dir, T_furnace):
    free = os.path.join(sampling_dir, "TF_center_point.csv")
    wood = os.path.join(sampling_dir, "wood_S_global_integral.csv")
    for p in (free, wood):
        if not os.path.exists(p):
            raise FileNotFoundError(f"archive missing: {p}")
    t_tf, v_tf, _ = read_point_csv(free)
    t_w, v_w, _ = read_point_csv(wood)
    tau_heat, span = heating_time(t_tf, v_tf, min(v_tf) + 5.0, 0.9 * T_furnace)
    # wood loss -> gas: the archived series is kg of solid wood remaining.
    m0 = max(v_w)
    peak, t_peak = mass_loss_rate(t_w, v_w)
    # 80% of lost wood mass leaves as gas (Park model-3: 0.65 char fraction stays)
    gas_rate = 0.80 * peak
    b = divergence_budget(nums["pipe_r"], nums["tube_l"], nums["pellet_r"],
                          nums["u_in"], [min(v_tf), T_furnace], tau_heat,
                          gas_rate, T_furnace)
    print("== divergence budget [m3/s of volume that must leave the tube] ==")
    print(f"  measured inputs: TF_center {span[0]:.1f} K -> {span[1]:.1f} K in "
          f"tau_heat = {tau_heat:.0f} s; peak |d(wood)/dt| = {peak:.3e} kg/s at "
          f"t = {t_peak:.0f} s (80% taken as gas)")
    print(f"  imposed inflow  U_in*A      = {b['imposed_m3_s']:.3e}")
    print(f"  thermal expansion V*ln(T1/T0)/tau = {b['expansion_m3_s']:.3e}   "
          f"(ln ratio {b['ln_T_ratio']:.3f}, void {b['void_volume_m3']:.3e} m3)")
    print(f"  pyrolysis gas   m_dot/rho_g(T)   = {b['product_m3_s']:.3e}")
    r_exp = b["expansion_m3_s"] / b["imposed_m3_s"]
    r_prod = b["product_m3_s"] / b["imposed_m3_s"]
    print(f"  -> expansion is {r_exp:.2f}x and production {r_prod:.2f}x the imposed flow.")
    print("     The model injects production (with the TCalib knob); expansion is 0.")
    return {"budget": b, "tau_heat_s": tau_heat, "peak_loss_kg_s": peak,
            "expansion_over_imposed": r_exp, "product_over_imposed": r_prod}


def table_buoyancy(nums, delta_T_list=(50.0, 100.0, 200.0)):
    print("== buoyancy significance in the annulus (vertical tube, gravity on axis) ==")
    gap = nums["pipe_r"] - nums["pellet_r"]
    print(f"  characteristic length = pipe radius minus pellet radius = {gap*1e3:.1f} mm")
    print(f"  {'T_mean[K]':>9} {'deltaT':>7} {'nu[m2/s]':>10} {'Re':>8} {'Gr':>10} "
          f"{'Ra':>10} {'Gr/Re^2':>9} {'drho/rho':>9}")
    rows = []
    for T in (688.0, 879.0):
        for dT in delta_T_list:
            s = buoyancy_scales(gap, dT, T, nums["u_in"])
            s["T_mean"], s["delta_T"] = T, dT
            rows.append(s)
            print(f"  {T:>9.0f} {dT:>7.0f} {s['nu_m2_s']:>10.3e} {s['Re']:>8.2f} "
                  f"{s['Gr']:>10.3e} {s['Ra']:>10.3e} {s['Gr_over_Re2']:>9.1f} "
                  f"{s['delta_rho_over_rho']:>9.3f}")
    print("  Gr/Re^2 >> 1 => the flow is buoyancy-set, not pump-set;")
    print("  delta_rho/rho is the Boussinesq validity parameter -- above ~0.05 the")
    print("  approximation is not admissible and the full variable-density form is needed.")
    return rows


def table_acoustic(nums):
    print("== pressure capacity: why rho(T) cannot simply live in the lattice field ==")
    a = acoustic_limit(nums["dx"], nums["dt"])
    print(f"  lattice c = cs_lu*dx/dt = {a['c_lattice_m_s']:.3f} m/s ; "
          f"isothermal physical c = sqrt(RT) = {a['c_physical_isothermal_m_s']:.1f} m/s")
    print(f"  pressure capacity ratio (c_phys/c_lattice)^2 = "
          f"{a['capacity_ratio']:.3e}")
    print(f"  reference (Zuk Sec.5.6) dp/p = {a['dp_over_p_reference']:.1e}; to carry it "
          f"the lattice needs drho/rho = {a['drho_over_rho_lattice_for_reference_dp']:.2e}"
          f" -- the weakly-compressible field only tolerates ~1e-2.")
    print(f"  temperature alone demands drho/rho = "
          f"{a['drho_over_rho_demanded_by_T']:.3f} over 305->{688.0:.0f} K.")
    print("  A weakly-compressible lattice carries drho/rho ~ 1 only by leaving the")
    print("  low-Mach regime (omega out of range, Ma ~ 1). Hence the split:")
    print("  thermodynamic rho0(T) = p0/(R T) as its own field, + small mechanical")
    print("  fluctuation in G. Boussinesq is the first-order truncation of exactly")
    print("  that split, and 0.66 is not a small parameter.")
    return a


def verdict(nums, ladder, budget, buoy, ac):
    hot = ladder[-2] if len(ladder) > 2 else ladder[-1]
    print("== ranked: what the omitted variable-density coupling costs ==")
    items = []
    if budget:
        items.append((budget["expansion_m3_s"] / budget["imposed_m3_s"],
                      "thermal expansion divergence  (1/T)DT/Dt in continuity: 0 in the "
                      "model, ~x1 the imposed throughput while the column heats"))
        items.append((budget["product_m3_s"] / budget["imposed_m3_s"],
                      "pyrolysis gas divergence  mdot/rho_g(T): present only through the "
                      "pyroMassSourceTCalib knob (opt-in)"))
    items.append((hot["nu_over_declared"],
                  "Darcy/transient resistance nu = mu/rho_g(T): kernel uses the declared "
                  "constant, hot pore gas is off by this factor"))
    items.append((hot["mu_Pa_s"] / mu_sutherland(305.0),
                  "Darcy resistance on mu: terminal Darcy velocity scales 1/mu, hot gas "
                  "is more resistive by this factor"))
    items.append((max(b["Gr_over_Re2"] for b in buoy),
                  "buoyancy rho_g(T) g: Gr/Re^2 (largest annulus case shown); OF Eq.(2d) "
                  "has the term, ax strict has none"))
    items.append((ac["capacity_ratio"],
                  "lattice pressure capacity ratio (why the two-density split is forced)"))
    for i, (scale, text) in enumerate(sorted(items, key=lambda kv: -kv[0]), 1):
        print(f"  {i}. x{scale:<12.3g} {text}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["ladder", "budget", "buoyancy", "acoustic", "all"])
    ap.add_argument("--config", default="configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml")
    ap.add_argument("--sampling", default=None, help="archived sampling dir (for budget)")
    ap.add_argument("--furnace", type=float, default=688.0)
    ap.add_argument("--json", action="store_true", help="also dump the numbers as JSON")
    args = ap.parse_args(argv)

    cfg = read_config(args.config)
    nums = config_numbers(cfg)
    print(f"config: {args.config}")
    print(f"  DX={nums['dx']:.3g} DT={nums['dt']:.3g} "
          f"pipe_r={nums['pipe_r']:.3g} tube={nums['tube_l']:.3g} "
          f"pellet_r={nums['pellet_r']:.3g} U_in={nums['u_in']:.3g} m/s "
          f"declared nu={nums['nu_declared']:.3g} m2/s")
    out = {"config": args.config, "numbers": nums}
    ladder = table_ladder(nums)
    out["ladder"] = ladder
    if args.mode in ("buoyancy", "all"):
        out["buoyancy"] = table_buoyancy(nums)
    if args.mode in ("acoustic", "all"):
        out["acoustic"] = table_acoustic(nums)
    budget = None
    if args.mode in ("budget", "all"):
        if args.sampling:
            budget = table_budget(nums, args.sampling, args.furnace)
            out["budget"] = budget
        else:
            print("== divergence budget skipped: --sampling <dir> required ==")
    if args.mode == "all":
        verdict(nums, ladder, budget, out.get("buoyancy", []), out.get("acoustic", {}))
    if args.json:
        print(json.dumps(out, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
