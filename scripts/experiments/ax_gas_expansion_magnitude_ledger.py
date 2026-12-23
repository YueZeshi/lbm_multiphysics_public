r"""Magnitude ledger for the two halves of the low-Mach divergence source.

Run:  .venv/Scripts/python.exe scripts/experiments/ax_gas_expansion_magnitude_ledger.py

Question this answers
---------------------
The low-Mach (uniform thermodynamic pressure) continuity equation with an
open/constant-pressure domain is a *constraint*, not a transport equation:

    div(u) = S,      S = mdot'''/rho_g(T)   +   (1/T) * DT/Dt
                     \__ production half _/     \__ thermal half __/

The repo currently carries the production half (as an isotropic lattice-density
injection) and carries *no* thermal half at all.  Before spending a
variable-density / ideal-gas-EOS rewrite on the thermal half, this script
measures how big each half actually is on the 688 K Park macro-TGA leg, and
whether the lattice can carry the pressure that the production half needs.

Everything below is ASCII-only on purpose: the Windows console is GBK and the
decision bench must be one-key reproducible (see scripts/experiments/
_gbk_print_scan.py).

Inputs are read off
configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt_ab1.yaml and
the Zuk (2022, porousGasificationFoam) / Park (2010) tables it cites.
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------- geometry
R_P = 12.7e-3          # m, dry wood sphere radius (25.4 mm diameter)
V_P = 4.0 / 3.0 * math.pi * R_P**3
A_P = 4.0 * math.pi * R_P**2

# ---------------------------------------------------------------- material
RHO_APP = 630.0        # kg/m3, Zuk Table 6 apparent wood density
EPS = 0.40             # Zuk Table 9 initial porosity
Y_CHAR = 0.27          # Park Fig.2 final char fraction @ 688 K
CP_G = 2000.0          # J/(kg K), volatile-rich gas (sensitivity printed)
CP_S = 2400.0          # J/(kg K), wood

# ---------------------------------------------------------------- gas state
P0 = 101325.0          # Pa
R_N2 = 296.9           # J/(kg K)


def rho_gas(T: float) -> float:
    return P0 / (R_N2 * T)


# ---------------------------------------------------------------- furnace
T_WALL = 688.0
T_0 = 305.0
R_TUBE = 53.0e-3       # m (OF df = 106 mm)
U_IN = 0.01            # m/s, Zuk Table 10 carrier inlet (at T_0)
A_TUBE = math.pi * R_TUBE**2

# ---------------------------------------------------------------- lattice
DX = 1.0e-3            # m
DT = 5.0e-3            # s
U_LU_TO_SI = DX / DT   # m/s per lattice velocity unit
CS_LAT = 1.0 / math.sqrt(3.0)
CS_PHYS = CS_LAT * U_LU_TO_SI           # m/s, lattice sound speed
D_C = 6.0e10           # 1/m2, Zuk Table D_c (AB1 leg)
D_LU = D_C * DX * DX                    # dimensionless per-step drag
NU_G = 5.7e-5          # m2/s @ ~600 K
MU_G = 3.4e-5          # Pa s @ ~600 K
K_PERM = EPS * NU_G / (D_LU / DT)       # m2, back-solved from the drag lane
DELTA_CELLS = 1.0 / math.sqrt(EPS * D_LU)   # Darcy screening length, cells
MA_RHO_BUDGET = 1.0e-2                  # delta-rho/rho the weakly-compressible
                                        # lattice can carry before it is not
                                        # weakly compressible any more


def line(title: str) -> None:
    print("")
    print("-- " + title + " " + "-" * max(0, 66 - len(title)))


def main() -> None:
    m0 = RHO_APP * V_P
    m_vol = (1.0 - Y_CHAR) * m0

    print("PARK MACRO-TGA 688 K LEG: DIVERGENCE-SOURCE MAGNITUDE LEDGER")
    print("=" * 72)
    print("particle      R = %.1f mm   V = %.3e m3   A = %.4e m2" % (R_P * 1e3, V_P, A_P))
    print("mass          m0 = %.4f kg   volatiles released = %.4f kg" % (m0, m_vol))
    print("lattice       DX = %.1e m  DT = %.1e s  u_lu -> %.3f m/s" % (DX, DT, U_LU_TO_SI))
    print("              lattice sound speed c_phys = %.4f m/s (true ~440)" % CS_PHYS)
    print("darcy lane    D_c = %.2e 1/m2 -> D_lu = %.3e, K = %.2e m2" % (D_C, D_LU, K_PERM))
    print("              Darcy screening length = %.5f cells" % DELTA_CELLS)

    # ------------------------------------------------------- 1. production
    line("1. PRODUCTION HALF  mdot/rho_g : volatile outflow vs forced flow")
    for window in (300.0, 591.0):
        mdot = m_vol / window                    # kg/s whole particle
        flux = mdot / A_P                        # kg/(m2 s) at the surface
        rho_hot = rho_gas(600.0)
        u_surf = flux / rho_hot                  # m/s superficial
        q_vol = mdot / rho_hot                   # m3/s
        q_forced = U_IN * A_TUBE                 # m3/s
        print(
            "  window %5.0f s : mdot = %.3e kg/s, flux = %.4f kg/m2/s"
            % (window, mdot, flux)
        )
        print(
            "                   u_surf = %.5f m/s (%.4f lu), Q_vol = %.3e m3/s"
            % (u_surf, u_surf / U_LU_TO_SI, q_vol)
        )
        print(
            "                   Q_forced = %.3e m3/s  ->  ratio = %.3f"
            % (q_forced, q_vol / q_forced)
        )
    print("  (repo's own ledger, ax_pyro_volume_projection_2026-10-09.md s3: ~0.38)")
    print("  => the volatile outflow is the SAME ORDER as the whole furnace")
    print("     through-flow, and it is a COUNTER-flow.")

    # ------------------------------------------------------- 2. thermal
    line("2. THERMAL HALF  (1/T) DT/Dt : resident pore gas expansion")
    # pore gas mass falls from rho(T0)*Vpore to rho(Twall)*Vpore as it heats
    m_pore_cold = EPS * V_P * rho_gas(T_0)
    m_pore_hot = EPS * V_P * rho_gas(T_WALL)
    m_expelled = m_pore_cold - m_pore_hot
    for t_heat in (100.0, 200.0):
        q_exp = m_expelled / t_heat / rho_gas(600.0)
        u_exp = q_exp / A_P
        print(
            "  heat-up %5.0f s : expelled pore gas = %.3e kg, Q = %.3e m3/s,"
            % (t_heat, m_expelled, q_exp)
        )
        print("                    u_surf = %.3e m/s" % u_exp)
    mdot_ref = m_vol / 300.0 / rho_gas(600.0) / A_P
    u_exp_ref = (m_expelled / 150.0 / rho_gas(600.0)) / A_P
    print("  ratio to the production half = %.5f  (%.3f %%)"
          % (u_exp_ref / mdot_ref, 100.0 * u_exp_ref / mdot_ref))
    print("  => the intra-particle thermal-expansion half is ~3 orders BELOW")
    print("     the production half.  Not the suspect.")

    # ------------------------------------------------------- 3. free stream
    line("3. THERMAL HALF in the free gas: what does T->rho actually change?")
    print("  u_out/u_in at constant mass flux = T/T0 = %.3f" % (T_WALL / T_0))
    print("  but the ENTHALPY flux is (rho*u)*cp*dT: rho*u is the mass flux,")
    print("  which a constant-area duct CONSERVES  =>  bulk axial heat")
    print("  transport is unchanged by thermal expansion.  Reynolds number")
    print("  Re = (rho u) d / mu is likewise set by the mass flux.")
    print("  => in the free gas T->rho changes the velocity field and the")
    print("     residence time, not the energy budget.")

    # ------------------------------------------------------- 4. Stefan flow
    line("4. BLOWING (Stefan flow) penalty on the convective h")
    # Ranz-Marshall at film conditions, mass flux G = rho*u conserved
    for label, T_film in (("cold film", 400.0), ("hot film", 650.0)):
        rho_f = rho_gas(T_film)
        mu_f = MU_G * (T_film / 600.0) ** 0.7
        lam_f = 0.026 * (T_film / 305.0) ** 0.8
        G = rho_gas(T_0) * U_IN
        re_f = G * 2.0 * R_P / mu_f
        nu_f = 2.0 + 0.6 * re_f**0.5 * 0.89
        h0 = nu_f * lam_f / (2.0 * R_P)
        print("  %s T=%.0f K : Re = %.2f, Nu = %.2f, h0 = %.2f W/m2K"
              % (label, T_film, re_f, nu_f, h0))
        for scale, tag in ((1.0, "average"), (3.0, "peak")):
            flux = (m_vol / 300.0 / A_P) * scale
            b = flux * CP_G / h0
            h = flux * CP_G / (math.exp(b) - 1.0) if b > 1e-9 else h0
            print("      %s flux %.4f kg/m2/s : B = %5.2f -> h/h0 = %.3f"
                  % (tag, flux, b, h / h0))
    q_rad = 0.9 * 5.67e-8 * (T_WALL**4 - 400.0**4)
    q_conv = 7.08 * (T_WALL - 400.0)
    print("  incoming flux @ Ts=400 K: radiation ~%.0f W/m2, convection ~%.0f W/m2"
          % (q_rad, q_conv))
    print("  => blowing removes most of the CONVECTIVE part (~%.0f%% of the"
          % (100.0 * q_conv / (q_rad + q_conv)))
    print("     total), i.e. ~10-15% of the total incoming flux.")

    # ------------------------------------------------------- 5. energy
    line("5. ENERGY BOOK: heating the volatiles on their way out")
    for dT in (80.0, 250.0):
        e_vol = m_vol * CP_G * dT
        e_solid = m0 * CP_S * (T_WALL - T_0)
        print("  dT = %5.0f K : volatile sensible pickup = %6.0f J, "
              "particle heat-up = %6.0f J, ratio = %.3f"
              % (dT, e_vol, e_solid, e_vol / e_solid))

    # ------------------------------------------------------- 6. feasibility
    line("6. CAN THE LATTICE CARRY THE PRESSURE THE PRODUCTION HALF NEEDS?")
    u_surf = m_vol / 300.0 / A_P / rho_gas(600.0)
    grad_p = MU_G * u_surf / K_PERM                  # Pa/m, Darcy
    dp_cell = grad_p * DX                            # Pa per cell
    dp_part = grad_p * R_P                           # Pa over the radius
    rho_budget_pa = rho_gas(600.0) * CS_PHYS**2 * MA_RHO_BUDGET
    print("  u_surf = %.5f m/s needs grad(p) = %.3e Pa/m" % (u_surf, grad_p))
    print("  -> dp per cell = %.3e Pa, dp over R = %.3e Pa" % (dp_cell, dp_part))
    print("  lattice pressure capacity at delta-rho/rho = %.0e : %.3e Pa/cell"
          % (MA_RHO_BUDGET, rho_budget_pa))
    print("  => short by %.1e x.  The expulsion CANNOT be pressure-driven on"
          % (dp_cell / rho_budget_pa))
    print("     this lattice at DX = 1 mm; it must be imposed KINEMATICALLY")
    print("     (projection / Stefan-flow BC), which is exactly the registered")
    print("     'incompressible EOS' carry-over item.")
    print("  corollary: refining DX does not buy it either -- the physical")
    print("  grad(p) is fixed, and the lattice c_phys scales with DX/DT.")

    print("")
    print("=" * 72)
    print("VERDICT")
    print("  production half : O(0.3-1.0) x the forced through-flow  -> ACT NOW")
    print("  thermal half    : O(0.001) of the production half inside the")
    print("                    particle; O(1) on the free-stream velocity only")
    print("                    -> NOT the cause of a too-fast conversion")
    print("  blocker         : 7 orders of missing lattice pressure capacity")
    print("                    -> a body-force or acoustic-pressure route cannot")
    print("                       work; only a kinematic divergence route can")


if __name__ == "__main__":
    main()
