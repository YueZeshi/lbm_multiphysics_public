"""Pure-numpy oracle for the ax flow/thermal correctness claims.

No Taichi, no JIT, no field allocation: this decides whether the ALGEBRA in
 is true before a
single kernel is touched.

Each check prints CLAIM / MEASURED / verdict, and the script exits 1 if any
identity that the doc states as exact fails.

Usage:
    python ax_flow_thermal_ledger_oracle.py
"""

import numpy as np

FAILURES = []


def check(name, measured, expected, tol, unit=""):
    err = abs(measured - expected)
    ok = err <= tol
    if not ok:
        FAILURES.append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(
        f"         measured = {measured:.6e}{unit}   expected = {expected:.6e}{unit}"
        f"   |err| = {err:.3e} (tol {tol:.1e})"
    )
    return ok


# D2Q9 lattice: standard ordering, w9 sum = 1, sum e w = 0.
E9 = np.array(
    [
        [0, 0],
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
        [1, -1],
    ],
    dtype=np.float64,
)
W9 = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36], dtype=np.float64)

# D2Q5 for the scalar field, cs^2 = 1/3.
E5 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], dtype=np.float64)
W5 = np.array([1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6], dtype=np.float64)


def section(title):
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


# ---------------------------------------------------------------------------
section("1. Density-source identities on the rf field G = r*f")
# ---------------------------------------------------------------------------
print("Claim: G_k += r*drho*w9_k  ==>  rho += drho exactly, and zero momentum.\n")
print("Because rho = sum(G)/r by _macro_local, and sum(w9) = 1.\n")

check("sum_k w9_k", W9.sum(), 1.0, 1e-15)
momentum = (E9 * W9[:, None]).sum(axis=0)
check("sum_k e_x w9_k (momentum neutrality)", momentum[0], 0.0, 1e-15)
check("sum_k e_z w9_k (momentum neutrality)", momentum[1], 0.0, 1e-15)

r_i, drho = 0.0127, 3.4e-2
G = r_i * W9 * 1.0  # a rest equilibrium at rho = 1
G_src = G + r_i * drho * W9
check("rho change from the source", G_src.sum() / r_i - G.sum() / r_i, drho, 1e-13)

# The cylindrical mass ledger:  M = sum_ij 2*pi*r_i*dV_cell * rho_ij.
nr, nz, dx = 12, 20, 1.0e-3
r_field = (np.arange(nr) + 0.5) * dx
cell_vol = 2.0 * np.pi * r_field * dx * dx  # ring volume per (i, j)
rho = np.full((nr, nz), 1.0)
M0 = float((cell_vol[:, None] * rho).sum())
# one step of the expansion source at every cell, dRho = -rho*dT/T
dT, T = 3.2e-3, 500.0
rho1 = rho + (-rho * dT / T)
M1 = float((cell_vol[:, None] * rho1).sum())
check("one step: ledger loss equals -rho*dT/T per cell", (M0 - M1) / M0, dT / T, 1e-12)

# ---------------------------------------------------------------------------
section("2. WHY the density-source form is the wrong equation (not just a")
print("   transcription error): the ramp integrates to a gas-content loss")
# ---------------------------------------------------------------------------
print()
print("Claim: injecting -rho*dT/T as a LOCAL MASS SOURCE, with no accompanying")
print("flow, removes gas that never comes back except through the boundary.")
print("Over a ramp T0 -> T1 the loss is -ln(T1/T0) of the local content.\n")

for T0, T1, tag in ((305.0, 688.0, "688 K leg"), (305.0, 879.0, "879 K leg")):
    loss = -np.log(T1 / T0)
    print(
        f"  {tag}: T {T0:.0f} -> {T1:.0f} K  =>  content loss = "
        f"{loss:.4f} ({loss * 100:.1f} % of the local gas)"
    )

# And the carrier that is supposed to undo it: the weakly-compressible budget.
lattice_c = 0.115  # m/s, measured: cs_lu * dx / dt for the kt family
phys_c = np.sqrt(287.05 * 688.0)
ratio = (phys_c / lattice_c) ** 2
print(f"\n  carrier capacity (c_phys/c_lat)^2 = {ratio:.3e}")
print("  weak-compressible budget          ~ 1e-2 relative")
print(f"  content the wrong form wants to remove in one ramp: {-np.log(688 / 305):.3f}")
print("  => the two differ by ~2 orders of magnitude; the carrier saturates")
print("     long before the ramp completes.  That is the blow-up.")

# ---------------------------------------------------------------------------
section("3. The divergence form, and why the step time cancels in it")
# ---------------------------------------------------------------------------
print()
print("Claim: the same physics delivered as a DIVERGENCE carries no mass error.\n")
print("An isobaric ideal gas satisfies  d(rho)/rho = -dT/T  as an EVOLUTION")
print("equation for rho.  Its low-Mach content is instead the incompressible")
print("form  div(u) = -(1/T) DT/Dt , which the projection delivers as a")
print("velocity field: the mass leaves through the outlet, the inlet replaces")
print("it.  Check that the volume demand has no dt in it either:\n")
for dT_step, Tval in ((3.2e-3, 500.0), (4.8e-3, 500.0)):
    q = -dT_step / Tval
    print(
        f"  dT/step = {dT_step:.1e} K, T = {Tval:.0f} K  =>  div(u) contribution = {q:.3e} per step"
    )

# ---------------------------------------------------------------------------
section("4. Scalar (thermal) side: the D2Q5 diffusivity floor")
# ---------------------------------------------------------------------------
print()
print("Claim: the solid conduction in the macro-TGA legs is pinned at the")
print("D2Q5 representability floor, so the configured kappa/(rho cp) is inert.\n")
OMEGA_SCALAR_MAX = 1.95
floor = (1.0 / OMEGA_SCALAR_MAX - 0.5) / 3.0
check("D2Q5 floor (d_lu)", floor, 4.2735e-3, 1e-6)

for tag, DT in (("688 K leg (DT=5e-3)", 5.0e-3), ("879 K leg (DT=1.5e-3)", 1.5e-3)):
    dx = 1.0e-3
    alpha = 1.6534391534391534e-07  # solidDiff value in the kt family
    d_lu = alpha * DT / dx**2
    print(
        f"  {tag}: configured d_lu = {d_lu:.4e}  floor = {floor:.4e}"
        f"  -> inflated {floor / d_lu:.2f}x"
    )
    check(f"{tag}: effective d_lu sits ON the floor", max(d_lu, floor), floor, 1e-12)

print()
print("Physical restatement (is what the code actually conducts):")
for tag, DT in (("688 K leg", 5.0e-3), ("879 K leg", 1.5e-3)):
    dx = 1.0e-3
    alpha_eff = floor * dx**2 / DT
    print(
        f"  {tag}: alpha_eff = {alpha_eff:.3e} m2/s   vs configured "
        f"1.653e-07   ratio {alpha_eff / 1.6534391534391534e-07:.2f}"
    )

# ---------------------------------------------------------------------------
print()
print("=" * 74)
if FAILURES:
    print(f"ORACLE RED: {len(FAILURES)} claim(s) failed -> {FAILURES}")
    raise SystemExit(1)
print("ORACLE GREEN: every identity the derivation states as exact holds.")
