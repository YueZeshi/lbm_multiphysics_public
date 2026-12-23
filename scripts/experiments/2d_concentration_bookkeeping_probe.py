"""Probe the 2D species bookkeeping on the concentration path.

Read-only instrument; it asserts nothing, the printed numbers are the evidence.
Three legs, all on a closed periodic box:

1. Seeding drift at rho != 1: ``init_specie`` (``init_g_from_S``) seeds
   ``g = geq(S)`` for the concentration form while transport recovers
   ``S = sum(g)/rho`` and ``Specie.geq5`` weights by rho.
2. Inert overwrite: the AB macro pass rewrites the inert ``S`` from the
   remainder ``(rho - sum(phi_active))/rho`` while the inert distribution is
   never collided or streamed.
3. Negative populations: the concentration branch clamps every active species
   to ``S = max(0, phi/rho)`` and has no corruption net, so a diverging run
   reads back as "everything is inert" instead of failing.

Run:
    .venv/Scripts/python.exe scripts/experiments/2d_concentration_bookkeeping_probe.py
"""

import taichi as ti

from LBM.util.flag import BC, BC_FLOW

ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
from LBM.LBM2D import LBM2DSolver  # noqa: E402

N = 6


def build(form="concentration", rho0=1.0):
    s = LBM2DSolver(
        X=N * 1e-3, Y=N * 1e-3, Z=1e-4, dx=1e-3, dt=1e-4,
        name=f"probe_{form}", isThermal=False, isChemical=True,
    )
    s.set_BCs([BC_FLOW.periodic] * 4)
    s.add_species("A", fixed=False, molar_mass=1.0)
    s.add_species("N2", fixed=False, molar_mass=0.028)
    s.set_inert_specie("N2")
    s.set_specie_diff("A", 1e-4)
    s.set_specie_diff("N2", 1e-4)
    for name in ("A", "N2"):
        for face in range(4):
            s.set_specie_BC(name, face, BC.periodic)
    s.set_species_diffusion_form(form)
    s.init_simulation()
    s.rho.fill(rho0)
    s.v.fill(0)
    s.init_kernel()
    return s


def show(tag, s):
    a = s.species[0]
    n2 = s.inertSpecie
    print(
        f"{tag:36s} A: S={a.S.to_numpy().mean():+.6f} "
        f"sum_g={sum(f.to_numpy().sum() for f in a.g_comp):+.6f} | "
        f"N2: S={n2.S.to_numpy().mean():+.6f} "
        f"sum_g={sum(f.to_numpy().sum() for f in n2.g_comp):+.6f}"
    )


print("== 1/2: seeding drift and inert overwrite")
for rho0 in (1.0, 2.0):
    for s_a in (0.5, 3.0):
        s = build(rho0=rho0)
        s.species[0].S.fill(s_a)
        s.inertSpecie.S.fill(1.0)
        s.init_kernel()
        show(f"rho={rho0} A={s_a} seeded", s)
        for _ in range(5):
            s.step()
        show("after 5 steps", s)
        print()

print("== 3: negative active populations")
for form in ("concentration", "mass_fraction"):
    s = build(form=form)
    s.species[0].S.fill(0.5)
    s.inertSpecie.S.fill(1.0)
    s.init_kernel()
    show(f"[{form}] seeded", s)
    for f in s.species[0].g_comp:
        f.fill(-0.01)
    for f in s.species[0].G_comp:
        f.fill(-0.01)
    s.step_ab_macro_scalar()
    show(f"[{form}] after macro", s)
    try:
        s._validate_species_transport_state()
        s._check_species_transport_error()
        print(f"[{form}] corruption net: no error")
    except Exception as exc:  # noqa: BLE001 - the message is the evidence
        print(f"[{form}] corruption net RAISED {type(exc).__name__}: {str(exc)[:120]}")
    print()

print("== 4: init_specie after initialization (init_g_from_S convention)")
s = build(rho0=2.0)
s.init_specie("A", 0.5)
show("init_specie rho=2", s)
s.step()
show("one step later", s)
