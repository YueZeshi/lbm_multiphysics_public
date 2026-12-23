"""Does a configured species diffusivity model actually reach the collision kernel?

Probe for the MRO-shadowing defect class (LBM3D audit H1, fixed in 3D by
``class Specie(SpecieMixin, ScalarField)``; LBM2D had the old order
``class Specie(ScalarField, SpecieMixin)`` until this audit -- fix in
``LBM2D/_chemical.py``, pinned by
``tests/scalar/test_lbm2d_scalar_model_resolution.py``).
``ScalarField.diff_coefficient`` returns ``_D_phys * dt / dx**2`` and never
consults ``diff_model``, so when it shadows ``SpecieMixin.diff_coefficient``
every non-CONSTANT model is dropped -- and CONSTANT only survives because
``set_specie_diff`` happens to also write ``_D_phys`` as a side channel
(``common/_shared_io.py:943``).

Reads what the *kernel* sees (``sp.diff_coefficient`` / ``sp.tau`` compiled and
evaluated), not what ``description()`` prints -- the ax lesson being that a
proxy/printout can confirm a knob the solver never reads.

Usage:
    .venv/Scripts/python.exe scripts/experiments/specie_diff_model_resolution_probe.py [2] [3]
"""
import logging
import sys

sys.path.insert(0, "src")

import taichi as ti  # noqa: E402

from LBM.config._case_factory import build_case  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402

logging.disable(logging.CRITICAL)

# Grid/lattice magnitudes are chosen so every leg sits *above* the 2D scalar
# ω floor (TAU_SCALAR_MIN ⇒ D_lu ≈ 4.2735e-3).  With the default 1e-5 the whole
# 2D column pinned to that floor and D_lu could not discriminate models — the
# probe would have "passed" on a dead signal.  dx = 1e-3, dt = 1e-5 ⇒ dt/dx**2 = 10.
DX, DT = 1e-3, 1e-5
SCALE = DT / DX**2

# label: diffusivity dict (None = key omitted -> Specie.__init__ default)
# `viscosity` is only meaningful for the Schmidt leg (D = ν_species/Sc), where
# specie_viscosity needs an explicit CONSTANT model — viscosity_type NONE falls
# through to the unscaled literal 1e-5 (registered as a separate finding).
CASES = {
    "constant 1e-3": ({"type": "constant", "value": 1e-3}, None),
    "Schmidt Sc=0.7": ({"type": "Schmidt", "Sc": 0.7}, 1e-3),
    "omitted(default diff=1e-5)": (None, None),
}


@ti.kernel
def read_scalar(sp: ti.template(), out: ti.template(),
                x: ti.i32, y: ti.i32, z: ti.i32):
    i = ti.Vector([x, y, z])
    out[0] = sp.diff_coefficient(i)
    out[1] = sp.tau(i)


def defining_class(sp, name):
    for klass in type(sp).__mro__:
        if name in vars(klass):
            return klass.__module__.split(".")[-2] + "." + klass.__name__
    return "<none>"


def expected_D_lu(label, viscosity):
    """What the configured model *should* give, in lattice units."""
    if label.startswith("constant"):
        return 1e-3 * SCALE
    if label.startswith("Schmidt"):
        return viscosity * SCALE / 0.7
    return 1e-5 * SCALE  # SpecieMixin default `diff = 1e-5`


def run(dim, label, diffusivity, viscosity):
    cfg = build_case(dim=dim, nx=6, ny=6, nz=6 if dim == 3 else 1,
                     dx=DX, dt=DT, temperature=True, chemistry=True)
    cfg["chemicalProperties"]["diffusionForm"] = "concentration"
    sp = cfg["chemicalProperties"]["species"]["N2"]
    if diffusivity is None:
        sp.pop("diffusitivity", None)
    else:
        sp["diffusitivity"] = diffusivity
    if viscosity is None:
        sp.pop("viscosity", None)
    else:
        sp["viscosity"] = {"type": "constant", "value": viscosity}

    runner = SimulationRunner(cfg, logging.getLogger("probe"))
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    specie = next(s for s in lb.species if s.name == "N2")

    out = ti.field(float, shape=2)
    read_scalar(specie, out, 1, 1, 1 if dim == 3 else 0)
    d_lu, tau = float(out[0]), float(out[1])
    # D from τ on the lattice used by the dim: D = cs²·(τ−0.5), cs²=1/3 (D2Q5),
    # 1/4 (D3Q7).  Using the D2Q5 constant for 3D would misreport every 3D τ.
    cs2 = 1.0 / 3.0 if dim == 2 else 1.0 / 4.0
    return {
        "reader": defining_class(specie, "diff_coefficient"),
        "model": int(specie.diff_model),
        "D_phys": specie._D_phys,
        "diff": getattr(specie, "diff", None),
        "Sc": getattr(specie, "Sc", None),
        "D_lu": d_lu,
        "D_lu(tau)": (tau - 0.5) * cs2,
        "expect": expected_D_lu(label, viscosity),
    }


def main():
    dims = [int(a) for a in sys.argv[1:] if a.isdigit()] or [2, 3]
    ti.init(arch=ti.cpu)
    print(f"dx={DX:g} dt={DT:g} (dt/dx**2={SCALE:g}); 2D scalar omega floor "
          f"D_lu={(1/1.95-0.5)/3:.4e}")
    print(f"{'dim':>3} {'case':<24} {'diff_coefficient resolved in':<34} "
          f"{'model':>6} {'_D_phys':>10} {'D_lu':>12} {'D_lu(tau)':>12} "
          f"{'expected':>12}")
    print("-" * 128)
    fails = []
    for dim in dims:
        for label, (diff, viscosity) in CASES.items():
            r = run(dim, label, diff, viscosity)
            model = {0: "?", 1: "CONST", 2: "SCHM"}.get(r["model"], str(r["model"]))
            print(f"{dim:>3} {label:<24} {r['reader']:<34} {model:>6} "
                  f"{r['D_phys']:>10.3e} {r['D_lu']:>12.4e} "
                  f"{r['D_lu(tau)']:>12.4e} {r['expect']:>12.4e}")
            if r["D_lu"] <= 0.0:
                fails.append((dim, label,
                              f"configured model reports D_lu = 0 — it never "
                              f"reached the kernel (resolved in {r['reader']})"))
            elif abs(r["D_lu"] - r["expect"]) > 1e-9 * max(r["expect"], 1.0):
                fails.append((dim, label,
                              f"D_lu={r['D_lu']:.6e} != expected "
                              f"{r['expect']:.6e}"))
            # τ must describe the same diffusivity the collision reads (2D floors
            # tau at TAU_SCALAR_MIN, so only flag when τ implies *less* D than D_lu).
            elif r["D_lu(tau)"] < r["D_lu"] * (1.0 - 1e-6):
                fails.append((dim, label,
                              f"tau() implies D_lu={r['D_lu(tau)']:.6e} < "
                              f"diff_coefficient(){r['D_lu']:.6e}"))
    print()
    if fails:
        print("SILENT-DROP FINDINGS:")
        for dim, label, why in fails:
            print(f"  dim={dim}  {label}: {why}")
    else:
        print("no silent drops detected")


if __name__ == "__main__":
    main()
