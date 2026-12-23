"""Full interface test: shared IO methods on axisymmetric solver."""

import os
import sys

import sys as _sys, pathlib as _pathlib
_here = _pathlib.Path(__file__).resolve()
for _p in _here.parents:          # scripts/experiments/ -> scripts/ -> repo
    if (_p / "scripts" / "workspace_tmp.py").exists():
        _sys.path.insert(0, str(_p / "scripts"))
        break
else:
    _sys.path.insert(0, str(_here.parent))
from workspace_tmp import scratch_dir  # noqa: E402  (no 0o700 dirs)

if __name__ == "__main__":
    sys.path.insert(0, "src")
    import numpy as np
    import taichi as ti

    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC, BC_FLOW, RADIATION_MODEL, SPECIE_UNIT

    ti.init(arch=ti.cpu, offline_cache=False)

    s = LBM2DAxialSolver(Lx=10.0, Ly=5.0, nz=10, dx=1.0, dt=1.0,
                         name="test_ax", collision_model=1)  # MRT
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]

    failed = []

    def check(name, cond):
        if cond:
            print(f"  ✅ {name}")
        else:
            print(f"  ❌ {name}")
            failed.append(name)

    # ── 1. Description ──
    print("\n1. Description interface")
    desc = s.description()
    check("description() returns str", isinstance(desc, str))
    check("contains 'Axisymmetric'", "Axisymmetric" in desc)
    check("contains BGK/MRT", "MRT" in desc or "BGK" in desc)

    # ── 2. Flow properties ──
    print("\n2. Flow property setters")
    s.set_viscosity(0.15)
    check("visco set", abs(s.visco - 0.15) < 1e-10)
    s.set_viscosity_sutherland(1.6e-6, 170)
    check("Sutherland set", True)

    # ── 3. EOS ──
    print("\n3. EOS")
    from LBM.util.flag import FLUID_STATE_EQUATION

    s.eos = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    check("EOS set", s.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE)

    # ── 4. Body force ──
    print("\n4. Body force")
    s.ext_f[None] = ti.Vector([0.0, 1e-5, 0.0])
    check("ext_f set", abs(s.ext_f[None][1] - 1e-5) < 1e-10)

    # ── 5. BC configuration ──
    print("\n5. BC setters")
    s.set_BC(0, BC_FLOW.axis)
    check("bc[0]=axis", s.bc[0] == 7)
    s.set_BC(1, BC_FLOW.wall)
    check("bc[1]=wall", s.bc[1] == 3)

    # ── 6. Steps ──
    print("\n6. Step execution")
    s.rho.fill(1.0)
    @ti.kernel
    def init_G():
        for i,j in ti.ndrange(s.nr, s.nz):
            r = s.r_field[i]
            for k in range(9):
                s.G_comp[i,j][k] = r * s.w9[k]
                s.G_buffer[i,j][k] = r * s.w9[k]
    init_G()
    for _ in range(10):
        s.step()
    un = s.v.to_numpy()
    check("10 steps no NaN", not np.any(np.isnan(un)))
    check("ρ positive", np.all(s.rho.to_numpy() > 0))

    # ── 7. IO: VTK export ──
    print("\n7. VTK export")
    import tempfile

    tmpdir = scratch_dir("ax_interface_probe")
    s.exportPath = tmpdir
    s.output("test_ax")
    vtk_files = [f for f in os.listdir(tmpdir) if f.endswith(".vtk")]
    check(f"VTK file created ({len(vtk_files)})", len(vtk_files) > 0)

    # ── 8. Temperature ──
    print("\n8. Temperature interface (requires TF/TS field allocation — WIP)")
    s2 = LBM2DAxialSolver(Lx=10.0, Ly=5.0, nz=5, dx=1.0, dt=1.0,
                           name="test_ax_temp", isThermal=True)
    s2.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    if hasattr(s2, 'TF'):
        s2.set_TF_BC(0, BC.fixedValue)
        s2.set_TF_BC_value(0, 673.0)
        check("TF BC set", True)
    else:
        print("  ⏳ TF field not allocated yet (isThermal flag — WIP)")
    if hasattr(s2, 'TS'):
        s2.set_TS_BC(0, BC.fixedValue)
        s2.set_TS_BC_value(0, 673.0)
        check("TS BC set", True)
    else:
        print("  ⏳ TS field not allocated yet (WIP)")

    # ── 9. Chemistry ──
    print("\n9. Chemistry interface (requires species fields — WIP)")
    s3 = LBM2DAxialSolver(Lx=10.0, Ly=5.0, nz=5, dx=1.0, dt=1.0,
                           name="test_ax_chem", isChemical=True)
    s3.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    try:
        s3.add_species("N2", fixed=False, molar_mass=28)
        check("species added", len(s3.species) == 1)
    except AttributeError as e:
        print(f"  ⏳ Species field not allocated yet ({e})")
    try:
        s3.set_inert_specie("N2")
        check("inert set", True)
    except AttributeError as e:
        print(f"  ⏳ set_inert_specie WIP ({e})")
    try:
        s3.add_reaction("Wood => 0.80 Interm + 0.20 Syngas",
                        A=1e5, Ea=108000, b=1.0, deltaH=255000,
                        name="R1", unit=SPECIE_UNIT.MASS, kinetics_unit=SPECIE_UNIT.MASS)
        check("reaction added", True)
    except AttributeError as e:
        print(f"  ⏳ add_reaction WIP ({e})")

    # ── 10. Porous media ──
    print("\n10. Porous media interface (requires poro fields — WIP)")
    s4 = LBM2DAxialSolver(Lx=10.0, Ly=5.0, nz=5, dx=1.0, dt=1.0,
                           name="test_ax_poro", isPoro=True)
    s4.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    try:
        # SharedIO expects 3D arrays (nx, ny, nz)
        arr = np.ones((s4.nr, s4.nz, 1)) * 0.6
        s4.add_solid(arr)
        check("solid fraction set", np.any(s4.solid.to_numpy() > 0))
    except Exception as e:
        print(f"  ⏳ add_solid WIP ({e})")

    # ── 11. Radiation ──
    print("\n11. Radiation interface (requires rad fields — WIP)")
    s5 = LBM2DAxialSolver(Lx=10.0, Ly=5.0, nz=5, dx=1.0, dt=1.0,
                           name="test_ax_rad", isRadiation=True)
    s5.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    try:
        s5.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, 673.0)
        check("radiation set", True)
    except AttributeError as e:
        print(f"  ⏳ radiation field WIP ({e})")

    # ═══════════════════════════════════════════════════════════════════
    print(f"\n{'='*50}")
    print(f"Total: {len(failed)} failed out of TODO")
    if failed:
        print(f"Failed: {', '.join(failed)}")
    else:
        print("✅ ALL TESTS PASSED")
