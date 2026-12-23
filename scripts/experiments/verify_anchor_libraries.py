"""End-to-end verification of the three anchor libraries.

Workflow mirrors examples/2D/cylinder.py:
  cadquery  -> generate STL geometry
  pyvista   -> load STL + voxelise, and read the exported VTK back
  taichi    -> run the LBM2D solver on that geometry and export VTK
"""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TI_SKIP_VERSION_CHECK", "ON")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

TMP = Path(tempfile.gettempdir()) / "lbm_anchor_verify"
STL_DIR = TMP / "stl"
VTK_DIR = TMP / "vtk"
STL_DIR.mkdir(parents=True, exist_ok=True)
VTK_DIR.mkdir(parents=True, exist_ok=True)
print(f"scratch dir: {TMP}")

FAILS: list[str] = []


def log(msg):
    print(msg, flush=True)


# ============================================================ 1. cadquery
log("=== [1/3] cadquery: generate geometry from scratch ===")
try:
    import cadquery as cq

    made = {}
    for name, workplane in (
        ("e2e_box", cq.Workplane("XY").box(1, 2, 3)),
        ("e2e_cylinder", cq.Workplane("XY").cylinder(height=1, radius=0.5)),
        ("e2e_sphere", cq.Workplane("XY").sphere(radius=0.5)),
        # cone has no direct builder in this cadquery version -> revolve a triangle
        (
            "e2e_cone",
            cq.Workplane("XZ")
            .moveTo(0, -0.5)
            .lineTo(0.5, -0.5)
            .lineTo(0, 0.5)
            .close()
            .revolve(360, (0, 0), (0, 1)),
        ),
    ):
        p = STL_DIR / f"{name}.stl"
        if p.exists():
            p.unlink()
        cq.exporters.export(workplane, str(p))
        size = p.stat().st_size
        vol = workplane.val().Volume()
        assert size > 0, f"{name} empty"
        made[name] = (size, vol)
        log(f"  OK  {name}.stl {size:>7d} B  volume={vol:.4f}")

    # boolean ops (heavily used by real geometry pipelines)
    fused = cq.Workplane("XY").box(1, 1, 1).union(cq.Workplane("XY").transformed(offset=(0.5, 0, 0)).box(1, 1, 1))
    cut = cq.Workplane("XY").box(2, 2, 2).cut(cq.Workplane("XY").cylinder(height=2, radius=0.5))
    log(f"  OK  boolean fuse vol={fused.val().Volume():.4f} cut vol={cut.val().Volume():.4f}")
    log(f"  cadquery version: {cq.__version__ if hasattr(cq, '__version__') else 'n/a'}")
except Exception as e:  # noqa: BLE001
    FAILS.append("cadquery")
    log(f"  FAIL cadquery: {type(e).__name__}: {e}")

# ============================================================ 2. pyvista
log("=== [2/3] pyvista: STL read + voxelize ===")
mesh = None
try:
    import numpy as np
    import pyvista as pv

    pv.OFF_SCREEN = True
    stl_file = str(STL_DIR / "e2e_cylinder.stl")
    mesh = pv.read(stl_file)
    log(f"  OK  pv.read stl: {mesh.n_points} pts, {mesh.n_cells} cells, bounds={tuple(round(b, 3) for b in mesh.bounds)}")
    assert mesh.n_points > 0

    # voxelize (this is what StlReader.voxel_stl does internally;
    # module-level pv.voxelize is deprecated in pyvista 0.49)
    vox = pv.DataSetFilters.voxelize(mesh)  # pyvista 0.49: no density kwarg
    vox2 = mesh.voxelize()
    assert vox2.n_cells == vox.n_cells
    log(f"  OK  voxelize: {vox.n_cells} voxels (via DataSetFilters + method)")

    # structured grid roundtrip + VTK write/read
    grid = pv.ImageData(dimensions=(16, 16, 16))
    grid["scalar"] = np.arange(grid.n_points, dtype=np.float64)
    p = VTK_DIR / "pv_roundtrip.vti"
    grid.save(str(p))
    back = pv.read(str(p))
    assert np.allclose(back["scalar"], grid["scalar"]), "vti roundtrip mismatch"
    log(f"  OK  ImageData save/read roundtrip ({p.stat().st_size} B)")
    log(f"  pyvista version: {pv.__version__}")
except Exception as e:  # noqa: BLE001
    FAILS.append("pyvista")
    log(f"  FAIL pyvista: {type(e).__name__}: {e}")

# ============================================================ 3. taichi solver
log("=== [3/3] taichi: LBM2D cylinder flow (real case) ===")
try:
    import numpy as np
    import taichi as ti

    from LBM.GEO.STL import StlGenerator
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, kernel_profiler=False, log_level=ti.ERROR)

    X, Y = 200, 80
    R, locX, locY, U, Re = 8, 40, 40, 0.02, 100
    nu = U * R * 2 / Re

    s = LBM2DSolver(X, Y, 1, dx=1, dt=1, isPoro=False, isChemical=False, isThermal=False, isRadiation=False)
    s.set_viscosity(nu)
    s.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet, BC_FLOW.wall, BC_FLOW.wall])
    s.set_v_BCs_value([[U, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
    s.set_rho_BCs_value([1, 1, 1, 1])

    # cadquery-generated STL is consumed through pyvista voxelisation here
    import logging

    cylinder_path = StlGenerator().create_cylinder()
    loaded = s.load_stl(
        cylinder_path, scale=R, translate=[locX, locY, 0], logger=logging.Logger("e2e")
    )
    solid = loaded[0]  # (mesh, surface, distance[, strict_metrics])
    s.init_field(s.solid, solid)
    s.init_field(s.rho, 1)
    # NOTE: the legacy helper `init_field3(s.v, U, 0, 0)` is broken independently
    # of the dependency set -- shared `init_field` does np.concatenate(arrays,
    # axis=3) on 3-D arrays, which always raises AxisError. Feed the stacked
    # (nx, ny, 1, 3) array directly instead.
    v0 = np.zeros((s.nx, s.ny, 1, 3), dtype=np.float32)
    v0[..., 0] = U
    s.init_field(s.v, v0)
    s.init_simulation()

    solid_arr = s.solid.to_numpy()
    n_solid = int((solid_arr > 0).sum())
    log(f"  OK  solid loaded from STL: {n_solid} solid cells")
    assert n_solid > 0, "voxelised cylinder produced no solid cells"

    s.set_vtk_path(str(VTK_DIR))
    t0 = time.time()
    for step in range(300):
        s.step()
        if (step + 1) % 100 == 0:
            nan = int(s.has_nan_v())
            vmax = float(s.get_max_v())
            log(f"  step {step + 1:>4d}  nan={nan}  vmax={vmax:.6f}  ({time.time() - t0:.1f}s)")
            assert nan == 0, f"diverged at step {step + 1}"

    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    assert np.isfinite(rho).all() and np.isfinite(v).all()
    log(f"  OK  300 steps stable  dtype={rho.dtype}  rho=[{rho.min():.5f},{rho.max():.5f}]  |v|max={np.abs(v).max():.5f}")

    s.export_VTK_pyvista()
    produced = sorted(str(p) for p in VTK_DIR.glob("*.vt*"))
    log(f"  OK  export_VTK_pyvista -> {len(produced)} file(s)")
except Exception as e:  # noqa: BLE001
    import traceback

    FAILS.append("taichi-solver")
    log(f"  FAIL taichi solver: {type(e).__name__}: {e}")
    traceback.print_exc(limit=4)

# ============================================================ 4. read VTK back
log("=== [4/4] pyvista: read exported VTK back ===")
try:
    import pyvista as pv

    data_files = [p for p in VTK_DIR.glob("*") if p.suffix in (".vts", ".vtr", ".vti", ".vtu") and "pv_roundtrip" not in p.name]
    assert data_files, f"no VTK output found in {VTK_DIR}"
    for p in data_files[:3]:
        ds = pv.read(str(p))
        log(f"  OK  {p.name}: {ds.n_points} pts, arrays={list(ds.array_names)}")
except Exception as e:  # noqa: BLE001
    FAILS.append("pyvista-readback")
    log(f"  FAIL pyvista readback: {type(e).__name__}: {e}")

log("")
log("RESULT: " + ("ALL OK" if not FAILS else f"FAILURES -> {FAILS}"))
sys.exit(1 if FAILS else 0)
