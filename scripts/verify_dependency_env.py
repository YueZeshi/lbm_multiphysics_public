"""Post-upgrade environment verification for the LBM project.

Checks (in order, cheapest first):
  1. version table of every runtime dependency
  2. plain imports
  3. taichi <-> numpy roundtrip (field, ndarray, f32/f64)
  4. scipy / pandas / matplotlib / cantera / pyvista / vtk / cadquery real usage
  5. a tiny LBM2D run (exercises taichi kernels + numpy IO inside the project)
"""
import importlib
import sys
import traceback

FAILS: list[str] = []


def check(name, fn):
    try:
        info = fn()
        print(f"OK   {name}" + (f"  [{info}]" if info else ""))
    except Exception as e:  # noqa: BLE001
        FAILS.append(name)
        print(f"FAIL {name}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=3)


VERSIONS = [
    "numpy", "scipy", "pandas", "matplotlib", "taichi", "vtk", "pyvista",
    "cantera", "pyevtk", "ruamel.yaml", "click",
    "cadquery", "numba", "PIL",
]

print("=== versions ===")
for m in VERSIONS:
    try:
        mod = importlib.import_module(m)
        print(f"{m:14s} {getattr(mod, '__version__', '?')}")
    except Exception as e:  # noqa: BLE001
        FAILS.append(f"import:{m}")
        print(f"{m:14s} IMPORT-FAIL {type(e).__name__}: {e}")


# ---------------------------------------------------------------- taichi
def _taichi():
    import numpy as np
    import taichi as ti

    ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)
    f64 = ti.field(ti.f64, shape=(8,))
    f64.from_numpy(np.arange(8, dtype=np.float64))

    mat = ti.field(ti.f32, shape=(4, 4))

    @ti.kernel
    def _k():
        for i in f64:
            f64[i] = f64[i] * 2.0 + 1.0
        for i, j in mat:
            mat[i, j] = ti.cast(i * 4 + j, ti.f32) * 0.5

    _k()
    got = f64.to_numpy()
    exp = np.arange(8, dtype=np.float64) * 2.0 + 1.0
    assert np.allclose(got, exp), f"{got} != {exp}"
    assert np.allclose(mat.to_numpy(), np.arange(16).reshape(4, 4) * 0.5)

    # ndarray API (used by newer solver paths)
    arr = ti.ndarray(ti.f32, shape=(16,))
    arr.from_numpy(np.linspace(0, 1, 16, dtype=np.float32))
    assert np.allclose(arr.to_numpy(), np.linspace(0, 1, 16, dtype=np.float32))
    ti.reset()
    return "field+ndarray f32/f64 roundtrip"


# ---------------------------------------------------------------- scipy
def _scipy():
    import numpy as np
    import scipy
    from scipy import linalg, optimize, sparse
    from scipy.interpolate import interp1d
    from scipy.spatial import cKDTree

    a = np.array([[3.0, 1.0], [1.0, 2.0]])
    assert np.allclose(linalg.inv(a) @ a, np.eye(2))
    assert np.allclose(linalg.expm(np.zeros((2, 2))), np.eye(2))
    m = sparse.csr_matrix(np.eye(5))
    assert np.allclose(m @ np.ones(5), np.ones(5))
    f = interp1d([0, 1, 2], [0, 1, 4], kind="linear")
    assert abs(float(f(1.5)) - 2.5) < 1e-12
    tree = cKDTree(np.random.default_rng(0).random((50, 3)))
    _, idx = tree.query(np.zeros(3))
    assert 0 <= idx < 50
    res = optimize.minimize_scalar(lambda x: (x - 3) ** 2, bounds=(-10, 10), method="bounded")
    assert abs(res.x - 3) < 1e-5
    return f"scipy {scipy.__version__}"


# ---------------------------------------------------------------- pandas
def _pandas():
    import numpy as np
    import pandas as pd

    df = pd.DataFrame({"t": np.arange(5, dtype=np.float64), "v": np.arange(5) ** 2})
    df["v2"] = df["v"] * 2
    assert float(df["v"].mean()) == 6.0
    assert df.to_numpy().shape == (5, 3)
    s = pd.read_csv.__module__  # pandas IO available
    assert s.startswith("pandas")
    return f"pandas {pd.__version__}"


# ---------------------------------------------------------------- matplotlib
def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(2, 2))
    ax.plot(np.linspace(0, 1, 10), np.linspace(0, 1, 10) ** 2)
    fig.canvas.draw()
    plt.close(fig)
    return f"matplotlib {matplotlib.__version__} (Agg)"


# ---------------------------------------------------------------- cantera
def _cantera():
    import cantera as ct

    gas = ct.Solution("gri30.yaml")
    gas.TPX = 300.0, ct.one_atm, "CH4:1, O2:2, N2:7.52"
    h0 = gas.enthalpy_mass
    gas.equilibrate("HP")
    return f"cantera {ct.__version__} T_eq={gas.T:.1f} K (h0={h0:.3e})"


# ---------------------------------------------------------------- pyvista/vtk
def _pyvista():
    import numpy as np
    import pyvista as pv

    mesh = pv.ImageData(dimensions=(5, 5, 5))
    mesh["v"] = np.arange(mesh.n_points, dtype=np.float64)
    c = mesh.contour([10.0])
    assert c.n_points >= 0
    _ = pv.read.__module__
    return f"pyvista {pv.__version__} n_points={mesh.n_points}"


def _vtk():
    import vtk

    src = vtk.vtkSphereSource()
    src.SetRadius(1.0)
    src.Update()
    n = src.GetOutput().GetNumberOfPoints()
    assert n > 0
    return f"vtk {vtk.VTK_VERSION} sphere_pts={n}"


# ---------------------------------------------------------------- cadquery
def _cadquery():
    import cadquery as cq

    box = cq.Workplane("XY").box(1, 2, 3)
    bb = box.val().BoundingBox()
    vol = box.val().Volume()
    assert abs(vol - 6.0) < 1e-6, vol
    return f"cadquery {cq.__version__ if hasattr(cq,'__version__') else 'n/a'} vol={vol:.3f} bb={bb.xlen:.1f}"


# ---------------------------------------------------------------- numba (via cadquery)
def _numba():
    import numba
    from numba import njit

    @njit(cache=False)
    def s(x):
        return x * x

    assert s(4) == 16
    return f"numba {numba.__version__}"


# ---------------------------------------------------------------- project solver
def _lbm2d():
    import numpy as np
    import taichi as ti

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    try:
        ti.init(arch=ti.cpu, log_level=ti.ERROR)
    except Exception:  # noqa: BLE001 - already initialised
        pass
    s = LBM2DSolver(
        X=0.002, Y=0.002, dx=0.0001, dt=1e-5,
        name="envcheck", isThermal=False, isChemical=False, isPoro=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s.init_simulation()
    # 250 steps: reproduces the historical "numpy 2.5 -> f32 NaN at ~200 steps"
    # claim recorded in frontend/DEVELOPMENT.md (#15).
    for _ in range(250):
        s.step()
    rho = s.rho.to_numpy()
    assert np.isfinite(rho).all(), "rho has NaN/Inf"
    extra = ""
    for attr in ("u", "vel", "u_F", "velocity"):
        if hasattr(s, attr):
            v = getattr(s, attr).to_numpy()
            assert np.isfinite(v).all(), f"{attr} has NaN/Inf"
            extra = f" |{attr}|max={np.abs(v).max():.3e}"
            break
    return (
        f"LBM2D 250 steps ok dtype={rho.dtype} "
        f"rho=[{rho.min():.6f},{rho.max():.6f}]{extra}"
    )


print("=== checks ===")
check("taichi+numpy", _taichi)
check("scipy", _scipy)
check("pandas", _pandas)
check("matplotlib", _mpl)
check("cantera", _cantera)
check("pyvista", _pyvista)
check("vtk", _vtk)
check("cadquery", _cadquery)
check("numba", _numba)
check("LBM2D solver", _lbm2d)

print()
print("RESULT:", "ALL OK" if not FAILS else f"FAILURES -> {FAILS}")
sys.exit(1 if FAILS else 0)
