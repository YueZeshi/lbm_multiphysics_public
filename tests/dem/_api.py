"""Single adaptation point between the validation gates and ``DEM``.

Role:
    Import the DEM package lazily, call it through a small set of helpers and
    record every keyword that had to be dropped because the shipped method uses
    another name. If the implementation names differ, only this file changes;
    case files, oracles and metric reductions stay untouched.
Callers:
    tests/dem/_gates.py, tests/dem/_selftest.py, tests/dem/_pytest_support.py,
    tests/dem/run_benchmarks.py
"""

import importlib
import inspect
import json
import os
import subprocess
import sys

import numpy as np

# Tests-only redirect, for driving the gates against a prototype package. The
# gates call it "DEM" by default, which is the shipped contract.
ENV_PACKAGE = "LBM_DEM_PACKAGE"

# The one symbol whose absence means "the package is not finished yet". While the
# parallel development node is still landing modules, the directory can exist as
# a namespace package without this entry; physics gates must SKIP, not fail.
CONTRACT_ENTRY = "DEMSystem"

# Ordered log of adapter decisions (dropped keywords, renamed accessors). A
# non-empty log is a loud signal that the shipped API drifted from the
# documented contract; the evidence report prints it verbatim.
ADAPTATIONS = []


class ContractMismatchError(RuntimeError):
    """The shipped DEM API does not expose an entry the gates need."""


# --------------------------------------------------------------------------- #
# package
# --------------------------------------------------------------------------- #
def dem_module():
    """Import (and cache) the DEM package under test."""
    name = os.environ.get(ENV_PACKAGE, "DEM")
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == name or name.startswith(f"{exc.name}.")):
            raise ModuleNotFoundError(name, f"DEM package {name!r} is not installed") from exc
        raise


def dem_available():
    """True when the DEM package imports *and* exposes the contract entry.

    A directory without ``DEMSystem`` is treated as "not delivered yet": the
    physics gates then skip with a reason instead of reporting a contract
    mismatch against an implementation that is still being written.
    """
    try:
        module = dem_module()
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == "DEM" or exc.name.startswith("DEM.")):
            return False
        if os.environ.get(ENV_PACKAGE) and exc.name == os.environ[ENV_PACKAGE]:
            return False
        raise
    return hasattr(module, CONTRACT_ENTRY)


def require(entry, hint=""):
    """Return ``entry`` or raise a message that names the expected contract."""
    if entry is None:
        raise ContractMismatchError(f"DEM does not expose {hint or 'the entry'}")
    return entry


# --------------------------------------------------------------------------- #
# argument adaptation
# --------------------------------------------------------------------------- #
def _params(fn):
    try:
        return inspect.signature(fn).parameters
    except (TypeError, ValueError):  # builtins / C callables
        return None


def filter_kwargs(fn, label, kwargs):
    """Drop keywords the callee does not accept (recorded, never silent)."""
    params = _params(fn)
    if params is None or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(accepted))
    if dropped:
        ADAPTATIONS.append(f"{label}: dropped unsupported keyword(s) {dropped}")
    return accepted


def _invoke(fn, label, args, kwargs):
    try:
        return fn(*args, **kwargs)
    except TypeError as exc:
        params = _params(fn)
        shown = "?" if params is None else [p for p in params]
        raise ContractMismatchError(f"{label} rejected args={len(args)} kwargs={sorted(kwargs)}; accepts {shown}: {exc}") from exc


CAPACITY = 1024
"""Field capacity every gate allocates.

Taichi specialises a kernel per field shape, so a gate that asks for exactly
``max_particles=2`` forces a full re-compile of the step kernel (tens of seconds
for 3D) that no other gate can reuse. Allocating one capacity for the whole
suite keeps a single instantiation per dimension while the gates still read the
*active* count, which is what they assert on.
"""


def new_system(*, ndim, max_particles, dt, dx=None, seed=0):
    """Construct ``DEMSystem`` with the documented keyword contract."""
    mod = dem_module()
    cls = require(getattr(mod, "DEMSystem", None), "DEMSystem")
    capacity = max(int(max_particles), CAPACITY)
    kwargs = {"ndim": int(ndim), "max_particles": capacity, "dt": float(dt), "seed": int(seed)}
    if dx is not None:
        kwargs["dx"] = float(dx)
    return _invoke(cls, "DEMSystem(...)", (), filter_kwargs(cls, "DEMSystem(...)", kwargs))


def set_material(system, material):
    """Map the case-file ``material`` block onto ``set_material`` keywords."""
    fn = require(getattr(system, "set_material", None), "DEMSystem.set_material")
    kwargs = {
        "restitution": float(material["restitution"]),
        "friction": float(material["friction"]),
        "rolling_friction": float(material.get("rollingFriction", 0.0)),
        "normal_stiffness": float(material["normalStiffness"]),
        "tangential_stiffness": float(material.get("tangentialStiffness", 0.4 * material["normalStiffness"])),
    }
    return _invoke(fn, "set_material", (), filter_kwargs(fn, "set_material", kwargs))


def set_gravity(system, gravity):
    """Set the gravity vector; tries the documented name then the short one."""
    fn = require(getattr(system, "set_gravity", None), "DEMSystem.set_gravity")
    for name in ("gravity", "g", "vector"):
        if name in (_params(fn) or {}):
            return _invoke(fn, f"set_gravity({name}=)", (), {name: np.asarray(gravity, dtype=np.float64)})
    return _invoke(fn, "set_gravity(vector)", (np.asarray(gravity, dtype=np.float64),), {})


def set_domain(system, lower, upper):
    """Set the axis-aligned domain box."""
    fn = require(getattr(system, "set_domain", None), "DEMSystem.set_domain")
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    return _invoke(fn, "set_domain", (lower, upper), {})


def set_wall_bc(system, mode="project"):
    """Select the wall model (``project`` = position projection, the v1 default)."""
    fn = require(getattr(system, "set_wall_bc", None), "DEMSystem.set_wall_bc")
    params = _params(fn) or {}
    for name in ("mode", "bc", "wall_bc"):
        if name in params:
            return _invoke(fn, f"set_wall_bc({name}=)", (), {name: mode})
    return _invoke(fn, "set_wall_bc", (mode,), {})


def add_particles(system, pos, vel, radius, density, omega=None):
    """Seed particles; ``omega`` is optional (defaults to zero spin)."""
    fn = require(getattr(system, "add_particles", None), "DEMSystem.add_particles")
    density_values = np.asarray(density, dtype=np.float64).reshape(-1)
    kwargs = {
        "pos": np.asarray(pos, dtype=np.float64),
        "vel": np.asarray(vel, dtype=np.float64),
        "radius": np.asarray(radius, dtype=np.float64).reshape(-1),
        # one density is a scalar; polydisperse seeding passes one value per particle
        "density": float(density_values[0]) if density_values.size == 1 else density_values,
    }
    if omega is not None:
        kwargs["omega"] = np.asarray(omega, dtype=np.float64)
    accepted = filter_kwargs(fn, "add_particles", kwargs)
    return _invoke(fn, "add_particles", (), accepted)


def step(system, n):
    """Advance ``n`` DEM time steps."""
    return _invoke(require(getattr(system, "step", None), "DEMSystem.step"), "step", (int(n),), {})


def set_coupler(system, coupler):
    """Attach a ``ParticleCoupler`` implementation."""
    return _invoke(require(getattr(system, "set_coupler", None), "DEMSystem.set_coupler"), "set_coupler", (coupler,), {})


def null_coupler():
    """Construct the do-nothing particle coupler."""
    mod = dem_module()
    cls = require(getattr(mod, "NullCoupler", None), "NullCoupler")
    return _invoke(cls, "NullCoupler()", (), {})


def lbm_coupler(lb, *, mode, fluid_density, fluid_viscosity):
    """Construct the LBM adapter coupler around an existing 2D solver."""
    mod = dem_module()
    cls = require(getattr(mod, "LbmCoupler", None), "LbmCoupler")
    kwargs = {"mode": str(mode), "fluid_density": float(fluid_density), "fluid_viscosity": float(fluid_viscosity)}
    return _invoke(cls, "LbmCoupler(...)", (lb,), filter_kwargs(cls, "LbmCoupler(...)", kwargs))


def exchange_impulse(coupler):
    """Impulse the coupler applied to the fluid, in physical units.

    The name is read from the first available accessor; the gates measure the
    fluid field independently, so this is a reporting number only.
    """
    for name in ("exchange_impulse_si", "exchange_impulse", "impulse_si"):
        fn = getattr(coupler, name, None)
        if fn is not None:
            ADAPTATIONS.append(f"exchange impulse read from {name}()")
            return np.asarray(fn(), dtype=np.float64)
    raise ContractMismatchError("ParticleCoupler exposes no exchange impulse accessor")


def has_exchange_impulse(coupler):
    return any(hasattr(coupler, name) for name in ("exchange_impulse_si", "exchange_impulse", "impulse_si"))


# --------------------------------------------------------------------------- #
# field access
# --------------------------------------------------------------------------- #
def read_scalar(value):
    """Read a 0-D Taichi field, a numpy 0-d array or a plain Python scalar."""
    if isinstance(value, (int, float, np.floating, np.integer)):
        return float(value)
    if hasattr(value, "to_numpy"):
        return float(np.asarray(value.to_numpy()).reshape(-1)[0])
    current = value
    for _ in range(3):
        try:
            current = current[None]
        except (TypeError, IndexError, KeyError):
            return float(np.asarray(current).reshape(-1)[0])
    return float(np.asarray(current).reshape(-1)[0])


def to_numpy(field):
    """Detached float64 copy of a Taichi field (or a plain array)."""
    if hasattr(field, "to_numpy"):
        field = field.to_numpy()
    return np.array(field, dtype=np.float64, copy=True)


def snapshot(system, n_active=None):
    """Field snapshot the gates reduce; ``n`` is the live particle count."""
    if n_active is None:
        n_active = int(read_scalar(getattr(system, "n_active")))
    n = int(n_active)
    out = {
        "n": n,
        "pos": to_numpy(system.pos)[:n],
        "vel": to_numpy(system.vel)[:n],
        "omega": to_numpy(system.omega)[:n] if hasattr(system, "omega") else np.zeros((n, 3)),
        "radius": to_numpy(system.radius)[:n],
        "mass": to_numpy(system.mass)[:n] if hasattr(system, "mass") else np.zeros(n),
        "active": to_numpy(system.active)[:n] if hasattr(system, "active") else np.ones(n),
    }
    if hasattr(system, "time"):
        out["time"] = read_scalar(system.time)
    return out


# --------------------------------------------------------------------------- #
# LBM side (only used by the coupling gate)
# --------------------------------------------------------------------------- #
def lbm2d(*, nx, ny, dx, dt):
    """Construct a 2D LBM solver with the documented constructor keywords.

    The shipped class is ``LBM2DSolver``; older trees exposed it as ``LBM2D``
    (a class inside the ``LBM.LBM2D`` module). The fallback keeps the coupling
    control leg runnable on either naming and records the choice.
    """
    from LBM import LBM2D as package

    cls = getattr(package, "LBM2DSolver", None) or getattr(package, "LBM2D", None)
    if not inspect.isclass(cls):
        from LBM.LBM2D import LBM2DSolver as cls  # noqa: PLC0415 - lazy import
    return _invoke(
        cls,
        "LBM2DSolver(...)",
        (),
        filter_kwargs(cls, "LBM2DSolver(...)", {"X": nx * dx, "Y": ny * dx, "dx": dx, "dt": dt}),
    )


def prime_uniform_flow(lb, velocity_lu):
    """Write a uniform lattice velocity and rebuild the equilibrium on it.

    ``keep_initial_fields`` has to be set *before* ``init_simulation()``: the
    solver reads it while initialising (``src/LBM/app.py`` assigns it, the
    constructors only ``getattr`` it) and would otherwise overwrite ``v`` with
    the quiescent state. The seed is verified after the rebuild, so a tree that
    drops the flag raises instead of quietly running on a zero field.
    """
    field = to_numpy(lb.v)
    seed = np.asarray(velocity_lu, dtype=np.float64).reshape(-1)[: field.shape[-1]]
    field[...] = seed.reshape(1, 1, 1, -1)
    lb.v.from_numpy(np.ascontiguousarray(field.astype(np.float32)))
    lb.keep_initial_fields = True
    lb.init_simulation()
    got = to_numpy(lb.v)[..., : seed.size].astype(np.float64)
    error = float(np.max(np.abs(got - seed.reshape(1, 1, 1, -1))))
    scale = max(float(np.max(np.abs(seed))), 1e-30)
    if error > 1e-6 * scale:
        raise ContractMismatchError(
            f"LBM2D dropped the uniform-flow seed (max|v-seed|={error:.3e}, "
            f"relative {error / scale:.3e}); keep_initial_fields is not honoured "
            f"by init_simulation()"
        )


def fluid_step(lb):
    lb.step()


def fluid_velocity(lb):
    """Lattice velocity field ``(nx, ny, nz, 3)`` as float64."""
    return to_numpy(lb.v)


# --------------------------------------------------------------------------- #
# checkpoint
# --------------------------------------------------------------------------- #
def has_checkpoint(system):
    return any(hasattr(system, name) for name in ("save", "save_checkpoint", "dump"))


def save_state(system, path):
    """Write a checkpoint; returns True when the package offers one."""
    for name in ("save", "save_checkpoint", "dump"):
        fn = getattr(system, name, None)
        if fn is not None:
            _invoke(fn, name, (str(path),), {})
            ADAPTATIONS.append(f"checkpoint written via DEMSystem.{name}()")
            return True
    mod = dem_module()
    fn = getattr(mod, "save_checkpoint", None)
    if fn is not None:
        _invoke(fn, "save_checkpoint(system, path)", (system, str(path)), {})
        ADAPTATIONS.append("checkpoint written via DEM.save_checkpoint()")
        return True
    return False


def load_state(system, path):
    """Read a checkpoint written by :func:`save_state`."""
    for name in ("load", "load_checkpoint", "restore"):
        fn = getattr(system, name, None)
        if fn is not None:
            return _invoke(fn, name, (str(path),), {})
    mod = dem_module()
    fn = getattr(mod, "load_checkpoint", None)
    if fn is not None:
        return _invoke(fn, "load_checkpoint(system, path)", (system, str(path)), {})
    raise ContractMismatchError("DEM exposes no checkpoint reader")


# --------------------------------------------------------------------------- #
# case files and CLI
# --------------------------------------------------------------------------- #
def parse_dem_model(block, dimension=None):
    """Validate one ``demModel`` block with the shipped strict parser."""
    module = dem_module()
    parser = require(getattr(module, "parse_dem_model", None), "parse_dem_model")
    kwargs = {} if dimension is None else {"dimension": dimension}
    return _invoke(parser, "parse_dem_model(...)", (block,), kwargs)


def dem_cli_available():
    """True when ``python -m DEM`` exists (the documented case runner)."""
    import importlib.util

    return importlib.util.find_spec("DEM.__main__") is not None


def read_case(path):
    """Parse a case YAML with the repository loader (no schema validation)."""
    from LBM.config import load_config

    return load_config(str(path))


DEFAULT_COMMAND = ["{python}", "-m", "DEM", "-c", "{case}"]


def case_command(case_path, runtime=None, python=None):
    """Build the DEM CLI argv for one case file (``runtime.command`` template)."""
    template = list((runtime or {}).get("command") or DEFAULT_COMMAND)
    if not template:
        raise ValueError("runtime.command is empty")
    exe = python or sys.executable
    argv = []
    for item in template:
        if item in ("python", "python3"):
            item = exe
        argv.append(item.replace("{python}", exe).replace("{case}", str(case_path)))
    return argv


def run_case(case_path, runtime=None, timeout=900, cwd=None, python=None):
    """Run one case end to end and return ``(returncode, stdout, stderr)``."""
    argv = case_command(case_path, runtime=runtime, python=python)
    timeout = int((runtime or {}).get("timeout_s", timeout))
    proc = subprocess.run(
        argv,
        cwd=str(cwd or os.getcwd()),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def describe_manifest(entry):
    """Compact one-line description used in evidence tables."""
    return json.dumps({k: entry[k] for k in ("case", "ndim", "gate") if k in entry}, sort_keys=True)
