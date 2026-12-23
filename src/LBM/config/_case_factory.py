"""Programmatic LBM case factory -- build a valid YAML config from a few params.

The preferred workflow is config-driven (a ``config.yaml`` dict run through
``SimulationRunner`` / ``lbm -c case.yaml``); ``build_case()`` generates a
complete, validator-clean config from a handful of high-level arguments so tests
and examples stay declarative.  Pure Python (no Taichi import), so it runs
standalone and is cheap to unit test.

    from LBM.config._case_factory import build_case, write_case
    cfg = build_case(dim=2, nx=200, ny=50, name="poiseuille", viscosity=1e-4, dt=5e-5)
    write_case(cfg, "my_case.yaml")

See tests/misc/test_case_factory.py for the supported knobs.
"""

from __future__ import annotations

from pathlib import Path

# 2D face names in BC order (left,right,down,up); 3D adds forward/back.
_FACES_2D = ["left", "right", "down", "up"]
_FACES_3D = ["left", "right", "down", "up", "forward", "back"]

_DEFAULT_BC = {
    "left": "inlet",
    "right": "outlet",
    "down": "wall",
    "up": "wall",
    "forward": "wall",
    "back": "wall",
}


def _check_build_axes(dim, nz, streaming, collision, axisym) -> None:
    """Reject axis/model combinations the solvers cannot build (see build_case)."""
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if nz != 1 and dim == 2:
        raise ValueError("2D cases must have nz=1")
    if streaming not in ("ab", "aa", "slbm"):
        raise ValueError(f"streaming must be ab|aa|slbm, got {streaming}")
    if collision not in ("bgk", "mrt"):
        raise ValueError(f"collision must be bgk|mrt, got {collision}")
    if axisym and dim != 2:
        raise ValueError("axisym requires dim=2")


# ``flowProperties.viscosity`` / ``thermalPropertiesFluid.conductivity`` are
# *records*; the vocabulary is pinned here so a typo fails at build time (R16).
_VISCOSITY_TYPES = ("constant", "sutherland", "mixture")
_FLUID_CONDUCTIVITY_TYPES = ("constant", "polynomial", "mixture", "eucken")
_EOS_TYPES = ("compressible", "incompressible", "vanderwaals")


def _viscosity_section(viscosity) -> dict:
    """Build ``flowProperties.viscosity`` from a bare nu or a full record.

    Accepting the record keeps the YAML -> form -> YAML round-trip idempotent:
    handing a section back as a bare float writes ``value: {type: constant, ...}``,
    a nested dict both validators pass and ``set_viscosity`` detonates on later.
    """
    if viscosity is None:
        return {"type": "constant", "value": 1e-5}
    if isinstance(viscosity, dict):
        vtype = str(viscosity.get("type", "constant")).lower()
        if vtype not in _VISCOSITY_TYPES:
            raise ValueError(
                f"viscosity.type={vtype!r} is not a solver viscosity record; "
                f"use one of {', '.join(_VISCOSITY_TYPES)}"
            )
        if vtype == "constant" and not isinstance(
            viscosity.get("value"), (int, float)
        ):
            raise ValueError(
                "viscosity.value must be a number for type=constant, got "
                f"{viscosity.get('value')!r}. A whole record landed here -- "
                "the caller unwrapped it wrongly (the console's form echo used "
                "to pass the entire section back as the value)."
            )
        if vtype == "sutherland" and (
            viscosity.get("As") is None or viscosity.get("Ts") is None
        ):
            raise ValueError(
                "viscosity.type=sutherland requires both As and Ts "
                "(the loader reads them from the same record)"
            )
        return dict(viscosity)
    return {"type": "constant", "value": float(viscosity)}


def _conductivity_section(conductivity, *, axisym: bool, default: float) -> dict:
    """Build ``thermalPropertiesFluid.conductivity``.

    ``eucken`` is accepted for every format: the kernel arithmetic lives in
    ``common/_thermal_base.py::eucken_conductivity`` and the gas-state prerequisite
    (Cv = cp - R needs R) is enforced loudly by each format's ``init_simulation``.
    """
    if conductivity is None:
        return {"type": "constant", "value": default}
    if not isinstance(conductivity, dict):
        return {"type": "constant", "value": float(conductivity)}
    ctype = str(conductivity.get("type", "constant")).lower()
    if ctype not in _FLUID_CONDUCTIVITY_TYPES:
        raise ValueError(
            f"fluid_conductivity.type={ctype!r} is not a solver conductivity "
            f"record; use one of {', '.join(_FLUID_CONDUCTIVITY_TYPES)}"
        )
    if ctype == "constant" and not isinstance(
        conductivity.get("value"), (int, float)
    ):
        raise ValueError(
            "fluid_conductivity.value must be a number for type=constant, got "
            f"{conductivity.get('value')!r}"
        )
    return dict(conductivity)


def _build_boundary_section(faces, bc, chemistry, temperature,
                            inlet_velocity, flowrate, uconv, v3) -> dict:
    """Turn ``bc`` (face -> type) into the ``boundaryCondition`` section.

    * Types outside ``FLOW_BC_TYPES`` (``LBM.util.flag``) are rejected HERE, so a
      typo fails in pure Python rather than mid-run.
    * Species faces must match the flow for ``diffusionForm=mass_fraction``:
      periodic <-> periodic, ``zeroGradient`` only against a closed wall.  A
      chemistry case that leaves ``bc`` unset therefore gets a closed box.
    """
    from LBM.util.flag import FLOW_BC_TYPES

    bc = bc or {}
    for face, btype in bc.items():
        if btype not in FLOW_BC_TYPES:
            raise ValueError(
                f"bc[{face!r}]={btype!r} is not a valid flow boundary type; use "
                f"one of: {', '.join(FLOW_BC_TYPES)}"
            )

    closed = bool(chemistry) and not bc
    boundary: dict = {}
    for face in faces:
        btype = "wall" if closed else bc.get(face, _DEFAULT_BC[face])
        entry = {"flow": {"type": btype}}
        # inlet/outlet values apply to whichever face carries the BC (ax: an axial end)
        if btype == "inlet":
            entry["flow"]["velocity"] = v3(inlet_velocity or [0.01])
        elif btype == "outlet":
            entry["flow"]["rho"] = 1.0
        elif btype == "outlet_pressure":
            entry["flow"]["rho"] = 1.0
        elif btype == "inlet_flowrate":
            # validator requires flow.flowrate for this type
            entry["flow"]["flowrate"] = float(flowrate if flowrate is not None else 0.01)
        elif btype == "outlet_convective":
            entry["flow"]["uconv"] = float(uconv if uconv is not None else 0.01)
            entry["flow"]["rho"] = 1.0
        if chemistry:
            if btype == "periodic":
                entry["chemical"] = {"type": "periodic"}
            elif btype in ("wall", "symmetric"):
                entry["chemical"] = {"type": "zeroGradient"}
        if temperature and btype in ("wall", "symmetric"):
            entry["thermalFluid"] = {"type": "zeroGradient"}
            entry["thermalSolid"] = {"type": "none"}
        boundary[face] = entry
    return boundary


def build_case(
    *,
    dim: int = 2,
    nx: int = 200,
    ny: int = 50,
    nz: int = 1,
    dx: float = 1e-3,
    dt: float = 1e-5,
    name: str = "case",
    arch: str = "cpu",
    precision: str = "f32",
    streaming: str = "ab",
    collision: str = "bgk",
    axisym: bool = False,
    viscosity: float | dict | None = None,
    eos: str | None = None,
    # Explicit low-Mach p / rho_g ledger (ax only).  OFF by default; mutually
    # exclusive with ``pyro_volume_projection`` (same "where does gas go" question).
    pressure_evolution: bool | None = None,
    pressure_source_momentum: bool | None = None,
    # Gas-side capacity volume book: pore volume vs whole cell.
    fluid_capacity_volumetric: bool | None = None,
    # ``thermalPropertiesFluid.conductivity`` override (eucken is ax-only).
    fluid_conductivity: dict | None = None,
    temperature: bool = False,
    chemistry: bool = False,
    porous_media: bool = False,
    radiation: bool = False,
    radiation_properties: dict | None = None,
    steady_state: dict | None = None,
    steps: int = 1000,
    bc: dict | None = None,
    inlet_velocity: list | None = None,
    flowrate: float | None = None,
    uconv: float | None = None,
    body_force: list | None = None,
    initial_velocity: list | None = None,
    geometry: dict | None = None,
    initial_conditions: dict | None = None,
) -> dict:
    """Build a complete, validator-clean LBM config dict.

    Args:
        dim: 2 or 3.
        nx/ny/nz: grid cell counts; physical size = cell * dx.
        dx/dt: lattice spacing / timestep (physical units).
        streaming: "ab" | "aa" | "slbm". collision: "bgk" | "mrt".
        axisym: 2D axisymmetric (``basic.axisym``); the geometry list stays 2
            entries [Lr, Lz] and the solver derives nz = Lz/dx.
        bc: face -> BC type override (defaults inlet/outlet/wall/wall); every
            name must be in ``LBM.util.flag.FLOW_BC_TYPES``.
        inlet_velocity: [vx, vy(, vz)] applied to the left face when inlet.
        flowrate: prescribed volume flow for ``inlet_flowrate`` faces (default
            0.01); that BC is unusable without it.
        uconv: convective outflow velocity for ``outlet_convective`` (default 0.01).
        body_force: [fx, fy(, vz)] via Guo force, in lattice units (per-step
            acceleration, same convention as ``inlet_velocity``).
        initial_velocity: initial flow velocity (defaults 0).
        viscosity: kinematic viscosity [m2/s], or a full record
            ``{"type": "constant"|"sutherland"|"mixture", ...}`` written verbatim.
        eos: ``flowProperties.eos`` -- ``compressible`` (default) |
            ``incompressible`` | ``vanderwaals``.
        pressure_evolution: arm ``basic.pressureEvolution`` (ax only) -- publish
            the absolute pressure plus ``rho_g = p/(R_mix T)`` instead of the
            per-step Poisson projection; raises together with the projection.
        fluid_capacity_volumetric: does the fluid side's per-cell heat capacity
            count the pore volume (``eps = 1 - solid``) or the whole cell?  OFF by
            default so the archived anchors do not move.
        fluid_conductivity: ``thermalPropertiesFluid.conductivity`` record --
            ``constant`` | ``polynomial`` | ``mixture`` | ``eucken`` (needs a gas
            state: axisym or 3D).
        geometry: {zone: {type, center, radius, height, ...}} for solids.
        initial_conditions: optional prebuilt initialCondition section.
        radiation_properties: emitted when ``radiation=True`` (default
            ``{"type": "mean_temp", "Tambient": 300}``); given with
            ``radiation=False`` -> ValueError.
        steady_state: optional ``steadyState`` section (converge-and-stop).
        steps: endTime in lattice steps (timeControl.endTime = steps*dt).
    """
    _check_build_axes(dim, nz, streaming, collision, axisym)

    geom = [nx * dx, ny * dx] if dim == 2 else [nx * dx, ny * dx, nz * dx]

    # Flow velocities are always 3-component; pad with zeros so loaders never index OOB.
    def _v3(seq) -> list:
        s = list(seq or [])
        return (s + [0.0] * 3)[:3]

    faces = _FACES_2D if dim == 2 else _FACES_3D
    boundary = _build_boundary_section(
        faces, bc, chemistry, temperature, inlet_velocity, flowrate, uconv, _v3
    )

    if eos is not None:
        eos_clean = str(eos).strip().lower()
        if eos_clean not in _EOS_TYPES:
            raise ValueError(
                f"eos={eos!r} is not a solver compressibility model; use one of "
                f"{', '.join(_EOS_TYPES)} (ideal_gas was renamed to "
                "compressible on )"
            )
    flow_props: dict = {
        "eos": str(eos).strip().lower() if eos is not None else "compressible",
        "viscosity": _viscosity_section(viscosity),
    }
    if body_force:
        flow_props["bodyForce"] = {
            "x": float(body_force[0]),
            "y": float(body_force[1]),
            "z": float(body_force[2]) if len(body_force) > 2 else 0.0,
        }

    module = {
        "flow": True,
        "temperature": temperature,
        "chemistry": chemistry,
        "porous_media": porous_media,
        "radiation": radiation,
    }

    if initial_conditions is not None:
        ic = initial_conditions
    else:
        ic = {"flow": {"rho": 1.0, "velocity": _v3(initial_velocity or [0.0, 0.0, 0.0])}}

    basic: dict = {
        "name": name,
        "dimension": dim,
        "arch": arch,
        "precision": precision,
        "streaming": streaming,
        "collision": collision,
    }
    if axisym:
        basic["axisym"] = True

    # basic.pressureEvolution: the sub-key only takes effect with the pressure
    # solve itself, so arming it alone would run the case without its momentum book.
    if pressure_source_momentum is not None and not pressure_evolution:
        raise ValueError(
            "pressure_source_momentum was given but pressure_evolution is "
            "absent or false: the sub-key only takes effect with the pressure "
            "solve itself. Set pressure_evolution=True alongside it, or drop "
            "pressure_source_momentum."
        )
    if pressure_evolution is not None:
        if pressure_evolution and not axisym:
            raise ValueError(
                "pressure_evolution is only implemented for the axisymmetric "
                "format (the p/rho_g ledger lives in LBM_ax/_pressure.py); "
                "3D is not wired. Drop it, or pass axisym=True with dim=2."
            )
        basic["pressureEvolution"] = bool(pressure_evolution)
        if pressure_evolution:
            # Default ON when armed (matches the loader's own default).
            basic["pressureSourceMomentum"] = (
                True if pressure_source_momentum is None
                else bool(pressure_source_momentum)
            )

    if fluid_capacity_volumetric is not None:
        basic["fluidCapacityVolumetric"] = bool(fluid_capacity_volumetric)

    cfg: dict = {
        "basic": basic,
        "module": module,
        "spaceControl": {"geometry": geom, "DX": dx},
        "timeControl": {"startTime": 0, "endTime": steps * dt, "DT": dt},
        "flowProperties": flow_props,
        "boundaryCondition": boundary,
        "initialCondition": ic,
        "outputControl": {
            "log": {"interval": dt, "LOD": 1},
            "vtk": {"interval": max(dt * 100, dt), "path": f"output_{name}", "clear": True},
            "snapshot": {"interval": max(dt * 100, dt), "path": "snapshot"},
        },
    }

    if geometry:
        cfg["geometry"] = geometry
        if "solid" not in ic:
            if porous_media:
                # porous solid referencing every geometry zone
                ic["solid"] = {
                    "solid1": {
                        "zone": "ALL",
                        "type": "poro",
                        "porosity": 0.4,
                        "porousModel": "darcy",
                        "darcy": 2.5e6,
                    }
                }
            else:
                # no porous module: apply the zones as impermeable walls,
                # otherwise the geometry is loaded but never stamped solid
                ic["solid"] = {"solid1": {"zone": "ALL", "type": "concrete"}}

    if temperature:
        fluid_thermal = _default_thermal(fluid=True)
        if fluid_conductivity is not None:
            # Overriding the conductivity without module.temperature writes a dead
            # section -- the loader only reads it when that module is on.
            fluid_thermal["conductivity"] = _conductivity_section(
                fluid_conductivity, axisym=axisym, default=0.0258
            )
        cfg["thermalPropertiesFluid"] = fluid_thermal
        cfg["thermalPropertiesSolid"] = _default_thermal(fluid=False)
        if "thermal" not in ic:
            ic["thermal"] = {"T": 300, "TF": 300, "TS": 300}
    elif fluid_conductivity is not None:
        raise ValueError(
            "fluid_conductivity given but temperature=False — the thermal "
            "module is off, so thermalPropertiesFluid is never read and the "
            "section would be silently dead"
        )

    if chemistry:
        cfg["chemicalProperties"] = _default_chemical()

    if radiation:
        # module.radiation without a radiationProperties section is inert, so emit a
        # working default to make build_case(radiation=True) actually radiate.
        cfg["radiationProperties"] = dict(radiation_properties) if radiation_properties else {
            "type": "mean_temp",
            "Tambient": 300.0,
        }
    elif radiation_properties:
        raise ValueError(
            "radiation_properties given but radiation=False — the module flag "
            "is off, so the section would be silently dead"
        )

    if steady_state:
        cfg["steadyState"] = dict(steady_state)

    return cfg


def _default_thermal(*, fluid: bool) -> dict:
    """Default thermalProperties[Fluid|Solid] section (validator-required when temperature=True)."""
    base = {
        "delay": 0,
        # The band must BRACKET the IC this factory writes (300 K).  The historical
        # `[0, 1]` default capped every config-driven thermal case at 1 K; the upper
        # bound matches the loader's ramp default (`end: 2000`).
        "normalize": {"Trange": [0.0, 2000.0]},
        "thermalDiff": {"type": "derived"},
        "conductivity": {
            "type": "constant",
            "value": 0.0258 if fluid else 0.2,
        },
        "capacity": {
            "type": "constant",
            "value": 1000 if fluid else 1500,
        },
    }
    if not fluid:
        base["shapeFactor"] = 1.0
    return base


def _default_chemical() -> dict:
    """Minimal chemicalProperties (input type, one inert + one active species)."""
    return {
        "type": "input",
        "diffusionForm": "mass_fraction",
        "delay": 0,
        "inertSpecie": "N2",
        "species": {
            "N2": {
                "molemass": 28,
                "composition": {"N": 2},
                "state": "fluid",
                "viscosity": {"type": "constant", "value": 3e-5},
                "thermodynamic": {"type": "constant", "capacity": 742, "enthalpy": 100, "unit": "mass-based"},
                "diffusitivity": {"type": "constant", "value": 1e-5},
                "conductivity": {"type": "constant", "value": 0.0258},
            },
            "wood": {
                "molemass": 28,
                "state": "solid",
                "thermodynamic": {"type": "constant", "capacity": 1500, "enthalpy": 100, "unit": "mass-based"},
                "conductivity": {"type": "constant", "value": 0.341},
            },
            "char": {
                "molemass": 28,
                "state": "solid",
                "thermodynamic": {"type": "constant", "capacity": 1000, "enthalpy": 100, "unit": "mass-based"},
                "conductivity": {"type": "constant", "value": 0.156},
            },
        },
        "reactions": [
            {
                "name": "wood decomposition",
                "equation": "wood <=> char",
                "rate-constant": {"A": 1.08e9, "b": 0.0, "Ea": 148000.0},
                "deltaH": 80000,
                "unit": "mass-based",
                "kinetics": "mass-based",
            }
        ],
    }


def write_case(config: dict, path: str | Path) -> str:
    """Serialize a config dict to a YAML file; returns the absolute path written.

    Goes through `LBM.config._config_codec.dumps_yaml`, the single writer: a bare
    `ruamel.yaml.YAML()` writes ``1e-05`` without the mantissa decimal point, which
    pyyaml (YAML 1.1) reads back as a **str** -- the "PATCH rewrites poison the
    config" trap the codec exists to kill.
    """
    from ._config_codec import dumps_yaml

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n": Windows text mode would translate \n to \r\n (diff churn elsewhere).
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(dumps_yaml(config))
    return str(p.resolve())
