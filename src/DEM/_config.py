"""Strict parser of the ``demModel`` configuration block.

Role:
    Turn the ``demModel`` mapping into an immutable :class:`DemConfig`, rejecting
    every unknown key, unknown enum value and unsupported combination with a
    message that names the key and the legal values (R16: no silent fallback).
    Also generates the initial particle cloud from the ``injection`` entries.
Callers:
    DEM.__init__, LBM.config._dem_loader, DEM.__main__
"""

import math
from dataclasses import dataclass

import numpy as np

DIMENSIONS = (2, 3)
WALL_MODELS = ("project",)
COUPLING_MODES = ("off", "one-way", "two-way")
PACKING_MODES = ("lattice", "random")

_TOP_KEYS = (
    "maxParticles", "seed", "material", "gravity", "timeStep", "domain",
    "walls", "injection", "coupling", "output", "delay",
)
_MATERIAL_KEYS = (
    "density", "restitution", "friction", "rollingFriction",
    "normalStiffness", "tangentialStiffness",
)
_TIMESTEP_KEYS = ("dt", "substeps")
_DOMAIN_KEYS = ("min", "max")
_WALL_KEYS = ("bc", "boundary", "geometry")
_INJECTION_KEYS = ("count", "radius", "region", "velocity", "packing")
_RADIUS_KEYS = ("min", "max")
_REGION_KEYS = ("min", "max")
_COUPLING_KEYS = ("mode", "fluidDensity", "fluidViscosity", "sampleEvery")
_OUTPUT_KEYS = ("checkpoint",)

_MISSING = object()


@dataclass(frozen=True)
class DemConfig:
    """A validated ``demModel`` block. Every quantity is SI."""

    dimension: int
    max_particles: int
    seed: int
    density: float
    restitution: float
    friction: float
    rolling_friction: float
    normal_stiffness: float
    tangential_stiffness: float
    gravity: tuple
    dt: object
    delay: float
    substeps: int
    domain_min: tuple
    domain_max: tuple
    wall_bc: str
    wall_geometry: object
    injections: tuple
    coupling_mode: str
    fluid_density: float
    fluid_viscosity: float
    sample_every: int
    checkpoint: object


def _mapping(value, where):
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _reject_unknown(mapping, allowed, where):
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ValueError(
            f"{where} has unknown key(s) {unknown}; supported keys: {sorted(allowed)}"
        )


def _require(mapping, key, where, default=_MISSING):
    if key in mapping:
        return mapping[key]
    if default is _MISSING:
        raise ValueError(f"{where} is missing the required key {key!r}")
    return default


def _as_float(mapping, key, where, default=_MISSING):
    value = _require(mapping, key, where, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.{key} must be a number, got {value!r}")
    return float(value)


def _as_int(mapping, key, where, default=_MISSING):
    value = _require(mapping, key, where, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.{key} must be an integer, got {value!r}")
    number = int(value)
    if float(number) != float(value):
        raise ValueError(f"{where}.{key} must be an integer, got {value!r}")
    return number


def _as_vector(mapping, key, where, size, default=_MISSING):
    value = _require(mapping, key, where, default)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{where}.{key} must be a list of {size} numbers, got {value!r}")
    if len(value) != size:
        raise ValueError(f"{where}.{key} needs {size} components, got {len(value)}: {value!r}")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{where}.{key} must contain numbers, got {item!r}")
        out.append(float(item))
    return tuple(out)


def _as_enum(mapping, key, where, choices, default=_MISSING):
    value = _require(mapping, key, where, default)
    if not isinstance(value, str) or value.strip().lower() not in choices:
        raise ValueError(
            f"{where}.{key} must be one of {list(choices)}, got {value!r}"
        )
    return value.strip().lower()


def _parse_injection(entry, index, dimension):
    where = f"demModel.injection[{index}]"
    _mapping(entry, where)
    _reject_unknown(entry, _INJECTION_KEYS, where)
    count = _as_int(entry, "count", where)
    if count < 1:
        raise ValueError(f"{where}.count must be positive, got {count}")
    radius_block = _mapping(_require(entry, "radius", where), f"{where}.radius")
    _reject_unknown(radius_block, _RADIUS_KEYS, f"{where}.radius")
    r_min = _as_float(radius_block, "min", f"{where}.radius")
    r_max = _as_float(radius_block, "max", f"{where}.radius")
    if not 0.0 < r_min <= r_max:
        raise ValueError(
            f"{where}.radius needs 0 < min <= max, got min={r_min!r} max={r_max!r}"
        )
    region_block = _mapping(_require(entry, "region", where), f"{where}.region")
    _reject_unknown(region_block, _REGION_KEYS, f"{where}.region")
    lo = _as_vector(region_block, "min", f"{where}.region", dimension)
    hi = _as_vector(region_block, "max", f"{where}.region", dimension)
    if any(b <= a for a, b in zip(lo, hi)):
        raise ValueError(f"{where}.region must have max > min on every axis, got {lo} -> {hi}")
    for axis in range(dimension):
        if hi[axis] - lo[axis] < 2.0 * r_max:
            raise ValueError(
                f"{where}.region axis {axis} spans {hi[axis] - lo[axis]:.3e} m, "
                f"narrower than one particle diameter {2.0 * r_max:.3e} m"
            )
    velocity = _as_vector(entry, "velocity", where, dimension, default=tuple([0.0] * dimension))
    packing = _as_enum(entry, "packing", where, PACKING_MODES, default="lattice")
    return {
        "count": count,
        "radius_min": r_min,
        "radius_max": r_max,
        "region_min": lo,
        "region_max": hi,
        "velocity": velocity,
        "packing": packing,
    }


def parse_dem_model(block, *, dimension=None):
    """Validate a ``demModel`` mapping and return a :class:`DemConfig`.

    ``dimension`` is the solver dimension (``basic.dimension``); it must agree
    with the length of every vector in the block.
    """
    block = _mapping(block, "demModel")
    _reject_unknown(block, _TOP_KEYS, "demModel")
    dim = 2 if dimension is None else int(dimension)
    if dim not in DIMENSIONS:
        raise ValueError(f"basic.dimension must be one of {list(DIMENSIONS)}, got {dim!r}")

    max_particles = _as_int(block, "maxParticles", "demModel")
    if max_particles < 1:
        raise ValueError(f"demModel.maxParticles must be positive, got {max_particles}")

    material = _mapping(_require(block, "material", "demModel"), "demModel.material")
    _reject_unknown(material, _MATERIAL_KEYS, "demModel.material")
    density = _as_float(material, "density", "demModel.material")
    if density <= 0.0:
        raise ValueError(f"demModel.material.density must be positive, got {density!r}")
    restitution = _as_float(material, "restitution", "demModel.material")
    if not 0.0 <= restitution <= 1.0:
        raise ValueError(
            f"demModel.material.restitution must lie in [0, 1], got {restitution!r}"
        )
    friction = _as_float(material, "friction", "demModel.material", default=0.0)
    if friction < 0.0:
        raise ValueError(f"demModel.material.friction must be non-negative, got {friction!r}")
    rolling = _as_float(material, "rollingFriction", "demModel.material", default=0.0)
    if rolling < 0.0:
        raise ValueError(
            f"demModel.material.rollingFriction must be non-negative, got {rolling!r}"
        )
    stiffness = _as_float(material, "normalStiffness", "demModel.material")
    if stiffness <= 0.0:
        raise ValueError(
            f"demModel.material.normalStiffness must be positive, got {stiffness!r}"
        )
    tangential = _as_float(
        material, "tangentialStiffness", "demModel.material", default=0.4 * stiffness
    )
    if tangential <= 0.0:
        raise ValueError(
            f"demModel.material.tangentialStiffness must be positive, got {tangential!r}"
        )

    gravity = _as_vector(block, "gravity", "demModel", dim)

    time_block = _mapping(_require(block, "timeStep", "demModel"), "demModel.timeStep")
    _reject_unknown(time_block, _TIMESTEP_KEYS, "demModel.timeStep")
    raw_dt = _require(time_block, "dt", "demModel.timeStep", default="auto")
    if isinstance(raw_dt, str):
        if raw_dt.strip().lower() != "auto":
            raise ValueError(
                f"demModel.timeStep.dt must be a number or 'auto', got {raw_dt!r}"
            )
        dt = None
    else:
        dt = _as_float(time_block, "dt", "demModel.timeStep")
        if dt <= 0.0:
            raise ValueError(f"demModel.timeStep.dt must be positive, got {dt!r}")
    raw_substeps = _require(time_block, "substeps", "demModel.timeStep", default="auto")
    if isinstance(raw_substeps, str):
        if raw_substeps.strip().lower() != "auto":
            raise ValueError(
                f"demModel.timeStep.substeps must be an integer or 'auto', "
                f"got {raw_substeps!r}"
            )
        substeps = 0
    else:
        substeps = _as_int(time_block, "substeps", "demModel.timeStep")
        if substeps < 0:
            raise ValueError(
                f"demModel.timeStep.substeps must be non-negative, got {substeps}"
            )

    domain = _mapping(_require(block, "domain", "demModel"), "demModel.domain")
    _reject_unknown(domain, _DOMAIN_KEYS, "demModel.domain")
    domain_min = _as_vector(domain, "min", "demModel.domain", dim)
    domain_max = _as_vector(domain, "max", "demModel.domain", dim)
    if any(b <= a for a, b in zip(domain_min, domain_max)):
        raise ValueError(
            f"demModel.domain must have max > min on every axis, got "
            f"{domain_min} -> {domain_max}"
        )

    # The optional wall geometry rejects a coupled run, so the coupling mode is
    # read here with the same strict enum helper; the full block is parsed below.
    coupling_mode = _as_enum(
        _mapping(block.get("coupling", {}), "demModel.coupling"),
        "mode", "demModel.coupling", COUPLING_MODES, default="off",
    )

    walls = _mapping(_require(block, "walls", "demModel"), "demModel.walls")
    _reject_unknown(walls, _WALL_KEYS, "demModel.walls")
    wall_bc = _as_enum(walls, "bc", "demModel.walls", WALL_MODELS, default="project")
    boundary = _require(walls, "boundary", "demModel.walls", default="auto")
    if boundary != "auto" and not isinstance(boundary, dict):
        raise ValueError(
            f"demModel.walls.boundary must be 'auto' or a mapping, got {boundary!r}"
        )
    if isinstance(boundary, dict):
        for axis_name, pair in boundary.items():
            if axis_name not in "xyz"[:dim]:
                raise ValueError(
                    f"demModel.walls.boundary names axis {axis_name!r}; "
                    f"legal axes for dimension {dim}: {list('xyz'[:dim])}"
                )
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(
                    f"demModel.walls.boundary.{axis_name} must be a [min, max] pair, "
                    f"got {pair!r}"
                )

    # Imported lazily: DEM._config stays pure Python (no Taichi) for cases with
    # no pipe geometry, as relied on by tests/dem/test_dem_config.py.
    wall_geometry = None
    if "geometry" in walls:
        from DEM._wall import parse_wall_geometry

        wall_geometry = parse_wall_geometry(
            walls,
            dimension=dim,
            domain_min=domain_min,
            domain_max=domain_max,
            wall_bc=wall_bc,
            coupling_mode=coupling_mode,
        )

    injections = _require(block, "injection", "demModel", default=())
    if not isinstance(injections, (list, tuple)):
        raise ValueError(
            f"demModel.injection must be a list of injection blocks, got "
            f"{type(injections).__name__}"
        )
    parsed_injections = tuple(
        _parse_injection(entry, index, dim) for index, entry in enumerate(injections)
    )
    total = sum(entry["count"] for entry in parsed_injections)
    if total > max_particles:
        raise ValueError(
            f"demModel.injection asks for {total} particles but maxParticles is "
            f"{max_particles}"
        )

    coupling = _mapping(_require(block, "coupling", "demModel", default={}), "demModel.coupling")
    _reject_unknown(coupling, _COUPLING_KEYS, "demModel.coupling")
    coupling_mode = _as_enum(coupling, "mode", "demModel.coupling", COUPLING_MODES, default="off")
    fluid_density = _as_float(coupling, "fluidDensity", "demModel.coupling", default=1.2)
    if fluid_density <= 0.0:
        raise ValueError(
            f"demModel.coupling.fluidDensity must be positive, got {fluid_density!r}"
        )
    fluid_viscosity = _as_float(
        coupling, "fluidViscosity", "demModel.coupling", default=1.8e-5
    )
    if fluid_viscosity <= 0.0:
        raise ValueError(
            f"demModel.coupling.fluidViscosity must be positive, got {fluid_viscosity!r}"
        )
    sample_every = _as_int(coupling, "sampleEvery", "demModel.coupling", default=1)
    if sample_every < 1:
        raise ValueError(
            f"demModel.coupling.sampleEvery must be at least 1, got {sample_every}"
        )

    output = _mapping(_require(block, "output", "demModel", default={}), "demModel.output")
    _reject_unknown(output, _OUTPUT_KEYS, "demModel.output")
    checkpoint = _require(output, "checkpoint", "demModel.output", default=None)
    if checkpoint is not None and not isinstance(checkpoint, str):
        raise ValueError(
            f"demModel.output.checkpoint must be a path or null, got {checkpoint!r}"
        )

    seed = _as_int(block, "seed", "demModel", default=0)
    delay = _as_float(block, "delay", "demModel", default=0.0)
    if delay < 0.0:
        raise ValueError(f"demModel.delay must be non-negative, got {delay!r}")

    return DemConfig(
        dimension=dim,
        max_particles=max_particles,
        seed=seed,
        density=density,
        restitution=restitution,
        friction=friction,
        rolling_friction=rolling,
        normal_stiffness=stiffness,
        tangential_stiffness=tangential,
        gravity=gravity,
        dt=dt,
        delay=delay,
        substeps=substeps,
        domain_min=domain_min,
        domain_max=domain_max,
        wall_bc=wall_bc,
        wall_geometry=wall_geometry,
        injections=parsed_injections,
        coupling_mode=coupling_mode,
        fluid_density=fluid_density,
        fluid_viscosity=fluid_viscosity,
        sample_every=sample_every,
        checkpoint=checkpoint,
    )


def _lattice_cloud(entry, rng):
    """Fill the region with a jittered lattice, bottom layer first."""
    dim = len(entry["region_min"])
    r_max = entry["radius_max"]
    spacing = 2.0 * r_max * 1.02
    lo = np.asarray(entry["region_min"], dtype=np.float64)
    hi = np.asarray(entry["region_max"], dtype=np.float64)
    vertical = dim - 1
    counts = []
    for axis in range(dim):
        if axis == vertical:
            counts.append(0)
            continue
        span = hi[axis] - lo[axis] - 2.0 * r_max
        counts.append(max(1, int(math.floor(span / spacing)) + 1))
    per_layer = int(np.prod([counts[axis] for axis in range(dim) if axis != vertical]))
    layers = int(math.ceil(entry["count"] / per_layer))
    needed = lo[vertical] + 2.0 * r_max + (layers - 1) * spacing
    if needed > hi[vertical]:
        raise ValueError(
            f"demModel.injection packing='lattice' needs {layers} layers of "
            f"{spacing:.3e} m for {entry['count']} particles, which does not fit in "
            f"the region height {hi[vertical] - lo[vertical]:.3e} m; lower the count "
            f"or enlarge the region"
        )
    slots = []
    for layer in range(layers):
        for flat in range(per_layer):
            index = flat
            cell = []
            for axis in range(dim):
                if axis == vertical:
                    cell.append(layer)
                else:
                    cell.append(index % counts[axis])
                    index //= counts[axis]
            slots.append(cell)
    order = rng.permutation(len(slots))[: entry["count"]]
    radius = rng.uniform(entry["radius_min"], entry["radius_max"], entry["count"])
    pos = np.zeros((entry["count"], dim), dtype=np.float64)
    for slot_index, flat_index in enumerate(order):
        slot = slots[int(flat_index)]
        for axis in range(dim):
            if axis == vertical:
                base = lo[axis] + r_max + (slot[axis] + 0.5) * spacing
            else:
                base = lo[axis] + r_max + slot[axis] * spacing
            jitter = rng.uniform(-0.005, 0.005) * spacing if axis != vertical else 0.0
            pos[slot_index, axis] = base + jitter
    return pos, radius


def _random_cloud(entry, rng):
    """Rejection-sample non-overlapping spheres inside the region."""
    dim = len(entry["region_min"])
    lo = np.asarray(entry["region_min"], dtype=np.float64)
    hi = np.asarray(entry["region_max"], dtype=np.float64)
    radius = rng.uniform(entry["radius_min"], entry["radius_max"], entry["count"])
    pos = np.zeros((entry["count"], dim), dtype=np.float64)
    placed = 0
    attempts = 0
    limit = 200 * entry["count"]
    while placed < entry["count"]:
        attempts += 1
        if attempts > limit:
            raise ValueError(
                f"demModel.injection packing='random' could not place "
                f"{entry['count']} particles in the region after {limit} attempts; "
                f"lower the count or use packing='lattice'"
            )
        candidate = lo + rng.random(dim) * (hi - lo)
        if placed == 0:
            pos[placed] = candidate
            placed += 1
            continue
        gap = np.linalg.norm(pos[:placed] - candidate, axis=1)
        if np.all(gap > radius[placed] + radius[:placed]):
            pos[placed] = candidate
            placed += 1
    return pos, radius


def initial_particles(config, rng=None):
    """Generate the initial cloud described by ``config.injections``.

    Returns ``{"pos", "vel", "radius", "density"}``; positions live strictly
    inside the domain and no two particles overlap.
    """
    rng = np.random.default_rng(config.seed) if rng is None else rng
    dim = config.dimension
    blocks = []
    for entry in config.injections:
        if entry["packing"] == "lattice":
            pos, radius = _lattice_cloud(entry, rng)
        else:
            pos, radius = _random_cloud(entry, rng)
        vel = np.tile(np.asarray(entry["velocity"], dtype=np.float64), (entry["count"], 1))
        blocks.append((pos, vel, radius))
    if not blocks:
        return {
            "pos": np.zeros((0, dim), dtype=np.float64),
            "vel": np.zeros((0, dim), dtype=np.float64),
            "radius": np.zeros(0, dtype=np.float64),
            "density": float(config.density),
        }
    cloud = {
        "pos": np.concatenate([block[0] for block in blocks], axis=0),
        "vel": np.concatenate([block[1] for block in blocks], axis=0),
        "radius": np.concatenate([block[2] for block in blocks], axis=0),
        "density": float(config.density),
    }
    geometry = getattr(config, "wall_geometry", None)
    if geometry is not None:
        from DEM._wall import validate_geometry_seeds

        validate_geometry_seeds(geometry, cloud["pos"], cloud["radius"])
    return cloud
