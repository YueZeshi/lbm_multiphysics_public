"""Config loader — YAML section parsers that apply a config to a solver.

Every ``load_*`` function parses one yaml section and calls the solver setters;
unknown keys and unknown enum values raise (R16).
"""

import os
import re

import numpy as np
import ruamel.yaml
import taichi as ti

from ..common._protocols import SolverInterface
from ..common._shared_io import check_ramp_rate
from ..util.constant import MOLEMASS
from ..util.constant import R as R_UNIVERSAL
from ..util.flag import (
    BC,
    BC_FLOW,
    COLLISION_MODEL,
    CONDUCTIVITY_MODEL,
    FLOW_BC_TYPES,
    FLUID_STATE_EQUATION,
    PORO_MODEL,
    RADIATION_MODEL,
    SPECIE_UNIT,
    STREAMING_MODEL,
    THERMO_MODEL,
    ForceModel,
    normalize_precision,
)
from ..util.validation import require_number, require_path
from ._species_diffusion import MASS_FRACTION_FORMS, species_diffusion_form
from ._velocity_profile import parse_profile_multipliers

_SEQ_TYPES = (list, tuple, ruamel.yaml.comments.CommentedSeq)
_STR_TYPES = (str,)

# Sentinel for "this optional key is ABSENT": deliberately NOT None, so a key
# PRESENT with a null value stays a hard error.
_UNIT_ABSENT = object()


def _resolved_arch():
    """Post-``ti.init`` resolved backend (``ti.gpu`` picks cuda → vulkan → …).

    None means "unknown" (runtime not initialized); callers must stay silent.
    """
    try:
        return ti.lang.impl.current_cfg().arch
    except Exception:
        return None


def _as_sequence(val):
    return val if isinstance(val, _SEQ_TYPES) else [val]


def _is_string(val):
    return isinstance(val, _STR_TYPES)


# Strict float literal: optional sign, digits, optional exponent. YAML 1.1
# resolves scientific notation only with a SIGNED exponent, so ``1.0e10`` lands
# as str and breaks arithmetic far from the load site (e.g. vtk.interval).
_NUMERIC_STR_RE = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$"
)


def normalise_numeric_strings(node, _count=None):
    """Recursively convert numeric strings (``"1.0e10"``, ``"5e3"``) to float.

    Runs once over the whole config at load time and is idempotent. Only a string
    whose ENTIRE value is a float literal containing '.' or an exponent converts;
    integer-shaped strings (``"123"``) stay strings because they may name species
    or paths. Returns (node, n_converted); works in place on CommentedMap/Seq.
    """
    if _count is None:
        _count = [0]
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, str):
                s = v.strip()
                if _NUMERIC_STR_RE.match(s) and ("." in s or "e" in s or "E" in s):
                    node[k] = float(s)
                    _count[0] += 1
            elif isinstance(v, dict) or isinstance(v, _SEQ_TYPES):
                normalise_numeric_strings(v, _count)
    elif isinstance(node, _SEQ_TYPES):
        for i, v in enumerate(node):
            if isinstance(v, str):
                s = v.strip()
                if _NUMERIC_STR_RE.match(s) and ("." in s or "e" in s or "E" in s):
                    node[i] = float(s)
                    _count[0] += 1
            elif isinstance(v, dict) or isinstance(v, _SEQ_TYPES):
                normalise_numeric_strings(v, _count)
    return node, _count[0]


def load_basic_config(config, logger):
    """Load basic config: dimension, arch, name, streaming model."""
    basic = config.get("basic")
    if basic is None:
        raise ValueError("basic missing")
    else:
        # `basic` has no other validation net: a typo like `axiym: true` would
        # silently run the CARTESIAN 2D solver. Warned, not raised, so forward-only
        # keys from newer versions don't hard-fail older runs.
        _BASIC_KEYS = {
            "dimension", "arch", "name", "author", "date", "type",
            "precision", "streaming", "collision", "solver_type", "axisym",
            # Recognised-but-retired: present raises the migration message below.
            "pyroMassSourceCap", "pyroMassSourceTCalib",
            "pyroMassSourceEnthalpy", "pyroVolumeProjection",
"pyroVolumeProjectionIters", "pyroVolumeProjectionDemand",
            "pyroVolumeExpansion", "pyroVolumeProjectionMobility",
            "pyroVolumeProjectionRelaxation",
            # Absolute-pressure / real-gas-density ledger: p = P0 + k(T)(rho - 1)
            # plus rho_g = p/(R_mix T); no elliptic solve. Default OFF.
            "pressureEvolution", "pressureSourceMomentum",
            # Gas capacity volume book: does the fluid side's per-cell heat capacity
            # count the PORE volume (eps = 1 - solid) or the whole cell? OF weights
            # the gas side by phi (volPyrolysis.C:1305, rho_g*Cp_g*phi), so ON is
            # the OF-consistent setting and has been the DEFAULT since; `false`
            # restores the archived behaviour bit for bit. The solid side needs no
            # switch: cp_s*rhos already is per unit total volume.
            "fluidCapacityVolumetric",
            # Retired, kept in the whitelist so they fail LOUDLY by name instead of
            # reading as a typo in the unknown-key warning path:
            "stefanFlow", "stefanFlowVelocity",
            "dragSeedCompensation",
            "darcyExactIntegrator",
            "wallMassProjection", "scalarOutflowIncomingOnly",
            "outletConvectiveMassConserving",
            # `ibm` = the enable switch for the immersed-boundary path (compile-time,
            # must be set before the first step; tests/core/test_ibm_config_path.py).
            # `offlineCache`/`advOpt` are NOT here: neither has a yaml consumer, so a
            # config carrying one gets the loud unknown-key warning instead of a
            # silent no-op. Registration is checked both ways by
            # tests/core/test_basic_key_registration.py.
            "units", "ibm", "psc",
            # 3D AA wall closure selector (see apply_aa_wall_closure).
            "aaWallClosure",
        }
        # Keys whose only legal value was the behaviour that became fixed: a
        # selector with one choice is a label, not a switch, so presence raises (R16).
        _REMOVED_BASIC_KEYS = {
            "flowFormat": (
                "LBM_ax has exactly one flow format, the strict transformed "
                "Guo 2009 family; the plain-f Zhou (2008) and legacy G = r*f "
                "schemes were removed"
            ),
            "scalarStreamMode": (
                "the scalar closure has exactly one mode, the per-link "
                "exchange (formerly mode 20); the other modes were removed"
            ),
            "pyroMassSource": (
                "the flow always consumes the chemistry gas mass source "
                "(drho); the OFF arm was a non-conservative dead store that "
                "kept 100 % of the produced gas out of the pellet's own "
                "continuity (report §29.3), so the key was removed"
            ),
        }
        for key, reason in _REMOVED_BASIC_KEYS.items():
            if key in basic:
                raise ValueError(
                    f"basic.{key} was removed: {reason}. "
                    f"Delete the basic.{key} key from the config."
                )
        for key, value in basic.items():
            logger.info(f"{key} : {value}")
            if key not in _BASIC_KEYS:
                logger.warning(
                    f"basic.{key}={value!r} is not a recognized basic-section "
                    "key (did you mean one of "
                    f"{sorted(_BASIC_KEYS)})? It has NO effect — if this is a "
                    "typo (e.g. axisym), the solver is NOT running what you "
                    "think."
                )

        dim = basic.get("dimension")
        axisym = basic.get("axisym", False)

        # Validated before ti.init() so a bad config costs no Taichi init.
        name = basic.get("name")
        if not _is_string(name) or not name.strip():
            raise ValueError(
                f"basic.name must be a non-empty string (it names the solver, the "
                f"PVD collection and the output files), got {type(name).__name__} "
                f"({name!r})"
            )
        # `name` lands in file paths (PVDWriter, snapshot basenames), so a separator
        # or ".." lets a config write outside the output directory. Reject rather
        # than sanitize: a silent rename would make artifact names disagree.
        if os.sep in name or "/" in name or "\\" in name or ".." in name:
            raise ValueError(
                f"basic.name {name!r} must not contain path separators or '..' "
                "(it is used to build output file names)."
            )

        if dim == 2:
            if axisym:
                from ..LBM_ax import LBM2DAxialSolver as lbm
                logger.info("Axisymmetric LBM solver selected")
            else:
                from ..LBM2D import LBM2DSolver as lbm
        elif dim == 3:
            if axisym:
                logger.error("Axisymmetric mode not supported for 3D. Set dim=2 or remove axisym=true.")
                raise ValueError(
                    "basic.dimension: 3 with basic.axisym: true is not supported — "
                    "the axisymmetric solver is 2D only (set dimension: 2 or drop "
                    "axisym)"
                )
            from ..LBM3D import LBM3DSolver as lbm
        else:
            logger.error(
                "The dimension value in the configuration file is invalid. Please set it to 2 or 3 depending on your case."
            )
            raise ValueError(
                f"basic.dimension must be 2 or 3, got {dim!r}"
            )

        ARCH = basic.get("arch", "cpu")
        # Optional global precision: "f64" (radiation source terms lose 80-90%
        # accuracy at f32) or "f32" (default); unknown values are rejected by
        # ``util.flag.normalize_precision``.
        precision = normalize_precision(basic.get("precision", "f32"))
        default_fp = ti.f64 if precision == "f64" else ti.f32
        # Taichi offline kernel cache (default ON, TI_OFFLINE_CACHE=0 disables):
        # kernels persist to ~/.cache/taichi (LBM3D first compile 300-900 s).
        offline_cache = os.environ.get("TI_OFFLINE_CACHE", "1") != "0"
        # Advanced optimization passes (default ON, TI_ADV_OPT=0): turning them off
        # trades compile time/peak memory for identical semantics.
        adv_opt = os.environ.get("TI_ADV_OPT", "1") != "0"
        # CPU thread cap (TI_CPU_MAX_NUM_THREADS, default 0 = None) so legs share a machine.
        _cpu_threads = int(os.environ.get("TI_CPU_MAX_NUM_THREADS", "0")) or None
        _ti_cpu_kwargs = (
            {"cpu_max_num_threads": _cpu_threads}
            if _cpu_threads is not None
            else {}
        )
        ti.reset()
        try:
            if ARCH == "gpu":
                ti.init(arch=ti.gpu, default_fp=default_fp, offline_cache=offline_cache,
                        advanced_optimization=adv_opt,
                        **_ti_cpu_kwargs)
                # 无独显机器上 ti.gpu 会静默解析到 Vulkan 核显（如 Intel UHD），
                # 小网格上核显几乎必慢于多核 CPU。只警告不改行为。
                if _resolved_arch() == ti.vulkan:
                    logger.warning(
                        "arch: gpu resolved to Vulkan — likely an integrated GPU. "
                        "On small grids CPU is usually faster; consider 'arch: cpu'."
                    )
            elif ARCH == "cpu":
                ti.init(arch=ti.cpu, default_fp=default_fp, offline_cache=offline_cache,
                        advanced_optimization=adv_opt,
                        **_ti_cpu_kwargs)
            elif ARCH == "vulkan":
                ti.init(arch=ti.vulkan, default_fp=default_fp, offline_cache=offline_cache,
                        advanced_optimization=adv_opt,
                        **_ti_cpu_kwargs)
            elif ARCH == "cuda":
                ti.init(arch=ti.cuda, default_fp=default_fp, offline_cache=offline_cache,
                        advanced_optimization=adv_opt,
                        **_ti_cpu_kwargs)
            else:
                ti.init(arch=ti.cpu, default_fp=default_fp, offline_cache=offline_cache,
                        advanced_optimization=adv_opt,
                        **_ti_cpu_kwargs)
                logger.warning(f"ARCH {ARCH} not valid. Use cpu by default.")
                ARCH = "cpu"
        except Exception:
            ti.init(arch=ti.cpu, default_fp=default_fp, offline_cache=offline_cache,
                    advanced_optimization=adv_opt,
                        **_ti_cpu_kwargs)
            logger.warning(f"ARCH {ARCH} not valid. Use cpu by default.")
            ARCH = "cpu"

        streaming_str = basic.get("streaming", "").lower()
        # Unified pattern names: ab (dual-buffer), aa (single-array alternating), slbm.
        if streaming_str in ("ab", "ab-pattern", ""):
            streaming_model = STREAMING_MODEL.AB
        elif streaming_str in ("aa", "aa-pattern"):
            streaming_model = STREAMING_MODEL.AA
        elif streaming_str in ("slbm", "simplified"):
            streaming_model = STREAMING_MODEL.SLBM
        else:
            # A typo must not fall back to a MACHINE-DEPENDENT model (aa on cuda).
            raise ValueError(
                f"basic.streaming={streaming_str!r} unrecognized "
                "(expected ab | aa | slbm)"
            )
        collision_str = basic.get("collision", "bgk").lower()
        if collision_str == "mrt":
            collision_model = COLLISION_MODEL.MRT
        elif collision_str in ("bgk", ""):
            collision_model = COLLISION_MODEL.BGK
        else:
            raise ValueError(
                f"basic.collision={collision_str!r} unrecognized "
                "(expected bgk | mrt)"
            )
        return dim, ARCH, name, basic, lbm, streaming_model, collision_model


def load_space_config(config, logger):
    """Load space control: geometry, dx (validated so bad input names the key)."""
    geometry = require_path(config, "spaceControl.geometry")
    if _is_string(geometry) or not isinstance(geometry, (list, tuple, ruamel.yaml.comments.CommentedSeq)):
        raise ValueError(
            "spaceControl.geometry must be a list of physical extents, got "
            f"{type(geometry).__name__} ({geometry!r})"
        )
    if len(geometry) < 2:
        raise ValueError(
            f"spaceControl.geometry needs at least [Lx, Ly] (2 entries), got "
            f"{len(geometry)}: {list(geometry)!r}"
        )
    extents = []
    for idx, raw in enumerate(geometry):
        where = f"spaceControl.geometry[{idx}]"
        val = require_number(where, raw)
        if val <= 0.0:
            raise ValueError(
                f"{where} must be a positive finite length, got {val!r} "
                "(a non-positive extent yields a zero or negative grid)."
            )
        extents.append(val)
    x, y = extents[0], extents[1]
    z = extents[2] if len(extents) > 2 else 1
    dx = require_number(
        "spaceControl.DX", require_path(config, "spaceControl.DX"), positive=True
    )
    return x, y, z, dx


def load_time_config(config, logger):
    """Load time control: dt (a divisor throughout, so it must be positive)."""
    dt = require_number(
        "timeControl.DT", require_path(config, "timeControl.DT"), positive=True
    )
    return dt


def load_module_config(config, logger):
    """Load module flags: temperature, porous_media, chemistry, radiation."""
    module = require_path(config, "module")
    isThermal = module.get("temperature")
    isPoro = module.get("porous_media")
    isChemical = module.get("chemistry")
    isRadiation = module.get("radiation")
    return isThermal, isPoro, isChemical, isRadiation


def initialize_lbm_solver(
    lbm, x, y, z, dx, dt, name, isThermal, isChemical, isPoro, isRadiation,
    streaming_model, collision_model, logger
) -> SolverInterface:
    """Initialize the LBM solver with its source-term and collision models.

    Returns an instance of the cross-format ``SolverInterface`` protocol.
    Axisym has exactly one flow format (strict transformed Guo 2009), so nothing
    here branches on a format name.

    Note (axisym): ``LBM2DAxialSolver(Lx, Ly, nz, ...)`` takes the axial CELL
    count, not a length, so ``nz = round(Ly/dx)`` is derived here.
    """
    if getattr(lbm, "__name__", "") in ("LBM2DAxialSolver", "AxialLBM"):
        # LBM_ax's third positional arg is the axial CELL COUNT, not a length.
        nz = max(1, int(round(y / dx)))
        logger.info(f"Axisymmetric grid: nr={int(x / dx) + 1}, nz={nz}")
    else:
        nz = z
    lb = lbm(
        x, y, nz, dx, dt, name, isThermal, isChemical, isPoro, isRadiation,
        streaming_model=streaming_model, collision_model=collision_model,
    )
    logger.info("LBM created")
    logger.info(f"Streaming model: {lb.streaming_model.name}")
    logger.info(f"Collision model: {collision_model.name}")

    if hasattr(lb, "strict_flow"):
        logger.info("Flow format: strict axisymmetric (transformed Guo 2009)")

    lb.force_term_model = ForceModel.GUO
    return lb


def apply_aa_wall_closure(lb, basic, logger) -> None:
    """Route ``basic.aaWallClosure`` to the solver's AA wall-closure selector.

    ``"nee"`` (default) = all-direction NEE wall reconstruction plus the AA
    corner equilibrium; ``"nebb"`` = no-slip walls use the NEBB bounce-back
    closure and the corner equilibrium is skipped (stable at high omega; see
    docs/dev/boundary-condition-system.md §4.3).  The setter owns every semantic
    check (enum, AA streaming, stationary walls, before the first step), so this
    helper only routes the value and refuses a solver without the selector.
    """
    value = basic.get("aaWallClosure")
    if value is None:
        return
    text = str(value).strip().lower()
    setter = getattr(lb, "set_aa_wall_closure", None)
    if not callable(setter):
        raise ValueError(
            f"basic.aaWallClosure={value!r} is only wired for the 3D AA wall "
            f"closure: {type(lb).__name__} has no set_aa_wall_closure(); remove "
            "the key from the config"
        )
    setter(text)
    logger.info(f"AA wall closure: {text}")


def yaml_units(cfg) -> str:
    """Declared unit system of a yaml config's flow-driver keys.

    Material properties were always SI, but the flow-driver keys
    (`boundaryCondition.*.flow.velocity`, `initialCondition.flow.velocity`,
    `flowProperties.bodyForce`, `uconv`) are LATTICE values unless `basic.units:
    si` declares them physical (velocity m/s, bodyForce m/s^2), in which case the
    loaders convert with the file's own DX/DT. Absent or `lattice` keeps the
    historical verbatim semantics; anything else raises.
    """
    basic = cfg.get("basic") or {}
    units = basic.get("units", "lattice")
    if units not in ("lattice", "si"):
        raise ValueError(
            f"basic.units={units!r} is not a valid unit system; use 'si' "
            "(flow-driver keys in physical units: velocity m/s, bodyForce "
            "m/s^2) or 'lattice' (legacy: keys are lattice-unit values, "
            "pre- configs)"
        )
    return units


def si_velocity_to_lattice(v, dx, dt):
    """SI velocity [m/s] -> lattice velocity [dx/step]: u_lu = u_si * dt/dx."""
    return [float(c) * dt / dx for c in v]


def si_accel_to_lattice(a, dx, dt):
    """SI acceleration [m/s^2] -> lattice [dx/step^2]: a_lu = a_si * dt^2/dx."""
    return float(a) * dt * dt / dx


def is_axial_solver(lb) -> bool:
    """LBM_ax detection by capability, not class name: ``strict_flow`` survives
    class renames that would silently turn an isinstance check into "not axial"."""
    return hasattr(lb, "strict_flow")


def is_slbm_streaming(lb) -> bool:
    """Whether the solver is on the semi-Lagrangian streaming path."""
    return getattr(lb, "streaming_model", None) == STREAMING_MODEL.SLBM


_AX_INERT_EOS_ADVISED = set()

# Legacy yaml spellings of `compressible` (renamed from `ideal_gas`): same enum
# member, warned once per process so an old config is loud, not re-spelled.
_LEGACY_COMPRESSIBLE_SPELLINGS = (
    "ideal_gas",
    "idealgas",
    "weakly_compressible",
    "weaklycompressible",
)
_LEGACY_EOS_ADVISED = set()


def eos_effectivity_note(lb, eos_str: str):
    """Advisory text when ``flowProperties.eos`` selects nothing, else None.

    The declaration is a real compile-time switch in 2D/3D and in the ax SLBM
    kernels, but the ax strict/plain population paths never read it:
    ``set_EOS(INCOMPRESSIBLE)`` vs ``COMPRESSIBLE`` on the same 400-step porous ax
    fixture is bit-identical. A key that is written and does nothing gets named
    once per process rather than dropped (the silent-degradation family).
    """
    if not is_axial_solver(lb) or is_slbm_streaming(lb):
        return None
    return (
        f"flowProperties.eos: '{eos_str}' is not a switch on this path -- "
        f"{type(lb).__name__} runs the strict/plain population format, whose "
        "kernels never read eos (only the ax SLBM path does; setting it is "
        "measured to be bit-identical). The flow carries the weakly-compressible "
        "lattice pressure p = cs^2 * rho_lattice, and the physical gas density "
        "comes from flowProperties.gasState where declared. Arm 'streaming: "
        "slbm' to make eos live, or treat this key as documentation."
    )


def body_force_full_weight_is_live(lb) -> bool:
    """Whether ``flowProperties.bodyForceFullWeight`` reaches any kernel.

    Only the ax SLBM collision and ``common/_ibm.py`` read ``_force_full_weight``;
    the strict/plain formats derive the Guo half-shift inside their own source
    terms, so on them the key would be accepted, logged, and inert.
    """
    if not is_axial_solver(lb):
        # 2D/3D take the full weight through `guo_shift` already; the loader
        # refuses the key for them further up, before this predicate is used.
        return False
    return is_slbm_streaming(lb)


def load_flow_properties(config, lb, logger):
    """Load fluid properties: viscosity, EOS, body force."""
    flowProperties = require_path(config, "flowProperties")
    viscosity = require_path(config, "flowProperties.viscosity")
    # Accept the documented scalar shorthand: viscosity: 0.01.
    if isinstance(viscosity, (int, float)) and not isinstance(viscosity, bool):
        viscosity = {"type": "constant", "value": viscosity}
    if not isinstance(viscosity, dict):
        raise ValueError("flowProperties.viscosity must be a number or mapping")
    viscosityType = str(viscosity.get("type", "constant")).lower()
    if viscosityType == "constant":
        nu = viscosity.get("value")
        if nu is None:
            raise ValueError("flowProperties.viscosity.value missing for type=constant")
        lb.set_viscosity(nu)
    elif viscosityType == "sutherland":
        As = viscosity.get("As")
        Ts = viscosity.get("Ts")
        if As is None or Ts is None:
            raise ValueError("flowProperties.viscosity.As and Ts are required for type=sutherland")
        # basis: 'kinematic' (default, historical ax convention: As read straight
        # into nu) or 'dynamic' (OpenFOAM sutherlandTransport: As is mu [Pa s]).
        basis = str(viscosity.get("basis", "kinematic")).lower()
        if basis not in ("kinematic", "dynamic"):
            raise ValueError(
                f"Unknown flowProperties.viscosity.basis: {viscosity.get('basis')!r}; "
                "use kinematic | dynamic")
        lb.set_viscosity_sutherland(As, Ts, dynamic=(basis == "dynamic"))
    elif viscosityType == "mixture":
        # Only arms the model; its per-species gate runs at the end of
        # `load_chemical_properties` (`validate_viscosity_mixture`).
        lb.set_viscosity_mixture()
    else:
        raise ValueError(f"Unknown flowProperties.viscosity.type: {viscosity.get('type')!r}")
    eos_str = flowProperties.get("eos", "compressible")
    eos_lower = eos_str.lower()
    # Exact enumeration (the old startswith() accepted "idealfoo"). The pair is
    # `compressible | incompressible`; the legacy `ideal_gas`-family spellings stay
    # accepted so gitignored configs keep loading, and are named once per process.
    if eos_lower in ("compressible", "compress"):
        eos_flag = FLUID_STATE_EQUATION.COMPRESSIBLE
    elif eos_lower in _LEGACY_COMPRESSIBLE_SPELLINGS:
        eos_flag = FLUID_STATE_EQUATION.COMPRESSIBLE
        if eos_lower not in _LEGACY_EOS_ADVISED:
            _LEGACY_EOS_ADVISED.add(eos_lower)
            logger.warning(
                "flowProperties.eos: '%s' is a legacy spelling of 'compressible' "
                "(same flag: rho-carrying equilibrium + dynamic viscosity); "
                "write 'eos: compressible'.",
                eos_str,
            )
    elif eos_lower == "incompressible":
        eos_flag = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    elif eos_lower in ("vanderwaals", "van_der_waals", "vdw"):
        eos_flag = FLUID_STATE_EQUATION.VANDERWAALS
    else:
        raise ValueError(
            f"Unknown EOS '{eos_str}': use compressible | incompressible | "
            "vanderwaals (legacy alias: ideal_gas / weakly_compressible)"
        )
    lb.eos = eos_flag
    if "eos" in flowProperties:
        # A declared-but-inert key gets named once per process (eos_effectivity_note).
        note = eos_effectivity_note(lb, eos_str)
        if note is not None:
            once_key = (type(lb).__name__, eos_lower)
            if once_key not in _AX_INERT_EOS_ADVISED:
                _AX_INERT_EOS_ADVISED.add(once_key)
                logger.warning("Inert EOS declaration: %s", note)
    if eos_flag == FLUID_STATE_EQUATION.VANDERWAALS:
        # a/b in lattice units (flowProperties.vdw); required — vdW with a=b=0 is ideal gas.
        vdw = flowProperties.get("vdw")
        if vdw is None:
            raise ValueError("eos 'vanderwaals' requires flowProperties.vdw: {a, b} (lattice units)")
        if not hasattr(lb, "set_vdw_parameters"):
            # Only 2D has the vdW closure (`LBM2D/_flow.py::eos_force`): 3D carries no
            # `eos_force` at all and ax has no vdW branch, so refuse here instead of an
            # AttributeError one layer deep (and instead of silently running the vdW
            # flag through the density-scaled ideal equilibrium with no force term).
            raise ValueError(
                f"eos 'vanderwaals' is not implemented on {type(lb).__name__} "
                "(2D only: 3D has no eos_force, ax has no vdW closure)"
            )
        lb.set_vdw_parameters(float(vdw["a"]), float(vdw["b"]))
        logger.info(f"EOS: vanderwaals a={vdw['a']} b={vdw['b']} (LU)")
    else:
        logger.info(f"EOS: {eos_str}")

    body_force = flowProperties.get("bodyForce")
    if body_force is not None:
        fx = float(body_force.get("x", 0.0))
        fy = float(body_force.get("y", 0.0))
        fz = float(body_force.get("z", 0.0))
        units = yaml_units(config)
        if units == "si":
            fx = si_accel_to_lattice(fx, lb.dx, lb.dt)
            fy = si_accel_to_lattice(fy, lb.dx, lb.dt)
            fz = si_accel_to_lattice(fz, lb.dx, lb.dt)
            logger.info(
                "bodyForce declared in SI (basic.units: si): "
                f"a_lu = a_si*dt^2/dx with dx={lb.dx:g}, dt={lb.dt:g}"
            )
        lb.ext_f[None] = ti.Vector([fx, fy, fz])
        logger.info(f"Body force: [{fx:.3e}, {fy:.3e}, {fz:.3e}] (LU)")
    full_weight = flowProperties.get("bodyForceFullWeight")
    if full_weight is not None:
        # Axisym-only: the unshifted-velocity Guo injection weight of the SLBM path.
        if not hasattr(lb, "set_force_full_weight"):
            raise ValueError(
                "flowProperties.bodyForceFullWeight is an LBM_ax knob (the Guo "
                "injection weight of the unshifted SLBM force path); the "
                "2D/3D solvers take the full weight already"
            )
        if not body_force_full_weight_is_live(lb):
            raise ValueError(
                "flowProperties.bodyForceFullWeight has no writer on this path: "
                f"{type(lb).__name__} is streaming="
                f"{getattr(lb, 'streaming_model', None)}, and the strict/plain "
                "formats derive the Guo half-shift inside their own source "
                "terms. The flag is read only by the ax SLBM collision (the "
                "legacy volumetric path it was written for was deleted on "
                "). Arm 'streaming: slbm' to give this key an effect, "
                "or drop it."
            )
        lb.set_force_full_weight(bool(full_weight))
        logger.info(
            "Body force injection weight: "
            + ("1.0 (full)" if full_weight else "(1 - omega/2) trapezoidal")
        )
    thermal_p = flowProperties.get("thermalPressure")
    if thermal_p is not None and hasattr(lb, "strict_flow"):
        # RETIRED on LBM_ax (user ruling), still RECOGNIZED so the failure names the
        # key. ax has NO temperature->pressure->flow carrier, so the refusal is
        # "retired", not "redundant"; 2D/3D keep the key (format-scoped).
        raise ValueError(
            "flowProperties.thermalPressure was retired on LBM_ax. ax has no "
            "temperature->pressure->flow carrier: the key and the TDW variable-sound-speed "
            "book that replaced it are both gone from the solver. Remove the key. 2D/3D keep "
            "thermalPressure (the retirement is format-scoped). "
            "Record: docs/TDW_retired.md."
        )
    if thermal_p is not None:
        # 2D/3D only: momentum gets the ideal-gas pressure p = rho*cs^2*theta,
        # theta = T_fluid/TRef. TRef [K] is REQUIRED (theta = 1 there).
        if not getattr(lb, "temperature", False):
            raise ValueError(
                "flowProperties.thermalPressure couples the FLUID temperature "
                "into the momentum equation (p = rho*cs^2*T/TRef); "
                "module.temperature is off, so there is no TF field to "
                "couple from — enable temperature or remove the key."
            )
        if not isinstance(thermal_p, dict):
            raise ValueError(
                f"flowProperties.thermalPressure must be a mapping with TRef, "
                f"got {thermal_p!r}"
            )
        t_ref = thermal_p.get("TRef")
        if t_ref is None:
            raise ValueError(
                "flowProperties.thermalPressure.TRef is required (the "
                "reference temperature with theta = 1; omitting it would "
                "silently pick a calibration)"
            )
        t_ref = float(t_ref)
        if not t_ref > 0.0:
            raise ValueError(
                f"flowProperties.thermalPressure.TRef must be > 0, got {t_ref}"
            )
        lb._thermal_T_ref[None] = t_ref
        logger.info(
            f"Thermal pressure coupling: p = rho*cs^2*T/TRef with TRef={t_ref:g} K "
            "(T gradients now drive the flow; uniform T stays exact-zero)"
        )
    vs = flowProperties.get("variableSoundSpeed")
    if vs is not None:
        # RETIRED by user ruling and DELETED: no module carries a temperature-
        # dependent D2Q9 weight book any more. Still RECOGNIZED so the failure names
        # the key instead of surfacing as a generic unknown-key error.
        raise ValueError(
            "flowProperties.variableSoundSpeed was retired and deleted from the solver (by "
            "user ruling): the ax temperature-dependent sound-speed (TDW) book was removed. "
            "Remove the key -- it has NO legal value on any format. ax keeps two "
            "temperature->flow carriers: flowProperties.gasState (the mass source is converted "
            "with the derived rho_g(T)) and the pyro volume-source projection. "
            "Record: docs/TDW_retired.md."
        )
    _load_eq_split(flowProperties, lb, logger)
    # ── 定向开口 z 面的标量闭合：三个键全部退役（2026-11-15 折入标准路径）──
    # 判据现在是逐标量的 BC 类型（流向开口面 + 该标量 zeroGradient），不再有全局
    # 标志。三个键在树里的取值分布就是理由：openZScalarBC 在 279 个配置里
    # 全部 true、0 个 false；SecondOrder 只有 1 个 true；IncomingOnly 6 个 true
    # 且是物种专用的竞争闭合（TF 从来没有对应分支）。
    for _retired_key, _retired_why in (
        ("openZScalarBC",
         "the transparent missing-population closure is now the standard path at "
         "a directed-open z face, gated per-scalar on the BC type (zeroGradient). "
         "false was not a model: it left the population arriving from outside "
         "with no writer, so the face column recovered its macro from a "
         "permanently depleted inventory (h300 leg: 350 K at the outlet against "
         "688 K in the field)"),
        ("openZScalarSecondOrder",
         "the rebuild always uses the full D2Q5 equilibrium factor; the "
         "first-order form left an O(Ma^2) per-step source on the boundary cells "
         "(measured face deficit -8.55 -> -2.73 K at 15 s)"),
        ("scalarOutflowIncomingOnly",
         "it was a species-only forerunner of the same closure (phi from the "
         "neighbour column instead of the boundary cell's own state); TF never "
         "had that branch, so one face ran two closures. The transparent closure "
         "has the stricter resting limit (I/I0 = 1.0000 vs 1.003485)"),
    ):
        if _retired_key in flowProperties:
            raise ValueError(
                f"flowProperties.{_retired_key} was retired (2026-11-15): "
                f"{_retired_why}. Delete the key -- the behaviour it selected is "
                "now unconditional, so the declaration can only be stale. "
                "Record: docs/devlog/."
            )

    if "solidInterfaceBC" in flowProperties:
        raise ValueError(
            "flowProperties.solidInterfaceBC was retired (2026-11-15): the two "
            "structural arms are now the ONLY behaviour and have no switch -- "
            "gas-phase scalars (TF + all species) never cross a gas<->solid>=1 "
            "face, and the interface carries q = h*A*(Tg-Ts)*dt booked on both "
            "sides. Delete the block; if you were selecting `solidTemperature: "
            "wallBC`, write `flowProperties.solidInteriorTemperature: wallBC` "
            "instead (the only surviving choice), and `flux: <h>` becomes "
            "`flowProperties.solidInterfaceH: <h>`. Record: docs/devlog/."
        )
    sit = flowProperties.get("solidInteriorTemperature")
    if sit is not None:
        if not hasattr(lb, "set_solid_interior_temperature"):
            raise ValueError(
                "flowProperties.solidInteriorTemperature is an LBM_ax knob (the "
                "temperature of the interior solid>=1 geometry); 2D/3D have no "
                "such interior-solid patch")
        lb.set_solid_interior_temperature(str(sit))
        logger.info(
            "Interior solid>=1 temperature: "
            + ("r=R wall BC (furnace, ramped)"
               if bool(getattr(lb, "_solid_gas_ts_from_wall", False))
               else "solver (conduction+radiation+interface flux)"))
    sih = flowProperties.get("solidInterfaceH")
    if sih is not None:
        if not hasattr(lb, "set_solid_interface_h"):
            raise ValueError(
                "flowProperties.solidInterfaceH is an LBM_ax knob (the gas/solid "
                "interface heat transfer coefficient h); 2D/3D have no such "
                "interface")
        h = float(sih)
        if h > 0.0:
            lb.set_solid_interface_h(h)
            logger.info(f"Solid/gas interface h = {h:.4g} W/(m2 K) (override)")
        elif h == 0.0:
            raise ValueError(
                "flowProperties.solidInterfaceH = 0 is not 'auto' (auto is the "
                "default when the key is absent). A zero h makes the interface an "
                "adiabatic wall -- that is a physics change, not a tolerance; "
                "remove the key instead.")
        else:
            lb.set_solid_interface_h(h)
            logger.info("Solid/gas interface h = auto (2*k_g/dx)")
    eq_sup = flowProperties.get("porousEquilibriumSuperficial")
    if eq_sup is not None:
        if not hasattr(lb, "set_porous_eq_superficial"):
            raise ValueError(
                "flowProperties.porousEquilibriumSuperficial is an LBM_ax knob "
                "(the porous equilibrium 1/eps convention); 2D/3D have no such "
                "switch"
            )
        lb.set_porous_eq_superficial(bool(eq_sup))
        logger.info(
            "Porous equilibrium: "
            + ("superficial velocity (no 1/eps amplification)" if eq_sup
               else "historical 1/eps-amplified (archived parity)")
        )
    # Which eps book the porous momentum equation is written in:
    #   current (default, archived) = body drive AND both drag coefficients carry
    #     eps: a *= eps, beta = eps*nu*dc, gamma = eps*fc;
    #   seepage = none of the three does. Independent of porousEquilibriumSuperficial
    # (that one is the 1/eps of the equilibrium's quadratic term). Compile-time.
    # Gate: tests/axisym/test_ax_porous_momentum_book.py.
    poro_book = flowProperties.get("porousMomentumBook")
    if poro_book is not None:
        if not hasattr(lb, "coefDarcy"):
            raise ValueError(
                "flowProperties.porousMomentumBook is an LBM_ax knob (the eps "
                "book of the porous momentum equation: a *= eps, beta = "
                "eps*nu*dc, gamma = eps*fc); 2D/3D have no such switch"
            )
        if poro_book not in ("current", "seepage"):
            raise ValueError(
                "Unknown flowProperties.porousMomentumBook: "
                f"{poro_book!r}; use current (the body drive and both drag "
                "coefficients carry eps -- archived default) | seepage (none of "
                "the three does)"
            )
        lb._porous_momentum_seepage = poro_book == "seepage"
        logger.info(
            "Porous momentum book: "
            + ("seepage (no eps on a/beta/gamma)"
               if poro_book == "seepage"
               else "current (eps on a/beta/gamma -- archived parity)")
        )
    # `flowProperties.scalarOutflowIncomingOnly` 的应用块在 2026-11-15 随开关一起删除：
    # 本函数开头的退役键循环已经会拒绝它（同一条理由），这里曾经既做 2D/3D 的
    # 「只属于 ax」报错、又写 `_scalar_outflow_cfg_src` 做 flowProperties/basic 的
    # 双写一致性检查 —— 键没了，两件事都无处可落。
    _load_gas_state(config, lb, logger)
    # The pressure arm's momentum carrier is derived from the gas state, never
    # defaulted to 1.0; eqSplit loads first, so it only marks the value pending.
    _derive_pressure_carrier(lb, logger)
    # viscosity.basis 'dynamic' divides mu by rho_g = P0/(R T), so it is only
    # meaningful once the gas state is known, which loads after the viscosity block.
    if getattr(lb, "_p_visc_basis_dynamic", False) and not (
        getattr(lb, "_gas_p0", 0.0) > 0.0 and getattr(lb, "_gas_R", 0.0) > 0.0
    ):
        raise ValueError(
            "flowProperties.viscosity.basis: 'dynamic' needs "
            "flowProperties.gasState (P0 and R) to convert mu(T) [Pa s] into "
            "nu(T) = mu/rho_g [m^2/s].  Without the gas state the Sutherland As "
            "is a KINEMATIC value and nu comes out rho_g times too small "
            "(2.16x at 736 K, 2.58x at 879 K).  Add flowProperties.gasState, or "
            "leave the basis at 'kinematic' (the default)."
        )

    diff_basis = flowProperties.get("fluidDiffusivityDensityBasis")
    if diff_basis is not None:
        if not hasattr(lb, "set_fluid_diff_density_basis"):
            raise ValueError(
                "flowProperties.fluidDiffusivityDensityBasis is an LBM_ax knob "
                "(the C2 density basis of the DERIVED fluid diffusivity); 2D/3D "
                "have no gas state and no such switch"
            )
        lb.set_fluid_diff_density_basis(str(diff_basis))
        logger.info(
            f"Fluid diffusivity density basis: {diff_basis}"
            + ("  (C2: alpha = k/(cp*rho_phys), adds the ideal-gas factor)"
               if diff_basis == "physical"
               else "  (archived parity: alpha = k/(cp*rho_lattice))")
        )


def _load_eq_split(flow, lb, logger) -> None:
    """``flowProperties.eqSplit`` / ``eqRefDensity`` -- the carrier split.

    Legal values (ax strict AB only; anything else refuses, R16): ``density``
    (DEFAULT, every archived leg) -- ``rho`` carries both mass and pressure
    (``p = cs^2 rho``) and the key writes nothing, so the arm stays
    bit-identical; ``pressure`` -- the m/n split of Lei & Luo (2021) eq. 21,
    where the zeroth moment carries ``Theta = p/cs^2`` at free amplitude and
    the first carries ``rho0*u`` with the CONSTANT ``eqRefDensity``. The
    pressure arm exists because the OF-measured pore delta-p of 47-139 Pa over
    13 cells would need ``rho ~ 2.7e4`` on the density arm and NaN.

    ``eqRefDensity`` is a momentum carrier, NOT a mass: every momentum-reading
    site must go through ``_mom_rho``/``_mom_divisor``, else it injects
    ``rho*a`` into a ``rho0*u`` book.
    """
    if "eqSplit" not in flow and "eqRefDensity" not in flow:
        return
    if not hasattr(lb, "_p_eq_split_pressure"):
        raise ValueError(
            "flowProperties.eqSplit is an LBM_ax knob (the m/n carrier split of the "
            "axisymmetric strict format). 2D/3D have one carrier per field and no such "
            "choice -- delete the key."
        )
    arm_raw = flow.get("eqSplit", "density")
    if not isinstance(arm_raw, str):
        raise ValueError(
            "flowProperties.eqSplit must be a string ('density' or 'pressure'), got "
            f"{type(arm_raw).__name__} ({arm_raw!r})"
        )
    arm = arm_raw.strip().lower()
    if arm not in ("density", "pressure"):
        raise ValueError(
            f"flowProperties.eqSplit = {arm_raw!r} is not a legal value. The two "
            "implemented arms are 'density' (default: rho carries the mass AND the "
            "pressure, p = cs^2 rho) and 'pressure' (rho carries Theta = p/cs^2 and the "
            "momentum carrier is the constant flowProperties.eqRefDensity)."
        )
    rho0_raw = flow.get("eqRefDensity")
    if arm == "density":
        if rho0_raw is not None:
            raise ValueError(
                "flowProperties.eqRefDensity was given without flowProperties.eqSplit: "
                "pressure. On the density arm the momentum carrier IS the local rho, so "
                "there is no reference density to set and the value would be silently "
                "ignored (R16). Add 'eqSplit: pressure' or delete the key."
            )
        logger.info(
            "Carrier split: density (rho carries mass AND pressure, p = cs^2 rho)"
        )
        return
    # The carrier is NOT defaulted: absent, it is DERIVED from the declared gas
    # state, because the pressure arm's zeroth moment is the LATTICE pressure
    # Theta = p/cs^2 and at (P0, T_ref) that value IS the carrier:
    #   n = Theta_abs = R T_ref/(cs^2 u_ref^2), with u_ref = dx/dt (P0 cancels).
    rho0 = None if rho0_raw is None else float(rho0_raw)
    if rho0 is not None and (not (rho0 > 0.0) or rho0 > 1e12 or rho0 != rho0):
        raise ValueError(
            "flowProperties.eqRefDensity must be a finite positive number (it is the "
            f"PRESSURE-arm momentum carrier), got {rho0_raw!r}"
        )
    collision = getattr(lb, "collision_model", None)
    if collision is not None and collision != COLLISION_MODEL.BGK:
        raise ValueError(
            "flowProperties.eqSplit: pressure is implemented for basic.collision: bgk "
            "only. The MRT path applies its force source in MOMENT space with a closed "
            "form built on the LOCAL rho (``_mrt_source_moments``), so it would repeat "
            "the  carrier mismatch. Use bgk."
        )
    streaming = getattr(lb, "streaming_model", None)
    if streaming is not None and streaming != STREAMING_MODEL.AB:
        raise ValueError(
            "flowProperties.eqSplit: pressure is implemented for basic.streaming: ab "
            "only: the AA path's macro recovery was never audited against the split "
            "carrier (its corpus is empty). Use ab."
        )
    if getattr(lb, "_pyro_projection", False):
        raise ValueError(
            "flowProperties.eqSplit: pressure cannot be combined with the pyrolysis "
            "volume projection (basic.pyroVolumeProjection): that projection is a global "
            "elliptic (Jacobi/Poisson) solve and the user ruling for the pressure arm "
            "forbids global solves; the split arm carries the mass source in the "
            "zeroth-moment balance instead. Turn the projection off."
        )
    lb._p_eq_split_pressure = True
    lb._p_eq_rho0 = rho0
    if rho0 is None:
        logger.info(
            "Carrier split: PRESSURE arm -- zeroth moment = Theta = p/cs^2; momentum "
            "carrier eqRefDensity NOT given -> DERIVED from flowProperties.gasState "
            "after the gas state loads (n = R T_ref/(cs^2 u_ref^2), u_ref = dx/dt)"
        )
        return
    logger.info(
        "Carrier split: PRESSURE arm -- zeroth moment = Theta = p/cs^2, momentum "
        f"carrier = eqRefDensity = {rho0:g}. Physical readout: "
        "p = cs^2 * rho_phys(T) * u_ref^2 * Theta / rho0 (+ gauge); "
        "a rho_Bc of 1.0 on outlet_pressure is Theta_out = 1, i.e. a Dirichlet pressure."
    )


def _derive_pressure_carrier(lb, logger) -> None:
    """Resolve the pressure arm's momentum carrier ``n`` from the gas state.

    Runs after :func:`_load_gas_state`. ``n = Theta_abs(T_ref) =
    R T_ref/(cs^2 u_ref^2)`` with ``u_ref = dx/dt``. Never silently 1.0: with
    n = 1 the momentum book reads 1603 against a physical 6.3e-3 on the H1
    fixture and the run clamps.
    """
    if not getattr(lb, "_p_eq_split_pressure", False):
        return
    if getattr(lb, "_p_eq_rho0", None) is not None:
        return
    p0 = float(getattr(lb, "_gas_p0", 0.0) or 0.0)
    r_gas = float(getattr(lb, "_gas_R", 0.0) or 0.0)
    t_ref = float(getattr(lb, "_gas_T_ref", 0.0) or 0.0)
    if not (p0 > 0.0 and r_gas > 0.0 and t_ref > 0.0):
        raise ValueError(
            "flowProperties.eqSplit: pressure without flowProperties.eqRefDensity "
            "needs flowProperties.gasState (referencePressure, referenceTemperature) "
            "to derive the momentum carrier n = R T_ref/(cs^2 u_ref^2) = "
            "Theta_abs(T_ref); the pressure arm's zeroth moment is the lattice "
            "pressure Theta = p/cs^2 and a hard-coded n = 1.0 is the "
            "absolute-pressure-in-the-zeroth-moment book (R16).  Add gasState, or "
            "spell eqRefDensity out explicitly. See "
            " 8.19 19)."
        )
    dx = float(getattr(lb, "dx", 0.0) or 0.0)
    dt = float(getattr(lb, "dt", 0.0) or 0.0)
    if not (dx > 0.0 and dt > 0.0):
        raise ValueError(
            "flowProperties.eqSplit: pressure cannot derive eqRefDensity: the "
            f"solver has no lattice scale yet (dx = {dx!r}, dt = {dt!r}); the "
            "carrier is n = R T_ref/(cs^2 (dx/dt)^2)"
        )
    u_ref = dx / dt
    cs2 = 1.0 / 3.0
    n = r_gas * t_ref / (cs2 * u_ref * u_ref)
    if not (n > 0.0) or n != n or n == float("inf"):
        raise ValueError(
            "flowProperties.eqSplit: pressure derived a non-physical momentum "
            f"carrier n = R T_ref/(cs^2 u_ref^2) = {n!r} (R = {r_gas!r}, "
            f"T_ref = {t_ref!r}, u_ref = dx/dt = {u_ref!r}); check gasState"
        )
    lb._p_eq_rho0 = n
    logger.info(
        "Carrier split: PRESSURE arm -- eqRefDensity DERIVED from gasState: "
        "n = R*T_ref/(cs^2*u_ref^2) = %.6g (R = %.6g J/(kg K), T_ref = %.6g K, "
        "u_ref = dx/dt = %.6g m/s); Theta/n at the reference state = 1 by "
        "construction (gauge)",
        n,
        r_gas,
        t_ref,
        u_ref,
    )


#: `basic.*` keys whose book the pressure arm cannot honour.
#:
#: `chemistry` and `pyroMassSource` are deliberately NOT here: their mass books go
#: through the carrier-aware accounts (`AxialFlow._rho_phys`, `n`-scaled injection).
#: `pressureEvolution` is: its affine map has k/P0 ~ 6e-8, so on this arm it
#: publishes a pressure pinned at P0 -- a flat diagnostic, not a solver book.
_PRESSURE_ARM_MASS_CONSUMERS = (
    ("pressureEvolution", "publishes p = P0 + k(T)(rho-1) and rho_g = p/(R T)"),
)


def _refuse_pressure_arm_mass_consumers(lb, basic) -> None:
    """Refuse `basic.*` keys whose book the pressure carrier cannot honour (R16).

    Role:
        Gate the `flowProperties.eqSplit: pressure` arm against keys that read the
        lattice `rho` as a MASS density without a carrier-aware account.
    Callers:
        `load_axis_closures` (this module).
    """
    if not getattr(lb, "_p_eq_split_pressure", False):
        return
    present = [
        (key, what)
        for key, what in _PRESSURE_ARM_MASS_CONSUMERS
        if basic.get(key)
    ]
    if not present:
        return
    raise ValueError(
        "flowProperties.eqSplit: pressure cannot be combined with "
        + ", ".join("basic." + key for key, _ in present)
        + ": the pressure arm carries Theta = p/cs^2 in the zeroth moment and "
        "the constant carrier n = eqRefDensity in the momentum, so the lattice "
        "`rho` field is a PRESSURE, not a mass density, while "
        + "; ".join("basic." + key + " " + what for key, what in present)
        + ". That map's gain is k/P0 ~ 6e-8, so it would publish a pressure "
        "pinned at P0 and a rho_g identical to P0/(R T) -- a flat diagnostic "
        "that looks like a solved field. Read the pressure from Theta itself "
        "(p = cs^2 Theta p_ref) and the density from rho_g = P0/(R T), or drop "
        "the key; chemistry is already carrier-aware and "
        "stay allowed (the ax reaudit"
        "3.1 and 8.35)."
    )


def _load_gas_state(config, lb, logger) -> None:
    """Declare the physical gas state, so temperature can reach the flow field.

    Without it the lattice density is only a normalisation (``rho = 1``) and
    the ideal-gas volume response of the pyrolysis source has no anchor.
    ``referencePressure`` [Pa] is required (no default: picking one would
    reintroduce the free parameter this replaces); ``specificGasConstant``
    [J/(kg K)] defaults to the declared inert species' ``R_u/M``;
    ``referenceTemperature`` [K] is a DECLARATION only -- the affine map's
    slope follows the LOCAL temperature (``k(T) = rho_ref(T) u_ref^2/3``).
    Configs without the key keep the identity accessor, bit-identical.
    Capability-gated keys (``sourceDensity: fixed|reference``, ``sourceTRef``,
    ``speciesSourceBook``) raise by name when the solver has no consumer; no
    silent fallback to local/legacy is kept.
    """
    flow = config.get("flowProperties") or {}
    gas = flow.get("gasState")
    if gas is None:
        return
    if not isinstance(gas, dict):
        raise ValueError(
            "flowProperties.gasState must be a mapping with "
            "referencePressure (Pa), got " f"{type(gas).__name__}"
        )
    # R16: name an unknown sub-key instead of ignoring it — `referenceTemp` (a
    # plausible typo) would arm the plain density map with an undefined slope.
    legal = ("referencePressure", "specificGasConstant", "referenceTemperature",
             "sourceDensity", "sourceTRef", "speciesSourceBook")
    unknown = sorted(set(gas) - set(legal))
    if unknown:
        raise ValueError(
            "flowProperties.gasState: unknown key(s) "
            f"{', '.join(map(repr, unknown))}. Legal keys: "
            f"{', '.join(legal)} -- referencePressure [Pa] (required), "
            "specificGasConstant [J/(kg K)] (default: R_u/M of the inert "
            "specie), referenceTemperature [K] (affine-map declaration; the "
            "pressure map follows the local T), sourceDensity "
            "[local|reference|fixed], sourceTRef [K] (only with "
            "sourceDensity: fixed), speciesSourceBook [flow] (explicit legacy "
            "is retired)."
        )
    p0 = gas.get("referencePressure")
    if p0 is None:
        raise ValueError(
            "flowProperties.gasState.referencePressure is required [Pa]: the "
            "gas density rho_phys = rho_lattice * P0/(R*T) has no anchor "
            "without it, and defaulting one would be the very fitted parameter "
            "this key replaces (retired basic.pyroMassSourceTCalib, )"
        )
    r_spec = gas.get("specificGasConstant")
    if r_spec is None:
        chem = config.get("chemicalProperties") or {}
        species = chem.get("species") or {}
        inert = chem.get("inertSpecie")
        if not inert:
            raise ValueError(
                "flowProperties.gasState needs the carrier gas: declare "
                "chemicalProperties.inertSpecie with a molemass, or pass "
                "gasState.specificGasConstant explicitly"
            )
        entry = species.get(inert) or {}
        molemass = entry.get("molemass")
        if not molemass:
            raise ValueError(
                f"flowProperties.gasState: inert species {inert!r} has no "
                "molemass, so R = R_u/M cannot be derived; pass "
                "gasState.specificGasConstant explicitly"
            )
        r_spec = R_UNIVERSAL / (float(molemass) * 1e-3)
    t_ref = gas.get("referenceTemperature")
    setter = getattr(lb, "set_gas_state", None)
    if setter is None:
        raise ValueError(
            f"flowProperties.gasState is not implemented on {type(lb).__name__} "
            "(needs a physical-density channel)"
        )
    setter(p0, r_spec, t_ref)
    arm = gas.get("sourceDensity", "local")
    if arm not in ("local", "reference", "fixed"):
        raise ValueError(
            "flowProperties.gasState.sourceDensity: legal values are 'local' "
            "(default: divide the pyrolysis mass source by the carrier's "
            "CURRENT density rho_lat*P0/(R*T), so a filled-up carrier throttles "
            "further injection), 'reference' (divide by P0/(R*T) only, no "
            "rho_lat factor), and 'fixed' (divide by the frozen P0/(R*T_ref)); "
            f"got {arm!r}"
        )
    supports_source_arms = (
        hasattr(lb, "_p_source_density_ref")
        and hasattr(lb, "_p_source_density_fixed")
    )
    if arm != "local" and not supports_source_arms:
        raise ValueError(
            f"flowProperties.gasState.sourceDensity: {arm!r} is not implemented "
            f"on {type(lb).__name__}. The fixed/reference source-density arms "
            "need a solver whose pyro_lattice_increment consumes "
            "_p_source_density_fixed/_p_source_density_ref (3D and ax). "
            "2D Cartesian only supports 'local'; omit the key or use "
            "'local' explicitly. No silent fallback."
        )
    if "sourceTRef" in gas and arm != "fixed":
        raise ValueError(
            "flowProperties.gasState.sourceTRef is only legal with "
            "flowProperties.gasState.sourceDensity: fixed; with 'local' or "
            "'reference' it has no consumer and would be silently ignored. "
            f"Got sourceDensity={arm!r}; drop sourceTRef or set sourceDensity: fixed."
        )
    lb._p_source_density_ref = (arm == "reference")
    lb._p_source_density_fixed = (arm == "fixed")
    if "speciesSourceBook" in gas:
        book = gas["speciesSourceBook"]
        if book == "legacy":
            raise ValueError(
                "flowProperties.gasState.speciesSourceBook: explicit 'legacy' "
                "is retired (backward-compatibility book). Delete the key to "
                "keep the archived default, or write 'flow' on a solver that "
                "implements the flow-consistent species source."
            )
        if book != "flow":
            raise ValueError(
                "flowProperties.gasState.speciesSourceBook: 'flow' is the only "
                "explicit book value (species source divisor == flow injector "
                f"divisor); got {book!r}"
            )
        if not hasattr(lb, "_p_species_source_book_flow"):
            raise ValueError(
                "flowProperties.gasState.speciesSourceBook: flow is implemented "
                "for the axisymmetric format only; got "
                f"{type(lb).__name__}. Delete the key. No silent fallback."
            )
        lb._p_species_source_book_flow = True
    if arm == "fixed":
        t_ref0 = gas.get("sourceTRef")
        if t_ref0 is None:
            raise ValueError(
                "flowProperties.gasState.sourceDensity: 'fixed' needs "
                "flowProperties.gasState.sourceTRef [K] -- the reference "
                "temperature of the constant normalisation density P0/(R*T_ref0); "
                "it is the temperature at which rho_lattice = 1 stands for the "
                "true gas density (305 K for the archived legs)"
            )
        t_ref0 = float(t_ref0)
        if not t_ref0 > 0.0:
            raise ValueError(
                f"flowProperties.gasState.sourceTRef must be > 0 K, got {t_ref0}"
            )
        lb._p_rho_g_ref = float(p0) / (float(r_spec) * t_ref0)
        logger.info(
            f"pyrolysis mass source normalised by the CONSTANT reference density "
            f"P0/(R*T_ref0) = {lb._p_rho_g_ref:.6g} kg/m3 (T_ref0 = {t_ref0:g} K) "
            "-- temperature no longer enters the mass book (plan D step 1)"
        )
    if lb._p_source_density_ref:
        logger.warning(
            "pyrolysis mass source normalised by the REFERENCE gas density "
            "P0/(R*T) only (sourceDensity: reference) -- the carrier rho_lat no "
            "longer throttles the injection; this is the diagnostic arm of the "
            "rho_lat-feedback A/B, not the production book"
        )
    logger.info(
        f"Physical gas state declared: P0 = {float(p0):.6g} Pa, "
        f"R = {float(r_spec):.6g} J/(kg K), T_ref = "
        f"{'None' if t_ref is None else f'{float(t_ref):.6g} K'} "
        f"=> rho_phys = rho_lattice * P0/(R*T); "
        f"the density anchor T* = P0/R = {float(p0) / float(r_spec):.1f} K is "
        "where rho = 1 IS the gas density"
    )


def load_mrt_config(config, lb, logger):
    """Load MRT collision model configuration (s_magic, etc.)."""
    mrt_cfg = config.get("mrt")
    if mrt_cfg is None:
        return
    if lb.collision_model != COLLISION_MODEL.MRT:
        logger.warning("'mrt' section in YAML has no effect when collision=bgk")
        return
    s_magic = mrt_cfg.get("s_magic", 1.0)
    lb.setup_mrt_rates(s_magic=s_magic)
    logger.info(f"MRT: s_magic={s_magic:.2f}")


def load_porous_config(config, lb, logger):
    """Load porous media model configuration."""
    poro_cfg = config.get("porousMedia")
    if poro_cfg is None:
        return
    model_str = poro_cfg.get("model", "darcy_forchheimer").lower()
    model_map = {
        "spherical": PORO_MODEL.SPHERICAL,
        "darcy": PORO_MODEL.DARCY,
        # 大 Darcy 隐式阻力（AB 专属，set_poro_Darcy_high 同语义）：阻力经 Guo 力通道
        # 隐式注入，无条件稳定；显式力与恢复修正均不参与（防双计数）。
        "darcy-high": PORO_MODEL.DARCY_HIGH,
        "darcy_forchheimer": PORO_MODEL.DARCYFORCHHEIMER,
        # ERGUN ≡ SPHERICAL（SPHERICAL 分支实现的就是 Ergun 填充床公式）
        "ergun": PORO_MODEL.ERGUN,
    }
    model = model_map.get(model_str)
    if model is not None:
        if model == PORO_MODEL.DARCY_HIGH and lb.streaming_model != STREAMING_MODEL.AB:
            # 不静默降级：SLBM 无任何阻力分支（选中 = 零阻力），AA 未验证。
            raise ValueError(
                "porousMedia.model 'darcy-high' requires AB streaming "
                f"(got {STREAMING_MODEL(lb.streaming_model).name}); "
                "use darcy for SLBM/AA"
            )
        if model == PORO_MODEL.DARCY_HIGH and not hasattr(lb, "set_poro_Darcy_high"):
            raise ValueError(
                "porousMedia.model 'darcy-high' is not implemented on "
                f"{type(lb).__name__} (needs a darcy-high drag channel)"
            )
        lb.poro_model = model
        if model == PORO_MODEL.DARCY_HIGH:
            # This path fills coefDarcy and only sets poro_model. ax dispatches its drag
            # on two flags, so the lane must be armed here or a darcy-high config
            # would silently run the default Pade lane.
            arm = getattr(lb, "arm_darcy_high_lane", None)
            if arm is not None:
                arm()
        logger.info(f"Porous model: {model_str}")
    else:
        raise ValueError(
            f"Unknown porous model '{model_str}': use spherical | darcy | darcy-high | darcy_forchheimer | ergun"
        )
    # porousMedia 节的静默路径显式化：键存在但求解器无能力 → warning，不做 hasattr 预筛。
    _known_keys = ("model", "darcy", "forchheimer")
    _unknown = [k for k in poro_cfg if k not in _known_keys]
    if _unknown:
        logger.warning(
            f"porousMedia: unknown key(s) {_unknown} ignored "
            f"(known: {list(_known_keys)})"
        )
    # 两套系数口径并存，数值不可互换：
    #   porousMedia.darcy / .forchheimer：LU 制、_set_coef 整场填充（本函数）
    #   initialCondition.solid.darcy：物理 m⁻²、mask 加权 ×dx²
    if not hasattr(lb, "coefDarcy") and poro_cfg.get("darcy") is not None:
        logger.warning(
            "porousMedia.darcy has no effect: this solver has no coefDarcy "
            "field — ignored"
        )
    if (
        not hasattr(lb, "coefForchheimer")
        and poro_cfg.get("forchheimer") is not None
    ):
        logger.warning(
            "porousMedia.forchheimer has no effect: this solver has no "
            "coefForchheimer field — ignored"
        )

    def _set_coef(field, value):
        if field.shape is None or len(field.shape) == 0:
            field[None] = float(value)
        else:
            field.fill(float(value))

    if hasattr(lb, "coefDarcy"):
        darcy = poro_cfg.get("darcy")
        if darcy is not None:
            _set_coef(lb.coefDarcy, darcy)
    if hasattr(lb, "coefForchheimer"):
        forch = poro_cfg.get("forchheimer")
        if forch is not None:
            _set_coef(lb.coefForchheimer, forch)


def _require_thermal_section(config, section_name, isThermal) -> None:
    """Refuse ``module.temperature=true`` without its thermal properties section.

    The validator already reported the missing section while these loaders
    returned in silence, so the run proceeded with constructor defaults — a
    thermal case with no conductivity/capacity the user ever chose.
    """
    if isThermal and config.get(section_name) is None:
        raise ValueError(
            f"module.temperature=true requires a '{section_name}' section "
            "(conductivity + capacity); remove the flag or add the section."
        )


def _require_Trange(normalize, section_name):
    """Read ``normalize.Trange`` out of a thermal section, loudly.

    The historical ``normalize.get("Trange", [0, 1])`` default combined with the
    (since removed) macro-recovery clamp pinned the physical temperature at 1 K, so
    a ``normalize:`` section that omits its one job raises; ``check_Trange`` then
    rejects degenerate/inverted bands for every caller.
    """
    Trange = normalize.get("Trange")
    if Trange is None:
        raise ValueError(
            f"{section_name}.normalize is present but has no Trange — the "
            "loader used to default it to [0, 1]; that interacted with the "
            "macro-recovery clamp on the NORMALIZED field (removed ) "
            "to pin the physical temperature at 1 K. Give Trange: "
            "[T_lower, T_upper] or drop the normalize "
            "section and let the requirement below be explicit."
        )
    return Trange


def load_thermal_properties_fluid(config, lb, isThermal, logger):
    """Load fluid thermal properties."""
    _require_thermal_section(config, "thermalPropertiesFluid", isThermal)
    thermalPropertiesFluid = config.get("thermalPropertiesFluid")
    if thermalPropertiesFluid is None:
        return

    TF_delay = thermalPropertiesFluid.get("delay", 0)
    lb.set_TF_delay(TF_delay)

    normalize = thermalPropertiesFluid.get("normalize")
    if normalize is None:
        if isThermal:
            raise ValueError(
                "thermalPropertiesFluid.normalize.Trange is required when "
                "module.temperature=true: without a band the solver keeps its "
                "constructor default (LBM2D/LBM3D ScalarField: v_ref=0, "
                "v_scale=1, i.e. [0, 1]); the macro recovery used to clamp the "
                "NORMALIZED temperature to [0, 1] (removed ), which "
                "rectified every physical temperature to at most 1 K."
            )
    else:
        Trange = _require_Trange(normalize, "thermalPropertiesFluid")
        lb.set_fluid_Trange(Trange)

    thermalDiff = thermalPropertiesFluid.get("thermalDiff")
    if thermalDiff is not None:
        thermalDiffType = thermalDiff.get("type")
        if thermalDiffType == "constant":
            diff = thermalDiff.get("value")
            if diff is None:
                raise ValueError(
                    "thermalPropertiesFluid.thermalDiff.value missing for type=constant"
                )
            lb.set_fluid_thermal_diff(diff)
        elif thermalDiffType == "Prandtl":
            Pr = thermalDiff.get("Pr")
            lb.set_fluid_Prandtl(Pr)
        elif thermalDiffType == "derived":
            lb.set_fluid_thermal_diff_derived()
        else:
            raise ValueError(
                f"Unknown thermalPropertiesFluid.thermalDiff.type: "
                f"{thermalDiffType!r}; use constant | Prandtl | derived"
            )

    conductivity = thermalPropertiesFluid.get("conductivity")
    eucken_requested = False
    if conductivity is not None:
        conductivityType = conductivity.get("type")
        if conductivityType == "constant":
            lamb = conductivity.get("value")
            lb.set_fluid_conductivity(lamb)
        elif conductivityType == "polynomial":
            data = conductivity.get("data")
            lb.set_fluid_conductivity_poly(data)
        elif conductivityType == "mixture":
            lb.set_fluid_conductivity_mixture()
        elif conductivityType == "eucken":
            # OpenFOAM corrected Eucken: k(T) = mu(T)*Cv(T)*(1.32+1.77*R/Cv). The
            # setter validates the capacity, so the arming is deferred below.
            eucken_requested = True
        else:
            raise ValueError(
                f"Unknown thermalPropertiesFluid.conductivity.type: "
                f"{conductivityType!r}; use constant | polynomial | mixture | eucken"
            )

    capacity = thermalPropertiesFluid.get("capacity")
    if capacity is not None:
        capacityType = capacity.get("type")
        if capacityType == "constant":
            value = capacity.get("value")
            lb.set_fluid_capacity(value)
        elif capacityType == "polynomial":
            data = capacity.get("data")
            lb.set_fluid_capacity_poly(data)
        elif capacityType == "NASA7":
            Trange = capacity.get("Trange")
            data = capacity.get("data")
            lb.set_fluid_capacity_NASA7(Trange, data)
        elif capacityType == "mixture":
            lb.set_fluid_capacity_mixture()
        else:
            raise ValueError(
                f"Unknown thermalPropertiesFluid.capacity.type: "
                f"{capacityType!r}; use constant | polynomial | NASA7 | mixture"
            )

    if eucken_requested:
        # Runs after capacity so the structural checks see the NASA7 model; the
        # per-species check runs at the end of `load_chemical_properties`.
        setter = getattr(lb, "set_fluid_conductivity_eucken", None)
        if not callable(setter):
            raise ValueError(
                "thermalPropertiesFluid.conductivity.type=eucken is not "
                "supported by this solver: it needs a gas state "
                "(flowProperties.gasState) for Cv = cp - R. Use "
                "constant | polynomial | mixture here"
            )
        setter()

    # Derivation arm P2 (docs/audit/ax_reaudit_2026-10-23/books.md §6.2; gate: tests/axisym/test_ax_thermal_books.py).
    # Density book of the gas heat capacity `fluid_capacity` (one helper feeds BOTH
    # the LTNE gas-side exchange and the gas reaction heat):
    #   lattice (default, archived) = cp_f * rho_lattice (LBM.rho);
    #   physical = cp_f * _rho_phys (736 K: 0.46362x; 879 K: 0.38840x). Compile-time.
    # Since the 3D/2D p-rho_g ledger landed (LBM3D/_pressure.py, LBM2D/_pressure.py)
    # all three formats carry `_rho_phys`, so this is a three-format book -- ax used
    # to be the only one that could say `physical`, which made its gas heat capacity
    # 2.58x the 3D twins' at 879 K (a real parity gap, not a knob).
    cap_density = thermalPropertiesFluid.get("capacityDensity")
    if cap_density is not None:
        if not hasattr(lb, "_rho_phys"):
            raise ValueError(
                "thermalPropertiesFluid.capacityDensity is the density book of the "
                "gas heat capacity; this solver has no _rho_phys (see "
                "LBM2D/_pressure.py, LBM_ax/_core.py, LBM3D/_pressure.py)"
            )
        if cap_density not in ("lattice", "physical"):
            raise ValueError(
                "Unknown thermalPropertiesFluid.capacityDensity: "
                f"{cap_density!r}; use lattice (cp_f*rho_lattice -- archived "
                "default) | physical (cp_f*_rho_phys, requires "
                "flowProperties.gasState)"
            )
        if cap_density == "physical" and getattr(lb, "_gas_p0", 0.0) <= 0.0:
            raise ValueError(
                "thermalPropertiesFluid.capacityDensity: physical needs "
                "flowProperties.gasState (referencePressure/referenceTemperature): "
                "without gasState _rho_phys(i, j) returns rho_lattice unchanged, "
                "so this arm would be a silent no-op. Declare gasState or use "
                "'lattice'."
            )
        lb._fluid_capacity_density_physical = cap_density == "physical"
        logger.info(
            "Fluid capacity density: "
            + ("physical (cp_f*_rho_phys -- gases' real mass, adds the ideal-gas "
               "factor)" if cap_density == "physical"
               else "lattice (cp_f*rho_lattice -- archived parity)")
        )


def load_thermal_properties_solid(config, lb, isThermal, logger):
    """Load solid thermal properties."""
    _require_thermal_section(config, "thermalPropertiesSolid", isThermal)
    thermalPropertiesSolid = config.get("thermalPropertiesSolid")
    if thermalPropertiesSolid is None:
        return
    retired = {"solidCp", "solidCond"}.intersection(thermalPropertiesSolid)
    if retired:
        keys = ", ".join(sorted(retired))
        raise ValueError(
            f"thermalPropertiesSolid.{keys} has been removed; define each solid "
            "species' values under chemicalProperties.species.<name>.thermal "
            "and select capacity/conductivity: {type: mixture}."
        )

    TS_delay = thermalPropertiesSolid.get("delay", 0)
    lb.set_TS_delay(TS_delay)

    # Capacity basis: OpenFOAM's volPyrolysis solves ddt(rho_* Cp (1 - porosity), T)
    # — a CONSTANT 1050*1800*0.6 = 1.134e6 J/(m3 K) (volPyrolysis.C:166-173). The
    # LBM side multiplies the instantaneous mass cp(T)*rhos(t), which falls 7.7x
    # over burnout. `capacityReference: true` normalises reaction heat with the
    # t=0 reference mass. Default false = bit-identical.
    capacity_reference = thermalPropertiesSolid.get("capacityReference", False)
    if not isinstance(capacity_reference, bool):
        raise ValueError(
            "thermalPropertiesSolid.capacityReference must be a bool; got "
            f"{capacity_reference!r}. true = normalise reaction heat with the "
            "t=0 reference solid mass (OpenFOAM constant-rhoCp convention), "
            "false = the instantaneous mass (LBM default)"
        )
    if capacity_reference:
        # All three formats own `rhos_ref` and consume `_p_capacity_ref`
        # (LBM2D/_core.py:231, LBM3D/_core.py:124, LBM_ax/_core.py:332, read by
        # common/_thermal_base.py::volumetric_heat_capacity_solid). The guard that used
        # to raise here with the same stale claim about the smaller formats -- true when the
        # key was written, false now; it made a supported key unreachable.
        if not hasattr(lb, "_p_capacity_ref"):
            raise ValueError(
                "thermalPropertiesSolid.capacityReference needs a solver that owns the "
                "reference solid mass book (2D/3D/ax do); got "
                f"{type(lb).__name__}"
            )
        lb._p_capacity_ref = True
        logger.info(
            "  thermalPropertiesSolid.capacityReference = true: reaction heat is "
            "normalised with the t=0 solid mass rhos_ref (OpenFOAM rhoCp = "
            "rho_*Cp*(1-porosity), constant); the gas-solid exchange channel keeps "
            "the instantaneous mass"
        )

    # Derivation arm P1 (docs/audit/ax_reaudit_2026-10-23/books.md §6.2; gate: tests/axisym/test_ax_thermal_books.py).
    # Density book of the DERIVED solid diffusivity denominator:
    #   reference (default, archived) = the t=0 frozen rhos_ref;
    #   instantaneous = rhos[i, j] (the sources' book). Compile-time.
    diff_density = thermalPropertiesSolid.get("diffusivityDensity")
    if diff_density is not None:
        # 2D/3D/ax all own both books: `rhos_ref` (frozen t=0 apparent density, seeded by
        # `_seed_rhos_ref`) and `rhos` (the instantaneous mass book). The key used to raise
        # here claiming 2D/3D had no reference-density field, which stopped being true once
        # both formats gained that field (and its checkpoint slot): one role, one algebra
        # (R13) across the three formats.
        if not hasattr(lb, "_solid_diffusivity_density_instantaneous"):
            raise ValueError(
                "thermalPropertiesSolid.diffusivityDensity needs a solver that owns the "
                "DERIVED solid-diffusivity density book (2D/3D/ax do); got "
                f"{type(lb).__name__}"
            )
        if diff_density not in ("reference", "instantaneous"):
            raise ValueError(
                "Unknown thermalPropertiesSolid.diffusivityDensity: "
                f"{diff_density!r}; use reference (frozen rhos_ref -- archived "
                "default) | instantaneous (rhos(t), the solid sources' book)"
            )
        if diff_density == "instantaneous" and getattr(lb, "rhos", None) is None:
            raise ValueError(
                "thermalPropertiesSolid.diffusivityDensity = instantaneous divides the "
                "DERIVED solid diffusivity by the instantaneous rhos field, but this "
                "simulation has none (the flow/porous module is off); use reference"
            )
        lb._solid_diffusivity_density_instantaneous = diff_density == "instantaneous"
        logger.info(
            "Solid diffusivity density: "
            + ("instantaneous rhos(t) (same book as the solid heat sources)"
               if diff_density == "instantaneous"
               else "frozen rhos_ref (archived parity)")
        )

    normalize = thermalPropertiesSolid.get("normalize")
    if normalize is None:
        if isThermal:
            raise ValueError(
                "thermalPropertiesSolid.normalize.Trange is required when "
                "module.temperature=true: without a band the solver keeps its "
                "constructor default (LBM2D/LBM3D ScalarField: v_ref=0, "
                "v_scale=1, i.e. [0, 1]); the macro recovery used to clamp the "
                "NORMALIZED temperature to [0, 1] (removed ), which "
                "rectified every physical temperature to at most 1 K."
            )
    else:
        Trange = _require_Trange(normalize, "thermalPropertiesSolid")
        lb.set_solid_Trange(Trange)

    # R14/R16/R86: the conservative face-flux operator is unconditional on AB thermal
    # (L23).  `solidConduction` survives only as a compatibility key: `faceFlux` is a
    # no-op that may carry the capacity floor; `temperature` was removed and raises.
    solid_conduction_key_present = "solidConduction" in thermalPropertiesSolid
    solid_conduction = thermalPropertiesSolid.get("solidConduction", "faceFlux")
    floor_factor = thermalPropertiesSolid.get("solidConductionFloorFactor")
    is_3d_or_ax = hasattr(lb, "solid_conduction_floor_factor")
    if solid_conduction not in ("temperature", "faceFlux"):
        raise ValueError(
            "Unknown thermalPropertiesSolid.solidConduction: "
            f"{solid_conduction!r}; use faceFlux (conservative stored-face-flux, "
            "unconditional on AB thermal; kept for compatibility) | temperature was removed "
            "(R86: it used the non-conservative D3Q7/D2Q7 shadow that moves heat uphill)"
        )
    if solid_conduction == "temperature":
        raise ValueError(
            "thermalPropertiesSolid.solidConduction: temperature was removed (R86): "
            "conservative face-flux conduction is unconditional on AB thermal (L23); "
            "drop the key or write faceFlux"
        )
    # faceFlux — validate the capability and the floor, but do not flip a flag.
    # An ABSENT key on 2D is the historical no-op (the solver has no FV adapter);
    # an EXPLICIT faceFlux key on 2D is a config error (R16).
    if not solid_conduction_key_present and not is_3d_or_ax:
        pass
    elif is_3d_or_ax and getattr(lb, "temperature", False):
        if getattr(lb, "streaming_model", None) is not None and \
                int(getattr(lb, "streaming_model")) != int(STREAMING_MODEL.AB):
            raise ValueError(
                "thermalPropertiesSolid.solidConduction = faceFlux is wired for "
                f"streaming: ab only; got {STREAMING_MODEL(getattr(lb, 'streaming_model')).name}"
            )
        if getattr(lb, "_solid_gas_ts_from_wall", False):
            raise ValueError(
                "flowProperties.solidInteriorTemperature rewrites every solid ring at the wall "
                "temperature each step, which contradicts the unconditional face-flux "
                "operator (it owns TS_S); drop solidInteriorTemperature"
            )
    if not is_3d_or_ax and getattr(lb, "temperature", False) and solid_conduction_key_present:
        raise ValueError(
            "thermalPropertiesSolid.solidConduction = faceFlux is wired for LBM3D and "
            f"LBM_ax only; got {type(lb).__name__} (2D keeps the D3Q7 temperature form)"
        )
    if floor_factor is not None:
        if isinstance(floor_factor, bool) or not isinstance(floor_factor, (int, float)):
            raise ValueError(
                "thermalPropertiesSolid.solidConductionFloorFactor must be a number in "
                f"[0, 1); got {floor_factor!r}"
            )
        if not 0.0 <= float(floor_factor) < 1.0:
            raise ValueError(
                "thermalPropertiesSolid.solidConductionFloorFactor must lie in [0, 1) "
                f"(it is a fraction of the largest solid capacity); got {floor_factor!r}"
            )
        if is_3d_or_ax:
            lb.solid_conduction_floor_factor = float(floor_factor)
    if is_3d_or_ax and getattr(lb, "temperature", False):
        logger.info("Solid conduction: faceFlux (unconditional, conservative; floor %g*C_max)", lb.solid_conduction_floor_factor)

    interface_conductance = thermalPropertiesSolid.get("interfaceConductance")
    if interface_conductance is None:
        interface_conductance = "gas"
    if interface_conductance not in ("gas", "series"):
        raise ValueError(
            "thermalPropertiesSolid.interfaceConductance must be 'gas' (default: the "
            "resolved solid/gas face flux keeps only the gas-side half-cell "
            "resistance, h = 2*k_gas/dx) or 'series' (adds the solid-side half-cell "
            "resistance, h = 2*k_gas*k_solid/(dx*(k_gas+k_solid))); got "
            f"{interface_conductance!r}"
        )
    if interface_conductance == "series":
        if not hasattr(lb, "_solid_interface_series"):
            raise ValueError(
                "thermalPropertiesSolid.interfaceConductance = 'series' needs a solver "
                "with a resolved solid/gas face flux (LBM2D / LBM3D / LBM_ax)"
            )
        lb._solid_interface_series = True
        logger.info(
            "  solid/gas interface conductance: series "
            "(h = 2 k_gas k_solid / (dx (k_gas + k_solid))); an explicit "
            "flowProperties.solidInterfaceH overrides it (OI-15)"
        )
    elif hasattr(lb, "_solid_interface_series"):
        # Keep repeat loads deterministic (a reused solver must not stay in `series`).
        lb._solid_interface_series = False

    shapeFactor = thermalPropertiesSolid.get("shapeFactor", 1.0)
    if shapeFactor != 1.0:
        lb.set_solid_shape_factor(shapeFactor)
        logger.info(f"  shapeFactor={shapeFactor:.2f} (cylinder->sphere conduction correction)")

    thermalDiff = thermalPropertiesSolid.get("thermalDiff")
    if thermalDiff is not None:
        thermalDiffType = thermalDiff.get("type")
        if thermalDiffType == "constant":
            diff = thermalDiff.get("value")
            if diff is None:
                raise ValueError(
                    "thermalPropertiesSolid.thermalDiff.value missing for type=constant"
                )
            lb.set_solid_thermal_diff(diff)
        elif thermalDiffType == "derived":
            lb.set_solid_thermal_diff_derived()
        else:
            # solid 无 Prandtl 分支（解析即静默落 CONSTANT 默认），显式拒绝。
            raise ValueError(
                f"Unknown thermalPropertiesSolid.thermalDiff.type: "
                f"{thermalDiffType!r}; use constant | derived"
            )
        # 结论（ax-only）：`derivedK: solidFraction` 让 DERIVED 的 k 按固相份额
        # 缩放，但定案把分母换成冻结的 rhos_ref ⇒ 本键现在**无作用**，打开反而使 α 随
        # 转化塌陷 1/(1−φ)。保留解析只为老配置不报错。
        derived_k = thermalDiff.get("derivedK")
        if derived_k is not None:
            if derived_k == "solidFraction":
                if not hasattr(lb, "set_solid_derived_k_solid_fraction"):
                    logger.warning(
                        "  thermalPropertiesSolid.thermalDiff.derivedK is an "
                        "axisymmetric-only key — ignored here"
                    )
                else:
                    lb.set_solid_derived_k_solid_fraction(True)
                    logger.warning(
                        "  thermalPropertiesSolid.thermalDiff.derivedK: "
                        "solidFraction is a NO-OP since  (alpha_s is "
                        "already constant via the frozen rhos_ref); it would "
                        "only re-introduce a 1/(1-phi) drift — remove the key"
                    )
            else:
                raise ValueError(
                    f"Unknown thermalPropertiesSolid.thermalDiff.derivedK: "
                    f"{derived_k!r}; use solidFraction"
                )

    conductivity = thermalPropertiesSolid.get("conductivity")
    if conductivity is not None:
        conductivityType = conductivity.get("type")
        if conductivityType == "constant":
            lamb = conductivity.get("value")
            lb.set_solid_conductivity(lamb)
        elif conductivityType == "polynomial":
            data = conductivity.get("data")
            lb.set_solid_conductivity_poly(data)
        elif conductivityType == "mixture":
            lb.set_solid_conductivity_mixture()
        else:
            raise ValueError(
                f"Unknown thermalPropertiesSolid.conductivity.type: "
                f"{conductivityType!r}; use constant | polynomial | mixture"
            )

    capacity = thermalPropertiesSolid.get("capacity")
    if capacity is not None:
        capacityType = capacity.get("type")
        if capacityType == "constant":
            value = capacity.get("value")
            lb.set_solid_capacity(value)
        elif capacityType == "polynomial":
            data = capacity.get("data")
            lb.set_solid_capacity_poly(data)
        elif capacityType == "NASA7":
            Trange = capacity.get("Trange")
            data = capacity.get("data")
            lb.set_solid_capacity_NASA7(Trange, data)
        elif capacityType == "mixture":
            lb.set_solid_capacity_mixture()
        else:
            raise ValueError(
                f"Unknown thermalPropertiesSolid.capacity.type: "
                f"{capacityType!r}; use constant | polynomial | NASA7 | mixture"
            )

    # Per-species solid conductivities (name->W/mK, porousGasificationFoam wood 0.341 /
    # char 0.156, both ×(1−ε)) for the composition-weighted matrix k (LBM_ax only).
    solid_k = thermalPropertiesSolid.get("solidK")
    if solid_k is None:
        pass
    elif not hasattr(lb, "set_solid_k_species"):
        logger.warning(
            "  thermalPropertiesSolid.solidK is consumed only by the "
            "axisymmetric solver (composition-weighted matrix k under "
            "thermalDiff type=derived) — ignored here"
        )
    else:
        lb.set_solid_k_species(solid_k)
        logger.info(f"  solid per-species k: {dict(solid_k)} (composition-weighted)")


def load_thermal_properties(config, lb, isThermal, logger):
    """Load all thermal properties (fluid and solid)."""
    load_thermal_properties_fluid(config, lb, isThermal, logger)
    load_thermal_properties_solid(config, lb, isThermal, logger)


def load_radiation_properties(config, lb, isRadiation, logger, ramps=None):
    """Load radiation properties.

    type: ``mean_temp`` / ``ramp`` / ``rosseland`` / ``none``; anything else raises.
    """
    if not isRadiation:
        return
    radiationProperties = config.get("radiationProperties")
    if radiationProperties is None:
        logger.warning(
            "module.radiation=true but no radiationProperties section — "
            "radiation stays inactive (build_case(radiation=True) emits a "
            "default mean_temp section; set_radiation() users are exempt)"
        )
        return
    logger.info("Radiation module loading...")
    radiationType = radiationProperties.get("type")
    if radiationType in (None, "none"):
        logger.info("  type=none: radiation stays disabled")
    elif radiationType == "mean_temp":
        Tambient = radiationProperties.get("Tambient", 300)
        lb.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, Tambient)
    elif radiationType == "ramp":
        start_val = float(radiationProperties.get("start", 300))
        # Same stepper as the thermal ramps (min(val, end) = ceiling): a negative rate
        # would descend Tambient through zero and flip the sign of the T^4 driver.
        rate_val = check_ramp_rate(
            radiationProperties.get("rate", 1.0),
            "radiationProperties.rate",
        )
        unit = radiationProperties.get("unit", "K/s")
        end_val = float(radiationProperties.get("end", 2000))
        if unit.startswith("K/min"):
            rate_val /= 60.0
        lb.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, start_val)
        if ramps is not None:
            ramps.append(("Tambient", None, start_val, rate_val, end_val))
            logger.info(f"  Tambient ramp: start={start_val:.1f}K, rate={rate_val:.4f}K/s")
        else:
            logger.warning(
                "  radiationProperties.type=ramp but no ramp sink (ramps=None); "
                "Tambient stays at start value — runner-driven runs always "
                "provide one, direct API callers must pass `ramps`"
            )
    elif radiationType == "rosseland":
        # Rosseland 辐射导热（光学厚体积近似）：λ_rad = 32σ·dp·T³/(9(1−ε))。
        dp = float(radiationProperties.get("dp", 0.001))
        if dp <= 0.0:
            raise ValueError(
                f"radiationProperties.type: rosseland requires dp > 0, got {dp}"
            )
        lb.set_radiation(RADIATION_MODEL.ROSSELAND, dp)
        logger.info(f"  Rosseland radiation model: dp={dp:.4f}m")
    else:
        raise ValueError(
            f"Unknown radiationProperties.type: {radiationType!r}; "
            "use mean_temp | ramp | rosseland | none"
        )
    # Retired calibrated multipliers: both are gone from the kernel, so the keys are
    # rejected by name rather than silently ignored.
    retired = {
        "coolEnhance":
            "it multiplied only the cooling branch of the Stefan-Boltzmann "
            "surface exchange (heating branch untouched), which breaks "
            "Kirchhoff/detailed balance and the solid energy book; the value "
            "5.0 was tuned on one leg (park_macro_ax_m3_688_cool5).",
        "cylCorrection":
            "it added a -(1/r)·dT/dr source onto the recovered TS field on top "
            "of the mode-20 face-flux bookkeeping, and that bookkeeping already "
            "applies the cylindrical correction implicitly "
            "(tests/axisym/test_ax_cr_operator_identity.py measures the implicit "
            "operator against the cylindrical FV prediction to f32 rounding) "
            "=> it double counted.  It was also never a radiation term despite "
            "being filed under radiationProperties.",
    }
    for key, reason in retired.items():
        if key in radiationProperties:
            raise ValueError(
                f"radiationProperties.{key} has been removed: {reason}  "
                f"Delete the key from the config; nothing re-applies it."
            )
    if radiationProperties.get("cylFluxClosure"):
        logger.warning(
            "  radiationProperties.cylFluxClosure=true ignored: the  "
            "flux-compensation attempt diverged (unit calibration) and was "
            "withdrawn; the radial drift it targeted was later attributed to "
            "the normalize.Trange lower-bound clamp, which was removed on "
            " (Trange is now a plain affine map)."
        )


def _parse_pyro_projection_family(basic):
    """Parse + validate the ``basic.pyroVolumeProjection*`` key family.

    One parser for both consumers (axisymmetric and the 3D port) so the formats
    cannot drift; the format-specific ``set_pyro_projection`` call stays at the
    call site. Returns ``(enabled, iters, demand, expansion, mobility, alpha)``,
    ``enabled`` being None when the main switch is absent (so an explicit
    ``false`` stays distinguishable from "unset"). Loud failures (R16): an
    ORPHAN sub-key (expansion/mobility armed while the main switch is absent or
    false) is refused, and ``pyroVolumeProjectionRelaxation`` outside (0, 1] is
    refused (alpha > 1 amplifies the loop gain, alpha <= 0 freezes it).
    """
    enabled = basic.get("pyroVolumeProjection")
    orphan_subkeys = [
        key for key, value in basic.items()
        if key in ("pyroVolumeExpansion", "pyroVolumeProjectionMobility")
        and value and not enabled
    ]
    if orphan_subkeys:
        raise ValueError(
            f"basic.{orphan_subkeys[0]} was declared but "
            "basic.pyroVolumeProjection is absent or false: the projection "
            "sub-keys only take effect with the projection itself, and "
            "silently ignoring them (the pre- behaviour) would "
            "run the case without the mechanism they arm. Set "
            "basic.pyroVolumeProjection: true alongside them, or drop "
            f"{orphan_subkeys[0]}."
        )
    iters = int(basic.get("pyroVolumeProjectionIters", 300))
    demand = basic.get("pyroVolumeProjectionDemand", "residual")
    expansion = bool(basic.get("pyroVolumeExpansion", False))
    mobility = bool(basic.get("pyroVolumeProjectionMobility", False))
    alpha = float(basic.get("pyroVolumeProjectionRelaxation", 1.0))
    if not 0.0 < alpha <= 1.0:
        raise ValueError(
            f"basic.pyroVolumeProjectionRelaxation = {alpha:g} is outside (0, 1]. "
            "The projection's correction is `du = alpha * grad(phi)`; alpha > 1 AMPLIFIES the "
            "loop gain (the divergence this knob exists to tame) and alpha <= 0 freezes or "
            "inverts the correction.  Use 1.0 for the historical full correction."
        )
    return enabled, iters, demand, expansion, mobility, alpha


def _darcy_high_declarations(config):
    """Names of the config keys that declare the darcy-high porous model.

    Two keys arm the SAME drag lane (``arm_darcy_high_lane`` ->
    ``set_drag_seed_compensation(True)``) at DIFFERENT runner stages:
    ``porousMedia.model`` in ``load_porous_config``, before the basic keys are
    applied, and ``initialCondition.solid.<zone>.porousModel`` in
    ``_load_solid_ic``, after them. Returns the declaring key paths found in
    ``config``, empty when nothing declares darcy-high.
    """
    declared = []
    porous_media = config.get("porousMedia")
    if isinstance(porous_media, dict):
        model = porous_media.get("model")
        if isinstance(model, str) and model.strip().lower() == "darcy-high":
            declared.append("porousMedia.model")
    initial = config.get("initialCondition")
    solid = initial.get("solid") if isinstance(initial, dict) else None
    if isinstance(solid, dict):
        for zone, spec in solid.items():
            if not isinstance(spec, dict):
                continue
            model = spec.get("porousModel")
            if isinstance(model, str) and model.strip().lower() == "darcy-high":
                declared.append(f"initialCondition.solid.{zone}.porousModel")
    return declared


def load_axis_closures(config, lb, logger):
    """Apply the ax axis-closure keys through canonical setters (LBM_ax).

    ``basic.dragSeedCompensation`` drops the raw-moment offset (-1/(6 r_lu))
    from the porous drag velocity; ``basic.wallMassProjection`` scales the NEES
    stamp to the wall cell's outward trio. The defaults are NOT symmetric (the
    former OFF, the latter ON), so a leg with published anchors must state the
    value instead of inheriting it.

    Defaults: ``pyroMassSource`` ON (``false`` restores the dead store and
    loses 100 % of the volatiles), ``pyroMassSourceEnthalpy`` ON (credits the
    injected gas with its birth temperature), ``scalarOutflowIncomingOnly``
    OFF (reseeds only the missing q=3 slot at the z=L outlet),
    ``darcyExactIntegrator`` OFF (exact ``a = (1-e^-beta)/beta*(F-beta*u0)``,
    map ``e^-beta``, instead of the Pade ``(1-beta/2)/(1+beta/2)`` solve that
    reflects momentum once ``beta > 2``; ``false``/absent = archived digits).
    """
    basic = config.get("basic", {})
    drag_comp = basic.get("dragSeedCompensation")
    darcy_exp = basic.get("darcyExactIntegrator")
    wall_proj = basic.get("wallMassProjection")
    outflow_inc = basic.get("scalarOutflowIncomingOnly")
    if outflow_inc is not None:
        # 这条曾经是 basic.* 的「弃用别名」通道（还会检查与 flowProperties 的双写冲突）。
        # 三个键退役后它无路可走：直接响亮失败，且点名**这个**拼写 —— 否则 2D/3D 上
        # 旧行为只是 warning+忽略，等于静默回退（R16）。放在这里而不是块尾，是为了
        # 让 2D/3D 也在下面的 early-return 之前撞到它。
        raise ValueError(
            f"basic.scalarOutflowIncomingOnly was retired (2026-11-15): the "
            f"transparent z-face closure is unconditional and per-scalar (a "
            f"zeroGradient scalar on a directed-open flow face), so the key can "
            f"only be stale. Delete it. Record: docs/devlog/. "
            f"(got {outflow_inc!r})"
        )
    pyro_cap = basic.get("pyroMassSourceCap")
    pyro_ent = basic.get("pyroMassSourceEnthalpy")
    # basic.pyroMassSource is a REMOVED key (any value raises in the basic-section
    # check): every flow path consumes the chemistry gas mass source.

    # outlet_convective has NO density anchor on ax: only macroscopic rho/u are
    # copied from the inboard cell, no missing-population reconstruction. With a
    # strong Darcy drag the outflow velocity freezes and the inlet keeps adding
    # mass -- measured 1 -> 16.14x domain mass in 10000 steps on the Darcy
    # channel (2D's convective outlet converges instead). Opt-in closure below
    # is the fix; keeping it OFF is a deliberate jet-family trade-off, so warn
    # loudly rather than silently changing the boundary's semantics.
    conv_cons = basic.get("outletConvectiveMassConserving")
    has_ax_closure = hasattr(lb, "set_outlet_convective_mass_conserving")
    if has_ax_closure:
        if conv_cons is not None:
            lb.set_outlet_convective_mass_conserving(bool(conv_cons))
            logger.info("  outlet_convective mass-conserving closure: %s",
                        bool(conv_cons))
        else:
            logger.info("  outlet_convective mass-conserving closure: False "
                        "(basic.outletConvectiveMassConserving unset = default)")
    elif conv_cons is not None:
        logger.warning(
            "  basic.outletConvectiveMassConserving is an axisymmetric-only "
            "key and has no effect on this solver - ignored")
    conv_faces = [
        face for face, spec in (config.get("boundaryCondition") or {}).items()
        if (spec or {}).get("flow", {}).get("type") == "outlet_convective"
    ]
    if (has_ax_closure and conv_faces and not bool(conv_cons)
            and (config.get("module") or {}).get("porous_media")):
        logger.warning(
            "  axisymmetric outlet_convective on %s with a porous zone: this "
            "outlet has NO density anchor (macroscopic rho/u stamp only), so a "
            "strong Darcy drag can freeze the outflow and grow the domain mass "
            "without bound (measured 1 -> 16.14x in 10000 steps while |u| "
            "stayed frozen). Set basic.outletConvectiveMassConserving: true to "
            "route the face through the Zou-He pressure closure (converges to "
            "the outlet_pressure leg bit for bit), or use outlet_pressure. "
            "Keep it OFF only for the high-speed free-jet legs whose pressure "
            "anchor would absorb the jet." % ", ".join(sorted(conv_faces)))
    if pyro_cap is not None:
        # Removed: the symmetric ±1e-4 clamp passed only ~3.7 % of the burn-window
        # production to the flow — a hidden throttle, not a stability margin.
        raise ValueError(
            "basic.pyroMassSourceCap was removed (, "
            "feat/ax-remove-drho-cap): the symmetric ±1e-4 clamp on the "
            "pyrolysis mass source throttled what the flow saw to ~3.7 % of "
            "the burn (report §20.1 of "
            ") "
            "and is retired — the source now reaches the continuity at its "
            "full rate on every path. Delete the key from the config; "
            "archived legs that pinned it keep their archived digits in "
            "data/benchmark/ and are no longer bit-reproducible."
        )
    if not hasattr(lb, "set_pyro_mass_source"):
        # 同族检查：ax-only 键在 2D/3D 静默死 → 显式警告。2D/3D 的 drho_cap
        # 已退役（F05 symmetric cap 代码保留但永不触发）。
        # `pyroMassSource` 由函数级检查统一处理（true = no-op、false = raise）。
        # `pyroMassSourceEnthalpy` 自缺陷⑨（2026-11-03）起 2D/3D 支持：参考 ax 的
        # heatUpGas 记账，把新生气体的显热一并记入气相能量（默认 OFF 保历史数字）。
        if pyro_ent is not None and hasattr(lb, "set_pyro_mass_enthalpy"):
            lb.set_pyro_mass_enthalpy(bool(pyro_ent))
            logger.info(
                "  pyrolysis mass-source enthalpy companion (2D/3D): "
                f"{bool(pyro_ent)}"
            )
        if hasattr(lb, "set_pyro_projection"):
            # 3D port of the ax projection: solves div(rho*grad phi) = d after the
            # injection and writes du = grad(phi) back with the standard Guo
            # pressure-correction form. The key family is parsed by the SHARED helper
            # (one parser for both arms -- the contract must not drift).
            (pyro_proj, pyro_proj_iters, pyro_proj_demand, pyro_proj_expan,
             pyro_proj_mob, pyro_proj_alpha) = _parse_pyro_projection_family(basic)
            if pyro_proj:
                lb._pyro_projection_alpha = pyro_proj_alpha
                lb.set_pyro_projection(True, iters=pyro_proj_iters,
                                       demand=pyro_proj_demand,
                                       expansion=pyro_proj_expan,
                                       mobility=pyro_proj_mob)
                logger.info(
                    "  pyro volume-source projection (3D): ON "
                    f"(Jacobi iters={pyro_proj_iters}, demand={pyro_proj_demand}, "
                    f"expansion={pyro_proj_expan}, mobility={pyro_proj_mob}, "
                    f"alpha={pyro_proj_alpha:g})"
                )
            elif pyro_proj is not None:
                logger.info("  pyro volume-source projection (3D): OFF (explicit false)")
    else:
        if pyro_ent is not None:
            lb.set_pyro_mass_enthalpy(bool(pyro_ent))
            logger.info(f"  pyrolysis mass-source enthalpy companion: "
                        f"{bool(pyro_ent)}")
        elif lb.strict_flow:
            logger.info(f"  pyrolysis mass-source enthalpy companion: "
                        f"{bool(lb._pyro_mass_enthalpy)} "
                        f"(basic.pyroMassSourceEnthalpy unset = default)")
        pyro_tc = basic.get("pyroMassSourceTCalib")
        if pyro_tc is not None:
            # Retired: it multiplied the continuity source by T_local/T_ref, but the
            # derivation never existed (rho_cfg = 1.0 is a normalisation, not a gas
            # density), and the continuity book ran up to 13 % above the species book.
            raise ValueError(
                "basic.pyroMassSourceTCalib was retired on . It was a "
                "fitted multiplier standing in for the ideal-gas volume response "
                "of the pyrolysis source, anchored on a reference temperature "
                "the model could not derive (rho_cfg = 1.0 is a normalisation, "
                "not a gas density), and it ran the continuity book above the "
                "species book. Drop the key and declare "
                "flowProperties.gasState.referencePressure instead. Legs that "
                "relied on the knob are no longer bit-reproducible; their "
                "anchors are reproducible by re-running with the gas state "
                "declared and no multiplier."
            )
        elif lb.strict_flow:
            if getattr(lb, "_gas_p0", 0.0) > 0.0:
                logger.info(
                    "  gas density: physical ideal-gas state is active for the "
                    "pyrolysis mass-source conversion"
                )
            else:
                logger.info(
                    "  gas density: the lattice normalisation only (no "
                    "flowProperties.gasState) -- temperature does not reach the "
                    "flow field; declare gasState.referencePressure to turn the "
                    "ideal-gas law on at the physical-density sites"
                )
        # pyroVolumeProjection: gives the injected gas a velocity by solving
        # div(rho*grad phi) = d after the injection and writing du = grad(phi) back
        # with Guo's second-order form -- the PHYSICAL replacement for the T-calib
        # above. Orphan sub-keys are refused by the shared parser below (an explicit
        # `false` stays accepted: it arms nothing).
        (pyro_proj, pyro_proj_iters, pyro_proj_demand, pyro_proj_expan,
         pyro_proj_mob, pyro_proj_alpha) = _parse_pyro_projection_family(basic)
        if pyro_proj:
            lb._pyro_projection_alpha = pyro_proj_alpha
            if float(pyro_tc or 0.0) > 0.0:
                raise ValueError(
                    "basic.pyroVolumeProjection and basic.pyroMassSourceTCalib "
                    "both scale the injected gas volume; arming them together "
                    "double-counts it. Drop pyroMassSourceTCalib (the projection "
                    "measures the injected demand itself, so the caliber comes "
                    "along for free)."
                )
            lb.set_pyro_projection(True, iters=pyro_proj_iters,
                                   demand=pyro_proj_demand,
                                   expansion=pyro_proj_expan,
                                   mobility=pyro_proj_mob)
            logger.info(
                "  pyro volume-source projection: ON "
                f"(Jacobi iters={pyro_proj_iters}, demand={pyro_proj_demand}, "
                f"expansion={pyro_proj_expan}, mobility={pyro_proj_mob}, "
                f"alpha={pyro_proj_alpha:g}, "
                + ("div(rho*u) carries this step's injected volume"
                   if pyro_proj_demand == "source"
                   else "div(rho*u) carries the injected volume")
                + ("; demand throttled to what the local Darcy rate carries"
                   if pyro_proj_mob else "")
                + ("" if pyro_proj_alpha == 1.0
                   else "; correction under-relaxed (the loop gain is what the "
                        "iters x alpha product measures -- see the registered "
                        "stability boundary)") + ")"
            )
        elif pyro_proj is not None:
            logger.info("  pyro volume-source projection: OFF (explicit false)")
        elif lb.strict_flow:
            logger.info(
                "  pyro volume-source projection: OFF "
                "(basic.pyroVolumeProjection unset; hot legs >= 783 K are known "
                "to overload the pressure carrier without it)"
            )
        # pressureEvolution: publish the absolute pressure the lattice already solves
        # as the AFFINE map p = P0 + k(T)(rho - 1) (k = rho_ref(T) u_ref^2/3,
        # rho_ref(T) = P0/(R T) of the CELL) plus the REAL gas density
        # rho_g = p/(R_mix T). No elliptic solve, no iteration count.
        pres_evo = basic.get("pressureEvolution")
        pres_mom = basic.get("pressureSourceMomentum")
        if pres_mom is not None and not pres_evo:
            raise ValueError(
                "basic.pressureSourceMomentum was declared but "
                "basic.pressureEvolution is absent or false: the sub-key only "
                "takes effect with the pressure solve itself, and silently "
                "ignoring it would run the case without the momentum book it "
                "arms. Set basic.pressureEvolution: true alongside it, or drop "
                "pressureSourceMomentum."
            )
        if pres_evo:
            if not hasattr(lb, "set_pressure_evolution"):
                raise ValueError(
                    "basic.pressureEvolution needs a solver with the p/rho_g "
                    "ledger (set_pressure_evolution), which lives in "
                    "LBM2D/_pressure.py, LBM_ax/_pressure.py and "
                    "LBM3D/_pressure.py. This solver has none of them: drop "
                    "the key, or use one of those three formats."
                )
            lb.set_pressure_evolution(
                True,
                source_momentum=(True if pres_mom is None else bool(pres_mom)),
            )
            logger.info(
                "  pressure evolution: ON (explicit low-Mach p / rho_g ledger; "
                "no Poisson projection, "
                + ("source carries the local velocity"
                   if (True if pres_mom is None else bool(pres_mom))
                   else "source momentum pinned OFF")
                + ")"
            )
        elif pres_evo is not None:
            logger.info("  pressure evolution: OFF (explicit false)")
        # the pressure arm is a PRESSURE carrier: refuse mass-book keys (R16)
        _refuse_pressure_arm_mass_consumers(lb, basic)
        # `basic.fluidCapacityVolumetric` is applied at the END of this function, at
        # function level, so that 2D/3D reach it too (see the note there).
        if pyro_ent is False and lb.strict_flow:
            logger.warning(
                "  basic.pyroMassSourceEnthalpy: false injects the pyrolysis gas "
                "into the continuity WITHOUT its birth enthalpy: the induced "
                "volumetric flushing then cools the pore gas artificially "
                "(~5 W on the 688 K macro-TGA leg, report §26). Reproducing the "
                "archived §22 _drho digits is the only reason to set this."
            )
        # Stefan-flow surface outflow: RETIRED — any value raises and names why.
        # Measured out, not rejected on taste: it moves the SAME physics as the
        # volume-source projection (flow field identical to 6 significant figures,
        # te10/te50/te90/char within 0.12-0.28 %, against an OF gap of +5.2 % on
        # te50 at 688 K), its magnitude cannot reach that gap (volatile efflux
        # 0.01141 m/s = 0.057 lu against a 0.05 lu inlet), and its premise
        # drho*V = rho*u*A_exit does not hold here: `solid` has a gradient ONLY in
        # the surface layer, so the interior gas takes the isotropic fallback. The
        # NEED stays real; the CARRIER is unchosen.
        stefan = basic.get("stefanFlow")
        stefan_v = basic.get("stefanFlowVelocity")
        for key, val in (("stefanFlow", stefan), ("stefanFlowVelocity", stefan_v)):
            if val is None:
                continue
            raise ValueError(
                f"basic.{key} was retired. It gave the newborn pyrolysis gas an "
                f"outward velocity (u = drho/|grad solid|) so it would leave the "
                f"particle kinematically, which is OF's Stefan flow / blowing. It "
                f"measured out: the flow field is unchanged to 6 significant figures "
                f"and the anchors move 0.12-0.28 %, against an OF gap of +5.2 % on "
                f"te50 at 688 K; its outlet-area premise does not hold on this "
                f"geometry (solid has a gradient only in the surface layer, so the "
                f"interior gas takes the isotropic fallback). Gas expulsion is still a "
                f"real requirement, but its carrier is not chosen. Drop the key; the "
                f"measurement is in tests/docs/experiments/"
                f"gas_expulsion_carrier_2026-10-12.md."
            )
        # An explicit key OVERRIDES the constructor default, so `false` is the escape
        # hatch that reproduces the bare (pre-adjudication) behaviour.
        if drag_comp is not None:
            if not drag_comp:
                # The darcy-high drag lane ARMS the drag-seed compensation ITSELF
                # (arm_darcy_high_lane -> set_drag_seed_compensation(True)), so an
                # explicit `false` disagrees with it. WHICH wins is decided by runner
                # order, and the two declaring keys are armed at DIFFERENT stages:
                #   porousMedia.model          -> armed BEFORE this pin => PIN wins  (BARE)
                #   initialCondition.solid.<z> -> armed AFTER  this pin => LANE wins (DERIVED)
                lane_keys = _darcy_high_declarations(config)
                lane_armed = (
                    getattr(lb, "poro_model", None) == PORO_MODEL.DARCY_HIGH
                )
                pm_declared = "porousMedia.model" in lane_keys
                ic_declared = any(
                    k.startswith("initialCondition.") for k in lane_keys
                )
                if lane_keys or lane_armed:
                    if lane_keys:
                        declared = ", ".join(lane_keys)
                    else:
                        declared = (
                            "the darcy-high porous model already armed on this solver"
                        )
                    if ic_declared and pm_declared:
                        effective = (
                            "the initial-condition fill arms the lane AGAIN after "
                            "this pin is applied, so the DERIVED convention runs "
                            "in the end and this pin is discarded"
                        )
                    elif ic_declared:
                        effective = (
                            "the lane arms itself AFTER this pin, so the lane WINS "
                            "and this pin is DISCARDED: the effective convention "
                            "is DERIVED (the drag acts on the derived physical "
                            "velocity)"
                        )
                    else:
                        effective = (
                            "the lane is armed BEFORE this pin, so THIS pin WINS: "
                            "the effective convention is BARE (the drag acts on the "
                            "seed-polarized raw moment, not on the derived physical "
                            "velocity the darcy-high lane assumes)"
                        )
                    logger.warning(
                        "  basic.dragSeedCompensation: false CONFLICTS with the "
                        f"darcy-high drag lane declared by {declared}: the lane "
                        "arms the drag-seed compensation itself "
                        "(arm_darcy_high_lane -> set_drag_seed_compensation(True)) "
                        "so the two keys disagree about the drag convention.  "
                        f"Runner order: {effective}.  Fix: drop "
                        "basic.dragSeedCompensation so the lane arms it, or set "
                        "basic.dragSeedCompensation: true."
                    )
                else:
                    logger.warning(
                        "  basic.dragSeedCompensation: false pins the bare drag "
                        "convention (drag acts on the seed-polarized raw moment): "
                        "measured on the h300 tube this leaves a 10 % density hole "
                        "inside the porous sphere and on-axis v_z spikes "
                        "(+/-0.055 LU at the particle edges). Reproducing "
                        "pre- archived digits is the only reason to "
                        "set this."
                    )
            lb.set_drag_seed_compensation(bool(drag_comp))
            logger.info(f"  drag seed compensation: {bool(drag_comp)}")
        if wall_proj is not None:
            if not wall_proj:
                logger.warning(
                    "  basic.wallMassProjection: false pins the raw NEES wall "
                    "stamp, whose H-sum mismatch drains the domain linearly "
                    "with the Darcy number (-31 %/8k steps at dc=1.0). "
                    "Reproducing pre- archived digits is the only "
                    "reason to set this."
                )
            lb.set_wall_mass_projection(bool(wall_proj))
            logger.info(f"  wall mass projection: {bool(wall_proj)}")
        hint = None
        if (config.get("module", {}) or {}).get("chemistry"):
            # Strict flow always consumes drho (no switch); SLBM still needs the
            # compressible arm to see it.
            if lb.streaming_model == STREAMING_MODEL.SLBM:
                if lb.eos != FLUID_STATE_EQUATION.COMPRESSIBLE:
                    hint = ("the legacy SLBM kernel consumes drho only under "
                            "flowProperties.eos: idealGas")
            # else: the volumetric BGK/MRT kernels inject drho already
        if hint:
            logger.warning(
                "  chemistry writes a gas-phase mass source (drho) that this "
                "path never consumes: the volatiles do not enter the flow's "
                f"continuity, so the pellet cannot push its own gases. {hint}."
            )
    # The exact-exponential Darcy integrator stays a per-leg opt-in: an unset key is
    # the archived algebraic map and says so, while an explicit `true` warns — it is
    # the right tool for the beta > 2 sign-flip region but re-baselines every drag
    # number on that leg (scripts/experiments/ax_drag_beta_census.py names the zones).
    if hasattr(lb, "set_drag_exact_integrator") and lb.strict_flow:
        if darcy_exp is None:
            logger.info(
                "  exact-exponential Darcy integrator: "
                f"{bool(lb._drag_exact_expint)} "
                "(basic.darcyExactIntegrator unset = the algebraic implicit drag "
                "solve, the archived map; opt-in `true` composes with "
                "dragSeedCompensation at radial rate beta*f)")
        elif bool(darcy_exp):
            logger.warning(
                "  basic.darcyExactIntegrator: true integrates the linear Darcy "
                "drag exactly over the step, whose ACTUAL one-step momentum map "
                "is exp(-beta) in (0,1] — the archived algebraic solve realizes "
                "the Padé factor (1-beta/2)/(1+beta/2), negative once beta > 2 "
                "(reflected, not damped; period-2). Opt this in per leg when your "
                "porous zones flip (scripts/experiments/ax_drag_beta_census.py); "
                "know that it re-baselines that leg's drag numbers and that it "
                "does NOT cure the high-Darcy velocity-convention wall "
                "(the lambda_R=30 bare lane still NaNs).")
    # Gas capacity book (`basic.fluidCapacityVolumetric`): OpenFOAM weights the GAS
    # side of the exchange by the porosity (volPyrolysis.C:1305, rho_g*Cp_g*phi);
    # the two live consumers (capacity, derived diffusivity) are `ti.static`-gated
    # on one flag and must move together. The solid side needs no factor: cp_s*rhos
    # is already per total volume.
    #
    # Applied at FUNCTION level on purpose. It used to sit inside the ax branch
    # above, so on 2D/3D the key only produced "axisymmetric-only ... ignored";
    # after the formats grew the setter the key became a `hasattr`-true SILENT
    # no-op instead (measured 2026-11-15: two 30 s park6 arms differing only in
    # this flag were bit-identical, TS_surface 506.50 K both, because the loader
    # never called the setter).
    cap_vol = basic.get("fluidCapacityVolumetric")
    if cap_vol is not None:
        if not hasattr(lb, "set_fluid_capacity_volumetric"):
            raise ValueError(
                "basic.fluidCapacityVolumetric needs a solver with "
                "set_fluid_capacity_volumetric (LBM_ax/_io.py, and "
                "common/_shared_io.py for 2D/3D). This solver has neither: "
                "drop the key."
            )
        lb.set_fluid_capacity_volumetric(bool(cap_vol))
        logger.info(
            "  gas capacity volume book: %s (%s)",
            "pore volume eps = 1 - solid" if bool(cap_vol)
            else "whole cell (archived)",
            "OF weights the gas capacity by phi (volPyrolysis.C:1305)"
            if bool(cap_vol) else "archived default",
        )
    else:
        # The key is defaulted per format (ax ON, 2D/3D OFF), and on a case with a
        # porous solid that difference is worth real degrees: with c_f << c_s the
        # LTNE exchange flux scales with c_f, so the ax ON default hands the solid
        # 1/eps = 2.5x less heat per step at eps = 0.4. Measured 2026-11-15 on the
        # canonical 3 mm pellet: TS_center @20 s was 519.05 K (ax default) vs
        # 625.86 K (ax with the key OFF) vs 644.25 K (3D default) -- 107 K of the
        # 125 K headline gap came from neither leg declaring the key. R16 forbids
        # silent fallbacks, so say it out loud instead of inheriting.
        _raw_solids = (config.get("initialCondition") or {}).get("solid") or []
        # `initialCondition.solid` is a MAPPING keyed by zone name in every config
        # in this repo (`solid: {particle: {zone: ..., porosity: 0.4}}`); the list
        # shape is accepted too because the hand-built dictionaries in tests use it.
        _zones = _raw_solids.values() if isinstance(_raw_solids, dict) else _raw_solids
        _porous = any(
            isinstance(zone, dict) and 0.0 < float(zone.get("porosity", 0.0)) < 1.0
            for zone in _zones
        )
        if _porous:
            logger.warning(
                "  basic.fluidCapacityVolumetric is not declared while the case has "
                "a porous solid zone: the gas capacity book falls back to the "
                "per-format default (LBM_ax: pore volume, ON; 2D/3D: whole cell, "
                "OFF). On a cross-format pair that default alone moved a canonical "
                "pellet by 107 K (2026-11-15). Declare the key on BOTH legs."
            )
    if (drag_comp is None and wall_proj is None
            and darcy_exp is None
            and pyro_ent is None):
        # An ALL-KEYS-ABSENT config is not a no-op short-circuit: the two drag closures
        # have different constructor defaults, so always report the effective state.
        if hasattr(lb, "set_drag_seed_compensation") and lb.strict_flow:
            logger.info(
                "  drag seed compensation: "
                f"{bool(lb._drag_seed_compensation)} "
                "(basic.dragSeedCompensation unset = constructor default, OFF)")
            logger.info(
                "  wall mass projection: "
                f"{bool(lb._wall_mass_projection)} "
                "(basic.wallMassProjection unset = constructor default, ON)")
        return
    if not hasattr(lb, "set_drag_seed_compensation"):
        logger.warning(
            "  basic.dragSeedCompensation / wallMassProjection / "
            "darcyExactIntegrator are axisymmetric-only keys and have no "
            "effect on this solver — ignored"
        )
        return
    if darcy_exp is not None:
        lb.set_drag_exact_integrator(bool(darcy_exp))
        logger.info(f"  exact-exponential Darcy integrator: {bool(darcy_exp)}")
    # dragSeedCompensation / wallMassProjection application happens in the pyro block above.


def _load_specie_thermodynamic(specie, thermodynamicProperty, lb, logger):
    """Load single species thermodynamic properties (capacity, enthalpy, NASA7, polynomial)."""
    if thermodynamicProperty is None:
        return
    thermodynamicType = thermodynamicProperty.get("type")
    if thermodynamicType == "constant":
        unit = _specie_unit(thermodynamicProperty.get("unit", "mole-based"))
        capa = thermodynamicProperty.get("capacity")
        lb.set_specie_capacity(specie, capa, unit)
        enthalpy = thermodynamicProperty.get("enthalpy")
        lb.set_specie_enthalpy(specie, enthalpy, unit)
    elif thermodynamicType == "NASA7":
        Trange = thermodynamicProperty.get("Trange")
        data = thermodynamicProperty.get("data")
        lb.set_specie_NASA7(specie, Trange, data)
    elif thermodynamicType == "polynomial":
        data = thermodynamicProperty.get("data")
        unit = _specie_unit(thermodynamicProperty.get("unit", "mole-based"))
        lb.set_specie_capacity_poly(specie, data, unit)
    else:
        raise ValueError(
            f"Unknown thermodynamic type for species {specie}: "
            f"{thermodynamicType!r}; use constant | NASA7 | polynomial"
        )


def _load_specie_conductivity(specie, condProperty, lb, logger):
    """Load single species thermal conductivity."""
    if condProperty is None:
        return
    condType = condProperty.get("type")
    if condType == "constant":
        cond = condProperty.get("value")
        lb.set_specie_conductivity(specie, cond)
    elif condType == "polynomial":
        poly = condProperty.get("data")
        lb.set_specie_conductivity_poly(specie, poly)
    else:
        # The sibling loaders raise on an unknown type; this one used to drop the section.
        raise ValueError(
            f"species {specie!r} conductivity.type {condType!r} unknown — "
            "use constant | polynomial"
        )


def _load_specie_diffusitivity(specie, diffProperty, lb, logger):
    """Load single species diffusivity."""
    if diffProperty is None:
        return
    if not isinstance(diffProperty, dict):
        raise ValueError(
            f"species {specie!r}: diffusitivity must be a mapping with a type key"
        )
    unknown = set(diffProperty) - {"type", "value", "Sc", "Tref"}
    if unknown:
        raise ValueError(
            f"species {specie!r}: diffusitivity has unknown keys {sorted(unknown)}; "
            "use type | value | Sc | Tref"
        )
    diffType = diffProperty.get("type")
    if diffType == "constant":
        diff = diffProperty.get("value")
        if diff is None:
            raise ValueError(
                f"species {specie!r}: diffusitivity.value is required for type=constant"
            )
        lb.set_specie_diff(specie, diff)
    elif diffType == "Schmidt":
        Sch = diffProperty.get("Sc")
        if Sch is None:
            raise ValueError(
                f"species {specie!r}: diffusitivity.Sc is required for type=Schmidt"
            )
        # Tref resolves the one nu the single D is built from (D = nu(Tref)/Sc); a
        # record without one raises loudly (R16, no silent nu).
        supports_tref = bool(getattr(lb, "_species_schmidt_capable", False))
        if supports_tref:
            lb.set_specie_diff_Schmidt(
                specie, Sch, Tref=diffProperty.get("Tref")
            )
        else:
            if diffProperty.get("Tref") is not None:
                raise ValueError(
                    f"species {specie!r}: diffusitivity.Tref is only used by "
                    "the LBM_ax species-viscosity channel; the 2D/3D Schmidt "
                    "path resolves nu from the species' own viscosity record"
                )
            lb.set_specie_diff_Schmidt(specie, Sch)
    else:
        raise ValueError(
            f"Unknown species {specie} diffusitivity.type: {diffType!r}; "
            "use constant | Schmidt"
        )


def _load_specie_viscosity(specie, viscosityProperty, lb, logger):
    """Load single species viscosity (kinematic unless ``dynamic: true``).

    ``type: constant`` = constant KINEMATIC nu [m²/s]. ``type: sutherland`` =
    ``As*T**1.5/(T+Ts)``, KINEMATIC [m²/s] by default and DYNAMIC [Pa·s] when
    ``dynamic: true`` (the OpenFOAM ``transport: sutherland`` basis). Exactly one
    basis per record; ``Tref`` [K] is needed for ``diffusitivity.type: Schmidt``
    when the record is not constant.
    """
    if viscosityProperty is None:
        return
    if not isinstance(viscosityProperty, dict):
        raise ValueError(
            f"species {specie!r}: viscosity must be a mapping with a type key"
        )
    unknown = set(viscosityProperty) - {"type", "value", "As", "Ts", "Tref", "dynamic"}
    if unknown:
        raise ValueError(
            f"species {specie!r}: viscosity has unknown keys {sorted(unknown)}; "
            "use type | value | As | Ts | Tref | dynamic"
        )
    viscosityType = viscosityProperty.get("type")
    dynamic = bool(viscosityProperty.get("dynamic", False))
    Tref = viscosityProperty.get("Tref")
    if viscosityType == "constant":
        if dynamic:
            raise ValueError(
                f"species {specie!r}: viscosity.type=constant is KINEMATIC "
                "(nu [m^2/s]); dynamic: true is only valid for type=sutherland "
                "(where As/Ts give dynamic mu [Pa s]) — refusing to guess "
                "which basis the value is in"
            )
        value = viscosityProperty.get("value")
        if value is None:
            raise ValueError(
                f"species {specie!r}: viscosity.value is required for type=constant"
            )
        lb.set_specie_viscosity(specie, value)
    elif viscosityType == "sutherland":
        As = viscosityProperty.get("As")
        Ts = viscosityProperty.get("Ts")
        if As is None or Ts is None:
            raise ValueError(
                f"species {specie!r}: viscosity.As and viscosity.Ts are required "
                "for type=sutherland"
            )
        if bool(getattr(lb, "_species_schmidt_capable", False)):
            lb.set_specie_viscosity_sutherland(
                specie, [As, Ts], Tref=Tref, dynamic=dynamic
            )
        else:
            if Tref is not None or dynamic:
                raise ValueError(
                    f"species {specie!r}: viscosity.Tref / viscosity.dynamic "
                    "are only used by the LBM_ax species-viscosity channel "
                    "(dynamic As/Ts in Pa s, Schmidt at Tref)"
                )
            lb.set_specie_viscosity_sutherland(specie, [As, Ts])
    else:
        raise ValueError(
            f"Unknown species {specie} viscosity.type: {viscosityType!r}; "
            "use constant | sutherland"
        )


def _specie_unit(value):
    """Map a ``mole*`` / ``mass*`` prefix onto ``SPECIE_UNIT``; else raise.

    ``_UNIT_ABSENT`` (the caller found no ``unit`` key) means: apply NO molar
    conversion. It maps to ``SPECIE_UNIT.MOLE`` because that enum value IS the
    "no conversion" branch -- it is NOT a claim that the quantity is molar.
    """
    if value is _UNIT_ABSENT:
        return SPECIE_UNIT.MOLE
    if value.startswith("mole"):
        return SPECIE_UNIT.MOLE
    if value.startswith("mass"):
        return SPECIE_UNIT.MASS
    raise ValueError(
        f"Unknown reaction unit: {value!r}; use mole-based | mass-based"
    )


def _load_input_species(chemicalProperties, lb, isThermal, logger):
    """``chemicalProperties.species`` for ``type: input`` (one entry per phase)."""
    species = chemicalProperties.get("species")
    if species is None:
        return
    for specie in species:
        logger.info(f"Specie {specie} loading...")
        entry = species[specie]
        composition = entry.get("composition")
        mmass = entry.get("molemass", 0.0)
        if mmass == 0.0 and composition is not None:
            for key, value in composition.items():
                mmass += value * MOLEMASS[key]
        state = entry.get("state", entry.get("type", "fluid"))

        if state == "fluid":
            lb.add_species(specie, fixed=False, molar_mass=mmass)
            _load_specie_viscosity(specie, entry.get("viscosity"), lb, logger)
            _load_specie_diffusitivity(specie, entry.get("diffusitivity"), lb, logger)
            if isThermal:
                _load_specie_thermodynamic(specie, entry.get("thermodynamic"), lb, logger)
                _load_specie_conductivity(specie, entry.get("conductivity"), lb, logger)

        elif state == "solid":
            lb.add_species(specie, fixed=True, molar_mass=mmass, is_solid=True)
            if isThermal:
                _load_specie_thermodynamic(specie, entry.get("thermodynamic"), lb, logger)
                _load_specie_conductivity(specie, entry.get("conductivity"), lb, logger)
        else:
            # A missing species is a broken case, not a degraded one: it used to be a
            # warning plus a silent skip, and the run only blew up later.
            raise ValueError(
                f"Specie {specie!r} state {state!r} not valid — use fluid | solid"
            )


def _load_solid_mixture_species_properties(chemicalProperties, lb, logger):
    """Load mass-based solid cp/k from each species' ``thermal`` mapping.

    thermalPropertiesSolid selects ``capacity/conductivity: mixture``.
    """
    species = chemicalProperties.get("species") or {}
    cp_map = {}
    cond_map = {}
    # 固相物种完全没写 ``thermal`` 时不能当没看见：mixture 的两个加权平均都从
    # 物种构造缺省取值（capacity_m -> 100 J/(kgK)、conductivity -> 1.0 W/(mK)），只要该
    # 物种带质量，固相 cp/k 就会被这两个数字静默污染（OI-24，2026-11-24）。零质量物种
    # （park6 的 moisture 在干燥反应起跳前）是合法用法，所以按质量在运行期判：
    # ``assert_unmapped_solid_species_empty``。
    solid_names = []
    for name, entry in species.items():
        state = entry.get("state", entry.get("type", "fluid"))
        thermal = entry.get("thermal")
        if state == "solid":
            solid_names.append(name)
        if thermal is None:
            continue
        if state != "solid":
            raise ValueError(
                f"chemicalProperties.species.{name}.thermal is only valid for state: solid"
            )
        unknown = set(thermal) - {"capacity", "conductivity"}
        if unknown:
            raise ValueError(
                f"chemicalProperties.species.{name}.thermal has unknown keys: "
                f"{sorted(unknown)}; use capacity and/or conductivity"
            )
        if "capacity" in thermal:
            value = float(thermal["capacity"])
            if value <= 0.0:
                raise ValueError(
                    f"chemicalProperties.species.{name}.thermal.capacity must be > 0"
                )
            cp_map[name] = value
        if "conductivity" in thermal:
            value = float(thermal["conductivity"])
            if value <= 0.0:
                raise ValueError(
                    f"chemicalProperties.species.{name}.thermal.conductivity must be > 0"
                )
            cond_map[name] = value
    tps = lb
    # ax keeps the model on flat attributes (``TS_capacity_model``); 2D/3D keep it on
    # the TS config object. Both are read here so the "is the mixture book active?"
    # guard works on every format that accepts the map (R13 parity).
    ts = getattr(tps, "TS", None)
    capacity_model = getattr(tps, "TS_capacity_model", None)
    if capacity_model is None:
        capacity_model = getattr(ts, "capacity_model", None)
    cond_model = getattr(tps, "TS_cond_model", None)
    if cond_model is None:
        cond_model = getattr(ts, "conductivity_model", None)
    cp_active = capacity_model == THERMO_MODEL.MIXTURE
    cond_active = cond_model == CONDUCTIVITY_MODEL.MIXTURE
    if cp_map and not cp_active:
        raise ValueError(
            "chemicalProperties.species.<name>.thermal.capacity requires "
            "thermalPropertiesSolid.capacity.type=mixture"
        )
    if cond_map and not cond_active:
        raise ValueError(
            "chemicalProperties.species.<name>.thermal.conductivity requires "
            "thermalPropertiesSolid.conductivity.type=mixture"
        )
    # 表里没有的固相物种（完全没写 thermal，或只写了半张）不能留在物种构造缺省上：
    # 2D/3D 的 MIXTURE 分支直接读 specie.cond / specie.capa，缺省是 1.0 W/(mK) 与
    # 100 J/(kgK)，比木料 0.2046 大 5 倍、比 char 0.0936 大 10 倍，而且不报错（OI-24，
    # 2026-11-24：3D park6 配置里的 moisture 就停在这种状态）。ax 的 _rebuild_fix_props
    # 早就按「表里没有 -> 场级 TS_conductivity / TS_capacity」回落（LBM_ax/_io.py:2087-
    # 2092 的 docstring 写明了）；这里补同一道算术让三格式一致（R13），并用点名 WARNING
    # 把回落写进日志（R16：不许静默猜默认值）。
    filled = []
    for name in solid_names:
        if cp_active and name not in cp_map:
            value = getattr(ts, "cm", getattr(tps, "TS_capacity", None))
            if value is not None:
                cp_map[name] = float(value)
                filled.append("%s capacity=%.6g" % (name, float(value)))
        if cond_active and name not in cond_map:
            value = getattr(ts, "cond", getattr(tps, "TS_conductivity", None))
            if value is not None:
                cond_map[name] = float(value)
                filled.append("%s conductivity=%.6g" % (name, float(value)))
    if filled:
        logger.warning(
            "solid species with no thermal table fall back to the field-level value "
            "(same rule as LBM_ax): %s. Add chemicalProperties.species.<name>.thermal "
            "{capacity, conductivity} if such a species should have its own value.",
            "; ".join(filled),
        )
    lb._solid_mixture_fallback = tuple(filled)
    if cp_map:
        lb.set_solid_cp_species(cp_map)
        logger.info(f"  solid mixture species capacity [J/kgK]: {cp_map}")
    if cond_map:
        lb.set_solid_cond_species(cond_map)
        logger.info(f"  solid mixture species conductivity [W/mK]: {cond_map}")

def _load_input_reactions(chemicalProperties, lb, logger):
    """``chemicalProperties.reactions`` for ``type: input``."""
    reactions = chemicalProperties.get("reactions")
    if reactions is None:
        return
    for reaction in reactions:
        name = reaction.get("name")
        coefRate = reaction["rate-constant"]
        dH = reaction.get("deltaH", None)
        fixDH = dH is not None
        if dH is None:
            dH = 0.0
        # An ABSENT `unit` key means the J/kg convention: the analytical path books
        # deltaH as J/kg regardless, so no molar conversion applies. `_UNIT_ABSENT`
        # keeps "no key" distinguishable from an explicit `unit: mole-based`.
        unit_key = reaction.get("unit", _UNIT_ABSENT)
        unit = _specie_unit(unit_key)
        kinetics_str = reaction.get("kinetics", "mole-based")
        # `elementary` = 基元多反应物动力学（浓度折叠 + 摩尔化学计量），隐含 mole 浓度单位
        # （A in (m³/mol)^(n-1)/s，Ea J/mol）；其余 kinetics 串走 _specie_unit 的拼写校验。
        elementary = kinetics_str.lower() == "elementary"
        kinetics_unit = SPECIE_UNIT.MOLE if elementary else _specie_unit(kinetics_str)
        # R16 (D10 的姊妹): the active rate law always multiplies phi in kg/m^3, so an
        # EXPLICIT `kinetics: mole-based` on a non-elementary reaction would be read
        # as a molar rate constant and mis-scale by one power of M per order --
        # silently, because `kinetics_unit` is consumed only by `_lmh_ads`. Refuse it
        # and name the two supported spellings. An ABSENT key stays silent: it is the
        # archive default and means "the archive's mass-based law".
        if (
            reaction.get("kinetics") is not None
            and not elementary
            and kinetics_unit == SPECIE_UNIT.MOLE
        ):
            raise ValueError(
                f"chemicalProperties.reactions[{name!r}]: kinetics: "
                f"{kinetics_str!r} asks for a MOLAR rate constant, but the active "
                "rate law multiplies the reactant potential in kg/m^3 (and only the "
                "LMH adsorption branch reads the molar basis), so a molar A would be "
                "off by one power of the molar mass per reaction order. Use "
                "'kinetics: mass-based' for a kg/m^3 rate law, or "
                "'kinetics: elementary' for a molar elementary law."
            )
        # 化学量纲：活性路径（update_dS 解析积分）不消费 unit，fixDH=True 的 deltaH
        # 一律按 J/kg 入账，mole-based 意图的数值会差 ×M。R16 (D10): 默认 unit 是归档 J/kg
        # 约定，故省略 unit 保持静默；显式 `unit: mole-based` + deltaH 必须失败（warning
        # 无法审计）。
        if fixDH and unit_key is not _UNIT_ABSENT and unit == SPECIE_UNIT.MOLE:
            raise ValueError(
                f"chemicalProperties.reactions[{name!r}]: deltaH={dH} is declared "
                "unit: mole-based, but the active analytical path books deltaH as "
                "J/kg regardless, so a J/mol value errs by xM. Convert deltaH to "
                "J/kg (or drop 'unit' to accept the J/kg convention), or drop "
                "deltaH to use the species-enthalpy path (fixDH=False)."
            )
        # float(): an integer A above 2**31 reaches Taichi as an i32 literal and
        # fails at kernel compile; the value is exact in float64 (see
        # common/_shared_io.py for the same coercion on the archive path).
        lb.add_reaction(
            reaction["equation"],
            float(coefRate["A"]),
            float(coefRate["Ea"]),
            float(coefRate["b"]),
            name=name,
            fixDH=fixDH,
            deltaH=dH,
            unit=unit,
            kinetics_unit=kinetics_unit,
            elementary=elementary,
        )


def load_chemical_properties(config, lb, isChemical, isThermal, logger):
    """Load chemical properties: species, thermodynamics, reactions."""
    diffusion_form = species_diffusion_form(config)
    if not isChemical:
        if diffusion_form in MASS_FRACTION_FORMS:
            raise ValueError(
                "chemicalProperties.diffusionForm=mass_fraction requires isChemical=True"
            )
        return
    chemicalProperties = config.get("chemicalProperties")
    if chemicalProperties is None:
        # Enabled chemistry used to be dropped here in silence — no species, no
        # reactions, no warning — so ``chemistry: true`` without a section ran as a
        # plain non-reactive case. The module flag is an explicit request: refuse it.
        raise ValueError(
            "module.chemistry=true requires a 'chemicalProperties' section "
            "(species + type); remove the flag or add the section."
        )

    # mass_fraction_porous consumes prescribed porous fields built at
    # init_simulation time (after solid IC loading); stage the parameters here.
    if diffusion_form == "mass_fraction_porous":
        lb._porous_config_request = dict(chemicalProperties.get("porous") or {})

    logger.info("Chemistry module loading...")
    chemicalType = chemicalProperties.get("type")

    chem_delay = chemicalProperties.get("delay", 0)
    lb.set_chemistry_delay(chem_delay)

    chem_subcycle = chemicalProperties.get("subcycle", 1)
    lb.set_chemistry_subcycle(chem_subcycle)
    if chem_subcycle > 1:
        logger.info(f"  Chemistry subcycle: every {chem_subcycle} steps")

    # Front-limited drying (P-M8, audit 5.257): the drying rate is scaled by
    # 1/(1 + depth/L) so the latent sink follows a vapour front from the exchange
    # surface inward instead of acting volumetrically. Absent key = bitwise baseline.
    moisture_front = chemicalProperties.get("moistureFrontLength")
    if moisture_front is not None:
        setter = getattr(lb, "set_moisture_front_length", None)
        if not callable(setter):
            raise ValueError(
                "chemicalProperties.moistureFrontLength is wired for LBM_ax only: "
                f"{type(lb).__name__} has no set_moisture_front_length()"
            )
        setter(moisture_front)
        logger.info(
            f"  Moisture front length: {float(moisture_front):.6g} m "
            "(rate x 1/(1+depth/L) on the drying reaction)")

    # Per-phase per-step reaction-temperature cap (K); 0 = uncapped (default,
    # energy-conserving). The legacy ±5 K/step clamp discarded reaction enthalpy.
    heat_cap_k = chemicalProperties.get("heatCapK", 0)
    if hasattr(lb, "reactions") and lb.reactions is not None:
        lb.reactions.set_heat_cap_k(heat_cap_k)
    if heat_cap_k > 0:
        logger.info(f"  Reaction-heat cap: {heat_cap_k} K/step (energy NOT conserved)")
    else:
        logger.info("  Reaction-heat cap: off (energy-conserving)")

    if chemicalType == "cantera":
        logger.info("Cantera loading...")
        cantera_file = config["chemicalProperties"]["path"]
        lb.load_cantera(cantera_file)
        logger.info("Cantera loaded.")
    elif chemicalType == "input":
        # Extracted verbatim (audit/R12 complexity split: the loops pushed the loader past CC=30).
        _load_input_species(chemicalProperties, lb, isThermal, logger)
        if isThermal and hasattr(lb, "set_solid_cp_species"):
            _load_solid_mixture_species_properties(chemicalProperties, lb, logger)
        _load_input_reactions(chemicalProperties, lb, logger)

    else:
        logger.warning(
            f"Chemical type {chemicalType} of chemicalProperties not valid. "
            "The valid type: cantera|input"
        )

    if chemicalType in ("input", "cantera"):
        inert_specie = chemicalProperties.get("inertSpecie")
        if inert_specie is not None:
            lb.set_inert_specie(inert_specie)
        closure = chemicalProperties.get("inertSpeciesClosure", "off")
        if closure in (True, "on", "residual"):
            closure = True
        elif closure in (False, "off"):
            closure = False
        else:
            raise ValueError(
                "chemicalProperties.inertSpeciesClosure: use off (default) or "
                f"on/residual; got {closure!r}"
            )
        if closure:
            setter = getattr(lb, "set_inert_closure", None)
            if callable(setter):
                setter(True)
            else:
                raise ValueError(
                    "chemicalProperties.inertSpeciesClosure=on is implemented for "
                    "the axisymmetric format only"
                )
        setter = getattr(lb, "set_species_diffusion_form", None)
        if callable(setter):
            setter(diffusion_form)
        elif diffusion_form in MASS_FRACTION_FORMS:
            raise ValueError(
                "chemicalProperties.diffusionForm=mass_fraction requires "
                "solver.set_species_diffusion_form(form)"
            )

    # Cross-section gates: they need BOTH flowProperties and chemicalProperties, and
    # the loader runs flowProperties first, so the setters can only arm — the load
    # fails loudly here instead of running with a zero/degenerate viscosity (R16).
    if chemicalType in ("input", "cantera"):
        validate_mixture = getattr(lb, "validate_viscosity_mixture", None)
        if callable(validate_mixture):
            validate_mixture()
        validate_eucken = getattr(lb, "validate_eucken", None)
        if callable(validate_eucken):
            validate_eucken()


def finalize_solid_gas_interface(lb, logger) -> None:
    """`solidInteriorTemperature: wallBC` 的**延迟校验**（必须在 boundaryCondition 之后调）。

    `wallBC` 把内部固相钉在 r=R 面的热边界值
    (`bc_TF_val[1]`)。若那一面不是 fixedValue（ramp 已被 `_load_thermal_bc`
    折成 fixedValue + ramps 条目），`bc_TF_val[1]` 就是一个没人更新的陈旧数
    —— 锥会被静默钉在 Trange 下限。所以在这里拒绝，而不是让它跑成一条
    看起来正常、其实温度边界没生效的腿。
    """
    if not getattr(lb, "_solid_gas_ts_from_wall", False):
        return
    if not getattr(lb, "temperature", 0):
        # 温度模块关掉时整条链路是惰性的（内核在 `ti.static(temperature)` 里），
        # 掩膜/流场类脚本正是这么加载的，不能因此拒载。
        return
    bc_tf = getattr(lb, "bc_TF", None)
    if bc_tf is None:
        return
    if int(bc_tf[1]) != int(BC.fixedValue):
        raise ValueError(
            "flowProperties.solidInteriorTemperature: wallBC copies the "
            "r=R wall's thermal BC value into every solid>=1 cell, so that face "
            f"must be fixedValue (or ramp, which loads as fixedValue); it is "
            f"bc_TF[1]={int(bc_tf[1])}. Give boundaryCondition.right.thermalFluid a "
            "fixedValue/ramp value, or drop solidInteriorTemperature."
        )
    logger.info(
        "Solid/gas interface: solid>=1 cells take the r=R wall thermal BC "
        f"(T_ref = {float(bc_tf[1]):.3f} normalised) as their temperature"
    )


def _face_tangent_layout(lb, face_idx):
    """(tangent_shape, normal_axis) of one BC face, read off the solver itself.

    Read from the solver's own ``v_bc_profile[face]`` field so the loader never
    re-derives a geometry convention that could drift:
    LBM_ax: ``(nr,)``, only the axial faces (2 = z=0 inlet, 3 = z=L) carry one;
    2D: 4 faces, 0/1 x-normal tangential (ny, nz), 2/3 y-normal (nx, nz);
    3D: 6 faces, 0/1 (ny, nz), 2/3 (nx, nz), 4/5 (nx, ny). ``normal_axis`` is
    None for LBM_ax (there is no singleton axis to insert).
    """
    fields = getattr(lb, "v_bc_profile", None)
    if fields is None:
        raise ValueError(
            "flow.velocityProfile needs a solver carrying per-cell "
            "v_bc_profile fields (LBM2D/LBM3D/LBM_ax have them; this "
            "solver does not)"
        )
    n_faces = len(fields)
    shape = tuple(int(d) for d in fields[face_idx].shape)
    if getattr(lb, "r_field", None) is not None:
        # LBM_ax: only the axial faces admit a velocity profile.
        if face_idx not in (2, 3):
            raise ValueError(
                f"boundaryCondition face {face_idx}.flow.velocityProfile: "
                "the axisymmetric solver supports a profile only on the "
                "axial faces (down = z=0 inlet, up = z=L); faces 0/1 are "
                "the symmetry axis and the wall"
            )
        return shape, None
    if n_faces == 4:
        normal = 0 if face_idx < 2 else 1
    elif n_faces == 6:
        normal = 0 if face_idx < 2 else (1 if face_idx < 4 else 2)
    else:
        raise ValueError(
            f"flow.velocityProfile: unexpected v_bc_profile layout "
            f"({n_faces} faces)"
        )
    tangent = tuple(d for a, d in enumerate(shape) if a != normal)
    return tangent, normal


def _install_velocity_profile(lb, face_idx, face, spec, v_lu):
    """Compile a ``velocityProfile`` spec and install it on one face.

    ``v_lu`` is the face velocity already in lattice units; the multiplier scales
    every component, and the array is reshaped into the solver's field layout.
    """
    setter = getattr(lb, "set_v_bc_profile", None)
    if not callable(setter):
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: solver "
            f"{type(lb).__name__} has no set_v_bc_profile()"
        )
    # v_bc_profile is a 3-component field on every solver; LBM_ax carries no v_BC
    # field and arrives here with 2 components.
    vv = [float(c) for c in v_lu]
    if len(vv) > 3:
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: velocity has "
            f"{len(vv)} components (max 3)"
        )
    vv = vv + [0.0] * (3 - len(vv))
    tangent, normal = _face_tangent_layout(lb, face_idx)
    # LBM_ax's tangential grid IS the radius, so `parabolic` takes the pipe form
    # (1-t^2, ring-weighted); Cartesian faces span a duct and take 6t(1-t).
    kind = "pipe" if getattr(lb, "r_field", None) is not None else "channel"
    mult = parse_profile_multipliers(spec, tangent, face=face, kind=kind)
    arr = mult[..., None] * np.asarray(vv, dtype=np.float64)
    if normal is not None:
        arr = np.expand_dims(arr, axis=normal)
    setter(face_idx, np.ascontiguousarray(arr, dtype=np.float32))


def _load_flow_bc(i, bc_flow, lb, face="?", units="lattice"):
    """Load flow boundary condition for one face.

    The *only* place a ``boundaryCondition.<face>.flow.type`` string turns into
    solver state, and it must never degrade silently. Two fuzz findings are hard
    errors now: an unrecognised type (the typo ``wal`` for ``wall``) used to fall
    through every ``elif`` and leave the face at the constructor default (the case
    ran with ``u_max ~ 7e-9`` and zero warnings), and a missing per-type field
    surfaced as a bare ``KeyError`` naming a dict key instead of the face.
    """
    if not isinstance(bc_flow, dict):
        raise ValueError(
            f"boundaryCondition.{face}.flow must be a mapping with a 'type' key, "
            f"got {type(bc_flow).__name__}"
        )
    btype = bc_flow.get("type")
    if btype is None:
        raise ValueError(f"boundaryCondition.{face}.flow.type is missing")
    if btype not in FLOW_BC_TYPES:
        # 拼写错误若静默退化成 wall 会零告警：显式拒绝，并列出全部合法值。
        raise ValueError(
            f"boundaryCondition.{face}.flow.type={btype!r} is not a valid flow "
            f"boundary type; use one of: {', '.join(FLOW_BC_TYPES)}"
        )

    def _need(key):
        val = bc_flow.get(key)
        if val is None:
            raise ValueError(
                f"boundaryCondition.{face}.flow.{key} is required for "
                f"flow.type={btype!r}"
            )
        return val

    if bc_flow.get("velocityProfile") is not None and btype != "inlet":
        # A profile on a wall/outlet face would be read by nobody.
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile requires "
            f"flow.type=inlet (got {btype!r})"
        )

    if btype == "inlet":
        v = list(_need("velocity"))
        if units == "si":
            # basic.units: si — yaml 速度为物理量 [m/s]，按本文件 DX/DT 换算成格子单位
            # 再进 v_BC（内核零接触，LU 印章与 lattice 模式下同值 ⇒ 逐位一致）。
            v = si_velocity_to_lattice(v, lb.dx, lb.dt)
        # 2D 手写配置常写 2 分量速度而 v_BC 是 3 分量场，故补零（超长报错，不静默截断）；
        # 桩求解器（loader 单测）无 v_BC，直通记录。
        v_bc = getattr(lb, "v_BC", None)
        if v_bc is not None:
            n_comp = int(v_bc[i].n)
            if len(v) > n_comp:
                raise ValueError(
                    f"boundaryCondition.{face}.flow.velocity has {len(v)} "
                    f"components; solver v_BC has {n_comp}"
                )
            v = v + [0.0] * (n_comp - len(v))
        lb.set_BC(i, BC_FLOW.inlet)
        lb.set_v_BC_value(i, v)
        prof = bc_flow.get("velocityProfile")
        if prof is not None:
            _install_velocity_profile(lb, i, face, prof, v)
        rho = bc_flow.get("rho")
        if rho:
            lb.set_rho_BC_value(i, rho)
    elif btype in ("outlet", "outlet_pressure"):
        rho = bc_flow.get("rho", 1.0)
        lb.set_BC(i, BC_FLOW.outlet)
        lb.set_rho_BC_value(i, rho)
    elif btype == "inlet_flowrate":
        F = _need("flowrate")
        lb.set_BC(i, BC_FLOW.inlet_flow)
        lb.set_flow_BC_value(i, F)
        rho = bc_flow.get("rho", 1)
        if rho:
            lb.set_rho_BC_value(i, rho)
    elif btype == "wall":
        lb.set_BC(i, BC_FLOW.wall)
    elif btype == "outlet_convective":
        lb.set_BC(i, BC_FLOW.outlet_convective)
        uconv = bc_flow.get("uconv")
        if uconv:
            if units == "si":
                uconv = si_velocity_to_lattice([uconv], lb.dx, lb.dt)[0]
            lb.set_uconv_BC_value(i, float(uconv))
        rho = bc_flow.get("rho", 1)
        if rho:
            lb.set_rho_BC_value(i, rho)
    elif btype == "symmetric":
        lb.set_BC(i, BC_FLOW.symmetric)
    elif btype == "periodic":
        lb.set_BC(i, BC_FLOW.periodic)
    elif btype == "axis":
        # 轴对称 r=0 面（镜面反射）。Cartesian 2D/3D 没有几何轴，静默接受会让面停在默认
        # BC 上，故显式拒绝；LBM_ax 的 set_BC 本就强制 face 0 为 axis。
        if not (getattr(lb, "r_field", None) is not None):
            raise ValueError(
                f"boundaryCondition.{face}.flow.type='axis' is only meaningful "
                "for the axisymmetric solver (basic.dimension: 2 with "
                "basic.axisym: true)"
            )
        lb.set_BC(i, BC_FLOW.axis)
