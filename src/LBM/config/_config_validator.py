"""Config validation -- YAML config validation functions for LBM CLI.

``validate_config()`` is the entry point; the ``_validate_*`` helpers cover one
config section each.
"""
import glob
import os

import click

from ..util.path import safe_rmtree
from ._species_diffusion import species_diffusion_form
from ._velocity_profile import validate_profile_spec
from ._vtk_cadence import vtk_cadence_advice

# Section validators

def _validate_thermal_section(config: dict, section_name: str, errors: list, warnings: list):
    """Validate a thermalProperties[Fluid|Solid] section."""
    section = config.get(section_name)
    if section is None:
        errors.append(f"  '{section_name}' not found (required when module.temperature=True)")
        return

    cond = section.get("conductivity")
    is_fluid = "Fluid" in section_name
    if cond is None:
        errors.append(f"  '{section_name}.conductivity' missing")
    else:
        ct = cond.get("type")
        # `eucken` is ax-only (k from species viscosity + NASA7 cp); solids have no such channel.
        valid_cond = (
            ("constant", "polynomial", "mixture", "eucken")
            if is_fluid else ("constant", "polynomial", "mixture")
        )
        if ct is None:
            errors.append(f"  '{section_name}.conductivity.type' missing")
        elif ct not in valid_cond:
            errors.append(
                f"  '{section_name}.conductivity.type'={ct!r} unrecognized "
                f"(expected: {', '.join(valid_cond)})"
            )
        elif ct == "eucken" and (section.get("capacity") or {}).get("type") != "NASA7":
            errors.append(
                f"  '{section_name}.conductivity.type=eucken requires "
                f"'{section_name}.capacity.type'=NASA7 (Cv = cp - R)"
            )
        elif ct == "constant" and cond.get("value") is None:
            errors.append(f"  '{section_name}.conductivity.value' missing for type=constant")
        _VALID_CONDUCTIVITY_KEYS = frozenset({"type", "value", "data"})
        unknown_cond_keys = set(cond.keys()) - _VALID_CONDUCTIVITY_KEYS
        for k in sorted(unknown_cond_keys):
            warnings.append(f"  '{section_name}.conductivity.{k}' unrecognized (expected: type, value, data)")

    cap = section.get("capacity")
    if cap is None:
        errors.append(f"  '{section_name}.capacity' missing")
    else:
        cpt = cap.get("type")
        if cpt is None:
            errors.append(f"  '{section_name}.capacity.type' missing")
        elif cpt not in ("constant", "polynomial", "NASA7", "mixture"):
            warnings.append(f"  '{section_name}.capacity.type'={cpt!r} unrecognized")
        elif cpt == "constant" and cap.get("value") is None:
            errors.append(f"  '{section_name}.capacity.value' missing for type=constant")
        _VALID_CAPACITY_KEYS = frozenset({"type", "value", "data", "Trange"})
        unknown_cap_keys = set(cap.keys()) - _VALID_CAPACITY_KEYS
        for k in sorted(unknown_cap_keys):
            warnings.append(f"  '{section_name}.capacity.{k}' unrecognized (expected: type, value, data, Trange)")

    thermalDiff = section.get("thermalDiff")
    if thermalDiff is not None:
        td_type = thermalDiff.get("type")
        # Prandtl 仅 fluid 有 loader 分支（solid 无 → 运行期 ValueError），词表按节分派
        valid_td = ("constant", "Prandtl", "derived") if "Fluid" in section_name else ("constant", "derived")
        if td_type not in valid_td:
            errors.append(
                f"  '{section_name}.thermalDiff.type'={td_type!r} unrecognized "
                f"(expected: {', '.join(valid_td)})"
            )

    if section_name.endswith("Solid"):
        interface_conductance = section.get("interfaceConductance")
        if interface_conductance is not None and interface_conductance not in (
            "gas",
            "series",
        ):
            errors.append(
                f"  '{section_name}.interfaceConductance'={interface_conductance!r} "
                "unrecognized (expected: gas (default: gas-side half-cell only) | "
                "series (adds the solid-side half-cell resistance))"
            )

def _validate_boundary_conditions(
    bc: dict, dim: int, errors: list, warnings: list, source_path=None
):
    """Validate boundary conditions section.

    ``flow.type`` must be one the loader implements: it used to be a *warning*,
    and a typo (``inlet`` -> ``inelt``) silently produced a wall while
    ``--check-config`` exited 0.  The valid set is ``LBM.app._FLOW_BC_TYPES``.
    """
    from ..util.flag import FLOW_BC_TYPES
    from ._bc_throughflow import (
        baseline_key,
        inlet_sign_advice,
        inlet_throughflow_advice,
        load_baseline,
    )

    boundaryName = ["left", "right", "down", "up", "forward", "back"]
    boundaryNum = 4 if dim == 2 else 6
    valid_flow_types = set(FLOW_BC_TYPES)

    expected_faces = set(boundaryName[:boundaryNum])
    actual_faces = set(bc.keys())
    missing = expected_faces - actual_faces
    extra = actual_faces - expected_faces
    for f in sorted(missing):
        errors.append(f"  boundaryCondition.{f} missing (required for {dim}D)")
    for f in sorted(extra):
        warnings.append(f"  boundaryCondition.{f} unexpected (only {boundaryNum} faces for {dim}D)")

    for i in range(boundaryNum):
        name = boundaryName[i]
        face_bc = bc.get(name)
        if face_bc is None:
            continue
        if not isinstance(face_bc, dict):
            errors.append(f"  boundaryCondition.{name} must be a mapping")
            continue
        flow = face_bc.get("flow")
        if flow is None:
            errors.append(f"  boundaryCondition.{name}.flow missing")
        elif not isinstance(flow, dict):
            errors.append(f"  boundaryCondition.{name}.flow must be a mapping")
        else:
            ft = flow.get("type")
            if ft is None:
                errors.append(f"  boundaryCondition.{name}.flow.type missing")
            elif ft not in valid_flow_types:
                errors.append(
                    f"  boundaryCondition.{name}.flow.type={ft!r} unrecognized "
                    f"(expected: {', '.join(sorted(valid_flow_types))})"
                )
            elif ft in ("inlet", "outlet", "outlet_pressure", "inlet_flowrate"):
                if ft == "inlet" and flow.get("velocity") is None:
                    errors.append(f"  boundaryCondition.{name}.flow.velocity missing for type=inlet")
                elif ft == "inlet" and dim == 3:
                    advice = inlet_throughflow_advice(name, flow.get("velocity"))
                    if advice is not None:
                        key = baseline_key(source_path)
                        if key is not None and key in load_baseline():
                            warnings.append(f"  {advice} (legacy config, listed in the baseline)")
                        elif key is None:
                            warnings.append(
                                f"  {advice} (source path unknown: the corpus gate "
                                "tests/misc/test_bc_throughflow.py enforces the baseline)"
                            )
                        else:
                            errors.append(f"  {advice}")
                    # Sign of the normal component: never legitimate, never baselined.
                    sign = inlet_sign_advice(name, flow.get("velocity"))
                    if sign is not None:
                        errors.append(f"  {sign}")
                if ft == "inlet_flowrate" and flow.get("flowrate") is None:
                    errors.append(f"  boundaryCondition.{name}.flow.flowrate missing for type=inlet_flowrate")
                # outlet / outlet_pressure rho is optional -- the loader defaults to
                # 1.0, so a missing rho is NOT an error.
                # velocityProfile: form-checked here, shape checks at load time.
            prof = flow.get("velocityProfile")
            if prof is not None:
                if ft != "inlet":
                    errors.append(
                        f"  boundaryCondition.{name}.flow.velocityProfile "
                        f"requires type=inlet (got {ft!r})"
                    )
                else:
                    for err in validate_profile_spec(prof):
                        errors.append(
                            f"  boundaryCondition.{name}.flow.velocityProfile: {err}"
                        )

def _validate_initial_condition(config: dict, errors: list, warnings: list, n_comp: int = 0):
    """Validate initialCondition section against module flags."""
    ic = config.get("initialCondition")
    if ic is None:
        errors.append("  'initialCondition' section missing")
        return
    if "flow" in ic:
        flow = ic["flow"]
        if "velocity" in flow:
            vel = flow["velocity"]
            n_exp = min(n_comp, 3) if n_comp > 0 else 3
            if len(vel) < n_exp:
                warnings.append(f"  initialCondition.flow.velocity has {len(vel)} components, expected at least {n_exp}")

def _validate_species_thermodynamic(sp_name: str, sp_cfg: dict, errors: list, warnings: list):
    """Validate a single species' thermodynamic section."""
    thermo = sp_cfg.get("thermodynamic")
    if thermo is None:
        return
    tt = thermo.get("type")
    if tt is None:
        errors.append(f"  chemicalProperties.species.{sp_name}.thermodynamic.type missing")
    elif tt not in ("constant", "NASA7", "polynomial"):
        warnings.append(f"  chemicalProperties.species.{sp_name}.thermodynamic.type={tt!r} unrecognized")
    elif tt == "constant":
        if thermo.get("capacity") is None:
            errors.append(f"  chemicalProperties.species.{sp_name}.thermodynamic.capacity missing for type=constant")

def _validate_species_diffusitivity(sp_name: str, sp_cfg: dict, errors: list, warnings: list):
    """Validate a single species' diffusitivity section."""
    diff = sp_cfg.get("diffusitivity")
    if diff is None:
        return
    dt = diff.get("type")
    if dt is None:
        errors.append(f"  chemicalProperties.species.{sp_name}.diffusitivity.type missing")
    elif dt not in ("constant", "Schmidt"):
        warnings.append(f"  chemicalProperties.species.{sp_name}.diffusitivity.type={dt!r} unrecognized")

def _validate_species_viscosity(sp_name: str, sp_cfg: dict, errors: list, warnings: list):
    """Validate a single species' viscosity section."""
    visc = sp_cfg.get("viscosity")
    if visc is None:
        return
    vt = visc.get("type")
    if vt is None:
        errors.append(f"  chemicalProperties.species.{sp_name}.viscosity.type missing")
    elif vt not in ("constant", "sutherland"):
        warnings.append(f"  chemicalProperties.species.{sp_name}.viscosity.type={vt!r} unrecognized")

def _validate_mixture_thermal_without_chemistry(config: dict, errors: list):
    """Refuse `module.chemistry: false` with a mixture-only thermal transport model.

    `capacity.type: NASA7` / `conductivity.type: eucken|mixture` are evaluated from the
    species database, which is only loaded for `module.chemistry: true`. With chemistry
    off nothing supplies cp/k, and the run does not fail: measured on the park6 ax twin
    with chemistry switched off, `TS_surface` stayed frozen at 305 K for 0.5 s while the
    reported gas maximum ran to **965.9 K** at a 783 K wall (the same case with chemistry
    on gives 783.00 K). That is silent nonsense (R16), so name the keys here.
    """
    bad = []
    for block, capacity_types, conductivity_types in (
        ("thermalPropertiesFluid", ("NASA7", "mixture"), ("eucken", "mixture")),
        #
        # The solid block has the same dependency: `capacity.type: mixture` averages the
        # solid species' cp and `conductivity.type: mixture` their k, both read from the
        # same species database.  The smoke test that motivated this guard reported the
        # SOLID field frozen (`TS_surface` stuck at 305 K), so checking only the fluid
        # block would have left the very field that failed unguarded.
        ("thermalPropertiesSolid", ("NASA7", "mixture"), ("eucken", "mixture")),
    ):
        props = config.get(block) or {}
        capacity = (props.get("capacity") or {}).get("type")
        conductivity = (props.get("conductivity") or {}).get("type")
        if capacity in capacity_types:
            bad.append(f"{block}.capacity.type={capacity!r}")
        if conductivity in conductivity_types:
            bad.append(f"{block}.conductivity.type={conductivity!r}")
    if not bad:
        return
    errors.append(
        "  'module.chemistry: false' with a mixture-only thermal model: "
        + ", ".join(bad)
        + " is evaluated from the species database, which is only loaded when "
        "'module.chemistry: true'. With chemistry off nothing supplies cp/k and the "
        "temperature field is garbage rather than an error (measured: solid frozen at "
        "305 K while the gas maximum reached 965.9 K at a 783 K wall). Either keep "
        "'module.chemistry: true', or give thermalPropertiesFluid/thermalPropertiesSolid "
        "capacity/conductivity a model that does not need the mixture (constant/polynomial)."
    )


def _validate_porosity_evolution_without_chemistry(config: dict, errors: list):
    """Refuse `module.chemistry: false` with `porosityEvolution: true`.

    The porosity-evolution book writes the solid density through
    `lb.set_porosity_evolution`, which requires a FIX species tagged `is_solid=True`
    (``src/LBM/common/_evolution_udf.py:73``); that species only exists when the
    chemistry module is on.  Measured on the park6 3D twin with chemistry switched off:
    the loader raises ``ValueError: porosityEvolution: no FIX species tagged
    is_solid=True`` after the geometry has been built, i.e. deep inside the run rather
    than at validation.  The ax branch happens to survive the same config, which makes
    the asymmetry worse (a pair can look runnable on one side only), so refuse it here
    for both formats and name the two keys.
    """
    if (config.get("module") or {}).get("chemistry") is not False:
        return
    particle = (((config.get("initialCondition") or {}).get("solid") or {}).get("particle") or {})
    if particle.get("porosityEvolution") is not True:
        return
    errors.append(
        "  'module.chemistry: false' with 'initialCondition.solid.particle.porosityEvolution: "
        "true': the porosity-evolution book needs a FIX species tagged is_solid=True, which "
        "is only created when chemistry is on (3D raises 'porosityEvolution: no FIX species "
        "tagged is_solid=True' after the geometry is built; ax silently proceeds, so the two "
        "sides of a pair disagree about whether the case is runnable). Either keep "
        "'module.chemistry: true', or set 'porosityEvolution: false' on both sides of the pair."
    )


def _validate_chemical_section(config: dict, errors: list, warnings: list):
    """Validate chemicalProperties section (species + reactions + thermodynamics).

    Self-contained on the module flag: a config that never asked for chemistry is
    never blamed for a missing section, and the loader emits the same error for
    the same combination -- both paths must agree.
    """
    chem = config.get("chemicalProperties")
    if chem is None:
        if (config.get("module") or {}).get("chemistry") is True:
            errors.append(
                "  module.chemistry=true requires a 'chemicalProperties' section "
                "(species + type)"
            )
        return
    if not isinstance(chem, dict):
        # Type guard only: ``validate_config`` runs ``species_diffusion_form`` first
        # and reports a non-mapping section there; returning keeps one error.
        return
    ct = chem.get("type")
    if ct is None:
        errors.append("  chemicalProperties.type missing (expected 'cantera' or 'input')")
        return
    if ct not in ("cantera", "input"):
        warnings.append(f"  chemicalProperties.type={ct!r} unrecognized (expected 'cantera' or 'input')")
        return
    if ct == "input":
        species = chem.get("species")
        if species is None:
            errors.append("  chemicalProperties.species missing for type=input")
            return
        for sp_name, sp_cfg in species.items():
            _validate_species_thermodynamic(sp_name, sp_cfg, errors, warnings)
            _validate_species_diffusitivity(sp_name, sp_cfg, errors, warnings)
            _validate_species_viscosity(sp_name, sp_cfg, errors, warnings)
    closure = chem.get("inertSpeciesClosure", "off")
    if closure not in ("off", "on", "residual", True, False):
        errors.append(
            "  chemicalProperties.inertSpeciesClosure must be off/on/residual"
        )
    if closure in ("on", "residual", True) and not chem.get("inertSpecie"):
        errors.append(
            "  chemicalProperties.inertSpeciesClosure requires inertSpecie"
        )

def _validate_steady_state_section(config: dict, errors: list, warnings: list):
    """Validate the steadyState section (optional)."""
    ss = config.get("steadyState")
    if ss is None:
        return
    enable = ss.get("enabled", False)
    if not isinstance(enable, bool):
        errors.append("  steadyState.enabled must be a bool (true/false)")
    check_interval = ss.get("checkInterval", 0.1)
    if not isinstance(check_interval, (int, float)) or check_interval <= 0:
        errors.append("  steadyState.checkInterval must be a positive number")
    vel_tol = ss.get("velocityTolerance", 1e-6)
    if not isinstance(vel_tol, (int, float)) or vel_tol <= 0:
        errors.append("  steadyState.velocityTolerance must be a positive number")
    temp_tol = ss.get("temperatureTolerance", 0.01)
    if not isinstance(temp_tol, (int, float)) or temp_tol <= 0:
        errors.append("  steadyState.temperatureTolerance must be a positive number")

def _categorize_by_section(items: list) -> dict:
    """Build a section-by-section category dict from a list of error/warning strings."""
    cat: dict[str, list] = {}
    for msg in items:
        parts = msg.lstrip().lstrip("'").split(".") if msg.startswith("  ") else msg.split(".")
        section = parts[0] if parts else "other"
        cat.setdefault(section, []).append(msg)
    return cat

def _format_section_table(err_cat: dict, warn_cat: dict) -> str:
    """Format categorized errors and warnings into a human-readable table."""
    lines: list[str] = []
    all_sections = sorted(set(list(err_cat.keys()) + list(warn_cat.keys())))
    if all_sections:
        lines.append("  " + "-" * 60)
        lines.append(f"  {'Section':<30} {'Errors':>8} {'Warnings':>10}")
        lines.append("  " + "-" * 60)
        for s in all_sections:
            e_count = len(err_cat.get(s, []))
            w_count = len(warn_cat.get(s, []))
            lines.append(f"  {s:<30} {e_count:>8} {w_count:>10}")
        lines.append("  " + "-" * 60)
    return "\n".join(lines)


def _validate_basic_section(config: dict, errors: list, warnings: list):
    """Validate the basic section (dimension/name/streaming/precision)."""
    from ..util.flag import PRECISION_TYPES

    basic = config.get("basic")
    if basic is None:
        errors.append("  'basic' section missing")
        return
    if basic.get("dimension") is None:
        errors.append("  basic.dimension missing")
    if basic.get("name") is None:
        errors.append("  basic.name missing")
    streaming = basic.get("streaming", "")
    if streaming and streaming.lower() not in (
        "ab", "ab-pattern",
        "aa", "aa-pattern",
        "slbm", "simplified",
    ):
        warnings.append(f"  basic.streaming={streaming!r} unrecognized")
    # precision: the loader rejects an unknown value (no f32 fallback), so this mirrors it.
    precision = basic.get("precision")
    if precision is not None and str(precision).strip().lower() not in PRECISION_TYPES:
        errors.append(
            f"  basic.precision={precision!r} unsupported (expected one of "
            + ", ".join(PRECISION_TYPES)
            + ")"
        )
    # AA wall closure: the solver setter rejects anything but these two, but a
    # --check-config run must catch it before the solver exists.
    aa_wall = basic.get("aaWallClosure")
    if aa_wall is not None and str(aa_wall).strip().lower() not in ("nee", "nebb"):
        errors.append(
            f"  basic.aaWallClosure={aa_wall!r} unsupported (expected nee | nebb)"
        )

def _validate_core_control_sections(config: dict, errors: list):
    """Validate spaceControl/timeControl/outputControl required keys.

    Also checks the values the loader divides by (DX, DT) and the geometry
    extents: ``DX: 0`` used to reach ``round(X/dx)`` and blow up.
    """
    sc = config.get("spaceControl")
    if sc is None:
        errors.append("  'spaceControl' section missing")
    else:
        geom = sc.get("geometry")
        if geom is None:
            errors.append("  spaceControl.geometry missing")
        elif isinstance(geom, (list, tuple)):
            if len(geom) < 2:
                errors.append(
                    f"  spaceControl.geometry needs at least [Lx, Ly], got {len(geom)} entry/entries"
                )
            for idx, val in enumerate(geom):
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    errors.append(f"  spaceControl.geometry[{idx}] must be a number, got {val!r}")
                elif val <= 0:
                    errors.append(f"  spaceControl.geometry[{idx}] must be positive, got {val!r}")
        else:
            errors.append("  spaceControl.geometry must be a list of physical extents")
        dx = sc.get("DX")
        if dx is None:
            errors.append("  spaceControl.DX missing")
        elif not isinstance(dx, (int, float)) or isinstance(dx, bool):
            errors.append(f"  spaceControl.DX must be a number, got {dx!r}")
        elif not (dx > 0):
            errors.append(f"  spaceControl.DX must be positive, got {dx!r}")

    tc = config.get("timeControl")
    if tc is None:
        errors.append("  'timeControl' section missing")
    else:
        dt = tc.get("DT")
        if dt is None:
            errors.append("  timeControl.DT missing")
        elif not isinstance(dt, (int, float)) or isinstance(dt, bool):
            errors.append(f"  timeControl.DT must be a number, got {dt!r}")
        elif not (dt > 0):
            errors.append(f"  timeControl.DT must be positive, got {dt!r}")
        if tc.get("endTime") is None:
            errors.append("  timeControl.endTime missing")

    oc = config.get("outputControl")
    if oc is None:
        errors.append("  'outputControl' section missing")
    else:
        if oc.get("log") is None:
            errors.append("  outputControl.log missing")
        if oc.get("vtk") is None:
            errors.append("  outputControl.vtk missing")
        if oc.get("snapshot") is None:
            errors.append("  outputControl.snapshot missing")
        else:
            vtk = oc.get("vtk") or {}
            path = vtk.get("path")
            if vtk.get("clear") and isinstance(path, str):
                norm = os.path.normpath(path)
                if norm in ("", ".", "..") or ".." in norm.replace("\\", "/").split("/"):
                    errors.append(
                        f"  outputControl.vtk.path={path!r} with clear: true would delete "
                        "a directory outside the run directory"
                    )

def _validate_flow_properties(config: dict, errors: list, warnings: list):
    """Validate flowProperties.viscosity (scalar shorthand or typed dict)."""
    fp = config.get("flowProperties")
    if fp is None:
        errors.append("  'flowProperties' section missing")
        return
    visc = fp.get("viscosity")
    if visc is None:
        errors.append("  flowProperties.viscosity missing")
    elif isinstance(visc, (int, float)):
        # scalar shorthand: viscosity: 0.01 == {type: constant, value: 0.01}
        pass
    else:
        vt = visc.get("type")
        if vt is None:
            errors.append("  flowProperties.viscosity.type missing")
        elif vt not in ("constant", "sutherland", "mixture"):
            warnings.append(f"  flowProperties.viscosity.type={vt!r} unrecognized")

def _validate_module_sections(config: dict, module: dict, errors: list, warnings: list):
    """Dispatch module-specific validators (thermal/chemical/radiation/porous)."""
    is_thermal = module.get("temperature", False)
    is_chemical = module.get("chemistry", False)
    if not is_thermal:
        # A 3D run only breaks when something still needs the temperature field: the thermal BC assembly
        # (fixedValue / zeroGradient on boundaryCondition.*.thermalFluid) or a module that acts on T.
        # Flow-only 3D cases with temperature off are legal and run today (e.g. poi3d_*, _vv_sphere_viz),
        # so this must not reject them. When the loader does need the field it dies much later with
        # `AttributeError: ... no attribute 'TF'` (R16: name the key here instead).
        geom = (config.get("spaceControl") or {}).get("geometry")
        bc = config.get("boundaryCondition") or {}
        has_thermal_bc = any(
            isinstance(face, dict) and "thermalFluid" in face for face in bc.values()
        )
        needs_temperature = has_thermal_bc or is_chemical or bool(module.get("radiation", False))
        if isinstance(geom, (list, tuple)) and len(geom) == 3 and needs_temperature:
            errors.append(
                "  'module.temperature: false' is not supported when the case still needs T "
                "(thermal BCs / chemistry / radiation): the TF/TS fields and the thermal BCs are always "
                "allocated in 3D, so the loader has no field to write. Keep "
                "'module.temperature: true', or remove the thermalFluid BCs and the T-driven modules."
            )
    if is_thermal:
        _validate_thermal_section(config, "thermalPropertiesFluid", errors, warnings)
        _validate_thermal_section(config, "thermalPropertiesSolid", errors, warnings)
        if not is_chemical:
            _validate_mixture_thermal_without_chemistry(config, errors)
    _validate_porosity_evolution_without_chemistry(config, errors)
    if is_chemical:
        _validate_chemical_section(config, errors, warnings)
    # radiation/porous module consistency
    if module.get("radiation", False):
        if not is_thermal:
            errors.append(
                "  'module.radiation: true' requires 'module.temperature: true' "
                "(radiation sources act on TS; solver gates radiation on temperature)"
            )
        rad = config.get("radiationProperties")
        if rad is None:
            errors.append(
                "  'module.radiation: true' without a 'radiationProperties' "
                "section — radiation would stay inactive"
            )
        else:
            rad_type = rad.get("type")
            if rad_type not in ("mean_temp", "ramp", "rosseland", "none"):
                errors.append(
                    f"  'radiationProperties.type'={rad_type!r} unrecognized "
                    "(expected: mean_temp, ramp, rosseland, none)"
                )
            mode = rad.get("surfaceAreaMode")
            if mode is not None and mode not in (
                "volumetricSV", "analyticSphere", "strictGeometry",
                "axialCylinderShell",
            ):
                errors.append(
                    f"  'radiationProperties.surfaceAreaMode'={mode!r} unrecognized "
                    "(expected: volumetricSV, analyticSphere, strictGeometry, "
                    "axialCylinderShell)"
                )
            # deposition flag: surface | band.  Same contract as the build-time
            # `_resolve_radiation_deposition`, so --check-config catches a typo.
            deposition = rad.get("deposition")
            if deposition is not None and deposition not in ("surface", "band"):
                errors.append(
                    f"  'radiationProperties.deposition'={deposition!r} unrecognized "
                    "(expected: surface | band)"
                )
            elif deposition != "band":
                stray = [k for k in (
                    "bandThickness", "bandAbsorption", "bandPasses",
                    "bandVolumeWeighting", "bandSupport", "bandSdfMode",
                    "bandSdfSub", "bandReemission", "gasAbsorbedFraction",
                ) if k in rad]
                if stray:
                    errors.append(
                        "  'radiationProperties."
                        + " / ".join(stray)
                        + "' only mean something with "
                        "'radiationProperties.deposition: band'"
                    )
            else:
                if rad_type == "rosseland":
                    errors.append(
                        "  'radiationProperties.deposition: band' cannot be combined "
                        "with type: rosseland (the Rosseland model owns the solid "
                        "diffusivity, not the surface source)"
                    )
                for key in ("bandThickness", "bandAbsorption"):
                    if key in rad:
                        try:
                            value = float(rad[key])
                        except (TypeError, ValueError):
                            errors.append(
                                f"  'radiationProperties.{key}' must be a number, "
                                f"got {rad[key]!r}"
                            )
                            continue
                        if not value > 0.0:
                            errors.append(
                                f"  'radiationProperties.{key}' must be > 0, "
                                f"got {value!r}"
                            )
                # bandPasses counts TRAVERSALS of the border layer, so its floor is
                # 1, not 0 (a typo would fall through to the 1.0 default).
                if "bandPasses" in rad:
                    try:
                        passes = float(rad["bandPasses"])
                    except (TypeError, ValueError):
                        errors.append(
                            "  'radiationProperties.bandPasses' must be a number "
                            f"(traversals of the border layer, >= 1), "
                            f"got {rad['bandPasses']!r}"
                        )
                    else:
                        if not passes >= 1.0:
                            errors.append(
                                "  'radiationProperties.bandPasses' must be >= 1 "
                                f"(1 = single pass), got {passes!r}"
                            )
                weighting = rad.get("bandVolumeWeighting")
                if weighting is not None and weighting not in ("cell", "solid"):
                    errors.append(
                        "  'radiationProperties.bandVolumeWeighting'="
                        f"{weighting!r} unrecognized (expected: cell | solid)"
                    )
                support = rad.get("bandSupport")
                if support is not None and support not in ("shell", "particle"):
                    errors.append(
                        "  'radiationProperties.bandSupport'="
                        f"{support!r} unrecognized (expected: shell | particle)"
                    )
                sdf_mode = rad.get("bandSdfMode")
                if sdf_mode is not None and sdf_mode not in ("mask", "analytic"):
                    errors.append(
                        "  'radiationProperties.bandSdfMode'="
                        f"{sdf_mode!r} unrecognized (expected: mask | analytic)"
                    )
                if "gasAbsorbedFraction" in rad:
                    try:
                        gas_f = float(rad["gasAbsorbedFraction"])
                    except (TypeError, ValueError):
                        errors.append(
                            "  'radiationProperties.gasAbsorbedFraction' must be a "
                            "number in [0, 1] (share of the band power absorbed in "
                            f"the gas phase), got {rad['gasAbsorbedFraction']!r}"
                        )
                    else:
                        if not 0.0 <= gas_f <= 1.0:
                            errors.append(
                                "  'radiationProperties.gasAbsorbedFraction' must "
                                f"lie in [0, 1], got {gas_f!r}"
                            )
                if "bandSdfSub" in rad:
                    try:
                        sub = int(rad["bandSdfSub"])
                    except (TypeError, ValueError):
                        errors.append(
                            "  'radiationProperties.bandSdfSub' must be an integer "
                            f"in [1, 16], got {rad['bandSdfSub']!r}"
                        )
                    else:
                        if not 1 <= sub <= 16:
                            errors.append(
                                "  'radiationProperties.bandSdfSub' must lie in "
                                f"[1, 16], got {sub}"
                            )
    if module.get("porous_media", False):
        ic_solid = (config.get("initialCondition") or {}).get("solid")
        if ic_solid is None:
            warnings.append(
                "  'module.porous_media: true' without "
                "'initialCondition.solid' — no porous region will be loaded"
            )

def _validate_dpm_model(config: dict, errors: list, warnings: list):
    """Static checks for the experimental dpmModel section; the runtime loader
    raises the same class of errors."""
    dpm = config.get("dpmModel")
    if dpm is None:
        return
    if not isinstance(dpm, dict):
        errors.append("  dpmModel: section must be a mapping.")
        return
    if "coupling" in dpm and str(dpm["coupling"]).lower() not in (
            "one-way", "two-way"):
        errors.append(
            f"  dpmModel.coupling={dpm['coupling']!r}: use one-way|two-way.")
    if "wallBC" in dpm and str(dpm["wallBC"]).lower() not in (
            "reflect", "escape", "trap"):
        errors.append(
            f"  dpmModel.wallBC={dpm['wallBC']!r}: use reflect|escape|trap.")
    if "start" in dpm and str(dpm["start"]).lower() not in (
            "after-steady", "with-flow"):
        errors.append(
            f"  dpmModel.start={dpm['start']!r}: use after-steady|with-flow.")
    if config.get("basic", {}).get("dimension", 2) != 2:
        errors.append(
            "  dpmModel: only dimension 2 is wired (DPM2D); "
            "DPM3D wiring is future work.")
    warnings.append(
        "  dpmModel: experimental module (R5) — Python-runner coupling only; "
        "no species/thermal particle coupling yet.")


def _validate_dem_model(config: dict, errors: list, warnings: list):
    """Static checks for the ``demModel`` section.

    The section parser in ``DEM._config`` is the single source of truth
    (R16: unknown keys and unknown enums fail loudly), so the validator simply
    runs it and reports its message; the runtime loader runs the same parser.
    """
    dem = config.get("demModel")
    if dem is None:
        return
    if config.get("dpmModel") is not None:
        errors.append(
            "  demModel and dpmModel are both set: the granular package and the "
            "discrete-phase package write the same momentum slot; keep only one."
        )
    dim = int((config.get("basic") or {}).get("dimension", 2))
    from DEM import initial_particles, parse_dem_model

    try:
        cfg = parse_dem_model(dem, dimension=dim)
        # Building the seed cloud here is what makes "does not fit" a config-time
        # error instead of a run-time surprise (R16).
        initial_particles(cfg)
    except ValueError as exc:
        errors.append(f"  demModel: {exc}")
        return
    warnings.append(
        "  demModel: granular sub-system enabled; the fluid coupling runs one "
        "DEM frame per flow step (two-way adds the reaction to the force slot)."
    )


def _validate_deprecated_sections(config: dict, errors: list):
    """Reject removed/deprecated config sections."""
    if config.get("particleModel") is not None:
        errors.append(
            "  'particleModel' section is deprecated and unsupported: the "
            "LBM.particle module was removed (commit 89d8030, replaced by the "
            "generic porous framework). Remove this section from the config."
        )

def _print_validation_report(errors: list, warnings: list):
    """Print the categorized validation report (or the PASSED line)."""
    err_cat = _categorize_by_section(errors)
    warn_cat = _categorize_by_section(warnings)

    if errors or warnings:
        click.echo("")
        click.echo("Configuration validation report:")
        click.echo("")
        click.echo(_format_section_table(err_cat, warn_cat))
        for s in sorted(err_cat):
            for msg in err_cat[s]:
                click.echo(f"  [ERROR] {msg}")
        for s in sorted(warn_cat):
            for msg in warn_cat[s]:
                click.echo(f"  [WARN]  {msg}")
        click.echo("")
        click.echo(f"  {len(errors)} error(s), {len(warnings)} warning(s)")
    else:
        click.echo("  Configuration validation: PASSED (no errors or warnings)")
    click.echo("")


# Public entry point

def _validate_output_cadence(config: dict, errors: list, warnings: list):
    """`outputControl.vtk.interval` 的口径是物理秒：比整趟 run 还长 = 除 step-0 外永不落场。

    家族从 dt=1 时代继承了 10000/20000/100000，在 DT=1e-3 的腿上那是上万秒；`--check-config`
    必须在开跑前就点出来（R53）。提示函数与语料门共用 `LBM.config._vtk_cadence`。
    """
    tc = config.get("timeControl")
    oc = (config.get("outputControl") or {}).get("vtk") if isinstance(
        config.get("outputControl"), dict) else None
    if not isinstance(tc, dict) or not isinstance(oc, dict):
        return
    dt = tc.get("DT")
    interval = oc.get("interval")
    if dt is None or interval is None:
        return
    run = tc.get("endTime")
    if run is None and tc.get("steps") is not None:
        run = float(tc["steps"]) * float(dt)
    if run is None:
        return
    start = tc.get("startTime", 0) or 0
    advice = vtk_cadence_advice(
        float(interval), float(run) - float(start), float(dt))
    if advice:
        errors.append(f"  {advice}")


def validate_config(config: dict, dim: int = 2, source_path=None) -> int:
    """Validate a parsed LBM config dict, print report, return exit code
    (0 = no errors, 1 = errors)."""
    errors: list[str] = []
    warnings: list[str] = []

    _validate_basic_section(config, errors, warnings)
    try:
        species_diffusion_form(config)
    except ValueError as exc:
        errors.append(f"  {exc}")
    _validate_core_control_sections(config, errors)

    module = config.get("module")
    if module is None:
        errors.append("  'module' section missing")

    _validate_flow_properties(config, errors, warnings)

    bc = config.get("boundaryCondition")
    if bc is None:
        errors.append("  'boundaryCondition' section missing")
    else:
        _validate_boundary_conditions(bc, dim, errors, warnings, source_path=source_path)

    if module:
        _validate_module_sections(config, module, errors, warnings)

    _validate_deprecated_sections(config, errors)
    _validate_dpm_model(config, errors, warnings)
    _validate_dem_model(config, errors, warnings)
    _validate_initial_condition(config, errors, warnings, dim)
    _validate_steady_state_section(config, errors, warnings)
    _validate_output_cadence(config, errors, warnings)

    _print_validation_report(errors, warnings)
    return 1 if errors else 0


def find_latest_pvd(output_dir: str | None = None) -> str | None:
    """Find a .pvd file from a given path or auto-discover in the current directory."""
    search_dir = output_dir or os.getcwd()
    pvd_files = glob.glob(os.path.join(search_dir, "*.pvd"))
    if not pvd_files:
        return None
    pvd_files.sort(key=os.path.getmtime, reverse=True)
    return pvd_files[0]


def launch_visualizer(pvd_path: str | None = None):
    """Launch the PvViewer visualizer for the given or latest .pvd file."""
    if pvd_path is None:
        pvd_path = find_latest_pvd()
    if pvd_path is None:
        click.echo("  No .pvd file found. Run a simulation first or specify --viz-path.")
        return
    from visualization_tool.PvViewer import PvViewer
    viewer = PvViewer(pvd_path)
    viewer.start()


def clean_outputs(target_dir: str | None = None) -> tuple[int, int]:
    """Remove output directories interactively or from target_dir."""
    if target_dir:
        candidates = [target_dir]
    else:
        candidates = [d for d in os.listdir() if os.path.isdir(d) and d not in (".git", ".venv_wsl", "__pycache__")]
    removed = 0
    failed = 0
    for d in candidates:
        path = os.path.join(os.getcwd() if not target_dir else "", d)
        try:
            if os.path.isdir(path):
                # safe_rmtree signals "blocked" with SystemExit, which `except
                # Exception` cannot catch -- `--clean` would die mid-list.
                if not safe_rmtree(path, what="directory"):
                    click.echo(f"  BLOCKED {path}", err=True)
                    failed += 1
                    continue
            else:
                os.remove(path)
            removed += 1
        except Exception as e:
            click.echo(f"  FAIL {path}: {e}", err=True)
            failed += 1
    return removed, failed
