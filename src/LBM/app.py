"""app.py — YAML orchestration for LBM simulation management.

Builds a solver from a normalized config, then delegates execution to
``run/runner.py`` (SimulationRunner). Config-loading functions live in
``_config_loader.py``; CLI/JSON entry points go through the canonical codec.
"""
import ast
import logging
import math
import os
import time
import warnings

import numpy as np
import ruamel.yaml
import ruamel.yaml.comments

from .common._shared_io import _merge_geometry_roles, check_ramp_rate

# Imported for app.py's own use, NOT re-exported: all three are called here, so
# no `noqa: F401` is needed.
from .config._config_loader import (
    _is_string,
    _load_flow_bc,
    si_velocity_to_lattice,
    yaml_units,
)
from .config._vtk_cadence import VTK_INTERVAL_SUPPRESSION, vtk_cadence_advice

# Config-loader symbols are no longer re-exported here; import them from
# ``LBM.config._config_loader``.
from .util.flag import (
    BC,
    PORO_MODEL,
)
from .util.path import safe_rmtree

_SEQ_TYPES = (list, tuple, ruamel.yaml.comments.CommentedSeq)
_STR_TYPES = (str,)


def _as_physical_temperature(value, where):
    """Coerce a declared temperature to float, or raise a named error.

    YAML 1.1 reads ``300e0`` (unsigned exponent) as a string, which would only
    fail deep inside a Taichi field assignment. Name the key here.
    """
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where} = {value!r} is not a number") from exc


def _check_T_in_band(fld, value, where):
    """Reject a declared temperature that normalizes strictly outside the band.

    Policy gate, **not** a mechanism statement: the kernels do NOT clamp the
    normalized temperature -- Trange is a linear map and field values legitimately
    extrapolate outside ``[0, 1]``. An *input* strictly outside the band is almost
    always a band/value typo, and it degrades the band's f32 resolution.

    Bounds are ALLOWED: the corpus parks ambient on ``T_lo`` and ramps on ``T_hi``.
    Only strictly-outside values are rejected -- 0 raises on all 163
    temperature-enabled configs.
    """
    T = _as_physical_temperature(value, where)
    v_ref = float(fld.v_ref)
    v_scale = float(fld.v_scale)
    norm = (T - v_ref) / v_scale
    if norm < 0.0 or norm > 1.0:
        raise ValueError(
            f"{where} = {T} normalizes to {norm:g} for Trange "
            f"[{v_ref}, {v_ref + v_scale}], i.e. strictly outside [0, 1]. "
            "Trange is a linear map and the field may extrapolate outside "
            "it, but a declared input outside the band is almost always a "
            "band/value typo — widen the matching thermalPropertiesFluid/"
            "thermalPropertiesSolid normalize.Trange to cover it, or correct "
            "the temperature."
        )
    return T


def _load_thermal_bc(i, bc, lb, logger, ramps, face="?"):
    """Load thermal BC for one face, returning ramp entries.

    ``face`` is only used to name the config key in ``_check_T_in_band``.
    """
    bcThermalFluid = bc.get("thermalFluid")
    if bcThermalFluid is not None:
        bcType = bcThermalFluid.get("type")
        if bcType == "fixedValue":
            value = _check_T_in_band(
                lb.TF, bcThermalFluid.get("value", 0.0),
                f"boundaryCondition.{face}.thermalFluid.value",
            )
            lb.set_TF_BC(i, BC.fixedValue)
            lb.set_TF_BC_value(i, value)
        elif bcType == "zeroGradient":
            lb.set_TF_BC(i, BC.zeroGradient)
        elif bcType == "periodic":
            lb.set_TF_BC(i, BC.periodic)
        elif bcType == "ramp":
            start_val = _check_T_in_band(
                lb.TF, bcThermalFluid.get("start", 300),
                f"boundaryCondition.{face}.thermalFluid.start",
            )
            rate_val = check_ramp_rate(
                bcThermalFluid.get("rate", 1.0),
                f"boundaryCondition.{face}.thermalFluid.rate",
            )
            end_val = _check_T_in_band(
                lb.TF, bcThermalFluid.get("end", 2000),
                f"boundaryCondition.{face}.thermalFluid.end",
            )
            unit = bcThermalFluid.get("unit", "K/s")
            if unit.startswith("K/min"):
                rate_val /= 60.0
            lb.set_TF_BC(i, BC.fixedValue)
            lb.set_TF_BC_value(i, start_val)
            ramps.append(("TF", i, start_val, rate_val, end_val))
        else:
            raise ValueError(
                    f"BC type {bcType!r} of thermalFluid not valid — use "
                    "fixedValue | zeroGradient | periodic | none | ramp"
                )

    bcThermalSolid = bc.get("thermalSolid")
    if bcThermalSolid is not None:
        bcType = bcThermalSolid.get("type")
        if bcType == "fixedValue":
            value = _check_T_in_band(
                lb.TS, bcThermalSolid.get("value", 0),
                f"boundaryCondition.{face}.thermalSolid.value",
            )
            lb.set_TS_BC(i, BC.fixedValue)
            lb.set_TS_BC_value(i, value)
        elif bcType == "zeroGradient":
            lb.set_TS_BC(i, BC.zeroGradient)
        elif bcType == "periodic":
            lb.set_TS_BC(i, BC.periodic)
        elif bcType == "none":
            pass
        elif bcType == "ramp":
            start_val = _check_T_in_band(
                lb.TS, bcThermalSolid.get("start", 300),
                f"boundaryCondition.{face}.thermalSolid.start",
            )
            rate_val = check_ramp_rate(
                bcThermalSolid.get("rate", 1.0),
                f"boundaryCondition.{face}.thermalSolid.rate",
            )
            end_val = _check_T_in_band(
                lb.TS, bcThermalSolid.get("end", 2000),
                f"boundaryCondition.{face}.thermalSolid.end",
            )
            unit = bcThermalSolid.get("unit", "K/s")
            if unit.startswith("K/min"):
                rate_val /= 60.0
            lb.set_TS_BC(i, BC.fixedValue)
            lb.set_TS_BC_value(i, start_val)
            ramps.append(("TS", i, start_val, rate_val, end_val))
        else:
            raise ValueError(
                    f"BC type {bcType!r} of thermalSolid not valid — use "
                    "fixedValue | zeroGradient | periodic | none | ramp"
                )


def _load_chemical_bc(i, bc, lb, logger):
    bcChemical = bc.get("chemical")
    if bcChemical is not None:
        bcType = bcChemical.get("type")
        if bcType == "fixedValue":
            if getattr(lb, "species_diffusion_form", "concentration") in (
                    "mass_fraction", "mass_fraction_porous"):
                fluid = [sp for sp in lb.species if not sp.fix]
                values = {sp.name: float(bcChemical.get(sp.name, 0.0)) for sp in fluid}
                if (any(not np.isfinite(y) or y < 0.0 or y > 1.0 for y in values.values())
                        or abs(sum(values.values()) - 1.0) > 1e-6):
                    raise ValueError("mass_fraction fixedValue requires finite nonnegative Y summing to one")
                for sp in fluid:
                    lb.set_specie_BC(sp.name, i, BC.fixedValue)
                    lb.set_specie_BC_value(sp.name, i, values[sp.name])
                return
            downgraded = []
            for specie in lb.specieName:
                idx = lb.specieName.index(specie)
                sp = lb.species[idx]
                if sp.isInert:
                    bcSpecie = bcChemical.get(specie, 0)
                    lb.set_specie_BC(specie, i, BC.fixedValue)
                    lb.set_specie_BC_value(specie, i, bcSpecie)
                elif not sp.fix:
                    if specie in bcChemical:
                        lb.set_specie_BC(specie, i, BC.fixedValue)
                        lb.set_specie_BC_value(specie, i, float(bcChemical[specie]))
                    else:
                        lb.set_specie_BC(specie, i, BC.zeroGradient)
                        downgraded.append(specie)
            if downgraded:
                logger.warning(
                    f"chemical fixedValue on face {i}: reactive species "
                    f"{downgraded} fall back to zeroGradient (only listed species "
                    "get a fixed value).  At an inflow face that recirculates the "
                    "domain's own products — the incoming gas carries the interior "
                    "concentration, so net evacuation is ~0.  List them explicitly "
                    "(e.g. `tar: 0.0`) for a clean inflow; the mass_fraction branch "
                    "already defaults unlisted species to 0.0."
                )
        elif bcType == "zeroGradient":
            lb.set_species_BC(i, BC.zeroGradient)
        elif bcType == "periodic":
            lb.set_species_BC(i, BC.periodic)
        elif bcType == "noSlip":
            lb.set_species_BC(i, BC.noSlip)
        else:
            if getattr(lb, "species_diffusion_form", "concentration") in (
                    "mass_fraction", "mass_fraction_porous"):
                raise ValueError(f"Unsupported mass_fraction chemical BC: {bcType!r}")
            raise ValueError(
                f"BC type {bcType!r} of chemical not valid — use "
                "fixedValue | zeroGradient | periodic | noSlip"
            )


_AXIS_FACE_PAIRS_2D = (("left", "right"), ("down", "up"))
_AXIS_FACE_PAIRS_3D = (("left", "right"), ("down", "up"), ("forward", "back"))


def _flow_bc_type(bc_all, face):
    entry = bc_all.get(face)
    if not isinstance(entry, dict):
        return None
    flow = entry.get("flow")
    if not isinstance(flow, dict):
        return None
    return flow.get("type")


def _check_minimum_thickness(bc_all, lb, dim):
    """Reject a 1-cell-thick axis whose two faces are not both periodic.

    A non-periodic face pair needs two *distinct* cells; with one cell both BCs
    land on the same cell and the wall / NEE reconstruction has no in-domain
    neighbour. Measured at 60 steps (ν=1e-3), every case silent: wall+wall
    ρ → 0 (-100 % / -73 %), symmetric+symmetric and inlet+outlet NaN, wall+
    periodic ρ → 0.08. At 2 cells the same setups conserve mass to machine
    precision.
    """
    pairs = _AXIS_FACE_PAIRS_2D if dim == 2 else _AXIS_FACE_PAIRS_3D
    sizes = {
        0: getattr(lb, "nx", None),
        1: getattr(lb, "ny", None),
        2: getattr(lb, "nz", 1),
    }
    axis_names = ("x", "y", "z")
    for ax, (f_lo, f_hi) in enumerate(pairs):
        t_lo = _flow_bc_type(bc_all, f_lo)
        t_hi = _flow_bc_type(bc_all, f_hi)
        if t_lo == "periodic" and t_hi == "periodic":
            continue
        size = sizes.get(ax)
        if size is None:
            continue
        if int(size) < 2:
            raise ValueError(
                f"grid is 1 cell thick along {axis_names[ax]} "
                f"(n{axis_names[ax]}={int(size)}) but faces "
                f"'{f_lo}' ({t_lo}) and '{f_hi}' ({t_hi}) are not both periodic: "
                "the two faces would act on the same cell, and the boundary "
                "reconstruction has no interior neighbour — measured result is "
                "silent mass destruction (ρ→0 or ρ→NaN). Increase the domain "
                "extent / decrease DX, or make both faces periodic."
            )


def load_boundary_conditions(config, lb, dim, isThermal, isChemical, logger):
    """Load boundary conditions, return ramp list.

    Every face is mandatory: a missing ``boundaryCondition.<face>`` used to fall
    back to the constructor's default (a wall) with no message at all.
    """
    ramps = []
    boundaryName = ["left", "right", "down", "up", "forward", "back"]
    boundaryNum = 4 if dim == 2 else 6
    bc_all = config.get("boundaryCondition")
    if bc_all is None:
        raise ValueError("boundaryCondition section missing")

    _check_minimum_thickness(bc_all, lb, dim)

    for i in range(boundaryNum):
        face = boundaryName[i]
        if face not in bc_all:
            raise ValueError(
                f"boundaryCondition.{face} is missing: all {boundaryNum} faces "
                f"are required for {dim}D (got {sorted(bc_all)})"
            )
        bc = bc_all[face]
        if not isinstance(bc, dict):
            raise ValueError(
                f"boundaryCondition.{face} must be a mapping, "
                f"got {type(bc).__name__}"
            )
        bc_flow = bc.get("flow")
        if bc_flow is None:
            raise ValueError(f"boundaryCondition.{face}.flow is missing")
        if dim == 3 and str(bc_flow.get("type", "")).strip().lower() == "inlet":
            from .config._bc_throughflow import inlet_sign_advice, inlet_throughflow_advice

            _advice = inlet_throughflow_advice(face, bc_flow.get("velocity"))
            if _advice is not None:
                logger.error(_advice)
            _sign = inlet_sign_advice(face, bc_flow.get("velocity"))
            if _sign is not None:
                logger.error(_sign)
        _load_flow_bc(i, bc_flow, lb, face, units=yaml_units(config))

        if isThermal:
            _load_thermal_bc(i, bc, lb, logger, ramps, face)

        if isChemical:
            _load_chemical_bc(i, bc, lb, logger)

    return ramps


def _field_mask_shape(lb) -> tuple[int, ...]:
    """Return the numpy shape of solver field masks.

    LBM2D: ``(nx, ny, 1)``; LBM3D: ``(nx, ny, nz)``; LBM_ax: ``(nr, nz)`` (its
    fields are 2-D; the third dimension is the axial cell count, not thickness).
    """
    if hasattr(lb, "r_field"):  # LBM_ax marker
        return (lb.nr, lb.nz)
    return (lb.nx, lb.ny, lb.nz)


def _sphere_geometry_spec(info):
    center = list(info.get("center", [0.0, 0.0, 0.0]))
    center += [0.0] * (3 - len(center))
    return np.asarray(center[:3], dtype=np.float64), float(info["radius"])


_VOLUME_FRACTION_ON = {"true", "analytic", "analytic_sphere", "analyticsphere", "1"}


def _volume_fraction_requested(info) -> bool:
    raw = info.get("volumeFraction", False)
    if isinstance(raw, str):
        return raw.strip().lower().replace("-", "").replace("_", "") in {
            name.replace("_", "") for name in _VOLUME_FRACTION_ON
        }
    return bool(raw)


def _geometry_metrics_requested(info) -> bool:
    raw = info.get("geometryMetrics", False)
    if isinstance(raw, str):
        return raw.strip().lower() in {"true", "1", "yes", "on"}
    return bool(raw) or _volume_fraction_requested(info)


def _apply_analytic_volume_fraction(geo_name, info, lb, logger):
    """Return the analytic sphere occupancy when that specialized path applies.

    A no-op for non-sphere zones so ``volumeFraction: true`` has one uniform
    meaning across LBM2D, LBM_ax and LBM3D: retain the per-cell cut-cell fraction,
    not a binary voxel mask.
    """
    mesh_shape = _field_mask_shape(lb)
    if not _volume_fraction_requested(info):
        return None
    if info.get("type") != "sphere":
        return None
    axisymmetric = hasattr(lb, "r_field")
    if not axisymmetric and mesh_shape[2] <= 1:
        # Planar 2D spheres use the PLIC circle section from StlReader; there is no
        # 2D analytic-volume helper.
        return None
    center, radius = _sphere_geometry_spec(info)
    _validate_analytic_spheres(lb, [(center, radius)])
    from .GEO._volume_fraction import analytic_sphere_occupancy

    alpha, exact, integrated = analytic_sphere_occupancy(
        mesh_shape, float(lb.dx), [(center, radius)], axisymmetric=axisymmetric
    )
    cut = int(np.count_nonzero((alpha > 0.0) & (alpha < 1.0)))
    logger.info(
        f"  analytic volume fraction on {geo_name}: target volume={exact:.9e} m^3, "
        f"integrated={integrated:.9e} m^3, rel residue={integrated / exact - 1.0:+.2e}, "
        f"cut cells={cut}, occupancy range=[{alpha.min():.4f}, {alpha.max():.4f}]"
    )
    return alpha


def _axis_rotation(local_axis, target_axis):
    """Euler angles (degrees) rotating a primitive's local axis onto ``target_axis``.

    ``StlReader.voxel_stl`` applies ``rotate`` as ``Rx·Ry·Rz``, so the angles must
    come from ``seq="xyz"``: ``vectors_to_euler`` defaults to ``seq="zyx"``, whose
    ordering silently left an axis request such as ``[0, 1, 0]`` unturned.
    """
    from .util.math import vectors_to_euler

    with warnings.catch_warnings():
        # scipy warns when the ``xyz`` decomposition is not unique; the rotation it
        # returns is still the requested one (test_geometry_axis_rotation.py).
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
        return vectors_to_euler(local_axis, target_axis, seq="xyz", degrees=True)


def _fibonacci_sphere_markers(radius_lu, spacing_lu):
    n = max(8, int(round(4.0 * np.pi * radius_lu**2 / max(spacing_lu, 1e-6) ** 2)))
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.column_stack([radius_lu * np.sin(phi) * np.cos(theta),
                            radius_lu * np.sin(phi) * np.sin(theta),
                            radius_lu * np.cos(phi)])


def _load_ibm_bodies(config, geo_infos, lb, logger):
    """Enable IBM and generate Lagrangian markers for ``ibm: true`` geometry bodies.

    Config contract:
      - ``basic.ibm: true`` is the single enabling switch (compile-time, must be
        settled before the first ``step()``);
      - a geometry entry with ``ibm: true`` declares an immersed body and is routed
        HERE instead of the STL/solid pipeline (it must not voxel into ``solid``);
      - only ``type: sphere`` is supported; other shapes raise loudly.

    Markers are lattice units derived from physical ``center``/``radius`` via
    ``dx``; spacing defaults to 1 lu. On LBM_ax the body is the surface of
    revolution of the (r, z) circle -- markers with r<0 are dropped.
    """
    from .util.flag import IBM_MODEL

    basic = config.get("basic", {})
    ibm_switch = bool(basic.get("ibm", False))
    bodies = {name: info for name, info in geo_infos.items()
              if isinstance(info, dict) and info.get("ibm", False)}
    if not bodies:
        if ibm_switch:
            logger.warning(
                "basic.ibm=true but no geometry entry has ibm: true — IBM is "
                "enabled with zero markers (harmless no-op, but likely a "
                "config mistake).")
            lb.enable_ibm(IBM_MODEL.DIRECT_FORCING)
        return
    if not ibm_switch:
        names = sorted(bodies)
        raise ValueError(
            f"geometry body(s) {names} declare ibm: true but basic.ibm is not "
            "enabled — add basic.ibm: true (single enabling switch, "
            "compile-time: it must be settled before the first step).")

    dx = float(lb.dx)
    all_markers = []
    for name, info in bodies.items():
        if info.get("type") != "sphere":
            raise ValueError(
                f"geometry '{name}': IBM marker generation supports type: "
                f"sphere only, got {info.get('type')!r}")
        center, radius = _sphere_geometry_spec(info)
        radius_lu = radius / dx
        if radius_lu < 2.0:
            logger.warning(
                f"geometry '{name}': IBM sphere radius {radius_lu:.2f} lu < 2 "
                "(φ4 support diameter) — the diffuse interface cannot resolve "
                "this body; increase the radius or refine DX.")
        spacing = float(info.get("markerSpacing", 1.0))
        center_lu = np.asarray(center, dtype=np.float64) / dx
        if hasattr(lb, "r_field"):
            c_r, c_z = center_lu[0], center_lu[1]
            ph = np.linspace(0.0, 2.0 * np.pi, max(12, int(round(
                2.0 * np.pi * radius_lu / max(spacing, 1e-6)))), endpoint=False)
            circ = np.column_stack([c_r + radius_lu * np.sin(ph),
                                    c_z + radius_lu * np.cos(ph)])
            n_dropped = int(np.sum(circ[:, 0] < 0.0))
            circ = circ[circ[:, 0] >= 0.0]
            if n_dropped:
                logger.info(
                    f"geometry '{name}' (ax): dropped {n_dropped} circle "
                    "markers with r<0 (mirrored by the axis of revolution).")
            if np.any(circ[:, 0] >= lb.nr) or np.any((circ[:, 1] < 0) | (circ[:, 1] >= lb.nz)):
                raise ValueError(
                    f"geometry '{name}': IBM body extends outside the axial "
                    "domain — clip the body to the (r, z) grid.")
            markers = circ
        elif int(getattr(lb, "nz", 1)) > 1:
            markers = center_lu + _fibonacci_sphere_markers(radius_lu, spacing)
        else:
            n = max(12, int(round(2.0 * np.pi * radius_lu / max(spacing, 1e-6))))
            ph = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
            markers = np.column_stack([center_lu[0] + radius_lu * np.cos(ph),
                                       center_lu[1] + radius_lu * np.sin(ph)])
        all_markers.append(markers)
        logger.info(
            f"IBM body '{name}': {len(markers)} markers, radius "
            f"{radius_lu:.2f} lu, spacing {spacing:.2f} lu")

    lb.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    all_markers = np.vstack(all_markers)
    lb.ibm.set_markers(all_markers, np.zeros_like(all_markers))
    logger.info(
        f"IBM enabled: {len(all_markers)} markers total "
        f"({'DIRECT_FORCING'}, streaming={lb.streaming_model.name}).")


def _load_psc_bodies(config, geo_infos, lb, logger):
    """Enable PSC and register ``psc: true`` geometry bodies.

    Config contract:
      - ``basic.psc: true`` is the single enabling switch (compile-time, before
        the first step);
      - a geometry entry with ``psc: true`` declares an immersed body and is
        routed HERE instead of the STL/solid pipeline;
      - only ``type: sphere`` is supported;
      - ``ibm`` and ``psc`` cannot be mixed in one config;
      - ``moving: true`` requires an explicit ``mass`` (plus optional
        ``inertia`` / ``velocity`` / ``omega``); the default body is fixed.
    """
    basic = config.get("basic", {})
    psc_switch = bool(basic.get("psc", False))
    bodies = {name: info for name, info in geo_infos.items()
              if isinstance(info, dict) and info.get("psc", False)}
    if not bodies:
        if psc_switch:
            raise ValueError(
                "basic.psc=true but no geometry entry has psc: true - PSC needs "
                "at least one body (there is no empty no-op arm).")
        return
    if not psc_switch:
        raise ValueError(
            f"geometry body(s) {sorted(bodies)} declare psc: true but basic.psc "
            "is not enabled - add basic.psc: true (compile-time: it must be "
            "settled before the first step).")
    if bool(basic.get("ibm", False)) or getattr(lb, "_has_ibm", False):
        raise ValueError(
            "basic.ibm and basic.psc are mutually exclusive: both couple the "
            "same immersed bodies. Choose one.")

    lb.enable_psc()
    dx = float(lb.dx)
    for name, info in bodies.items():
        if info.get("type") != "sphere":
            raise ValueError(
                f"geometry '{name}': PSC supports type: sphere only, got "
                f"{info.get('type')!r}")
        center, radius = _sphere_geometry_spec(info)
        center_lu = np.asarray(center, dtype=np.float64) / dx
        if hasattr(lb, "r_field"):
            if center_lu[0] != 0.0:
                raise ValueError(
                    f"geometry '{name}': PSC in LBM_ax needs an on-axis body "
                    f"(r = 0), got r = {center_lu[0]} lu")
            center_lu = np.array([0.0, center_lu[1]])
        moving = bool(info.get("moving", False))
        mass = info.get("mass")
        inertia = info.get("inertia")
        if moving and mass is None:
            raise ValueError(
                f"geometry '{name}': moving: true requires an explicit mass "
                "(and optionally inertia / velocity / omega)")
        index = lb.psc._host_bodies
        lb.psc.add_body(
            center_lu, float(radius) / dx,
            mass=1.0 if mass is None else float(mass),
            inertia=None if inertia is None else float(inertia),
            vel=info.get("velocity", (0.0, 0.0, 0.0)),
            omega=info.get("omega", (0.0, 0.0, 0.0)),
            moving=moving,
        )
        if moving:
            lb.psc.enable_particle(index)
        logger.info(
            f"PSC body '{name}': radius {float(radius) / dx:.2f} lu, "
            f"{'moving' if moving else 'fixed'}")
    lb.psc.initialise_b()
    logger.info(f"PSC enabled: {lb.psc._host_bodies} bodies.")


def load_geometry(config, lb, logger):
    geo_dict = {}
    geo_infos = config.get("geometry")
    if geo_infos is None:
        logger.info("No Geometry specified.")
        return geo_dict

    geo_infos = dict(geo_infos)
    _load_ibm_bodies(config, geo_infos, lb, logger)
    _load_psc_bodies(config, geo_infos, lb, logger)
    geo_infos = {k: v for k, v in geo_infos.items() if not (
        isinstance(v, dict) and (v.get("ibm", False) or v.get("psc", False)))}

    for geo_name in geo_infos:
        shape = geo_infos[geo_name]["type"]
        path = ""
        translate = [0, 0, 0]
        rotate = [0, 0, 0]
        scale = [1, 1, 1]
        primitive_volume = None
        primitive_area = None

        if shape == "circle":
            shape = "cylinder"
        elif shape == "rectangle":
            shape = "box"

        if shape == "sphere":
            from .GEO.STL import StlGenerator
            stl_generator = StlGenerator(logger)
            path = stl_generator.create_sphere()
            translate = geo_infos[geo_name].get("center", [0, 0, 0])
            if len(translate) == 2:
                translate.append(0)
            scale = geo_infos[geo_name].get("radius", [0.5, 0.5, 0.5]) * 2
        elif shape == "cylinder":
            from .GEO.STL import StlGenerator
            stl_generator = StlGenerator(logger)
            path = stl_generator.create_cylinder()
            height = geo_infos[geo_name].get("height", 1)
            radius = geo_infos[geo_name].get("radius", 0.5)
            center = geo_infos[geo_name].get("center", [0, 0, 0])
            if len(center) == 2:
                center.append(0)
            default_axis = [0, 1, 0] if hasattr(lb, "r_field") else [0, 0, 1]
            axis = geo_infos[geo_name].get("axis", default_axis)
            rotate = _axis_rotation([0, 0, 1], axis)
            translate = center
            scale = [2 * radius, 2 * radius, height]
            primitive_volume = np.pi * radius**2 * height
            primitive_area = 2.0 * np.pi * radius * height + 2.0 * np.pi * radius**2
        elif shape == "cone":
            from .GEO.STL import StlGenerator
            stl_generator = StlGenerator(logger)
            path = stl_generator.create_cone()
            center = geo_infos[geo_name].get("center", [0, 0, 0])
            if len(center) == 2:
                center.append(0)
            height = geo_infos[geo_name].get("height", 1)
            radius = geo_infos[geo_name].get("radius", 0.5)
            default_axis = [0, 1, 0] if hasattr(lb, "r_field") else [0, 0, 1]
            axis = geo_infos[geo_name].get("axis", default_axis)
            rotate = _axis_rotation([0, 0, 1], axis)
            translate = center
            scale = [2 * radius, 2 * radius, height]
            primitive_volume = np.pi * radius**2 * height / 3.0
            primitive_area = np.pi * radius * np.sqrt(radius**2 + height**2) + np.pi * radius**2
        elif shape == "box":
            from .GEO.STL import StlGenerator
            stl_generator = StlGenerator(logger)
            path = stl_generator.create_box()
            scale = geo_infos[geo_name].get("size", [1, 1, 1])
            center = geo_infos[geo_name].get("center", [0, 0, 0])
            if len(center) == 2:
                center.append(0)
            translate = center
            rotate = geo_infos[geo_name].get("rotate")
            sx, sy, sz = (float(value) for value in scale)
            if hasattr(lb, "r_field") and not rotate:
                # Axisymmetric: the (r, z) outline is REVOLVED, so this zone's
                # occupancy is an annular prism pi*(r_out^2 - r_in^2)*h, not
                # sx*sy*sz. A rotated box stays on the old path: the revolved
                # analogue is undefined, and an unsupported shape must raise.
                cx = float(center[0])
                r_in = max(0.0, cx - 0.5 * sx)
                r_out = cx + 0.5 * sx
                annulus = math.pi * (r_out**2 - r_in**2)
                primitive_volume = annulus * sy
                primitive_area = (2.0 * math.pi * r_out * sy
                                  + (2.0 * math.pi * r_in * sy if r_in > 0.0 else 0.0)
                                  + 2.0 * annulus)
            else:
                primitive_volume = float(np.prod(np.asarray(scale, dtype=np.float64)))
                primitive_area = 2.0 * (sx * sy + sx * sz + sy * sz)
        elif shape == "stl":
            path = geo_infos[geo_name].get("path")
            translate = geo_infos[geo_name].get("translate")
            rotate = geo_infos[geo_name].get("rotate")
            scale = geo_infos[geo_name].get("scale", [1, 1, 1])
        else:
            logger.warning(f"Geometry {shape} not valid.")
            raise ValueError(f"Geometry {shape} not valid.")

        loaded = lb.load_stl(
            path,
            scale,
            translate,
            rotate,
            logger=logger,
            # strict PLIC runs for every volumeFraction zone (sphere included): the
            # analytic sphere occupancy replaces the *volume* mask, but the per-cell
            # *interface area* for surfaceAreaMode=strictGeometry comes from PLIC.
            strict_geometry=_volume_fraction_requested(geo_infos[geo_name]),
            geometry_metrics=_geometry_metrics_requested(geo_infos[geo_name]),
            axisymmetric=hasattr(lb, "r_field"),
            target_measure=(
                primitive_volume
                if not (_field_mask_shape(lb)[-1] <= 1 and not hasattr(lb, "r_field"))
                else None
            ),
            target_area=primitive_area,
        )
        mesh, surface, distance = loaded[:3]
        metrics = loaded[3] if len(loaded) > 3 else {}
        role = geo_infos[geo_name].get("materialRole")
        if role is None:
            role = {
                "concrete": "impermeable_wall",
                "poro": "porous",
            }.get(geo_infos[geo_name].get("type"), "porous")
        metrics["material_role"] = role
        if np.shape(mesh)[0] != 0:
            analytic = None
            if not (_field_mask_shape(lb)[-1] <= 1 and not hasattr(lb, "r_field")):
                analytic = _apply_analytic_volume_fraction(
                    geo_name, geo_infos[geo_name], lb, logger
                )
            if analytic is not None:
                mesh = analytic
                if metrics is not None:
                    _center, radius = _sphere_geometry_spec(geo_infos[geo_name])
                    metrics["mesh_volume_m3"] = 4.0 / 3.0 * np.pi * radius**3
                    metrics["surface_area_m2"] = 4.0 * np.pi * radius**2
                    metrics["target_measure"] = metrics["mesh_volume_m3"]
                    metrics["integrated_measure"] = metrics["target_measure"]
                    metrics["raw_measure"] = metrics["target_measure"]
                    if metrics.get("interface_area") is not None:
                        from .GEO._surface_area import renormalize_interface_area

                        metrics["interface_area_target"] = metrics["surface_area_m2"]
                        metrics["interface_area_integrated"] = renormalize_interface_area(
                            metrics["interface_area"], metrics["interface_area_target"]
                        )

            elif metrics is not None and metrics.get("occupancy") is not None:
                mesh = metrics["occupancy"]
                logger.info(
                    f"  strict STL geometry on {geo_name}: "
                    f"mesh volume={metrics['mesh_volume_m3']:.9e} m^3, "
                    f"surface area={metrics['surface_area_m2']:.9e} m^2, "
                    f"target measure={metrics['target_measure']:.9e}, "
                    f"integrated={metrics['integrated_measure']:.9e}, "
                    f"cut cells={metrics['cut_cells']}"
                )
            geo_dict[geo_name] = mesh, surface, distance, metrics


    return geo_dict


# IC value validation
# `rho: -1` and `rho: nan` used to reach lb.rho verbatim. Helpers keep
# `_load_flow_ic` below the CC>=30 gate (scripts/ci/check_complexity.py).


def _checked_ic_rho(flowIC):
    rho = flowIC.get("rho", 1.0)
    if isinstance(rho, bool) or not isinstance(rho, (int, float)):
        raise ValueError(
            f"initialCondition.flow.rho must be a number, got {type(rho).__name__}"
        )
    rho = float(rho)
    if not math.isfinite(rho) or rho <= 0.0:
        raise ValueError(
            f"initialCondition.flow.rho must be a positive finite number, got {rho!r} "
            "(a non-positive or non-finite density is not a physical state and "
            "poisons the equilibrium distribution)"
        )
    return rho


def _checked_ic_velocity(flowIC, lb, units="lattice"):
    """Return the IC velocity as a list of finite floats; raise ValueError otherwise.

    2D/ax 没有 z 向运动：非零 uz 会被写进 lb.v[...,2] 然后被内核忽略，只在导出的
    VTK 里留下幽灵分量；这里把拒绝提前。
    """
    raw = flowIC.get("velocity", [0, 0, 0])
    if not isinstance(raw, (list, tuple)):
        raise ValueError(
            f"initialCondition.flow.velocity must be a list, got {type(raw).__name__}"
        )
    for c in raw:
        if isinstance(c, bool) or not isinstance(c, (int, float)):
            raise ValueError(
                f"initialCondition.flow.velocity must contain numbers, got {raw!r}"
            )
    velocity = [float(c) for c in raw]
    if units == "si":
        velocity = si_velocity_to_lattice(velocity, lb.dx, lb.dt)
    if any(not math.isfinite(c) for c in velocity):
        raise ValueError(
            f"initialCondition.flow.velocity must be finite, got {velocity}"
        )
    if (len(velocity) > 2 and velocity[2] != 0.0
            and not _is_ax(lb) and getattr(lb, "nz", 1) == 1):
        raise ValueError(
            f"initialCondition.flow.velocity has a nonzero z component "
            f"({velocity[2]!r}) but this is a 2D Cartesian case (nz=1): D2Q9 "
            "has no z velocity. Use a 2-component velocity."
        )
    return velocity


def _validate_flow_ic(flowIC, lb, units="lattice"):
    rho = _checked_ic_rho(flowIC)
    velocity_field = flowIC.get("velocityField")
    velocity = ([0.0, 0.0, 0.0] if velocity_field is not None
                else _checked_ic_velocity(flowIC, lb, units))
    return rho, velocity, velocity_field


def _load_flow_ic(initialCondition, lb, logger, units="lattice"):
    """Load flow initial condition.

    两种初值来源：``velocity``（全局常量向量）与 ``velocityField``（解析表达式）。
    固体格（solid>=1）一律不施加初值（保持 0 速、密度 rho），多孔格默认施加，可用
    ``skipPorous: true`` 关闭。初值在 init_simulation 之前写入 rho/v，入口不再从
    零场突拍 → 显著降低边界反射。
    """
    flowIC = initialCondition.get("flow")
    if flowIC is None:
        logger.warning("initialCondition.flow not specified.")
        return

    rho, velocity, velocity_field = _validate_flow_ic(flowIC, lb, units)

    # 非零初值（常量或场）需保留：init_simulation 的 reset_macro_for_init 默认
    # 清零 rho/v。rho != 1 也必须保留，否则 `rho: 2.0` + 零初速被静默重置回 1.0。
    has_nonzero_v = any(abs(c) > 0 for c in velocity) or bool(velocity_field)
    keep_any = has_nonzero_v or rho != 1.0
    lb.keep_initial_fields = keep_any
    if keep_any:
        logger.info(
            "  flow IC: non-default initial state (v=%s, rho=%g) — init will "
            "keep these fields", velocity, rho,
        )

    skip_solid = bool(flowIC.get("skipSolid", True))
    skip_porous = bool(flowIC.get("skipPorous", False))

    solid_mask = None
    if skip_solid:
        solid_arr = lb.solid.to_numpy()
        solid_mask = solid_arr >= 1.0
    porous_mask = None
    if skip_porous and getattr(lb, "porous_fraction", None) is not None:
        porous_mask = lb.porous_fraction.to_numpy() > 0.0

    import ast as _ast

    import numpy as _np

    if velocity_field:
        if hasattr(lb, "r_field"):
            raise ValueError(
                "initialCondition.flow.velocityField is not supported for the "
                "axisymmetric solver (its (r,z) grid has no x/y/z expression "
                "semantics); use scalar `velocity` instead."
            )
        expr = str(velocity_field)
        nx, ny, nz = lb.nx, lb.ny, lb.nz  # logical shape (sparse .shape pads blocks)
        xs = (_np.arange(nx) + 0.5) * lb.dx
        ys = (_np.arange(ny) + 0.5) * lb.dx
        zs = (_np.arange(nz) + 0.5) * lb.dx
        Z, Y, X = _np.meshgrid(zs, ys, xs, indexing="ij")
        env = {"x": X, "y": Y, "z": Z, "pi": _np.pi, "sin": _np.sin, "cos": _np.cos,
               "exp": _np.exp, "sqrt": _np.sqrt}
        try:
            code = _ast.parse(expr, mode="eval")
            allowed = {n.id for n in _ast.walk(code) if isinstance(n, _ast.Name)}
            if not allowed <= set(env):
                raise ValueError(f"velocityField: unknown symbols {sorted(allowed - set(env))}")
            profile = eval(compile(code, "<velocityField>", "eval"), {"__builtins__": {}}, env)
        except Exception as exc:
            # Was error-log + return: the run continued with the zero initial
            # velocity and the user only saw a wrong flow field later.
            raise ValueError(
                f"initialCondition.flow.velocityField expression failed: {exc}"
            ) from exc
        u = _np.broadcast_to(_np.asarray(profile, dtype=_np.float32), (nx, ny, nz))
        v_field = _np.stack([u, _np.zeros_like(u), _np.zeros_like(u)], axis=-1)
        keep = _np.ones((nx, ny, nz), dtype=bool)
        if solid_mask is not None:
            keep &= ~solid_mask
        if porous_mask is not None:
            keep &= ~porous_mask
        if getattr(lb, "sparse_grid", False):
            # 稀疏：走 staging + 内核，避免 from_numpy 全量物化。
            import taichi as _ti

            rho_arr = lb._logical_arr(lb.rho).astype(_np.float32)
            rho_arr[solid_mask if solid_mask is not None else _np.zeros((nx, ny, nz), bool)] = 1.0
            v_arr = lb._logical_arr(lb.v).astype(_np.float32).copy()
            v_arr[keep] = v_field[keep]
            if porous_mask is not None:
                v_arr[porous_mask] = 0.0
                rho_arr[porous_mask] = 1.0
            rho_s = _ti.field(float, shape=(nx, ny, nz))
            v_s = _ti.Vector.field(3, float, shape=(nx, ny, nz))
            rho_s.from_numpy(rho_arr)
            v_s.from_numpy(v_arr)
            lb.apply_ic_sparse(rho_s, v_s)
            return
        new_v = lb.v.to_numpy()
        keep_full = _np.zeros(new_v.shape[:3], dtype=bool)
        keep_full[:nx, :ny, :nz] = keep
        new_v[keep_full] = v_field[keep]
        lb.init_field(lb.v, new_v)
        logger.info(
            f"  flow IC: velocityField '{expr}' applied on {int(keep.sum())} fluid cells "
            f"(solid skipped: {skip_solid}, porous skipped: {skip_porous})"
        )
        return

    # 稀疏：fill()/from_numpy 对 pointer 场要么静默丢、要么稠密化，改走 staging
    # 稠密数组 + apply_ic_sparse 内核（只写已物化块内的流体格）。
    vx, vy, vz = float(velocity[0]), float(velocity[1]), float(velocity[2])
    if getattr(lb, "sparse_grid", False):
        import taichi as _ti

        rho_arr = _np.full((lb.nx, lb.ny, lb.nz), rho, dtype=_np.float32)
        v_arr = _np.zeros((lb.nx, lb.ny, lb.nz, 3), dtype=_np.float32)
        v_arr[:] = (vx, vy, vz)
        if solid_mask is not None:
            rho_arr[solid_mask] = 1.0  # solid cells keep the default macro state
            v_arr[solid_mask] = 0.0
        if porous_mask is not None:
            rho_arr[porous_mask] = 1.0
            v_arr[porous_mask] = 0.0
        rho_s = _ti.field(float, shape=(lb.nx, lb.ny, lb.nz))
        v_s = _ti.Vector.field(3, float, shape=(lb.nx, lb.ny, lb.nz))
        rho_s.from_numpy(rho_arr)
        v_s.from_numpy(v_arr)
        lb.apply_ic_sparse(rho_s, v_s)
        return

    # 形状取场自身的逻辑形状，不用 (lb.nx, lb.ny, lb.nz)：ax 把 nx/ny 别名成
    # nr/nz 且 nz 仍是轴向格数，拼出来是 (nr, nz, nz)，对 (nr, nz) 的场是错的。
    lb.rho.fill(rho)
    if solid_mask is None and porous_mask is None:
        lb.v.fill((vx, vy, vz))
        return

    new_v = lb.v.to_numpy()
    # 掩码形状必须走 _field_mask_shape：ax 的 v 是 (nr, nz) 上的向量场，
    # to_numpy() 返回 (nr, nz, 3)，shape[:3] 会把分量轴当第三根网格轴。
    keep = _np.ones(_field_mask_shape(lb), dtype=bool)
    if solid_mask is not None:
        keep &= ~solid_mask
    if porous_mask is not None:
        keep &= ~porous_mask
    new_v[keep] = (vx, vy, vz)
    lb.init_field(lb.v, new_v)
    logger.info(
        f"  flow IC: v=({vx},{vy},{vz}) on fluid cells "
        f"(solid skipped: {skip_solid}, porous skipped: {skip_porous})"
    )


def _load_thermal_ic(initialCondition, lb, logger):
    thermalIC = initialCondition.get("thermal")
    if thermalIC is None:
        logger.warning("initialCondition.thermal not specified.")
    else:
        TF = thermalIC.get("TF")
        TS = thermalIC.get("TS")
        T = thermalIC.get("T")
        # `T` used to default to 0 (a missing key silently initialized the field at
        # 0 K). Accepted: T alone, or BOTH TF and TS; exactly ONE of TF/TS without T
        # used to zero the other field and is now an error.
        if T is None:
            given = [k for k in ("TF", "TS") if thermalIC.get(k) is not None]
            if len(given) == 2:
                pass  # both phases given explicitly
            elif not given:
                raise ValueError(
                    "initialCondition.thermal needs a temperature: give 'T' "
                    "(uniform) or 'TF' and 'TS' (per-field)."
                )
            else:
                raise ValueError(
                    f"initialCondition.thermal has {given[0]} but neither T nor "
                    f"{'TS' if given[0] == 'TF' else 'TF'}: the other field would "
                    "be initialized at 0 K. Give T alone, or both TF and TS."
                )
        if TF is not None:
            _check_T_in_band(lb.TF, TF, "initialCondition.thermal.TF")
        elif T is not None:
            _check_T_in_band(lb.TF, T, "initialCondition.thermal.T")
        if TS is not None:
            _check_T_in_band(lb.TS, TS, "initialCondition.thermal.TS")
        elif T is not None:
            _check_T_in_band(lb.TS, T, "initialCondition.thermal.T")
        if TF is not None:
            lb.init_field(lb.TF.S, lb.TF.get_normalized_value(TF))
        else:
            lb.init_field(lb.TF.S, lb.TF.get_normalized_value(T))
        if TS is not None:
            lb.init_field(lb.TS.S, lb.TS.get_normalized_value(TS))
        else:
            lb.init_field(lb.TS.S, lb.TS.get_normalized_value(T))


def _load_chemical_ic(initialCondition, lb, geo_dict, logger):
    chemicalIC = initialCondition.get("chemical")
    if chemicalIC is None:
        logger.warning("initialCondition.chemical not specified.")
    else:
        for specie in chemicalIC:
            sp_cfg = chemicalIC[specie] if isinstance(chemicalIC[specie], dict) else {}
            zone = sp_cfg.get("zone", "ALL")
            value = float(sp_cfg.get("value", 0))
            if zone == "ALL":
                lb.init_specie(specie, float(value))
            elif isinstance(zone, _SEQ_TYPES):
                s = np.zeros(_field_mask_shape(lb))
                for zoneName in zone:
                    s += value * geo_dict[zoneName][0]
                lb.init_specie(specie, s)
            elif _is_string(zone):
                if zone.startswith("circle(") and zone.endswith(")"):
                    params = ast.literal_eval("(" + zone[7:-1] + ")")
                    cx, cy, r = params
                    nx, ny = lb.nx, lb.ny
                    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
                    mask = (ii - cx) ** 2 + (jj - cy) ** 2 < r ** 2
                    s = np.zeros(_field_mask_shape(lb))
                    s[mask, ...] = value
                    lb.init_specie(specie, s)
                elif zone in geo_dict:
                    s = np.zeros(_field_mask_shape(lb))
                    s += value * geo_dict[zone][0]
                    lb.init_specie(specie, s)
                else:
                    logger.warning(f"Zone '{zone}' not found in geometry and not analytic. Skipping {specie}.")


def _load_solid_ic(initialCondition, lb, isThermal, isPoro, isRadiation, geo_dict, config, logger):
    solidIC = initialCondition.get("solid")
    if solidIC is None:
        if isPoro:
            logger.warning("initialCondition.solid not specified (required when module.porous_media=True).")
        return

    for solid in solidIC.values():
        solidType = solid.get("type")
        if isPoro and solidType == "poro":
            _load_poro_solid(solid, lb, isThermal, isRadiation, geo_dict, config, logger)
        elif solidType == "concrete":
            _load_concrete_solid(solid, lb, geo_dict)
        elif solidType == "substract":
            _load_substract_solid(solid, lb, geo_dict)
        elif solidType == "invert":
            _load_invert_solid(lb, logger)
        elif solidType == "poro":
            # module.porous_media=false 时 poro 条目会被静默丢弃，故显式警告（不是错误：
            # solid IC 可与模块开关独立存在）。
            logger.warning(
                "initialCondition.solid entry type 'poro' ignored: "
                "module.porous_media is false — no porous/physics fields loaded"
            )
        else:
            raise ValueError(
                f"Unknown initialCondition.solid type: {solidType!r}; "
                "use poro | concrete | substract | invert"
            )


def _install_geometry_roles(lb, porous_fraction, wall_mask) -> None:
    """Install the shared geometry role fields only where the solver has them.

    The mixin needs ``lb.porous_fraction``, which LBM_ax does not allocate (its
    porous/wall wiring is its own). Calling it on ax would also (re)populate
    ``wall_mask`` and change the validated axisymmetric porous physics.
    """
    if hasattr(lb, "porous_fraction"):
        lb.set_geometry_roles(porous_fraction, wall_mask)


def _host_scalar(value):
    """Read a solver scalar that may be a host float OR a Taichi 0-d field.

    2D/3D keep ``visco`` as ``ti.field(float, shape=())``, ax keeps a plain float,
    so ``float(field)`` raises TypeError -- the drag-lane advisory used to CRASH
    every 2D/3D config declaring ``porousModel: darcy|darcy-high``. Read through
    ``field[None]``; returns ``None`` when unreadable (the caller skips).
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:  # Taichi 0-d field -> read the single element
        return float(value[None])
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def _log_drag_lane(lb, logger, porousModel, darcy):
    """Report the drag lane AFTER the setter armed it, plus the drag-rate envelope.

    The `basic` section logs the *requested* `dragSeedCompensation` before
    `initialCondition.solid.porousModel` reaches the setter, so a `darcy-high` run
    prints "False" and then arms both flags. Log the *effective* flags instead, and
    warn when beta = eps*nu*DT*Dc sits outside the measured envelope.

    The remedy text is FORMAT-AWARE: the advice is illegal once
    ``pressureEvolution`` is armed (it refuses ``pyroVolumeProjection``), so that
    arm must name its own measured envelope.

    The beta ceiling itself is LANE-AWARE: ``beta > 2`` only bounds the explicit
    drag lane (``porousModel: darcy``). The ``darcy-high`` implicit lane on 2D/3D
    AB injects the drag through the Guo midpoint force, whose amplification
    ``(1-rate/2)/(1+rate/2) <= 1`` makes it unconditionally stable at any
    ``coefDarcy``, so warning about the 2.0 bound there would send the reader
    after a constraint that does not apply to the lane they selected. The ax
    ``darcy-high`` lane is a different animal (derived velocity + exact
    exponential integrator, flagged by ``_drag_exact_expint``) and keeps its
    measured cost envelope.
    """
    seed = getattr(lb, "_drag_seed_compensation", None)
    expint = getattr(lb, "_drag_exact_expint", None)
    logger.info(
        f"  drag lane (effective after arming): porousModel={porousModel} "
        f"poro_model={getattr(lb, 'poro_model', None)} seedCompensation={seed} "
        f"exactExponential={expint} darcy={darcy}")
    dx = _host_scalar(getattr(lb, "dx", None))
    nu = _host_scalar(getattr(lb, "visco", None))
    dc = _host_scalar(darcy)
    if dc is None or dx is None or nu is None:
        return
    beta_upper = nu * dc * dx ** 2
    if (beta_upper > 2.0
            and getattr(lb, "poro_model", None) == PORO_MODEL.DARCY_HIGH
            and not expint):
        # 2D/3D AB 的隐式 lane：无稳定天花板，显式界不适用。
        logger.info(
            f"initialCondition.solid.darcy = {dc:.4g} m^-2 gives "
            f"beta_upper = nu_lu*dc_lu ~= {beta_upper:.1f} > 2, which would be "
            "unstable on the explicit lane, but porousModel: darcy-high is "
            "implicit here (Guo midpoint force, amplification "
            "(1-rate/2)/(1+rate/2) <= 1) so no drag ceiling applies; steady "
            "closure is u = F_ext/(eps*rate). The 2.0 bound only governs "
            "porousModel: darcy.")
        return
    if beta_upper > 2.0:
        pres_on = bool(getattr(lb, "_pres_on", False))
        if pres_on:
            remedy = (
                "The pressure-density decoupled format (basic.pressureEvolution) "
                "is armed, so basic.pyroVolumeProjection is NOT an option here: "
                "the two carriers are mutually exclusive (set_pressure_evolution "
                "raises when the projection is armed). The decoupled format "
                "publishes the absolute pressure and the real gas density, but "
                "the lattice density is still the only pressure carrier and the "
                "format adds NO volume-relief mechanism, so the drag-rate "
                "envelope below still governs what the leg may cost. "
                "Measured on this tree (2026-10-22, 736 K Park leg, DX=1e-3, "
                "DT=5e-3, porosity 0.4): with the decoupled format the "
                "darcy-high 6e10 leg (eps*beta ~ 1800) runs the full t = 300 s "
                "with basic.pyroMassSourceEnthalpy: true and the full t = 600 s "
                "with it false, all finite, and the classic darcy 2.5e6 leg runs "
                "the same. Two caveats: the 6e10 leg only survives by letting "
                "the carrier excursion reach rho_lattice ~ 2.3 (+129 %, versus "
                "the ~1e-2 the weakly-compressible tolerance allows), and the "
                "published p_abs / rho_g cannot see that excursion (the ledger "
                "slope is ~6e-3 Pa per unit lattice density), so read rho_lattice "
                "for carrier health, not the pressure readout; see "
                "tests/docs/experiments/ax_T736_darcy_high_rhop_2026-10-22.md.")
        else:
            remedy = (
                "Measured envelope on this tree (DX=1e-3, DT=5e-3): 800 s "
                "completes only for beta <~ 1.1 (darcy <~ 1e7). Above it the "
                "weakly-compressible pressure carrier absorbs the pyrolysis "
                "volume and the leg diverges once T crosses ~783 K unless "
                "basic.pyroVolumeProjection is enabled; see "
                "tests/docs/experiments/ax_T736_darcy_high_sweep_2026-10-19.md "
                "section 8.")
        logger.warning(
            f"initialCondition.solid.darcy = {dc:.4g} m^-2 gives an "
            f"upper-bound drag rate beta = nu_lu*dc_lu ~= {beta_upper:.1f} "
            f"(nu_lu={nu:.4g}, dx={dx:.3g} m, DT={getattr(lb, 'dt', None)}). "
            "beta_upper omits the open-porosity factor eps; the kernel's drag "
            "rate is eps*beta_upper (eps = 1 - solid = the config's porosity). "
            f"{remedy}")


def _load_poro_solid(solid, lb, isThermal, isRadiation, geo_dict, config, logger):
    eps = solid["porosity"]
    zone = solid.get("zone")
    rhos = solid.get("rho", 1)
    exchangeSurface = solid.get("exchangeSurface", 1)
    exchangeCoef = solid.get("exchangeCoef", 1)
    porousModel = solid.get("porousModel")
    emis = solid.get("emissivity", 1.0)
    shape = _field_mask_shape(lb)
    occupancy, porous_fraction, wall_mask = _merge_geometry_roles(
        geo_dict, zone, shape
    )
    s = porous_fraction
    border = np.zeros(shape)
    dist = np.zeros(shape)
    names = list(geo_dict) if zone == "ALL" else list(zone) if isinstance(zone, _SEQ_TYPES) else [zone]
    for zone_name in names:
        border = np.maximum(border, geo_dict[zone_name][1])
        dist = np.maximum(dist, geo_dict[zone_name][2])
    # 内边界固相贴壁：不可透固相不允许留「嵴外气膜」。
    #
    # 掩膜管线（`GEO/stl_reader.voxel_stl`）在 padded 网格上两侧各裁一格，实测
    # **最外径向列 i=nr-1 恒为空**：同一块 24mm 厚锥板，nr=49 时 i=48 覆盖 0 行、
    # nr=50 时 i=48 覆盖 299 行（`_tmp/probe_cone_mask_column.py`）。几何再厚也采不到
    # 最后一列，于是「填满到 r=R」的固相总会和管壁之间剩一条单格气膜。该气膜是
    # 水力死区（qz350 实测 |u|~1e-5）且物种单调渗漏（N2@z=345mm 50 s 内 1.00→0.81）。
    #
    # 这是掩膜的工件、不是几何，所以按规则无条件补齐，不再做成开关：
    #   · 判据落在**固相分数** `(1-φ)·occ` 上，不是占用掩膜。`s` 是 occupancy：φ<1 的
    #     多孔区里面同样读 1.0（固相分数是 `set_porous_solid` 里的 (1-φ)·occ）。早先拿
    #     `s[-2] >= 1` 当「内侧已完全固相」，于是床层最外环也被补齐、落成 0.1/0.6 而不是
    #     气膜——qz350 A/B 实测 i=48、j=364–389 共 26 格凭空多出固相
    #     （`runs/qz350_cone_seal` vs `runs/qz350_fold_maskbug`），床层那条「固相不贴壁、
    #     靠气相导热进热」的通道（config 明写口径）就不成立了。φ>0 ⇒ sf<1 ⇒ 一格不动；
    #   · 2D/3D 没有径向 trap 列，`hasattr(lb, "r_field")` 直接跳过。
    if hasattr(lb, "r_field") and s.ndim >= 2 and s.shape[0] >= 2:
        solid_frac = (1.0 - eps) * s          # 与 set_porous_solid 同一口径
        frozen = s[-1, ...] <= 0.0
        inner_solid = solid_frac[-2, ...] >= 1.0 - 1.0e-12
        seal = frozen & inner_solid
        if np.any(seal):
            s = s.copy()
            s[-1, ...] = np.where(seal, 1.0, s[-1, ...])
            logger.info(
                f"  wall-touching solid ({names}): 补 {int(np.count_nonzero(seal))} 格 "
                "最外径向（掩膜采样工件，内侧邻居为不可透固相）")
    if names and not np.any(s > 0.0):
        # A declared solid zone covering **no cell** leaves the leg with no solid
        # phase at all -- no pyrolysis, no exchange, no radiation surface -- while
        # every finiteness check stays green and the wood totals read 0.0.
        raise ValueError(
            f"initialCondition.solid.zone {names} covers 0 cells of the "
            f"{shape} domain (occupancy is empty), so the declared solid does not "
            "exist in this grid. Check the zone's centre/extent against the domain: "
            "in 2D the z extent is one cell at z~0, so a sphere/cylinder centred "
            "away from z=0 projects to nothing.")
    _install_geometry_roles(lb, porous_fraction, wall_mask)
    lb.set_porous_solid(s, eps, rhos, exchangeSurface, exchangeCoef)
    # Conversion-driven porosity evolution: rho0/(1-eps0) is the constant skeletal
    # matrix density every evolving field (solid fraction, rhos, Darcy beta) is
    # measured against (Zuk Eq.24).
    if solid.get("porosityEvolution", False):
        if not (eps < 1.0):
            raise ValueError(
                "porosityEvolution requires porosity < 1 (rho_matrix = rho/(1-porosity))"
            )
        zone_mask = geo_dict[zone_name][0] if zone_name in geo_dict else None
        lb.set_porosity_evolution(rhos / (1.0 - eps), mask=zone_mask)
        logger.info(
            f"  porosity evolution ON: rho_matrix = {rhos:.1f}/(1-{eps}) = {rhos/(1.0-eps):.1f} kg/m^3"
        )
    # Conversion-driven Darcy coefficient as a UDF (Park B-linear law etc.):
    #   darcyUdf: "1/((1-X)/2.5e6 + X/1.25e4)"
    # X = conversion degree, eps = local porosity. Pairs with porosityEvolution.
    dc_udf = solid.get("darcyUdf")
    if dc_udf:
        zone_mask = geo_dict[zone_name][0] if zone_name in geo_dict else None
        lb.set_darcy_udf(dc_udf, mask=zone_mask)
        logger.info(f"  darcy UDF: Dc(X, eps) = {dc_udf}")
    # refreshBackend: ax is device-only ("kernel" and the deprecated "numpy" land on
    # the same path); 2D/3D default to host numpy and also accept "kernel".
    # refreshInterval: N refreshes every N lattice steps.
    refresh_backend = solid.get("refreshBackend")
    if refresh_backend is not None:
        lb.set_evolution_refresh_backend(str(refresh_backend))
        logger.info(f"  evolution refresh backend: {refresh_backend}")
    refresh_interval = solid.get("refreshInterval")
    if refresh_interval is not None:
        lb.set_evolution_refresh_interval(int(refresh_interval))
        logger.info(f"  evolution refresh interval: {int(refresh_interval)}")
    # The `rhos` refresh needs a mask, and `_evo_mask` is otherwise written ONLY by
    # set_porosity_evolution / set_darcy_udf: a leg declaring neither left `rhos`
    # frozen at its seed (measured rhos/Sum = 4.01..4.56 where 1.0 is required).
    # Called AFTER those setters so a declared zone keeps its own scope.
    if getattr(lb, "seed_rhos_refresh_envelope", None) is not None:
        if lb.seed_rhos_refresh_envelope():
            logger.info(
                "  rhos refresh scoped to the solid envelope: this config "
                "declares no porosityEvolution/darcyUdf zone, so the "
                "conversion-driven rhos refresh had no mask to write into"
            )
    if isRadiation:
        _load_radiation_props(solid, lb, config, logger, s, border, dist, emis, geo_dict=geo_dict)
        # Emissivity UDF (Park Eq.15 family): formula of the local physical T, e.g.
        #   emissivityUdf: "0.6 + 0.32*min(max((T-450)/100, 0), 1)"
        emis_udf = solid.get("emissivityUdf")
        if emis_udf:
            lb.set_emissivity_udf(emis_udf)
            logger.info(f"  emissivity UDF: eps(T) = {emis_udf}")
    if isThermal:
        if solid.get("surfaceConvection", False):
            _apply_surface_convection(solid, lb, logger, border, exchangeSurface)
    if porousModel is None:
        # A porous zone with no drag model named is a legitimate shape (and what
        # every earlier config declares), so an absent key is REPORTED, not refused;
        # an unknown spelling still raises below.
        logger.warning(
            "initialCondition.solid.porosity is declared but porousModel is not: "
            "this zone carries its void fraction and NO flow resistance. Name a "
            "model (darcy | darcy-high | darcyForchheimer | ergun) if a pressure "
            "drop is intended; an unknown spelling raises rather than warning.")
        return
    if porousModel == "darcy":
        darcy = solid.get("darcy")
        lb.set_poro_Darcy(s, darcy)
        _log_drag_lane(lb, logger, porousModel, darcy)
    elif porousModel == "darcy-high":
        # 大 Darcy 稳定阻力（3D = Guo 力通道隐式分支；ax = 导出速度 + 精确指数积分，
        # 见 LBM_ax._io.set_poro_Darcy_high）：setter 内部做格式准入 + coefDarcy 写入，
        # 与 darcy 同配置键（物理 m⁻² × dx² → LU）。
        darcy = solid.get("darcy")
        if not hasattr(lb, "set_poro_Darcy_high"):
            raise ValueError(
                "porousModel: darcy-high is not available on this solver "
                "(no darcy-high drag channel — it would silently fall back to "
                "the plain Darcy lane); use darcy | darcyForchheimer | ergun"
            )
        lb.set_poro_Darcy_high(s, darcy)
        _log_drag_lane(lb, logger, porousModel, darcy)
    elif porousModel == "darcyForchheimer":
        darcy = solid.get("darcy")
        forchheimer = solid.get("forchheimer")
        lb.set_poro_Darcy_Forchheimer(s, darcy, forchheimer)
    elif porousModel == "ergun":
        # Sealed: this branch was `pass`. Naming a model and getting no drag is the
        # silent-zero-resistance shape, and the corpus has zero users of this
        # spelling (measured: darcy 281, darcy-high 1, absent 1). Ergun IS
        # implemented as PORO_MODEL.ERGUN on the porousMedia section.
        raise ValueError(
            "initialCondition.solid.porousModel: ergun is not wired on this "
            "path (it would apply no flow resistance). The Ergun packed-bed "
            "law is the porousMedia section's `model: ergun` (equivalent to "
            "`spherical`); for a per-zone solid drag use `darcy` (with `darcy:` "
            "[1/m^2]) or `darcyForchheimer` (adds `forchheimer:`).")
    else:
        # 拼写错误（如 porousMedia 节的 'darcy_forchheimer'）此前不设任何阻力系数
        # → 零阻力零告警。
        raise ValueError(
            f"Unknown initialCondition.solid.porousModel: {porousModel!r}; "
            "use darcy | darcy-high | darcyForchheimer | ergun"
        )


def _apply_surface_convection(solid, lb, logger, border, exchangeSurface):
    if "surfaceH" in solid:
        h_ext = float(solid["surfaceH"])
    else:
        # 这三个缺省是常压空气自然对流的量级数，不是通用物理默认；静默生效会让标定类
        # 算例带着未申明的换热系数跑完。明确指定请写 surfaceH（或 surfaceNu + surfaceCharLength）。
        surfaceNu = solid.get("surfaceNu", 7.1)
        charLength = solid.get("surfaceCharLength", 0.026)
        k_f = 0.0258
        h_ext = surfaceNu * k_f / charLength
        logger.warning(
            "  surfaceConvection: surfaceH not set — using ambient-air magic "
            f"defaults surfaceNu={surfaceNu}, surfaceCharLength={charLength}, "
            f"k_f={k_f} (h_ext={h_ext:.2f} W/m²K). Set surfaceH explicitly to "
            "make the coefficient part of the case definition."
        )
    lb.apply_surface_convection(h_ext, border, exchangeSurface)
    n_surf = np.count_nonzero(border)
    logger.info(
        f"  surface convection: h_ext={h_ext:.1f} W/m\u00b2K, "
        f"applied on {n_surf} cells"
    )


def _sphere_specs(solid, config):
    zone = solid.get("zone")
    zone_names = list(zone) if isinstance(zone, _SEQ_TYPES) else [zone]
    if len(zone_names) != 1:
        raise ValueError(
            "analyticSphere requires one sphere zone per solid entry; "
            "load multiple spheres as separate solid entries"
        )
    geometry = config.get("geometry", {})
    specs = []
    for name in zone_names:
        spec = geometry.get(name, {})
        if spec.get("type") != "sphere":
            raise ValueError(
                "radiationProperties.surfaceAreaMode=analyticSphere requires sphere zones"
            )
        center = list(spec.get("center", [0.0, 0.0, 0.0]))
        center += [0.0] * (3 - len(center))
        specs.append((np.asarray(center[:3], dtype=np.float64), float(spec["radius"])))
    return specs


def _validate_analytic_spheres(lb, specs):
    tol = max(float(lb.dx) * 1.0e-9, 1.0e-15)
    if hasattr(lb, "r_field"):
        for center, radius in specs:
            if abs(center[0]) > tol or abs(center[2]) > tol:
                raise ValueError("axisymmetric analyticSphere center must lie on r=0")
            if radius > float(lb.Lr) + tol:
                raise ValueError("analyticSphere radius exceeds the radial domain")
            if center[1] - radius < -tol or center[1] + radius > float(lb.Lz) + tol:
                raise ValueError("analyticSphere is truncated by the axial domain")
        return

    extents = np.asarray([lb.X, lb.Y, lb.Z], dtype=np.float64)
    for center, radius in specs:
        if np.any(center - radius < -tol) or np.any(center + radius > extents + tol):
            raise ValueError("analyticSphere is truncated by the Cartesian domain")


def _axis_sphere_cell_areas(lb, specs, border):
    """Per-cell share of the analytic sphere area, axisymmetric half-plane.

    Archimedes: the band between z and z+dz has area ``2*pi*R*dz`` wherever it sits,
    so every z row owns ``2*pi*R*(z_hi - z_lo)`` and the bands sum to ``4*pi*R^2`` at
    any dx (test_analytic_radiation_area).

    Handing each band WHOLESALE to the nearest border cell put the polar bands on
    mid-radius cells (measured S/V 2073 1/m on the equator row against 5976-10160 1/m
    at the poles, a 4.9x spread); the clipped area is now shared in proportion to cell
    volume, so every surface cell gets the SAME S/V (spread 4.9x -> 1.0x).
    """
    dx = float(lb.dx)
    radii = (np.arange(lb.nr, dtype=np.float64) + 0.5) * dx
    z_centers = np.arange(lb.nz, dtype=np.float64) * dx
    areas = np.zeros((lb.nr, lb.nz), dtype=np.float64)
    border_arr = np.asarray(border) > 0.0
    if not border_arr.any():
        raise ValueError("analyticSphere radiation found no axis surface cells")
    cell_volume = 2.0 * np.pi * radii * dx * dx
    bi, bj = np.nonzero(border_arr)
    b_vol = cell_volume[bi]
    # Solid occupancy per border cell, weighted by solid_i * V_i rather than V_i
    # alone (see the note at the end of this function). No solid field -> ones,
    # which reproduces the volume-only weighting exactly.
    try:
        solid_field = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
        if solid_field.shape == border_arr.shape:
            b_solid = solid_field[bi, bj]
        else:
            b_solid = np.ones_like(b_vol)
    except (AttributeError, ValueError):
        b_solid = np.ones_like(b_vol)
    b_r = radii[bi]
    b_z = z_centers[bj]
    for center, sphere_radius in specs:
        zc = center[1]
        area_sphere = 0.0
        for z in z_centers:
            z_lo = max(z - 0.5 * dx, zc - sphere_radius)
            z_hi = min(z + 0.5 * dx, zc + sphere_radius)
            if z_hi > z_lo:
                area_sphere += 2.0 * np.pi * sphere_radius * (z_hi - z_lo)
        if area_sphere <= 0.0:
            continue
        if len(specs) == 1:
            sel = np.ones(bi.shape, dtype=bool)
        else:
            d2 = (b_r - center[0]) ** 2 + (b_z - zc) ** 2
            d2_all = np.minimum.reduce([
                (b_r - c[0]) ** 2 + (b_z - c[1]) ** 2 for c, _ in specs])
            sel = d2 <= d2_all + 1e-30
        if not sel.any():
            continue
        # Weight by the cell's SOLID VOLUME, not its volume. The old form gave every
        # surface cell the same S/V, so a bottom-pole cell holding 18 % of a full
        # cell's solid was heated 5.5x faster per unit mass (measured: two points on
        # ONE surface 61 K apart at t = 100 s). With solid_i * V_i:
        #     sum_i A_i = A_sphere * sum(solid_i V_i)/sum(solid_j V_j) = A_sphere
        # and A_i/(rho_i V_i) is constant, which is what "uniform flux over the
        # sphere" requires. solid_i*V_i is also the physical proxy for the surface
        # patch inside cell i -- the quantity strictGeometry gets from PLIC.
        vol = b_vol[sel] * b_solid[sel]
        total = float(vol.sum())
        if total <= 0.0:
            # No solid in the selected cells: fall back to volume weighting.
            vol = b_vol[sel]
            total = float(vol.sum())
            if total <= 0.0:
                continue
        share = area_sphere * vol / total
        np.add.at(areas, (bi[sel], bj[sel]), share)
    return areas


def _cartesian_sphere_cell_areas(lb, specs, border):
    """Exact per-cell sphere-patch areas on a Cartesian 3-D grid.

    Replaces the Monte-Carlo/nearest-corner book that shipped until 2026-11-05: it
    dropped the whole sample area into whichever cell owned the sample's lower
    corner, so 35 % of the surface cells received no radiation at all and the rest
    were off by a median factor 2 (measured on the Park R=12.7 mm sphere at
    DX=1 mm: 2661 heated cells vs 3002 real patches).  ``cartesian_sphere_patch_areas``
    integrates the geometric patch, so ``Sigma = 4 pi R^2`` to round-off and
    Archimedes' row invariant holds exactly.
    """
    from LBM.GEO._volume_fraction import cartesian_sphere_patch_areas

    dx = float(lb.dx)
    shape = np.asarray(border).shape
    areas = np.zeros(shape, dtype=np.float64)
    for center, sphere_radius in specs:
        patch = cartesian_sphere_patch_areas(shape, dx, center, float(sphere_radius))
        np.maximum(areas, patch, out=areas)
    if not np.any(areas > 0.0):
        raise ValueError("analyticSphere radiation found no 3D surface cells")
    return areas


def _analytic_sphere_surface_sv(lb, solid, config, border):
    specs = _sphere_specs(solid, config)
    _validate_analytic_spheres(lb, specs)
    rad_cfg = config.get("radiationProperties", {})
    fraction = float(
        solid.get("radiationSurfaceAreaFraction", rad_cfg.get("surfaceAreaFraction", 1.0))
    )
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("radiationProperties.surfaceAreaFraction must be in [0, 1]")
    dx = float(lb.dx)
    if hasattr(lb, "r_field"):
        cell_area = _axis_sphere_cell_areas(lb, specs, border) * fraction
        radius = (np.arange(lb.nr, dtype=np.float64) + 0.5) * dx
        cell_volume = 2.0 * np.pi * radius[:, None] * dx**2
    elif np.asarray(border).ndim == 3:
        for retired in ("radiationSurfaceAreaSamplesPerCell", "surfaceAreaSamplesPerCell"):
            if solid.get(retired) is not None or rad_cfg.get(retired) is not None:
                raise ValueError(
                    f"radiationProperties.{retired} was removed: the 3D analytic-sphere "
                    "surface-area book is now geometric (exact per-cell sphere patch, "
                    "Sigma = 4 pi R^2), so there is nothing to sample. Delete the key."
                )
        cell_area = _cartesian_sphere_cell_areas(lb, specs, border) * fraction
        cell_volume = np.full(cell_area.shape, dx**3, dtype=np.float64)
    else:
        raise ValueError("analyticSphere radiation is supported for LBM_ax and LBM3D")

    target_area = fraction * sum(4.0 * np.pi * radius**2 for _, radius in specs)
    local_sv = np.divide(
        cell_area,
        cell_volume,
        out=np.zeros_like(cell_area),
        where=cell_volume > 0.0,
    )
    integrated_area = float(np.sum(local_sv * cell_volume))
    return local_sv, target_area, integrated_area


def _strict_geometry_surface_sv(lb, solid, config, geo_dict):
    """Per-cell S/V from strict cut-cell interface areas (all solver formats).

    Consumes ``metrics["interface_area"]`` -- the PLIC patches (m² per cell,
    per-unit-depth in 2D) produced by ``volumeFraction: true`` and renormalized to
    the real surface measure. ``Σ (S/V)·V_cell = A_target`` holds to machine
    precision, so the Stefan-Boltzmann power is grid-invariant.
    """
    if not geo_dict:
        raise ValueError("surfaceAreaMode=strictGeometry requires loaded geometry zones")
    zone = solid.get("zone")
    names = (
        list(geo_dict)
        if zone == "ALL"
        else list(zone) if isinstance(zone, _SEQ_TYPES) else [zone]
    )
    rad_cfg = config.get("radiationProperties", {})
    fraction = float(
        solid.get("radiationSurfaceAreaFraction", rad_cfg.get("surfaceAreaFraction", 1.0))
    )
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("radiationProperties.surfaceAreaFraction must be in [0, 1]")

    shape = _field_mask_shape(lb)
    area = np.zeros(shape, dtype=np.float64)
    covered = np.zeros(shape, dtype=bool)
    target_area = 0.0
    for name in names:
        data = geo_dict.get(name)
        if data is None:
            raise ValueError(f"surfaceAreaMode=strictGeometry: unknown zone '{name}'")
        metrics = data[3] if len(data) > 3 and data[3] else {}
        patch = metrics.get("interface_area")
        if patch is None:
            raise ValueError(
                f"surfaceAreaMode=strictGeometry requires strict cut-cell geometry on "
                f"zone '{name}' — set geometry.{name}.volumeFraction: true"
            )
        patch = np.asarray(patch, dtype=np.float64)
        if patch.shape != shape:
            raise ValueError(
                f"strictGeometry interface area shape {patch.shape} does not match "
                f"field shape {shape}"
            )
        if np.any(covered & (patch > 0.0)):
            raise ValueError(
                f"surfaceAreaMode=strictGeometry: zones overlap on interface cells "
                f"(zone '{name}'); load overlapping radiating zones as separate "
                f"solid entries"
            )
        covered |= patch > 0.0
        area = np.maximum(area, patch)
        target_area += float(metrics.get("interface_area_target") or 0.0)
    target_area *= fraction
    area *= fraction

    dx = float(lb.dx)
    if hasattr(lb, "r_field"):  # LBM_ax: revolved annulus cell volumes
        radius = (np.arange(lb.nr, dtype=np.float64) + 0.5) * dx
        cell_volume = (2.0 * np.pi * radius[:, None] * dx * dx) * np.ones(shape)
    elif shape[-1] > 1:  # LBM3D
        cell_volume = np.full(shape, dx**3, dtype=np.float64)
    else:  # LBM2D planar: per-unit-depth cell volume (m^2 per 1 m depth)
        cell_volume = np.full(shape, dx * dx, dtype=np.float64)
    local_sv = np.divide(
        area, cell_volume, out=np.zeros_like(area), where=cell_volume > 0.0
    )
    integrated_area = float(np.sum(local_sv * cell_volume))
    return local_sv, target_area, integrated_area


def _solid_zone_names(solid, geo_dict):
    zone = solid.get("zone")
    if zone == "ALL" and geo_dict:
        return list(geo_dict)
    return list(zone) if isinstance(zone, _SEQ_TYPES) else [zone]


def _zones_have_plic_areas(geo_dict, names) -> bool:
    """True when every radiating zone carries PLIC interface-area patches.

    Patches exist only for zones loaded with ``volumeFraction: true`` (spheres get
    them renormalized to the exact analytic area).
    """
    if not names or not geo_dict:
        return False
    for name in names:
        data = geo_dict.get(name)
        if not data or len(data) <= 3 or not data[3]:
            return False
        if data[3].get("interface_area") is None:
            return False
    return True


def _zones_are_single_sphere(config, names) -> bool:
    if len(names) != 1:
        return False
    spec = (config.get("geometry") or {}).get(names[0]) or {}
    return spec.get("type") == "sphere"


def _resolve_surface_area_mode(solid, config, geo_dict, logger) -> str:
    """Resolve ``surfaceAreaMode`` -- explicit wins, else surface-only default.

    Default: radiation acts on SURFACE cells only, not every porous cell. Auto
    picks the strictest available measure:

    1. PLIC strict areas present -> ``strictGeometry`` (``Σ (S/V)·V = A`` exact);
    2. single sphere zone -> ``analyticSphere`` (exact 4πR² on border cells);
    3. otherwise -> ``volumetricSV`` with an actionable warning (legacy behaviour).
    """
    explicit = solid.get(
        "radiationSurfaceAreaMode", (config.get("radiationProperties") or {}).get("surfaceAreaMode")
    )
    if explicit is not None:
        return str(explicit)
    names = _solid_zone_names(solid, geo_dict)
    if _zones_have_plic_areas(geo_dict, names):
        logger.info(
            "  surfaceAreaMode auto -> strictGeometry (PLIC interface areas present; "
            "surface-cell-only radiation)"
        )
        return "strictGeometry"
    if _zones_are_single_sphere(config, names):
        logger.info(
            "  surfaceAreaMode auto -> analyticSphere (exact sphere area on surface "
            "cells only)"
        )
        return "analyticSphere"
    logger.warning(
        "  surfaceAreaMode auto -> volumetricSV fallback: S/V acts on EVERY porous "
        "cell (radiation over-weights surface exchange). For surface-only radiation "
        "enable geometry.<zone>.volumeFraction: true (PLIC strict area, any shape) "
        "or set surfaceAreaMode: analyticSphere (spheres), or — for a bed FILLING "
        "an axisymmetric tube — surfaceAreaMode: axialCylinderShell (lateral "
        "surface only). NOTE the auto resolver deliberately does NOT pick "
        "axialCylinderShell itself: it would change the answer for every existing "
        "full-section bed config in silence, so it is opt-in."
    )
    return "volumetricSV"


def _border_layer_sv(s, dist, dx, absorption_coeff, layer):
    """Zuk (2022) Eq.22 border-layer absorption as a per-cell S/V field.

    ``a_s^b = a_s^{b,actual} · λ / V^{1/3}`` inside ``0 < dist ≤ λ``, 0 in the bulk
    (their Table 6), with V^{1/3} taken as ``dx``. The per-cell optical depth
    ``a_s^b · dx = a_s^{b,actual} · λ`` is the grid-independent quantity Eq.22 aims
    at; the shell's TOTAL absorption still grows under refinement (a property of the
    paper's own formula -- quote the cell size when comparing legs).

    ``dist`` is in CELLS (scipy EDT of the solid mask); returns
    ``(sv_field, shell_mask)``.
    """
    shell = (s > 0) & (dist > 0) & (dist <= layer / dx + 1e-9)
    sv = np.zeros(np.shape(s), dtype=np.float64)
    sv[shell] = absorption_coeff * layer / dx
    return sv, shell


def _cell_volumes(lb, shape) -> np.ndarray:
    """Physical volume of every cell [m^3] -- ONE definition for every book.

    ax: revolved annulus ``2*pi*r*dx^2``; 3D: ``dx^3``; 2D planar: ``dx^2`` (per
    metre depth). Mirrors ``_strict_geometry_sv`` so either path integrates alike.
    """
    dx = float(lb.dx)
    if hasattr(lb, "r_field"):  # LBM_ax marker: revolved annulus volumes
        radius = (np.arange(lb.nr, dtype=np.float64) + 0.5) * dx
        return (2.0 * np.pi * radius[:, None] * dx * dx) * np.ones(shape)
    if shape[-1] > 1:  # LBM3D
        return np.full(shape, dx**3, dtype=np.float64)
    return np.full(shape, dx * dx, dtype=np.float64)  # LBM2D, per metre depth


def _interface_area(lb, mask) -> float:
    """Staircase area [m^2] of the solid/fluid interface of ``mask``.

    Every cell face between a solid cell and a non-solid neighbour contributes its
    own area, so this converges to the true area as ``dx`` shrinks (for a sphere
    within O(dx/R), no systematic factor) -- the property the border-band energy
    book needs and the old ``a_s*lambda/dx`` S/V lacked. Face areas are
    geometry-aware: ax revolved, 3D ``dx^2``, 2D ``dx`` per metre depth.
    """
    m = np.asarray(mask) > 0.0
    dx = float(lb.dx)
    if hasattr(lb, "r_field"):  # LBM_ax: (nr, nz)
        nr = m.shape[0]
        r_cell = (np.arange(nr, dtype=np.float64) + 0.5) * dx
        r_face = (np.arange(nr - 1, dtype=np.float64) + 1.0) * dx
        area = 0.0
        if nr > 1:
            diff_r = m[:-1, :] != m[1:, :]
            area += float(np.sum(diff_r * (2.0 * np.pi * r_face * dx)[:, None]))
        if m.shape[1] > 1:
            diff_z = m[:, :-1] != m[:, 1:]
            area += float(np.sum(diff_z * (2.0 * np.pi * r_cell * dx)[:, None]))
        return area
    if m.shape[-1] > 1:  # LBM3D
        return dx * dx * float(np.count_nonzero(m[:-1, :, :] != m[1:, :, :])
                               + np.count_nonzero(m[:, :-1, :] != m[:, 1:, :])
                               + np.count_nonzero(m[:, :, :-1] != m[:, :, 1:]))
    return dx * float(np.count_nonzero(m[:-1, :] != m[1:, :])
                      + np.count_nonzero(m[:, :-1] != m[:, 1:]))


# Midpoint subdivisions per direction for the 2-D analytic band book
# (``_band_cell_integrals`` inside ``_band_weights_analytic``).
_BAND_SUBDIVISIONS = 8

# Midpoint subdivisions per direction for the 3-D analytic band book
# (``GEO/sdf.band_cell_integrals_3d``, ``radiationProperties.bandSdfSub``).
# Four holds the sampled shell volume to <1 % at dx = 1 mm while keeping the
# 27^3-cell box under 1.3e6 samples (init-time only).
_BAND_SDF_SUB_3D = 4


def _band_weights_3d_analytic(lb, s, solid, dx, area, abs_coeff, layer, sub):
    """Raw 3-D Beer-Lambert cell integrals for ``bandSdfMode=analytic``.

    Radius comes from the PLIC patch area (``A = 4 pi R^2``, the same input the
    axisymmetric analytic branch reads) and the centre from the volume-weighted
    centroid of the occupancy field.  Returning the *unnormalised* integral keeps
    the caller in charge of ``gain*area``, so the absorbed total cannot move --
    only its distribution does (audit 5.134.2).
    """
    from .GEO.sdf import band_cell_integrals_3d

    if area is None or float(area) <= 0.0:
        raise ValueError(
            "radiationProperties.bandSdfMode: analytic needs the PLIC patch area "
            "(surfaceAreaMode: strictGeometry, or a geometry zone whose patches "
            "carry areas) to fix the sphere radius; the staircase interface area "
            "would put a biased R into a_s*exp(-a_s*d). Use bandSdfMode: mask "
            "(the default) when no patch area is available"
        )
    radius = float(np.sqrt(float(area) / (4.0 * np.pi)))
    vol = _cell_volumes(lb, np.shape(solid))
    wgt = np.asarray(s, dtype=np.float64) * vol
    total = float(wgt.sum())
    if total <= 0.0:
        raise ValueError(
            "radiationProperties.bandSdfMode: analytic got an empty occupancy "
            "field (zero solid volume), so the sphere centre is undefined"
        )
    idx = np.indices(np.shape(solid), dtype=np.float64)
    centre = tuple(
        float((wgt * (idx[axis] + 0.5) * float(dx)).sum() / total)
        for axis in range(3)
    )
    integral, fill = band_cell_integrals_3d(
        np.shape(solid), float(dx), centre, radius, float(abs_coeff), float(layer),
        sub=int(sub),
    )
    s_frac = np.clip(np.asarray(s, dtype=np.float64), 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(fill > 1e-12, s_frac * integral / np.where(fill > 1e-12, fill, 1.0), 0.0)
    return np.where(solid, w, 0.0)


def _band_gas_film_sv(lb, s, dx, abs_coeff, layer, total_sv_dv):
    """Gas-side band share: S/V on the gas film within layer of the surface.

    OpenFOAM heterogeneousP1 absorbs the band dose in the GAS boundary layer
    (as: 0, borderAs: 180, borderL: 1.5e-3), not in the solid shell. The band
    total is conserved exactly: the caller passes total_sv_dv (the share it
    removed from the solid book, in m^2 of S/V dV) and this routine redistributes
    it over gas cells with the Beer-Lambert profile exp(-a_s*d), d measured from
    the solid surface into the gas.
    """
    from .GEO.sdf import sdf_from_mask

    sv_host = np.asarray(s, dtype=np.float64)
    solid = sv_host > 0.0
    gas = ~solid
    if not np.any(gas):
        raise ValueError(
            "radiationProperties.gasAbsorbedFraction > 0 needs gas cells around "
            "the solid: this field is solid everywhere, so the band share has "
            "nowhere to land"
        )
    sdf_m = sdf_from_mask(solid, float(dx))  # positive inside the solid
    depth_gas = -sdf_m  # positive in the gas, metres from the surface
    layer = float(layer)
    film = gas & (depth_gas >= 0.0) & (depth_gas <= layer)
    if not np.any(film):
        raise ValueError(
            "radiationProperties.gasAbsorbedFraction > 0 found no gas cell within "
            "bandThickness of the solid surface: the gas film needs at least one "
            "cell, so either bandThickness >= dx or the band has no gas side"
        )
    vol = _cell_volumes(lb, np.shape(sv_host))
    w = np.where(film,
                 np.exp(-float(abs_coeff) * np.clip(depth_gas, 0.0, layer)) * vol,
                 0.0)
    total_w = float(w.sum())
    if total_w <= 0.0:
        raise ValueError(
            "radiationProperties.gasAbsorbedFraction > 0 produced an empty gas "
            "film weight set (all weights underflowed); check "
            "bandAbsorption/bandThickness"
        )
    sv = np.where(film,
                  float(total_sv_dv) * w / total_w / np.where(vol > 0.0, vol, 1.0),
                  0.0)
    diag = {
        "cells": int(np.count_nonzero(film)),
        "depth_max": float(np.max(depth_gas[film])),
        "depth_min": float(np.min(depth_gas[film])),
    }
    return sv, diag

def _split_band_gas_share(local_sv, fraction):
    """Split a band S/V field into (solid, gas) shares, conserving the total.

    ``radiationProperties.gasAbsorbedFraction``: the share of the absorbed band
    power that lands in the GAS phase.  OpenFOAM heterogeneousP1 absorbs the
    border-layer power with ``borderAs``/``borderL`` inside the gas, so its parity
    value is 1.0; the historical all-solid book is 0.0.

    The two returns are exact complements: ``f=0`` returns ``local_sv`` unchanged
    and a zero gas field, ``f=1`` returns a zero solid field and ``local_sv`` as
    the gas field.  Support (``shell``) is already baked into ``local_sv``; the
    caller keeps applying it to the solid share only, because the gas channel is
    gated on the void fraction, not on the shell mask.
    """
    sv = np.asarray(local_sv, dtype=np.float64)
    f = float(fraction)
    if f == 0.0:
        return sv, np.zeros_like(sv)
    if f == 1.0:
        return np.zeros_like(sv), sv.copy()
    gas = sv * f
    return sv - gas, gas  # subtracted, so the two shares re-sum to `sv` to 1 ulp


def _fluid_radiation_field(lb):
    """The gas-phase radiation field (S/V*dx) of this solver, or None."""
    ts_obj = getattr(lb, "TS", None)
    if ts_obj is None:
        return None
    return getattr(ts_obj, "fluid_radiation_surface", None)


def _write_fluid_radiation_band(lb, gas_sv, solid_sv, logger, fraction):
    """Install the gas share of a band source into the fluid radiation field.

    The dose is only worth moving into the gas if the kernels can read it there:
    every gas-radiation block is gated on the cell holding gas (``rho > tol``) and
    the 3D block adds ``solid < 1`` (a cell with no void carries no gas). A share
    landing on such cells is silent power loss, so it is counted here and reported
    loudly rather than vanishing.
    """
    field = _fluid_radiation_field(lb)
    if field is None:
        raise ValueError(
            "radiationProperties.gasAbsorbedFraction > 0 needs a gas-phase "
            "radiation field, and this solver has none: the band dose would be "
            "split into a share that no kernel ever reads (silent power loss)."
        )
    sv = np.asarray(gas_sv, dtype=np.float64)
    if not np.any(sv > 0.0):
        return
    shape = np.shape(sv)
    is_ax = hasattr(lb, "r_field")
    model = getattr(getattr(lb, "TS", None), "radiation_model", None)
    if not is_ax and model is not None:
        name = str(getattr(model, "name", model)).split(".")[-1]
        if name != "SURFACE_UNIFORM":
            raise ValueError(
                "radiationProperties.gasAbsorbedFraction > 0 needs "
                "radiation_model = SURFACE_UNIFORM (the only model whose kernel "
                f"reads the gas field); this solver runs {name}."
            )
    vol = _cell_volumes(lb, shape)
    weight = float(np.sum(sv * vol))
    dead = np.zeros(shape, dtype=bool)
    reasons = []
    solid_field = getattr(lb, "solid", None)
    if np.ndim(sv) == 3 and solid_field is not None:
        occ = np.asarray(solid_field.to_numpy())
        if occ.shape == shape:
            no_void = occ >= 1.0 - 1.0e-12
            if np.any(no_void):
                dead |= no_void
                reasons.append("no void (solid >= 1)")
    rho_field = getattr(lb, "rho", None)
    if rho_field is not None:
        rho = np.asarray(rho_field.to_numpy())
        if rho.shape == shape:
            no_gas = rho <= 1.0e-12
            if np.any(no_gas):
                dead |= no_gas
                reasons.append("no gas (rho <= 0)")
    lost = float(np.sum(sv[dead] * vol[dead])) if np.any(dead) else 0.0
    lost_share = lost / weight if weight > 0.0 else 0.0
    if lost_share > 0.05:
        raise ValueError(
            f"radiationProperties.gasAbsorbedFraction={fraction:g} puts "
            f"{100.0 * lost_share:.1f} % of the gas-phase band dose on cells the "
            f"gas radiation kernel cannot absorb ({' and '.join(reasons)}): the "
            "band support has to reach gas-bearing cells for a gas-parity leg"
        )
    if lost_share > 1.0e-9:
        logger.warning(
            "  band radiation: %.3g %% of the gas-phase share (%.6g m^2 of "
            "S/V dV) sits on cells with %s and is silently dropped; widen the "
            "band support to keep the whole gas share",
            100.0 * lost_share, lost, " and ".join(reasons),
        )
    field.from_numpy(np.asarray(sv * float(lb.dx), dtype=np.float32))
    if hasattr(lb, "_fluid_radiation_active"):
        lb._fluid_radiation_active = True
    logger.info(
        "  band radiation phase split: gasAbsorbedFraction=%g -> gas S/V dV=%.6g "
        "m^2 on %d cells (solid share %.6g m^2, dropped %.3g %%)",
        float(fraction), weight, int(np.count_nonzero(sv > 0.0)),
        float(np.sum(np.asarray(solid_sv, dtype=np.float64) * vol)),
        100.0 * lost_share,
    )

def _band_sv_continuous(
    lb, s, dx, abs_coeff, layer, area=None, area_fraction=1.0, passes=1.0,
    volume_weighting="cell", support="shell", sdf_mode="mask", sdf_sub=None,
):
    """SDF-driven continuous Beer-Lambert band book.

    For an analytic sphere with ``support='shell'`` the geometric cell-integral path
    is reconciled to PLIC occupancy and takes precedence over ``volume_weighting``
    **unless** ``volume_weighting='solid'`` is requested explicitly: that key opts
    out of the analytic cell-integral (which under-deposits in the outermost layer:
    65.21 % of the band power lands in the first 1.25 mm against an analytic 86.75 %)
    and uses the solid-volume continuous book instead -- the same arithmetic the 3D
    book uses (defect 7 / L17 parity A/B, ``tests/docs/experiments/park6_3d_2026-11-01/``).
    ``support`` selects shell or whole-particle participation; ``passes`` scales
    total optical depth.
    """
    from .GEO.sdf import band_cell_integrals, continuous_band_weights, sdf_from_mask

    if volume_weighting not in ("cell", "solid"):
        raise ValueError(
            f"_band_sv_continuous: unknown volume_weighting {volume_weighting!r}; "
            "use cell | solid"
        )
    if support not in ("shell", "particle"):
        raise ValueError(
            f"_band_sv_continuous: unknown support {support!r}; use shell | particle"
        )
    if sdf_mode not in ("mask", "analytic"):
        raise ValueError(
            f"radiationProperties.bandSdfMode: unknown mode {sdf_mode!r}; use mask "
            "(default: distance-transform quantisation, the historical book) | "
            "analytic (3-D volume integral of a_s*exp(-a_s*d) over every cell; "
            "same absorbed total, dose-weighted mean depth within 2 % of "
            "Beer-Lambert instead of quantised to the cell that owns the centre)"
        )
    if sdf_mode == "analytic" and np.ndim(s) != 3:
        raise ValueError(
            "radiationProperties.bandSdfMode: analytic is wired for LBM3D only "
            f"(this field is {np.ndim(s)}-D). The axisymmetric book already "
            "integrates the band analytically (band_cell_integrals) and 2-D has no "
            "volume integral to take, so both must leave the key at mask"
        )
    area_patch = area
    solid = np.asarray(s, dtype=float) > 0.0
    sdf_m = None
    analytic = None
    analytic_shell_integral = False
    if area is not None and float(area) > 0.0 and np.ndim(s) == 2:
        # Analytic sphere SDF when the PLIC patches carry the true area: A = 4 pi R^2
        # gives R exactly, the body sits on the axis and z_centre is the
        # volume-weighted centroid -- no half-cell quantisation from a mask EDT.
        radius = float(np.sqrt(float(area) / (4.0 * np.pi)))
        k = np.arange(np.shape(s)[0]) + 0.5
        r_m = k * float(dx)
        z_m = (np.arange(np.shape(s)[1]) + 0.5) * float(dx)
        wgt = np.where(solid, r_m[:, None], 0.0)
        z0 = float((wgt * z_m[None, :]).sum() / max(wgt.sum(), 1e-30))
        sdf_m = radius - np.sqrt(np.maximum((r_m[:, None] - 0.0) ** 2 + (z_m[None, :] - z0) ** 2, 0.0))
        analytic = (radius, z0)
    if sdf_m is None:
        sdf_m = sdf_from_mask(solid, float(dx))
    vol = _cell_volumes(lb, np.shape(s))
    if area is None:
        area = _interface_area(lb, solid)
    area_eff = float(area) * float(area_fraction)
    s_occ = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    gain = float(1.0 - np.exp(-float(passes) * float(abs_coeff) * float(layer)))
    w_int = None
    if sdf_mode == "analytic" and support == "shell":
        w_int = _band_weights_3d_analytic(
            lb, s, solid, float(dx), area_patch, float(abs_coeff), float(layer),
            int(sdf_sub) if sdf_sub else _BAND_SDF_SUB_3D,
        )
        analytic_shell_integral = False
    if analytic is not None and support == "shell" and volume_weighting != "solid":
        w_int, fill = band_cell_integrals(np.shape(s), float(dx), analytic[0],
                                          analytic[1], float(abs_coeff),
                                          float(layer),
                                          sub=int(_BAND_SUBDIVISIONS))
        s_frac = np.clip(np.asarray(s, dtype=np.float64), 0.0, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            w_int = np.where(fill > 1e-12, s_frac * w_int / np.where(fill > 1e-12, fill, 1.0), 0.0)
        w_int = np.where(solid, w_int, 0.0)
        analytic_shell_integral = float(w_int.sum()) > 0.0
    if w_int is not None and float(w_int.sum()) > 0.0:
        w = w_int / float(w_int.sum())
        weight = "volume-integral"
    else:
        w, _single_pass_gain = continuous_band_weights(
            sdf_m, solid, float(dx), float(abs_coeff), float(layer),
            cell_volume=vol,
            solid_fraction=s_occ if volume_weighting == "solid" else None,
            support=support,
            passes=passes,
        )
        gain = float(1.0 - np.exp(-float(passes) * float(abs_coeff) * float(layer)))
        weight = "solid-weighted-centre" if volume_weighting == "solid" else "cell-weighted-centre"
    sv = np.zeros_like(np.asarray(s, dtype=float))
    if gain > 0.0 and w.sum() > 0.0:
        sv = gain * area_eff * w / np.where(vol > 0.0, vol, 1.0)
    shell = w > 0.0
    diag = {"gain": gain, "area": float(area), "share": "continuous",
            "weight": weight, "sdf_mode": sdf_mode,
            "area_fraction": float(area_fraction), "cells": int(shell.sum()),
            "volume_weighting": (
                "geometric-shell-integral" if analytic_shell_integral else volume_weighting
            ),
            "configured_volume_weighting": volume_weighting,
            "support": support,
            "depth_max": float(np.max(np.where(solid, sdf_m, -1.0)))}
    return sv, shell, diag


def _band_sv_physical(
    lb, s, dist, dx, abs_coeff, layer, band_form, area=None, area_cells=None,
    area_fraction=1.0, passes=1.0,
):
    """Grid-independent border-band S/V field (``bandEnergyBook``).

    Zuk Eq.22's per-cell optical depth is grid-independent but its INTEGRATED power
    grows as ``1/dx``: measured equivalent absorbed area 0.405x the sphere at
    dx = 1 mm and 0.81x at 0.5 mm.

    ``passes`` multiplies the optical depth, ``gain = 1 - exp(-passes*a_s*lambda)``:
    two shell layers mean 2 passes head-on and 3-4 oblique/reflected. ``passes=1`` is
    bit-identical to the historical book, ``a_s``/``lambda`` are never modified, and
    ``passes`` scales the TOTAL only (the depth profile stays single-pass). OF's
    ``heterogeneousP1`` reads 0.51-0.63 against 0.237 for one pass: do not fit ``a_s``
    to close that 1.4-1.7x gap.

    Book: ``P = G*A*sigma*(Tamb^4 - T^4)`` independent of ``dx``, with
    ``sum_i (S/V)_i * V_i = G*A``; Beer-Lambert (``volumetric``) and uniform
    (``surfaceFlux``) splits give the SAME total. Returns ``(sv, shell, diagnostics)``.
    """
    shell = (s > 0) & (dist > 0) & (dist <= layer / dx + 1e-9)
    # EVERY PLIC PATCH BELONGS TO THE BAND: a cut cell can sit OUTSIDE the EDT shell
    # because the geometry's distance field is 0 there while PLIC occupancy is > 0.
    # Measured on the 879 K pellet: 34 of 51 cut cells in the band, A_cells =
    # 0.76*A, the TOP CAP lost its share and the leeward pole stayed ~390 K colder.
    # Union the patch cells into the shell, then sum(sv*V) = G*A on the PLIC measure.
    if area_cells is not None:
        patch = np.clip(np.asarray(area_cells, dtype=np.float64), 0.0, None)
        shell = shell | ((s > 0) & (patch > 0))
    vols = _cell_volumes(lb, np.shape(s))
    v_shell = float(np.sum(vols[shell])) if np.any(shell) else 0.0
    if area is None:
        area = _interface_area(lb, s)
    area = float(area)
    gain = float(1.0 - np.exp(-float(passes) * abs_coeff * layer))
    sv = np.zeros(np.shape(s), dtype=np.float64)
    # SHARE BY SOLID, NOT BY CELL VOLUME: a PLIC sphere leaves outer band cells
    # partially filled, so a volume-proportional share deposits power into 1/100 of
    # the mass (measured: the skin reached 858 K in 20 s and conducted a spurious
    # +25...31 K inwards). Weight by the solid each cell contains; total stays G*A.
    solid_w = np.where(shell, np.clip(s, 0.0, 1.0) * vols, 0.0)
    v_solid = float(np.sum(solid_w)) if np.any(shell) else 0.0
    # SHARE BY INTERFACE AREA when the strict-geometry patches give one: radiation
    # arrives at the SURFACE, so a band cell's power follows the interface area it
    # owns. The solid-weight fallback put the power 0.5...1.5 mm deep and left the
    # outer cells ~58 K colder than OpenFOAM at 100 s (a factor ~30 in local kinetics).
    a_cells = np.zeros(np.shape(s), dtype=np.float64)
    a_sum = 0.0
    if area_cells is not None:
        a_cells = np.where(shell, np.clip(np.asarray(area_cells, dtype=np.float64), 0.0, None), 0.0)
        # Multiplied by solid content so thin cells do not absorb a full cell's power;
        # the total stays normalised to G*A.
        a_cells = a_cells * np.clip(s, 0.0, 1.0)
        a_sum = float(np.sum(a_cells))
    share_by_area = a_sum > 0.0
    w_cell = a_cells if share_by_area else solid_w
    w_sum = a_sum if share_by_area else v_solid
    # SHARE MODE PROBE: LBM_BAND_SHARE=uniform deposits per unit cell volume,
    # =solid per unit solid mass. Unset -> interface-area book, bitwise unchanged.
    _share_mode = __import__("os").environ.get("LBM_BAND_SHARE", "area")
    if _share_mode == "uniform":
        w_cell = np.where(shell, vols, 0.0)
        w_sum = v_shell
    elif _share_mode == "solid":
        w_cell = solid_w
        w_sum = v_solid
    # EXPOSED AREA FRACTION: G = 1-exp(-a_s*lambda) is OPTICS, emissivity is
    # MATERIAL, how much of the particle sees the furnace is GEOMETRY. A pellet in a
    # TGA cup radiates f*4*pi*R^2 (measured A_rad = 0.33*4*pi*R^2 for this rig);
    # f = 1.0 is the default and reproduces the old book bitwise.
    if not (0.0 < float(area_fraction) <= 1.0):
        raise ValueError(
            f"radiationProperties.exposedAreaFraction must be in (0, 1]; got "
            f"{area_fraction}.  It is the geometric fraction of the particle "
            f"surface that sees the furnace (TGA support/cup masking), not a "
            f"tuning parameter for matching a measured curve."
        )
    area_eff = area * float(area_fraction)
    if v_shell > 0.0 and area_eff > 0.0 and w_sum > 0.0:
        if band_form == "volumetric":
            # Beer-Lambert weights: optical depth a_s*d, d = cell-centre depth below
            # the interface; normalised so the cell integrals sum to G*A.
            depth = np.where(shell, np.maximum(dist - 0.5, 0.0) * dx, 0.0)
            weights = np.where(shell, np.exp(-abs_coeff * depth), 0.0)
            weights = weights * (1.0 - np.exp(-abs_coeff * dx))
            ww = weights * w_cell
            ww_sum = float(np.sum(ww))
            if ww_sum > 0.0:
                sv[shell] = gain * area_eff * ww[shell] / ww_sum / vols[shell]
        else:
            sv[shell] = gain * area_eff * w_cell[shell] / w_sum / vols[shell]
    return sv, shell, {
        "area": area,
        "volume": v_shell,
        "solid_volume": v_solid,
        "area_sum": a_sum,
        "share": (
            "uniform"
            if _share_mode == "uniform"
            else "solid"
            if _share_mode == "solid"
            else "interface_area"
            if share_by_area
            else "solid"
        ),
        "gain": gain,
        "area_fraction": float(area_fraction),
    }


def _cylinder_shell_surface_sv(lb, s):
    """``axialCylinderShell``: lateral surface of a full-cross-section cylinder.

    The wall-facing area of a bed in an axisymmetric tube is the outer LATERAL
    cylinder ``2*pi*R_built*L_zone``; no other mode expresses it (``analyticSphere``
    needs spheres, ``strictGeometry`` raises on clipped cylinders, ``volumetricSV``
    measured 100000 m^-1 on all 18876 cells = 750x the true area).

    LATERAL only: interior zone ends are interfaces to their neighbours and deciding
    which ends are exposed needs knowledge this helper lacks (for these long thin
    beds the lateral surface dominates, 6.13e-3 m^2 against 1.41e-3 m^2 of ends), so
    a bed whose ends see the furnace is under-counted by that ratio.

    Exact by construction: ``cell_area = 2*pi*R_built*dx`` on the outermost solid row,
    ``cell_volume = 2*pi*r_centre*dx^2``, hence ``sum(cell_area) = target_area``.
    """
    if not hasattr(lb, "r_field"):
        raise ValueError(
            "surfaceAreaMode=axialCylinderShell is axisymmetric (LBM_ax only): "
            "a full-cross-section cylinder is a disc in ax and has no "
            "counterpart in the Cartesian formats"
        )
    dx = float(lb.dx)
    mask = np.asarray(s, dtype=np.float64) > 0.0
    if not np.any(mask):
        raise ValueError(
            "surfaceAreaMode=axialCylinderShell: this zone has no solid cell"
        )
    rows = np.nonzero(mask.any(axis=1))[0]
    i_out = int(rows.max())
    if not mask[0].any():
        raise ValueError(
            "surfaceAreaMode=axialCylinderShell: the zone does not reach the "
            f"axis (row 0 is empty; solid rows {int(rows.min())}..{i_out}). This "
            "mode describes a bed FILLING the tube cross-section; use "
            "volumetricSV or analyticSphere for a partial or annular zone"
        )
    nz_zone = int(np.count_nonzero(mask[i_out]))
    if nz_zone == 0:
        raise ValueError(
            "surfaceAreaMode=axialCylinderShell: the outermost solid row is empty"
        )
    r_built = (i_out + 1) * dx  # outer FACE radius of the last row
    length = nz_zone * dx
    target_area = 2.0 * np.pi * r_built * length

    cell_area = np.zeros_like(mask, dtype=np.float64)
    cell_area[i_out] = np.where(mask[i_out], 2.0 * np.pi * r_built * dx, 0.0)
    radius = (np.arange(lb.nr, dtype=np.float64) + 0.5) * dx
    cell_volume = 2.0 * np.pi * radius[:, None] * dx**2
    local_sv = np.divide(
        cell_area, cell_volume, out=np.zeros_like(cell_area),
        where=cell_volume > 0.0,
    )
    integrated_area = float(np.sum(local_sv * cell_volume))
    return local_sv, target_area, integrated_area


def _resolve_radiation_deposition(rad_cfg, logger, dx=None):
    """Expand the ``radiationProperties.deposition`` flag into the low-level S/V keys.

    The lattice carrier can deposit the power in two geometries, NOT interchangeable
    (879 K Park leg):

      * ``surface`` (historical): the whole blackbody exchange lands on the outermost
        solid shell, ``sum(S/V * V) = 4*pi*R^2``. That shell is ~0.4 % of the solid
        mass, so it reaches wall temperature within tens of seconds and sets the
        reaction front (measured te50 = 107 s at eps 0.70->0.92).
      * ``band`` (this flag, OpenFOAM ``borderAs``/``borderL``): the same power is
        spread over ``bandThickness`` with uniform ``S/V = bandAbsorption *
        bandThickness / dx`` (Zuk Eq.22), bulk 0; effective area 0.52 * 4*pi*R^2 for
        the shipped 180 1/m x 1.5 mm pair.

    ``band`` rewrites ``surfaceAreaMode``/``absorptionCoeff``/
    ``absorptionLayerThickness`` in place, so the build path keeps one implementation.

    Loud failure (R16): an unknown ``deposition`` value, a band knob without
    ``deposition: band``, a non-positive band number, or ``type: rosseland`` all
    raise by name. A conflicting ``surfaceAreaMode`` is overridden with a warning
    naming both values.
    """
    if not isinstance(rad_cfg, dict):
        return
    deposition = rad_cfg.get("deposition")
    band_form = rad_cfg.get("bandForm")
    if band_form not in (None, "surfaceFlux", "volumetric"):
        raise ValueError(
            f"Unknown radiationProperties.bandForm: {band_form!r}; use "
            "surfaceFlux | volumetric (surfaceFlux = the one-sided "
            "sigma*(S/V)*dT^4 arm; volumetric = the P1 driver 4*a_s*sigma*dT^4 "
            "over the border layer)"
        )
    band_keys = (
        "bandThickness", "bandAbsorption", "bandEnergyBook", "bandPasses",
        "bandVolumeWeighting", "bandSupport", "bandSdfMode", "bandSdfSub",
        "bandReemission", "gasAbsorbedFraction",
    )
    if deposition in (None, "surface"):
        if band_form == "volumetric":
            raise ValueError(
                "radiationProperties.bandForm: volumetric needs "
                "'radiationProperties.deposition: band' — the volumetric form "
                "absorbs a_s*(G - 4*sigma*T^4) over the border layer, so the band "
                "geometry (bandAbsorption / bandThickness) has to be declared too."
            )
        stray = [k for k in band_keys if k in rad_cfg]
        if stray:
            raise ValueError(
                "radiationProperties." + " / ".join(stray) + " only mean something with "
                "'radiationProperties.deposition: band' (they are the border-layer "
                "absorption a_s and thickness lambda of Zuk 2022 Eq.22).  Add "
                "'deposition: band' or delete the key(s) — radiationProperties."
                "absorptionCoeff / absorptionLayerThickness are the low-level spelling "
                "that 'deposition: band' fills in."
            )
        return
    if deposition != "band":
        raise ValueError(
            f"Unknown radiationProperties.deposition: {deposition!r}; "
            "use surface | band"
        )
    if rad_cfg.get("type") == "rosseland":
        raise ValueError(
            "radiationProperties.deposition: band cannot be combined with "
            "type: rosseland — the Rosseland model adds a radiative conductivity to "
            "the solid diffusivity and does not own the surface source.  Pick one."
        )
    thickness = float(rad_cfg.get("bandThickness", 1.5e-3))
    absorption = float(rad_cfg.get("bandAbsorption", 180.0))
    if not thickness > 0.0:
        raise ValueError(
            f"radiationProperties.bandThickness must be > 0 [m] (OpenFOAM borderL), "
            f"got {thickness!r}"
        )
    if not absorption > 0.0:
        raise ValueError(
            f"radiationProperties.bandAbsorption must be > 0 [1/m] (OpenFOAM borderAs), "
            f"got {absorption!r}"
        )
    weighting = rad_cfg.get("bandVolumeWeighting", "cell")
    if "bandVolumeWeighting" not in rad_cfg:
        # R16: the default decides the physics, not just the bookkeeping.  Cell-volume
        # splitting makes the dose per unit solid volume 1/V_shell, and for a curved
        # interface V_shell != A*lambda -- measured 1.11x on the ax annulus and 1.57x on
        # the 3D box at lambda/dx = 1.5 (511 vs 513 cells, same sphere), i.e. a 41 %
        # caliper-dependent dose bias.  `solid` splits by absorbing solid volume and
        # cancels it.  Warn instead of silently picking one for 180 configs.
        logger.warning(
            "  radiationProperties.bandVolumeWeighting is not set: the band dose will be "
            "split by CELL volume ('cell'), whose normalisation depends on the caliper "
            "(measured 1.11x on an ax annulus vs 1.57x in a 3D box at lambda/dx = 1.5, "
            "same sphere -> 41 % more dose per unit solid volume in 3D).  Declare "
            "'bandVolumeWeighting: solid' to split by absorbing solid volume (dT/dt "
            "uniform across the band, caliper-independent), or 'cell' to keep the "
            "historical book deliberately."
        )
    if weighting not in ("cell", "solid"):
        raise ValueError(
            f"Unknown radiationProperties.bandVolumeWeighting: {weighting!r}; "
            "use cell (default: split G*A by cell volume, the historical book) | "
            "solid (split it by absorbing solid volume = cell_volume*PLIC "
            "occupancy, so dT/dt is uniform across the band; total unchanged)"
        )
    rad_cfg["bandVolumeWeighting"] = weighting
    support = rad_cfg.get("bandSupport", "shell")
    if support not in ("shell", "particle"):
        raise ValueError(
            f"Unknown radiationProperties.bandSupport: {support!r}; use "
            "shell (default: only cells within bandThickness receive the absorbed "
            "power) | particle (every solid cell receives it with the same "
            "a_s*exp(-a_s*d) profile; the total absorbed power is unchanged, only "
            "the penetration depth changes)"
        )
    rad_cfg["bandSupport"] = support
    prev_mode = rad_cfg.get("surfaceAreaMode")
    if prev_mode not in (None, "volumetricSV"):
        logger.warning(
            f"  radiationProperties.deposition: band overrides surfaceAreaMode="
            f"{prev_mode!r} -> 'volumetricSV' (band deposition needs a per-cell S/V "
            "field, which only the volumetricSV branch builds)"
        )
    # MULTI-PASS BORDER ABSORPTION (bandPasses): OpenFOAM's heterogeneousP1 solves the
    # radiative-transfer field over the whole body, so a photon meets FOUR absorbing
    # faces (two shells x outer/inner) -- 2 passes straight through, 3-4 with
    # reflection. The book counts traversals, not a fitted coefficient:
    # gain = 1 - exp(-passes*a_s*lambda), a_s and lambda left at their configured
    # values; passes=1 reproduces the historical single-pass book bit-for-bit.
    passes = float(rad_cfg.get("bandPasses", 1.0))
    if not passes >= 1.0:
        raise ValueError(
            f"radiationProperties.bandPasses must be >= 1 (it counts traversals of "
            f"the border layer; 1 = single pass), got {passes!r}"
        )
    if passes != 1.0 and rad_cfg.get("bandEnergyBook", "physical") == "zukEq22":
        logger.warning(
            "  radiationProperties.bandPasses is ignored by bandEnergyBook=zukEq22 "
            "(that book derives S/V = a_s*lambda/dx directly and exists only to "
            "reproduce archived legs)"
        )
        passes = 1.0
    rad_cfg["bandPasses"] = passes
    # PHASE SPLIT (gasAbsorbedFraction): OpenFOAM heterogeneousP1 absorbs the
    # border-layer power with borderAs/borderL inside the GAS, and its solid
    # absorption coefficient `as` is 0 -- so the parity value is 1.0, not 0.0.
    # The historical book dumps 100 % of the band power into the solid and then
    # compensates with bandPasses (12.5 passes = 96.6 % of the total), which is
    # how a phase-allocation error got re-expressed as a dose knob (audit 5.224).
    if "gasAbsorbedFraction" in rad_cfg:
        raw_fraction = rad_cfg["gasAbsorbedFraction"]
        try:
            gas_fraction = float(raw_fraction)
        except (TypeError, ValueError):
            raise ValueError(
                "radiationProperties.gasAbsorbedFraction must be a number in [0, 1] "
                "(share of the band power absorbed in the gas phase), got "
                f"{raw_fraction!r}"
            ) from None
    else:
        gas_fraction = 0.0
    if not 0.0 <= gas_fraction <= 1.0:
        raise ValueError(
            "radiationProperties.gasAbsorbedFraction must lie in [0, 1] (share of "
            "the absorbed band power deposited in the gas phase; OpenFOAM "
            "heterogeneousP1 absorbs it in the gas boundary layer, so its parity "
            f"value is 1.0), got {gas_fraction!r}"
        )
    rad_cfg["gasAbsorbedFraction"] = gas_fraction
    if gas_fraction > 0.0 and band_form == "volumetric":
        raise ValueError(
            "radiationProperties.gasAbsorbedFraction cannot be combined with "
            "bandForm: volumetric -- that arm absorbs a_s*(G - 4*sigma*T^4) over "
            "the whole band volume and has no per-phase S/V to split; use "
            "bandForm: surfaceFlux (the default) for a gas-parity leg."
        )
    # 3-D dose quantisation: mask (historical EDT) or analytic (volume integral).
    # Opt-in on purpose -- switching the default would move every archived band
    # leg (audit 5.134.5), so only `analytic` executes the new branch.
    sdf_mode = rad_cfg.get("bandSdfMode", "mask")
    if sdf_mode not in ("mask", "analytic"):
        raise ValueError(
            f"Unknown radiationProperties.bandSdfMode: {sdf_mode!r}; use "
            "mask (2-D/axisymmetric default: distance-transform quantisation, the "
             "historical book) | "
            "analytic (3-D default: the volume integral of a_s*exp(-a_s*d) over every "
             "cell: same "
            "absorbed total, dose-weighted mean depth within ~2 % of Beer-Lambert). "
            "analytic needs deposition: band + bandEnergyBook: continuous and the "
            "PLIC patch area, and is rejected on 2-D/axisymmetric fields"
        )
    rad_cfg["bandSdfMode"] = sdf_mode
    # BAND RE-EMISSION (bandReemission): the shipped solid radiation source is
    # eps*sigma*(S/V)*(Tamb^4 - T^4), i.e. the band re-emits its own T^4.  `off`
    # deletes -T^4 and is a sensitivity arm ONLY: OF8 heterogeneousP1 keeps the
    # border emission via (as + borderAs*surfF)*(G - 4*sigma*Ts^4).  Its dict
    # `E 0.0` is the gas-phase extra source Ru = aG - E, NOT a solid emission
    # switch.  `on` (default) is bitwise unchanged.
    reem = rad_cfg.get("bandReemission", "on")
    if isinstance(reem, bool):
        reem = "on" if reem else "off"
    reem = str(reem).strip().lower()
    if reem not in ("on", "off"):
        raise ValueError(
            f"Unknown radiationProperties.bandReemission: {reem!r}; use on | off "
            "(off = absorb eps*sigma*(S/V)*Tamb^4 and never re-emit; a sensitivity "
            "arm, NOT the OF8 heterogeneousP1 closure)"
        )
    rad_cfg["bandReemission"] = reem
    sdf_sub = rad_cfg.get("bandSdfSub", _BAND_SDF_SUB_3D)
    try:
        sdf_sub_int = int(sdf_sub)
    except (TypeError, ValueError):
        raise ValueError(
            "radiationProperties.bandSdfSub must be an integer in [1, 16] "
            f"(midpoint subdivisions per direction), got {sdf_sub!r}"
        ) from None
    if not 1 <= sdf_sub_int <= 16:
        raise ValueError(
            "radiationProperties.bandSdfSub must lie in [1, 16] (midpoint "
            f"subdivisions per direction), got {sdf_sub_int}"
        )
    if sdf_sub_int != _BAND_SDF_SUB_3D and sdf_mode != "analytic":
        logger.warning(
            "  radiationProperties.bandSdfSub=%d is ignored unless "
            "bandSdfMode: analytic (default %d)",
            sdf_sub_int, _BAND_SDF_SUB_3D,
        )
    rad_cfg["bandSdfSub"] = sdf_sub_int
    rad_cfg["surfaceAreaMode"] = "volumetricSV"
    rad_cfg["absorptionCoeff"] = absorption
    rad_cfg["absorptionLayerThickness"] = thickness
    book = rad_cfg.get("bandEnergyBook", "physical")
    if book not in ("physical", "zukEq22", "continuous"):
        raise ValueError(
            f"Unknown radiationProperties.bandEnergyBook: {book!r}; use "
            "'physical' (default: the shell absorbs G = 1 - exp(-a_s*lambda) of "
            "the blackbody exchange over its true interface area A, i.e. "
            "P = G*A*sigma*(Tamb^4 - T^4) with S/V = G*A/V_shell — dx-independent) "
            "or 'zukEq22' (the pre-2026-10-25 S/V = a_s*lambda/dx book, whose "
            "integrated power grows as 1/dx; reproduce archived legs only) or "
            "'continuous' (SDF Beer-Lambert split, a_s*exp(-a_s*d) over the band, "
            "same total G*A, continuous depth profile like OF's heterogeneousP1)"
        )
    if book == "continuous" and (dx is None or float(dx) <= 0.0):
        raise ValueError("continuous needs dx")
    rad_cfg["bandEnergyBook"] = book
    gain = 1.0 - np.exp(-passes * absorption * thickness)
    if dx is not None and float(dx) > 0.0:
        if book == "physical":
            logger.info(
                f"  radiation deposition = band (bandEnergyBook=physical): "
                f"a_s={absorption:g} 1/m x lambda={thickness:g} m x passes={passes:g} "
                f"-> shell absorbs G=1-exp(-passes*a_s*lambda)={gain:.6g} of "
                f"sigma*(Tamb^4-T^4) over the "
                f"true interface area A (S/V = G*A/V_shell), band cells within "
                f"{thickness / float(dx):.3g} cells of the surface — dx-independent"
            )
        elif book == "continuous":
            logger.info(
                f"  radiation deposition = band (bandEnergyBook=continuous): "
                f"a_s={absorption:g} 1/m x lambda={thickness:g} m x passes={passes:g} "
                f"-> total absorbed G=1-exp(-passes*a_s*lambda)={gain:.6g}, split over "
                f"the band with the a_s*exp(-a_s*d) profile (depth-resolved, "
                f"dx-independent)"
            )
        else:
            logger.info(
                f"  radiation deposition = band (bandEnergyBook=zukEq22): "
                f"a_s={absorption:g} 1/m x lambda={thickness:g} m -> "
                f"S/V={absorption * thickness / float(dx):.6g} 1/m on solid cells "
                f"within {thickness / float(dx):.3g} cells of the surface "
                "(LEGACY book: integrated power grows as 1/dx; quote dx when "
                "comparing legs)"
            )


def _default_band_sdf_mode(field):
    """Default ``bandSdfMode`` for a field of this rank: 3-D analytic, else mask.

    The 3-D analytic volume integral (``band_cell_integrals_3d``) puts the absorbed band power at
    the depth Beer-Lambert measured; the historical distance-transform book quantises it to the
    cell that owns the centre, which on the park6 783 K frame loads the first 0.5 mm with 40.2 %
    of the power instead of 29.8 % (audit 5.134).  2-D and axisymmetric keep the old book:
    ``analytic`` is a loud error there and the ax book already integrates the band.
    """
    return "analytic" if np.ndim(field) == 3 else "mask"


def _apply_default_band_sdf_mode(rad_cfg, field):
    """Write the dimension default into ``rad_cfg`` when it applies; return the final mode.

    Only for ``deposition: band``: ``_resolve_radiation_deposition`` treats any band key on a
    ``surface`` config as a stray and raises, so writing the key unconditionally would turn every
    ``deposition: surface`` case into a load-time error.  An explicit value is never overwritten.
    """
    if (isinstance(rad_cfg, dict) and rad_cfg.get("deposition") == "band"
            and "bandSdfMode" not in rad_cfg):
        rad_cfg["bandSdfMode"] = _default_band_sdf_mode(field)
    return rad_cfg.get("bandSdfMode") if isinstance(rad_cfg, dict) else None


def _load_radiation_props(solid, lb, config, logger, s, border, dist, emis, geo_dict=None):
    """Load radiation properties (supports multi-region accumulation).

    ``radiationProperties.surfaceSV`` overrides the solid's ``exchangeSurface`` for
    the radiation term only: sharing one value forces the wrong trade-off (weak
    radiation to align the time axis also weakens surface heat loss -> TS over-heat).
    """
    rad_cfg = config.get("radiationProperties", {})
    _apply_default_band_sdf_mode(rad_cfg, s)
    _resolve_radiation_deposition(rad_cfg, logger, getattr(lb, "dx", None))
    if rad_cfg.get("bandReemission") == "off":
        lb.set_radiation_reemission(False)
    band_form = rad_cfg.get("bandForm")
    abs_coeff = rad_cfg.get("absorptionCoeff", 0)
    layer = rad_cfg.get("absorptionLayerThickness", 0)
    if layer < 0:
        raise ValueError(
            f"radiationProperties.absorptionLayerThickness must be >= 0 (0 = no "
            f"border layer, exponential absorptionCoeff profile), got {layer}"
        )
    if layer > 0 and abs_coeff <= 0:
        raise ValueError(
            "radiationProperties.absorptionLayerThickness needs absorptionCoeff > 0 "
            "(it is a_s^{b,actual} in Zuk Eq.22; the layer strength is "
            "absorptionCoeff * layer / dx)"
        )
    rad_sv = rad_cfg.get("surfaceSV", solid.get("exchangeSurface", 1))
    if rad_sv < 0:
        raise ValueError(
            f"radiationProperties.surfaceSV must be >= 0 (0 disables the radiation "
            f"source), got {rad_sv}"
        )
    area_mode = _resolve_surface_area_mode(solid, config, geo_dict, logger)
    if (area_mode == "volumetricSV" and layer == 0 and rad_sv == 0
            and "surfaceSV" not in rad_cfg):
        logger.warning(
            "  radiationProperties.surfaceSV absent and solid.exchangeSurface = 0 "
            "-> the radiation source is identically 0 W/m3. Set "
            "radiationProperties.surfaceSV explicitly to radiate, or "
            "module.radiation: false to opt out."
        )

    if area_mode == "analyticSphere":
        if abs_coeff > 0:
            raise ValueError(
                "analyticSphere surface radiation cannot use absorptionCoeff "
                "(surface-mode vs volumetric deposition): for the volumetric "
                "absorptionCoeff profile — incl. absorptionLayerThickness — set "
                "surfaceAreaMode: volumetricSV"
            )
        local_sv, target_area, integrated_area = _analytic_sphere_surface_sv(
            lb, solid, config, border
        )
        lb.set_radiation_surface((local_sv > 0.0).astype(np.float64), local_sv, emis)
        logger.info(
            f"  analytic sphere radiation: target area={target_area:.9g} m^2, "
            f"distributed area={integrated_area:.9g} m^2, "
            f"surface cells={int(np.count_nonzero(border))} "
            f"(radiating, i.e. area>0: {int(np.count_nonzero(local_sv))})"
        )
    elif area_mode == "strictGeometry":
        if abs_coeff > 0:
            raise ValueError(
                "strictGeometry surface radiation cannot use absorptionCoeff "
                "(surface-mode vs volumetric deposition): for the volumetric "
                "absorptionCoeff profile — incl. absorptionLayerThickness — set "
                "surfaceAreaMode: volumetricSV"
            )
        local_sv, target_area, integrated_area = _strict_geometry_surface_sv(
            lb, solid, config, geo_dict
        )
        lb.set_radiation_surface((local_sv > 0.0).astype(np.float64), local_sv, emis)
        logger.info(
            f"  strict geometry radiation: target area={target_area:.9g} m^2, "
            f"distributed area={integrated_area:.9g} m^2, "
            f"surface cells={int(np.count_nonzero(local_sv))}"
        )
    elif area_mode == "axialCylinderShell":
        if abs_coeff > 0:
            raise ValueError(
                "axialCylinderShell surface radiation cannot use absorptionCoeff "
                "(surface-mode vs volumetric deposition): for the volumetric "
                "absorptionCoeff profile — incl. absorptionLayerThickness — set "
                "surfaceAreaMode: volumetricSV"
            )
        local_sv, target_area, integrated_area = _cylinder_shell_surface_sv(lb, s)
        lb.set_radiation_surface((local_sv > 0.0).astype(np.float64), local_sv, emis)
        logger.info(
            f"  axial cylinder shell radiation: target area={target_area:.9g} m^2, "
            f"distributed area={integrated_area:.9g} m^2, "
            f"radiating cells={int(np.count_nonzero(local_sv))} "
            f"(outermost radial row only — the lateral surface)"
        )
    elif area_mode != "volumetricSV":
        raise ValueError(f"unknown radiation surfaceAreaMode: {area_mode}")
    elif abs_coeff > 0:
        if layer > 0:
            book = rad_cfg.get("bandEnergyBook", "physical")
            if book == "physical":
                exposed = float(rad_cfg.get("exposedAreaFraction", 1.0))
                # Prefer the calibrated PLIC measure: its patches are renormalised to
                # the analytic area, so the book absorbs G*(true area) instead of
                # G*(digital-surface area), which overestimates a convex body by ~25 %.
                patch_area = None
                _zone_names = _solid_zone_names(solid, geo_dict or {})
                if _zones_have_plic_areas(geo_dict or {}, _zone_names):
                    _p_sv, _p_target, patch_area = _strict_geometry_surface_sv(
                        lb, solid, config, geo_dict
                    )
                _area_cells = None
                if patch_area is not None:
                    _area_cells = _p_sv * _cell_volumes(lb, np.shape(s))
                local_sv, shell, band_diag = _band_sv_physical(
                    lb, s, dist, lb.dx, abs_coeff, layer,
                    band_form if band_form is not None else "surfaceFlux",
                    area=patch_area,
                    area_cells=_area_cells,
                    area_fraction=exposed,
                    passes=float(rad_cfg.get("bandPasses", 1.0)),
                )
                logger.info(
                    f"  exposedAreaFraction={exposed:g}: A_eff="
                    f"{exposed * band_diag['area']:.9g} m^2 of A="
                    f"{band_diag['area']:.9g} m^2 "
                    "(P = eps * f * A * sigma * dT^4: eps from the solid species, "
                    "f is rig geometry)"
                )
                if not np.any(shell):
                    raise ValueError(
                        f"radiationProperties.absorptionLayerThickness={layer} selected "
                        f"no solid cell — either the geometry produced no distance field "
                        f"(absorptionLayerThickness needs a meshed geometry zone) or the "
                        f"layer is thinner than one cell (dx={lb.dx})"
                    )
                _gas_fraction = float(rad_cfg.get("gasAbsorbedFraction", 0.0))
                local_sv, _gas_sv = _split_band_gas_share(local_sv, _gas_fraction)
                lb.set_radiation_surface(shell.astype(np.float64), local_sv, emis)
                if np.any(_gas_sv > 0.0):
                    _vol_gas = _cell_volumes(lb, np.shape(_gas_sv))
                    _gas_total = float(np.sum(_gas_sv * _vol_gas))
                    _film_sv, _film_diag = _band_gas_film_sv(
                        lb, s, lb.dx, abs_coeff, layer, _gas_total)
                    logger.info(
                        "  band radiation gas film: %.9g m^2 of S/V dV on %d gas "
                        "cells, depth %.4g..%.4g m from the surface "
                        "(Beer-Lambert exp(-a_s*d) on the OUTSIDE gas film)",
                        _gas_total, _film_diag["cells"], _film_diag["depth_min"],
                        _film_diag["depth_max"])
                    _write_fluid_radiation_band(
                        lb, _film_sv, local_sv, logger, _gas_fraction)
                sv_shell = local_sv[shell]
                power_per_k4 = float(band_diag["gain"]) * float(band_diag["area"])
                logger.info(
                    "  border-layer radiation (bandEnergyBook=physical): "
                    f"G=1-exp(-a_s*lambda)={band_diag['gain']:.6g}, "
                    f"A={band_diag['area']:.6g} m^2, V_shell={band_diag['volume']:.6g} "
                    f"m^3 -> S/V in [{sv_shell.min():.6g}, {sv_shell.max():.6g}] 1/m on "
                    f"{int(np.count_nonzero(shell))} shell cells "
                    f"(<= {layer / lb.dx:.3g} from the surface), bulk 0, emissivity={emis}; "
                    f"share proportional to the "
                    f"{band_diag['share'].upper()} "
                    f"of each cell (A_cells={band_diag['area_sum']:.6g} m^2, "
                    f"V_solid={band_diag['solid_volume']:.6g} m^3); "
                    f"P = {power_per_k4:.6g} * sigma * (Tamb^4 - T^4) W — dx-independent"
                )
                if band_form == "volumetric":
                    logger.info(
                        "  band form = volumetric: Beer-Lambert split of that same total "
                        "power over the band (the total does not depend on the form)"
                    )
            else:
                if str(rad_cfg.get("bandEnergyBook", "physical")) == "continuous":
                    _c_patch_area = None
                    _cz = _solid_zone_names(solid, geo_dict or {})
                    if _zones_have_plic_areas(geo_dict or {}, _cz):
                        _, _, _c_patch_area = _strict_geometry_surface_sv(
                            lb, solid, config, geo_dict)
                    local_sv, shell, _cdiag = _band_sv_continuous(
                        lb, s, lb.dx, abs_coeff, layer, area=_c_patch_area,
                        passes=float(rad_cfg.get("bandPasses", 1.0)),
                        volume_weighting=str(
                            rad_cfg.get("bandVolumeWeighting", "cell")),
                        support=str(rad_cfg.get("bandSupport", "shell")),
                        sdf_mode=str(rad_cfg.get("bandSdfMode", "mask")),
                        sdf_sub=rad_cfg.get("bandSdfSub"))
                    _cw = _cdiag.get("weight", "cell-weighted-centre")
                    logger.info(
                        "  band radiation book=continuous: gain=%.6f area=%.9g m^2 "
                        "cells=%d depth_max=%.4g m profile=a_s*exp(-a_s*d) "
                        "weights=%s volume_weighting=%s support=%s",
                        _cdiag["gain"], _cdiag["area"], _cdiag["cells"],
                        _cdiag["depth_max"], _cw, _cdiag["volume_weighting"],
                        _cdiag["support"])
                else:
                    local_sv, shell = _border_layer_sv(s, dist, lb.dx, abs_coeff, layer)
                if not np.any(shell):
                    raise ValueError(
                        f"radiationProperties.absorptionLayerThickness={layer} selected no "
                        f"solid cell — either the geometry produced no distance field "
                        f"(absorptionLayerThickness needs a meshed geometry zone) or the "
                        f"layer is thinner than one cell (dx={lb.dx})"
                    )
                _gas_fraction = float(rad_cfg.get("gasAbsorbedFraction", 0.0))
                local_sv, _gas_sv = _split_band_gas_share(local_sv, _gas_fraction)
                lb.set_radiation_surface(shell.astype(np.float64), local_sv, emis)
                if np.any(_gas_sv > 0.0):
                    _vol_gas = _cell_volumes(lb, np.shape(_gas_sv))
                    _gas_total = float(np.sum(_gas_sv * _vol_gas))
                    _film_sv, _film_diag = _band_gas_film_sv(
                        lb, s, lb.dx, abs_coeff, layer, _gas_total)
                    logger.info(
                        "  band radiation gas film: %.9g m^2 of S/V dV on %d gas "
                        "cells, depth %.4g..%.4g m from the surface "
                        "(Beer-Lambert exp(-a_s*d) on the OUTSIDE gas film)",
                        _gas_total, _film_diag["cells"], _film_diag["depth_min"],
                        _film_diag["depth_max"])
                    _write_fluid_radiation_band(
                        lb, _film_sv, local_sv, logger, _gas_fraction)
                if band_form == "volumetric":
                    lb.set_radiation_band_form("volumetric", abs_coeff)
                    logger.info(
                        f"  radiation band form = volumetric (P1 driver): q = "
                        f"4*{abs_coeff:g}*sigma*(Tamb^4 - T^4) W/m3 over the "
                        f"{int(np.count_nonzero(shell))} border cells, replacing the "
                        "one-sided sigma*(S/V)*dT^4 arm (2.67x at lambda/dx="
                        f"{layer / lb.dx:.3g})"
                    )
                _book_now = str(rad_cfg.get("bandEnergyBook", "physical"))
                if _book_now == "continuous":
                    # the continuous book already logged its own gain/cells line;
                    # repeating the legacy S/V = a_s*lambda/dx number mislabelled the leg.
                    _passes_now = float(rad_cfg.get("bandPasses", 1.0))
                    _gain_now = 1.0 - float(np.exp(-_passes_now * abs_coeff * layer))
                    logger.info(
                        f"  border-layer radiation (bandEnergyBook=continuous): "
                        f"gain={_gain_now:.6g} (= 1-exp(-passes*a_s*lambda), passes="
                        f"{_passes_now:g}), "
                        f"a_s={abs_coeff:g} m^-1, lambda={layer:g} m on "
                        f"{int(np.count_nonzero(shell))} shell cells "
                        f"(<= {layer / lb.dx:.3g} from the surface), bulk 0, "
                        f"emissivity={emis}"
                    )
                else:
                    logger.info(
                        f"  border-layer radiation (Zuk Eq.22 legacy book "
                        f"S/V=a_s*lambda/dx, quoted at dx={lb.dx:g} m): a_s="
                        f"{abs_coeff} m^-1, lambda={layer} m -> "
                        f"S/V={abs_coeff * layer / lb.dx:.6g} m^-1 on "
                        f"{int(np.count_nonzero(shell))} shell cells "
                        f"(<= {layer / lb.dx:.3g} from the surface), bulk 0, "
                        f"emissivity={emis}"
                    )
        else:
            lb.set_radiation_surface(s, rad_sv, emis, abs_coeff, dist)
            logger.info(f"  volumetric radiation: absorptionCoeff={abs_coeff}, "
                        f"surfaceSV={rad_sv}, emissivity={emis}")
    else:
        lb.set_radiation_surface(s, rad_sv, emis)
        logger.info(
            f"  surface radiation (porous): S/V={rad_sv} m^-1, "
            f"emissivity={emis}, applied on {int(np.count_nonzero(s))} cells"
        )
    # Optional fluid-phase radiation: give the gas phase its own radiating surface.
    # The TF source reads the dedicated gas field where one exists (3D); 2D reads
    # TS.radiation_surface, ax gates it at compile time (_fluid_radiation_active).
    fluid_sv = rad_cfg.get("fluidExchangeSurface", 0)
    if fluid_sv > 0:
        if hasattr(lb, "_split_macro_temperature") or hasattr(
            lb, "_ab_macro_scalar_dense"
        ) or hasattr(lb, "_fluid_radiation_active"):
            fluid_mask = np.ones_like(s) - s
            lb.set_radiation_surface(fluid_mask, fluid_sv, emis)
            # 3D：气相份额写入专属场（孔隙格不吃固体 S/V，双计实测破坏性 ±25K/step）。
            # 2D 无此场（其流体块读 TS.radiation_surface）。
            _ts_obj = getattr(lb, "TS", None)
            if _ts_obj is not None and hasattr(
                _ts_obj, "fluid_radiation_surface"
            ):
                _ts_obj.fluid_radiation_surface.from_numpy(
                    np.asarray(fluid_sv * fluid_mask * lb.dx, dtype=np.float32)
                )
            # 3D 消费点由该编译期开关武装；默认 False 时流体辐射块被 ti.static 消除，
            # 存量配置逐位不变。2D 无此开关（其流体块恒在）。
            if hasattr(lb, "_fluid_radiation_active"):
                lb._fluid_radiation_active = True
            logger.info(
                f"  fluid radiation: S/V={fluid_sv} m^-1, "
                f"emissivity={emis}, applied on {int(np.count_nonzero(fluid_mask))} cells"
            )
        else:
            logger.warning(
                f"  radiationProperties.fluidExchangeSurface={fluid_sv} ignored: "
                "this solver has no fluid-phase radiation kernel (2D/3D/ax have "
                "one; see docs/audit/LBM3D_AUDIT_REFIX_2026-09-16.md §13)"
            )


def _load_concrete_solid(solid, lb, geo_dict):
    shape = _field_mask_shape(lb)
    if solid["zone"] == "ALL":
        names = list(geo_dict)
    elif isinstance(solid["zone"], _SEQ_TYPES):
        names = list(solid["zone"])
    else:
        names = [solid["zone"]]
    occupancy = np.zeros(shape, dtype=np.float64)
    for name in names:
        occupancy = np.maximum(occupancy, np.asarray(geo_dict[name][0], dtype=np.float64))
    wall_mask = (occupancy > 1.0e-12).astype(np.float64)
    _install_geometry_roles(lb, np.zeros(shape), wall_mask)
    lb.set_solid_density(occupancy, solid.get("rho", 1))


def _load_invert_solid(lb, logger):
    """Global invert: flip the whole solid field (solid <-> fluid).

    Pipe/duct shortcut -- model the bore as a plain zone, invert once, and the
    surrounding domain becomes the wall.
    """
    lb.invert_solid()
    logger.info("  solid inverted globally (solid <-> fluid)")


def _load_substract_solid(solid, lb, geo_dict):
    s = np.zeros(_field_mask_shape(lb))
    if solid["zone"] == "ALL":
        for geo_name, geo_data in geo_dict.items():
            s += geo_data[0]
        s = -np.clip(s, 0.0, 1.0)
    elif isinstance(solid["zone"], _SEQ_TYPES):
        for zoneName in solid["zone"]:
            s += geo_dict[zoneName][0]
        s = -np.clip(s, 0.0, 1.0)
    elif _is_string(solid["zone"]):
        s = geo_dict[solid["zone"]][0]
        s = -np.clip(s, 0.0, 1.0)
    lb.add_solid(s)


def _load_fixed_wall_temperature(config, lb, geo_dict, logger):
    """Arm geometry.<zone>.fixedWall: <K> -- a Dirichlet gas-temperature boundary (README 8.78).

    The flagged cells (zone INTERSECT solid >= 1, minus the domain BC layer) stop solving the
    solid energy equation and are re-stamped at the given temperature after every macro step, so
    the gas reads that temperature off them while the cells behind them keep their own thermal
    history. The key MUST carry an explicit Kelvin value: a wall flag without a temperature has no
    legal default (R16), and an unknown zone or an empty mask raises instead of silently pinning
    nothing.

    Arms before init_simulation: the solid-density guards run inside init and must already know
    which cells are exempt (a fixed wall carries no solid species and no density by design).
    """
    geometry = config.get("geometry")
    if not geometry:
        return
    geometry = dict(geometry)
    zones = {
        name: spec
        for name, spec in geometry.items()
        if isinstance(spec, dict) and "fixedWall" in spec
    }
    if not zones:
        return
    if not hasattr(lb, "set_fixed_wall_temperature"):
        raise ValueError(
            "geometry.<zone>.fixedWall requires a solver with fixed-temperature wall "
            f"cells (LBM2D / LBM3D / LBM_ax); this solver ({type(lb).__name__}) has no "
            "set_fixed_wall_temperature(). "
            f"Declared on zone(s) {sorted(zones)}: drop the key or run the case on a "
            "supported solver."
        )
    shape = _field_mask_shape(lb)
    mask = np.zeros(shape, dtype=np.float64)
    wall_k = None
    for name in sorted(zones):
        value = zones[name]["fixedWall"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"geometry.{name}.fixedWall must be a plain Kelvin temperature (e.g. 783.0), "
                f"got {value!r}. The key has no default: a fixed wall without a temperature "
                "would pin the cells to nothing (R16)."
            )
        k = float(value)
        if not np.isfinite(k) or k <= 0.0:
            raise ValueError(
                f"geometry.{name}.fixedWall={value!r} must be a positive Kelvin temperature."
            )
        if wall_k is not None and k != wall_k:
            raise ValueError(
                "geometry.<zone>.fixedWall: all fixed-wall zones share one stamped temperature, "
                f"but {sorted(zones)} ask for {wall_k} K and {k} K. Use one value, or split the "
                "case into two runs."
            )
        wall_k = k
        if name not in geo_dict:
            raise ValueError(
                f"geometry.{name}.fixedWall names a zone whose geometry mask was not loaded "
                f"(loaded zones: {sorted(geo_dict)}). Check that the zone entry exists and is not "
                "an IBM body (ibm zones bypass the solid pipeline)."
            )
        zone = np.asarray(geo_dict[name][0], dtype=np.float64)
        if zone.shape != shape:
            raise ValueError(
                f"geometry.{name}.fixedWall: zone mask shape {zone.shape} does not match the "
                f"domain mask shape {shape}."
            )
        mask = np.maximum(mask, zone)
    n = lb.set_fixed_wall_temperature(wall_k, mask)
    logger.info(
        "  fixed-temperature wall (geometry.%s.fixedWall): %d cells pinned at %.3f K; they do not "
        "solve the solid energy equation (heat capacity = infinite) and are re-stamped every "
        "macro step as a gas-side temperature boundary.",
        "/".join(sorted(zones)),
        n,
        wall_k,
    )


def _warn_pure_solid_reactant(lb, logger) -> None:
    """Warn when `solid>=1` cells still hold reactant mass (audit B2, retire path).

    Since `skip_pure_solid` (3D) a pure-solid cell writes a zero source: the solid energy
    equation and the gas collision phase it would need do not both exist there, so consuming
    its stock would destroy mass. That is the correct physics, but it is silent: a case whose
    bed is `solid==1` while the reactant inventory sits inside those same cells just freezes
    the reactant and reports full conversion never happening. Name the cells so the mistake is
    visible at load time instead of looking like "the bed does not pyrolyse".
    """
    reactions = getattr(lb, "reactions", None)
    if reactions is None or not getattr(reactions, "skip_pure_solid", False):
        return
    solid = getattr(lb, "solid", None)
    species = getattr(lb, "species", None)
    if solid is None or not species:
        return
    try:
        solid_host = np.asarray(solid.to_numpy())
        pure = solid_host >= 1.0
    except Exception:  # noqa: BLE001 - a diagnostic must never abort a load
        logger.debug("pure-solid reactant census skipped (solid not host-readable)", exc_info=True)
        return
    if not pure.any():
        return
    tol = float(getattr(lb, "tol", 0.0) or 0.0)
    names = list(getattr(lb, "specieName", []))
    reported = []
    for reaction in getattr(reactions, "reactions", []):
        j = int(getattr(reaction, "first_reactant_idx", -1))
        if j < 0 or j >= len(species):
            continue
        label = names[j] if j < len(names) else f"species[{j}]"
        if label in reported:
            continue
        stuck = pure & (np.asarray(species[j].S.to_numpy()) > tol)
        if stuck.any():
            reported.append(label)
            logger.warning(
                "  %d pure-solid cell(s) (solid>=1) still carry reactant '%s': a pure-solid "
                "cell writes a zero reaction source (skip_pure_solid, audit B2), so that stock "
                "will NOT pyrolyse. Use solid<1 for the reacting bed, or move the initial "
                "reactant into gas-phase cells.",
                int(stuck.sum()),
                label,
            )


def load_initial_conditions(
    config, lb, isThermal, isChemical, isPoro, isRadiation, geo_dict, logger
):
    initialCondition = config["initialCondition"]
    if initialCondition is None:
        logger.error("initialCondition missing.")
        raise ValueError("initialCondition missing.")

    if getattr(lb, "sparse_grid", False):
        # 稀疏 IC：fill/from_numpy 不物化 pointer 块，故先预激活（几何已加载），IC 再经
        # apply_ic_sparse 内核写入；init_simulation 的二次激活按 IC 宏量重播种分布。
        lb._activate_fluid_blocks()
        logger.info("  sparse grid: fluid blocks pre-activated for IC.")
        if isThermal or isChemical:
            logger.warning(
                "  sparse grid × thermal/chemical: 标量 IC（S/raw_S/dS）仍走"
                " from_numpy——会物化新块（局部稠密化）且深固体块不受支持"
                "（审计 S6/S8）。生产热/化学算例请用 dense 模式。"
            )

    _load_flow_ic(initialCondition, lb, logger, units=yaml_units(config))
    if isThermal:
        _load_thermal_ic(initialCondition, lb, logger)
    if isChemical:
        _load_chemical_ic(initialCondition, lb, geo_dict, logger)
    _load_solid_ic(initialCondition, lb, isThermal, isPoro, isRadiation, geo_dict, config, logger)
    # After the solid ICs (the flag needs geometry.solid loaded) and before init_simulation (the
    # solid-density guards inside init must already see the exemptions).
    _load_fixed_wall_temperature(config, lb, geo_dict, logger)
    if isChemical:
        _warn_pure_solid_reactant(lb, logger)


def _guard_clear_output_dir(exportPath, logger=None) -> str:
    """Refuse an ``outputControl.vtk.clear: true`` path that escapes the cwd.

    ``clear: true`` performs ``shutil.rmtree(exportPath)``, so a relative path with
    ``..`` deletes outside the run directory and ``"."`` deletes the run directory
    itself. Absolute paths are left alone (the console points there legitimately).

    Returns the normalised path; raises ValueError for the escaping cases so the
    user has to pass ``clear: false`` explicitly.
    """
    raw = str(exportPath)
    norm = os.path.normpath(raw)
    parts = norm.replace("\\", "/").split("/")
    if norm in ("", ".", "..") or ".." in parts:
        raise ValueError(
            f"outputControl.vtk.path={raw!r} with clear: true would delete a "
            "directory outside the run directory (path contains '..' or "
            "resolves to the working directory itself). Set clear: false, or "
            "point the path at a dedicated output subdirectory."
        )
    if logger is not None:
        logger.info("  outputControl.vtk.clear: removing %s", os.path.abspath(norm))
    return norm


def load_time_and_output_control(config, lb, logger, *, mode: str = "production"):
    timeControl = config.get("timeControl")
    if timeControl is None:
        logger.error("timeControl missing.")
        raise ValueError("timeControl missing.")
    simulationStartTime = timeControl.get("startTime", 0)
    lb.tLattice = int(simulationStartTime / lb.dt)
    endTime = timeControl.get("endTime", 0)
    endTimeLattice = endTime / lb.dt

    outputControl = config.get("outputControl")
    if outputControl is None:
        logger.error("outputControl missing.")
        raise ValueError("outputControl missing.")

    logControl = outputControl.get("log")
    printInterval = int(logControl["interval"] / lb.dt)

    exportControl = outputControl.get("vtk")
    interval = exportControl.get("interval", 100)
    if interval is None or float(interval) <= 0:
        raise ValueError(
            "outputControl.vtk.interval must be a POSITIVE number of physical seconds "
            f"(got {interval!r}). It is not a step count: use "
            f">= {VTK_INTERVAL_SUPPRESSION:g} to declare that this leg writes no frames."
        )
    exportInterval = int(interval / lb.dt)
    # `interval` is PHYSICAL time (same convention as log/snapshot), so a value
    # carried over from a dt=1 run becomes thousands of steps: a leg whose
    # endTime < interval writes exactly one frame (step 0) and looks disabled.
    advice = vtk_cadence_advice(
        float(interval), float(endTime) - float(simulationStartTime), float(lb.dt))
    if advice:
        logger.error(advice)
    exportPath = exportControl.get("path")
    if not exportPath:
        exportPath = "output"
    if exportControl.get("clear"):
        # ONLY a production run may destroy a previous run's frames: the clear runs
        # during SOLVER CONSTRUCTION, before the runner knows the mode, so a verify
        # probe once deleted a leg's 52 completed VTK frames.
        if mode == "production":
            _guard_clear_output_dir(exportPath, logger)
            safe_rmtree(exportPath, logger, what="VTK output directory")
        else:
            logger.info(
                "outputControl.vtk.clear is set but mode=%r is not production; "
                "keeping %s intact (a diagnostic run must not delete a previous "
                "run's frames).", mode, exportPath,
            )
    lb.exportPath = exportPath
    os.makedirs(exportPath, exist_ok=True)
    # PVD writer: LBM2D/LBM3D construct theirs in __init__; LBM_ax holds PVD=None and
    # used to lazily create it with the default path "result", landing the
    # collection outside exportPath. Create it here so every format writes
    # {exportPath}/{name}.pvd.
    if getattr(lb, "PVD", None) is None:
        from visualization_tool.PVD import PVDWriter
        lb.PVD = PVDWriter(path=exportPath, name=lb.name)
    else:
        lb.PVD.exportPath = exportPath

    snapshot = config["outputControl"]["snapshot"]
    interval = snapshot.get("interval", 100)
    snapshotInterval = int(interval / lb.dt)
    snapshotPath = snapshot.get("path") or "snapshot"
    lb.snapshotPath = snapshotPath
    # snapshot is the legacy resume mechanism (superseded by outputControl.checkpoint),
    # disabled by default; opt in with snapshot.enabled: true.
    lb.snapshot_enabled = bool(snapshot.get("enabled", False))
    if lb.snapshot_enabled:
        logger.info(f"Snapshot every {snapshotInterval} LU -> {snapshotPath}/")

    ckpt_cfg = config["outputControl"].get("checkpoint", {})
    ckpt_enabled = ckpt_cfg.get("enabled", False)
    ckpt_interval_lu = ckpt_cfg.get("interval", 50)
    ckpt_path = ckpt_cfg.get("path", "checkpoint")
    if ckpt_enabled:
        logger.info(f"Checkpoint every {ckpt_interval_lu:.2f} LU -> {ckpt_path}/")

    debugCheckInterval = 10
    debugControl = config.get("debugSetting")
    if debugControl:
        debugCheckInterval = debugControl.get("interval", 10)

    return (
        endTimeLattice,
        printInterval,
        exportInterval,
        snapshotInterval,
        debugCheckInterval,
        ckpt_enabled,
        ckpt_interval_lu,
        ckpt_path,
    )


def run_simulation(
    lb,
    endTimeLattice,
    printInterval,
    exportInterval,
    snapshotInterval,
    debug,
    debugCheckInterval,
    startTime,
    logger,
    config,
    samplers=None,
    ramps=None,
    ckpt_enabled=False,
    ckpt_interval_lu=50,
    ckpt_path="checkpoint",
):
    logger.info("Simulation initializing...")
    lb.init_simulation()
    logger.info("Simulation initialized.")
    logger.info(lb.description())

    logger.info("Simulation running...")
    logger.info("(The first step will take long time because of the compilation time)")
    preTime = time.time()
    time.time()
    latticeUpdateBetweenLog = lb.nx * lb.ny * lb.nz * printInterval

    ckpt_steps = max(1, int(ckpt_interval_lu / lb.dt)) if ckpt_enabled else 0

    while lb.tLattice <= endTimeLattice:
        if ramps:
            t_phys = lb.tLattice * lb.dt
            for target, bid, start, rate, *rest in ramps:
                max_val = rest[0] if rest else None
                val = start + rate * t_phys
                if max_val is not None:
                    val = min(val, max_val)
                if target == "TF":
                    lb.set_TF_BC_value(bid, val)
                elif target == "TS":
                    lb.set_TS_BC_value(bid, val)
                elif target == "Tambient":
                    lb.TS.Tambient[None] = val
        if lb.tLattice % printInterval == 0:
            calTime = time.time() - preTime
            preTime = time.time()
            if calTime == 0:
                MLUPS = 0
            else:
                MLUPS = latticeUpdateBetweenLog / calTime / 1e6
            logger.info(
                f"Execution time:{calTime:.2f} s , "
                f"Collapsed time:{(time.time() - startTime):.2f} s, "
                f"MLUPS = {MLUPS:.2f}"
            )
            logger.info(lb.log_info())
        if lb.tLattice % exportInterval == 0:
            lb.export_VTK_pyvista()
        if lb.tLattice % snapshotInterval == 0:
            lb.export_snapshot(config)
        if ckpt_enabled and ckpt_steps > 0 and lb.tLattice % ckpt_steps == 0:
            ckpt_file = lb.export_checkpoint(ckpt_path)
            logger.info(f"Checkpoint saved: {ckpt_file}")
        if debug:
            lb.check_python()
        if samplers:
            t_physical = lb.tLattice * lb.dt
            execute_sampling(samplers, lb, t_physical, lb.tLattice)
        lb.step()

    logger.info("LBM finished.")
    if samplers:
        for s in samplers:
            if "file" in s:
                s["file"].close()


# sampling subsystem lives in LBM.sampling, re-exported below


def application(
    config: ruamel.yaml.comments.CommentedMap, logger: logging.Logger, restart_path=None, slbm=False
):
    from .run.runner import SimulationRunner

    mode = "restart" if restart_path else "production"
    return SimulationRunner(config, logger).run(
        mode=mode, restart_path=restart_path, slbm=slbm,
    )


def run_case(
    config: dict,
    steps: int | None = None,
    *,
    logger: logging.Logger | None = None,
    mode: str = "verify",
    restart_path=None,
    slbm: bool = False,
):
    """Run a config dict through SimulationRunner and return the solver.

    Preferred config-driven testing entry: build a config (e.g. with
    ``build_case``), run it, then assert on the returned solver's fields.

    ``steps`` overrides lattice steps for verify mode (injected into
    ``timeControl.steps``, capped at 10000). ``mode`` is
    "verify" | "production" | "restart". Returns ``runner.lb``.
    """
    if logger is None:
        logger = logging.getLogger(f"run_case:{config.get('basic', {}).get('name', 'case')}")
        if not logger.handlers:
            logger.addHandler(logging.NullHandler())

    if steps is not None:
        config.setdefault("timeControl", {})["steps"] = int(steps)

    from .run.runner import SimulationRunner

    runner = SimulationRunner(config, logger)
    ok = runner.run(mode=mode, restart_path=restart_path, slbm=slbm)
    # verify 失败（NaN/异常）抛异常而不是静默返回坏 solver：此前调用方无法
    # 区分成功与失败，config-driven 测试可能拿到 NaN 场还全绿。
    if ok is False:
        raise RuntimeError(
            f"run_case: {mode} run FAILED (NaN or exception — see log); "
            "solver state is not trustworthy"
        )
    return runner.lb

# Re-exports of extracted subsystems: keep the historical
# `from LBM.app import setup_sampling, export_aot, ...` call sites working
from .aot import (  # noqa: E402,F401
    AotMismatchError,
    _aot_collect_fields,
    _aot_collect_kernels,
    _aot_owners,
    aot_fingerprint,
    export_aot,
    load_aot_manifest,
    run_case_aot,
    validate_aot_config,
)
from .sampling import (  # noqa: E402,F401
    _accumulate_flux_row,
    _ax_species_boundary_ledger,
    _execute_sampler,
    _face_extent,
    _face_flux_kernel,
    _face_flux_manual,
    _face_flux_scale,
    _face_index,
    _is_ax,
    _parse_flux_face,
    _sample_ax_boundary_ledger,
    _sample_face_flux,
    _sample_field_point,
    _sample_global_integral,
    _sample_point_value,
    _sample_source_integral,
    _sampling_cell_vol,
    _sampling_setup_inlet_flux,
    _sampling_setup_outlet_flux,
    _sampling_setup_point,
    _sampling_setup_source_integral,
    _sampling_write_header,
    _sampling_write_row,
    execute_sampling,
    setup_sampling,
)
