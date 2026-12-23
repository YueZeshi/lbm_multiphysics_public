"""Generate the six-temperature 3D twins of the park6 OF-aligned ax campaign.

Role: case generator (task: lbm3D pyrolysis six-temperature comparison).
Callers: manual / ``scripts/experiments/run_park6_3d.py``.

Source of truth = the ax leg the user's campaign actually ran
(``configs/park6_ofaligned_2026-10-29/T{T}_park6.yaml``).  Everything that CAN be
kept is copied verbatim from that file (same reactions, same species, same solid
porosity/Darcy/emissivity, same NASA7 cp, same radiation band); only what the 3D
solver cannot express is rewritten, and every rewrite is written into
``manifest.json`` next to the generated config so the residual 3D-vs-ax model gap
is a documented list rather than a guess.

Kept verbatim: basic (collision bgk, streaming ab, dragSeedCompensation),
module (flow/porous_media/temperature/chemistry/radiation), DX, DT, endTime,
chemicalProperties (8 species + Park 2010 six reactions + D0 drying),
initialCondition.solid (poro rho 630 eps 0.4 porosityEvolution darcy-high
darcy 6e10 exchangeSurface 1e5 exchangeCoef 2.0 emissivity 1.0),
initialCondition.thermal/chemical, thermalPropertiesSolid (Trange, derived
diffusivity, mixture conductivity/capacity), thermalPropertiesFluid NASA7 cp +
derived diffusivity, radiationProperties band deposition.

Rewritten (recorded in manifest):
  dimension 2 -> 3, axisym true -> dropped (3D has no axisym; loader rejects it)
  geometry  [0.053, 0.3] (r,z cylinder) -> [0.053, 0.053, 0.3] (box)
  sphere centre [0, 0.15] -> [0.0265, 0.0265, 0.15]
  lateral BC: ax axis-symmetry left face -> four walls at the furnace temperature
  sampling/point locations (r,z) -> (x,y,z) on the centre ray
  flowProperties.gasState dropped (not implemented on 3D) -> viscosity basis
      'dynamic' becomes 'kinematic' (3D has no rho_g book; documented residual)
  flowProperties.openZScalarBC dropped (ax-only)
  basic.pressureEvolution dropped (no 3D pressure module)
  basic.pyroMassSource dropped (3D injects the pyro mass source unconditionally)
  basic.pyroMassSourceEnthalpy KEPT true (defect 9: the 2D/3D reaction book now
      books the newborn gas' birth enthalpy, the ax heatUpGas term)
  thermalPropertiesFluid.capacityDensity dropped (ax-only)
  thermalPropertiesFluid.conductivity eucken -> quartic polynomial in T fitted to
      the ax corrected-Eucken kappa(T)/rho_g(T) on 305-900 K (the archived campaign
      twins predate the 2D/3D Eucken arm; the rho_g conversion is needed because the
      campaign-era DERIVED diffusivity divided by the lattice density ~1 where ax
      divides by the physical gas density).  The arithmetic lives in
      fit_park6_3d_conductivity.py.  ``--parity`` restores the real ``eucken`` arm
      (2026-11-15) and the physical-density diffusivity book with it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
SRC_DIR = REPO / "configs" / "park6_ofaligned_2026-10-29"
OUT_DIR = REPO / "configs" / "park6_3d_2026-11-01"
PARITY_DIR = OUT_DIR / "parity"

#: The parity legs are the "new caliber" (gasState + pressureEvolution + axial
#: throughflow), run on the 150 s window the six-temperature comparison uses.
PARITY_END_TIME = 150.0

#: Checkpoint cadence for parity legs, in PHYSICAL seconds (both entry paths divide
#: by dt).  A 150 s parity leg costs ~100 min of wall clock here and the 83 C thermal
#: watchdog (R92) stops a process after ~30 min of full GPU load, so parity legs are
#: only runnable if they are resumable; 25 s keeps a chunk at ~15 min of physics.
PARITY_CHECKPOINT_INTERVAL = 25.0

#: ax campaign end times (docs/devlog/2026-10/2026-10-25.md)
END_TIME = {
    633: 1500.0,
    688: 1200.0,
    736: 800.0,
    783: 800.0,
    831: 600.0,
    879: 500.0,
}
TEMPS = tuple(END_TIME)

GEOM = [0.053, 0.053, 0.3]
RADIUS = 0.0127
CENTRE = [GEOM[0] / 2.0, GEOM[1] / 2.0, 0.15]
SURFACE_Z = CENTRE[2] + RADIUS

#: Quartic fit of the ax Eucken kappa(T) re-booked for the 2D/3D POLYNOMIAL arm.
#: ``fit_park6_3d_conductivity`` holds the arithmetic (ax k(T)/rho_g(T), because 3D's
#: DERIVED diffusivity divides by the LATTICE density ~1 while ax divides by the
#: physical gas density P0/(R_s T)); this module only consumes the coefficients.
from fit_park6_3d_conductivity import fit_for_leg  # noqa: E402  (script-dir import)


def build(
    t_leg: int, *, parity: bool = False, end_time: float | None = None
) -> tuple[dict, dict]:
    """Return (3D config, transformation record) for one furnace temperature.

    ``parity=False`` (default) reproduces the archived six-temperature campaign
    twins bit-for-bit.  ``parity=True`` additionally keeps the ax physics that
    2D/3D could not express when the campaign ran (gasState + p/rho_g ledger +
    cp*rho_g capacity + axial throughflow), i.e. the "new caliber".
    """
    src = SRC_DIR / f"T{t_leg}_park6.yaml"
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    rec: dict = {"source": str(src.relative_to(REPO)), "changes": []}

    def note(kind: str, path: str, ax_value, why: str):
        rec["changes"].append(
            {"kind": kind, "path": path, "ax": ax_value, "why": why}
        )

    b = cfg["basic"]
    note("change", "basic.dimension", b["dimension"], "3D twin; the ax leg is axisymmetric 2D")
    b["dimension"] = 3
    note("drop", "basic.axisym", b.pop("axisym", None),
         "loader rejects dimension:3 + axisym:true (src/LBM/config/_config_loader.py:202)")
    for key in ("pressureEvolution", "pyroMassSource"):
        if key in b:
            note("drop", f"basic.{key}", b.pop(key),
                 "no 3D carrier: the pressure module is 2D/ax-only, and the 3D "
                 "pyrolysis mass source is unconditional (the flow always consumes "
                 "drho), so neither switch exists here")
    # Defect 9: ax credits the newborn gas with its birth sensible heat
    # (pyroMassSourceEnthalpy: true on the campaign legs). Since 2026-11-03 the
    # 2D/3D reaction book implements the same heatUpGas term behind the key; it is
    # still OFF here because the archived six-temperature evidence was produced
    # with the OFF book -- the A/B that decides the default lives in
    # tests/docs/experiments/park6_3d_2026-11-01/README.md defect 9.
    if "pyroMassSourceEnthalpy" in b:
        note("drop", "basic.pyroMassSourceEnthalpy", b.pop("pyroMassSourceEnthalpy"),
             "defect 9 term now exists on 2D/3D (ax heatUpGas parity) but defaults "
             "OFF; the archived 150 s evidence was produced with it OFF, so the twin "
             "keeps the OFF book until the A/B says otherwise")
    b["name"] = f"{b.get('name', 'park6')}_3d"
    b["arch"] = "gpu"

    # ---- space / time -------------------------------------------------------
    note("change", "spaceControl.geometry", cfg["spaceControl"]["geometry"],
         "ax radial 0.053 m x axial 0.3 m cylinder -> square box with the same "
         "width and height so the sphere keeps its 25.4 mm diameter on 1 mm cells")
    cfg["spaceControl"]["geometry"] = list(GEOM)
    note("change", "timeControl.endTime", cfg["timeControl"]["endTime"],
         "ax campaign end time for this furnace temperature")
    cfg["timeControl"]["endTime"] = END_TIME[t_leg]

    # ---- flow properties ----------------------------------------------------
    fp = cfg["flowProperties"]
    # Saved verbatim for the parity legs: since 2026-11-14 LBM3D carries the
    # p/rho_g ledger, so the ax block can be kept instead of dropped.
    ax_gas_state = json.loads(json.dumps(fp["gasState"])) if "gasState" in fp else None
    for key in ("gasState", "openZScalarBC"):
        if key in fp:
            note("drop", f"flowProperties.{key}", fp.pop(key),
                 "not implemented on LBM3D (loader raises 'LBM_ax knob' / "
                 "'not implemented on LBM3DSolver')")
    visc = fp["viscosity"]
    if str(visc.get("basis", "")).lower() == "dynamic":
        note("change", "flowProperties.viscosity.basis", visc["basis"],
             "the ax leg ran the OPENFOAM DYNAMIC book (nu = mu/rho_g, rho_g = "
             "P0/(R_mix T)); 3D has no flowProperties.gasState, so the polynomial "
             "is read as the kinematic book. As/Ts are unchanged, so the 3D gas "
             "viscosity is rho_g times smaller than the ax leg's (rho_g ~ 0.55 at "
             "633 K) -- residual, gas viscosity is a second-order knob here")
        visc["basis"] = "kinematic"

    # ---- fluid thermal properties ------------------------------------------
    tf = cfg["thermalPropertiesFluid"]
    ax_cap_density = tf.get("capacityDensity")
    if "capacityDensity" in tf:
        note("drop", "thermalPropertiesFluid.capacityDensity", tf.pop("capacityDensity"),
             "ax-only density book (loader: LBM_ax knob)")
    cond = tf.get("conductivity", {})
    ax_cond = json.loads(json.dumps(cond)) if cond else None
    if str(cond.get("type", "")).lower() == "eucken":
        fit = fit_for_leg(cfg)
        note("change", "thermalPropertiesFluid.conductivity", dict(cond),
             "3D has no eucken arm (loader: 'only supported by LBM_ax'); replaced by a "
             "QUARTIC POLYNOMIAL fitted to the ax corrected-Eucken kappa(T) over "
             f"{fit['band'][0]:g}-{fit['band'][1]:g} K (max rel err "
             f"{fit['max_rel_err']:.2e}), divided by rho_g(T)=P0/(R_s T) because 3D's "
             "DERIVED diffusivity uses the lattice density (~1) where ax uses the "
             "physical gas density; k_lattice(305/600/900 K) = "
             f"{fit['kappa_lattice']['305']:.4f}/{fit['kappa_lattice']['600']:.4f}/"
             f"{fit['kappa_lattice']['900']:.4f} W/(m K)")
        tf["conductivity"] = {"type": "polynomial", "data": list(fit["coeffs"])}

    # ---- chemistry ----------------------------------------------------------
    chem = cfg["chemicalProperties"]
    dropped_species_visc = []
    for sp_name, entry in chem.get("species", {}).items():
        visc_sp = entry.get("viscosity")
        if visc_sp is not None and (
            str(visc_sp.get("type", "")).lower() == "sutherland"
            or "Tref" in visc_sp or "dynamic" in visc_sp
        ):
            entry.pop("viscosity")
            dropped_species_visc.append(sp_name)
    if dropped_species_visc:
        note("drop", "chemicalProperties.species.<n>.viscosity", dropped_species_visc,
             "3D rejects the LBM_ax species-viscosity channel (Sutherland As/Ts in Pa s "
             "+ Schmidt at Tref); the ax leg's eucken kappa was replaced by the constant "
             "stand-in above, and diffusion uses the species diffusitivity, so these "
             "entries had no 3D consumer -- residual, same D as the ax leg")

    # ---- geometry / initial state ------------------------------------------
    geo = cfg["geometry"]["wood_particle"]
    note("change", "geometry.wood_particle.center", geo["center"],
         "ax [r, z] = [0, 0.15] on the symmetry axis -> box centre")
    geo["center"] = list(CENTRE)
    note("change", "geometry.wood_particle.radius", geo["radius"],
         "same 25.4 mm sphere (R = 12.7 mm) as the ax leg; unchanged")
    cfg["initialCondition"]["chemical"]["N2"]["value"] = 1.0

    # ---- conversion-driven field refresh ------------------------------------
    # ax refreshes rho_s / porosity / coefDarcy / emissivity on the DEVICE
    # (LBM_ax/_core.py:480 "recompute rhos ... every evo_refresh_interval steps",
    # device-only backend: app.py:1137).  2D/3D default to the host-numpy twin,
    # which round-trips every masked 3D field through numpy on EVERY step
    # (common/_evolution_udf.py:38 evo_refresh_interval=1) -- measured here as the
    # whole per-step cost (~0.1 s/step at 843k cells) and the reason CUDA gave no
    # speedup.  The 'kernel' backend is the documented 2D/3D port of the same
    # arithmetic (common/_evolution_udf.py:209), so this is a PARITY fix, not a
    # physics change.
    for zone_name, zone in cfg["initialCondition"]["solid"].items():
        if isinstance(zone, dict) and "porosityEvolution" in zone:
            note(
                "add",
                f"initialCondition.solid.{zone_name}.refreshBackend",
                None,
                "ax refreshes the conversion-driven fields on the device; the 3D "
                "host-numpy default round-trips every masked field per step and "
                "dominated the step cost. 'kernel' is the documented identical "
                "2D/3D port (common/_evolution_udf.py:209)",
            )
            zone["refreshBackend"] = "kernel"

    # ---- boundary conditions ------------------------------------------------
    bcs = cfg["boundaryCondition"]
    t_bc = float(bcs["right"]["thermalFluid"]["value"])
    wall = {
        "flow": {"type": "wall"},
        "thermalFluid": {"type": "fixedValue", "value": t_bc},
        "thermalSolid": {"type": "none"},
        "chemical": {"type": "zeroGradient"},
    }
    note("change", "boundaryCondition.left", dict(bcs["left"]),
         "ax left face is the r=0 symmetry axis; the 3D box has no axis, so the "
         "four lateral walls carry the furnace temperature (right face value)")
    for face in ("left", "right", "forward", "back"):
        bcs[face] = json.loads(json.dumps(wall))
    bcs["down"]["flow"]["velocity"] = [0.0, 0.0, 0.01]
    bcs["down"]["flow"].setdefault("type", "inlet")
    note("change", "boundaryCondition.down.flow.velocity", [0.0, 0.01],
         "ax inlet velocity [u_r, u_z] = [0, 0.01] m/s along +z")
    for face in ("down", "up"):
        bcs[face].setdefault("thermalSolid", {"type": "none"})
    note(
        "residual",
        "boundaryCondition.down/up",
        "ax axial inlet/outlet",
        "in 3D down/up are the y-normal faces (LBM3D/_bchandler.py::_face_axis_3d), so the "
        "axial [0,0,0.01] inlet velocity is TANGENTIAL here (no normal inflow) and the "
        "outlet_pressure sits on a side face; the tube axis is z (forward/back). Kept for "
        "comparability with the archived 6-temperature campaign; the ax-faithful variant is "
        "an open item (see README §8.3). Consequence: the advective outlet is up (y+), so "
        "flux samplers must say `face: y+` (see next block) -- the historical face-less "
        "default was x+, a wall, and read ~1e-13 kg no matter what left the domain.",
    )

    # ---- sampling -----------------------------------------------------------
    samp = cfg["sampling"]
    for item in samp["items"]:
        if item.get("type") != "point":
            continue
        loc = item.get("location") or []
        if len(loc) != 2:
            continue
        z = float(loc[1])
        name = str(item.get("name", ""))
        if abs(z - 0.162) < 1e-9:
            # 12.7 mm is the voxel-sphere boundary: the cell containing exactly
            # R is not covered by the binary occupancy, so a solid-temperature
            # probe there reads the untouched 305 K initial value forever.
            # Put the solid probe 1.2 mm INSIDE (11.5 mm) and the gas probe just
            # outside (12.9 mm) so both are meaningful.
            z_3d = 0.1615 if name.startswith("TS") else 0.1629
        else:
            z_3d = CENTRE[2]
        item["location"] = [CENTRE[0], CENTRE[1], z_3d]
    # 1 s of samples: the ax legs sample every 10 s over 500-1500 s, but the 3D
    # campaign runs a 50 s common window, so 10 s would leave five points per curve.
    samp["interval"] = 1.0
    note("change", "sampling.items[*].location", "ax points [r=0, z]",
         "3D points on the centre ray: centre z=0.15, TS surface probe z=0.1615 "
         "(inside voxel solid), TF surface probe z=0.1629 (gas film)")
    note("change", "sampling.interval", "ax 10 s",
         "3D 1 s (50 s common window leaves only five 10 s samples)")
    # Flux samplers: the ax config left `face` implicit, which the sampler maps to x+ (a wall
    # in the 3D box) -- the "mass leaving" channel then read ~1e-13 kg regardless of the real
    # outflow, and the campaign ledger could not be closed. The 3D advective outlet is `up`
    # (y+); the pressure outlet has no inflow counterpart, so an inlet sampler (if any) stays
    # on the inlet face `down` (y-).
    flux_faces = {"outlet_flux": "y+", "inlet_flux": "y-"}
    for item in samp["items"]:
        kind = item.get("type")
        if kind in flux_faces and "face" not in item:
            item["face"] = flux_faces[kind]
            note("add", f"sampling.items[{item.get('name', kind)}].face", None,
                 f"{kind} must name its face: the face-less default is x+ (a wall) and reads "
                 f"zero advective flux; the 3D outlet is up (y+)")

    # ---- output paths -------------------------------------------------------
    stamp = f"park6_T{t_leg}_3d"
    root = f"runs/park6_3d_2026-11-01/{stamp}"
    for sub, key in (("vtk", "vtk"), ("ckpt", "checkpoint"), ("snap", "snapshot")):
        node = cfg["outputControl"][key]
        if "path" in node:
            node["path"] = f"{root}/{sub}_{t_leg}"
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    cfg["outputControl"]["checkpoint"]["interval"] = 1e9
    cfg["outputControl"]["snapshot"]["interval"] = 1e9
    samp["output_dir"] = f"{root}/T{t_leg}"
    note("change", "outputControl/sampling paths", "ax campaign run dir",
         "one 3D run dir per leg; VTK/checkpoint/snapshot stay off (only sampling)")

    # ---- radiation ----------------------------------------------------------
    rad = cfg["radiationProperties"]
    rad["Tambient"] = t_bc
    note("change", "radiationProperties.Tambient", rad.get("Tambient"),
         "ax leg writes the furnace temperature here; keep it in sync with the BC")
    # The band book's default cell-volume split puts the shell power into the CELL
    # volume, while the solid energy equation divides by cp*rhos (proportional to
    # the PLIC occupancy). On the 3D box mesh the unit-sphere STL leaves slivers with
    # solid fraction ~2e-5 in the band, so at 879 K the implied increment is
    # ~1.2e5 K/step and the leg NaNs within 30 steps. ax never sees this because its
    # axisymmetric occupancy is binary (no slivers). The documented remedy
    # (`bandVolumeWeighting: solid`, continuous_band_weights docstring) splits the
    # SAME total power by absorbing solid volume, so dT/dt is uniform across the band.
    rad["bandVolumeWeighting"] = "solid"
    note("change", "radiationProperties.bandVolumeWeighting", "cell (default)",
         "3D PLIC cut cells in the radiation band carry solid fraction down to ~2e-5; "
         "cell-volume weighting makes dT/dt of a sliver scale as 1/f and the 879 K leg "
         "NaNs in 30 steps. Solid-volume weighting keeps the total power identical and "
         "makes dT/dt uniform across the band (ax has binary occupancy, no slivers).")
    if parity:
        _apply_parity(
            cfg,
            note,
            ax_gas_state=ax_gas_state,
            ax_cap_density=ax_cap_density,
            ax_cond=ax_cond,
            t_bc=t_bc,
            t_leg=t_leg,
            end_time=end_time,
        )
    return cfg, rec


def _apply_parity(
    cfg: dict,
    note,
    *,
    ax_gas_state: dict | None,
    ax_cap_density,
    ax_cond: dict | None,
    t_bc: float,
    t_leg: int,
    end_time: float | None,
) -> None:
    """Keep the ax physics the campaign twins had to drop (the "new caliber").

    Everything here was unreachable when the six-temperature campaign ran: the
    3D solver had no p/rho_g ledger (so ``gasState`` and the ax ``dynamic``
    viscosity basis were refused), no ``capacityDensity`` consumer, and the twin
    put the axial inlet on ``down`` == y (tangential, R91).  Each item was then
    measured on its own (README §7.25.20/§7.25.21/§7.25.22/§7.25.23/§7.25.25);
    this mode stacks them into one config.
    """
    fp = cfg["flowProperties"]
    if ax_gas_state:
        fp["gasState"] = ax_gas_state
        note(
            "add",
            "flowProperties.gasState",
            dict(ax_gas_state),
            "PARITY: the ax leg declares gasState and LBM3D now carries the "
            "p/rho_g ledger (LBM3D/_pressure.py, 2026-11-14). Kept verbatim: "
            "P0/T_ref from ax; R_specific is derived from the inert species "
            "when absent, exactly as ax derives it from the mixture",
        )
    visc = fp.setdefault("viscosity", {})
    note(
        "change",
        "flowProperties.viscosity.basis",
        visc.get("basis"),
        "PARITY: with gasState armed the ax DYNAMIC book (nu = mu/rho_g) is "
        "available on 3D too, so the campaign's 'kinematic' stand-in is undone "
        "(§7.25.21 measured the stand-in alone as -1.5 K)",
    )
    visc["basis"] = "dynamic"
    cfg["basic"]["pressureEvolution"] = True
    note(
        "add",
        "basic.pressureEvolution",
        None,
        "PARITY: 3D has the pressure ledger now (§7.25.23); the campaign twins "
        "ran with it refused by the loader",
    )
    if ax_cap_density is not None:
        cfg["thermalPropertiesFluid"]["capacityDensity"] = ax_cap_density
        note(
            "add",
            "thermalPropertiesFluid.capacityDensity",
            None,
            "PARITY: 3D can express cp*rho_g since 2026-11-14 (§7.25.25); the "
            "campaign twins silently used cp*1",
        )
    if ax_cond is not None and str(ax_cond.get("type", "")).lower() == "eucken":
        cfg["thermalPropertiesFluid"]["conductivity"] = json.loads(json.dumps(ax_cond))
        note(
            "add",
            "thermalPropertiesFluid.conductivity",
            dict(ax_cond),
            "PARITY: 2D/3D gained the Eucken arm on 2026-11-15 "
            "(common/_thermal_base.py::eucken_conductivity, same C1/C2/R and "
            "Cv = cp - R as LBM_ax/_eucken.py), so the twin runs ax's OWN k(T) "
            "law instead of the quartic stand-in. Priced at 879 K / 30 s the "
            "stand-in was 2.75x too conductive (0.178 vs 0.060 W/(m K)) and worth "
            "+47.3 K on the surface; the gasState + dynamic-mu backstops live in "
            "LBM2D/_initialize.py / LBM3D/_initialize.py",
        )
    if not cfg["basic"].get("pyroMassSourceEnthalpy"):
        cfg["basic"]["pyroMassSourceEnthalpy"] = True
        note(
            "add",
            "basic.pyroMassSourceEnthalpy",
            None,
            "PARITY: the ax reference declares it and ax defaults it ON; LBM3D "
            "defaults it OFF (_pyro_mass_enthalpy = False). Measured at 879 K / "
            "30 s the term alone is a no-op (-0.00 K surface: it scales with "
            "T_s - T_f at the reaction site, which is still ~0 early), but a "
            "same-caliber leg must carry it or the solid keeps the enthalpy the "
            "escaping volatiles should take away once the interior reacts",
        )

    # PARITY darcy: the campaign source configs carry the ax CAMPAIGN value
    # (6e10 m^-2).  3D cannot run it — devlog 2026-11-01 e-「缺陷⑤」: the porous
    # volume source has no outlet on 3D (ax has pressureEvolution), and the
    # measured consequence is a NaN within ~9 s at DX=1e-3/DT=2.5e-3.  The ax leg
    # this parity set is compared against is the *matching* one
    # (`configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_narrow.yaml`,
    # darcy 1e7), so the twin must carry 1e7 — otherwise it is not a twin of that
    # leg at all, and it cannot even start.
    for zone in cfg.get("initialCondition", {}).get("solid", {}).values():
        if isinstance(zone, dict) and zone.get("darcy") not in (None, 1.0e7):
            note(
                "change",
                "initialCondition.solid.*.darcy",
                zone["darcy"],
                "PARITY: 3D cannot run the ax campaign 6e10 (no volumetric outlet "
                "for the porous mass source; NaN at ~9 s). The ax leg this set is "
                "compared against is darcy 1e7, so the twin carries 1e7. Inside the "
                "particle the pore gas is stagnant at both values (rate = eps*nu*Dc "
                ">> 1), so the pair is comparable",
            )
            zone["darcy"] = 1.0e7

    wall = {
        "flow": {"type": "wall"},
        "thermalFluid": {"type": "fixedValue", "value": t_bc},
        "thermalSolid": {"type": "none"},
        "chemical": {"type": "zeroGradient"},
    }
    inlet = {
        "flow": {"type": "inlet", "velocity": [0.0, 0.0, 0.01]},
        "thermalFluid": {"type": "fixedValue", "value": t_bc},
        "thermalSolid": {"type": "none"},
        "chemical": {"type": "fixedValue", "N2": 1.0},
    }
    outlet = {
        "flow": {"type": "outlet_pressure", "rho": 1.0},
        "thermalFluid": {"type": "zeroGradient"},
        "thermalSolid": {"type": "none"},
        "chemical": {"type": "zeroGradient"},
    }
    bcs = cfg["boundaryCondition"]
    for face in ("left", "right", "down", "up"):
        bcs[face] = json.loads(json.dumps(wall))
    bcs["forward"] = inlet  # z- face (k = 0): ax inlet at z = 0, flowing +z
    bcs["back"] = outlet  # z+ face (k = nz-1): ax outlet
    note(
        "change",
        "boundaryCondition.forward/back (+ four walls)",
        "ax axial inlet/outlet",
        "PARITY: the tube axis in 3D is z, so the ax inlet/outlet move to "
        "forward (z-) / back (z+) and the four lateral faces become furnace "
        "walls. This retires the campaign twin's tangential `down` inlet, which "
        "R91 froze as a closed furnace (measured cost of that: -0.3..-7.3 K "
        "surface, §7.25.20 -- real but not the main term)",
    )
    for item in cfg["sampling"]["items"]:
        kind = item.get("type")
        if kind in ("outlet_flux", "inlet_flux"):
            item["face"] = "z+" if kind == "outlet_flux" else "z-"
    note(
        "change",
        "sampling.items[outlet_flux/inlet_flux].face",
        "y+/y-",
        "PARITY: the advective outlet is now the z+ face, so the flux samplers "
        "follow the outlet instead of the (now walled) y+ face",
    )

    cfg["timeControl"]["endTime"] = float(
        PARITY_END_TIME if end_time is None else end_time
    )
    stamp = f"park6_T{t_leg}_3d_parity"
    root = f"runs/park6_3d_2026-11-01_parity/{stamp}"
    for sub, key in (("vtk", "vtk"), ("ckpt", "checkpoint"), ("snap", "snapshot")):
        node = cfg["outputControl"][key]
        if "path" in node:
            node["path"] = f"{root}/{sub}_{t_leg}"
    cfg["sampling"]["output_dir"] = f"{root}/T{t_leg}"
    cfg["basic"]["name"] = f"park6_T{t_leg}_3d_parity"
    cfg["outputControl"]["checkpoint"]["interval"] = float(PARITY_CHECKPOINT_INTERVAL)
    note(
        "change",
        "outputControl.checkpoint.interval",
        "1e9 (never writes)",
        "PARITY: a 150 s parity leg is ~100 min of wall clock and the machine trips "
        "the 83 C thermal watchdog (R92) after ~30 min of load, so the leg must be "
        f"resumable - checkpoint every {PARITY_CHECKPOINT_INTERVAL:g} physical seconds "
        "and continue with `cli.py --restart auto`",
    )
    note(
        "change",
        "timeControl.endTime / output paths",
        "ax campaign end time",
        "PARITY legs run the 150 s common window the six-temperature comparison "
        "uses (the campaign end times are 500-1500 s); run dir is separate so "
        "the archived evidence is never overwritten",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--parity",
        action="store_true",
        help="emit the new-caliber twins (gasState + pressureEvolution + "
        "capacityDensity + axial throughflow) instead of the campaign twins",
    )
    ap.add_argument(
        "--temperature",
        type=int,
        default=None,
        help="build a single leg (default: all six)",
    )
    ap.add_argument(
        "--end-time",
        type=float,
        default=None,
        help=f"parity-leg end time [s] (default {PARITY_END_TIME:g})",
    )
    args = ap.parse_args()

    out_dir = PARITY_DIR if args.parity else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"source_family": "park6_ofaligned_2026-10-29", "legs": {}}
    temps = (args.temperature,) if args.temperature else TEMPS
    for t in temps:
        cfg, rec = build(t, parity=args.parity, end_time=args.end_time)
        suffix = "_parity" if args.parity else ""
        out = out_dir / f"T{t}_park6_3d{suffix}.yaml"
        out.write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=200),
            encoding="utf-8",
        )
        rec["config"] = str(out.relative_to(REPO))
        manifest["legs"][f"T{t}"] = rec
        print(f"wrote {out.relative_to(REPO)}  ({len(rec['changes'])} changes)")
    name = "manifest_parity.json" if args.parity else "manifest.json"
    (out_dir / name).write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_dir.relative_to(REPO)}/{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
