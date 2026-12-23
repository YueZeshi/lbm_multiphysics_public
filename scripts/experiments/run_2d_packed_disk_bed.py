from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from packed_disk_cutcell import circle_union_volume_fraction, circle_union_volume_fraction_periodic_y
from random_disk_rsa import random_sequential_adsorption


def build_tube_wall_solver_mask(occupancy, wall_clearance_cells=0):
    mask = np.asarray(occupancy, dtype=np.float32).copy()
    if wall_clearance_cells < 0:
        raise ValueError("wall_clearance_cells must be non-negative")
    if wall_clearance_cells:
        if 2 * wall_clearance_cells >= mask.shape[1] - 2:
            raise ValueError("wall_clearance_cells leaves no interior fluid rows")
        mask[:, 1:1 + wall_clearance_cells] = 0.0
        mask[:, -1 - wall_clearance_cells:-1] = 0.0
    mask[:, 0] = 0.0
    mask[:, -1] = 0.0
    return mask


def particle_inventory_from_field(wood, centers, diameter, width, height, dx, occupancy, periodic_y=False):
    inventories = np.zeros(len(centers), dtype=np.float64)
    radius = diameter / 2
    shifts = (-height, 0.0, height) if periodic_y else (0.0,)
    for pid, (cx, cy) in enumerate(centers):
        ilo = max(0, int(math.floor((cx - radius) / dx)))
        ihi = min(round(width / dx) - 1, int(math.floor(np.nextafter((cx + radius) / dx, -np.inf))))
        for shift in shifts:
            cyi = cy + shift
            jlo = max(0, int(math.floor((cyi - radius) / dx)))
            jhi = min(round(height / dx) - 1, int(math.floor(np.nextafter((cyi + radius) / dx, -np.inf))))
            for i in range(ilo, ihi + 1):
                for j in range(jlo, jhi + 1):
                    if occupancy[i, j] > 0:
                        inventories[pid] += wood[i, j] * occupancy[i, j]
    return inventories


def main() -> int:
    p = argparse.ArgumentParser(description="Packed 2D thermochemical disk bed runner")
    p.add_argument("--arch", choices=("cpu", "cuda", "gpu", "vulkan"), default="cuda")
    p.add_argument("--out", type=Path, default=Path("runs/packed_biomass_pyrolysis"))
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--max-segment-seconds", type=float, default=2.5)
    p.add_argument("--diag-every", type=int, default=10_000)
    p.add_argument("--finite-check-every", type=int, default=100)
    p.add_argument("--checkpoint-every", type=int, default=10_000)
    p.add_argument("--geometry-tolerance", type=float, default=1e-6)
    p.add_argument("--stop-file", type=Path, default=None, help="finish at the next loop boundary after this file appears")
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--packing-json", type=Path, default=None,
                   help="explicit JSON with centers_m for reproducible initial geometry")
    p.add_argument("--width", type=float, default=.010)
    p.add_argument("--height", type=float, default=.040)
    p.add_argument("--dx", type=float, default=5e-5)
    p.add_argument("--dt", type=float, default=5e-5)
    p.add_argument("--diameter", type=float, default=2e-4)
    p.add_argument("--bed-x", nargs=2, type=float, default=(.0035,.0065))
    p.add_argument("--particle-count", type=int, default=1070)
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--target-solid-fraction", type=float, default=.30)
    p.add_argument("--initial-temperature", type=float, default=300.)
    p.add_argument("--inlet-temperature", type=float, default=700.)
    p.add_argument("--wall-temperature", type=float, default=700.)
    p.add_argument("--temperature-ramp-start", type=float, default=None,
                   help="enable a linear boundary-temperature ramp from this value [K] "
                        "(inlet + both walls); None keeps the constant-T behaviour")
    p.add_argument("--temperature-ramp-rate-k-per-min", type=float, default=20.0,
                   help="boundary ramp rate [K/min]; unconstrained (no upper cap) — "
                        "the run ends on the wood-completion criterion")
    p.add_argument("--viscosity", type=float, default=1e-5)
    p.add_argument("--inlet-velocity", type=float, default=.001)
    p.add_argument("--darcy", type=float, default=1e8)
    p.add_argument("--disable-darcy", action="store_true")
    p.add_argument("--zero-inlet-corner-velocity", action="store_true",
                   help="set inlet-face velocity to zero on the two wall rows to avoid inlet/wall corner mass blow-up")
    p.add_argument("--inlet-wall-corners-solid", action="store_true",
                   help="mark the two inlet/wall corner cells as solid so face BC kernels skip them")
    p.add_argument("--nee-regularized-bc", action="store_true",
                   help="use regularized NEE boundary reconstruction, skipping pure corner equilibrium resets")
    p.add_argument("--heat-transfer-coef", type=float, default=500.)
    p.add_argument("--specific-surface", type=float, default=1000.)
    p.add_argument("--solid-volume-fraction", type=float, default=.65)
    p.add_argument("--reaction-heat-cap-K", type=float, default=0.)
    p.add_argument("--completion-residual-fraction", type=float, default=.01)
    p.add_argument("--intermediate-exhausted-fraction", type=float, default=.01,
                   help="run is complete only when the intermediate inventory also falls to this "
                        "fraction of its observed peak (wood exhaustion alone leaves most intermediate intact)")
    p.add_argument("--wood-loading", type=float, default=600.)
    p.add_argument("--wood-to-tar-A", type=float, default=2e10)
    p.add_argument("--wood-to-tar-Ea", type=float, default=147996.9)
    p.add_argument("--wood-to-intermediate-A", type=float, default=2.51e7)
    p.add_argument("--wood-to-intermediate-Ea", type=float, default=116402.5)
    p.add_argument("--reaction-delay", type=float, default=0.)
    p.add_argument("--disable-reactions", action="store_true")
    p.add_argument("--disable-advection", action="store_true")
    p.add_argument("--probe-every", type=int, default=0)
    p.add_argument("--probe-path", type=Path, default=None)
    p.add_argument("--species-probe-every", type=int, default=0)
    p.add_argument("--failure-dump", type=Path, default=None)
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--stability-probe-every", type=int, default=0)
    p.add_argument("--stability-probe-path", type=Path, default=None)
    a = p.parse_args()
    if a.steps <= 0 or min(a.width,a.height,a.dx,a.dt,a.diameter) <= 0:
        raise ValueError("steps and dimensions must be positive")
    if a.temperature_ramp_start is not None and a.temperature_ramp_rate_k_per_min <= 0:
        raise ValueError("temperature-ramp-rate-k-per-min must be > 0 when a ramp is enabled")
    if a.disable_advection:
        effective_inlet = 0.
    else:
        effective_inlet = a.inlet_velocity
    resume_root = a.resume_from if a.resume_from is not None else (a.out if a.resume else None)
    resume_geometry = resume_config = None
    if resume_root is not None:
        resume_geometry = json.loads((resume_root / "geometry.json").read_text(encoding="utf-8"))
        resume_config = json.loads((resume_root / "run_config.json").read_text(encoding="utf-8"))
        for key, attr in (("dt_s","dt"),("dx_m","dx"),("width_m","width"),("height_m","height"),
                          ("viscosity_m2_s","viscosity"),("inlet_velocity_m_s","inlet_velocity"),
                          ("darcy_m2_inv","darcy"),("heat_transfer_coef_W_m2K","heat_transfer_coef"),
                          ("specific_surface_m2_m3_solid","specific_surface"),("solid_volume_fraction","solid_volume_fraction"),
                          ("reaction_heat_cap_K","reaction_heat_cap_K"),("completion_residual_fraction","completion_residual_fraction"),
                           ("intermediate_exhausted_fraction","intermediate_exhausted_fraction"),
                          ("initial_temperature_K","initial_temperature"),("inlet_temperature_K","inlet_temperature"),
                          ("wood_loading","wood_loading"),("reaction_delay_s","reaction_delay"),
                          ("wood_to_tar_A","wood_to_tar_A"),("wood_to_tar_Ea_J_mol","wood_to_tar_Ea"),
                          ("wood_to_intermediate_A","wood_to_intermediate_A"),("wood_to_intermediate_Ea_J_mol","wood_to_intermediate_Ea")):
            # A resumed legacy config predates the intermediate-exhaustion key;
            # keep the parser default (0.01) rather than raise KeyError.
            if key in resume_config:
                setattr(a,attr,resume_config[key])
        exact_keys=("reaction_3_A","reaction_3_Ea_J_mol","reaction_3_deltaH_J_kg","fluid_capacity_J_kgK",
                    "fluid_thermal_diff_m2_s","fluid_conductivity_W_mK","solid_capacity_J_kgK",
                    "solid_thermal_diff_m2_s","solid_conductivity_W_mK","solid_capacity_density_kg_m3","species_diffusivity_m2_s")
        required_physics={"reaction_3_A":1.38e10,"reaction_3_Ea_J_mol":157975.3,"reaction_3_deltaH_J_kg":-210000.,
                    "fluid_capacity_J_kgK":1000.,"fluid_thermal_diff_m2_s":2.58e-5,"fluid_conductivity_W_mK":.0258,
                    "solid_capacity_J_kgK":1500.,"solid_thermal_diff_m2_s":2.17e-7,"solid_conductivity_W_mK":.20487,
                    "solid_capacity_density_kg_m3":600.,"species_diffusivity_m2_s":1e-5}
        for key in exact_keys:
            if key not in resume_config or not math.isclose(float(resume_config[key]),required_physics[key],rel_tol=1e-12):
                raise ValueError(f"resume physics mismatch for {key}")
        a.disable_darcy=resume_config["darcy_m2_inv"]==0.
        a.zero_inlet_corner_velocity=bool(resume_config.get("zero_inlet_corner_velocity",False))
        a.inlet_wall_corners_solid=bool(resume_config.get("inlet_wall_corners_solid",False))
        a.nee_regularized_bc=bool(resume_config.get("nee_regularized_bc",False))
        a.disable_reactions=not resume_config["reaction_enabled"]
        a.disable_advection=not resume_config["advection_enabled"]
        a.wall_temperature=resume_config["wall_temperature_K"]
        a.temperature_ramp_start=resume_config.get("temperature_ramp_start_K")
        a.temperature_ramp_rate_k_per_min=float(resume_config.get("temperature_ramp_rate_K_per_min",20.0))
        a.particle_count=resume_geometry["particle_count"]
        a.bed_x=resume_geometry["bed_x_m"]
        # The particle diameter defines the saved occupancy mask, so a resumed
        # segment must use the geometry's diameter, not the CLI default: the
        # guarded continuation does not forward --diameter, and a 500 um run
        # resumed at the 200 um default fails the coefDarcy geometry check.
        a.diameter=resume_geometry["diameter_m"]
        a.geometry_mode=resume_geometry["geometry_mode"]
        effective_inlet=0. if a.disable_advection else a.inlet_velocity
    nx, ny = round(a.width/a.dx), round(a.height/a.dx)
    if resume_root is not None:
        centers = [tuple(x) for x in resume_geometry["centers_m"]]
        occupancy = (circle_union_volume_fraction(nx,ny,a.dx,a.diameter/2,centers)
                     if resume_geometry["geometry_mode"] == "tube-wall" else
                     circle_union_volume_fraction_periodic_y(nx,ny,a.dx,a.diameter/2,centers))
        checkpoints=sorted(x for x in (resume_root/"checkpoints").glob("step_*.npz")
                           if not x.stem.endswith("_particles") and x.stem.split("_")[-1].isdigit())
        if not checkpoints:raise FileNotFoundError("no simulation checkpoint in resume source")
        source_checkpoint=max(checkpoints,key=lambda x:int(x.stem.split("_")[1]))
        with np.load(source_checkpoint) as d:
            checkpoint_step=int(d["tLattice"][0])
            filename_step=int(source_checkpoint.stem.split("_")[1])
            if checkpoint_step!=filename_step:raise ValueError("checkpoint filename/embedded step mismatch")
    else:
        if a.packing_json is not None:
            packing_data=json.loads(a.packing_json.read_text(encoding="utf-8"))
            centers=[tuple(map(float,pair)) for pair in packing_data["centers_m"]]
            if len(centers)!=a.particle_count:
                raise ValueError(f"packing has {len(centers)} centers, expected {a.particle_count}")
            packing_meta=dict(packing_data.get("packing",{}))
            x0,x1=packing_meta.get("x_bounds_m",tuple(a.bed_x))
            for i,(cx,cy) in enumerate(centers):
                if not (x0-1e-12<=cx<=x1+1e-12 and a.diameter/2-1e-12<=cy<=a.height-a.diameter/2+1e-12):
                    raise ValueError(f"packing center {i} is outside saved packing/domain bounds")
                if any((cx-px)**2+(cy-py)**2 < (a.diameter)**2*(1-1e-10) for px,py in centers[:i]):
                    raise ValueError(f"packing has overlapping disks at center {i}")
        else:
            centers, packing_meta = random_sequential_adsorption(a.width,a.height,a.diameter/2,a.target_solid_fraction,
                             a.seed,periodic_y=False,periodic_x=False,wall_contact=True,x_bounds=tuple(a.bed_x))
        if len(centers) != a.particle_count:
            raise ValueError(f"generated {len(centers)} particles, expected {a.particle_count}")
        occupancy = circle_union_volume_fraction(nx,ny,a.dx,a.diameter/2,centers)
        checkpoint_step = 0
    solver_mask = build_tube_wall_solver_mask(occupancy,0)
    solid_fraction = a.solid_volume_fraction * solver_mask
    out = a.out
    out.mkdir(parents=True,exist_ok=True)
    if resume_root is None and any(out.iterdir()):
        raise FileExistsError(f"fresh run output is not empty: {out}")
    if resume_root is not None and out.resolve()!=resume_root.resolve() and any(out.iterdir()):
        raise FileExistsError(f"resume output is not empty: {out}")
    import taichi as ti
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC, BC_FLOW, BC_MODEL, COLLISION_MODEL, SPECIE_UNIT, STREAMING_MODEL, TEMPERATURE_PROFILE
    ti.init(arch={"cpu":ti.cpu,"cuda":ti.cuda,"gpu":ti.gpu,"vulkan":ti.vulkan}[a.arch],default_fp=ti.f32,
            cpu_max_num_threads=1,offline_cache=False)
    solver=LBM2DSolver(X=a.width,Y=a.height,Z=a.dx,dx=a.dx,dt=a.dt,name="biomass_pyrolysis",
                      isThermal=True,isChemical=True,isPoro=True,collision_model=COLLISION_MODEL.BGK,
                      streaming_model=STREAMING_MODEL.AB)
    solver.boundary_condition_model=BC_MODEL.NEBB
    if a.nee_regularized_bc: solver.set_nee_regularized_bc(True)
    solver.set_viscosity(a.viscosity)
    solver.set_BC(0,BC_FLOW.inlet); solver.set_v_BC_value(0,[effective_inlet*a.dt/a.dx,0.,0.]); solver.set_rho_BC_value(0,1.)
    if a.zero_inlet_corner_velocity:
        vprofile=np.zeros((1,ny,1,3),dtype=np.float32)
        vprofile[:,1:-1,0,0]=effective_inlet*a.dt/a.dx
        solver.set_v_bc_profile(0,vprofile)
    solver.set_BC(1,BC_FLOW.outlet_pressure); solver.set_rho_BC_value(1,1.)
    solver.set_BC(2,BC_FLOW.wall); solver.set_BC(3,BC_FLOW.wall)
    for name,fix in (("wood",True),("intermediate",True),("char",True),("N2",False),("tar",False),("syngas",False)):
        solver.set_specie(name,Fix=fix,molemass=28. if name=="N2" else 100.,is_solid=fix)
        if not fix: solver.set_specie_diff(name,1e-5)
    solver.set_inert_specie("N2"); solver.set_species_diffusion_form("concentration")
    for sp in solver.species:
        sp.set_BC(0,BC.fixedValue); sp.set_BC(1,BC.zeroGradient); sp.set_BC(2,BC.noSlip); sp.set_BC(3,BC.noSlip)
    solver.species[solver.specieName.index("N2")].set_s_BC_value(0,1.)
    if not a.disable_reactions:
        for eq,A,Ea,dH,name in (("wood => tar",a.wood_to_tar_A,a.wood_to_tar_Ea,110000.,"wood_to_tar"),
             ("wood => intermediate",a.wood_to_intermediate_A,a.wood_to_intermediate_Ea,0.,"wood_to_intermediate"),
             ("intermediate => 0.65 char + 0.35 syngas",1.38e10,157975.3,-210000.,"intermediate_to_char_syngas")):
            solver.add_reaction(formula=eq,A=A,Ea=Ea,b=0.,Tmin=0.,deltaH=dH,name=name,unit=SPECIE_UNIT.MASS,fixDH=True,kinetics_unit=SPECIE_UNIT.MASS)
    solver.set_fluid_Trange([200.,1200.]); solver.set_solid_Trange([200.,1200.])
    solver.TF.v_ref=solver.TS.v_ref=200.; solver.TF.v_scale=solver.TS.v_scale=1000.
    solver.set_fluid_capacity(1000.); solver.set_fluid_thermal_diff(2.58e-5); solver.set_fluid_conductivity(.0258)
    solver.set_solid_capacity(1500.); solver.set_solid_thermal_diff(2.17e-7); solver.set_solid_conductivity(.20487)
    ramp_rate = (a.temperature_ramp_rate_k_per_min / 60.0) if a.temperature_ramp_start is not None else 0.0
    solver.TF.set_BC(0,BC.fixedValue);solver.TF.set_s_BC_value(0,a.inlet_temperature);solver.TF.set_BC(1,BC.zeroGradient)
    solver.TF.set_BC(2,BC.fixedValue);solver.TF.set_BC(3,BC.fixedValue)
    solver.TF.set_s_BC_value(2,a.wall_temperature);solver.TF.set_s_BC_value(3,a.wall_temperature)
    if a.temperature_ramp_start is not None:
        # CONSTANT_RATE: T(face,t)=T_start+rate*t, no upper clamp. step() refreshes
        # the fixed-value BC each step via update_temperature_BCs(); restart keeps
        # the same rate/start in the checkpoint, so t=0 stays the case start time.
        for face in (0,2,3):
            solver.set_TF_temperature_profile(face,TEMPERATURE_PROFILE.CONSTANT_RATE,
                                              a.temperature_ramp_start,rate=ramp_rate)
    for f in range(4):solver.TS.set_BC(f,BC.zeroGradient)
    solver.set_porous_solid(solver_mask[:,:,None],a.solid_volume_fraction,600.,a.specific_surface,a.heat_transfer_coef)
    if a.inlet_wall_corners_solid:
        corner_solid=np.zeros((nx,ny,1),dtype=np.float32);corner_solid[0,0,0]=corner_solid[0,-1,0]=1.
        solver.add_solid(corner_solid)
    solver.solid0.from_numpy(solid_fraction[:,:,None].astype(np.float32))
    solver.set_poro_Darcy(solver_mask[:,:,None],0. if a.disable_darcy else a.darcy)
    wall_rows=np.zeros((nx,ny,1),dtype=np.float32);wall_rows[:,0,0]=wall_rows[:,-1,0]=1.
    solver.set_geometry_roles(np.zeros_like(wall_rows),wall_rows)
    if resume_root is None:
        v=np.zeros((nx,ny,1,3),dtype=np.float32);v[:,:,0,0]=effective_inlet*a.dt/a.dx;solver.init_field(solver.v,v)
        tf=np.full((nx,ny,1),(a.initial_temperature-200.)/1000.,dtype=np.float32);solver.init_field(solver.TF.S,tf);solver.TF.init_g_from_S()
        ts=np.full((nx,ny,1),(a.initial_temperature-200.)/1000.,dtype=np.float32);ts[:,:,0]*=(solver_mask>0);solver.init_field(solver.TS.S,ts);solver.TS.init_g_from_S()
        for name in ("wood","intermediate","char","N2","tar","syngas"):
            value=a.wood_loading*solver_mask[:,:,None] if name=="wood" else (1.-solid_fraction[:,:,None] if name=="N2" else 0.)
            solver.init_specie(name,value)
    source_checkpoint=None
    hist=[]
    peak_intermediate = None  # observed maximum intermediate inventory (seed from resumed history)
    if resume_root is not None:
        checkpoints=sorted(x for x in (resume_root/"checkpoints").glob("step_*.npz")
                           if not x.stem.endswith("_particles")
                           and x.stem.split("_")[-1].isdigit()
                           and (resume_root/"checkpoints"/f"{x.stem}_particles.npz").is_file())
        if not checkpoints:raise FileNotFoundError("no paired simulation checkpoint and particle baseline in resume source")
        source_checkpoint=max(checkpoints,key=lambda x:int(x.stem.split("_")[1]))
        with np.load(source_checkpoint) as d:
            checkpoint_step=int(d["tLattice"][0])
            filename_step=int(source_checkpoint.stem.split("_")[1])
            if checkpoint_step!=filename_step:raise ValueError("checkpoint filename/embedded step mismatch")
        hist=json.loads((resume_root/"history.json").read_text(encoding="utf-8"))
        hist=[row for row in hist if int(row["step"])<=checkpoint_step]
        # Peak must survive a restart: intermediate can already be well past its
        # maximum, so recomputing it from the truncated history would lower the
        # bar and stop early. Rebuilt from stored per-row values only when the
        # legacy history lacks the field (then the current field seed is used).
        stored_peaks=[r.get("intermediate_sum") for r in hist if r.get("intermediate_sum") is not None]
        if stored_peaks:peak_intermediate=max(stored_peaks)
        # Legacy history has no intermediate_sum. Recover the observed peak from
        # the retained per-50 s field snapshots and the resume checkpoint itself,
        # so a restart after the peak cannot lower the exhaustion bar.
        for fp in sorted((resume_root).glob("fields_*.npz")):
            try:
                with np.load(fp) as d:
                    if "intermediate" in d:
                        v=float(np.asarray(d["intermediate"]).sum())
                        peak_intermediate=v if peak_intermediate is None else max(peak_intermediate,v)
            except (OSError,ValueError):
                continue
        try:
            with np.load(source_checkpoint) as d:
                key="specie_intermediate_S"
                if key in d:
                    v=float(np.asarray(d[key]).sum())
                    peak_intermediate=v if peak_intermediate is None else max(peak_intermediate,v)
        except (OSError,ValueError,KeyError):
            pass
        if not hist or int(hist[-1]["step"])!=checkpoint_step:
            raise ValueError("source history does not terminate at the selected checkpoint")
    solver.keep_initial_fields=True;solver.init_simulation()
    if resume_root is not None:
        with np.load(source_checkpoint) as d:
            checks=(("coefDarcy",solver.coefDarcy.to_numpy()),
                    ("TS_exchangeSurface",solver.TS.exchangeSurface.to_numpy()),
                    ("TS_exchangeCoef",solver.TS.exchangeCoef.to_numpy()),
                    ("rhos_ref",solver.rhos_ref.to_numpy()))
            for key,actual in checks:
                expected=np.asarray(d[key])
                err=float(np.max(np.abs(actual-expected)))
                if err>a.geometry_tolerance:
                    raise ValueError(f"resume geometry/property mismatch for {key}: max_abs={err:.8g} > {a.geometry_tolerance:g}")
        import logging
        solver.import_checkpoint(str(source_checkpoint),None,logging.getLogger("pyrolysis_resume"))
        checkpoint_step=int(solver.tLattice)
        filename_step=int(source_checkpoint.stem.split("_")[1])
        if checkpoint_step!=filename_step:raise ValueError("checkpoint filename/embedded step mismatch")
    (out/"checkpoints").mkdir(parents=True,exist_ok=True)
    initial_wood=None
    if resume_root is not None:
        inv=resume_root/"checkpoints"/f"step_{checkpoint_step:07d}_particles.npz"
        with np.load(inv) as d:initial_wood=np.asarray(d["per_particle_initial_wood"],dtype=np.float64)
        if initial_wood.shape!=(len(centers),) or not np.isfinite(initial_wood).all() or np.any(initial_wood<=0):
            raise ValueError("checkpoint-aligned per-particle initial wood inventory is invalid")
    else:
        initial_wood=particle_inventory_from_field(solver.species[solver.specieName.index("wood")].S.to_numpy()[:,:,0],centers,a.diameter,a.width,a.height,a.dx,occupancy)
        np.savez_compressed(out/"checkpoints"/"step_0000000_particles.npz",per_particle_initial_wood=initial_wood)
    (out/"history.json").write_text(json.dumps(hist,indent=2),encoding="utf-8")
    config={"dt_s":a.dt,"dx_m":a.dx,"width_m":a.width,"height_m":a.height,"viscosity_m2_s":a.viscosity,
      "inlet_velocity_m_s":effective_inlet,"darcy_m2_inv":0. if a.disable_darcy else a.darcy,
      "zero_inlet_corner_velocity":bool(a.zero_inlet_corner_velocity),
      "inlet_wall_corners_solid":bool(a.inlet_wall_corners_solid),
      "nee_regularized_bc":bool(a.nee_regularized_bc),
      "heat_transfer_coef_W_m2K":a.heat_transfer_coef,"specific_surface_m2_m3_solid":a.specific_surface,
      "solid_volume_fraction":a.solid_volume_fraction,"reaction_heat_cap_K":a.reaction_heat_cap_K,
      "completion_residual_fraction":a.completion_residual_fraction,
      "intermediate_exhausted_fraction":a.intermediate_exhausted_fraction,"geometry_mode":"tube-wall",
      "reaction_enabled":not a.disable_reactions,"advection_enabled":not a.disable_advection,"wall_temperature_K":a.wall_temperature,
      "wall_clearance_cells":0,"initial_temperature_K":a.initial_temperature,"inlet_temperature_K":a.inlet_temperature,
      "temperature_ramp_start_K":a.temperature_ramp_start,
      "temperature_ramp_rate_K_per_min":a.temperature_ramp_rate_k_per_min if a.temperature_ramp_start is not None else None,
      "wood_loading":a.wood_loading,"reaction_delay_s":a.reaction_delay,"wood_to_tar_A":a.wood_to_tar_A,
      "wood_to_tar_Ea_J_mol":a.wood_to_tar_Ea,"wood_to_intermediate_A":a.wood_to_intermediate_A,
      "wood_to_intermediate_Ea_J_mol":a.wood_to_intermediate_Ea,"reaction_3_A":1.38e10,"reaction_3_Ea_J_mol":157975.3,"reaction_3_deltaH_J_kg":-210000.,
      "fluid_capacity_J_kgK":1000.,"fluid_thermal_diff_m2_s":2.58e-5,"fluid_conductivity_W_mK":.0258,
      "solid_capacity_J_kgK":1500.,"solid_thermal_diff_m2_s":2.17e-7,"solid_conductivity_W_mK":.20487,
      "solid_capacity_density_kg_m3":600.,"species_diffusivity_m2_s":1e-5,"reaction_units":"mass"}
    if resume_root is None:
        geometry_record={"arrangement":"random-rsa","geometry_mode":"tube-wall","particle_count":len(centers),"centers_m":centers,"diameter_m":a.diameter,"width_m":a.width,"height_m":a.height,"dx_m":a.dx,"dt_s":a.dt,"bed_x_m":list(a.bed_x),"wall_temperature_K":a.wall_temperature,"tube_wall_contact":True,"wall_clearance_cells":0,"packing":packing_meta,"packing_json":str(a.packing_json) if a.packing_json else None}
        (out/"run_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
        (out/"geometry.json").write_text(json.dumps(geometry_record,indent=2),encoding="utf-8")
    elif out.resolve()!=resume_root.resolve():
        (out/"run_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
        geometry_record={"arrangement":"random-rsa","geometry_mode":"tube-wall","particle_count":len(centers),"centers_m":centers,"diameter_m":a.diameter,"width_m":a.width,"height_m":a.height,"dx_m":a.dx,"dt_s":a.dt,"bed_x_m":list(a.bed_x),"wall_temperature_K":a.wall_temperature,"tube_wall_contact":True,"wall_clearance_cells":0,"packing":resume_geometry.get("packing",{}),"packing_json":resume_geometry.get("packing_json")}
        (out/"geometry.json").write_text(json.dumps(geometry_record,indent=2),encoding="utf-8")
    start=int(solver.tLattice)
    interval_steps=max(1,round(50.0/a.dt))
    max_segment_steps=max(1,round(a.max_segment_seconds/a.dt))
    target=min((start//interval_steps+1)*interval_steps,start+max_segment_steps,start+a.steps)
    for step in range(start+1,target+1):
        solver.step()
        if a.finite_check_every and step%a.finite_check_every==0:
            if not all(np.isfinite(x).all() for x in (solver.rho.to_numpy(),solver.v.to_numpy(),solver.TF.S.to_numpy(),solver.TS.S.to_numpy())):
                raise FloatingPointError(f"nonfinite state at step {step}")
        stop_requested=a.stop_file is not None and a.stop_file.exists()
        if step==target or (a.checkpoint_every and step%a.checkpoint_every==0) or stop_requested:
            solver.export_checkpoint(str(out/"checkpoints"))
            np.savez_compressed(out/"checkpoints"/f"step_{step:07d}_particles.npz",per_particle_initial_wood=initial_wood)
        if step==target or (a.diag_every and step%a.diag_every==0) or stop_requested:
            ts=solver.TS.get_physical_value(solver.TS.S.to_numpy()[:,:,0]);tf=solver.TF.get_physical_value(solver.TF.S.to_numpy()[:,:,0])
            wood=solver.species[solver.specieName.index("wood")].S.to_numpy()[:,:,0]
            inv=particle_inventory_from_field(wood,centers,a.diameter,a.width,a.height,a.dx,occupancy)
            residual=inv/np.maximum(initial_wood,1e-30);completion=float(np.mean(residual<=a.completion_residual_fraction))
            intermediate_sum=float(solver.species[solver.specieName.index("intermediate")].S.to_numpy()[:,:,0].sum())
            if peak_intermediate is None or intermediate_sum>peak_intermediate:peak_intermediate=intermediate_sum
            intermediate_fraction=intermediate_sum/max(peak_intermediate,1e-30)
            genuine_completion = completion>=1.0 and intermediate_fraction<=a.intermediate_exhausted_fraction
            vel=solver.v.to_numpy()[:,:,0,:2];speed=np.linalg.norm(vel,axis=2);fluid=solver_mask<=0
            applied_bc_K = (a.temperature_ramp_start + ramp_rate*step*a.dt) if a.temperature_ramp_start is not None else a.inlet_temperature
            row={"step":step,"time_s":step*a.dt,"applied_bc_T_K":float(applied_bc_K),"gas_T_min_K":float(tf.min()),"gas_T_max_K":float(tf.max()),"gas_T_mean_K":float(tf.mean()),"particle_TS_mean_K":float(ts[solid_fraction>0].mean()),"particle_TS_max_K":float(ts[solid_fraction>0].max()),"particle_TS_min_K":float(ts[solid_fraction>0].min()),"particle_residual_wood_max_fraction":float(residual.max()),"particle_completion_fraction":completion,"completion_residual_threshold":a.completion_residual_fraction,"velocity_mean_lu":float(speed[fluid].mean()),"velocity_max_lu":float(speed[fluid].max()),"wood_sum":float(wood.sum()),"intermediate_sum":intermediate_sum,
                      "intermediate_fraction_of_peak":float(intermediate_fraction),
                      "genuine_completion":bool(genuine_completion),"finite":True}
            hist.append(row);(out/"history.json").write_text(json.dumps(hist,indent=2),encoding="utf-8");print(json.dumps(row,sort_keys=True),flush=True)
            if step==target and step%interval_steps==0:
                cp=out/"checkpoints"/f"step_{step:07d}.npz"
                field_path=out/f"fields_{step:07d}.npz"
                with np.load(cp) as d:
                    species={name:np.asarray(d[f"specie_{name}_S"]) for name in ("wood","intermediate","char","tar","syngas")}
                np.savez_compressed(field_path,TF=tf,TS=ts,velocity=vel,occupancy=occupancy,solid_fraction=solid_fraction,**species)
                snap_dir=out/"visualizations"/f"step_{step:07d}"
                import subprocess,sys
                subprocess.run([sys.executable,str(Path(__file__).with_name("visualize_packed_disk_bed_checkpoint.py")),"--run",str(out),"--step",str(step)],check=True,encoding="utf-8",capture_output=True,text=True)
                subprocess.run([sys.executable,str(Path(__file__).with_name("create_packed_bed_fields_gif.py")),"--run",str(out)],check=True,encoding="utf-8",capture_output=True,text=True)
                (out/"latest_snapshot.json").write_text(json.dumps({"step":step,"time_s":step*a.dt,"checkpoint":cp.name,"fields":field_path.name,"visualization_dir":str(snap_dir.relative_to(out)),"gif":"packed_bed_fields_every_50s.gif"},indent=2),encoding="utf-8")
            if genuine_completion or stop_requested:break
    if target > int(solver.tLattice):
        solver.export_checkpoint(str(out/"checkpoints"))
        np.savez_compressed(out/"checkpoints"/f"step_{int(solver.tLattice):07d}_particles.npz",per_particle_initial_wood=initial_wood)
        if hist and int(hist[-1]["step"]) != int(solver.tLattice):
            ts=solver.TS.get_physical_value(solver.TS.S.to_numpy()[:,:,0]);tf=solver.TF.get_physical_value(solver.TF.S.to_numpy()[:,:,0])
            wood=solver.species[solver.specieName.index("wood")].S.to_numpy()[:,:,0]
            inv=particle_inventory_from_field(wood,centers,a.diameter,a.width,a.height,a.dx,occupancy)
            residual=inv/np.maximum(initial_wood,1e-30);completion=float(np.mean(residual<=a.completion_residual_fraction))
            intermediate_sum=float(solver.species[solver.specieName.index("intermediate")].S.to_numpy()[:,:,0].sum())
            if peak_intermediate is None or intermediate_sum>peak_intermediate:peak_intermediate=intermediate_sum
            intermediate_fraction=intermediate_sum/max(peak_intermediate,1e-30)
            genuine_completion = completion>=1.0 and intermediate_fraction<=a.intermediate_exhausted_fraction
            vel=solver.v.to_numpy()[:,:,0,:2];speed=np.linalg.norm(vel,axis=2);fluid=solver_mask<=0
            applied_bc_K = (a.temperature_ramp_start + ramp_rate*int(solver.tLattice)*a.dt) if a.temperature_ramp_start is not None else a.inlet_temperature
            hist.append({"step":int(solver.tLattice),"time_s":int(solver.tLattice)*a.dt,"applied_bc_T_K":float(applied_bc_K),"gas_T_min_K":float(tf.min()),"gas_T_max_K":float(tf.max()),"gas_T_mean_K":float(tf.mean()),"particle_TS_mean_K":float(ts[solid_fraction>0].mean()),"particle_TS_max_K":float(ts[solid_fraction>0].max()),"particle_TS_min_K":float(ts[solid_fraction>0].min()),"particle_residual_wood_max_fraction":float(residual.max()),"particle_completion_fraction":completion,"completion_residual_threshold":a.completion_residual_fraction,"velocity_mean_lu":float(speed[fluid].mean()),"velocity_max_lu":float(speed[fluid].max()),"wood_sum":float(wood.sum()),"intermediate_sum":intermediate_sum,
                "intermediate_fraction_of_peak":float(intermediate_fraction),
                "genuine_completion":bool(genuine_completion),"finite":True})
            (out/"history.json").write_text(json.dumps(hist,indent=2),encoding="utf-8")
    summary={"model":"exploratory, not calibrated","particle_count":len(centers),"steps_this_segment":int(solver.tLattice)-start,"final_step":int(solver.tLattice),"final_time_s":int(solver.tLattice)*a.dt,"stop_reason":("completion" if hist and hist[-1].get("genuine_completion",False) else ("guard_stop_file" if a.stop_file is not None and a.stop_file.exists() and int(solver.tLattice)<target else ("segment_target_reached" if int(solver.tLattice)>=target else "loop_exit_before_target"))),"final_row":hist[-1] if hist else None}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
