"""Role:
    Validate, register and audit the isolated Park 2010 Table 10 network.
Callers:
    Dedicated 2D Park6 runner and CPU-only contract/oracle tests.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

PARK6_TABLE10={
    "R1_wood_to_tar":("wood => tar",1.08e10,148000.0,80000.0),
    "R2_wood_to_syngas":("wood => syngas",4.38e9,152700.0,80000.0),
    "R3_wood_to_intermediate":("wood => intermediate",3.75e6,111700.0,80000.0),
    "R4_intermediate_to_char":("intermediate => char",1.38e10,161000.0,-300000.0),
    "R5_tar_to_char":("tar => char",1.0e5,108000.0,-42000.0),
    "R6_tar_to_syngas":("tar => syngas",4.28e6,108000.0,-42000.0),
}


def source_root(path:Path)->Path:
    for parent in path.resolve().parents:
        if (parent/"CONTRIBUTING.md").is_file() and (parent/"src").is_dir():return parent
    raise FileNotFoundError(f"cannot locate repository root from {path}")


def resolve_source(path:Path,value:str)->Path:
    candidate=Path(value)
    return candidate.resolve() if candidate.is_absolute() else (source_root(path)/candidate).resolve()


def sha256(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_reactions(entries:object)->list[dict]:
    if not isinstance(entries,list) or len(entries)!=len(PARK6_TABLE10):
        raise ValueError("Park6 reactions must be exactly six ordered Table 10 entries")
    required={"name","equation","rate","A_s_inv","Ea_J_mol","deltaH_J_kg","rate_unit","kinetics_unit"}
    result=[]
    for entry,(name,(equation,A,E,dH)) in zip(entries,PARK6_TABLE10.items()):
        if not isinstance(entry,dict) or set(entry)!=required:
            raise ValueError(f"Park6 {name} must have exactly keys {sorted(required)}")
        if entry["name"]!=name or entry["equation"]!=equation:raise ValueError(f"Park6 reaction order/name/equation mismatch at {name}")
        rate=entry["rate"]
        if not isinstance(rate,dict) or set(rate)!={"A","b","Ea"}:raise ValueError(f"Park6 {name} rate must contain exactly A,b,Ea")
        for key,value,target in (("A_s_inv",entry["A_s_inv"],A),("Ea_J_mol",entry["Ea_J_mol"],E),
            ("deltaH_J_kg",entry["deltaH_J_kg"],dH),("rate.A",rate["A"],A),("rate.Ea",rate["Ea"],E),("rate.b",rate["b"],0.0)):
            try:value=float(value)
            except (TypeError,ValueError) as exc:raise ValueError(f"Park6 {name}.{key} must be numeric") from exc
            if not math.isfinite(value) or not math.isclose(value,target,rel_tol=1e-12,abs_tol=0):
                raise ValueError(f"Park6 {name}.{key} differs from Table 10 expected {target}")
        if entry["rate_unit"]!="mass-based" or entry["kinetics_unit"]!="mass-based":
            raise ValueError(f"Park6 {name} must explicitly declare mass-based units")
        result.append({"name":name,"formula":equation,"A":A,"Ea_J_mol":E,"deltaH_J_kg":dH,
                       "b":0.0,"unit":"mass","kinetics_unit":"mass","fixDH":True})
    return result


def load_manifest(path:Path)->tuple[dict,list[dict]]:
    path=path.resolve();data=json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema")!="packed-bed-park6-request-v1":raise ValueError("Park6 schema must be packed-bed-park6-request-v1")
    if data.get("chemistry",{}).get("model")!="park6_table10_published":raise ValueError("Park6 chemistry.model must be park6_table10_published")
    rev=data.get("rev_equivalent")
    if rev is not None:
        if rev.get("schema")!="park6-homogeneous-rev-v1" or rev.get("representation") not in ("uniform_rectangular_porous_zone","uniform_fractional_REV_rectangle"):
            raise ValueError("Park6 REV closure schema/representation is unsupported")
        if len(rev.get("active_rectangle_m",[]))!=4 or not str(rev.get("closure_basis","")):
            raise ValueError("Park6 REV must declare a 4-bound active rectangle and closure basis")
        for key in ("bed_solid_volume_fraction_initial","bed_void_fraction_initial","bulk_rhos_initial_kg_m3","heat_transfer_surface_per_bed_volume_m2_m3","darcy_force_matched_coefficient_m2_inv","initial_wood_concentration_solver_units"):
            value=float(rev[key])
            if not math.isfinite(value) or value<0:raise ValueError(f"Park6 REV.{key} must be finite nonnegative")
        if not 0<rev["bed_solid_volume_fraction_initial"]<1 or not 0<rev["bed_void_fraction_initial"]<1:
            raise ValueError("Park6 REV initial solid fraction/porosity must lie strictly in (0,1)")
        if not math.isclose(rev["bed_solid_volume_fraction_initial"]+rev["bed_void_fraction_initial"],1.,rel_tol=0,abs_tol=1e-12):
            raise ValueError("Park6 REV solid fraction and bed void fraction must sum to one")
    if data["chemistry"].get("drying_enabled",False):raise ValueError("D0 drying is outside this Park6 H2O/moisture-free case")
    reactions=validate_reactions(data.get("chemistry",{}).get("reactions"))
    pack_path=resolve_source(path,data["source_packing"]);case_path=resolve_source(path,data["source_case"])
    source_case=json.loads(case_path.read_text(encoding="utf-8"));pack=json.loads(pack_path.read_text(encoding="utf-8"))
    if resolve_source(path,source_case["bed"]["packing_metadata_file"])!=pack_path:raise ValueError("Park6 packing path differs from source case metadata")
    if int(data["bed"]["particle_count"])!=int(pack["packing"]["count"]) or int(data["bed"]["packing_seed"])!=int(pack["seed"]):
        raise ValueError("Park6 count/seed differs from source packing archive")
    for section,keys in (("domain",("width_m","height_m","dx_m","dt_s")),
        ("flow",("viscosity_m2_s","inlet_velocity_m_s","darcy_m2_inv"))):
        for key in keys:
            if data[section][key]!=source_case[section][key]:
                raise ValueError(f"Park6 {section}.{key} differs from source case")
    for section,key in (("bed","x_min_m"),("bed","x_max_m"),("bed","packing_bounds_m"),
                        ("bed","particle_diameter_m"),("bed","solid_volume_fraction_inside_envelope")):
        if data[section][key]!=source_case[section][key]:
            raise ValueError(f"Park6 {section}.{key} differs from source case")
    if int(data["bed"]["particle_count"]) != int(source_case["bed"]["particle_count"]):
        raise ValueError("Park6 particle count differs from source case")
    if data["bed"]["packing_metadata_file"] != source_case["bed"]["packing_metadata_file"]:
        raise ValueError("Park6 packing metadata path differs from source case")
    if float(data["bed"]["porosity"]) != float(source_case["bed"]["porosity"]):
        raise ValueError("Park6 bed porosity differs from source case")
    for key in ("fluid_capacity_J_kgK", "fluid_diffusivity_m2_s", "fluid_conductivity_W_mK",
                "solid_capacity_J_kgK", "solid_diffusivity_m2_s", "solid_conductivity_W_mK",
                "reaction_heat_cap_K", "heat_transfer_coefficient_W_m2K", "specific_surface_m2_m3_solid"):
        if data["thermal"][key] != source_case["thermal"][key]:
            raise ValueError(f"Park6 thermal.{key} differs from source case")
    if not data.get("rev_equivalent") and data["chemistry"].get("wood_loading_solver_units")!=source_case["chemistry"]["wood_loading_solver_units"]:
        raise ValueError("Park6 initial wood loading differs from source case")
    if data.get("rev_equivalent"):
        closure=float(data["rev_equivalent"]["initial_wood_concentration_solver_units"])
        if not math.isclose(float(data["chemistry"]["wood_loading_solver_units"]),closure,rel_tol=0,abs_tol=1e-10):
            raise ValueError("REV chemistry wood loading must match its declared local concentration closure")
    canary_target=data.get("reporting",{}).get("target")=="canary-only temporary manifest; not a production calculation"
    for key in ("start_K","end_K","rate_K_min"):
        if key=="start_K" and canary_target:
            continue
        if data["thermal"]["furnace_ramp"][key]!=source_case["thermal"]["furnace_ramp"][key]:
            raise ValueError(f"Park6 furnace_ramp.{key} differs from source")
    source_T=float(source_case["thermal"]["initial_temperature_K"]);start=float(data["thermal"]["furnace_ramp"]["start_K"])
    canary_start=(float(data["thermal"]["initial_temperature_K"])==float(data["thermal"]["inlet_temperature_K"])==float(data["thermal"]["wall_temperature_K"])==start)
    for section,key in (("thermal","initial_temperature_K"),("thermal","inlet_temperature_K"),("thermal","wall_temperature_K")):
        expected=float(source_case[section][key])
        if not canary_target and float(data[section][key])!=expected:
            raise ValueError(f"Park6 {section}.{key} differs from source case")
        if canary_target and float(data[section][key])!=start:
            raise ValueError(f"canary Park6 {section}.{key} must equal canary furnace start")
    if not canary_start:raise ValueError("Park6 initial/inlet/wall temperatures must all equal furnace ramp start")
    if start!=source_T and not canary_target:
        raise ValueError("only an explicitly labeled temporary canary may change the source-case ramp start temperature")
    data["_manifest_path"]=path;data["_resolved_source_case"]=case_path;data["_resolved_source_packing"]=pack_path
    return data,reactions


def load_park6_manifest(path:Path):return load_manifest(path)
def validate_park6_reactions(entries):return validate_reactions(entries)
def hash_file(path:Path):return sha256(path)


def park6_stop_complete(maxima:dict,threshold:float)->bool:
    required=("wood","intermediate","tar")
    missing=[name for name in required if name not in maxima]
    if missing:raise ValueError(f"Park6 stop probe missing species maxima: {missing}")
    return all(float(maxima[name])<=float(threshold) for name in required)


def isolated_competition_expectation(reactant,branch_rates,dt):
    return competition_expectation(reactant,branch_rates,dt)


def park6_step_oracle(reactions,inventories,temperature_K,dt):
    return step_oracle(reactions,inventories,temperature_K,dt)


def park6_stop_condition(maxima,threshold):
    return park6_stop_complete(maxima,threshold)


def rate_table(reactions,temperatures=(500.,633.,688.,783.,879.,1000.)):
    rows=[]
    for T in temperatures:
        T=float(T)
        if not math.isfinite(T) or T<=0:raise ValueError("reference temperature must be positive finite kelvin")
        rows.append({"temperature_K":T,**{r["name"]:r["A"]*math.exp(-r["Ea_J_mol"]/(8.314462618*T)) for r in reactions}})
    return rows


def competition_expectation(inventory:float,rates:list[float],dt:float)->dict:
    inventory=float(inventory);rates=[float(k) for k in rates];dt=float(dt)
    if not math.isfinite(inventory) or inventory<0 or not math.isfinite(dt) or dt<=0:raise ValueError("inventory>=0 and dt>0 must be finite")
    if not rates or any(not math.isfinite(k) or k<0 for k in rates):raise ValueError("rates must be finite nonnegative")
    total=sum(rates);consumed=inventory*(-math.expm1(-total*dt));branches=[consumed*k/total for k in rates] if total else [0.0]*len(rates)
    return {"reactant_delta":-consumed,"product_deltas":branches,"mass_residual":-consumed+sum(branches),"total_consumed":consumed}


def step_oracle(reactions,inventories,temperature_K,dt):
    if len(reactions)!=6 or not math.isfinite(temperature_K) or temperature_K<=0 or not math.isfinite(dt) or dt<=0:raise ValueError("Park6 oracle requires six reactions, T>0, dt>0")
    state={k:float(v) for k,v in inventories.items()}
    if any(not math.isfinite(v) or v<0 for v in state.values()):raise ValueError("species inventories must be finite nonnegative")
    groups={};products={}
    for rxn in reactions:
        lhs,rhs=rxn["formula"].split("=>",1);r,p=lhs.strip(),rhs.strip()
        if r not in state or p not in state:raise ValueError("oracle reaction references undeclared species")
        groups.setdefault(r,[]).append(rxn);products[rxn["name"]]=p
    ds={k:0.0 for k in state}
    for reactant,branch in groups.items():
        rates=[x["A"]*math.exp(-x["Ea_J_mol"]/(8.314462618*temperature_K)) for x in branch]
        ext=competition_expectation(state[reactant],rates,dt);ds[reactant]+=ext["reactant_delta"]
        for rxn,amount in zip(branch,ext["product_deltas"]):ds[products[rxn["name"]]]+=amount
    return {"species_dS":ds,"mass_residual":sum(ds.values()),"next_inventory":{k:state[k]+ds[k] for k in state}}


def park6_step_oracle(reactions,inventories,temperature_K,dt):return step_oracle(reactions,inventories,temperature_K,dt)
def isolated_competition_expectation(reactant,branch_rates,dt):return competition_expectation(reactant,branch_rates,dt)
def rate_probes(reactions,temperatures_K=(500.,633.,688.,783.,879.,1000.)):return rate_table(reactions,temperatures_K)


def register_park6_reactions(solver,reactions,specie_unit):
    if len(reactions)!=6 or [r["name"] for r in reactions]!=list(PARK6_TABLE10):raise ValueError("refusing incomplete/unordered Park6 table")
    for r in reactions:
        solver.add_reaction(formula=r["formula"],A=r["A"],Ea=r["Ea_J_mol"],b=r["b"],Tmin=0.,deltaH=r["deltaH_J_kg"],name=r["name"],unit=specie_unit.MASS,fixDH=True,kinetics_unit=specie_unit.MASS)


def load_and_apply_park6_manifest(path:Path,args,root:Path):
    manifest,reactions=load_manifest(path);bed=manifest["bed"];domain=manifest["domain"];flow=manifest["flow"];thermal=manifest["thermal"]
    args.width=float(domain["width_m"]);args.height=float(domain["height_m"]);args.dx=float(domain["dx_m"]);args.dt=float(domain["dt_s"])
    args.nx=round(args.width/args.dx);args.ny=round(args.height/args.dx)
    args.diameter=float(bed["particle_diameter_m"]);args.particle_count=int(bed["particle_count"]);args.seed=int(bed["packing_seed"]);args.bed_x=tuple(bed["packing_bounds_m"])
    args.packing_json=Path(manifest["_resolved_source_packing"]);args.solid_volume_fraction=float(bed["solid_volume_fraction_inside_envelope"])
    args.heat_transfer_coef=float(thermal["heat_transfer_coefficient_W_m2K"]);args.specific_surface=float(thermal["specific_surface_m2_m3_solid"])
    args.inlet_velocity=float(flow["inlet_velocity_m_s"]);args.viscosity=float(flow["viscosity_m2_s"]);args.darcy=float(flow["darcy_m2_inv"])
    args.rev_equivalent=manifest.get("rev_equivalent")
    args.rev_rectangle=tuple(args.rev_equivalent["active_rectangle_m"]) if args.rev_equivalent else None
    args.rev_y=tuple(args.rev_rectangle[2:4]) if args.rev_rectangle else (0.,args.height)
    if args.rev_equivalent:
        rev=args.rev_equivalent;rect=tuple(float(x) for x in rev["active_rectangle_m"])
        if len(rect)!=4 or not (0<=rect[0]<rect[1]<=args.width and 0<=rect[2]<rect[3]<=args.height):raise ValueError("Park6 REV active_rectangle_m must be inside the full domain")
        args.bed_x=(rect[0],rect[1]);args.rev_y=(rect[2],rect[3]);args.rev_void_fraction=float(rev["bed_void_fraction_initial"])
        args.rev_bulk_rhos=float(rev["bulk_rhos_initial_kg_m3"]);args.rev_sav=float(rev["heat_transfer_surface_per_bed_volume_m2_m3"])
        args.rev_solid_k=float(thermal["solid_diffusivity_m2_s"])*args.rev_bulk_rhos*float(thermal["solid_capacity_J_kgK"])
        args.rev_material_porosity=float(rev["material_porosity"])
        args.rev_active_mask=__import__("park6_homogeneous_rev").rev_active_mask(args)
        args.rev_cell_solid_fraction=float(rev["bed_solid_volume_fraction_initial"])
        args.rev_specific_surface_intrinsic=float(thermal["specific_surface_m2_m3_solid"])
        args.rev_solid_intrinsic_rhos=float(rev.get("solid_intrinsic_density_kg_m3",600.0))
        args.rev_rho1=float(rev.get("rho1_intrinsic_kg_m3",1200.0))
        args.rev_rho_ref=float(rev["bulk_rhos_initial_kg_m3"])
        args.darcy=float(rev["darcy_force_matched_coefficient_m2_inv"]);args.wood_loading=float(rev["initial_wood_concentration_solver_units"])
    else:
        args.wood_loading=float(manifest["chemistry"]["wood_loading_solver_units"])
    args.initial_temperature=float(thermal["initial_temperature_K"]);args.inlet_temperature=float(thermal["inlet_temperature_K"]);args.wall_temperature=float(thermal["wall_temperature_K"])
    ramp=thermal["furnace_ramp"];args.furnace_ramp_start_K=float(ramp["start_K"]);args.furnace_ramp_end_K=float(ramp["end_K"]);args.furnace_ramp_rate_K_min=float(ramp["rate_K_min"])
    args.species_stop_relative_to_initial_wood=float(manifest["chemistry"]["species_stop_relative_to_initial_wood"]);args.reaction_delay=float(manifest["chemistry"]["reaction_delay_s"])
    args.species_abs_stop_threshold=args.wood_loading*args.species_stop_relative_to_initial_wood
    args.inlet_wall_corners_solid=bool(manifest.get("numerics",{}).get("inlet_wall_corners_solid",False))
    if not math.isfinite(args.reaction_delay) or args.reaction_delay<0:raise ValueError("Park6 reaction delay must be finite and nonnegative")
    if getattr(args,"disable_reactions",False):raise ValueError("Park6 manifest requires reactions enabled")
    declared=Path(manifest["reporting"]["output_directory"]);declared=declared if declared.is_absolute() else root/declared
    if args.out!=Path("runs/packed_biomass_pyrolysis") and args.out.resolve()!=declared.resolve():raise ValueError("Park6 output override must equal manifest output_directory")
    args.out=declared
    return manifest,reactions


def park6_history_metrics(solver,threshold):
    maxima={};sums={}
    for name in ("wood","intermediate","tar","syngas","char","N2"):
        values=solver.species[solver.specieName.index(name)].S.to_numpy()[:,:,0]
        maxima[name]=float(values.max());sums[name]=float(values.sum(dtype=np.float64))
    done=all(maxima[k]<=threshold for k in ("wood","intermediate","tar"))
    return {"species_max":maxima,"species_sum":sums,"species_done":done,"species_abs_stop_threshold":float(threshold)}


def run_config(manifest_path:Path,output:Path)->dict:
    """Build the complete legacy-compatible run config plus Park6 provenance."""
    manifest_path=Path(manifest_path).resolve();output=Path(output).resolve()
    manifest,reactions=load_manifest(manifest_path)
    case_path=Path(manifest["_resolved_source_case"]).resolve()
    packing_path=Path(manifest["_resolved_source_packing"]).resolve()
    packing=json.loads(packing_path.read_text(encoding="utf-8"));centers=packing.get("centers_m")
    if not isinstance(centers,list) or not centers:raise ValueError("Park6 source packing must contain nonempty ordered centers_m")
    try:canonical_centers=[[float(v) for v in point] for point in centers]
    except (TypeError,ValueError) as exc:raise ValueError("Park6 source packing centers_m must be numeric 2D points") from exc
    if any(len(point)!=2 or not all(math.isfinite(v) for v in point) for point in canonical_centers):
        raise ValueError("Park6 source packing centers_m must be finite 2D points")
    if len(canonical_centers)!=int(manifest["bed"]["particle_count"]):raise ValueError("Park6 source packing geometry count differs from particle_count")
    chemistry=manifest["chemistry"];thermal=manifest["thermal"];flow=manifest["flow"];bed=manifest["bed"]
    wood=float(chemistry["wood_loading_solver_units"]);residual=float(chemistry["species_stop_relative_to_initial_wood"])
    if not math.isfinite(wood) or wood<=0 or not math.isfinite(residual) or residual<=0:raise ValueError("Park6 wood loading and stop fraction must be positive finite")
    return {
        "run_config_schema":"packed-bed-run-v2","dt_s":float(manifest["domain"]["dt_s"]),"dx_m":float(manifest["domain"]["dx_m"]),
        "width_m":float(manifest["domain"]["width_m"]),"height_m":float(manifest["domain"]["height_m"]),
        "viscosity_m2_s":float(flow["viscosity_m2_s"]),"inlet_velocity_m_s":float(flow["inlet_velocity_m_s"]),"darcy_m2_inv":float(flow["darcy_m2_inv"]),
        "darcy_force_matched_coefficient_m2_inv":float(manifest.get("rev_equivalent",{}).get("darcy_force_matched_coefficient_m2_inv",flow["darcy_m2_inv"])),
        "rev_closure":manifest.get("rev_equivalent"),
        "rev_initial_solid_fraction":float(manifest.get("rev_equivalent",{}).get("bed_solid_volume_fraction_initial",bed["solid_volume_fraction_inside_envelope"])),
        "rev_initial_void_fraction":float(manifest.get("rev_equivalent",{}).get("bed_void_fraction_initial",1.0-bed["solid_volume_fraction_inside_envelope"])),
        "rev_initial_sav_m2_m3bed":float(manifest.get("rev_equivalent",{}).get("heat_transfer_surface_per_bed_volume_m2_m3",thermal["specific_surface_m2_m3_solid"]*bed["solid_volume_fraction_inside_envelope"])),
        "zero_inlet_corner_velocity":False,"inlet_wall_corners_solid":bool(manifest.get("numerics",{}).get("inlet_wall_corners_solid",False)),
        "nee_regularized_bc":False,"heat_transfer_coef_W_m2K":float(thermal["heat_transfer_coefficient_W_m2K"]),
        "specific_surface_m2_m3_solid":float(thermal["specific_surface_m2_m3_solid"]),
        "solid_volume_fraction":float(bed["solid_volume_fraction_inside_envelope"]),"reaction_heat_cap_K":float(thermal["reaction_heat_cap_K"]),
        "completion_residual_fraction":0.01,
        "geometry_mode":"homogeneous-rev" if manifest.get("rev_equivalent") else "tube-wall","species_stop_relative_to_initial_wood":residual,
        "finite_check_every_steps":1000,"species_probe_every_steps":1000,"initial_wood_max":wood,"species_abs_stop_threshold":wood*residual,
        "furnace_ramp_start_K":float(thermal["furnace_ramp"]["start_K"]),"furnace_ramp_end_K":float(thermal["furnace_ramp"]["end_K"]),
        "furnace_ramp_rate_K_min":float(thermal["furnace_ramp"]["rate_K_min"]),"furnace_ramp_rate_K_s":float(thermal["furnace_ramp"]["rate_K_min"])/60.,
        "reaction_enabled":True,"advection_enabled":True,"wall_temperature_K":float(thermal["wall_temperature_K"]),"wall_clearance_cells":0,
        "initial_temperature_K":float(thermal["initial_temperature_K"]),"inlet_temperature_K":float(thermal["inlet_temperature_K"]),
        "wood_loading":wood,"packing_seed":int(bed["packing_seed"]),"initial_intermediate_max":0.0,"disable_auto_visualization":True,
        "species_stop_threshold_units":"max(wood,intermediate,tar); syngas and char are products",
        "reaction_units":"mass",
        "reaction_1_A":float(reactions[0]["A"]),"particle_count":int(bed["particle_count"]),"particle_count_expected":int(bed["particle_count"]),
        "particle_diameter_m":float(bed["particle_diameter_m"]),"R_gas_J_molK":8.314462618,
        "reaction_model":str(chemistry["model"]),"reaction_table":reactions,
        "reaction_network_source":str(chemistry["network_source"]),
        "reaction_delay_s":float(chemistry["reaction_delay_s"]),
        "fluid_capacity_J_kgK":float(thermal["fluid_capacity_J_kgK"]),
        "fluid_thermal_diff_m2_s":float(thermal["fluid_diffusivity_m2_s"]),
        "fluid_conductivity_W_mK":float(thermal["fluid_conductivity_W_mK"]),
        "solid_capacity_J_kgK":float(thermal["solid_capacity_J_kgK"]),
        "solid_thermal_diff_m2_s":float(thermal["solid_diffusivity_m2_s"]),
        "solid_conductivity_W_mK":float(thermal["solid_conductivity_W_mK"]),
        "solid_capacity_density_kg_m3":float(manifest.get("rev_equivalent",{}).get("bulk_rhos_initial_kg_m3",600.0)),
        "solid_intrinsic_density_kg_m3":float(manifest.get("rev_equivalent",{}).get("solid_intrinsic_density_kg_m3",600.0)),
        "species_diffusivity_m2_s":1.0e-5,
        "source_packing_geometry_sha256":hashlib.sha256(json.dumps(canonical_centers,separators=(',', ':'),ensure_ascii=True).encode('utf-8')).hexdigest(),
        "park6_manifest":str(manifest_path),"park6_manifest_sha256":sha256(manifest_path),
        "source_case":str(case_path.relative_to(source_root(manifest_path))),"source_case_sha256":sha256(case_path),
        "source_packing":str(packing_path.relative_to(source_root(manifest_path))),"source_packing_sha256":sha256(packing_path),
        "out_dir":str(output),
    }


def park6_run_config_template(manifest,reactions,manifest_path,output):
    """Compatibility API returning only the validated canonical config."""
    canonical_manifest,canonical_reactions=load_manifest(Path(manifest_path))
    if reactions!=canonical_reactions:
        raise ValueError("Park6 run-config reaction table differs from validated manifest")
    if manifest.get("_manifest_path") is not None and Path(manifest["_manifest_path"]).resolve()!=Path(manifest_path).resolve():
        raise ValueError("Park6 run-config manifest path differs from validated manifest")
    return run_config(manifest_path,output)


def write_run_config_provenance(output,config,manifest_path,manifest,reactions):
    """Write the canonical config and immutable provenance sidecars."""
    output=Path(output).resolve()
    canonical=park6_run_config_template(manifest,reactions,manifest_path,output)
    if config!=canonical:
        differing=sorted(key for key in set(config)|set(canonical) if config.get(key)!=canonical.get(key))
        raise ValueError(f"Park6 run_config differs from canonical provenance at {differing}")
    provenance=output/"provenance"
    if not output.is_dir():
        raise FileNotFoundError(f"Park6 output directory was not created: {output}")
    provenance.mkdir(parents=True,exist_ok=True)
    text=json.dumps(canonical,indent=2,ensure_ascii=False)+"\n"
    (output/"run_config.json").write_text(text,encoding="utf-8",newline="\n")
    (provenance/"park6_run_config.json").write_text(text,encoding="utf-8",newline="\n")
    (provenance/"park6_rate_probes.json").write_text(
        json.dumps({"rows":rate_table(reactions)},indent=2,ensure_ascii=False)+"\n",
        encoding="utf-8",newline="\n")
    return canonical
def create_new_run(manifest_path:Path,output:Path):
    """Create a fresh Park6 output directory and preserve its exact manifest."""
    manifest_path=Path(manifest_path).resolve()
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        names={p.name for p in output.iterdir()}
        allowed={"run_config.json","provenance","bootstrap_logs","segment_control"}
        if not names<=allowed:
            raise FileExistsError(f"refuse to overwrite existing Park6 output {output}; contents={sorted(names)}")
        config_path=output/"run_config.json"
        if config_path.is_file():
            existing=json.loads(config_path.read_text(encoding="utf-8"))
            config=run_config(manifest_path,output)
            if existing!=config:raise ValueError("existing Park6 provenance run_config differs from manifest contract")
            if (output/"provenance"/"park6_manifest.json").is_file():
                if sha256(output/"provenance"/"park6_manifest.json")!=config["park6_manifest_sha256"]:
                    raise ValueError("existing Park6 provenance manifest differs from requested manifest")
                return config
            # A guard-owned directory may have only run_config.json and monitor logs.
            # Preserve monitor evidence and finish the fresh provenance sidecar, but
            # refuse any solver artifacts before a fresh start.
            solver_artifacts=({"checkpoints","geometry.json","history.json","summary.json"}
                              & names)
            if solver_artifacts:raise FileExistsError(f"partial Park6 solver state exists before fresh start: {sorted(solver_artifacts)}")
            provenance=output/"provenance"
            provenance.mkdir(exist_ok=True)
            shutil.copyfile(manifest_path,provenance/"park6_manifest.json")
            (provenance/"park6_manifest.sha256").write_text(config["park6_manifest_sha256"]+"  park6_manifest.json\n",encoding="utf-8",newline="\n")
            return config
        manifest,_=load_manifest(manifest_path)
        allowed={"bootstrap_logs","segment_control"}
        if manifest.get("rev_equivalent"):allowed.add("segment_logs")
        if not names<=allowed:
            raise FileExistsError(f"refuse partially initialized Park6 output {output}: {sorted(names)}")
    output.mkdir(parents=True,exist_ok=True)
    provenance=output/"provenance"
    provenance.mkdir(exist_ok=True)
    copied_manifest=provenance/"park6_manifest.json"
    shutil.copyfile(manifest_path,copied_manifest)
    config=run_config(manifest_path,output)
    if sha256(copied_manifest)!=config["park6_manifest_sha256"]:
        raise OSError("Park6 manifest provenance copy hash mismatch")
    (provenance/"park6_manifest.sha256").write_text(
        config["park6_manifest_sha256"]+"  park6_manifest.json\n",
        encoding="utf-8",newline="\n")
    return config


def validate_resume(saved,manifest_path,output):
    if Path(saved.get("park6_manifest","")).resolve()!=Path(manifest_path).resolve():raise ValueError("Park6 resume manifest path differs from saved provenance")
    if saved.get("park6_manifest_sha256")!=sha256(Path(manifest_path).resolve()):raise ValueError("Park6 resume manifest content hash differs")
    if Path(saved.get("out_dir","")).resolve()!=Path(output).resolve():raise ValueError("Park6 resume output identity differs")
    config=run_config(manifest_path,output)
    for key,value in config.items():
        if saved.get(key)!=value:raise ValueError(f"Park6 resume provenance mismatch at {key}")
    return config


def validate_park6_resume(saved,manifest_path,output):
    manifest,reactions=load_manifest(manifest_path);validate_resume(saved,manifest_path,output)
    return manifest,reactions
def create_park6_output_directory(output:Path,manifest_path:Path):
    return create_new_run(manifest_path,output) and output.resolve()


def max_paired_checkpoint(output:Path):
    checkpoints=Path(output)/"checkpoints"
    pairs=[]
    if not checkpoints.is_dir():
        raise FileNotFoundError(f"Park6 checkpoint directory not found: {checkpoints}")
    for field in checkpoints.glob("step_*.npz"):
        if field.stem.endswith("_particles"):
            continue
        try:
            step=int(field.stem.removeprefix("step_"))
        except ValueError:
            continue
        particle=checkpoints/f"step_{step:07d}_particles.npz"
        if particle.is_file():
            pairs.append((step,field,particle))
    if not pairs:
        raise FileNotFoundError("Park6 run has no paired solver and particle checkpoints")
    return max(pairs,key=lambda item:item[0])
