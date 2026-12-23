"""Role:
    Run the independent Park 2010 Table 10 2D packed-bed case.
Callers:
    Explicit `--park6-manifest` dispatch from the legacy packed-bed CLI.
"""
import argparse
import hashlib
import json
import logging
import math
import os
import signal
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from packed_disk_cutcell import circle_union_volume_fraction
from packed_bed_park6 import (
    create_new_run, load_and_apply_park6_manifest, max_paired_checkpoint,
    park6_history_metrics, park6_run_config_template, register_park6_reactions, validate_park6_reactions,
    validate_park6_resume, write_run_config_provenance,
)
def _particle_inventory(wood, centers, diameter, width, height, dx, occupancy):
    """Integrate the cut-cell wood concentration into each archived disk."""
    field = np.asarray(wood, dtype=np.float64)
    occ = np.asarray(occupancy, dtype=np.float64)
    nx, ny = round(width / dx), round(height / dx)
    if field.shape != (nx, ny) or occ.shape != (nx, ny):
        raise ValueError(f"Park6 inventory shape mismatch: wood={field.shape}, occupancy={occ.shape}, expected={(nx, ny)}")
    if not np.isfinite(field).all() or not np.isfinite(occ).all():
        raise ValueError("Park6 inventory inputs must be finite")
    result = np.zeros(len(centers), dtype=np.float64)
    radius = diameter / 2.0
    for particle, (cx, cy) in enumerate(centers):
        ilo = max(0, int(math.floor((cx - radius) / dx)))
        ihi = min(nx - 1, int(math.floor(np.nextafter((cx + radius) / dx, -np.inf))))
        jlo = max(0, int(math.floor((cy - radius) / dx)))
        jhi = min(ny - 1, int(math.floor(np.nextafter((cy + radius) / dx, -np.inf))))
        for i in range(ilo, ihi + 1):
            for j in range(jlo, jhi + 1):
                if occ[i, j] > 0.0:
                    result[particle] += field[i, j] * occ[i, j]
    return result


def _solver_from_source(args, occupancy, reactions):
    if getattr(args, "rev_equivalent", None):
        from park6_homogeneous_rev import build_rev_solver, rev_occupancy
        return build_rev_solver(args, reactions, rev_occupancy(args))
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC, BC_FLOW, BC_MODEL, COLLISION_MODEL, SPECIE_UNIT, STREAMING_MODEL
    mask = np.asarray(occupancy, dtype=np.float32).copy()
    if mask.shape != (args.nx, args.ny) or not np.isfinite(mask).all():
        raise ValueError("Park6 occupancy must be a finite nx-by-ny field")
    if np.any(mask < 0.0) or np.any(mask > 1.0):
        raise ValueError("Park6 occupancy must lie in [0,1]")
    mask[:, 0] = 0.0
    mask[:, -1] = 0.0
    solid = float(args.solid_volume_fraction) * mask
    solver = LBM2DSolver(
        X=args.width, Y=args.height, Z=args.dx, dx=args.dx, dt=args.dt,
        name="park6_table10_packed_bed", isThermal=True, isChemical=True,
        isPoro=True, collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    solver.boundary_condition_model = BC_MODEL.NEBB
    solver.set_viscosity(args.viscosity)
    solver.set_BC(0, BC_FLOW.inlet)
    solver.set_v_BC_value(0, [args.inlet_velocity * args.dt / args.dx, 0.0, 0.0])
    solver.set_rho_BC_value(0, 1.0)
    solver.set_BC(1, BC_FLOW.outlet_pressure)
    solver.set_rho_BC_value(1, 1.0)
    solver.set_BC(2, BC_FLOW.wall)
    solver.set_BC(3, BC_FLOW.wall)
    for name, fixed in (("wood", True), ("intermediate", True), ("char", True),
                        ("N2", False), ("tar", False), ("syngas", False)):
        solver.set_specie(name, Fix=fixed, molemass=28.0 if name == "N2" else 100.0, is_solid=fixed)
        if not fixed:
            solver.set_specie_diff(name, 1.0e-5)
    solver.set_inert_specie("N2")
    solver.set_species_diffusion_form("concentration")
    for species in solver.species:
        species.set_BC(0, BC.fixedValue)
        species.set_BC(1, BC.zeroGradient)
        species.set_BC(2, BC.noSlip)
        species.set_BC(3, BC.noSlip)
    solver.species[solver.specieName.index("N2")].set_s_BC_value(0, 1.0)
    register_park6_reactions(solver, reactions, SPECIE_UNIT)

    solver.set_fluid_Trange([200.0, 1200.0])
    solver.set_solid_Trange([200.0, 1200.0])
    solver.TF.v_ref = solver.TS.v_ref = 200.0
    solver.TF.v_scale = solver.TS.v_scale = 1000.0
    solver.set_fluid_capacity(1000.0)
    solver.set_fluid_thermal_diff(2.58e-5)
    solver.set_fluid_conductivity(0.0258)
    solver.set_solid_capacity(1500.0)
    solver.set_solid_thermal_diff(2.17e-7)
    solver.set_solid_conductivity(0.20487)
    for face, value in ((0, args.inlet_temperature), (2, args.wall_temperature), (3, args.wall_temperature)):
        solver.TF.set_BC(face, BC.fixedValue)
        solver.TF.set_s_BC_value(face, value)
    solver.TF.set_BC(1, BC.zeroGradient)
    for face in range(4):
        solver.TS.set_BC(face, BC.zeroGradient)

    velocity = np.zeros((args.nx, args.ny, 1, 3), dtype=np.float32)
    velocity[:, :, 0, 0] = args.inlet_velocity * args.dt / args.dx
    solver.init_field(solver.v, velocity)
    normalized_temperature = (float(args.initial_temperature) - 200.0) / 1000.0
    tf = np.full((args.nx, args.ny, 1), normalized_temperature, dtype=np.float32)
    ts = np.full_like(tf, normalized_temperature)
    ts[:, :, 0] *= mask > 0.0
    solver.init_field(solver.TF.S, tf)
    solver.TF.init_g_from_S()
    solver.init_field(solver.TS.S, ts)
    solver.TS.init_g_from_S()
    for name in ("wood", "intermediate", "char", "N2", "tar", "syngas"):
        value = (float(args.wood_loading) * mask[:, :, None] if name == "wood"
                 else (1.0 - solid[:, :, None] if name == "N2" else 0.0))
        solver.init_specie(name, value)

    solver.set_porous_solid(mask[:, :, None], args.solid_volume_fraction, 600.0,
                            args.specific_surface, args.heat_transfer_coef)
    solver.set_poro_Darcy(mask[:, :, None], args.darcy)
    walls = np.zeros((args.nx, args.ny, 1), dtype=np.float32)
    walls[:, 0, 0] = 1.0
    walls[:, -1, 0] = 1.0
    solver.set_geometry_roles(np.zeros_like(walls), walls)
    solver.set_chemistry_delay(args.reaction_delay)
    solver.keep_initial_fields = True
    solver.init_simulation()
    return solver, solid, mask

def _history_row(solver, args, solid_fraction, solver_mask, centers, initial_wood, threshold, furnace_temperature):
    if getattr(args,"rev_equivalent",None):
        from park6_homogeneous_rev import homogeneous_history_row
        return homogeneous_history_row(solver,args,solid_fraction,solver_mask,threshold,furnace_temperature), park6_history_metrics(solver,threshold)
    species_max, species_sum = {}, {}
    for name in ("wood", "intermediate", "tar", "syngas", "char", "N2"):
        values=solver.species[solver.specieName.index(name)].S.to_numpy()[:,:,0]
        species_max[name]=float(values.max());species_sum[name]=float(values.sum(dtype=np.float64))
    done=all(species_max[name]<=threshold for name in ("wood","intermediate","tar"))
    wood=solver.species[solver.specieName.index("wood")].S.to_numpy()[:,:,0]
    inventory=_particle_inventory(wood,centers,args.diameter,args.width,args.height,args.dx,solver_mask)
    residual=inventory/np.maximum(np.asarray(initial_wood,dtype=np.float64),1e-30)
    speed=np.linalg.norm(solver.v.to_numpy()[:,:,0,:2],axis=2);rho=solver.rho.to_numpy()[:,:,0]
    gas=solver.TF.get_physical_value(solver.TF.S.to_numpy()[:,:,0]);solid=solver.TS.get_physical_value(solver.TS.S.to_numpy()[:,:,0])
    fluid=np.asarray(solver_mask)<=0.0
    row={"step":int(solver.tLattice),"time_s":int(solver.tLattice)*float(args.dt),"rho_min":float(rho.min()),
        "rho_max":float(rho.max()),"rho_inlet_wall_corner_max":float(max(rho[0,0],rho[0,-1])),
        "gas_T_min_K":float(gas.min()),"gas_T_max_K":float(gas.max()),"gas_T_mean_K":float(gas.mean()),
        "particle_TS_mean_K":float(solid[solid_fraction>0].mean()),"particle_TS_max_K":float(solid[solid_fraction>0].max()),
        "particle_TS_min_K":float(solid[solid_fraction>0].min()),"particle_residual_wood_max_fraction":float(residual.max()),
        "particle_completion_fraction":float(np.mean(residual<=.01)),"completion_residual_threshold":.01,
        "velocity_mean_lu":float(speed[fluid].mean()),"velocity_max_lu":float(speed[fluid].max()),
        "wood_sum":species_sum["wood"],"wood_max":species_max["wood"],"intermediate_max":species_max["intermediate"],
        "initial_wood_max":float(args.wood_loading),"species_abs_stop_threshold":float(threshold),"species_max":species_max,
        "species_sum":species_sum,"species_done":done,"furnace_temperature_K":float(furnace_temperature),"finite":True,
        "reaction_model":"park6_table10_published"}
    return row,{"species_max":species_max,"species_sum":species_sum,"species_done":done}


def _write_atomic_json(path: Path, payload: str) -> None:
    """Durably replace a Park6 JSON artifact without exposing a partial target."""
    temp=path.with_suffix(path.suffix+".tmp")
    try:
        with temp.open("w",encoding="utf-8",newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp,path)
    except OSError as exc:
        raise OSError(f"Park6 atomic JSON write failed for {path}; check filesystem free space and quota") from exc

def _write_history(path: Path, rows: list[dict]) -> None:
    _write_atomic_json(path,json.dumps(rows,indent=2,ensure_ascii=False)+"\n")

def _write_checkpoint(solver, output: Path, initial_wood) -> tuple[Path, Path]:
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    step = int(solver.tLattice)
    expected = checkpoint_dir / f"step_{step:07d}.npz"
    written = Path(solver.export_checkpoint(str(checkpoint_dir)))
    if written != expected or not expected.is_file():
        raise IOError(f"Park6 checkpoint expected {expected}, got {written}")
    sidecar = checkpoint_dir / f"step_{step:07d}_particles.npz"
    temp = checkpoint_dir / f".{sidecar.name}.{os.getpid()}.tmp.npz"
    np.savez_compressed(temp, per_particle_initial_wood=np.asarray(initial_wood, dtype=np.float64))
    os.replace(temp, sidecar)
    return expected, sidecar

def _resume_solver(args, output: Path, solver, initial_wood, centers, solid_fraction, solver_mask, checkpoint):
    step, field_path, particle_path = checkpoint
    stored_inventory = _load_initial_wood_inventory(particle_path, len(centers))
    if not np.array_equal(stored_inventory, np.asarray(initial_wood, dtype=np.float64)):
        raise ValueError(f"Park6 checkpoint baseline changed at step {step}")
    expected = {"coefDarcy": solver.coefDarcy.to_numpy(),
        "TS_exchangeSurface": solver.TS.exchangeSurface.to_numpy(), "TS_exchangeCoef": solver.TS.exchangeCoef.to_numpy(),
        "rhos_ref": solver.rhos_ref.to_numpy()}
    with np.load(field_path) as archive:
        embedded = int(np.asarray(archive["tLattice"]).reshape(-1)[0])
        if embedded != step:
            raise ValueError(f"Park6 checkpoint filename step {step} != embedded tLattice {embedded}")
        for name, current in expected.items():
            if name not in archive.files:raise ValueError(f"Park6 checkpoint missing geometry/property field {name}")
            old=np.asarray(archive[name]); current=np.asarray(current)
            if old.shape!=current.shape or not np.isfinite(old).all():raise ValueError(f"Park6 checkpoint field {name} invalid")
            if float(np.max(np.abs(old.astype(np.float64)-current.astype(np.float64))))>args.geometry_tolerance:
                raise ValueError(f"Park6 checkpoint geometry/property mismatch at {name}")
        if str(archive["ckpt_format"])!="LBM2D" or int(archive["streaming"][0])!=int(solver.streaming_model):
            raise ValueError("Park6 checkpoint format or streaming mode mismatch")
        if getattr(args,"rev_equivalent",None) and "solid" in archive.files and not np.allclose(archive["solid"],solver.solid.to_numpy(),rtol=0,atol=args.geometry_tolerance):
            raise ValueError("REV checkpoint solid geometry differs from homogeneous closure")
        if str(archive["species_form"][0])!="concentration":raise ValueError("Park6 checkpoint species form mismatch")
    solver.import_checkpoint(str(field_path), None, logging.getLogger("park6_restart"))
    if int(solver.tLattice)!=step:raise ValueError(f"Park6 imported step {solver.tLattice} != selected step {step}")
    return step

def _load_initial_wood_inventory(particle_checkpoint: Path, particle_count: int) -> np.ndarray:
    with np.load(particle_checkpoint) as archive:
        if "per_particle_initial_wood" not in archive.files:
            raise ValueError("Park6 paired particle checkpoint lacks per_particle_initial_wood")
        values = np.asarray(archive["per_particle_initial_wood"], dtype=np.float64)
    if values.shape != (int(particle_count),) or not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError("Park6 paired initial wood inventory has invalid shape or values")
    return values

def _furnace_temperature(args, step: int) -> float:
    if step <= 0:
        return float(args.furnace_ramp_start_K)
    return min(
        float(args.furnace_ramp_end_K),
        float(args.furnace_ramp_start_K)
        + (step - 1) * float(args.dt) * float(args.furnace_ramp_rate_K_min) / 60.0,
    )

def _summary_model(args):
    if getattr(args, "rev_equivalent", None):
        return "Park 2010 Table 10 proposed six-reaction; standalone homogeneous REV run"
    return "Park 2010 Table 10 proposed six-reaction; standalone exploratory run"


def _write_summary(output: Path, solver, rows: list[dict], start_step: int, threshold: float,
                   stop_reason: str, particle_count: int, args) -> None:
    final_row = rows[-1]
    summary = {
        "model": _summary_model(args),
        "reaction_model": "park6_table10_published", "particle_count": particle_count,
        "steps_this_process": int(solver.tLattice) - start_step,
        "final_step": int(solver.tLattice), "final_time_s": int(solver.tLattice) * args.dt,
        "stop_reason": stop_reason,
        "species_abs_stop_threshold_solver_units": threshold, "final_row": final_row,
    }
    _write_atomic_json(output / "summary.json",json.dumps(summary,indent=2,ensure_ascii=False)+"\n")

def _advance_segment(args, output: Path, manifest: dict, solver, solid_fraction, solver_mask,
                     centers, initial_wood, threshold: float, rows: list[dict], start_step: int) -> list[dict]:
    """One shared fresh/resume advancement path; writes only checkpoint/history/summary."""
    interval = max(1, round(50.0 / args.dt))
    segment_steps = min(args.steps, max(1, round(args.max_segment_seconds / args.dt)))
    target_step = start_step + segment_steps
    stop_path = args.stop_file
    # A pre-existing resume marker is already an operator request: don't advance
    # another step. Reconcile the selected checkpoint above, then report and exit.
    if stop_path is not None and stop_path.exists():
        if int(solver.tLattice) == start_step and start_step == 0:
            raise FileExistsError(f"stale stop marker before first fresh Park6 step: {stop_path}")
        _write_summary(output, solver, rows, start_step, threshold,
                       "operator_stop_file_or_sigterm", len(centers), args)
        return rows

    stop_flag = {"requested": False}
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    def request_stop(_signum, _frame):
        stop_flag["requested"] = True
    signal.signal(signal.SIGTERM, request_stop)
    stop_reason = "segment_boundary"
    try:
        for step in range(start_step + 1, target_step + 1):
            current_furnace = _furnace_temperature(args, step)
            for face in (0, 2, 3):
                solver.TF.set_s_BC_value(face, current_furnace)
            solver.step()

            if args.species_trace is not None and step % max(1, args.species_trace_every) == 0:
                # Debug-only per-step species ledger: sums/maxima of S and dS for the
                # gas species that show the periodic composition reset.
                record = [str(step)]
                for name in ("tar", "syngas", "N2"):
                    sp = solver.species[solver.specieName.index(name)]
                    s_arr = sp.S.to_numpy()
                    d_arr = sp.dS.to_numpy()
                    record += [f"{float(s_arr.sum()):.9g}", f"{float(s_arr.max()):.9g}",
                               f"{float(d_arr.sum()):.9g}", f"{float(d_arr.min()):.9g}"]
                with args.species_trace.open("a", encoding="utf-8") as fh:
                    fh.write(",".join(record) + "\n")

            if args.finite_check_every and step % args.finite_check_every == 0:
                arrays = [solver.rho.to_numpy(), solver.v.to_numpy(), solver.TF.S.to_numpy(), solver.TS.S.to_numpy()]
                arrays.extend(species.S.to_numpy() for species in solver.species)
                if not all(np.isfinite(array).all() for array in arrays):
                    dump=output/"diagnostics"/f"nonfinite_first_step_{step:09d}.npz"
                    dump.parent.mkdir(parents=True,exist_ok=True)
                    payload={"step":np.array([step],dtype=np.int64),"rho":solver.rho.to_numpy(),
                        "v":solver.v.to_numpy(),"TF_S":solver.TF.S.to_numpy(),"TF_dS":solver.TF.dS.to_numpy(),
                        "TS_S":solver.TS.S.to_numpy(),"TS_dS":solver.TS.dS.to_numpy(),"solid":solver.solid.to_numpy(),
                        "rhos":solver.rhos.to_numpy(),"coefDarcy":solver.coefDarcy.to_numpy()}
                    for name in ("wood","intermediate","tar","syngas","char","N2"):
                        species=solver.species[solver.specieName.index(name)]
                        payload[f"{name}_S"]=species.S.to_numpy();payload[f"{name}_dS"]=species.dS.to_numpy()
                        if not species.fix:payload[f"{name}_g"]=species.g.to_numpy()
                    np.savez_compressed(dump,**payload)
                    for name,value in payload.items():
                        if name!="step" and np.issubdtype(np.asarray(value).dtype,np.floating):
                            try:
                                finite=np.isfinite(value)
                                if finite.any():np.save(dump.parent/f"finite_{step:09d}_{name}_projection.npy",np.asarray(value)[finite])
                            except Exception:pass
                    bad=[name for name,value in payload.items() if name!="step" and not np.isfinite(value).all()]
                    raise FloatingPointError(f"nonfinite Park6 field/species at first sampled bad step {step}: {bad}; dump={dump}")
            if args.species_probe_every and step % args.species_probe_every == 0:
                if not all(np.isfinite(species.S.to_numpy()).all() for species in solver.species):
                    raise FloatingPointError(f"nonfinite Park6 species detected at step {step}")

            stop_requested = stop_flag["requested"] or (stop_path is not None and stop_path.exists())
            checkpoint_due = (
                step == target_step
                or (args.checkpoint_every > 0 and step % args.checkpoint_every == 0)
                or stop_requested
            )
            diagnostic_due = checkpoint_due or (args.diag_every > 0 and step % args.diag_every == 0) or step % interval == 0
            if not diagnostic_due:
                if stop_requested:
                    break
                continue

            _write_checkpoint(solver, output, initial_wood)
            row, _ = _history_row(
                solver, args, solid_fraction, solver_mask, centers, initial_wood,
                threshold, current_furnace,
            )
            if rows and int(row["step"]) <= int(rows[-1]["step"]):
                if int(row["step"]) == int(rows[-1]["step"]):
                    rows[-1] = row
                else:
                    raise ValueError("Park6 diagnostic step moved backwards relative to history")
            else:
                rows.append(row)
            _write_history(output / "history.json", rows)
            done = bool(row["species_done"])
            if done:
                stop_reason = "species_completion_reached"
            elif stop_requested:
                stop_reason = "operator_stop_file_or_sigterm"
            else:
                stop_reason = "segment_boundary"
            _write_summary(output, solver, rows, start_step, threshold, stop_reason, len(centers), args)
            if done or stop_requested:
                break
    finally:
        # If a signal arrived between configured diagnostics, checkpoint the exact
        # final state once and append one matching history row (never duplicate it).
        if int(solver.tLattice) > int(rows[-1]["step"]):
            _write_checkpoint(solver, output, initial_wood)
            row, _ = _history_row(
                solver, args, solid_fraction, solver_mask, centers, initial_wood,
                threshold, _furnace_temperature(args, int(solver.tLattice)),
            )
            rows.append(row)
            _write_history(output / "history.json", rows)
        if rows[-1].get("species_done", False):
            stop_reason = "species_completion_reached"
        elif stop_flag["requested"] or (stop_path is not None and stop_path.exists()):
            stop_reason = "operator_stop_file_or_sigterm"
        _write_summary(output, solver, rows, start_step, threshold, stop_reason, len(centers), args)
        signal.signal(signal.SIGTERM, previous_sigterm)
def _parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--park6-manifest",type=Path,required=True)
    parser.add_argument("--rev-equivalent",action="store_true",help="initialize the declared homogeneous REV closure instead of packed disks")
    parser.add_argument("--bed-y",type=float,nargs=2,default=None)
    parser.add_argument("--arch",choices=("cpu","cuda","gpu","vulkan"),default="cuda")
    parser.add_argument("--out",type=Path,default=Path("runs/packed_biomass_pyrolysis"))
    parser.add_argument("--steps",type=int,default=50000)
    parser.add_argument("--max-segment-seconds",type=float,default=2.5)
    parser.add_argument("--diag-every",type=int,default=50000)
    parser.add_argument("--finite-check-every",type=int,default=1000)
    parser.add_argument("--species-probe-every",type=int,default=1000)
    parser.add_argument("--species-trace",type=Path,default=None,
                        help="debug: append per-step tar/syngas/N2 S and dS aggregates to this CSV")
    parser.add_argument("--species-trace-every",type=int,default=10)
    parser.add_argument("--checkpoint-every",type=int,default=10000)
    parser.add_argument("--geometry-tolerance",type=float,default=1e-6)
    parser.add_argument("--resume-from",type=Path,default=None,
                        help="raw checkpoint import is unsupported; use --resume with --out run directory")
    parser.add_argument("--resume",action="store_true",help="resume exact Park6 run after provenance validation")
    parser.add_argument("--stop-file",type=Path,default=None)
    parser.add_argument("--disable-auto-visualization",action="store_true",
                        help="disable optional automatic visualization launches")
    return parser

def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.resume_from is not None:
        parser.error("--resume-from raw checkpoint import is unsupported; use --resume with --out run directory")
    if args.steps <= 0 or args.max_segment_seconds <= 0:
        parser.error("--steps and --max-segment-seconds must be positive")

    manifest_path = args.park6_manifest.resolve()
    manifest, reactions = load_and_apply_park6_manifest(manifest_path, args, ROOT)
    reactions = validate_park6_reactions(manifest["chemistry"]["reactions"])
    args.completion_residual_fraction = 0.01
    args.nx, args.ny = round(args.width / args.dx), round(args.height / args.dx)
    packing_path = Path(manifest["_resolved_source_packing"])
    packing = json.loads(packing_path.read_text(encoding="utf-8"))
    centers = [tuple(map(float, point)) for point in packing["centers_m"]]
    if len(centers) != args.particle_count:
        raise ValueError(f"Park6 archived packing count {len(centers)} != manifest count {args.particle_count}")
    if packing.get("shape") == "capsule_chain":
        # Capsule morphology: the solid field is the UNION of the capsules, not the sum of
        # the overlapping sub-disks that discretise them, so the exact-sum cut-cell helper
        # would double count (and its overlap guard rejects the chain by construction).
        from capsule_cutcell import capsule_union_volume_fraction
        aspect = float(packing["aspect_ratio"])
        occupancy = capsule_union_volume_fraction(
            args.nx, args.ny, args.dx,
            np.asarray(packing["capsule_centers_m"], dtype=np.float64),
            np.asarray(packing["capsule_angles_rad"], dtype=np.float64),
            args.diameter / 2.0 * (aspect - 1.0), args.diameter / 2.0)
    else:
        occupancy = circle_union_volume_fraction(args.nx, args.ny, args.dx, args.diameter / 2.0, centers)
    mask2d=rev_occupancy(args) if args.rev_equivalent else np.asarray(occupancy,dtype=np.float32).copy()
    solver_mask=np.asarray(mask2d,dtype=np.float32).copy();solver_mask[:,0]=0.;solver_mask[:,-1]=0.
    solid_fraction=((1.-args.rev_void_fraction)*solver_mask if args.rev_equivalent else args.solid_volume_fraction*solver_mask)

    output = args.out.resolve()
    resume = args.resume
    selected_checkpoint = None
    if resume:
        if not (output / "run_config.json").is_file():
            raise FileNotFoundError(f"Park6 resume config not found: {output / 'run_config.json'}")
        if not (output / "geometry.json").is_file():
            raise FileNotFoundError(f"Park6 resume geometry not found: {output / 'geometry.json'}")
        saved_cfg=json.loads((output/"run_config.json").read_text(encoding="utf-8"))
        _,saved_reactions=validate_park6_resume(saved_cfg,manifest_path,output)
        if saved_reactions!=reactions or saved_cfg.get("reaction_table")!=reactions or saved_cfg.get("reaction_model")!="park6_table10_published":
            raise ValueError("Park6 resume reaction model/table differs from validated Table 10 manifest")
        geometry=json.loads((output/"geometry.json").read_text(encoding="utf-8"))
        if not getattr(args,"rev_equivalent",None) and (geometry.get("particle_count")!=len(centers) or geometry.get("centers_m")!=[list(p) for p in centers]):
            raise ValueError("Park6 saved geometry differs from source packing centers/order")
        if getattr(args,"rev_equivalent",None) and geometry.get("geometry_mode")!="homogeneous-rev":
            raise ValueError("REV run cannot resume from a non-REV checkpoint geometry")
        selected_checkpoint=max_paired_checkpoint(output);resume_step,source_checkpoint,particle_checkpoint=selected_checkpoint
        with np.load(source_checkpoint) as archive:
            embedded=int(np.asarray(archive["tLattice"]).reshape(-1)[0]) if "tLattice" in archive.files else -1
        if embedded!=resume_step:raise ValueError(f"Park6 checkpoint filename step {resume_step} != embedded step {embedded}")
        initial_wood=(_load_initial_wood_inventory(particle_checkpoint,1) if getattr(args,"rev_equivalent",None) else _load_initial_wood_inventory(particle_checkpoint,len(centers)))
        history_path=output/"history.json"
        if not history_path.is_file():raise FileNotFoundError(f"Park6 resume history not found: {history_path}")
        rows=json.loads(history_path.read_text(encoding="utf-8"))
        if not isinstance(rows,list):raise ValueError("Park6 history must be a list of rows")
        rows=sorted((r for r in rows if int(r.get("step",-1))<=resume_step),key=lambda r:int(r["step"]))
        if rows and any(int(x["step"])>=int(y["step"]) for x,y in zip(rows,rows[1:])):
            raise ValueError("Park6 resume history has duplicate or non-increasing steps")
        threshold=float(saved_cfg["species_abs_stop_threshold"])
    else:
        config=park6_run_config_template(manifest,reactions,manifest_path,output)
        if output.exists() and any(output.iterdir()):
            allowed={"run_config.json","provenance","bootstrap_logs","segment_control"}
            if getattr(args,"rev_equivalent",None):allowed=allowed|{"geometry.json","checkpoints","history.json","summary.json","segment_logs","segment_control"}
            unexpected={p.name for p in output.iterdir()}-allowed
            if unexpected:raise FileExistsError(f"refuse to initialize non-provenance Park6 output {output}: {sorted(unexpected)}")
            config_path=output/"run_config.json"
            if config_path.is_file():
                existing=json.loads(config_path.read_text(encoding="utf-8"))
                if existing!=config:raise ValueError("pre-created Park6 provenance config differs from manifest contract")
            else:
                from packed_bed_park6 import create_new_run as _create_new_run, write_run_config_provenance as _write_config_provenance
                _create_new_run(manifest_path,output)
                _write_config_provenance(output,config,manifest_path,manifest,reactions)
        else:
            from packed_bed_park6 import create_new_run as _create_new_run
            _create_new_run(manifest_path, output)
        threshold=float(config["species_abs_stop_threshold"]);initial_wood=None;rows=[]

    import taichi as ti
    ti.init(arch={"cpu": ti.cpu, "cuda": ti.cuda, "gpu": ti.gpu, "vulkan": ti.vulkan}[args.arch],
            default_fp=ti.f32, cpu_max_num_threads=1, offline_cache=False)
    try:
        solver, solid_fraction, solver_mask = _solver_from_source(args, occupancy, reactions)
        if resume:
            initial_wood = (_load_initial_wood_inventory(particle_checkpoint,1) if getattr(args,"rev_equivalent",None) else _load_initial_wood_inventory(particle_checkpoint,len(centers)))
            if getattr(args,"rev_equivalent",None):
                start_step = _resume_solver(args, output, solver, initial_wood, [], solid_fraction, solver_mask, selected_checkpoint)
            else:
                start_step = _resume_solver(args, output, solver, initial_wood, centers, solid_fraction, solver_mask, selected_checkpoint)
            if not rows:
                raise ValueError("Park6 resume history is empty at selected checkpoint")
            if int(rows[-1]["step"]) < start_step:
                row, _ = _history_row(solver, args, solid_fraction, solver_mask, centers,
                                      initial_wood, threshold, _furnace_temperature(args, start_step))
                rows.append(row)
                _write_history(output / "history.json", rows)
            if int(rows[-1]["step"]) != start_step:
                raise ValueError("Park6 resume history does not terminate at the selected checkpoint")
            if rows[-1].get("species_done", False):
                _write_summary(output, solver, rows, start_step, threshold,
                               "species_completion_reached", len(centers), args)
                return 0
        else:
            if getattr(args,"rev_equivalent",None):
                initial_wood=np.asarray([float(solver.species[solver.specieName.index("wood")].S.to_numpy()[:,:,0].sum(dtype=np.float64))],dtype=np.float64)
            else:
                initial_wood = _particle_inventory(
                    solver.species[solver.specieName.index("wood")].S.to_numpy()[:, :, 0],
                    centers, args.diameter, args.width, args.height, args.dx, solver_mask,
                )
            if not np.isfinite(initial_wood).all() or np.any(initial_wood <= 0.0):
                raise ValueError("fresh Park6 baseline inventory is invalid")
            create_new_run(manifest_path, output)
            write_run_config_provenance(output, config, manifest_path, manifest, reactions)
            geometry = ({
                "arrangement":"uniform-rev-rectangle","geometry_mode":"homogeneous-rev","particle_count":0,"centers_m":[],"width_m":args.width,"height_m":args.height,"dx_m":args.dx,"dt_m":args.dx,"dt_s":args.dt,"bed_x_m":list(args.bed_x),"bed_y_m":list(args.rev_y),"porosity":args.rev_void_fraction,"bulk_rhos_kg_m3":args.rev_bulk_rhos,"specific_surface_m2_m3_bed":args.rev_sav,"darcy_m2_inv":args.darcy,"reference_packing_centers_used_for_initialization":False
            } if getattr(args,"rev_equivalent",None) else {
                "arrangement":"saved-rsa","geometry_mode":"tube-wall","particle_count":len(centers),"centers_m":[list(point) for point in centers],"diameter_m":args.diameter,"width_m":args.width,"height_m":args.height,"dx_m":args.dx,"dt_m":args.dx,"dt_s":args.dt,"bed_x_m":list(args.bed_x),"packing":packing.get("packing",{}),"packing_source":str(packing_path)
            })
            (output / "geometry.json").write_text(
                json.dumps(geometry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            start_step = int(solver.tLattice)
            if start_step != 0:
                raise ValueError(f"fresh Park6 solver expected step 0, got {start_step}")
            row, _ = _history_row(
                solver, args, solid_fraction, solver_mask, centers, initial_wood, threshold,
                float(args.furnace_ramp_start_K),
            )
            _write_checkpoint(solver, output, initial_wood)
            if getattr(args,"rev_equivalent",None):
                side=output/"checkpoints"/f"step_{start_step:07d}_particles.npz"
                temp=side.with_suffix(side.suffix+".tmp.npz");np.savez_compressed(temp,per_particle_initial_wood=np.asarray(initial_wood,dtype=np.float64));os.replace(temp,side)
                (output/"rev_bootstrap_flow.json").write_text(json.dumps(__import__("park6_homogeneous_rev").rev_flow_diagnostics(solver,args,solver_mask),indent=2)+"\n",encoding="utf-8")
            rows = [row]
            _write_history(output / "history.json", rows)
        rows = _advance_segment(
            args, output, manifest, solver, solid_fraction, solver_mask,
            centers, initial_wood, threshold, rows, start_step,
        )
        return 0
    finally:
        ti.reset()
if __name__ == "__main__":
    raise SystemExit(main())
