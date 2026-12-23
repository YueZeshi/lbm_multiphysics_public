"""Role:
    Drive safe segmented continuation of packed-bed reaction runs.
Callers:
    Operator after a short solver process reaches its paired-checkpoint segment target.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import continue_packed_bed_guarded as guarded

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "experiments" / "run_2d_packed_disk_bed_park6.py"
REV_RUNNER = ROOT / "scripts" / "experiments" / "run_2d_park6_homogeneous_rev.py"
ENV = guarded.ENV


def _read_park6_context(run: Path, manifest_path: Path, initialize_fresh: bool = False):
    from packed_bed_park6 import load_park6_manifest, validate_park6_resume, sha256

    config_path = run / "run_config.json"
    if not config_path.is_file() and not initialize_fresh:
        raise FileNotFoundError(f"Park6 run config not found: {config_path}")
    manifest, reactions = load_park6_manifest(manifest_path)
    if not config_path.is_file() and initialize_fresh:
        return {"run_config_schema":"uninitialized-park6-run","reaction_network_source":manifest["chemistry"]["network_source"],
                "reaction_model":"park6_table10_published","reaction_table":reactions,"park6_manifest":str(manifest_path),
                "out_dir":str(run),"source_case_sha256":sha256(Path(manifest["_resolved_source_case"])),
                "source_packing_sha256":sha256(Path(manifest["_resolved_source_packing"]))},manifest,float(manifest["domain"]["dt_s"])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("reaction_network_source")!=manifest["chemistry"]["network_source"]:
        raise ValueError("run_config Park6 network identity differs from current manifest")
    if config.get("reaction_model")!="park6_table10_published":
        raise ValueError("guarded Park6 continuation refuses a non-Park6 run directory")
    if config.get("reaction_table") != reactions:
        raise ValueError("run_config reaction table differs from requested Park6 manifest")
    if Path(config.get("park6_manifest", "")).resolve() != manifest_path:
        raise ValueError("run_config manifest provenance differs from requested Park6 manifest")
    if Path(config.get("out_dir", "")).resolve() != run:
        raise ValueError("run_config out_dir does not match --run")
    if config.get("source_case_sha256")!=sha256(Path(manifest["_resolved_source_case"])):
        raise ValueError("run_config source-case hash differs from current Park6 manifest inputs")
    if config.get("source_packing_sha256")!=sha256(Path(manifest["_resolved_source_packing"])):
        raise ValueError("run_config source-packing hash differs from current Park6 manifest inputs")
    if manifest.get("rev_equivalent") and config.get("rev_closure")!=manifest["rev_equivalent"]:
        raise ValueError("REV run_config closure differs from manifest REV contract")
    if manifest.get("rev_equivalent") and config.get("geometry_mode")!="homogeneous-rev":
        raise ValueError("REV manifest requires homogeneous-rev geometry mode")
    if not manifest.get("rev_equivalent") and config.get("source_packing_geometry_sha256") != __import__("hashlib").sha256(
            json.dumps(json.loads(Path(manifest["_resolved_source_packing"]).read_text(encoding="utf-8"))["centers_m"],separators=(",",":")).encode("utf-8")).hexdigest():
        raise ValueError("run_config packed geometry hash differs from manifest source centers")
    validate_park6_resume(config,manifest_path,run)
    return config,manifest,float(config["dt_s"])


def _paired_checkpoints(run: Path) -> list[tuple[int, Path]]:
    checkpoints = run / "checkpoints"
    pairs = []
    for field in checkpoints.glob("step_*.npz"):
        if field.stem.endswith("_particles") or not field.stem.split("_")[-1].isdigit():
            continue
        step = int(field.stem.split("_")[-1])
        inventory = checkpoints / f"{field.stem}_particles.npz"
        if inventory.is_file():
            pairs.append((step, field))
    if not pairs:
        raise FileNotFoundError("no paired Park6 solver/particle checkpoints")
    return pairs


def _preflight_thermal():
    from LBM.run.thermal_guard import read_reading, thermal_verdict
    reading=read_reading()
    code,reasons,_suggestions=thermal_verdict(reading)
    if code==2:raise RuntimeError(f"Park6 thermal preflight BLOCK: {reasons}")
    if code==1:print(json.dumps({"warning":"thermal preflight WARN; sensors unavailable are not proven cool","reasons":reasons},ensure_ascii=False),flush=True)
    return reading.summary()


def _production_preflight(run:Path,manifest_path:Path,target_time_s:float,segment_seconds:float):
    from packed_bed_park6 import load_park6_manifest,run_config as canonical_run_config,sha256
    import hashlib,math
    run=Path(run).resolve();manifest_path=Path(manifest_path).resolve()
    if not math.isfinite(float(segment_seconds)) or float(segment_seconds)<=0:
        raise ValueError("Park6 segment_seconds must be positive finite")
    manifest,reactions=load_park6_manifest(manifest_path)
    run_config_path=run/"run_config.json"
    run_config=json.loads(run_config_path.read_text(encoding="utf-8"))
    canonical=canonical_run_config(manifest_path,run)
    if run_config!=canonical:
        differing=sorted(k for k in set(run_config)|set(canonical) if run_config.get(k)!=canonical.get(k))
        raise ValueError(f"Park6 production run_config differs from canonical contract at {differing}")
    manifest_hash=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if run_config.get("park6_manifest_sha256")!=manifest_hash:
        raise ValueError("Park6 preflight manifest hash differs from production run_config")
    source_case=Path(manifest["_resolved_source_case"]);source_packing=Path(manifest["_resolved_source_packing"])
    if run_config.get("source_case_sha256")!=sha256(source_case) or run_config.get("source_packing_sha256")!=sha256(source_packing):
        raise ValueError("Park6 production source case/packing provenance hash mismatch")
    if run_config.get("reaction_model")!="park6_table10_published":
        raise ValueError("Park6 production reaction_model provenance is not Table 10")
    if run_config.get("reaction_table")!=reactions or run_config.get("dt_s")!=float(manifest["domain"]["dt_s"]):
        raise ValueError("Park6 production reaction table or timestep differs from manifest")
    packing=json.loads(source_packing.read_text(encoding="utf-8")); expected_centers=packing["centers_m"]
    rev=manifest.get("rev_equivalent")
    geometry_path=run/"geometry.json"
    if geometry_path.is_file():
        geometry=json.loads(geometry_path.read_text(encoding="utf-8"))
        if rev:
            if geometry.get("geometry_mode")!="homogeneous-rev" or geometry.get("centers_m")!=[] or geometry.get("reference_packing_centers_used_for_initialization") is not False:
                raise ValueError("REV run geometry must be uniform and contain no particle centers")
            if geometry.get("solid_fraction")!=manifest["rev_equivalent"]["bed_solid_volume_fraction_initial"] or geometry.get("porosity")!=manifest["rev_equivalent"]["bed_void_fraction_initial"]:
                raise ValueError("REV geometry properties differ from frozen manifest closure")
            center_count=0
        else:
            if geometry.get("centers_m")!=expected_centers:raise ValueError("Park6 production geometry differs from declared source packing centers")
            center_count=len(geometry["centers_m"])
    else:
        center_count=0 if rev else len(expected_centers)
    history_path=run/"history.json"
    checkpoint_dir=run/"checkpoints"
    checkpoints=[]
    if checkpoint_dir.is_dir():checkpoints=_paired_checkpoints(run)
    if history_path.is_file() and checkpoints:
        checkpoint_step,_=max(checkpoints,key=lambda pair:pair[0]);history=json.loads(history_path.read_text(encoding="utf-8"))
        # A failed atomic history replacement can leave the valid history tail
        # behind a newly written paired checkpoint. The runner's resume path
        # reconstructs exactly one row from that state before any advancement.
        if not history or int(history[-1]["step"])>checkpoint_step or not bool(history[-1].get("finite",False)):
            raise ValueError("Park6 production history must be finite and not extend beyond latest paired checkpoint")
        rows=[row for row in history if int(row["step"])<=checkpoint_step]
        if not rows:raise ValueError("Park6 production has no history rows at or before latest paired checkpoint")
        row=rows[-1]
        if bool(row.get("species_done",False)) and not manifest.get("rev_equivalent"):
            raise ValueError("Park6 production already reports species_done=true; no advance is required")
        latest_time=float(checkpoint_step*float(manifest["domain"]["dt_s"]));dt=float(manifest["domain"]["dt_s"])
        if abs(float(row["time_s"])-latest_time)>2.*dt:
            row={**row,"time_s":latest_time}
        if abs(latest_time-float(target_time_s))>2.*dt and abs(float(target_time_s)-1500.)>2.*dt:
            raise ValueError(f"latest Park6 checkpoint time {latest_time} does not match requested resume time {target_time_s}")
    else:
        checkpoint_step=None;latest_time=None;row={"species_done":False,"species_max":None}
    return {"run":str(run),"run_config_hash":hashlib.sha256(run_config_path.read_bytes()).hexdigest(),
        "manifest_path":str(manifest_path),"manifest_sha256":manifest_hash,"geometry_centers":center_count,
        "paired_step":checkpoint_step,"time_s":latest_time,"species_max":row["species_max"],
        "species_done":bool(row["species_done"]),"output_state":"initialized_without_fields" if checkpoint_step is None else "resumable"}


def _launch_segment(run: Path, manifest: Path, step: int, target: int,
                    duration: float, stop_seconds: float, poll_seconds: float,
                    arch: str) -> tuple[int, dict]:
    log_dir, controls = run / "segment_logs", run / "segment_control"
    log_dir.mkdir(parents=True, exist_ok=True)
    controls.mkdir(parents=True, exist_ok=True)
    stop_file = controls / f"park6_stop_{step:09d}_{target:09d}"
    if stop_file.exists():
        raise FileExistsError(f"stale Park6 stop marker exists: {stop_file}")
    log_path = log_dir / f"park6_from_{step:09d}_to_{target:09d}.log"
    thermal_start=_preflight_thermal() if arch=="cuda" else "non-GPU canary; no thermal guard action"
    rev=bool(json.loads(manifest.read_text(encoding="utf-8")).get("rev_equivalent"))
    runner=REV_RUNNER if rev else RUNNER
    command = [sys.executable, str(runner), "--park6-manifest", str(manifest), "--arch", arch, "--steps", str(target-step),
               "--max-segment-seconds", str(duration), "--diag-every", str(target-step),
               "--finite-check-every", "1000", "--species-probe-every", "1000",
                "--checkpoint-every", "1000000000",
               "--out", str(run), "--resume", "--disable-auto-visualization", "--stop-file", str(stop_file)]
    start = guarded.time.monotonic()
    with log_path.open("w", encoding="utf-8") as stream:
        proc = guarded.subprocess.Popen(command,cwd=ROOT,env=ENV,stdout=stream,
                                stderr=subprocess.STDOUT, text=True)
        stop_reason = None
        last_watch = None
        while proc.poll() is None:
            guarded.time.sleep(min(poll_seconds,20.0))
            try:
                watch=guarded.gpu_snapshot();last_watch=watch
            except Exception as exc:
                stop_reason=f"GPU state unreadable during segment: {exc}"
                stop_file.touch();break
            if watch["recovery_action"] not in ("None","N/A"):
                stop_reason=f"GPU recovery requested during segment: {watch}"
                stop_file.touch();break
            if watch["temperature_c"]>=83:
                stop_reason=f"GPU thermal BLOCK at {watch['temperature_c']}C (>=83C): {watch}"
                stop_file.touch();break
            if watch["temperature_c"]>=75:
                stop_reason=f"GPU thermal WARN at {watch['temperature_c']}C; stop at safe checkpoint: {watch}"
                stop_file.touch();break
            if guarded.time.monotonic()-start>=stop_seconds:
                stop_reason=f"operator time slice ended: {watch}"
                stop_file.touch();break
        try:
            return_code=proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:return_code=proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill();return_code=proc.wait()
    return return_code, {"log": str(log_path), "stop_reason": stop_reason}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--park6-manifest", type=Path, required=True)
    parser.add_argument("--until-time-s", type=float, required=True)
    parser.add_argument("--segment-seconds", type=float, default=2.5)
    parser.add_argument("--max-segment-steps", type=int, default=50_000)
    parser.add_argument("--initial-step", type=int, default=None)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--arch", choices=("cpu", "cuda", "gpu", "vulkan"), default="cuda")
    parser.add_argument("--stop-after-seconds", type=float, default=540.0,
                        help="per-child wall cap before the runtime watchdog requests a safe checkpoint")
    parser.add_argument("--max-wall-slice-seconds", type=float, default=600.0,
                        help="total wall cap for this invocation; resume later to continue")
    parser.add_argument("--initialize-fresh", action="store_true",
                        help="initialize an empty or provenance-only output through an R92 monitored CUDA bootstrap")
    parser.add_argument("--verify-resume", action="store_true",
                        help="after bootstrap, require at least one real guarded continuation segment")
    parser.add_argument("--manifest-only",action="store_true",help="audit production identity and BC contract without advancing solver fields")
    parser.add_argument("--canary-allow-temperature-override",action="store_true",help="explicit isolated high-temperature canary mode; production never uses it")
    parser.add_argument("--canary-preserve-source-ramp",action="store_true",help="isolated canary preserves exact source initial/inlet/wall temperatures and ramp")
    args = parser.parse_args()
    if args.until_time_s<=0 or args.segment_seconds<=0 or args.stop_after_seconds<=0 or args.max_wall_slice_seconds<=0:
        parser.error("target time, segment/stop/wall slices must be positive")
    run = args.run.resolve()
    manifest_path = args.park6_manifest.resolve()

    if args.manifest_only:
        audit = _production_preflight(run, manifest_path, args.until_time_s, args.segment_seconds)
        config, _, dt = _read_park6_context(run, manifest_path)
        full = json.loads(manifest_path.read_text(encoding="utf-8"))
        result = {
            "state": "manifest_only_contract_pass", "reaction_model": config["reaction_model"],
            "reaction_count": len(config["reaction_table"]), "dt_s": dt,
            "domain_cells": [round(full["domain"]["width_m"] / full["domain"]["dx_m"]),
                             round(full["domain"]["height_m"] / full["domain"]["dx_m"])],
            "output_directory": str(run), "thermal_ramp": full["thermal"]["furnace_ramp"],
            "initial_temperature_K": full["thermal"]["initial_temperature_K"],
            "inlet_temperature_K": full["thermal"]["inlet_temperature_K"],
            "wall_temperature_K": full["thermal"]["wall_temperature_K"],
            "geometry_source": full["source_case"], "packing_source": full["source_packing"],
            "resume_audit": audit, "no_solver_fields_advanced": True,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0

    started_wall = guarded.time.monotonic()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dt = float(manifest["domain"]["dt_s"])
    fresh_preflight = None
    fresh_thermal = None
    bootstrap_idle = None
    bootstrap_log = None
    if args.initialize_fresh:
        manifest_full=json.loads(manifest_path.read_text(encoding="utf-8"))
        from packed_bed_park6 import load_park6_manifest as _load_manifest
        resolved,_=_load_manifest(manifest_path)
        canary_temperature_exception=bool(args.canary_allow_temperature_override or args.canary_preserve_source_ramp)
        source_manifest=json.loads(Path(resolved["_resolved_source_case"]).read_text(encoding="utf-8"))
        same_ramp=all(manifest_full["thermal"]["furnace_ramp"].get(k)==source_manifest["thermal"]["furnace_ramp"].get(k)
                      for k in ("start_K","end_K","rate_K_min","duration_to_end_s"))
        same_initial=all(manifest_full["thermal"][k]==source_manifest["thermal"][k] for k in ("initial_temperature_K","inlet_temperature_K","wall_temperature_K"))
        if not same_initial and not canary_temperature_exception:
            raise ValueError("production bootstrap refuses changed initial/inlet/wall temperature")
        if args.canary_preserve_source_ramp and not same_ramp:
            raise ValueError("source-ramp canary must preserve the original ramp exactly")
        manifest = manifest_full
        dt=float(manifest["domain"]["dt_s"])
        declared = Path(manifest["reporting"]["output_directory"])
        declared = declared if declared.is_absolute() else (ROOT / declared)
        if declared.resolve() != run:
            raise ValueError(f"fresh Park6 --run must match manifest output_directory: {declared.resolve()}")
        config_path = run / "run_config.json"
        if run.exists() and any(run.iterdir()):
            allowed={"run_config.json","provenance","bootstrap_logs","segment_control"}
            if manifest.get("rev_equivalent"):
                allowed=allowed|{"segment_logs"}
            extras={item.name for item in run.iterdir()}-allowed
            if extras or (not config_path.is_file() and not manifest.get("rev_equivalent")):
                raise FileExistsError(f"fresh Park6 output has unexpected contents: {sorted(extras)}")
            if config_path.is_file():_read_park6_context(run,manifest_path)
        else:
            run.mkdir(parents=True, exist_ok=True)
        if args.arch!="cuda" and not canary_temperature_exception:
            raise ValueError("guarded production fresh initialization requires --arch cuda; CPU is isolated canary only")
        if (args.canary_allow_temperature_override or args.canary_preserve_source_ramp) and not manifest_path.name.startswith("park6_gpu_canary_manifest"):
            raise ValueError("canary exception requires an explicitly named temporary canary manifest")
        if args.canary_allow_temperature_override or args.canary_preserve_source_ramp:
            bootstrap_idle=guarded.gpu_snapshot()
            if bootstrap_idle["recovery_action"] not in ("None","N/A"):
                raise RuntimeError(f"GPU recovery required before isolated canary bootstrap: {bootstrap_idle}")
        else:
            bootstrap_idle = guarded.wait_idle_gpu(args.poll_seconds)
        nx = round(manifest["domain"]["width_m"] / manifest["domain"]["dx_m"])
        ny = round(manifest["domain"]["height_m"] / manifest["domain"]["dx_m"])
        fresh_preflight = guarded.preflight(nx, ny)
        fresh_thermal = _preflight_thermal()
        if bootstrap_idle.get("recovery_action") not in ("None", "N/A"):
            raise RuntimeError(f"GPU recovery required before Park6 bootstrap: {bootstrap_idle}")
        logs = run / "bootstrap_logs"
        controls = run / "segment_control"
        logs.mkdir(parents=True, exist_ok=True)
        controls.mkdir(parents=True, exist_ok=True)
        stop_file = controls / "park6_bootstrap_stop"
        if stop_file.exists():
            raise FileExistsError(f"stale Park6 bootstrap stop marker: {stop_file}")
        bootstrap_runner=REV_RUNNER if manifest.get("rev_equivalent") else RUNNER
        bootstrap = [sys.executable, str(bootstrap_runner), "--park6-manifest", str(manifest_path),
                     "--out", str(run), "--arch", "cuda", "--steps", "1",
                     "--max-segment-seconds", str(dt), "--diag-every", "1",
                     "--finite-check-every", "1", "--species-probe-every", "1",
                     "--checkpoint-every", "1", "--disable-auto-visualization",
                     "--stop-file", str(stop_file)]
        bootstrap_log = logs / "park6_bootstrap_000000000_to_000000001.log"
        boot_start = guarded.time.monotonic()
        with bootstrap_log.open("w", encoding="utf-8") as stream:
            proc = guarded.subprocess.Popen(bootstrap, cwd=ROOT, env=ENV,
                stdout=stream, stderr=guarded.subprocess.STDOUT, text=True)
            while proc.poll() is None:
                guarded.time.sleep(min(args.poll_seconds, 5.0))
                snap = guarded.gpu_snapshot()
                if snap["recovery_action"] not in ("None", "N/A"):
                    stop_file.touch()
                    raise RuntimeError(f"GPU recovery requested during one-step bootstrap: {snap}")
                if snap["temperature_c"] >= 75:
                    stop_file.touch()
                    raise RuntimeError(f"GPU thermal WARN during bootstrap; stop marker requested: {snap}")
                if guarded.time.monotonic() - boot_start >= args.stop_after_seconds:
                    stop_file.touch()
                    raise TimeoutError("Park6 one-step bootstrap exceeded its child wall cap")
            code = proc.wait(timeout=90)
        if code:
            raise subprocess.CalledProcessError(code, bootstrap)
        _read_park6_context(run,manifest_path)
        (run/"provenance"/"bootstrap_r92.json").write_text(json.dumps({
            "gpu_idle":bootstrap_idle,"preflight":fresh_preflight,"thermal":fresh_thermal,
            "bootstrap_runtime_gpu":guarded.gpu_snapshot(),"bootstrap_log":str(bootstrap_log)},ensure_ascii=False,indent=2)+"\n",
            encoding="utf-8",newline="\n")

    config, manifest, dt = _read_park6_context(run, manifest_path)
    latest, _ = max(_paired_checkpoints(run), key=lambda pair: pair[0])
    if args.initial_step is not None and args.initial_step != latest:
        raise ValueError(f"latest Park6 checkpoint moved: expected {args.initial_step}, got {latest}")
    history_path = run / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    history = [row for row in history if int(row["step"]) <= latest]
    if not history:
        raise ValueError("Park6 history has no rows at or before latest paired checkpoint")
    # Permit only a checkpoint-ahead/history-behind state: the runner rebuilds
    # the exact diagnostic row from that pair before taking another step.
    if int(history[-1]["step"]) > latest or not bool(history[-1].get("finite", False)):
        raise ValueError("Park6 history tail is invalid or lies beyond latest paired checkpoint")
    history_lags_pair = int(history[-1]["step"]) < latest
    target = round(args.until_time_s / dt)
    if args.initialize_fresh and args.verify_resume:
        starter_step = int(history[-1]["step"])
        target = max(target, starter_step + max(2, args.max_segment_steps))
        if latest <= starter_step:
            resume_pending = {"state": "resume_pending", "run_dir": str(run),
                              "bootstrap_step": starter_step, "step": latest,
                              "time_s": latest * dt, "segments_completed": 0,
                              "bootstrap_gpu_idle": bootstrap_idle,
                              "bootstrap_preflight": fresh_preflight,
                              "bootstrap_thermal_preflight": fresh_thermal,
                              "bootstrap_log": str(bootstrap_log) if bootstrap_log else None}
            guarded.write_status(run / "orchestrator_status.json", resume_pending)
    if history[-1].get("species_done", False) and int(history[-1]["step"])==latest:
        status = {"state": "species_completion_reached", "run_dir": str(run),
                  "step": latest, "time_s": latest * dt, "already_complete": True}
        guarded.write_status(run / "orchestrator_status.json", status)
        print(json.dumps(status, ensure_ascii=False), flush=True)
        return 0
    history_lags_pair = int(history[-1]["step"]) < latest
    if latest >= target:
        raise ValueError(f"target time {target*dt:g}s is not ahead of latest checkpoint {latest*dt:g}s")

    _, manifest, dt = _read_park6_context(run, manifest_path)
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    domain = config.get("domain") or manifest["domain"]
    preflight_args = (round(float(domain["width_m"]) / float(domain["dx_m"])),
                      round(float(domain["height_m"]) / float(domain["dx_m"])))
    child_cap = min(args.max_segment_steps, max(1, round(args.segment_seconds / dt)))
    deadline = started_wall + args.max_wall_slice_seconds
    status_path = run / "orchestrator_status.json"
    status = {"state": "running", "run_dir": str(run), "start_step": latest,
        "target_step": target, "start_time_s": latest * dt, "target_time_s": target * dt,
        "segments_completed": 0, "segment_seconds": args.segment_seconds,
        "max_segment_steps": child_cap, "manifest_path": str(manifest_path),
        "manifest_sha256": config.get("park6_manifest_sha256"),
        "run_config_sha256": __import__("hashlib").sha256((run / "run_config.json").read_bytes()).hexdigest(),
        "bootstrap_gpu_idle": bootstrap_idle,
        "bootstrap_preflight": fresh_preflight,
        "bootstrap_thermal_preflight": fresh_thermal,
        "bootstrap_log": str(bootstrap_log) if bootstrap_log else None}
    guarded.write_status(status_path, status)
    last_preflight = None
    last_thermal = None
    completed_segments = 0
    while latest < target and guarded.time.monotonic() < deadline:
        if args.arch == "cuda":
            wait_idle = guarded.wait_idle_gpu(args.poll_seconds)
            preflight = guarded.preflight(*preflight_args)
            thermal = _preflight_thermal()
            if wait_idle.get("recovery_action") not in ("None", "N/A"):
                raise RuntimeError(f"GPU recovery required: {wait_idle}")
            last_preflight = preflight
            last_thermal = thermal
            status.update({"current_gpu_idle": wait_idle, "last_preflight": preflight,
                           "last_thermal_preflight": thermal})
            guarded.write_status(status_path, status)
            print(json.dumps({"gpu_idle": wait_idle, "preflight": preflight, "thermal": thermal},
                             ensure_ascii=False), flush=True)
        else:
            raise ValueError("full Park6 production continuation requires CUDA; CPU is isolated canary only")
        latest_before = latest
        child_target = min(target, latest + child_cap)
        remaining = deadline - guarded.time.monotonic()
        if remaining <= 0:
            break
        return_code, outcome = _launch_segment(run, manifest_path, latest, child_target,
            args.segment_seconds, min(args.stop_after_seconds, remaining), args.poll_seconds, "cuda")
        latest, _ = max(_paired_checkpoints(run), key=lambda pair: pair[0])
        history = [row for row in json.loads(history_path.read_text(encoding="utf-8"))
                   if int(row["step"]) <= latest]
        if latest <= latest_before or not history or int(history[-1]["step"]) > latest or not bool(history[-1].get("finite", False)):
            if return_code in (0,-15):
                raise RuntimeError(f"Park6 child did not checkpoint/history an advanced step before termination: {outcome['log']}")
            raise RuntimeError(f"Park6 child failed before an advanced paired checkpoint (exit={return_code}); inspect {outcome['log']}")
        if int(history[-1]["step"]) != latest:
            raise RuntimeError(f"Park6 child advanced checkpoint without matching history row: {outcome['log']}")
        # The failed child may have persisted the starting checkpoint but not
        # its history. Its resumed writer inserts that reconstructed start row;
        # the post-segment tail is expected to match the new checkpoint.
        completed_segments += 1
        row = history[-1]
        status.update({"state": "running", "step": latest, "time_s": row["time_s"],
            "segments_completed": completed_segments, "last_log": outcome["log"],
            "last_gpu": guarded.gpu_snapshot(), "last_preflight": last_preflight,
            "last_thermal_preflight": last_thermal, "final_species_max": row["species_max"],
            "species_done": bool(row.get("species_done", False))})
        if row.get("species_done", False):
            status["state"] = "species_completion_reached"
            guarded.write_status(status_path, status)
            print(json.dumps(status, ensure_ascii=False), flush=True)
            return 0
        if return_code not in (0, -15) and not outcome["stop_reason"]:
            raise RuntimeError(f"Park6 child failed (exit={return_code}); see {outcome['log']}")
        if outcome["stop_reason"]:
            status.update({"state": "stopped_guard", "reason": outcome["stop_reason"]})
            guarded.write_status(status_path, status)
            print(json.dumps(status, ensure_ascii=False), flush=True)
            return 0
        guarded.write_status(status_path, status)
    current_status = json.loads(status_path.read_text(encoding="utf-8"))
    current_status.update({"state": "stopped_wall_slice" if latest < target else "target_reached",
        "step": latest, "time_s": latest * dt, "segments_completed": completed_segments,
        "last_preflight": last_preflight, "last_thermal_preflight": last_thermal})
    guarded.write_status(status_path, current_status)
    print(json.dumps(current_status, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
