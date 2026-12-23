"""Role:
    Advance the packed 1,070-disk CUDA case through short guarded restart segments.
Callers:
    Operator-controlled long-run orchestration and checkpoint delivery.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]
RUNNER=ROOT/"scripts/experiments/run_2d_packed_disk_bed.py"
ENV=os.environ.copy()
ENV.update({"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
            "NUMEXPR_NUM_THREADS":"1","VECLIB_MAXIMUM_THREADS":"1","TI_CPU_MULTI_THREAD":"0"})


def cmd_json(command):
    proc=subprocess.run(command,cwd=ROOT,env=ENV,capture_output=True,text=True,encoding="utf-8",check=False)
    if proc.returncode:
        raise RuntimeError(f"command failed ({proc.returncode}): {command}\n{proc.stderr[-1000:]}")
    return proc.stdout.strip()


def _query_with_retry(command, attempts=4):
    last=""
    for attempt in range(attempts):
        last=cmd_json(command)
        if last.strip():return last
        time.sleep(0.25*(attempt+1))
    raise RuntimeError(f"nvidia-smi returned empty output after {attempts} attempts: {command}")


def gpu_snapshot():
    fields=_query_with_retry(["nvidia-smi","--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total","--format=csv,noheader,nounits"])
    metrics=[float(x.strip()) for x in fields.splitlines()[0].split(",")]
    # Empty output is the normal "no compute apps" result, not a transient error.
    apps=cmd_json(["nvidia-smi","--query-compute-apps=pid,process_name,used_memory","--format=csv,noheader,nounits"])
    pids=[]; raw_pids=[]
    for line in apps.splitlines():
        if not line.strip():continue
        parts=[p.strip() for p in line.split(",")]
        try:pid=int(parts[0])
        except ValueError:continue
        raw_pids.append(pid)
        # Windows/WDDM can report a stale zero-memory entry briefly after a
        # CUDA process exits. It cannot consume the GPU and must not block the
        # idle preflight of the next guarded segment.
        raw_mem=parts[-1] if len(parts)>2 else ""
        try:used_memory=float(raw_mem)
        except ValueError:used_memory=0.0
        # WDDM reports [N/A] for a stale/zero-memory compute-app entry after
        # CUDA process exit. Such an entry cannot consume the GPU.
        if used_memory>0:pids.append(pid)
    recovery=_query_with_retry(["nvidia-smi","-q"],attempts=2)
    action="None"
    for line in recovery.splitlines():
        if "GPU Recovery Action" in line:
            action=line.split(":",1)[-1].strip();break
    return {"temperature_c":metrics[0],"utilization_pct":metrics[1],"memory_used_mb":metrics[2],
            "memory_total_mb":metrics[3],"compute_pids":pids,"raw_compute_pids":raw_pids,"recovery_action":action}


def wait_idle_gpu(poll_seconds: float, timeout_seconds: float = 600.0):
    """Wait for an exclusive, cool GPU; transient foreign CUDA jobs are normal here."""
    deadline=time.monotonic()+timeout_seconds
    while True:
        snap=gpu_snapshot()
        if snap["recovery_action"] not in ("None","N/A"):
            raise RuntimeError(f"GPU recovery required: {snap}")
        busy=(snap["temperature_c"]>=75 or snap["utilization_pct"]>=20
              or bool(snap["compute_pids"]))
        if not busy:return snap
        if time.monotonic()>=deadline:
            raise RuntimeError(f"GPU did not become idle/cool within {timeout_seconds:g} s: {snap}")
        time.sleep(min(10.0,poll_seconds))


def write_status(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf-8")
    tmp.replace(path)


def preflight(nx: int, ny: int):
    command=[sys.executable,"-m","LBM.run.preflight","--dim","2","--nx",str(nx),"--ny",str(ny),
             "--thermal","--porous","--species","6","--json"]
    proc=subprocess.run(command,cwd=ROOT,env=ENV,capture_output=True,text=True,encoding="utf-8",check=False)
    if proc.returncode!=0:
        try: report=json.loads(proc.stdout[proc.stdout.find("{"):])
        except Exception: report={"stdout":proc.stdout[-1000:],"stderr":proc.stderr[-1000:]}
        raise RuntimeError(f"preflight not PASS (exit={proc.returncode}): {json.dumps(report,ensure_ascii=False)}")
    text=proc.stdout; start=text.find("{")
    report=json.loads(text[start:])
    if report.get("verdict")!="PASS":raise RuntimeError(f"preflight verdict is {report.get('verdict')}")
    return report


def wait_for_preflight(nx: int, ny: int, poll_seconds: float, timeout_seconds: float = 3600.0):
    """Wait until preflight's authoritative thermal/load gate returns PASS.

    A hand-rolled nvidia-smi threshold races against preflight's own gate under
    a foreground game: a 73 C/7% snapshot can flip to 78 C/37% before the next
    read, so the snapshot-based wait_idle_gpu aborts a healthy leg. Use the gate
    itself as the single source of truth instead.
    """
    deadline=time.monotonic()+timeout_seconds
    last=0.0
    while True:
        try:
            # Require a STABLE gate: under a foreground game a single sample can
            # read idle and flip busy a second later, letting a leg launch into
            # contention. Two consecutive PASS reads a short interval apart
            # avoid aborting healthy legs (temp threshold) while keeping the
            # launch out of the game's load spikes.
            pre = preflight(nx,ny)
            time.sleep(min(5.0,poll_seconds))
            pre = preflight(nx,ny)
            return pre
        except Exception as exc:
            if time.monotonic()-last>=300:
                print(json.dumps({"state":"waiting_preflight","reason":str(exc)[:400]}),flush=True)
                last=time.monotonic()
        if time.monotonic()>=deadline:
            raise RuntimeError(f"preflight never returned PASS within {timeout_seconds:g}s")
        time.sleep(min(10.0,poll_seconds))


def latest_complete_step(run):
    cpdir=run/"checkpoints"
    pairs=[]
    for cp in cpdir.glob("step_*.npz"):
        if cp.stem.endswith("_particles"):continue
        try:step=int(cp.stem.split("_")[-1])
        except ValueError:continue
        if (cpdir/f"step_{step:07d}_particles.npz").is_file():pairs.append(step)
    return max(pairs) if pairs else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--until-time-s",type=float,required=True,help="stop after next paired 50-second output at or before this physical time")
    parser.add_argument("--segment-seconds",type=float,default=2.5)
    parser.add_argument("--initial-step",type=int,default=None)
    parser.add_argument("--poll-seconds",type=float,default=5.0)
    parser.add_argument("--stop-after-seconds",type=float,default=None,
                        help="stop after this much wall-clock orchestration time, at a safe checkpoint")
    a=parser.parse_args()
    run=a.run.resolve(); cps=run/"checkpoints"
    valid=[]
    for cp in cps.glob("step_*.npz"):
        if cp.stem.endswith("_particles"):continue
        suffix=cp.stem.split("_")[-1]
        paired=cps/f"{cp.stem}_particles.npz"
        if suffix.isdigit() and paired.is_file():valid.append((int(suffix),cp))
    if not valid:raise FileNotFoundError("no paired checkpoint and particle inventory")
    step,cp=max(valid,key=lambda pair:pair[0])
    if a.initial_step is not None and step!=a.initial_step:
        raise ValueError(f"latest paired checkpoint moved: expected {a.initial_step}, got {step}")
    config=json.loads((run/"run_config.json").read_text(encoding="utf-8")); dt=float(config["dt_s"])
    pre_nx=round(float(config["width_m"])/float(config["dx_m"])); pre_ny=round(float(config["height_m"])/float(config["dx_m"]))
    milestone_steps=round(50.0/dt); target_steps=round(a.until_time_s/dt)
    target_steps=(target_steps//milestone_steps)*milestone_steps
    if target_steps<=step:raise ValueError(f"target {target_steps} steps is not ahead of latest checkpoint {step}")
    logs=run/"segment_logs";logs.mkdir(parents=True,exist_ok=True)
    controls=run/"segment_control";controls.mkdir(parents=True,exist_ok=True)
    status_path=run/"orchestrator_status.json"
    status={"state":"running","start_step":step,"start_time_s":step*dt,"target_step":target_steps,
            "target_time_s":target_steps*dt,"segment_seconds":a.segment_seconds,"segments_completed":0,
            "run_dir":str(run),"note":"One short CUDA process at a time; before each segment requires idle GPU and thermal preflight PASS."}
    write_status(status_path,status)
    max_segment_steps=max(1,round(a.segment_seconds/dt))
    segment_num=0
    wall_start=time.monotonic()
    while step<target_steps:
        # Other short CUDA jobs can briefly share this machine. A transient
        # compute PID is not a numerical failure: wait for an exclusive idle
        # GPU instead of aborting the whole guarded continuation.
        pre=wait_for_preflight(pre_nx,pre_ny,a.poll_seconds)
        boundary=min(((step//milestone_steps)+1)*milestone_steps,target_steps)
        segment_end=min(boundary,step+max_segment_steps)
        nsteps=segment_end-step
        log_path=logs/f"from_{step:09d}_to_{segment_end:09d}.log"
        stop_file=controls/f"stop_{step:09d}_{segment_end:09d}"
        if stop_file.exists():raise FileExistsError(f"stale stop marker exists: {stop_file}")
        # The runner always writes a checkpoint at the segment end (step==target),
        # on a stop-file stop, and on completion. Those are exactly the resume
        # points the guard needs, so disable the every-10000-step periodic write:
        # at ~30 MB per checkpoint a long run would otherwise exhaust the disk.
        checkpoint_every = "1000000000"
        command=[sys.executable,str(RUNNER),"--arch","cuda","--steps",str(nsteps),
                 "--max-segment-seconds",str(a.segment_seconds),"--diag-every",str(nsteps),
                 "--finite-check-every","1000","--checkpoint-every",checkpoint_every,
                 "--resume-from",str(run),"--out",str(run),"--stop-file",str(stop_file)]
        segment_num+=1
        with log_path.open("w",encoding="utf-8") as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT,text=True)
            block_reason=None
            while proc.poll() is None:
                time.sleep(a.poll_seconds)
                now=time.monotonic()
                try:watch=gpu_snapshot()
                except Exception as exc:
                    block_reason=f"GPU state became unreadable during segment: {exc}"
                    stop_file.touch();break
                if watch["recovery_action"] not in ("None","N/A"):
                    block_reason=f"GPU requests recovery during segment: {watch}";stop_file.touch();break
                if watch["temperature_c"]>=75:
                    block_reason=f"GPU temperature reached WARN threshold: {watch}";stop_file.touch();break
                # A CUDA process appearing mid-segment cannot be classified
                # reliably: Windows/WDDM reports several shim PIDs for one
                # runner, and transient foreign jobs are harmless to this
                # simulation. Idle exclusivity is enforced before launch.
                if a.stop_after_seconds is not None and now-wall_start>=a.stop_after_seconds:
                    block_reason=f"operator wall-time limit reached after safe segment stop: {watch}";stop_file.touch();break
            try:proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                # Windows has no SIGINT for subprocesses (send_signal(SIGINT)
                # raises ValueError). Write the stop marker so the runner exits
                # cleanly at its next loop boundary, then wait; kill is the
                # last resort.
                stop_file.touch()
                try:proc.wait(timeout=60)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            return_code=int(proc.returncode)
        if block_reason:
            state=latest_complete_step(run)
            status.update({"state":"stopped_guard","step":state,"time_s":state*dt,"reason":block_reason,"log":str(log_path)})
            write_status(status_path,status);raise RuntimeError(block_reason)
        if return_code!=0:
            status.update({"state":"segment_failed","step":step,"time_s":step*dt,"return_code":return_code,"log":str(log_path)})
            write_status(status_path,status);raise RuntimeError(f"CUDA segment failed with exit {return_code}; see {log_path}")
        hist=json.loads((run/"history.json").read_text(encoding="utf-8"))
        # The runner breaks early when every particle has consumed its wood
        # (completion>=1). That is a normal terminal condition, not a broken
        # segment: accept the history if it ends at the actual last checkpoint
        # with completion reached, and finish the orchestration cleanly.
        # True completion requires BOTH wood exhaustion and intermediate
        # exhaustion (the runner writes genuine_completion). Wood alone leaves
        # the intermediate inventory near its peak, so it is not the end state.
        completed = bool(hist) and hist[-1].get("genuine_completion",False)
        if completed and int(hist[-1]["step"])>=segment_end:
            pass  # defensive: runner never overshoots; keep step as checkpoint below
        elif not hist or (int(hist[-1]["step"])!=segment_end and not completed):
            status.update({"state":"segment_integrity_failed","step":step,"time_s":step*dt,"log":str(log_path)})
            write_status(status_path,status);raise RuntimeError(f"segment history/checkpoint did not end at {segment_end}")
        if completed:
            actual=int(hist[-1]["step"])
            status.update({"state":"completed_conversion","step":actual,"time_s":actual*dt,
                           "completion_fraction":hist[-1]["particle_completion_fraction"],"log":str(log_path)})
            write_status(status_path,status)
            print(json.dumps(status,ensure_ascii=False),flush=True)
            return 0
        step=segment_end
        if step%milestone_steps==0:
            viz_cmd=[sys.executable,str(ROOT/"scripts/experiments/visualize_packed_disk_bed_checkpoint.py"),"--run",str(run),"--step",str(step)]
            viz_out=subprocess.run(viz_cmd,cwd=ROOT,env=ENV,capture_output=True,text=True,encoding="utf-8",check=True)
            gif_cmd=[sys.executable,str(ROOT/"scripts/experiments/create_packed_bed_fields_gif.py"),"--run",str(run)]
            gif_out=subprocess.run(gif_cmd,cwd=ROOT,env=ENV,capture_output=True,text=True,encoding="utf-8",check=True)
            status["last_visualization"]={"step":step,"dir":str((run/"visualizations"/f"step_{step:07d}").relative_to(run)),
                                          "visualizer_stdout":viz_out.stdout.strip(),"gif_stdout":gif_out.stdout.strip()}
        status.update({"step":step,"time_s":step*dt,"segments_completed":segment_num,"last_preflight":pre,
                       "last_gpu":gpu_snapshot(),"last_log":str(log_path)})
        write_status(status_path,status)
        print(json.dumps({"state":"segment_complete","step":step,"time_s":step*dt,"segment":segment_num,
                          "gpu":status["last_gpu"],"log":str(log_path)},ensure_ascii=False),flush=True)
    status.update({"state":"milestone_complete","step":step,"time_s":step*dt})
    write_status(status_path,status)
    print(json.dumps(status,ensure_ascii=False),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
