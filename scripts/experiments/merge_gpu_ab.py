"""A/B a landed kernel merge against its pre-merge commit on a real GPU.

Role:
    Runs the shipped step-perf probe twice -- once from a detached worktree at
    ``--before`` and once from the current tree -- and writes the speedup as
    evidence. Each arm waits for an idle GPU first, so a contended reading is
    never reported (R59/R92).

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (section 4.5/4.6)
"""
import argparse
import json
import os
import pathlib
import statistics
import subprocess
import threading
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
PROBE_REL = pathlib.Path("scripts") / "bench" / "lbm_step_perf_probe.py"
PY = REPO / ".venv" / "Scripts" / "python.exe"


def pid_alive(pid):
    """OS-level liveness of a PID (Windows tasklist), independent of WDDM memory.

    On this WDDM driver nvidia-smi reports ``[N/A]`` used_memory for a *live*
    CUDA process too (observed: a running packed-bed segment at 0 % util during
    its pre-launch gap). Memory is therefore NOT a reliable stale-entry test;
    only OS liveness is. A stale WDDM entry left after a process exits carries a
    dead PID and is correctly treated as not-alive here.
    """
    if not pid or not pid.isdigit():
        return False
    try:
        r = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    if r.returncode != 0:
        return False
    for line in r.stdout.splitlines():
        parts = [p.strip().strip('"') for p in line.split(",")]
        if len(parts) >= 2 and parts[1] == pid:
            return True
    return False


def pid_cmdline(pid):
    """Command line of a PID via CIM (Windows), or None if unavailable/dead.

    Used only to record WHY an arm was invalidated: a ``CONTENDED_OR_INVALID``
    verdict must name the foreign process, not just its PID (R59/R87). A dead
    PID (transient WDDM teardown row) returns None here.
    """
    if not pid or not pid.isdigit():
        return None
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    out = r.stdout.strip()
    return out[:400] if out else None


def pid_parent(pid):
    """Immediate OS parent PID via CIM (Windows), or None if unavailable/dead."""
    if not pid or not pid.isdigit():
        return None
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').ParentProcessId"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    out = r.stdout.strip()
    return out if out.isdigit() and out != "0" else None


def is_descendant_of(pid, ancestor, max_hops=8):
    """True if ``pid`` is ``ancestor`` or one of its descendants.

    ``Popen(pid=PY)`` launches ``.venv/Scripts/python.exe``, which on this host
    is a uv shim that re-execs a child ``cpython`` holding the CUDA context.
    nvidia-smi therefore reports the CHILD PID, not ``proc.pid``. Excluding only
    ``own_pid`` mistook our own probe for a foreign segment and invalidated
    every arm (``CONTENDED_OR_INVALID`` even on an idle GPU). Walk the parent
    chain so the whole spawned tree counts as ours.
    """
    if not pid or not pid.isdigit() or not ancestor or not ancestor.isdigit():
        return False
    cur = pid
    for _ in range(max_hops):
        if cur == ancestor:
            return True
        parent = pid_parent(cur)
        if parent is None or parent == cur:
            return False
        cur = parent
    return False


def live_compute_pids():
    """Live OS PIDs currently holding a CUDA context, WDDM-safe.

    Returns a set of PID strings. A ``[N/A]`` memory row still counts when its
    PID is alive (see ``pid_alive``). Stale WDDM rows (dead PID) drop out.
    """
    try:
        procs = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if procs.returncode != 0:
        return None
    pids = {p.strip() for p in procs.stdout.splitlines()
            if p.strip() not in ("", "N/A")}
    return {pid for pid in pids if pid_alive(pid)}


def gpu_idle(temp_max=75.0, util_max=20.0, ignore_descendants_of=None):
    """Return True when no live compute PID holds the GPU, cool and quiet.

    A compute-app row with ``[N/A]`` memory still counts as busy if its PID is
    alive on the OS -- WDDM reports ``[N/A]`` for live processes on this host,
    so filtering by memory (the old behaviour) could declare idle during a
    foreign segment's low-util gap and launch a colliding probe.

    ``ignore_descendants_of`` lets the post-arm check tolerate our own probe's
    CUDA teardown: after ``communicate()`` returns the uv shim's child can hold
    a WDDM row for a fraction of a second. Its descendants are not foreign.
    """
    pids = live_compute_pids()
    if pids is None:  # query failed -> conservative busy
        return False
    if ignore_descendants_of is not None:
        pids = {p for p in pids if not is_descendant_of(p, str(ignore_descendants_of))}
    if pids:  # a live PID holds the GPU
        return False
    try:
        util = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu",
             "--format=csv,noheader"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    if util.returncode != 0:
        return False
    parts = util.stdout.strip().split(",")
    if len(parts) < 2:
        return False
    try:
        u = float(parts[0].strip().replace("%", ""))
        t = float(parts[1].strip().replace("C", ""))
    except ValueError:
        return False
    return u <= util_max and t <= temp_max


class GpuWatch:
    """Sample GPU liveness on a background thread during a probe arm.

    The foreign packed-bed guard only checks ``used_memory>0`` and can mistake
    our own ``[N/A]`` probe for an idle GPU, starting a segment mid-arm. A
    start/end check alone misses such a segment if it ends before we recheck;
    latching every live foreign PID seen during the arm makes the verdict
    honest. The probe's own process TREE is excluded: ``Popen`` starts a uv
    shim whose CUDA-holding child is a different PID, so matching only
    ``own_pid`` used to latch our own probe as foreign and invalidate every arm.
    """

    def __init__(self, own_pid, poll=2.0, confirm=2):
        self.own_pid = str(own_pid)
        self.poll = poll
        self.confirm = max(1, int(confirm))
        self.foreign_pids = set()
        self.foreign_cmdlines = {}  # pid -> captured cmdline at latch time
        self._seen = {}  # candidate PID -> consecutive poll count
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.wait(self.poll):
            pids = live_compute_pids()
            if pids is None:
                continue
            candidates = set()
            for p in pids:
                if p == self.own_pid or is_descendant_of(p, self.own_pid):
                    continue
                candidates.add(p)
                self._seen[p] = self._seen.get(p, 0) + 1
                # A real foreign segment lives many polls; our own uv-shim
                # spawn/teardown transient lives one (and its parent chain is
                # momentarily unresolvable, so is_descendant_of misses it).
                # Require `confirm` consecutive sightings before latching.
                if self._seen[p] >= self.confirm and p not in self.foreign_pids:
                    self.foreign_cmdlines[p] = pid_cmdline(p)
                    self.foreign_pids.add(p)
            # Non-consecutive sightings are not a persistent foreign process.
            for p in set(self._seen) - candidates:
                self._seen.pop(p, None)

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join(timeout=10)
        return False


def post_arm_idle(own_pid, retries=6, poll=0.5):
    """Secondary post-arm idle check, tolerant of our own CUDA teardown.

    ``communicate()`` returns when the uv shim exits; its CUDA-holding child can
    leave a WDDM row for a fraction of a second, and by then the shim (the CIM
    parent) is gone so ancestry cannot be resolved. A single immediate check
    therefore races teardown. Retry a few times: a transient row clears, while
    a genuinely foreign long-run stays busy across every sample. The
    during-arm ``GpuWatch`` is the authoritative foreign detector; this is only
    the secondary net, so a short teardown grace cannot hide a real contamination.
    """
    for i in range(retries):
        if gpu_idle(temp_max=83.0, util_max=50.0,
                    ignore_descendants_of=str(own_pid)):
            return True
        if i < retries - 1:
            time.sleep(poll)
    return False


def wait_idle(max_wait, poll, settle=0.0):
    """Wait for a *sustained* idle window of at least ``settle`` seconds.

    A foreign long-run's inter-segment gap has no compute PID but is only a few
    seconds long; launching into it is how a probe gets a new segment dropped
    on top of it mid-arm. Requiring the GPU to stay idle for ``settle``
    seconds (longer than a gap, shorter than the post-run quiet) starts the arm
    only after the foreign run has really ended. ``settle=0`` keeps the old
    first-idle behaviour.
    """
    deadline = time.monotonic() + max_wait
    idle_since = None
    while True:
        now = time.monotonic()
        if gpu_idle():
            if idle_since is None:
                idle_since = now
            if now - idle_since >= settle:
                return
        else:
            idle_since = None
        if time.monotonic() >= deadline:
            raise SystemExit("GPU did not become idle/cool within the wait budget")
        time.sleep(poll)


def run_arm(root, args, out_path):
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["LBM_PROBE_SRC"] = str(root / "src")
    # Always run the LIVE probe script (the old worktree may not have --bc),
    # with the target tree's src injected via LBM_PROBE_SRC.
    cmd = [str(PY), str(REPO / PROBE_REL),
           "--format", args.format, "--arch", args.arch,
           "--nx", str(args.nx), "--ny", str(args.ny),
           "--streaming", args.streaming, "--bc", args.bc,
           "--steps", str(args.steps), "--warmup", str(args.warmup),
           "--repeats", str(args.repeats), "--out", str(out_path)]
    if args.seed_gradient:
        cmd.append("--seed-gradient")
    proc = subprocess.Popen(cmd, cwd=str(root), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace")
    with GpuWatch(own_pid=proc.pid, poll=args.watch_poll) as watch:
        out, err = proc.communicate(timeout=args.arm_timeout)
    if proc.returncode != 0:
        raise SystemExit(f"probe failed ({proc.returncode}) in {root}:\n{out[-2000:]}\n{err[-2000:]}")
    data = json.loads(pathlib.Path(out_path).read_text(encoding="utf-8"))
    return data, sorted(watch.foreign_pids), proc.pid, dict(watch.foreign_cmdlines)


def arm_is_live(arm, seed_gradient):
    """R70: a speedup is meaningless on a dead field.

    ``finite`` must always hold. When ``--seed-gradient`` was requested, the
    probe's nonzero velocity is the promised liveness witness: require
    ``peak_u > 0`` so a rest field cannot silently pass as evidence. Without
    the flag a periodic rest case is a legitimate timing workload, so peak_u
    is not required then.
    """
    live = arm.get("liveness") or {}
    if not live.get("finite"):
        return False
    if seed_gradient and not (float(live.get("peak_u") or 0.0) > 0.0):
        return False
    return True


def build_report(arms, args, after_ref):
    """Pure verdict builder, so the liveness gate can be exercised without a GPU.

    Kept module-level (R68/R70): every validity dial is a dict field that a
    gate can perturb and re-check, rather than a local in ``main()``.
    """
    base = arms["before"]["mlups_median"]
    new = arms["after"]["mlups_median"]
    valid = bool(
        base and new
        and arms["before"]["thermal"] == "PASS"
        and arms["after"]["thermal"] == "PASS"
        and arms["before"]["post_arm_idle"]
        and arms["after"]["post_arm_idle"]
        and not arms["before"]["foreign_pids_during_arm"]
        and not arms["after"]["foreign_pids_during_arm"]
        and arm_is_live(arms["before"], args.seed_gradient)
        and arm_is_live(arms["after"], args.seed_gradient)
    )
    return {
        "kind": "merge_gpu_ab",
        "before_ref": args.before,
        "after_ref": after_ref,
        "format": args.format, "arch": args.arch,
        "grid": [args.nx, args.ny] + ([args.nz] if args.nz else []),
        "streaming": args.streaming, "bc": args.bc,
        "steps": args.steps, "warmup": args.warmup, "repeats": args.repeats,
        "seed_gradient": bool(args.seed_gradient),
        "arms": arms,
        "speedup": new / base if base else None,
        "verdict": "GPU_ONSITE_EVIDENCE" if valid else "CONTENDED_OR_INVALID",
        "note": ("Both arms wait for an idle GPU; a contended or WARN/BLOCK arm "
                 "invalidates the reading. A live foreign PID seen during either "
                 "arm (GpuWatch) also invalidates it. With --seed-gradient a "
                 "nonfinite or rest field (peak_u == 0) invalidates the arm "
                 "(R70): a dead field makes a boundary-sync merge trivial. "
                 "'before' is a detached worktree, 'after' is the live tree."),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True, help="git ref for the pre-merge tree")
    ap.add_argument("--format", default="2d", choices=["2d", "3d", "ax"])
    ap.add_argument("--arch", default="cuda")
    ap.add_argument("--nx", type=int, default=1024)
    ap.add_argument("--ny", type=int, default=512)
    ap.add_argument("--nz", type=int, default=0)
    ap.add_argument("--streaming", default="ab")
    ap.add_argument("--bc", default="periodic", choices=["periodic", "nee-box", "nee-wall"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed-gradient", action="store_true")
    ap.add_argument("--idle-wait", type=int, default=420)
    ap.add_argument("--poll", type=int, default=5)
    ap.add_argument("--settle-seconds", type=float, default=0.0,
                    help="require the GPU to stay idle this long before an arm "
                         "(longer than a foreign segment gap; 0 = old behaviour)")
    ap.add_argument("--watch-poll", type=float, default=2.0,
                    help="seconds between during-arm GPU liveness samples")
    ap.add_argument("--arm-timeout", type=int, default=1800)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    wt = REPO / "_tmp" / "wt-merge-before"
    if wt.exists():
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)],
                       cwd=str(REPO), check=True)
    subprocess.run(["git", "worktree", "add", "--detach", str(wt), args.before],
                   cwd=str(REPO), check=True)
    try:
        tmpdir = REPO / "_tmp" / "merge_ab"
        tmpdir.mkdir(exist_ok=True)
        arms = {}
        for label, root in (("before", wt), ("after", REPO)):
            wait_idle(args.idle_wait, args.poll, settle=args.settle_seconds)
            data, foreign, probe_pid, foreign_cmds = run_arm(
                root, args, tmpdir / f"{label}_{args.format}_{args.streaming}.json")
            # A foreign GPU process starting mid-measurement invalidates the arm.
            # Two detectors: (1) liveness right after the arm, (2) the during-arm
            # watcher which latches PIDs even if they exited before this check.
            # Bounded retry tolerates our OWN probe's brief CUDA teardown while a
            # genuinely foreign long-run stays busy across every sample.
            still_idle = post_arm_idle(probe_pid)
            # The probe emits per-repeat ms_per_step (not a top-level median).
            # Derive it here so the evidence carries both dials (R68: complete
            # evidence) instead of a misleading null.
            ms = [m["ms_per_step"] for m in data.get("measurements", [])
                  if "ms_per_step" in m]
            arms[label] = {
                "mlups_median": data.get("mlups_median"),
                "ms_per_step_median": (round(statistics.median(ms), 4)
                                       if ms else data.get("ms_per_step_median")),
                "thermal": (data.get("thermal") or {}).get("verdict"),
                "arch": data.get("arch_resolved"),
                "post_arm_idle": still_idle,
                "foreign_pids_during_arm": foreign,
                "foreign_cmdlines_during_arm": foreign_cmds,
                "liveness": data.get("liveness"),
            }
        after_ref = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                   cwd=str(REPO), capture_output=True, text=True,
                                   encoding="utf-8").stdout.strip()
        report = build_report(arms, args, after_ref)
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: report[k] for k in
                          ("grid", "streaming", "arms", "speedup", "verdict")}, indent=2))
        return 0
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)],
                       cwd=str(REPO), check=False)


if __name__ == "__main__":
    raise SystemExit(main())
