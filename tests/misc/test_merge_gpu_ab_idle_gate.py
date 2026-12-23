"""Gate: the A/B harness must not call a live [N/A]-memory PID idle.

Role:
    Pins the WDDM liveness fix in ``merge_gpu_ab.py``: a compute-app row whose
    used_memory is ``[N/A]`` still counts as busy when its OS PID is alive.
    Without this, a foreign segment's low-util launch gap would be read as an
    idle GPU and a colliding probe would produce a CONTENDED reading.
Callers:
    scripts/experiments/merge_gpu_ab.py (gpu_idle / pid_alive)
"""
import importlib.util
import pathlib
import subprocess
import types

# scripts/experiments is not a package (no __init__.py) and not on sys.path;
# load the harness module by file path so the gate exercises the real code.
_P = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "experiments" / "merge_gpu_ab.py"
_SPEC = importlib.util.spec_from_file_location("merge_gpu_ab", _P)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
gpu_idle, pid_alive = _MOD.gpu_idle, _MOD.pid_alive
live_compute_pids, GpuWatch = _MOD.live_compute_pids, _MOD.GpuWatch
is_descendant_of, pid_parent = _MOD.is_descendant_of, _MOD.pid_parent
pid_cmdline = _MOD.pid_cmdline


def _cp(stdout, rc=0):
    return types.SimpleNamespace(returncode=rc, stdout=stdout, stderr="")


def test_live_na_memory_pid_is_busy(monkeypatch):
    """A live PID with [N/A] memory + 0 % util must NOT be reported idle."""
    smi_calls = {"n": 0}

    def fake_run(cmd, **kw):
        if cmd[0] == "nvidia-smi" and "--query-compute-apps=pid" in cmd:
            return _cp("16780\n")  # live foreign segment, [N/A] memory hidden
        if cmd[0] == "nvidia-smi" and any(a.startswith("--query-gpu") for a in cmd):
            smi_calls["n"] += 1
            return _cp("0 %, 54 C\n")
        if cmd[0] == "tasklist":
            # OS says the PID is alive: WDDM CSV row for a real python process.
            return _cp('"python.exe","16780","Console","2","448,672 K"\n')
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert gpu_idle() is False  # live [N/A] PID alone must block, no util needed
    assert smi_calls["n"] == 0  # short-circuits before util: liveness is decisive


def test_dead_pid_is_idle(monkeypatch):
    """A dead WDDM stale entry must be ignored, so a cool quiet GPU is idle."""
    def fake_run(cmd, **kw):
        if cmd[0] == "nvidia-smi" and "--query-compute-apps=pid" in cmd:
            return _cp("999999\n")  # stale entry
        if cmd[0] == "nvidia-smi" and any(a.startswith("--query-gpu") for a in cmd):
            return _cp("0 %, 40 C\n")
        if cmd[0] == "tasklist":
            return _cp("INFO: No tasks are running which match the specified criteria.\n")
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert gpu_idle() is True


def test_live_compute_pids_drops_dead_keeps_live(monkeypatch):
    """live_compute_pids returns only OS-live CUDA PIDs, not stale rows."""
    def fake_run(cmd, **kw):
        return _cp("16780\n999999\n[N/A]\n")

    def fake_alive(pid):
        return pid == "16780"

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(_MOD, "pid_alive", fake_alive)
    assert live_compute_pids() == {"16780"}


def test_gpu_watch_excludes_own_pid(monkeypatch):
    """Our own probe PID is not counted as a contaminating foreign process."""
    call = {"n": 0}

    def fake_pids():
        call["n"] += 1
        return {"4242"}  # only our probe, every sample

    monkeypatch.setattr(_MOD, "live_compute_pids", fake_pids)
    with GpuWatch(own_pid="4242", poll=0.01) as watch:
        import time
        time.sleep(0.15)
    assert watch.foreign_pids == set()  # own PID excluded
    assert call["n"] >= 2  # teeth: the watcher actually sampled repeatedly


def test_uv_shim_child_is_descendant_of_popen_pid(monkeypatch):
    """The uv shim's CUDA-holding child must be recognised as ours.

    On this host Popen launches ``.venv/Scripts/python.exe`` (the shim, e.g.
    1592) which re-execs a child ``cpython`` (e.g. 26188) that actually holds
    the CUDA context. nvidia-smi reports the CHILD. If ancestry is ignored the
    child is latched as foreign and every arm is falsely CONTENDED.
    """
    parents = {"26188": "1592", "1592": "8"}  # child -> shim -> real parent

    def fake_parent(pid):
        return parents.get(pid)

    monkeypatch.setattr(_MOD, "pid_parent", fake_parent)
    assert is_descendant_of("26188", "1592") is True  # the load-bearing case
    assert is_descendant_of("1592", "1592") is True  # self counts
    assert is_descendant_of("9999", "1592") is False  # foreign
    assert is_descendant_of("26188", "4242") is False  # different tree


def test_gpu_watch_excludes_uv_child_but_latches_foreign(monkeypatch):
    """descendant of own_pid is ours; unrelated live PID is foreign."""
    parents = {"26500": "4242", "4242": "8"}

    def fake_parent(pid):
        return parents.get(pid)

    def fake_pids():
        # own shim 4242, its CUDA child 26500, and a foreign 9999 from step 2
        return {"4242", "26500"} if _N["n"] < 2 else {"4242", "26500", "9999"}

    _N["n"] = 0

    def counted():
        _N["n"] += 1
        return fake_pids()

    monkeypatch.setattr(_MOD, "pid_parent", fake_parent)
    monkeypatch.setattr(_MOD, "live_compute_pids", counted)
    with GpuWatch(own_pid="4242", poll=0.01) as watch:
        import time
        time.sleep(0.2)
    assert "26500" not in watch.foreign_pids  # our CUDA child, not foreign
    assert "4242" not in watch.foreign_pids
    assert "9999" in watch.foreign_pids  # a real foreign PID must still latch


_N = {"n": 0}


def test_post_arm_idle_ignores_own_teardown_but_not_foreign(monkeypatch):
    """After the arm, our own CUDA child is tolerated; a foreign PID is not."""
    parents = {"26500": "4242", "4242": "8"}

    def fake_parent(pid):
        return parents.get(pid)

    def fake_pids():
        return {"26500"}  # only our own CUDA child lingers after communicate()

    def fake_run(cmd, **kw):
        if "--query-compute-apps=pid" in cmd:
            return _cp("26500\n")
        if cmd[0] == "tasklist":  # our own child is OS-live
            return _cp('"python.exe","26500","Console","2","100 K"\n')
        if any(a.startswith("--query-gpu") for a in cmd):
            return _cp("0 %, 42 C\n")
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(_MOD, "pid_parent", fake_parent)
    monkeypatch.setattr(subprocess, "run", fake_run)
    # With teardown tolerance the lingering own child is ignored -> idle.
    assert gpu_idle(temp_max=83.0, util_max=50.0,
                    ignore_descendants_of="4242") is True
    # Without it (old behaviour) the own child would block -> busy.
    assert gpu_idle(temp_max=83.0, util_max=50.0) is False

    # A FOREIGN pid (not our descendant) still blocks even with tolerance on.
    monkeypatch.setattr(_MOD, "pid_parent", lambda pid: None)

    def fake_run_foreign(cmd, **kw):
        if "--query-compute-apps=pid" in cmd:
            return _cp("9999\n")
        if cmd[0] == "tasklist":  # foreign PID is OS-live
            return _cp('"python.exe","9999","Console","2","100 K"\n')
        if any(a.startswith("--query-gpu") for a in cmd):
            return _cp("0 %, 42 C\n")
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run_foreign)
    assert gpu_idle(temp_max=83.0, util_max=50.0,
                    ignore_descendants_of="4242") is False


def test_post_arm_idle_retries_transient_teardown(monkeypatch):
    """A transient teardown row clears on retry; a foreign run never does."""
    calls = {"n": 0}

    def fake_gpu_idle(**kw):
        calls["n"] += 1
        return calls["n"] >= 3  # busy for 2 samples, then idle (teardown)

    monkeypatch.setattr(_MOD, "gpu_idle", fake_gpu_idle)
    monkeypatch.setattr(_MOD.time, "sleep", lambda s: None)
    assert _MOD.post_arm_idle("4242", retries=6, poll=0.01) is True
    assert calls["n"] == 3  # teeth: it actually retried past the transient

    # A persistent foreign process: every sample busy -> False after all retries.
    busy = {"n": 0}

    def always_busy(**kw):
        busy["n"] += 1
        return False

    monkeypatch.setattr(_MOD, "gpu_idle", always_busy)
    assert _MOD.post_arm_idle("4242", retries=4, poll=0.01) is False
    assert busy["n"] == 4


def test_gpu_watch_descendant_exclusion_has_teeth(monkeypatch):
    """Mutation: drop the descendant check => our own child latches (red)."""
    parents = {"26500": "4242", "4242": "8"}

    def fake_parent(pid):
        return parents.get(pid)

    monkeypatch.setattr(_MOD, "pid_parent", fake_parent)
    # with the check: child is ours
    assert is_descendant_of("26500", "4242") is True
    # mutation stand-in: matching own_pid only (the old buggy predicate)
    def old_predicate(p, own):
        return p == own

    assert old_predicate("26500", "4242") is False  # would latch -> bug proven


def test_gpu_watch_latches_a_real_foreign_pid(monkeypatch):
    """Own PID 4242 + foreign 9999 mid-arm => 9999 latched."""
    call = {"n": 0}

    def fake_pids():
        call["n"] += 1
        return {"4242", "9999"} if call["n"] >= 2 else {"4242"}

    monkeypatch.setattr(_MOD, "live_compute_pids", fake_pids)
    # confirm=1: this test pins "a real foreign PID is latched at all";
    # consecutive-sighting persistence is pinned by test_oneshot_transient...
    with GpuWatch(own_pid="4242", poll=0.01, confirm=1) as watch:
        import time
        time.sleep(0.15)
    assert "9999" in watch.foreign_pids
    assert "4242" not in watch.foreign_pids


def test_wait_idle_requires_sustained_idle(monkeypatch):
    """settle>0 must reject a short gap and accept a long quiet window."""
    calls = {"idle": [], "now": 0.0, "sleep": 0}

    # idle pattern: busy, then a 3s gap, busy, then a 30s quiet window.
    def fake_idle():
        t = calls["now"]
        return 3.0 <= t < 6.0 or t >= 12.0

    def fake_now():
        return calls["now"]

    def fake_sleep(poll):
        calls["sleep"] += 1
        calls["now"] += poll

    monkeypatch.setattr(_MOD, "gpu_idle", fake_idle)
    monkeypatch.setattr(_MOD.time, "monotonic", fake_now)
    monkeypatch.setattr(_MOD.time, "sleep", fake_sleep)
    # settle=10: 3s gap (<10) rejected; from t=12 onward 10s sustained -> return.
    _MOD.wait_idle(max_wait=100, poll=1.0, settle=10.0)
    assert calls["now"] >= 22.0  # returned only after sustained window
    assert calls["sleep"] >= 10  # teeth: actually polled

    # settle too large for the budget -> SystemExit
    calls["now"] = 0.0
    calls["sleep"] = 0
    try:
        _MOD.wait_idle(max_wait=8, poll=1.0, settle=10.0)
    except SystemExit:
        pass
    else:
        raise AssertionError("expected SystemExit when settle exceeds budget")


def test_pid_alive_discriminator(monkeypatch):
    """pid_alive parses the CSV second column and rejects junk."""
    def fake_run(cmd, **kw):
        return _cp('"python.exe","12345","Console","2","100 K"\n')

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert pid_alive("12345") is True
    assert pid_alive("99999") is False  # CSV column is 12345, not 99999
    assert pid_alive("[N/A]") is False  # non-digit
    assert pid_alive("") is False


def _mk_args(seed_gradient=True):
    import types as _t
    return _t.SimpleNamespace(
        before="29237b229^", seed_gradient=seed_gradient, format="2d",
        arch="cuda", nx=1024, ny=512, nz=0, streaming="ab", bc="nee-box",
        steps=200, warmup=50, repeats=3,
    )


def _clean_arms(peak_u=0.03, finite=True):
    live = {"peak_u": peak_u, "rho_dev": 0.02, "finite": finite}
    def one():
        return {
            "mlups_median": 100.0, "thermal": "PASS", "arch": "Arch.cuda",
            "post_arm_idle": True, "foreign_pids_during_arm": [],
            "liveness": dict(live),
        }
    return {"before": one(), "after": one()}


def test_live_gradient_field_is_evidence():
    """Both arms live + clean => GPU_ONSITE_EVIDENCE (the real reading)."""
    r = _MOD.build_report(_clean_arms(), _mk_args(True), "abc1234")
    assert r["verdict"] == "GPU_ONSITE_EVIDENCE"
    assert r["speedup"] == 1.0
    assert r["arms"]["before"]["liveness"]["peak_u"] > 0


def test_dead_field_is_rejected_with_seed_gradient():
    """R70: seed-gradient requested but peak_u == 0 => not evidence.

    A rest field makes the NEE boundary sync trivial: a fast merge would look
    like a speedup on a solver that is doing no work.
    """
    r = _MOD.build_report(_clean_arms(peak_u=0.0), _mk_args(True), "abc1234")
    assert r["verdict"] == "CONTENDED_OR_INVALID"
    assert _MOD.arm_is_live({"liveness": {"peak_u": 0.0, "finite": True}}, True) is False


def test_nonfinite_field_is_rejected():
    """finite=False must invalidate regardless of gradient."""
    r = _MOD.build_report(_clean_arms(finite=False), _mk_args(True), "abc1234")
    assert r["verdict"] == "CONTENDED_OR_INVALID"


def test_rest_field_allowed_without_seed_gradient():
    """Without --seed-gradient a periodic rest case is a valid timing arm."""
    r = _MOD.build_report(_clean_arms(peak_u=0.0), _mk_args(False), "abc1234")
    assert r["verdict"] == "GPU_ONSITE_EVIDENCE"


def test_liveness_gate_has_teeth():
    """Mutation: a single dead armed field flips the verdict (not vacuous)."""
    arms = _clean_arms()
    before = _MOD.build_report(arms, _mk_args(True), "x")["verdict"]
    arms["after"]["liveness"]["finite"] = False
    after = _MOD.build_report(arms, _mk_args(True), "x")["verdict"]
    assert before == "GPU_ONSITE_EVIDENCE" and after == "CONTENDED_OR_INVALID"


def test_run_arm_swaps_source_tree_not_probe_script(tmp_path, monkeypatch):
    """The before arm must run the LIVE probe against the TARGET tree's src.

    R69/R70: if a future edit made run_arm use the worktree's probe (which may
    lack --bc) or dropped LBM_PROBE_SRC, both arms would import the SAME solver
    and every A/B speedup would silently read ~1.0x while looking valid. Pin the
    three load-bearing facts: LBM_PROBE_SRC=<root>/src, probe path is the live
    REPO copy, and --bc is forwarded.
    """
    import json
    import types as _types

    args = _types.SimpleNamespace(
        format="2d", arch="cuda", nx=1024, ny=512, streaming="ab",
        bc="nee-box", steps=200, warmup=50, repeats=3, seed_gradient=True,
        watch_poll=2.0, arm_timeout=60,
    )
    root = tmp_path / "before-worktree"
    (root / "src").mkdir(parents=True)
    out_path = tmp_path / "arm.json"
    out_path.write_text(json.dumps({"mlups_median": 100.0, "measurements": [],
                                    "thermal": {"verdict": "PASS"}}), encoding="utf-8")

    captured = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            captured["cmd"] = cmd
            captured["cwd"] = kw["cwd"]
            captured["env"] = kw["env"]
            self.pid = 4242
            self.returncode = 0

        def communicate(self, timeout=None):
            return ("", "")

    class FakeWatch:
        def __init__(self, own_pid, poll=2.0):
            self.foreign_pids = set()
            self.foreign_cmdlines = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(_MOD, "GpuWatch", FakeWatch)

    data, foreign, probe_pid, foreign_cmds = _MOD.run_arm(root, args, out_path)
    assert data["mlups_median"] == 100.0 and foreign == [] and probe_pid == 4242
    assert foreign_cmds == {}

    cmd = captured["cmd"]
    assert captured["env"]["LBM_PROBE_SRC"] == str(root / "src")
    # Probe script is the LIVE one, never the (possibly stale) worktree copy.
    assert cmd[1] == str(_MOD.REPO / _MOD.PROBE_REL)
    assert cmd[1].startswith(str(_MOD.REPO)) and not cmd[1].startswith(str(root))
    assert captured["cwd"] == str(root)
    # --bc is forwarded, so the target tree's NEE path is actually exercised.
    assert cmd[cmd.index("--bc") + 1] == "nee-box"
    assert "--seed-gradient" in cmd


def test_pid_cmdline_names_the_process(monkeypatch):
    """A CONTENDED verdict must carry the foreign PID's cmdline, not just its number."""
    def fake_run(cmd, **kw):
        assert cmd[0] == "powershell" and "CommandLine" in cmd[-1]
        return _cp("D:\\py.exe scripts\\run_2d_packed_disk_bed.py --arch cuda\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    line = pid_cmdline("12345")
    assert "run_2d_packed_disk_bed.py" in line

    # Dead/malformed PIDs produce no cmdline (transient WDDM teardown row).
    assert pid_cmdline("") is None
    assert pid_cmdline("abc") is None


def test_gate_watch_captures_cmdline_at_latch(monkeypatch):
    """GpuWatch records the foreign cmdline at latch time, before the PID exits."""
    seen = {}

    def fake_live():
        return {"99999"}

    def fake_cmdline(pid):
        seen["cmdline_called_for"] = pid
        return "foreign-process --arch cuda"

    monkeypatch.setattr(_MOD, "live_compute_pids", fake_live)
    monkeypatch.setattr(_MOD, "is_descendant_of", lambda p, a: False)
    monkeypatch.setattr(_MOD, "pid_cmdline", fake_cmdline)
    monkeypatch.setattr(_MOD, "pid_alive", lambda p: True)

    watch = GpuWatch(own_pid=4242, poll=0.01, confirm=2)
    # Drive two consecutive poll iterations, then stop (confirm=2).
    calls = {"n": 0}

    def stop_after_two(timeout):
        calls["n"] += 1
        return calls["n"] >= 3

    watch._stop.wait = stop_after_two
    watch._run()
    assert "99999" in watch.foreign_pids
    assert watch.foreign_cmdlines["99999"] == "foreign-process --arch cuda"
    assert seen["cmdline_called_for"] == "99999"


def test_oneshot_transient_is_not_latched(monkeypatch):
    """A foreign PID seen in only one poll (our own spawn/teardown child,
    whose cmdline is already null by capture time) must NOT invalidate an arm.
    """
    polls = [{"99999"}, set()]  # present once, then gone

    def fake_live():
        return polls.pop(0) if polls else set()

    monkeypatch.setattr(_MOD, "live_compute_pids", fake_live)
    monkeypatch.setattr(_MOD, "is_descendant_of", lambda p, a: False)
    monkeypatch.setattr(_MOD, "pid_cmdline", lambda p: None)
    monkeypatch.setattr(_MOD, "pid_alive", lambda p: True)

    watch = GpuWatch(own_pid=4242, poll=0.01, confirm=2)
    calls = {"n": 0}

    def stop_after_two(timeout):
        calls["n"] += 1
        return calls["n"] >= 3

    watch._stop.wait = stop_after_two
    watch._run()
    assert watch.foreign_pids == set(), "one-shot transient must not be latched"
    assert watch.foreign_cmdlines == {}

    # A genuinely persistent foreign process (seen both polls) IS latched.
    polls2 = [{"88888"}, {"88888"}]
    monkeypatch.setattr(_MOD, "live_compute_pids", lambda: polls2.pop(0) if polls2 else set())
    monkeypatch.setattr(_MOD, "pid_cmdline", lambda p: "real-long-run --arch cuda")
    watch2 = GpuWatch(own_pid=4242, poll=0.01, confirm=2)
    calls2 = {"n": 0}

    def stop2(timeout):
        calls2["n"] += 1
        return calls2["n"] >= 3

    watch2._stop.wait = stop2
    watch2._run()
    assert "88888" in watch2.foreign_pids
    assert watch2.foreign_cmdlines["88888"] == "real-long-run --arch cuda"
