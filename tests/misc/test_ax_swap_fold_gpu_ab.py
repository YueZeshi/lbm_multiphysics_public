"""Gate: the ax swap-fold GPU A/B harness turns a clean two-arm reading into a
verdict, and refuses to call a contended/WARN reading evidence (R59/R92).

All legs use the pure ``build_report`` function plus an import-time check that
the env flag is actually injected and the probe uses the ax fixture — no GPU is
touched.
"""
import types

from scripts.experiments import ax_swap_fold_gpu_ab as abmod


def _args():
    return types.SimpleNamespace(
        arch="cuda", nx=512, ny=128, streaming="ab",
        steps=200, warmup=50, repeats=3, seed_gradient=True,
        watch_poll=2.0, arm_timeout=1800,
    )


def _live():
    return {"peak_u": 0.02, "rho_dev": 0.01, "finite": True}


def _clean_arms():
    return {
        "shipped": {"mlups_median": 100.0, "thermal": "PASS",
                    "post_arm_idle": True, "foreign_pids_during_arm": [],
                    "liveness": _live()},
        "folded": {"mlups_median": 120.0, "thermal": "PASS",
                   "post_arm_idle": True, "foreign_pids_during_arm": [],
                   "liveness": _live()},
    }


def test_clean_reading_is_evidence_and_speedup():
    r = abmod.build_report(_clean_arms(), _args(), "abc1234")
    assert r["verdict"] == "GPU_ONSITE_EVIDENCE", r
    assert abs(r["speedup"] - 1.2) < 1e-9
    assert r["format"] == "ax" and r["streaming"] == "ab"


def test_contention_warn_and_dead_field_invalidate():
    for mutate in (
        lambda a: a["folded"].update(thermal="WARN"),
        lambda a: a["shipped"].update(post_arm_idle=False),
        lambda a: a["folded"].update(foreign_pids_during_arm=["99999"]),
        lambda a: a["shipped"].update(mlups_median=None),
        # R70: a rest field (peak_u == 0) or a non-finite field must never be
        # reported as evidence when --seed-gradient promised a live witness.
        lambda a: a["folded"].update(liveness={"peak_u": 0.0, "finite": True}),
        lambda a: a["shipped"].update(liveness={"peak_u": 0.02, "finite": False}),
        lambda a: a["folded"].update(liveness=None),
    ):
        arms = _clean_arms()
        mutate(arms)
        r = abmod.build_report(arms, _args(), "abc1234")
        assert r["verdict"] == "CONTENDED_OR_INVALID", (mutate, r)


def test_post_arm_idle_wiring_avoids_teardown_race():
    """Static backstop: the post-arm check must be teardown-tolerant and use the
    probe's own pid, not a single plain gpu_idle() (which latched the uv-shim's
    briefly-outliving CUDA child as foreign — the merge_gpu_ab bug)."""
    import ast
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2]
           / "scripts/experiments/ax_swap_fold_gpu_ab.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    main_src = ast.get_source_segment(src, funcs["main"])
    arm_src = ast.get_source_segment(src, funcs["run_arm"])
    assert "post_arm_idle(probe_pid)" in main_src, main_src
    assert "gpu_idle(" not in main_src, main_src
    assert "return data, sorted(watch.foreign_pids), proc.pid" in arm_src, arm_src


def test_arm_injects_fold_flag_and_uses_ax_probe(monkeypatch):
    """run_arm must set LBM_AX_SWAP_FOLD=0 on the baseline arm and =1 on the
    folded arm (both explicit: default is ON now), and call the real probe with
    --format ax. Mocked at the subprocess/Popen boundary."""
    import json
    import pathlib
    import subprocess

    captured = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            captured["cmd"] = cmd
            captured["env"] = kw["env"]
            self.pid = 5555
            self.returncode = 0

        def communicate(self, timeout=None):
            return ("", "")

    class FakeWatch:
        def __init__(self, own_pid, poll=2.0):
            self.foreign_pids = set()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(abmod, "GpuWatch", FakeWatch)

    out = pathlib.Path("ax_fold_gate_tmp.json")
    out.write_text(json.dumps({"mlups_median": 10.0, "measurements": [],
                               "thermal": {"verdict": "PASS"}}), encoding="utf-8")
    try:
        abmod.run_arm(False, _args(), out)
        assert captured["env"]["LBM_AX_SWAP_FOLD"] == "0"  # explicit opt-out
        abmod.run_arm(True, _args(), out)
        assert captured["env"]["LBM_AX_SWAP_FOLD"] == "1"
        cmd = captured["cmd"]
        assert cmd[cmd.index("--format") + 1] == "ax"
        assert cmd[1].endswith("lbm_step_perf_probe.py")
    finally:
        out.unlink(missing_ok=True)
