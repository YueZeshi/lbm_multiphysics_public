"""Gate: the sequenced collector's barrier and command construction.

No GPU is touched -- all legs check pure functions and mocked subprocess.
"""

import types

from scripts.experiments import chain_pending_gpu_abs as chain


def _args():
    return types.SimpleNamespace(
        nx=1024, ny=512, steps=200, warmup=50, repeats=3, idle_wait=72000,
    )


def test_slbm_cmd_is_nonvacuous_and_isolated():
    """SLBM collector must use the fold-parent before ref, slbm+periodic dial,
    and seed-gradient (else the liveness gate can never fire)."""
    cmd = chain.slbm_cmd(_args())
    assert cmd[cmd.index("--before") + 1] == chain.SLBM_BEFORE
    assert cmd[cmd.index("--streaming") + 1] == "slbm"
    assert cmd[cmd.index("--bc") + 1] == "periodic"  # isolates the AA/ET fix
    assert "--seed-gradient" in cmd
    assert cmd[cmd.index("--settle-seconds") + 1] == "60"
    assert cmd[cmd.index("--nx") + 1] == "1024"


def test_ax_cmd_is_gated():
    cmd = chain.ax_cmd(_args())
    assert cmd[cmd.index("--nx") + 1] == "512"  # ax profile grid
    assert cmd[cmd.index("--streaming") + 1] == "ab"
    assert "--seed-gradient" in cmd
    assert cmd[cmd.index("--settle-seconds") + 1] == "60"
    assert "ax_swap_fold_gpu_ab.py" in " ".join(cmd)


def test_barrier_requires_json_and_worktree_release(monkeypatch):
    """Barrier is (JSON exists AND worktree not registered) -- neither alone."""
    monkeypatch.setattr(chain, "BARRIER", types.SimpleNamespace(exists=lambda: False))
    monkeypatch.setattr(chain, "worktree_registered", lambda: False)
    assert chain.barrier_ready() is False  # no JSON

    monkeypatch.setattr(chain, "BARRIER", types.SimpleNamespace(exists=lambda: True))
    monkeypatch.setattr(chain, "worktree_registered", lambda: True)
    assert chain.barrier_ready() is False  # JSON but worktree still held

    monkeypatch.setattr(chain, "worktree_registered", lambda: False)
    assert chain.barrier_ready() is True  # both conditions


def test_run_one_captures_failure_without_raising(monkeypatch):
    """A crashed arm is recorded with its exit code + tail, not silently skipped."""
    import subprocess

    class FakeResult:
        returncode = 7
        stdout = "boom"
        stderr = "trace"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: FakeResult())
    r = chain.run_one(["fake"], "slbm_fold")
    assert r["exit_code"] == 7 and "trace" in r["tail"]


def test_no_taichi_import_in_collector():
    """The waiter must not create a GPU context: no taichi import at module load."""
    src = (chain.REPO / "scripts/experiments/chain_pending_gpu_abs.py").read_text(encoding="utf-8")
    assert "import taichi" not in src and "ti.init" not in src
