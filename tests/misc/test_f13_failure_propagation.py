"""test_f13_failure_propagation.py — F13 失败状态传递回归。

static_multiphysics_review F13：verify 失败（NaN/异常）此前被静默吞掉
——CLI 丢弃 runner 返回值（失败照样退出 0）、run_case 返回坏 solver。
修复后：run_case 失败抛 RuntimeError、CLI 退出码 1。
（纯 Python 测试：monkeypatch SimulationRunner.run，无 JIT。）"""


import pytest

from LBM.config._case_factory import build_case, write_case
from tests.harness import add_path


def test_run_case_raises_on_verify_failure(monkeypatch, tmp_path):
    from LBM.app import run_case
    from LBM.run.runner import SimulationRunner

    def fake_run(self, mode="production", restart_path=None, slbm=False):
        return False  # NaN / 异常路径

    monkeypatch.setattr(SimulationRunner, "run", fake_run)
    cfg = build_case(dim=2, nx=8, ny=8)
    with pytest.raises(RuntimeError, match="FAILED"):
        run_case(cfg, steps=1)


def test_run_case_ok_returns_solver(monkeypatch, tmp_path):
    """成功路径不抛（返回 solver）——防止修复把成功也拦下。"""
    from LBM.app import run_case
    from LBM.run.runner import SimulationRunner

    captured = {}

    def fake_run(self, mode="production", restart_path=None, slbm=False):
        captured["mode"] = mode
        return True

    monkeypatch.setattr(SimulationRunner, "run", fake_run)
    monkeypatch.setattr(SimulationRunner, "__init__", lambda self, cfg, logger: None)
    monkeypatch.setattr(
        SimulationRunner, "lb", property(lambda self: "SOLVER"), raising=False
    )
    cfg = build_case(dim=2, nx=8, ny=8)
    out = run_case(cfg, steps=1)
    assert out == "SOLVER"
    assert captured["mode"] == "verify"


def test_cli_verify_failure_exit_code(monkeypatch, tmp_path):
    """CLI：verify 失败 → 退出码 1（此前丢弃返回值恒 0）。"""

    from click.testing import CliRunner

    from LBM.config._case_factory import build_case, write_case

    cfg_path = tmp_path / "case.yaml"
    write_case(build_case(dim=2, nx=8, ny=8), str(cfg_path))

    add_path("src")
    import cli as cli_mod

    class FakeRunner:
        def __init__(self, config, logger):
            pass

        def run(self, mode="production", restart_path=None, slbm=False):
            return False

    from LBM.run import runner as runner_mod

    monkeypatch.setattr(runner_mod, "SimulationRunner", FakeRunner)
    result = CliRunner().invoke(cli_mod.run, ["-c", str(cfg_path), "--verify"])
    assert result.exit_code == 1, f"exit_code={result.exit_code}（F13 前恒为 0）"


def test_cli_verify_pass_exit_zero(monkeypatch, tmp_path):
    add_path("src")
    from click.testing import CliRunner

    import cli as cli_mod

    cfg_path = tmp_path / "case_ok.yaml"
    write_case(build_case(dim=2, nx=8, ny=8), str(cfg_path))

    class FakeRunner:
        def __init__(self, config, logger):
            pass

        def run(self, mode="production", restart_path=None, slbm=False):
            return True

    from LBM.run import runner as runner_mod

    monkeypatch.setattr(runner_mod, "SimulationRunner", FakeRunner)
    result = CliRunner().invoke(cli_mod.run, ["-c", str(cfg_path), "--verify"])
    assert result.exit_code == 0
