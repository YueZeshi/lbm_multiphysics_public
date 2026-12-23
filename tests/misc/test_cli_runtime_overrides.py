"""test_cli_runtime_overrides.py — CLI 运行时覆盖旋钮（--arch）回归。

实验工作流要求"一个 yaml + 一条 lbm 命令"完成。arch 是机器相关旋钮
（ax 生产小网格 cpu 比 gpu 快 ~1.8x，CONTRIBUTING.md 性能基线），不属于算例
定义；此前切架构只能 sed 改 yaml 再恢复（sed 曾把 CRLF 行尾改脏、
git status 留下假 M）。覆盖必须只落在加载后的 config dict，磁盘上的
配置文件保持逐字节不变。

（纯 Python 测试：CliRunner + monkeypatch SimulationRunner，无 JIT。）"""


from click.testing import CliRunner

from LBM.config._case_factory import build_case, write_case
from tests.harness import add_path


def _invoke(monkeypatch, cfg_path, args, captured):
    import logging

    import cli as cli_mod
    from LBM.run import runner as runner_mod

    class FakeRunner:
        def __init__(self, config, logger):
            captured["config"] = config

        def run(self, mode="production", restart_path=None, slbm=False):
            return True

    monkeypatch.setattr(runner_mod, "SimulationRunner", FakeRunner)
    add_path("src")
    # cli.run() 只在 handlers 为空时给 logger 绑定当时的 sys.stdout；同一进程
    # 内多次 CliRunner().invoke 各有独立缓冲，不清掉旧 handler 会让第二次
    # invoke 的 log 写进第一次的缓冲，output 断言假阴性。
    logging.getLogger("LBM 2D logger").handlers.clear()
    return CliRunner().invoke(cli_mod.run, ["-c", str(cfg_path)] + args)


def test_arch_override_reaches_runner(monkeypatch, tmp_path):
    """--arch cpu 覆盖进 runner 收到的 config，且不落盘。"""
    cfg_path = tmp_path / "case.yaml"
    write_case(build_case(dim=2, nx=8, ny=8, arch="gpu"), str(cfg_path))
    captured = {}
    result = _invoke(monkeypatch, cfg_path, ["--arch", "cpu"], captured)
    assert result.exit_code == 0
    assert captured["config"]["basic"]["arch"] == "cpu"
    # 磁盘文件保持原值
    assert "arch: gpu" in cfg_path.read_text(encoding="utf8")


def test_arch_override_logs_yaml_value(monkeypatch, tmp_path):
    """覆盖发生时 log 必须显式记录 yaml 原值 → CLI 值（不静默改参）。"""
    cfg_path = tmp_path / "case.yaml"
    write_case(build_case(dim=2, nx=8, ny=8, arch="gpu"), str(cfg_path))
    captured = {}
    result = _invoke(monkeypatch, cfg_path, ["--arch", "cpu"], captured)
    assert result.exit_code == 0
    assert "'gpu' (yaml) -> 'cpu' (CLI)" in result.output


def test_arch_override_accepts_full_loader_domain(monkeypatch, tmp_path):
    """覆盖域与 loader 一致：cpu/gpu/vulkan/cuda（见 _config_loader.initialize）。"""
    cfg_path = tmp_path / "case.yaml"
    write_case(build_case(dim=2, nx=8, ny=8), str(cfg_path))
    for arch in ["cpu", "gpu", "vulkan", "cuda"]:
        captured = {}
        result = _invoke(monkeypatch, cfg_path, ["--arch", arch], captured)
        assert result.exit_code == 0, f"--arch {arch}: {result.output}"
        assert captured["config"]["basic"]["arch"] == arch


def test_no_override_keeps_config_value(monkeypatch, tmp_path):
    """不带 --arch 时 runner 收到 yaml 原值（build_case 默认 cpu）。"""
    cfg_path = tmp_path / "case.yaml"
    write_case(build_case(dim=2, nx=8, ny=8, arch="gpu"), str(cfg_path))
    captured = {}
    result = _invoke(monkeypatch, cfg_path, [], captured)
    assert result.exit_code == 0
    assert captured["config"]["basic"]["arch"] == "gpu"


def test_arch_rejects_unknown_value(monkeypatch, tmp_path):
    """非法值在 click Choice 处拒绝（exit 2），不会静默落到 loader 的 else 分支。"""
    cfg_path = tmp_path / "case.yaml"
    write_case(build_case(dim=2, nx=8, ny=8), str(cfg_path))
    captured = {}
    result = _invoke(monkeypatch, cfg_path, ["--arch", "tpu"], captured)
    assert result.exit_code == 2
    assert "config" not in captured


def test_config_file_byte_identical_after_override(monkeypatch, tmp_path):
    """覆盖前后配置文件逐字节一致（sed 行尾事故的回归钉）。"""
    cfg_path = tmp_path / "case.yaml"
    write_case(build_case(dim=2, nx=8, ny=8, arch="gpu"), str(cfg_path))
    before = cfg_path.read_bytes()
    captured = {}
    result = _invoke(monkeypatch, cfg_path, ["--arch", "cpu"], captured)
    assert result.exit_code == 0
    assert cfg_path.read_bytes() == before
