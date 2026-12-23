"""受限圆形射流「当前配置」的 CPU 稳定性核验。

复用 scripts/experiments/jet_current_field.py 的诊断主程序：它自带
  · geometry_audit（最外圈是否被 orifice plate 封死、入口面开口格数）
  · 每 --every 步的 |v|max / rho 带历史
  · NaN tripwire（第一个非有限格 + 退出码 1）
并且写 _tmp/jetflow/field_<tag>.npz 供后续画图。

两处纯运行层适配，物理参数、网格、边界一字不改（不是新算例）：
  1) `jet_inverted_plate.build_inverted_plate` 模板里 basic.arch 写的是 gpu
     （当年在 GPU 机器上跑的），本机只有 CPU，覆盖成 cpu。
  2) 旧脚本绕过 runner.run() 直接调 `_load_all()`，而 `self.mode` 只在
     run() 里赋值；R86 之后 `_load_all` 会读 `self.mode` 传给
     load_time_and_output_control，于是抛
     `AttributeError: 'SimulationRunner' object has no attribute 'mode'`。
     自动补 mode="verify" / restart_path=None，与 qz350 各实验脚本同一口径。

用法（项目根目录）：
  PYTHONPATH=. .venv/Scripts/python.exe -u \
    scripts/experiments/check_jet_stability_cpu.py \
    --tag stability_cpu --seconds 0.35 --every 2000
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import jet_current_field as J  # noqa: E402
import LBM.run.runner as R  # noqa: E402

_orig_build = J.build_inverted_plate


def _cpu_build(*args, **kwargs):
    cfg = _orig_build(*args, **kwargs)
    cfg.setdefault("basic", {})["arch"] = "cpu"
    return cfg


J.build_inverted_plate = _cpu_build

_OrigRunner = R.SimulationRunner


class _VerifyRunner(_OrigRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = "verify"
        self.restart_path = None


# jet_current_field.main() 里是局部 `from LBM.run.runner import SimulationRunner`，
# 必须替换模块属性，替换 J.SimulationRunner 无效。
R.SimulationRunner = _VerifyRunner

if __name__ == "__main__":
    sys.exit(J.main())
