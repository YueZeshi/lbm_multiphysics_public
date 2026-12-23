"""Role: 门 —— 硬件温度/负载闸的判据（纯函数，不读真硬件，注入读数即可判）。

Callers: `make test-fast`（`pytest tests/misc/test_thermal_guard.py`）。

为什么：`src/LBM/run/thermal_guard.py` 是「热了就 BLOCK」的唯一执行点，而真硬件读数不可在 CI 复现。
所以门只喂 `Reading` 结构体，逐条钉住判据：热 GPU 必须 BLOCK、温 GPU 必须 WARN、读不到传感器必须
WARN（不得假装凉快）、GPU 已被占用必须 WARN（并发腿）、凉且空必须 PASS。任何一条松掉，闸就变成
「打印一行 OK」的装饰（R62 有牙）。
"""

from __future__ import annotations

from LBM.run.thermal_guard import Limits, Reading, thermal_verdict


def test_hot_gpu_blocks_and_names_the_temperature() -> None:
    code, reasons, suggestions = thermal_verdict(Reading(gpu_temp_c=86.0, gpu_util_pct=0.0))
    assert code == 2, reasons
    joined = " ".join(reasons)
    assert "86" in joined and "83" in joined, joined
    assert any("cool" in s for s in suggestions), suggestions


def test_warm_gpu_warns_but_passes() -> None:
    code, reasons, _ = thermal_verdict(Reading(gpu_temp_c=78.0, gpu_util_pct=0.0))
    assert code == 1, reasons
    assert "78" in " ".join(reasons)


def test_cool_idle_gpu_passes() -> None:
    code, reasons, _ = thermal_verdict(Reading(gpu_temp_c=55.0, gpu_util_pct=0.0, cpu_load_pct=5.0))
    assert code == 0, reasons
    assert "thermal headroom OK" in " ".join(reasons)


def test_unreadable_gpu_is_not_treated_as_cool() -> None:
    """读不到传感器 ≠ 凉快：必须 WARN 并点名没读到（本机容器/无 nvidia-smi 时就是这条）。"""
    reading = Reading(gpu_temp_c=None, gpu_util_pct=None)
    reading.notes.append("nvidia-smi not found: GPU temperature unknown")
    code, reasons, _ = thermal_verdict(reading)
    assert code == 1, reasons
    joined = " ".join(reasons)
    assert "could not be read" in joined and "nvidia-smi not found" in joined, joined


def test_busy_gpu_before_leg_starts_warns_about_concurrency() -> None:
    """preflight 在腿启动前跑：此刻有占用 = 另一条腿在跑。"""
    code, reasons, suggestions = thermal_verdict(Reading(gpu_temp_c=60.0, gpu_util_pct=47.0))
    assert code == 1, reasons
    joined = " ".join(reasons)
    assert "47" in joined and "another leg" in joined, joined
    assert any("serialise" in s for s in suggestions), suggestions


def test_hot_cpu_blocks() -> None:
    code, reasons, _ = thermal_verdict(Reading(gpu_temp_c=55.0, gpu_util_pct=0.0, cpu_temp_c=92.0))
    assert code == 2, reasons
    assert "CPU is 92" in " ".join(reasons)


def test_thresholds_are_data_not_scattered_magic_numbers() -> None:
    """阈值来自 Limits：把 block 抬到 95 后同一条 86 °C 读数只该 WARN。"""
    reading = Reading(gpu_temp_c=86.0, gpu_util_pct=0.0)
    relaxed = Limits(gpu_warn_c=80.0, gpu_block_c=95.0)
    code, reasons, _ = thermal_verdict(reading, relaxed)
    assert code == 1, reasons
