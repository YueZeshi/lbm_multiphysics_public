"""运行期温度看门狗（`run/thermal_guard.ThermalWatchdog`）与它在 Runner 里的接线。

Role:
    钉住三件事：
      1. 热了要停，而且停的理由要点名实测温度与阈值（85 / 83），不能只说 "too hot"；
      2. 采样按 `WATCH_INTERVAL_S` 节流——每步调用不能变成每步起一个 nvidia-smi；
      3. 读不到传感器**不停**（运行期没有用户可问，误停比漏停贵），与 preflight 的
         「读不到 ⇒ WARN」同一哲学。
Callers: `make test-fast`（默认道）；不需要 GPU——reader 全部注入假数据。

为什么（2026-11-14 现场）：preflight 的判据只在腿启动前读一次温度。实际事故是「GPU 腿跑到
t=29 s、同机另一条 CPU 腿把机箱顶到 85 °C」，启动那一刻 45 °C 完全合规 ⇒ 一次性检查永远
看不到这种爬升。人工 `nvidia-smi` 轮询拦不住（人不在），kill 又会丢掉正在累积的采样台账。
"""

from __future__ import annotations

import pathlib

from LBM.run.runner import SimulationRunner
from LBM.run.thermal_guard import Limits, Reading, ThermalWatchdog


def _reader(value):
    calls: list[int] = []

    def read() -> Reading:
        calls.append(1)
        return value

    read.calls = calls  # type: ignore[attr-defined]
    return read


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


def test_hot_gpu_stops_and_names_the_numbers():
    wd = ThermalWatchdog(reader=_reader(Reading(gpu_temp_c=85.0)), clock=_Clock())
    reason = wd.poll()
    assert reason is not None
    assert "85" in reason and "83" in reason
    assert wd.trips == [reason]


def test_cool_gpu_keeps_running():
    wd = ThermalWatchdog(reader=_reader(Reading(gpu_temp_c=55.0,
                                                cpu_load_pct=10.0)), clock=_Clock())
    assert wd.poll() is None
    assert wd.trips == []


def test_hot_cpu_stops_too():
    wd = ThermalWatchdog(reader=_reader(Reading(gpu_temp_c=50.0, cpu_temp_c=95.0)),
                         clock=_Clock())
    reason = wd.poll()
    assert reason is not None and "95" in reason and "90" in reason


def test_unreadable_sensors_do_not_stop_the_leg():
    """`None` is "unknown", not "cool" -- but a running leg must not be killed on silence."""
    wd = ThermalWatchdog(reader=_reader(Reading(notes=["no sensor"])), clock=_Clock())
    assert wd.poll() is None
    assert wd.trips == []


def test_poll_is_throttled_to_the_watch_interval():
    clock = _Clock()
    read = _reader(Reading(gpu_temp_c=50.0))
    wd = ThermalWatchdog(reader=read, clock=clock, interval_s=30.0)
    for _ in range(50):
        assert wd.poll() is None
    assert len(read.calls) == 1, "one read for the first poll, none inside the interval"
    clock.advance(30.0)
    assert wd.poll() is None
    assert len(read.calls) == 2


def test_thresholds_come_from_limits():
    limits = Limits(gpu_block_c=95.0)
    wd = ThermalWatchdog(limits=limits, reader=_reader(Reading(gpu_temp_c=86.0)),
                         clock=_Clock())
    assert wd.poll() is None, "86 C is below the raised 95 C block line"


def test_runner_owns_a_watchdog_and_consults_it():
    runner = SimulationRunner({"basic": {}}, __import__("logging").getLogger("t"))
    assert isinstance(runner.thermal_watchdog, ThermalWatchdog)
    runner.thermal_watchdog = ThermalWatchdog(reader=_reader(Reading(gpu_temp_c=90.0)),
                                              clock=_Clock())
    assert runner._thermal_stop_reason() is not None
    runner.thermal_watchdog = None
    assert runner._thermal_stop_reason() is None


def test_runner_loop_actually_calls_the_hook():
    """A watchdog nobody calls is decoration: pin the call site in the step loop."""
    src = pathlib.Path(__file__).resolve().parents[2] / "src" / "LBM" / "run" / "runner.py"
    text = src.read_text(encoding="utf-8")
    assert "stop_reason = self._thermal_stop_reason()" in text
    assert "Thermal watchdog:" in text
    # and the stop must be reported, not disguised as a normal finish
    assert "LBM stopped by the thermal watchdog" in text
