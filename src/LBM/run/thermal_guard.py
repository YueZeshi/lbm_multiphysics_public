"""Role: 运行前/运行中的硬件负载与温度闸——GPU/CPU 温度、占用率、并发腿，热了就 BLOCK。

Callers: `src/LBM/run/preflight.py`（`--config` 与 `--json` 两条路径都会调 `read_reading` +
    `thermal_verdict`）；门 `tests/misc/test_thermal_guard.py`。

为什么（2026-11-14 用户裁定）：显存够 ≠ 可以跑。三腿并发把 GPU 长时间压在满负载，机器温度高、
对硬件不友好；而 `preflight` 当时只看内存（Committed_AS / MemAvailable），对温度与占用完全瞎。
所以把「热」做成和「内存不够」同级的闸：**热到阈值就 BLOCK，别人在跑就 WARN**。

判据与单位（常量集中在 `Limits`，改阈值只改这一处）：
- GPU：`gpu_warn_c = 75 °C`、`gpu_block_c = 83 °C`（消费级卡长期 >83 °C 会降频并加速老化）。
- CPU：`cpu_warn_c = 80 °C`、`cpu_block_c = 90 °C`（读不到 CPU 温度时只按负载判，不假装读到了）。
- 并发：`busy_util_pct = 20 %` —— preflight 在腿启动**之前**跑，所以此刻 GPU 有占用就意味着
  **另一条腿已经在跑**，此时再起一条会把两条都拖慢（本仓实测 MLUPS 9.8 → 5.8）。
- 读不到传感器（无 nvidia-smi / 容器 / 无权限）⇒ 只 WARN 并点名「没读到」，**不得**当成凉快。
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field


# 单位与出处见模块 docstring；改阈值只改这里。
@dataclass(frozen=True)
class Limits:
    gpu_warn_c: float = 75.0
    gpu_block_c: float = 83.0
    cpu_warn_c: float = 80.0
    cpu_block_c: float = 90.0
    busy_util_pct: float = 20.0


@dataclass
class Reading:
    """一次硬件采样。`None` = 该传感器读不到（不是 0）。"""

    gpu_temp_c: float | None = None
    gpu_util_pct: float | None = None
    gpu_mem_used_mb: float | None = None
    gpu_mem_total_mb: float | None = None
    cpu_load_pct: float | None = None
    cpu_temp_c: float | None = None
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        def fmt(value: float | None, unit: str, scale: float = 1.0) -> str:
            return "n/a" if value is None else f"{value / scale:.0f}{unit}"

        return (
            f"gpu {fmt(self.gpu_temp_c, '°C')} {fmt(self.gpu_util_pct, '%')} "
            f"mem {fmt(self.gpu_mem_used_mb, 'MB')}/{fmt(self.gpu_mem_total_mb, 'MB')}; "
            f"cpu load {fmt(self.cpu_load_pct, '%')} temp {fmt(self.cpu_temp_c, '°C')}"
        )


def _parse_nvidia_smi(out: str) -> Reading:
    reading = Reading()
    parts = [p.strip() for p in out.strip().split(",")]
    if len(parts) < 4:
        raise ValueError(f"nvidia-smi returned {len(parts)} fields, expected >=4: {out!r}")

    def num(text: str) -> float | None:
        try:
            return float(text)
        except ValueError:
            return None

    reading.gpu_temp_c = num(parts[0])
    reading.gpu_util_pct = num(parts[1])
    reading.gpu_mem_used_mb = num(parts[2])
    reading.gpu_mem_total_mb = num(parts[3])
    return reading


def read_reading(timeout: float = 6.0) -> Reading:
    """读 GPU（nvidia-smi）+ CPU（psutil）。任何一步失败都只写 notes，不抛。"""
    reading = Reading()

    exe = shutil.which("nvidia-smi")
    if exe is None:
        reading.notes.append("nvidia-smi not found: GPU temperature unknown")
    else:
        query = "temperature.gpu,utilization.gpu,memory.used,memory.total"
        try:
            proc = subprocess.run(
                [exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, encoding="utf-8", timeout=timeout, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:  # pragma: no cover - host specific
            reading.notes.append(f"nvidia-smi failed: {exc}")
        else:
            if proc.returncode != 0 or not proc.stdout.strip():
                reading.notes.append(
                    f"nvidia-smi rc={proc.returncode}: {(proc.stderr or '').strip()[:120]}"
                )
            else:
                try:
                    reading = _parse_nvidia_smi(proc.stdout.splitlines()[0])
                except ValueError as exc:  # pragma: no cover - host specific
                    reading.notes.append(str(exc))

    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is a hard dependency in practice
        reading.notes.append("psutil not available: CPU load unknown")
        return reading

    try:
        reading.cpu_load_pct = float(psutil.cpu_percent(interval=0.3))
    except Exception as exc:  # pragma: no cover - host specific
        reading.notes.append(f"psutil.cpu_percent failed: {exc}")

    getter = getattr(psutil, "sensors_temperatures", None)
    if getter is not None:
        try:
            temps = getter() or {}
        except Exception as exc:  # pragma: no cover - host specific
            reading.notes.append(f"psutil.sensors_temperatures failed: {exc}")
        else:
            hottest = None
            for entries in temps.values():
                for entry in entries:
                    current = getattr(entry, "current", None)
                    if current is not None and (hottest is None or current > hottest):
                        hottest = float(current)
            reading.cpu_temp_c = hottest
    if reading.cpu_temp_c is None:
        reading.notes.append("CPU temperature not exposed by this platform")
    return reading


def thermal_verdict(reading: Reading, limits: Limits | None = None) -> tuple[int, list[str], list[str]]:
    """纯函数：返回 (exit_code, reasons, suggestions)。0 PASS / 1 WARN / 2 BLOCK。"""
    limits = limits or Limits()
    reasons: list[str] = []
    suggestions: list[str] = []
    code = 0

    def bump(level: int) -> None:
        nonlocal code
        code = max(code, level)

    if reading.gpu_temp_c is not None:
        if reading.gpu_temp_c >= limits.gpu_block_c:
            bump(2)
            reasons.append(
                f"GPU is {reading.gpu_temp_c:.0f}°C (>= block {limits.gpu_block_c:.0f}°C): "
                "a long leg now would cook the card and throttle"
            )
            suggestions.append(
                "wait for it to cool below "
                f"{limits.gpu_warn_c:.0f}°C, and run a SMALLER case (fewer cells / shorter endTime)"
            )
        elif reading.gpu_temp_c >= limits.gpu_warn_c:
            bump(1)
            reasons.append(
                f"GPU is {reading.gpu_temp_c:.0f}°C (>= warn {limits.gpu_warn_c:.0f}°C)"
            )
            suggestions.append("prefer a smaller case; avoid running two GPU legs at once")
    else:
        bump(1)
        reasons.append("GPU temperature could not be read: not proven cool")

    if reading.cpu_temp_c is not None:
        if reading.cpu_temp_c >= limits.cpu_block_c:
            bump(2)
            reasons.append(
                f"CPU is {reading.cpu_temp_c:.0f}°C (>= block {limits.cpu_block_c:.0f}°C)"
            )
        elif reading.cpu_temp_c >= limits.cpu_warn_c:
            bump(1)
            reasons.append(f"CPU is {reading.cpu_temp_c:.0f}°C (>= warn {limits.cpu_warn_c:.0f}°C)")

    if reading.gpu_util_pct is not None and reading.gpu_util_pct >= limits.busy_util_pct:
        bump(1)
        reasons.append(
            f"GPU is already {reading.gpu_util_pct:.0f}% busy before this leg starts: "
            "another leg is running and both will slow down"
        )
        suggestions.append("serialise legs: let the running one finish, or use a smaller case")

    if reading.cpu_load_pct is not None and reading.cpu_load_pct >= 85.0:
        bump(1)
        reasons.append(f"CPU load is already {reading.cpu_load_pct:.0f}% before this leg starts")

    if code == 0:
        reasons.append(f"thermal headroom OK ({reading.summary()})")
    for note in reading.notes:
        reasons.append(f"note: {note}")
    return code, reasons, suggestions


#: 运行期看门狗的采样周期 [s]。一次 `read_reading()` 是 30-60 ms 的子进程，30 s 一次可以忽略；
#: 更密没有意义（GPU 热时间常数是十秒级），更疏会放过一次几度的爬升。
WATCH_INTERVAL_S = 30.0


class ThermalWatchdog:
    """运行**中**的温度看门狗：把 preflight 的一次性判断变成每 30 s 的判断。

    为什么要有（2026-11-14 现场）：preflight 只在腿启动前读一次温度，而实际事故是
    「GPU 腿跑到 t=29 s 时，同机另一条 CPU 腿把机箱温度顶到 85 °C」——启动时 45 °C 完全
    合规。人手 `nvidia-smi` 轮询不现实（要让进程自己停），所以把判据搬进运行循环：
    超过 `Limits.gpu_block_c` / `cpu_block_c` 就让 `Runner` 正常收尾（采样已落盘、退出码非 0），
    而不是等用户来 kill（kill 会丢掉正在累积的台账）。

    读不到传感器时**不**停（`None` 不是热）——与 preflight 的「读不到 ⇒ WARN」一致：
    运行期没有用户可问，误停比漏停贵。
    """

    def __init__(self, limits: Limits | None = None, interval_s: float = WATCH_INTERVAL_S,
                 reader=read_reading, clock=None) -> None:
        self._limits = limits or Limits()
        self._interval_s = float(interval_s)
        self._reader = reader
        self._clock = clock
        self._last_s: float | None = None
        self.trips: list[str] = []

    def _now(self) -> float:
        if self._clock is not None:
            return float(self._clock())
        import time

        return time.monotonic()

    def poll(self) -> str | None:
        """到了采样时刻就读一次；返回停止原因（`None` = 继续跑）。"""
        now = self._now()
        if self._last_s is not None and now - self._last_s < self._interval_s:
            return None
        self._last_s = now
        reading = self._reader()
        gpu, cpu = reading.gpu_temp_c, reading.cpu_temp_c
        reason = None
        if gpu is not None and gpu >= self._limits.gpu_block_c:
            reason = (
                f"GPU reached {gpu:.0f}°C (block {self._limits.gpu_block_c:.0f}°C) while this leg "
                "was running: stopping instead of cooking the card "
                "(is another leg sharing the machine?)"
            )
        elif cpu is not None and cpu >= self._limits.cpu_block_c:
            reason = (
                f"CPU reached {cpu:.0f}°C (block {self._limits.cpu_block_c:.0f}°C) while this leg "
                "was running"
            )
        if reason is not None:
            self.trips.append(reason)
        return reason
