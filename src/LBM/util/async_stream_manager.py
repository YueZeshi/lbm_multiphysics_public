"""Async stream manager: overlap kernels with data transfers via CUDA streams.

Role: pool streams, track per-kernel stream assignment, synchronize at output
and checkpoint. CPU execution and any failure path fall back to direct (sync)
launch, so `enabled` defaults to False.
Callers: solver step orchestration when streamed execution is requested.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import taichi as ti


@dataclass
class StreamConfig:

    enabled: bool = False  # Default disabled for safety
    num_streams: int = 2
    threshold_speedup: float = 1.1

    flow_stream: str = "flow"
    scalar_stream: str = "scalar"
    output_stream: str = "output"

    @classmethod
    def from_dict(cls, config: dict) -> 'StreamConfig':
        return cls(
            enabled=config.get('enabled', False),
            num_streams=config.get('num_streams', 2),
            threshold_speedup=config.get('threshold_speedup', 1.1)
        )


class AsyncStreamManager:
    """
    Manages CUDA streams for asynchronous kernel execution.

    Pools worker streams, tracks dependencies, and synchronizes at critical
    points; degrades to direct execution if async fails.
    """

    def __init__(self, config: Optional[StreamConfig] = None):
        self.config = config or StreamConfig(enabled=False)

        self._streams: Dict[str, Any] = {}
        self._stream_handles: Dict[int, Any] = {}

        self._kernel_stream_map: Dict[str, str] = {}

        self._performance_metrics: Dict[str, float] = {}

        self._error_state: bool = False
        self._last_error: Optional[str] = None

        if self.config.enabled:
            self._initialize_streams()

    def _initialize_streams(self):
        if not hasattr(ti, 'cuda') or not self.config.enabled:
            return

        try:
            self._streams['main'] = ti.cuda.create_stream()

            for i in range(min(self.config.num_streams, 4)):
                stream_name = f"worker_{i}"
                self._streams[stream_name] = ti.cuda.create_stream()

            self._register_kernel_stream('step_ab_fluid', 'worker_0')
            self._register_kernel_stream('step_aa_local_reverse', 'worker_0')
            self._register_kernel_stream('step_aa_neighbor_scatter', 'worker_1')
            self._register_kernel_stream('reset_scalar_G', 'worker_1')
            self._register_kernel_stream('step_ab_scalar_sources', 'worker_2')

            print(f"[AsyncStreamManager] Initialized {len(self._streams)} CUDA streams")

        except Exception as e:
            self._enable_async = False
            self._error_state = True
            self._last_error = f"Failed to initialize streams: {e}"
            print(f"[AsyncStreamManager] ERROR: {e}")

    def register_kernel_stream(self, kernel_name: str, stream_name: str):
        if stream_name not in self._streams:
            raise ValueError(f"Stream '{stream_name}' not found in registered streams")

        self._kernel_stream_map[kernel_name] = stream_name

    def get_stream(self, stream_name: str):
        if not self.config.enabled:
            return None

        if stream_name not in self._streams:
            raise ValueError(f"Unknown stream: {stream_name}")

        return self._streams[stream_name]

    def run_on_stream(self, kernel_func: Callable, args: tuple,
                      stream_name: str, *extra_args):
        if not self.config.enabled or self._error_state:
            return kernel_func(*args, *extra_args)

        if stream_name not in self._streams:
            raise ValueError(f"Stream '{stream_name}' not available")

        stream = self._streams[stream_name]

        with stream:
            result = kernel_func(*args, *extra_args)

        return result

    def synchronize(self):
        if not self.config.enabled:
            return

        try:
            ti.cuda.synchronize_stream(self._streams['main'])
        except Exception as e:
            print(f"[AsyncStreamManager] Sync error: {e}")
            self._error_state = True

    def record_event(self, event: ti.eventproxy.Event, stream_name: str):
        if not self.config.enabled:
            return

        stream = self._streams.get(stream_name)
        if stream:
            event.record(stream)

    def wait_for(self, event: ti.eventproxy.Event):
        event.block()

    def enable(self):
        self.config.enabled = True
        self._initialize_streams()

    def disable(self):
        self.config.enabled = False
        self._error_state = False
        print("[AsyncStreamManager] Disabled")

    @property
    def is_enabled(self) -> bool:
        return self.config.enabled and not self._error_state

    @property
    def has_error(self) -> bool:
        return self._error_state

    def clear_error(self):
        self._error_state = False
        self._streams.clear()
        if self.config.enabled:
            self._initialize_streams()
