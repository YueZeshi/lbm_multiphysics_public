"""Sync-call reduction: batched barriers around Taichi steps."""
from __future__ import annotations

import taichi as ti


class SyncBatchManager:
    """Manages synchronous barriers to minimize overhead."""

    def __init__(self, enable_async=False):
        self._pending_sync = False
        self._enable_async = enable_async
        self._cuda_stream = None

        if enable_async and hasattr(ti, 'cuda'):
            try:
                self._cuda_stream = ti.cuda.create_stream()
            except Exception:
                self._enable_async = False

    def mark_need_sync(self):
        self._pending_sync = True

    def flush(self):
        if self._pending_sync:
            ti.sync()
            self._pending_sync = False

    def get_stream(self):
        return self._cuda_stream

    @property
    def can_use_async(self) -> bool:
        return self._enable_async
