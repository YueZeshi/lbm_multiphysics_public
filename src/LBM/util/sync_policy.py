"""Role: opt-in host/device synchronization cadence for LBM step loops.
Callers: LBM2D/_evolution.py:step() (2D first); 3D/ax may opt in later after their own gates.

`LBM_STEP_SYNC_INTERVAL` (default 1) records how often `ti.sync()` is issued after a
step: 1 = the historical every-step sync, N > 1 = every N steps, 0 = never (the
caller must sync before reading fields on the host). It is read once at import.
Values outside 0..100000 fail loudly (CONTRIBUTING.md R16); no silent fallback.
"""

import os

_RAW = os.environ.get("LBM_STEP_SYNC_INTERVAL", "1")
try:
    STEP_SYNC_INTERVAL = int(_RAW)
except ValueError as error:
    raise ValueError(
        f"LBM_STEP_SYNC_INTERVAL must be an integer in 0..100000, got {_RAW!r}"
    ) from error
if not 0 <= STEP_SYNC_INTERVAL <= 100000:
    raise ValueError(
        f"LBM_STEP_SYNC_INTERVAL must be an integer in 0..100000, got {STEP_SYNC_INTERVAL}"
    )


class StepSyncTicker:
    """One counter per solver instance: interleaved solvers must not shift each
    other's sync cadence. Only affects launch/sync cadence, never physics.

    Constructing this in the solver ``__init__`` keeps the counter local; the old
    class-level counter made solver A sync every 2*N of its own steps when N
    solvers were stepped alternately with interval=N (a usability defect).
    """

    def __init__(self) -> None:
        self.tick = 0

    def due(self, interval: int) -> bool:
        self.tick += 1
        return interval > 0 and (self.tick - 1) % interval == 0
