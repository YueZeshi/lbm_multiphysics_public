"""Role: diagnose an `outputControl.vtk.interval` that can never write a second frame.

Callers: `src/LBM/app.py::load_time_and_output_control` (logs the advice at ERROR level);
`tests/misc/test_vtk_interval_cadence.py` (semantics + teeth).

The口径 of `outputControl.vtk.interval` is PHYSICAL seconds — the runner converts it with
`exportInterval = int(interval / lb.dt)` and writes only on `tLattice % exportInterval == 0`.
A value inherited from the dt=1 era (10000/20000/100000) is therefore 10^4..10^5 *seconds*:
longer than the whole run on any DT<=1e-3 leg, so the leg writes exactly one field (step 0)
and looks as if VTK were disabled. That cost this repo one irreproducible campaign
(AGENTS R53), so the mistake is now reported with a concrete replacement value instead of
being silently absorbed.

Allowed by construction (neither is reported):
  * `interval <= run_seconds`             — a real frame series;
  * `interval >= VTK_INTERVAL_SUPPRESSION`— explicit "this leg writes no frames" (the
    corpus convention also honoured by `scripts/experiments/fix_vtk_interval_cadence.py`
    and gated by `tests/misc/test_vtk_interval_cadence.py`).

Zero Taichi; pure Python so the check is unit-testable without a solver.
"""

from __future__ import annotations

from ..util.constant import VTK_INTERVAL_SUPPRESSION

__all__ = ["VTK_INTERVAL_SUPPRESSION", "vtk_cadence_advice"]


def vtk_cadence_advice(
    interval: float, run_seconds: float, dt: float
) -> str | None:
    """Return an actionable hint when the cadence is a unit mistake, else ``None``.

    `interval` and `run_seconds` are physical seconds, `dt` is the lattice time step
    (seconds). A run of non-positive length (a `--check-config` style load without
    `timeControl.endTime`) is not judged.
    """
    if run_seconds <= 0 or interval <= 0:
        return None
    if interval <= run_seconds or interval >= VTK_INTERVAL_SUPPRESSION:
        return None
    frames = int(run_seconds // interval) + 1
    suggested = max(run_seconds / 10.0, dt)
    return (
        f"outputControl.vtk.interval = {interval:g} is in SECONDS but this run is only "
        f"{run_seconds:g} s long: it would write {frames} frame(s) (step 0 only). "
        f"Set it to <= {run_seconds:g} s to get a frame series "
        f"(endTime/10 = {suggested:.6g} s gives 11 fields), or set "
        f"{VTK_INTERVAL_SUPPRESSION:g} to declare that this leg intentionally writes no "
        f"frames. Repair a whole tree with "
        f"`scripts/experiments/fix_vtk_interval_cadence.py`."
    )
