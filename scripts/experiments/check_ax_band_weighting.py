"""Check that ``radiationProperties.bandVolumeWeighting: solid`` is honoured on the ax band book.

Role:
    Evidence probe for defect ⑦ / AGENTS L17.  The ax axisymmetric band book used to take the
    analytic ``band_cell_integrals`` branch unconditionally (``src/LBM/app.py``), which reconciles
    the cell integral to PLIC occupancy and ignores ``bandVolumeWeighting`` -- 65.21 % of the band
    power landed in the first 1.25 mm against an analytic 86.75 %.  Since 2026-11-03 an explicit
    ``volume_weighting='solid'`` opts OUT of that branch and uses the solid-volume continuous book
    (the same arithmetic as the 3D book), so the two formats' deposit profiles can be aligned by
    configuration for the A/B.

Callers:
    Manual (experiment evidence); referenced by
    ``tests/docs/experiments/park6_3d_2026-11-01/README.md`` §4 defect ⑦ and
    ``docs/devlog/2026-11/2026-11-03.md``.

Usage::

    .venv/Scripts/python.exe scripts/experiments/check_ax_band_weighting.py \
        --ax configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_narrow.yaml

Exit 0 = the field CHANGED (key honoured, as expected); exit 1 = the field is bitwise unchanged
(the analytic branch swallowed the key again -- L17 becomes non-configurable again);
exit 2 = the case could not be assembled.
"""

from __future__ import annotations

import argparse
import copy
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from LBM.config import load_config  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402


class _SilentLog:
    """Minimal logger accepted by ``SimulationRunner``."""

    def info(self, *args, **kwargs) -> None:
        pass

    def warning(self, *args, **kwargs) -> None:
        pass


def radiation_surface(cfg: dict) -> np.ndarray:
    """Assemble the case (no time stepping) and return the band field as numpy."""
    runner = SimulationRunner(copy.deepcopy(cfg), _SilentLog())
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    return np.array(runner.lb.TS.radiation_surface.to_numpy(), dtype=np.float64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ax", required=True, help="ax case yaml (analytic band path)")
    parser.add_argument("--key", default="solid", help="bandVolumeWeighting value to inject")
    args = parser.parse_args(argv)

    try:
        base_cfg = load_config(args.ax, plain=True)
        base_cfg.setdefault("basic", {})["arch"] = "cpu"
        control_cfg = copy.deepcopy(base_cfg)
        control_cfg.setdefault("radiationProperties", {})["bandVolumeWeighting"] = args.key
        base = radiation_surface(base_cfg)
        control = radiation_surface(control_cfg)
    except Exception as exc:  # noqa: BLE001 - probe: report and exit 2
        print(f"could not assemble the case: {type(exc).__name__}: {exc}")
        return 2

    delta = float(np.max(np.abs(base - control))) if base.size == control.size else float("inf")
    rel = delta / max(float(np.max(np.abs(base))), 1e-30)
    print(f"cells={base.size}")
    print(f"sum(base)={base.sum():.12e} sum(control)={control.sum():.12e}")
    print(f"max|Δ|={delta:.3e}  rel={rel:.3e}")
    if delta > 0.0:
        print(f"VERDICT: bandVolumeWeighting={args.key!r} IS honoured on the ax band book")
        return 0
    print(f"VERDICT: bandVolumeWeighting={args.key!r} is INERT again (analytic branch swallowed it)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
