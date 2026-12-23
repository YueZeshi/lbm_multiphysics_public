"""Clean-pipe Poiseuille gates: the flow kernel is healthy, the BCs are not.

Companion to ``tests/docs/experiments/poiseuille_health_2026-11-07.md``.

Two independent facts are pinned here:

1. On the ``SimulationRunner`` config path, a CLEAN axisymmetric pipe
   (velocity inlet + pressure outlet, NO porous media) converges to the
   analytic Hagen-Poiseuille parabola: R^2 >= 0.999, u_max / (2*bulk) ~= 1,
   inlet/outlet flux balanced, and domain mass bounded.
2. ``outlet_convective`` with the default OFF grows the domain mass WITHOUT
   any Darcy drag at all (1 -> 1.178 at 4000 steps, -> 3.044 at 30000),
   while ``basic.outletConvectiveMassConserving: true`` is bit identical to
   ``outlet_pressure``. The older gate in
   ``test_ax_outlet_convective_mass.py`` only covers the strong-Darcy leg.

Each probe runs in its own process because ``ti.init`` is global state.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "scripts" / "experiments" / "poiseuille_health_probe.py"
STEPS = "4000"


@lru_cache(maxsize=1)
def _gate() -> tuple[dict, ...]:
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env.setdefault(var, "1")
    env["TI_CPU_MULTI_THREAD"] = "0"
    proc = subprocess.run(
        [sys.executable, str(PROBE), "--matrix", "gate", "--steps", STEPS],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=900,
    )
    lines = [ln for ln in proc.stdout.splitlines()
             if ln.startswith("POILEG ")]
    assert len(lines) == 3, (
        f"expected 3 gate legs, got {len(lines)}:\n"
        f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    )
    recs = [json.loads(ln.split("POILEG ", 1)[1]) for ln in lines]
    assert all("error" not in r and "samples" in r for r in recs), recs
    assert all(r["samples"][-1]["finite"] for r in recs), "non-finite field"
    return tuple(recs)


def _by_bc(recs: tuple[dict, ...], bc: str, conserve: bool = False) -> dict:
    return next(r for r in recs if r["bc"] == bc and r["conserve"] == conserve)


def test_clean_pressure_outlet_is_hagen_poiseuille() -> None:
    """No porous media: analytic parabola, bounded mass, balanced flux."""
    rec = _by_bc(_gate(), "outlet_pressure")
    s = rec["samples"][-1]
    assert rec["porous"] == "off"
    assert s["step"] == int(STEPS)
    assert s["r2"] >= 0.999, s["r2"]
    assert abs(s["umax_over_bulk"] - 1.0) < 0.02, s["umax_over_bulk"]
    assert abs(s["q_ratio"] - 1.0) < 0.02, s["q_ratio"]
    assert 0.98 < s["mass"] < 1.03, s["mass"]


def test_convective_outlet_drifts_even_without_porous_media() -> None:
    """The secular mass growth is an AX outlet defect, NOT a Darcy effect."""
    recs = _gate()
    off = _by_bc(recs, "outlet_convective", conserve=False)
    on = _by_bc(recs, "outlet_convective", conserve=True)
    p = _by_bc(recs, "outlet_pressure")
    assert off["porous"] == "off" and on["porous"] == "off"
    m_off = off["samples"][-1]["mass"]
    m_on = on["samples"][-1]["mass"]
    # Measured at 4000 steps: OFF 1.1778, ON / pressure 1.0052.
    assert m_off > 1.10 * m_on, (m_off, m_on)
    assert m_on < 1.05, m_on
    assert abs(m_on - p["samples"][-1]["mass"]) < 1e-9, "must be bit identical"
    # OFF is still ramping, ON is already flat.
    tail_off = [s["mass"] for s in off["samples"][-2:]]
    tail_on = [s["mass"] for s in on["samples"][-2:]]
    assert tail_off[1] - tail_off[0] > 0.05, tail_off
    assert abs(tail_on[1] - tail_on[0]) < 0.01, tail_on
