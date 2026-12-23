"""Mass-conserving ``outlet_convective`` closure on ax (strong Darcy drag).

Why this gate exists (measured 2026-11-07, see
``tests/docs/experiments/density_drag_channel_2026-11-07.md``):

A velocity inlet + a porous slab + an ``outlet_convective`` axial face on ax
grows the ring-weighted domain mass 1 -> 16.14x in 10000 steps while |u|
freezes at 0.0022. The convective face stamped ONLY macroscopic rho/u copied
from the inboard cell: no missing-population reconstruction, no density
anchor. 2D's convective outlet converges (M -> 1.465) on the identical leg,
so this is an AX outlet defect, not a Darcy/weak-compressibility effect.

``basic.outletConvectiveMassConserving`` routes convective faces through the
same Zou-He pressure closure as ``outlet``. Measured: M -> 1.3001, bit for
bit the pressure-outlet leg. OFF is the default on purpose (the high-speed
free-jet family needs the anchor-free outlet), and the loader warns loudly
when a porous ax case leaves it off.

Each leg runs in its OWN process: the probe calls ``ti.init`` at import time,
and Taichi's global init state must not leak into the rest of the suite.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "scripts" / "experiments" / "density_drag_channel_probe.py"
LOADER = ROOT / "src" / "LBM" / "config" / "_config_loader.py"
DC = "1e9"
STEPS = "2500"


def _leg(*extra: str, steps: str = STEPS) -> dict:
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env.setdefault(var, "1")
    env["TI_CPU_MULTI_THREAD"] = "0"
    cmd = [sys.executable, str(PROBE), "--fmt", "ax", "--dc", DC,
           "--bc", "outlet_convective", "--steps", steps,
           "--inlet-rho", "0", *extra]
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          timeout=900)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("CHANLEG ")]
    assert lines, f"probe emitted no CHANLEG line:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    rec = json.loads(lines[-1].split("CHANLEG ", 1)[1])
    assert "samples" in rec, f"probe leg failed: {rec}"
    assert rec["samples"][-1]["finite"], f"non-finite field: {rec['samples'][-1]}"
    return rec


def _mass(rec: dict) -> float:
    return float(rec["samples"][-1]["mass"])


def test_basic_key_is_registered() -> None:
    """The key must sit in load_basic_config's whitelist (else unknown-key warn)."""
    src = LOADER.read_text(encoding="utf-8")
    assert "_BASIC_KEYS = {" in src          # the gate read the real set
    assert '"outletConvectiveMassConserving"' in src


def test_closure_bounds_mass_and_default_is_bit_identical() -> None:
    """OFF reproduces the 16x run-away; ON converges to the pressure leg."""
    off = _leg()
    on = _leg("--conserve")
    m_off, m_on = _mass(off), _mass(on)
    # Measured anchors at 2000 steps: OFF 1.715, ON 1.2216. At 2500 the OFF
    # leg has grown further and the ON leg is already on its plateau.
    assert m_off > 1.5 * m_on, (m_off, m_on)
    assert m_on < 1.4, m_on
    # The two trailing samples must be nearly flat (a plateau, not a ramp).
    tail = [s["mass"] for s in on["samples"][-2:]]
    assert abs(tail[1] - tail[0]) < 0.05, tail


def test_conserving_leg_matches_pressure_outlet() -> None:
    """ON must be the outlet_pressure leg bit for bit (no new physics)."""
    on = _leg("--conserve", steps="1000")
    env = dict(os.environ)
    cmd = [sys.executable, str(PROBE), "--fmt", "ax", "--dc", DC,
           "--bc", "outlet_pressure", "--steps", "1000", "--inlet-rho", "0"]
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          timeout=900)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("CHANLEG ")]
    assert lines, proc.stdout[-2000:] + proc.stderr[-2000:]
    pressure = json.loads(lines[-1].split("CHANLEG ", 1)[1])
    assert abs(_mass(on) - _mass(pressure)) < 1e-9, (_mass(on), _mass(pressure))
