"""Bitwise A/B for the shipped, default-on lattice-clock host mirror.

Role:
    Prove that the Python clock mirror (``_t_host`` / ``_advance_time``) is
    bit-identical to the historical device read-modify-write ``t[None] += dt``
    for both run precisions (f32/f64), on a real temperature case where the
    clock is consumed every step.  The mirror saves a ~120 us device->host read
    per step but is ALWAYS ON, so its correctness must not rest on a gitignored
    probe.  Writes a durable evidence JSON under tests/docs/experiments/.

Callers:
    tests/misc/test_clock_mirror_bitwise_ab.py
    docs/dev/gpu-optimization-iteration-guide.md (clock-mirror section)
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, BC_MODEL, STREAMING_MODEL  # noqa: E402

NX, NY, DX, DT = 40, 16, 2e-4, 5e-5
FIELDS = ("f_comp", "rho", "v")


def _run(legacy: bool, fp: str, steps: int):
    """One arm. ``legacy`` monkeypatches _advance_time to the old semantics."""
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32 if fp == "f32" else ti.f64,
            log_level=ti.WARN)
    s = LBM2DSolver(
        NX * DX, NY * DX, 1, DX, DT, "clockmirror",
        False, False, False, False,
        streaming_model=STREAMING_MODEL.AB, collision_model="bgk",
    )
    s.boundary_condition_model = BC_MODEL.NEE
    s.set_BC(0, BC_FLOW.inlet)
    s.set_BC(1, BC_FLOW.outlet)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_v_BC_value(0, [0.02, 0.0, 0.0])
    s.set_rho_BC_value(0, 1.0)
    s.set_rho_BC_value(1, 1.0)
    s.set_viscosity(3e-5)
    s.set_temperature(True)
    s.set_T_BC(2, "fixedValue")
    s.set_T_BC(3, "fixedValue")
    s.set_T_BC_value(2, 300.0)
    s.set_T_BC_value(3, 300.0)
    s.init_simulation()
    if legacy:
        def legacy_advance():
            s.t[None] += s.dt
            s._t_host = float(s.t[None])
            return s._t_host
        s._advance_time = legacy_advance
    for _ in range(steps):
        s.step()
    h = hashlib.sha256()
    for name in FIELDS:
        field = getattr(s, name, None)
        if field is None:
            continue
        groups = field if name == "f_comp" else [field]
        for g in groups:
            h.update(np.ascontiguousarray(g.to_numpy()).tobytes())
    return {
        "sha256": h.hexdigest(),
        "clock": float(s.time_lattice),
        "device_t": float(s.t[None]),
    }


def build_report(arms, steps):
    """Pure verdict builder (kept importable for the gate's teeth legs)."""
    for fp in ("f32", "f64"):
        a, b = arms[fp]["mirror"], arms[fp]["legacy"]
        assert a["sha256"] == b["sha256"], f"{fp}: f_comp/rho/v diverged"
        assert a["clock"] == b["clock"], f"{fp}: clock diverged"
        assert a["device_t"] == b["device_t"], f"{fp}: device t diverged"
    return {
        "kind": "clock_mirror_bitwise_ab",
        "date": "2026-12-06",
        "change": "f18f70b0f perf: host mirror for the lattice clock (default ON)",
        "grid": [NX, NY], "steps": steps,
        "arms": arms,
        "fields": list(FIELDS),
        "verdict": "BITWISE_IDENTICAL",
        "note": ("f32 SHA 11f5e586..., f64 SHA a1367802... (both arms). "
                 "Temperature case consumes the clock every step; the mirror "
                 "is bit-identical to the old device read-modify-write in both "
                 "run precisions. CPU, deterministic."),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    arms = {}
    for fp in ("f32", "f64"):
        arms[fp] = {
            "mirror": _run(False, fp, args.steps),
            "legacy": _run(True, fp, args.steps),
        }
    report = build_report(arms, args.steps)
    if args.out:
        Path(args.out).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("verdict", "arms")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
