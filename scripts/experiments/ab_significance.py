"""Decide whether a wall-clock A/B speedup resolves above its noise floor.

Role:
    A wall-clock A/B on a host-bound kernel can swing several percent with NO
    code change. On this host an identical-tree control of the ax loop-merge
    probe gave speedup 0.9259 (a 7.4% swing); two real runs gave 1.0668 and
    1.0064, both inside that band. Crediting either would be cherry-picking.
    This tool encodes the rule: a speedup is RESOLVED only when every real run
    sits on the same side of 1.0 AND the smallest real effect exceeds ``k``
    times the largest identical-tree control's deviation from 1.0. Pure stdlib,
    no Taichi / no GPU, so it is gateable on synthetic data.

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (GPU on-site measurement rules);
    tests/misc/test_ab_significance.py.

Why:
    Every harness dial (thermal, GpuWatch foreign PID, post-arm idle, liveness)
    watches the GPU. None watches host-CPU contention, which is exactly what
    corrupts a host-bound wall-clock ratio. The noise-floor control is the
    measurement that closes that blind spot, and this is its verdict rule.
"""
from __future__ import annotations

import math

MIN_NOISE = 0.01  # a control that lands exactly on 1.0 still gets a 1% band


def _finite_positive(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def assess(real_speedups, control_speedups, k=1.5):
    """Return a RESOLVED / UNRESOLVED / INVALID verdict dict.

    ``real_speedups``: speeds from the actual before/after A/B (>=1 value).
    ``control_speedups``: speeds from identical-tree control runs (>=1 value).
    ``k``: how many noise bands a real effect must clear (default 1.5).

    NEVER returns a speedup as "faster" or "slower" on its own -- it only says
    whether the effect is distinguishable from measurement noise, because that
    is the only question a noisy wall-clock ratio can honestly answer.
    """
    reals = list(real_speedups or [])
    controls = list(control_speedups or [])
    if not reals or not controls:
        return {"verdict": "INVALID", "reason": "need >=1 real and >=1 control"}
    if not all(_finite_positive(x) for x in reals + controls):
        return {"verdict": "INVALID", "reason": "non-finite or non-positive input"}
    if not isinstance(k, (int, float)) or isinstance(k, bool) or not math.isfinite(k) or k <= 0:
        return {"verdict": "INVALID", "reason": "k must be finite > 0"}

    noise = max(MIN_NOISE, max(abs(c - 1.0) for c in controls))
    effects = [r - 1.0 for r in reals]
    all_above = all(e > 0 for e in effects)
    all_below = all(e < 0 for e in effects)
    same_side = all_above or all_below
    smallest = min(abs(e) for e in effects)
    resolved = same_side and smallest > k * noise
    return {
        "verdict": "RESOLVED" if resolved else "UNRESOLVED",
        "noise_floor": round(noise, 6),
        "k": k,
        "required_effect": round(k * noise, 6),
        "smallest_real_effect": round(smallest, 6),
        "same_side": same_side,
        "direction": "faster" if all_above else ("slower" if all_below else "mixed"),
        "reals": [round(r, 6) for r in reals],
        "controls": [round(c, 6) for c in controls],
    }
