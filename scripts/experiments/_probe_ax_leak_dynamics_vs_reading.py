r"""Probe: does the ax TS inventory leak live in the DYNAMICS (ΣH drift)
or in the RECOVERY READING (Σ r·fl(ΣH/r) bias)?

``_probe_ax_cyl_conservation.py`` measured the drift of the macro reading
Σ_i r_i·TS_S_i = +5.89e-3 over 100876 steps (linear, 5.8e-8/step).  The macro
is recovered as ``TS_S = ΣG·fl(1/r)`` and re-imported into the distribution by
the TS snap ``H *= fl(r·TS_S/ΣH)``.  ``r·fl(1/r) = 1+η`` with η fixed PER CELL
(up to ~1 ulp), so a reading bias can masquerade as a leak -- and vice versa.

This probe tracks, on the SAME run as the oracle:

  1. ``I_H``  -- the TRUE volumetric inventory Σ_{i,j,q} TS_g_comp[q][i,j]
     (post-swap: the exact state the next step collides).  Conserved by
     construction if streaming+booking+collision are exact.
  2. ``I_S``  -- the macro reading Σ_i r_i·TS_S_i (what the earlier probe
     measured), in the same z-averaged units.

Outcomes:
  * I_H constant, I_S drifting  -> a READING artifact (fl(1/r) bias), the
    dynamics are conservative; the fix belongs in the recovery/snap round
    trip, not the collision.
  * I_H drifting like I_S      -> a real dynamics leak (collision rounding /
    snap import); the fix belongs in the collide/snap.
  * I_H drifting differently   -> mixed; the decomposition below splits it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import taichi as ti

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ax_ts_effective_diffusivity_probe import build  # noqa: E402
from ax_ts_radial_operator_oracle import (  # noqa: E402
    DT,
    DX,
    J0_ROOT,
    NR,
    NZ,
    j0,
)


def main() -> int:
    ti.init(arch=ti.cpu)
    d_lu = 2.168e-7 * DT / DX**2
    fo = 0.12
    s, _ = build(NR, NZ, DX, DT, d_lu)
    nr, nz = s.nr, s.nz
    R = nr * DX
    rc = (np.arange(nr) + 0.5) * DX
    t_end = fo * R * R / (d_lu * DX * DX / DT)
    n_steps = int(round(t_end / DT))
    init = 0.1 + 0.05 * j0(J0_ROOT * rc / R)
    grid = np.tile(init[:, None], (1, nz)).astype(np.float32)
    s.init_field(s.TS_S, 0.0)
    s.TS_S.from_numpy(grid)
    s.init_field(s.TF_S, 0.0)
    s.TF_S.from_numpy(grid)
    s.init_simulation()

    def read_H():
        """True volumetric TS inventory: Σ over cells and slots of g_comp."""
        tot = 0.0
        for q in range(5):
            tot += float(np.sum(s.TS_g_comp[q].to_numpy(), dtype=np.float64))
        return tot

    def read_S():
        """Macro reading in z-averaged units (the earlier probe's metric)."""
        prof = s.TS_S.to_numpy().mean(axis=1).astype(np.float64)
        return float(np.dot(rc, prof))

    # per-cell snap diagnostics: how big is ΣH vs r·TS_S at the START of a
    # step (i.e. right after the previous swap)?
    def read_mismatch():
        """Σ_{ij} |Σ_q g_comp[q] − r·TS_S| / Σ r·TS_S (pre-snap state)."""
        ts = s.TS_S.to_numpy().astype(np.float64)
        h = np.zeros_like(ts)
        for q in range(5):
            h += s.TS_g_comp[q].to_numpy().astype(np.float64)
        rr = np.repeat(rc[:, None], nz, axis=1)
        num = float(np.abs(h - rr * ts).sum())
        den = float((rr * ts).sum())
        return num / max(den, 1e-30)

    I_H0 = read_H()
    I_S0 = read_S()
    print(f"config: D_lu={d_lu:.4e} nr={nr} R={R*1e3:.2f}mm steps={n_steps}")
    print(f"init: I_H={I_H0:.9e}  I_S={I_S0:.9e}  (I_H/nz={I_H0/nz:.9e})")
    print()
    rows = []
    every = max(1, n_steps // 20)
    for step in range(1, n_steps + 1):
        s.step()
        if step % every == 0 or step == n_steps:
            ih = read_H()
            is_ = read_S()
            mm = read_mismatch()
            rows.append((step, ih, is_, mm))
            print(f"step {step:6d}  I_H/I_H0 {ih/I_H0-1:+.6e}   "
                  f"I_S/I_S0 {is_/I_S0-1:+.6e}   pre-snap mismatch {mm:.3e}")
    print()
    # linear fits (through the origin-ish: use the last point for the rate,
    # and a 2-point slope check for linearity)
    st = np.array([r[0] for r in rows], dtype=float)
    dh = np.array([r[1] / I_H0 - 1.0 for r in rows])
    ds = np.array([r[2] / I_S0 - 1.0 for r in rows])
    for name, d in (("I_H (true dynamics)", dh), ("I_S (macro reading)", ds)):
        rate = d[-1] / st[-1]
        # linearity: ratio of the last drift to 4x-earlier drift vs 4x steps
        i4 = len(st) // 4
        lin = (d[-1] / d[i4]) / (st[-1] / st[i4]) if d[i4] != 0 else float("nan")
        print(f"{name:24s}: total {d[-1]:+.4e}  rate {rate:+.3e}/step  "
              f"linearity(last/4x-back) {lin:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
