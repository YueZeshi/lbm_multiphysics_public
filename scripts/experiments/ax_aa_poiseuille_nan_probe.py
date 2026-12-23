"""Locate where the AA-convergence Poiseuille fixture goes NaN.

The leg `test_one_field_aa_bgk_shape_tracks_ab[tau=1.25]` reports

    AA/AB shape-error ratio nan ... (AA [nan, nan, nan], AB [nan, nan, nan])

NaN on BOTH streamings means the comparison measured nothing -- so the question
is not "is AA wrong" but "which side of the fixture produced NaN, and when".

This probe reproduces the fixture (convergence module `_profile`) and reports, per
resolution and per streaming, the field ranges at several step counts, so the
onset is localised instead of guessed.

ASCII-only prints (Windows console is GBK).

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/ax_aa_poiseuille_nan_probe.py [--tau 1.25]
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = None
for cand in [pathlib.Path(__file__).resolve().parent, *pathlib.Path(__file__).resolve().parents]:
    if (cand / "pyproject.toml").is_file() and (cand / "src").is_dir():
        ROOT = cand
        break
if ROOT is None:
    raise SystemExit("repo root not found")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tau", type=float, default=1.25)
    ap.add_argument("--resolutions", type=int, nargs="+", default=[8, 12, 16])
    args = ap.parse_args()

    import taichi as ti
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False)

    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    print("tau = %r" % args.tau)
    nz = 8
    for stream_name in ("AB", "AA"):
        streaming = getattr(STREAMING_MODEL, stream_name)
        for nr in args.resolutions:
            acceleration = 2e-4 / nr**2
            s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz,
                                 dx=1.0, dt=1.0, streaming_model=streaming,
                                 collision_model=COLLISION_MODEL.BGK,
                                 single_buffer_aa=(streaming == STREAMING_MODEL.AA))
            s.eos = 1
            s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
            s.visco = args.tau / 3
            s.ext_f[None] = ti.Vector([0.0, acceleration, 0.0])
            s.rho.fill(1); s.v.fill(0); s.v_raw.fill(0)
            s.flow.init_flow_strict()
            s.set_time_lattice(1.0)

            total = 60 * nr * nr
            # Early marks matter: rho reads EXACTLY 0.0 at every later mark, which
            # is a dead state, not a divergence -- so watch the seeding step.
            marks = tuple(sorted({1, 2, 5, 10, 50, 100, 500, total // 4, total}
                                 | set(range(100, min(560, total + 1), 25))))
            onset = None
            for step in range(1, total + 1):
                s.step()
                if step not in marks:
                    continue
                v = s.v_raw.to_numpy()[:, 1:-1, 1]
                rho = s.rho.to_numpy()
                finite = bool(np.isfinite(v).all() and np.isfinite(rho).all())
                if not finite and onset is None:
                    onset = step
                print("  %s nr=%-3d step=%-6d  v[max|.|]=%-12.4e "
                      "rho[%.6f, %.6f]  finite=%s"
                      % (stream_name, nr, step,
                         float(np.nanmax(np.abs(v))),
                         float(np.nanmin(rho)), float(np.nanmax(rho)), finite))
            print("  %s nr=%-3d FIRST NON-FINITE MARK = %s (of %d)"
                  % (stream_name, nr, onset, total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
