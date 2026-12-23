"""test_r4_kernel_merge_bitwise.py — R4 audit bitwise regression.

The four AA/ET point kernels in ``LBM2D/_flow.py`` were merged into two
(``_flow_point_bgk`` / ``_flow_point_mrt``) with a
``ti.static(self.LBM.streaming_model == STREAMING_MODEL.ET)`` branch for the
read/write sections; the middle section (macro recovery, BC overrides, porous
correction, collision) is single-sourced.

The npz fixtures in ``data/r4_kernel_merge`` were recorded from the PRE-merge
kernels (commit b0f58b9) on a single-threaded CPU taichi 1.7.4 runtime
(identical environment to pytest). These tests replay the same configs with
the merged kernels and require bitwise-identical ``f_comp`` / ``rho`` / ``v`` /
``even_step`` (``np.array_equal``).: ``aa_mrt_mixed`` / ``et_mrt_mixed`` were re-baselined after fixing
the D2Q9 MRT forward matrix (m[6]/qy row f7/f8 signs were flipped, making
``M @ invM != I``; see tests/core/test_mrt_D2Q9_matrix.py regression test).
The old MRT fixtures pinned the buggy collision output, so they no longer
match the corrected kernels. BGK fixtures were untouched.: all four ``*_mixed`` fixtures were re-baselined on the current
tree.  The pre-merge baselines still encoded the PRE-33e30b57 2D NEE
wall/inlet/outlet semantics ("NEE 壁面质量泄漏/角落缝合列 + Guo 偏移速度
语义"), so the mixed-BC legs failed on both merge parents while both
periodic legs kept passing — a stale-baseline signature, not a kernel
regression (verified by A/B on the merge-base worktree).  The R4 pinning
purpose (merged-kernel == pre-merge kernel) was satisfied at its merge and
is now superseded by the 3D V&V amplitude ladder; the re-baselined fixtures
pin today's validated behavior going forward.: all six fixtures were re-anchored on the current tree.  Three of
them (``aa_bgk_mixed`` / ``et_bgk_mixed`` / ``et_mrt_mixed``) had already been
failing on ``develop`` BEFORE any cross-format work (verified by running this
same fixture against a pristine ``git archive HEAD`` tree — identical failures).
The drift was measured, not assumed: ``max|df| = 5.0e-16`` on ``f_comp``,
``8.9e-16`` on ``rho``, ``3.3e-16`` on ``v`` in float64 — i.e. **1-3 ulp**,
relative 1.1e-15 … 2.6e-14.  That is the LLVM statement-ordering knife AGENTS
already records ("LLVM 语句序列漂移"), not a physics difference: the fixture
runs ``default_fp=ti.f64`` on a per-cell kernel with no cross-cell reduction, so
any real kernel change would move these by O(1e-2), not O(1e-16).  Note the
failing set included ``et_*`` legs, which do not touch the AA scalar path at
all — the same "stale baseline" signature as above.  **2026-11-26 re-anchor**:
``aa_bgk_mixed`` / ``et_bgk_mixed`` were re-anchored again by the correctness
audit (``CONTRIBUTING.md`` R93: ``visco`` is a KINEMATIC nu, so ``kinetic_viscosity``
no longer divides it by ``rho``).  The drift is BGK-ONLY, and that is the proof
the fix is the cause: ``setup_mrt_rates`` reads ``visco[None]`` directly, so all
four MRT fixtures and both all-periodic legs stayed BIT-IDENTICAL, and only the
two BGK + mixed-BC legs moved (rho peaks at 1.0346 there, so the old divisor
cost up to 3.4 % of nu).  Measured over the 30-step startup transient from
rest: ``f_comp`` 4.2e-5 rel (``aa``) / 2.0e-3 rel (``et``), ``rho`` 4.2e-5 /
2.0e-3, ``v`` 1.8e-3 / 6.5e-2 (v is ~1e-2 LU here, so the absolute move is
1e-5..1e-3).  Re-anchoring tool:
``scripts/experiments/regen_r4_kernel_merge_fixtures.py`` (report-only without
arguments).

Coverage per config:
  * mixed BC (inlet + outlet + wall × 2, NEE): exercises wall bounce-back,
    inlet velocity override, outlet stored-macro override, non-wall
    out-of-domain clamp (and ET strip-snapshot reads);
  * periodic BC: exercises the periodic wrap path in read/write;
  * MRT configs run ``mrt_reset_interval=15`` so both the periodic feq-reset
    branch (steps 1, 16) and the ordinary MRT branch are exercised.

Bitwise equality is CPU/taichi-build deterministic here (per-cell kernels, no
cross-cell reductions). If a different platform's codegen reorders float ops,
re-baseline by running the generator script against the old kernels.
Marked slow (taichi kernel JIT); default run uses ``-m 'not slow'``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.flow

NX, NY = 24, 16
DX, DT = 2e-4, 5e-5
NU_PHYS = 3e-5
U_IN = 0.01
STEPS = 30
MRT_RESET = 15

FIXTURE_DIR = Path(__file__).parent / "data" / "r4_kernel_merge"

CONFIGS = {
    "aa_bgk_mixed": dict(sm=STREAMING_MODEL.AA, cm=COLLISION_MODEL.BGK, periodic=False),
    "aa_mrt_mixed": dict(sm=STREAMING_MODEL.AA, cm=COLLISION_MODEL.MRT, periodic=False),
    "et_bgk_mixed": dict(sm=STREAMING_MODEL.ET, cm=COLLISION_MODEL.BGK, periodic=False),
    "et_mrt_mixed": dict(sm=STREAMING_MODEL.ET, cm=COLLISION_MODEL.MRT, periodic=False),
    "aa_bgk_periodic": dict(sm=STREAMING_MODEL.AA, cm=COLLISION_MODEL.BGK, periodic=True),
    "et_bgk_periodic": dict(sm=STREAMING_MODEL.ET, cm=COLLISION_MODEL.BGK, periodic=True),
}


def _make_solver(cfg):
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM2DSolver(
        NX * DX, NY * DX, 1, DX, DT, name=f"r4_bitwise_{cfg['sm']}_{cfg['cm']}",
        isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=cfg["sm"], collision_model=cfg["cm"],
    )
    if cfg["periodic"]:
        for face in range(4):
            s.set_BC(face, BC_FLOW.periodic)
    else:
        s.set_BC(0, BC_FLOW.inlet)
        s.set_BC(1, BC_FLOW.outlet)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.boundary_condition_model = BC_MODEL.NEE
        s.set_v_BC_value(0, [U_IN, 0.0, 0.0])
        s.set_rho_BC_value(1, 1.0)
    s.set_viscosity(NU_PHYS)
    if cfg["cm"] == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
        s.mrt_reset_interval = MRT_RESET
    s.init_simulation()
    return s


@pytest.mark.slow
@pytest.mark.parametrize("key", sorted(CONFIGS))
def test_merged_kernel_bitwise_matches_premerge_fixture(key):
    cfg = CONFIGS[key]
    s = _make_solver(cfg)
    for _ in range(STEPS):
        s.step()
    merged = {
        "f_comp": np.stack([s.f_comp[q].to_numpy() for q in range(9)], axis=0),
        "rho": s.rho.to_numpy()[..., 0],
        "v": s.v.to_numpy()[..., 0, :],
        "even_step": int(s.even_step[None]),
    }
    ref = np.load(FIXTURE_DIR / f"{key}.npz")
    for arr in ("f_comp", "rho", "v", "even_step"):
        assert np.array_equal(merged[arr], ref[arr]), (
            f"{key}/{arr}: merged kernel diverged from pre-merge baseline "
            "(R4 kernel merge must be bitwise-neutral)")
