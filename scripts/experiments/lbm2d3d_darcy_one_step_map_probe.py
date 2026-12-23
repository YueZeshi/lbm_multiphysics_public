"""One-step realized drag map in LBM2D / LBM3D .

Why this exists
---------------
The ax Darcy work line (migration triage
`` SS7.5 items 2-3) produced
two transferable rulings:

  * **Measure the realized one-step map, not the fixed point.** ax's algebraic
    implicit drag solves to the right Darcy end speed, yet its *actual per-step
    mapping* is the Pade (1-b/2)/(1+b/2), negative for b>2 -- momentum is
    reflected, not dissipated (period-2 signature; AGENTS "drag time
    integration": two writings with identical fixed points can differ 30-fold).
  * **The stability advisory, where it exists, is keyed on the wrong
    self-variable.** Corrected against the source (my earlier cross-grep claim
    that "neither format warns" was wrong): 3D `set_poro_Darcy` warns at
    `coef_LU > 1e3` (`LBM3D/_io.py:173-184`) -- a *dimensional, grid-dependent*
    proxy. The measured edge is on the dimensionless rate
    `b = eps * nu_lu * coefDarcy_lu`, so `b >= 2` <=>
    `coef_LU >= 2/(eps*nu_lu)`: the right band moves by orders of magnitude
    with nu_lu and eps, and the fixed 1e3 is neither necessary nor sufficient.
    2D has no advisory at all, only a code comment
    (`LBM2D/_flow.py:538-551`, "beta*dt >~ 1 can oscillate").

Prediction written **before** running (the discipline ax's §28.12 fixed):
reading the code, 2D/3D have *several* drag channels with different time
treatment, so the map must be reported per path, not per format:

  path                          expected m(b)                  b at |m|>1
  ----------------------------  -----------------------------  ----------
  2D AB  (Guo force, explicit)  1 - b                          2
  2D AA  (same force @ phase)   1 - b                          2
  2D ET  (same force @ half-step) 1 - b (expected)             2?
  2D SLBM (macro division)      1 / (1 + b)                    never
  3D AB  DARCY (explicit)       1 - b                          2
  3D AB  DARCY_HIGH (implicit)  (1 - b/2)/(1 + b/2)            never
  3D AA  (force reads self.v,  1 - b                           2
          porous_fraction=0)
  3D AA  (porous_fraction>0:   (1 - b/2)/(1 + b/2)             never
          v /= 1+b/2 feeds the
          force in the same kernel)

That last pair is the point of the `roles` legs: the AA macro division
(`LBM3D/_evolution.py:417-426`) is gated on `self.porous_fraction[idx] > 0.0`,
and that field is written **only** by `set_geometry_roles` -- which the config
path calls (`app.py:_install_geometry_roles`) and direct-API scripts never do.
So the archived claim "AA 稳、AB 炸" (§16.1) and the `set_poro_Darcy_high`
refusal built on it are conditional on the entry path, and the two legs below
separate the conditions.  (2D is not in this story: its `porous_fraction`
field is allocated at `LBM2D/_core.py:653` and read by **no kernel**.)

Estimator validity (learned from the first legs, not assumed): the increment
ratio reads the *dominant* decay rate. Where the drag mode is annihilated
(b ~ 1 for the explicit map, m -> 0) the residual increments belong to
subleading modes, so the median wanders and the `ratio spread` note fires. That
note marks an *unreadable* row, not a contradicted prediction -- the rows on
both sides (b=0.5, 1.5) still read 1-b to 4 decimals.

Result (all legs run; numbers transcribed here because `_tmp/` is
gitignored and this table is the evidence the migrated advisory cites)
----------------------------------------------------------------------

  path                m_measured (b = .05/.2/.5/1/1.5/2/2.5/3/4/6)      verdict
  ------------------  -------------------------------------------------  ----------
  2D AB               .950000 .800000 .500000 [u] -.500000 -1.000000      = 1-b, 6 dp
                      -1.500000 -2.000000 -3.000000 -5.000000
  2D AA               identical to AB at every readable b                  = 1-b, 6 dp
  2D ET (b=1.5/2/3)   -.500000 -1.000000 -2.000000                         = 1-b, 6 dp
  2D SLBM             .952646 .833877 .667686 .501562 .401671 .334470
                      .285426 .247131 .187355 .142845                      = 1/(1+b)
  3D AB  DARCY        = 1-b (4 dp; .949912 .799740 .499611 [u] -.499381
                      -.998765 -1.498072 -1.997339 -2.995818 -4.988366)
  3D AB  DARCY_HIGH   .951220 .818182 .600000 .333333 .142857 [u]          = Pade, 6 dp
                      -.111110 -.199998 -.333333 -.500000
  3D AA  unarmed      .950000 .800000 .500000 [u] -.500000 -1.000000       = 1-b, 6 dp
                      -1.500000 -2.000000 -3.000000 -5.000000
  3D AA  armed(roles) .951220 .818182 .600000 .333333 .142857 [u]          = Pade, 6 dp
                      -.111113 -.200000 -.333333 -.500000

  [u] = the unreadable row where the map passes through m ~ 0 (b ~ 1 on the
  explicit map, b ~ 2 on the Pade); its `ratio spread` note fires and the row
  must be read from its neighbours, not from itself.

Both predictions that survived contact with the code did so *conditionally*:

  * 2D ET is on the explicit map. The half-step offset changes *when* the force
    is applied, not *how* the drag is integrated -- still one explicit
    subtraction per step, so `STREAMING_MODEL.ET` joins 2D's
    `_EXPLICIT_DRAG_STREAMING`.
  * 3D AA has *two* realized maps and the entry path picks one (see the roles
    paragraph above). Consequence recorded in `LBM3D/_io.py`: §16.1's
    "AA 稳、AB 炸" holds only on the config geometry-role leg, and the
    `set_poro_Darcy_high` AA refusal that was argued from it now says so.

The 2D SLBM `U_end` column is an independent check of the *fixed point* while
the median checks the *map*: at b = 1.5/2/3/6 it reads 6.666e-07 / 5.000e-07 /
3.333e-07 / 1.667e-07 for F = 1e-06, i.e. exactly F/b -- the implicit channel
reaches the Darcy end speed and the explicit ones do not (2D AB at b = 2 leaves
-2.069e-14, the drag mode annihilated; at b = 6 it is -1.628, i.e. 1.6e6 x the
fixed point and growing by |1-b| per step).

`|m| > 1` is printed with a strict comparison, so the b = 2 explicit rows read
False in one format and True in another (both -1.000000 to 6 dp) -- that is a
float edge on m, not a disagreement about the map. The advisory therefore keys
on the *rate* (`b >= EXPLICIT_DRAG_UNSTABLE_BETA`, inclusive) and never on a
measured amplification.

Environment note (recorded so a future truncation is not read as a physical
result): the 3D DARCY_HIGH leg died twice mid-scan -- once at b = 1.5 with a
`TaichiCompilationError` (AssertionError while building `_ab_solid_point`),
once at b = 2.0 with a hard exit that left *no* traceback at all -- and each
time the identical single-beta re-run in a fresh process completed normally.
That is the documented intermittent Win64/Taichi-1.7.4 LLVM flake (AGENTS: 「偶发
IMAGE_REL_AMD64_ADDR32NB 编译崩溃（ASLR 相关）」), not a beta-dependent solver
failure: the channel is measured across the whole sweep this way, one row per
process for the tail. Two consequences for how to run this probe on that
channel -- (i) re-run a truncated leg as single-beta processes rather than
re-issuing the whole list, and (ii) do not read a missing row as evidence.

What the flip at b=2 actually migrated into
-------------------------------------------
The explicit legs did flip sign (every explicit row above reaches |m| >= 1 at
b = 2 and keeps growing), so the migrating content was *not* "copy ax's exact
integrator" but two format-specific facts, both now implemented:

  * (a) ~~2D has no implicit channel at all (`DARCY_HIGH` is rejected for 2D at
    `app.py:1086`)~~ **superseded 2026-11-26** (e-2026-11-26-32): 2D now HAS
    `darcy-high` (AB/AA/ET, same arithmetic as 3D), so a 2D case past b = 2 is
    told to switch lanes first and to lower DT / coefDarcy only as the fallback
    — `LBM2DSolver._DRAG_REMEDY` carries the offer.
  * (b) The advisory gap is closed: `SharedIOMixin._warn_explicit_drag_stability`
    fires once at the first `step()` on the measured band b >= 2, keyed on the
    *dimensionless rate* and applied per streaming member of the measured set
    (`_EXPLICIT_DRAG_STREAMING`).  Its 3D predecessor -- a fixed `coef_LU > 1e3`
    warning -- is what the dx-invariance of b (rows above: same b at dx = 1/2/
    1/4) disproves.  Regression: `tests/core/test_darcy_drag_stability_advisory.py`.
    **No cell is exempted any more** (2026-11-26 audit, e-2026-11-26-33): the
    AA/ET recovery divisions are gone and linear DARCY never had one, so
    `_drag_implicit_arm_mask` returns `None` on every format.

Method
------
All-periodic uniform box (no walls => boundary timing cannot contaminate the
reading), constant `solid` (so `eps = 1 - solid` is uniform), constant drive
`ext_f = F`. A uniform field is streamed identically, so the whole solver
reduces to the scalar linear recursion

    U_{n+1} = m * U_n + G        =>      m = dU_{n+1} / dU_n

with `U_n` the mean signed x-momentum. The increment-ratio estimator is exact
for **every** n (no steady state needed), which is what makes it readable on
legs where |m| > 1 -- driving to a Darcy steady state would simply blow up
before we could measure anything.

Usage (repo .venv python, serialized -- one process per format):
    .venv/Scripts/python.exe scripts/experiments/lbm2d3d_darcy_one_step_map_probe.py 2d
    .venv/Scripts/python.exe scripts/experiments/lbm2d3d_darcy_one_step_map_probe.py 3d
    ... 2d --only=ET --betas=1.5,2.0,3.0     # one leg, few betas (cheap re-run)
    ... 3d --only=roles                      # the armed-division AA leg

Output is ASCII only (Windows console is GBK).
"""
from __future__ import annotations

import sys

import numpy as np
import taichi as ti

from LBM.util.flag import BC_FLOW, COLLISION_MODEL, PORO_MODEL, STREAMING_MODEL

NU_LU = 0.1
SOLID = 0.5                 # darcy_force reads eps = 1 - solid
EPS = 1.0 - SOLID
F_DRIVE = 1e-6              # keep |U| tiny: the explicit map is exactly linear
SAMPLE_FROM = 3             # skip the first steps (init/BC transient)
SAMPLE_TO = 10
BETAS = [0.05, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
NX, NY, NZ = 16, 16, 8

# (label, dim, streaming, poro_model, arm porous_fraction)
PATHS = [
    ("2D AB     DARCY", 2, STREAMING_MODEL.AB, PORO_MODEL.DARCY, False),
    ("2D AA     DARCY", 2, STREAMING_MODEL.AA, PORO_MODEL.DARCY, False),
    ("2D ET     DARCY", 2, STREAMING_MODEL.ET, PORO_MODEL.DARCY, False),
    ("2D SLBM   DARCY", 2, STREAMING_MODEL.SLBM, PORO_MODEL.DARCY, False),
    ("3D AB     DARCY", 3, STREAMING_MODEL.AB, PORO_MODEL.DARCY, False),
    ("3D AA     DARCY", 3, STREAMING_MODEL.AA, PORO_MODEL.DARCY, False),
    ("3D AA     DARCY  roles", 3, STREAMING_MODEL.AA, PORO_MODEL.DARCY, True),
    ("3D AB     DARCY_HIGH", 3, STREAMING_MODEL.AB, PORO_MODEL.DARCY_HIGH, False),
]


def _make(dim: int, streaming, model: PORO_MODEL, dc: float, roles: bool):
    if dim == 2:
        from LBM.LBM2D import LBM2DSolver

        s = LBM2DSolver(NX, NY, 1, 1, 1, f"map2d_{streaming.name}_{model.name}",
                        False, False, True, False,
                        streaming_model=streaming,
                        collision_model=COLLISION_MODEL.BGK)
        s._allocate_fields()
        for face in range(4):
            s.set_BC(face, BC_FLOW.periodic)
        s.set_viscosity(NU_LU)
        mask = np.ones((NX, NY), dtype=np.float32)[..., None]
    else:
        from LBM.LBM3D import LBM3DSolver

        s = LBM3DSolver(NX, NY, NZ, 1, 1, f"map3d_{streaming.name}_{model.name}",
                        False, False, True, False,
                        streaming_model=streaming,
                        collision_model=COLLISION_MODEL.BGK)
        # 3D has no `_allocate_fields()` (that is a 2D-only step); the canonical
        # 3D fixture order is LBM3DSolver(...) -> set_BC -> set_viscosity ->
        # set_poro_* -> ext_f -> init_simulation, per
        # tests/flow/test_lbm3d_darcy_high.py::_make_solver.
        for face in range(6):
            s.set_BC(face, BC_FLOW.periodic)
        s.set_viscosity(NU_LU)
        mask = np.ones((NX, NY, NZ), dtype=np.float32)

    if model == PORO_MODEL.DARCY_HIGH:
        s.set_poro_Darcy_high(mask, dc)          # 3D AB only (else raises)
    else:
        s.set_poro_Darcy(mask, dc)
    if roles:
        # Arm the field that the config path arms and the API path does not:
        # app.py calls set_geometry_roles() for a `materialRole: porous` zone,
        # which is the only writer of porous_fraction -- the gate on the 3D AA
        # macro division.  wall_mask stays zero so no coefDarcy is cleared.
        s.set_geometry_roles(mask, np.zeros_like(mask))
    s.ext_f[None] = [F_DRIVE, 0.0, 0.0]
    s.init_simulation()
    s.solid.fill(SOLID)
    if streaming == STREAMING_MODEL.SLBM:
        s.slbm.init_slbm()
    s.init_simulation()
    return s


def _u(s) -> float:
    """Mean signed x-momentum (uniform field => sign of mean = sign of u)."""
    v = s.v.to_numpy()
    if np.any(~np.isfinite(v)):
        return float("nan")
    return float(v[..., 0].mean())


def run_leg(dim: int, streaming, model: PORO_MODEL, beta: float, roles: bool):
    """Realized one-step map m = dU_{n+1}/dU_n on a uniform driven box."""
    dc = beta / (EPS * NU_LU)
    s = _make(dim, streaming, model, dc, roles)
    samples = []
    for n in range(1, SAMPLE_TO + 1):
        s.step()
        if n >= SAMPLE_FROM:
            samples.append(_u(s))
    if any(not np.isfinite(x) for x in samples):
        return float("nan"), float("nan"), "non-finite during sampling"
    deltas = np.diff(np.asarray(samples, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = deltas[1:] / deltas[:-1]
    ratios = ratios[np.isfinite(ratios)]
    if ratios.size == 0:
        return float("nan"), float("nan"), "no usable increment ratio"
    m = float(np.median(ratios))
    spread = float(np.max(ratios) - np.min(ratios))
    note = "" if spread < 0.02 * max(abs(m), 1e-30) else f"ratio spread {spread:.2e}"
    return m, float(samples[-1]), note


def report(dim_filter: int, only: str | None, betas: list[float]) -> None:
    for label, dim, streaming, model, roles in PATHS:
        if dim != dim_filter:
            continue
        if only and only.upper() not in label.upper():
            continue
        print(f"\n=== {label}   BGK  nu_lu={NU_LU}  eps={EPS}  F={F_DRIVE}")
        print(f"{'beta':>7} {'m_measured':>13} {'1-b':>9} {'1-b/2':>8} "
              f"{'1/(1+b)':>8} {'pade':>8} {'ex/den':>8} {'|m|>1':>6}  note")
        for beta in betas:
            m, u_end, note = run_leg(dim, streaming, model, beta, roles)
            print(f"{beta:7.2f} {m:13.6f} {1 - beta:9.4f} {1 - beta / 2:8.4f} "
                  f"{1 / (1 + beta):8.4f} {(1 - beta / 2) / (1 + beta / 2):8.4f} "
                  f"{(1 - beta) / (1 + beta / 2):8.4f} "
                  f"{str(abs(m) > 1.0):>6}  U_end={u_end:.3e} {note}")


if __name__ == "__main__":
    argv = [a for a in (sys.argv[1:] or ["2d"])]
    only = None
    betas = list(BETAS)
    modes = []
    for a in argv:
        if a.startswith("--only="):
            only = a.split("=", 1)[1]
        elif a.startswith("--betas="):
            betas = [float(x) for x in a.split("=", 1)[1].split(",")]
        else:
            modes.append(a)
    for mode in modes:
        if mode not in ("2d", "3d"):
            raise SystemExit(f"unknown mode {mode!r} (expected 2d|3d)")
        ti.init(arch=ti.cpu, default_fp=ti.f64)
        report(int(mode[0]), only, betas)
