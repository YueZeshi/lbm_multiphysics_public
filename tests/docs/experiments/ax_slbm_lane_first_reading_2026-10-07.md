# ax SLBM+BGK — first reading of the lane,

Branch `feat/ax-shell-heat-input-chain`, worktree `_tmp/tenet2`.
Instrument: `scripts/experiments/ax_slbm_poiseuille_probe.py`.
Follows the AA lane un-parking (`4fe793b4`); this is the first half of the
second lane the user asked for.

## Why a probe before un-parking anything

The ruling parked every ax SLBM leg, and **no ax-SLBM test module
exists at all** -- the SLBM-named modules are 2D/3D (`tests/flow/test_lbm2d_slbm*.py`,
`tests/flow/test_slbm3d.py`); on ax, SLBM appears only as parametrized cases
inside shared modules. So the lane had no reading of its own to un-park *to*.

The probe uses the same fixture as the AA convergence gate: axis at i=0,
halfway wall at R = nr*dx, z-periodic, body force a = 2e-4/nr**2 (analytic
amplitude 5e-5/nu, resolution independent), 4000 steps, error in the same
r-weighted norm.

**nu cannot be the gate's 0.0833 here.** `_slbm.py` relaxes with
`omega = 1/max(tau, SLBM_TAU_FLOOR)`, so a run below `SLBM_NU_EFF_FLOOR` =
0.18333 silently executed at the floor -- and since that is a
REFUSAL (`_io._check_slbm_tau_floor`).  All numbers below are at
nu = 0.20167 (tau = 1.105, omega = 0.90498), i.e. set by the SLBM floor rather
than by the fixture.

## Control first: AB vs AA on this fixture

Same fixture, same nu, only the streaming differs:

| nr | AB shape err | AA shape err | AB amp | AA amp |
|---|---|---|---|---|
| 8 | 1.2175e-02 | 1.2443e-02 | 1.019344 | 1.019667 |
| 12 | 5.3849e-03 | 5.3781e-03 | 1.000484 | 1.002938 |
| 16 | 3.2382e-03 | 3.7166e-03 | 0.996921 | 1.000847 |

So the fixture itself is sound: AB and AA agree to ~5 %, both converge at
~order 1.9 (1.22e-2 -> 3.24e-3 for dx/2), and neither carries an amplitude
offset.  Any SLBM deviation below is therefore a statement about SLBM.

## SLBM on the same fixture

| nr | SLBM shape err | vs AB | SLBM amp | u_max |
|---|---|---|---|---|
| 8 | 1.0229e-01 | **8.4x** | 0.885160 | 2.162215e-04 |
| 12 | 7.3326e-02 | **13.6x** | 1.011458 | 2.484483e-04 |
| 16 | 5.6985e-02 | **17.6x** | 1.074947 | 2.651080e-04 |

(ratio column recomputed against the AB row at the same nr)

Readings:

1. **It runs.** Finite at every resolution, rho stays within
   1.00004196-1.00004339 (a ~1.4e-6 variation where incompressible Poiseuille
   wants ~0). No NaN, no capability reject on this fixture.
2. **It is not accurate.** Shape error is 8.4x-17.6x AB's at the same nu and nr,
   and it converges at roughly **order 0.85** (1.02e-1 -> 5.70e-2 for dx/2),
   against AB's **~1.9**. The deficit grows with resolution, so it is not a
   coarse-grid artefact that refinement removes.
3. **The amplitude does not converge.** 0.885 -> 1.011 -> 1.075, i.e. it
   wanders by +-10 % with no trend, while AB/AA sit at 1.000 +- 0.003.
4. **The axis region is flat.** At nr=8 the profile is *identical* at r=0.5 and
   r=1.5 (both 2.162215e-04) where the parabola drops by 3 %, and u(r=7.5)=0
   exactly (the wall BC overriding velocity). A flat spot at the axis is the
   signature of the radial reconstruction / r-ratio neighbour pull, not of the
   wall.

## Consequence for the plan

**Do not un-park the SLBM legs wholesale.** Unlike AA -- where the legs passed
one by one and only the tau=1.25 fixture diverged -- the SLBM lane is
functional but measurably inaccurate on the *simplest* axisymmetric fixture
there is (steady Poiseuille, no solid, no scalar). Un-parking those legs would
either produce reds whose cause is already known, or pass gates too loose to
notice a 17x shape error.

The blocker is the one already registered in `_io._check_slbm_tau_floor`'s
docstring: **the ax SLBM pull weight has no derivation for the cylindrical
reconstruction.** `_slbm.py` uses `omega = 1/max(tau, floor)` with the pull
weight `1-omega`, and the sibling 2D solver's `w = min(5.98*nu, 0.95)` is a
2D-Cartesian *calibration*, explicitly rejected for ax in that docstring
(reasons recorded there: 5.98 vs the derived 2.0, and the cylindrical seed term
does not transfer unexamined). The measured order-0.85 / non-convergent
amplitude above is consistent with exactly that gap.

## Also registered: the refusal interacts with the parked legs

Round 1 made a below-floor SLBM viscosity a load-time `ValueError`
(`_check_slbm_tau_floor`).  Any parked ax SLBM leg configured at
nu < 0.18333 will therefore now **refuse at its first step** rather than run at
the inflated viscosity.  Before un-parking any SLBM leg, its nu must be read:
the legs are not merely "unverified", some of them are now deliberately
unrunnable.  That is the intended consequence of the no-silent-clamp tenet, not
a regression -- but it means the SLBM leg audit starts with a nu inventory.

## Reproduce

```powershell
$env:PYTHONPATH='<worktree>/src'
.venv/Scripts/python.exe scripts/experiments/ax_slbm_poiseuille_probe.py `
    --compare --streaming SLBM --steps 4000        # AB vs SLBM
.venv/Scripts/python.exe scripts/experiments/ax_slbm_poiseuille_probe.py `
    --compare --streaming AA   --steps 4000        # AB vs AA control
```
