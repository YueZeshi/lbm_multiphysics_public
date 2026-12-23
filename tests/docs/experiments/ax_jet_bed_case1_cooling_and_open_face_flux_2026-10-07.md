# Case 1's below-initial cooling, and the false flux at the open z face

Date:. Branch `feat/ax-idealgas-expansion-source`.
Question (user): "温度场好像有受到流场异常降温的情况，你看一下跟表上的输运有什么关系？
试着解决一些问题，是不是有什么虚假的通量？"

Answer in one paragraph: **yes, there is a false flux, and it is at the boundary, not in
the bed.** On the isothermal floor of `configs/studies/jet_bed_case1_ramp.yaml` (uniform
300 K everywhere, walls held at 300 K, radiation off, no ramp) the pore-gas temperature
falls BELOW its own initial condition, and the coldest cell sits exactly on the outlet
face column `z = 29.75 mm`. The cause is that the directed-open z-face scalar closure
`_open_z_scalar_missing` rebuilds the one population that can only arrive from outside
the domain to **first order** in the face velocity, while the D2Q5 collision relaxes
toward the **second-order** equilibrium. The O(u²) difference is a per-step scalar
source living at the face that is not part of the face's own macro flux claim
`phi * u_z`, so the boundary neither receives it nor delivers it: a sink. The bed's
contribution is to make it big: the bed blocks the duct, the axial velocity at the
outlet face reaches 0.294 LU instead of the imposed 0.100, and the truncation error
goes as u². Fixing the order cuts the measured outlet deficit by ~3x at 15 s and moves
the cold cell off the boundary; the residual on that lattice is the lattice itself.

---

## 1. What was excluded, by measurement (not by argument)

Every number below is from
`scripts/experiments/jet_bed_case1_cooling_arms.py`, one subprocess per arm
(`--seconds 60`; the earlier single-process probe
`jet_bed_case1_cooling_probe.py` stacked 4 solvers in one process, which is this
machine's documented Taichi crash class, and printed no location, no flux and no
clamp counts -- the readings that decide the question).

The measure is **drift from the field's own t=0 state**, not distance from the number
300 K. That distinction cost a first version of this instrument: `Trange`'s affine map
round-trips the initial condition through f32, so a "uniform 300 K" field reads
299.999997 K and the naive `TF < 300 - 1e-6` test counted **1860/1860 cells as already
cooled at step 0**. Instrument bug, not solver behaviour.

| arm | DT [s] | Darcy | u_in [LU] | face order | drag caliber | 20 steps | 15 s | 60 s | H_gas/H_0 @60 s | rho range |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 5e-3 | 5.5e5 | 0.100 | 1st | bare | 300.0000 | NaN | NaN | NaN | -> 0 |
| `second` | 5e-3 | 5.5e5 | 0.100 | **2nd** | bare | 300.0000 | NaN | NaN | NaN | -> 0 |
| `drag32` | 5e-3 | 3.2e6 | 0.100 | 1st | bare | 300.0000 | **-8.55 K** at (6.75, **29.75**) | **-10.56 K** outlet face | 0.993455 | 0.68-2.30 |
| `seed32` | 5e-3 | 3.2e6 | 0.100 | 1st | derived | 300.0000 | -8.55 K outlet face | -10.56 K outlet face | 0.993455 | 0.68-2.30 |
| `so32` | 5e-3 | 3.2e6 | 0.100 | **2nd** | bare | 300.0000 | **-2.73 K** at (7.75, 12.25) **INTERIOR** | **-5.26 K** interior | **0.995004** | 0.68-2.30 |
| `soseed32` | 5e-3 | 3.2e6 | 0.100 | 2nd | derived | 300.0000 | -2.7282 K | -5.2579 K | 0.995004 | (identical to `so32`) |
| `uzero` | 5e-3 | 5.5e5 | **0** | 1st | bare | +0.0000 | **+0.0000** | **+0.0000** | **1.000000** | 1.0000 |
| `zero32` | 5e-3 | 3.2e6 | **0** | 1st | bare | +0.0000 | +0.0000 | +0.0000 | **1.000000** | 1.0000 |
| `dt4` | 1.25e-3 | 5.5e5 | 0.025 | 1st | bare | - | **-0.857 K** at (1.75, **29.75**) | -0.774 K outlet face | 0.9999 | 0.994-1.039 |
| `dt4so` | 1.25e-3 | 5.5e5 | 0.025 | **2nd** | bare | - | **-0.450 K** at (14.75, 0.75) **off the outlet face**, saturated | (15 s only) | 0.999959 | 0.994-1.039 |
| `noface` | 5e-3 | 5.5e5 | 0.100 | *closure OFF* | bare | **-24.64 K** at (0.25, 29.25) = outlet boundary layer | NaN | NaN | 0.9982 @20 steps | -> 0 |

(`dt4` / `dt4so` columns: `dt4` ran the full 60 s = 48 000 steps, `dt4so` was run to
15 s only and its `H_gas` column is that 15 s value. `u_in` for those two is
`0.01 * DT / DX`, i.e. 0.025 LU rather than 0.100.)

Readings that matter:

* **`uzero` / `zero32` (no advection at all): the floor is EXACT.** max drift
  `+0.0000 K`, ring-weighted gas enthalpy ratio `1.000000`, `rho == 1.0000`,
  `|v|max = 0.00000` -- with the bed, the solid, the exchange and both open faces all
  present. So nothing in the *bed's transport* cools anything: mode-20 per-link
  cylindrical face bookkeeping and the gas/solid exchange are clean on a uniform field,
  which is the property they were built for (`test_ax_cr_operator_identity`,
  `test_ax_scalar_closure_operator`). The cooling is 100 % flow-coupled.
* **`noface` is the counter-proof that the instrument sees a boundary sink at all**:
  with the scalar open-face closure OFF (the archived whole-column re-seed) the very
  same fixture loses 24.6 K at the outlet column in 20 steps. That is the documented missing-population cold sink, and its magnitude frames
  everything below it.
* **The A22 drag-velocity caliber is NOT the cause**: `drag32` and `seed32` agree to
  the last printed digit at every sample (291.4530 / 290.7781-2 / 290.0953 / 289.4376,
  H_gas 0.993455 both). `so32` and `soseed32` likewise. Turning
  `dragSeedCompensation` on or off does not move this symptom.
* **Radiation and the exchange term are excluded**: radiation is off in every arm
  (`module.radiation: false`), and `ringSum(TF_dS)` stays at 1e-12 of the ring-weighted
  scale while `ringSum(TS_dS)` is ~-4e-13 of the opposite sign, i.e. the solid is
  *losing* to the gas (`TSmax` never leaves 300.0000 / 300.0001, the f32 hair around the
  initial value -- the solid is never heated above its initial state), yet the gas
  still cools. A sink that beats the incoming exchange and is not a declared source can
  only be transport. `noexch` (exchangeCoef 0) NaNs on the same schedule as `base`, so
  the exchange is not the carrier either.
* **The mass flux is not the false one**: ring-weighted axial flux per column
  `Q(j)/Q(0)` is flat to 0.997-0.998 in all flowing arms. The false flux is in the
  *scalar* transport at the face, not in continuity.
* **But the bulk drain is NOT the face order** -- the reading that keeps this fix from
  being over-sold. Take the per-15 s *decrements* of `H_gas/H_0` (not the cumulative
  ratio, which the early collapse does move): `seed32` (= `drag32` to the last printed
  digit) reads 1.318e-3 / 1.244e-3 / 1.149e-3 and `so32` reads 1.307e-3 / 1.230e-3 /
  1.134e-3 at 15->30 / 30->45 / 45->60 s -- agreement within 1 %. The closure order
  moves *where* the cold sits (outlet-face -10.56 K -> interior -5.26 K) and does not
  move *how much* enthalpy leaves. So the bulk drain has a second source that this A/B
  does not explain, and it coincides with the regime signal: `rho` 0.68-2.30 and
  `|v|max` = 0.29433 = 98 % of the 0.3 velocity clamp on that lattice. Registering it
  as open, not folding it into the fix.

## 2. The named mechanism

`AxialScalarSolver._open_z_scalar_missing` writes the single population at a
directed-open z face that cannot stream in from inside the domain. Before this change
it wrote, and the macro compensation in `step_ab_macro_scalar` added to
`phi = Sum(H)/r` added, the **first-order** equilibrium factor

```
w_q * phi * (1 + 3 e_z u_z)              (both books, two hand-written copies)
```

while `bgk_collide_D2Q5_axial` (`LBM_ax/_collision.py:155`) relaxes toward

```
w_q * phi * (1 + 3 e_z u_z + 4.5 (e_z u_z)^2 - 1.5 |u|^2)
```

At the outlet face with `u_z = +0.294` the archived factor is `1 - 0.882 = 0.118`
against `0.377` for the full form: **the boundary delivers 31 % of what the collision
expects to find there**, every step. The missing part is not nothing -- `phi` is
recovered from `Sum(H)/r` without it, so the face column's macro temperature is
depressed, the collision then writes that depression downstream, and the exchange pulls
the solid after it (TSmin 298.8 -> 295.6 K, following TF).

The same mechanism, isolated from everything but itself. The bitwise instrument's
`openz` legs are a 17x16 duct, uniform 873 K (`phi = 0.3371`), plug flow `u_z = 0.2`,
no bed, no exchange, no radiation, 200 steps:

| leg | face `phi` at the two open columns | reading |
|---|---|---|
| initial condition | 0.3371 | 873 K |
| first-order closure (archived) | **0.0772 inlet / 0.1153 outlet** | 431 K / 496 K -- a ~0.7 %/step geometric multiplier |
| second-order closure (armed) | **0.3356 / 0.3369** | 870 K / 871 K |

A uniform field advected through the domain at constant `u` must stay uniform, so the
only thing that can move those two columns is the face rebuild. The first-order form
does not merely bias them by "O(Ma^2)": it *destroys* them, because each step's rebuild
target is read back from the depressed `phi` and the depression compounds. That is the
same shape as the 0.972/step geometric collapse recorded on when the macro
compensation was missing -- here the compensation is present and the truncation alone
plays that role.

Two properties pin the case-1 symptom to the face rather than to the scheme:

* the cold cell is *on* `j = nz-1` in every first-order arm that survives, and moves
  *off* the boundary in every second-order arm;
* the magnitude tracks `u_face^2`: -8.55 K at `u_lu = 0.100` imposed (0.294 at the
  face) versus -0.86 K at 4x smaller DT (0.025 imposed, 0.046 in the field).

The same site also carried a positivity rectifier, `ti.max(val, 0.0)`, in both books.
Rectifying a negative rebuilt moment **injects its magnitude** -- the mechanism the
A11 / "Trange is a map, not a clamp" ruling retired everywhere else. It
could not have fired on any arm above (both `phi >= 0` -- Trange's lower edge is 250 K
and the coldest reading is 289.4 K -- and `|u_z| <= 0.294 < 1/3`, so `1 - 3|u_z| >=
0.12 > 0`), which is exactly why the archived legs are bitwise protected while a
below-band state is not: see the tooth leg `openz below-band` in §4.

## 3. The fix

`LBM_ax/_step_sources.py`: one `@ti.func _open_z_face_factor(e_z, u)` is now the
**single definition of the invariant factor**, used by the population rebuild and by all
six macro-compensation sites (2 TF + 4 species), so the two books cannot drift apart
again. It returns the *factor only*, not the whole term: the population book multiplies
as `r * w_q * phi * factor` and the macro book as `w_q * (phi * factor)`, and in f32 a
multiplication order is a bit-level choice. What must not be written twice is the
polynomial (that is how two books drift apart -- A38), not the parenthesis; keeping each
site's historic order is also what makes the knob-OFF path bitwise (§4).
The positivity rectifier is gone from both books. Its second-order terms are armed by a
compile-time flag

```
flowProperties.openZScalarSecondOrder: true      # API set_open_z_scalar_second_order
```

**default OFF**, because every archived leg that already arms `openZScalarBC` -- the
whole h300 / `park_macro_ax_m3` / `ax688` campaign family -- was recorded on the
truncated form and arming the flag rewrites that trajectory from step 1. The loader
refuses the key when `openZScalarBC` is off (a declaration with no code path is the
silent degradation this repo refuses), refuses it under AA (the rebuild writes only
`g_comp[q_miss]`, invisible to half the AA substeps), warns on 2D/3D, and reports the
effective state of both arms of the closure on one INFO line including when the key is
absent.

`configs/studies/jet_bed_case1_ramp.yaml` arms it (this study leg has no archived
digits to protect) with the measured numbers in the comment, and states what it does
**not** fix.

`scripts/experiments/jet_bed_case1_lattice_gate.py` gains `--face2` plus the two face
columns' `max|u_z|` (`uzIn`, `uzOut`). It previously printed only the imposed `u_lu`,
which is how a case header could record "Ma 0.173 is a real relaxation" while the
column the closure actually reads ran at Ma 0.51.

Instruments added for this: `scripts/experiments/jet_bed_case1_cooling_arms.py`
(one subprocess per arm, the table in §1),
`scripts/experiments/ax_openface_order_bench.py` (the two-ruler settlement of §4c,
built on the test module's own `_build` and recovery helpers so there is no second
copy of the measurement), and `--legs` / `--dump` / `--compare` added to
`scripts/experiments/ax_bitwise_ab.py`.

## 4. Evidence that the fix is inert where it must be, and bites where it claims to

`scripts/experiments/ax_bitwise_ab.py`, strict, 200 steps, `git archive HEAD src`
isolated tree vs worktree, `LBM_AB_EXPECT_SRC` verifying the import path on both runs.
The instrument grew `--legs` (one leg set per process, which is also this machine's
cure for the ~9-solvers Taichi crash), `--dump` (write the hashed arrays out) and
`--compare` (size every difference). `--compare` exists because a digest mismatch alone
cannot tell a 1-ulp LLVM statement-sequence drift apart from a behaviour change, and
this repo has paid for both mis-readings.

Classification band: `rel <= 1e-05` = statement-sequence (f32 ulp over 200 steps);
above = the two runs describe different fields.

| leg | arms the closure? | max abs delta | max rel delta | reading |
|---|---|---|---|---|
| `thermal only` | no | 0.000e+00 | 0.000e+00 | **bitwise** |
| `chem, zero rate` | no | 0.000e+00 | 0.000e+00 | **bitwise** |
| `chem, burning` | no | 0.000e+00 | 0.000e+00 | **bitwise** |
| `poro darcy` | no | 0.000e+00 | 0.000e+00 | **bitwise** |
| `poro+chem burning` | no | 0.000e+00 | 0.000e+00 | **bitwise** |
| `AA thermal` | no | 0.000e+00 | 0.000e+00 | **bitwise** |
| `openz thermal` (knob OFF) | yes | 3.725e-08 | 2.136e-07 | 1 f32 ulp -- statement-sequence |
| `openz+chem burning` (knob OFF) | yes | 5.364e-07 | 7.202e-07 | ~6 f32 ulp -- statement-sequence |
| `openz 2nd-order face` (knob ON) | yes | 2.614e-01 | 7.720e-01 | **BEHAVIOUR** -- tooth |
| `openz below-band` (rectifier) | yes | 1.014e-02 | 9.801e-01 | **BEHAVIOUR** -- tooth |

So: nothing outside the open-face closure moves at all, the closure-armed legs with the
flag OFF move by 1-6 ulp and nothing else (that is the archived-campaign protection,
stated as a measurement rather than as a "bit for bit" claim), and both claims of the
change are demonstrated by legs that *do* move: arming the order changes the field by
77 %, and removing the rectifier changes a below-band leg by ~100 %.

Measured along the way: restoring each book's original multiplication order did **not**
change the ulp delta at all (the two dumps are identical), so the residual comes from
the removed `ti.max` / the inlined call, not from the parentheses. The orders were
still restored, because the point of the helper is one polynomial, not one bit pattern.

## 4c. The two rulers disagreed, and the instrument was the wrong one

Writing the behavioural legs produced a contradiction worth recording, because it is
the kind that quietly turns a good fix into a "regression":

* `ax_bitwise_ab.py`'s `openz` legs read `TF_S` (stored macro) at the open columns:
  first order 0.077 / 0.115 vs initial 0.3371, second order 0.3356 / 0.3369 --
  second order ~4x better.
* The first version of the q4 leg read **"interior column minus outlet column"** in the
  driven duct fixture and got first order 57.7 K, second order **182.9 K** -- second
  order catastrophically worse. It failed as written.

The second ruler is the broken one. A cross-column deficit is a *difference of two
moving numbers*: removing the boundary sink also warms the reference column, so the
gradient toward the outlet grows even though every absolute value is closer to the
initial state. `scripts/experiments/ax_openface_order_bench.py` settles it by printing
both anchors on the same fixture (12x30 duct, uniform 500 K, `u_z = 0.2`, 200 steps,
reusing the test module's own `_build` and its own recovery helpers -- a second copy of
a ruler is how this disagreement happened at all):

```
order=first   bare K  in/mid/out = 66.34 / 129.72 / 112.63   inventory kept 0.2600
order=second  bare K  in/mid/out = 317.55 / 372.35 / 234.98   inventory kept 0.6741
VERDICT: inventory ratio 2.593, outlet |K deviation| 387.4 -> 265.0 (ratio 0.684)
```

Both orders lose enthalpy at `u_lu = 0.2` (33 % even when armed) -- the closure order is
the dominant term at this Ma, not the only one. The leg now pins the two anchored
readings (`inventory kept`, `|outlet - T_init|`) with the measured margins 1.5x and
0.8x, plus their reachability preconditions, and the lesson is written into its
docstring: **a deviation measured against a neighbour that the fix also changes is not
a measurement of the fix.**

## 4d. Lane readings for this change (each bound to this working tree)

* `tests/axisym/test_ax_tf_outlet_q4_closure.py` (`-m "slow or not slow"`, one process)
  = **8 passed / 458.98 s** -- the 6 pre-existing closure legs (q4 formula, knob-OFF
  defect pin, uniform-field fixed-point pair, species pair, species q4 formula, advisory
  warning) plus the 2 new order legs.
* `tests/axisym/test_ax_scalar_open_outflow.py` (`-m "slow or not slow"`) =
  **6 passed / 116.08 s** -- the closure's own acceptance module, unshifted by the
  helper rewrite and the rectifier removal (its through-flow legs run at
  `|u_z| <= 0.04`, where the rectifier cannot fire).
* `tests/axisym/test_ax_open_z_scalar_closure_order.py` (default lane, zero JIT) =
  **27 passed** after one pin was re-derived: it used to assert the literal phrase
  "not a measured fix" whose premise was *no A/B has been run*; the A/B exists now, so
  the pin was rewritten to name what the measurement does and does not say
  ("has now been run", "not the 1.35 drain/flux ratio", "re-archiving decision",
  "not a general") rather than deleted.
* `tests/misc/test_mojibake_comment_encoding.py` = **8 passed**, after one leg was
  re-derived for a *pre-existing* red: `test_rerunning_the_repairer_changes_nothing`
  asserted `returncode == 0` on the line-addressed repair table, and that premise died
  the first time anyone added a line to `_io.py`. Measured on an isolated
  `git archive HEAD src` tree: **HEAD trips the same 14 guards at the same line
  numbers**, so the leg was already red before this branch touched either file. The
  leg now pins the invariant that survives edits -- no bytes move, and a refusal must
  come from the guards, not from a crash -- while the repaired *content* stays pinned
  by the census leg.
* static: `compileall(src tests scripts)` EXIT=0; full-tree `ruff --isolated --select
  F821 src` All checks passed; per-file `ruff check` on every changed/added file green;
  `_gbk_print_scan.py` (files passed explicitly) 0 hits;
  `tests/misc/test_no_shadowed_definitions.py` + `test_config_corpus_helper.py` +
  `test_basic_key_registration.py` = 15 passed.


## 4b. Two instrument bugs this round caught in its own tools

1. **A guard that could not fire printed SKIP and the run still exited 0.** The first
   version of the observability pairs built its dict keys as `(S, label)` where `S` was
   already the 1-tuple `("strict",)`, so every lookup missed: all four checks printed
   `SKIP`, the process exited 0, and the "is the order knob observable at all" guard --
   the one thing standing between this change and a green that witnesses nothing --
   was dead. Fixed (keys built correctly) plus a new invariant: **if no pair had both
   legs in the run, the tool exits 1 with `NO TEETH`.**
2. **The `openz` legs had no face velocity to close on.** With `set_BCs`,
   `set_v_BC_value`, `set_rho_BC_value` and `init_flow_strict` all applied, the
   hand-built duct still sat at `umax = 4.6e-6`, so `openz thermal` and
   `openz 2nd-order face` produced the *same digest* -- the closure order was being
   certified on a fixture that could not see it. The `2nd-order vs 1st-order` guard
   caught it (`VACUOUS`) before any conclusion was drawn. The cure is to seed a
   developed plug flow (`FACE_UZ = 0.2`): uniform `u_z` with uniform `rho` and uniform
   `phi` is an exact fixed point of the interior transport, so any difference between
   the two legs can only come from the face -- which is exactly what §2 then measured.


## 5. What is left for case 1 (not fixed here)

> **WHICH LATTICE THIS SECTION DESCRIBES.** The arms below were run on the config as it
> stood when this investigation started: DX 5e-4, DT 5e-3, `u_in` 0.01 m/s, Darcy 5.5e5
> (u_lu = 0.100 imposed, 0.294 at the outlet face behind the bed). Mid-session
> `gitee/develop@48010c9a` + `c612153d` replaced that lattice -- case 1 now runs
> DX 1e-3 with `u_in` 0.001 m/s (u_lu = 0.005), chosen from the same floor gate. The
> merged re-measurement is §5b, and it changes what this section may claim. Do not quote
> §5's "NaN" or its `rho` ranges against the current config.

The face order is a real defect with a real reduction, and it is **not** why case 1
NaNs. Two more arms were run on the case **as shipped** (furnace ramp + radiation,
walls following the 15 K/min programme, `_apply_ramps` driven by the runner -- not the
isothermal floor): `ramp` and `ramp_so`, i.e. first- and second-order face closure.

Both are clean at t = 0.1 s and **NaN by t = 50 s**, in both orders:

```
ramp    t=0.1 s  TFmin 300.0000  rho=[1.0000,1.5260]  |v|max=0.10788  |uz| faces=[0.10000,0.00000]
ramp    t=50 s   TFmin=nan  rho=[0.0000,0.0000]
ramp_so t=0.1 s  TFmin 300.0000  rho=[1.0000,1.5260]  |v|max=0.10788   (same, ulp aside)
ramp_so t=50 s   TFmin=nan  rho=[0.0000,0.0000]
```

Three consequences, all measured rather than inferred:

* The symptom the case was opened for -- "TF bed axis = 294.17 K / TS bed axis =
  294.82 K at 200 s" (commit `81a9f742`) -- **is not reproducible on the current tree
  with the current config**: the leg does not reach 200 s. Between that commit and this
  one the Darcy coefficient was lowered 3.2e6 -> 5.5e5, and 5.5e5 is exactly the value
  the next commit (`6799caad`) records as making the isothermal case go NaN. That
  commit says so in its own words ("lowering Dc to 5.5e5 ... made the SAME isothermal
  case go NaN. So the strong drag was MASKING an instability").
* **The case's analytic demand is not the binding criterion.** Its header and
  `jet_bed_case1_darcy_constraint.py` compute the *predicted* density demand
  `d(rho) = 3*beta*u*(DT/DX)` = **0.0495** against a 0.05 limit -- a PASS with 1 %
  headroom -- while the same leg measures `rho = 1.526` within 20 steps, i.e. a density
  excursion of **0.526, ten times (10.6x) the formula's own prediction**, at a moment
  when everything still looks finite. A gate that passes on a number the field itself
  exceeds tenfold 20 steps into the run is not measuring the failure.
* At 0.1 s the inlet column carries `u_z = 0.100` and the outlet column `0.000` (the
  front has not crossed), and `|v|max = 0.10788` is already at (r=13.25, z=2.25 mm) =
  the inlet jet's shear corner, not the outlet.

So the remaining wall is the **pressure carrier**, the same one the temperature
campaign hit at Darcy 6e10 (`darcy 6e10 ... 可用窗口 ~= delta>=1 格`, and the registered
root fix "体积源/不可压投影"): a physically permeable bed needs a density/velocity
response the weakly-compressible lattice cannot carry at `DT/DX = 10`. This is a
development item, not a config tweak, and choosing the lattice is the case author's --
the swept floor gate (`jet_bed_case1_lattice_gate.py`, now runnable under either face
order with `--face2`) is the instrument for it; its own candidate list records
`(DX 5e-4, DT 1.25e-3, Dc 3.2e6) = EXACT floor` at a cost the header measures at ~5 h.

Registered, not done:

* Case 1 inherits the bare A22 caliber (`dragSeedCompensation` default False since). Measured here it does not move the cooling (`drag32` vs `seed32` are
  ulp-identical), but the 10 % density hole and the axis-row `|v_z|` spikes recorded on
  the h300 geometry are a different symptom of the same caliber, and this case has a
  porous bed of exactly that kind -- it should be a deliberate choice, not an
  inheritance.
* The ax velocity limiter (`VELOCITY_LIMIT = 0.3`, `limit_velocity_axial`,
  `_flow.py:1353`) is invisible in the runner output. `clampCells = 0` in every arm
  here while `|v|max = 0.29433` sits at 98 % of the clamp: a case running at 0.98 of a
  hard clamp is a first-class observable and should be reported at load time (and when
  it saturates), not inferred from an instrument written after the fact.
* The bulk enthalpy drain (§1, last bullet) is unattributed: it is insensitive to the
  face order, and it grows with the regime signal. Candidate next step is a per-column
  enthalpy budget on the surviving `drag32` lattice, reading the arriving/departing
  populations at both open faces, which is the only book that can separate "the face
  exports more enthalpy than it imports" from "the interior destroys some".
* Whether to promote `openZScalarSecondOrder` to the default is a re-archiving
  decision (user's call): 34 shipped legs arm the sibling closure.


## 5b. Re-measured on the merged lattice (DX 1 mm, DT 5e-3), 200 s isothermal floor

| arm | inlet [m/s] | u_lu | u_face (in/out) | face order | floor drift | coldest cell | gas enthalpy kept |
|---|---|---|---|---|---|---|---|
| `base` | 0.001 (as shipped now) | 0.005 | 0.005 / 0.0092 | 1st | **-0.0884 K** | (14.50, 1.50) interior | 1.000069 |
| `second` | 0.001 | 0.005 | 0.005 / 0.0092 | **2nd** | **-0.0869 K** | same, interior | 1.000095 |
| `u50` | 0.01 (the measured value the case gave up) | 0.05 | 0.050 / 0.0956 | 1st | **-2.1697 K** | (1.50, **29.50**) = **outlet face column** | 0.998892 |
| `u50so` | 0.01 | 0.05 | 0.050 / 0.0956 | **2nd** | **-1.0173 K** | (14.50, 1.50) interior | 0.999340 |

Readings:

* At the lattice case 1 now runs, the face order is **inert to 1.5 %** (0.0884 ->
  0.0869 K) -- the residual there is not this defect, and reproduces develop's
  independently measured 0.089 K floor. `rho` also stays inside [1.0000, 1.0083] and
  `|v|max = 0.00923`, so nothing about the new lattice is near the earlier failure.
* Restoring the **measured** inlet velocity (0.01 m/s, what the case gave up to keep
  u_lu small) puts the drift back to -2.17 K and puts the cold cell exactly on the
  outlet face column; arming the knob takes it to -1.02 K and moves it off the
  boundary, and halves the enthalpy loss (1.11e-3 -> 6.6e-4).
* The face-order share therefore scales faster than u^2 (1.153 K at u_face 0.0956 vs
  0.0015 K at u_face 0.0092 -- a factor ~770 for a 10.4x velocity ratio). Two points
  cannot fix an exponent and the low-u number is inside the other term's shadow, so
  this is recorded as "steeper than quadratic", not fitted.

* Re-verified after `gitee/develop@318abaa2` moved `down.thermalFluid` from
  `fixedValue 300` to the furnace ramp: the floor arms now pin the inlet to 300 K
  themselves and *assert* that no `type: ramp` driver survives the override, because
  an arm called "isothermal floor" whose inlet climbs to 1000 K would otherwise
  quietly stop measuring what §5b's table says it measures. Re-run on the merged
  config: `base` -0.0881 K, `second` -0.0869 K -- same reading as before the merge,
  to 0.3 mK of their instrument's 0.0881 K.
* Their `jet_bed_case1_flux_check.py` (same merge window) independently reaches the
  same conclusion about the mass flux and corrects something mine and their plots
  shared: `lb.v` holds the LATTICE velocity (it found `u_lu`, not m/s, in its own
  colour range). §1's `Q(j)/Q(0)` and the `|uz| faces=[..]` readouts here are LU, as
  their note says.

So the honest division of labour: **the face closure is about half of the spurious
cooling at u_lu ~ 0.05 and ~1.5 % of it at u_lu = 0.005**, which is why the knob is
armed in the config (free at the current operating point, material the moment the
physical inlet velocity comes back) and why it does not answer develop's residual.

## 5c. Reconciliation with `gitee/develop@c612153d` ("the outlet hypothesis REFUTED")

Their three findings and mine are compatible, and saying which part is whose matters
because both records are now in the tree:

1. **"It is not bulk cooling; a deficit accumulates along z, pinned at inlet and
   wall."** Mine agrees: at 1st order the coldest cell is the outlet column, at 2nd it
   is an interior cell, and the *bulk* enthalpy rate is insensitive to the order.
2. **"A longer downstream buffer does not help => not an outlet artefact."** That
   refutes a *domain-length* cure. It does not refute the face closure: an error
   injected at the boundary rebuild is carried by the flow, so extending the domain
   past the outlet cannot recover what the inlet face import already mis-built. Their
   own arm C is the same measurement as mine, one level up: `openZScalarBC` OFF is
   worse (289.62 vs 296.98).
3. **"The mechanism can only be grad(u)"** -- their reasoning is sound *for a uniform-u
   interior*: a uniform phi under uniform u is an exact fixed point of collide+stream.
   The face rebuild is exactly the place where "uniform u" and "the population the
   collision expects" stop agreeing, so the two readings are the same observation at
   different sites: they need a **grad(u) = 0** run to separate them.
4. **That run is blocked, and here is the mechanism of the block** (they registered the
   symptom, not the cause): `right.flow: symmetric` has no effect on ax because the
   strict flow kernels **never read `lbm.bc[1]`** -- measured by grep over
   `src/LBM/LBM_ax/*.py`: the only readers are `_info.py` (it *prints* the face name, so
   the run log claims "symmetric" while the kernel applies a no-slip wall) and
   `_slbm.py:194/201` (periodicity, SLBM only). The halfway outer-wall block in
   `ab_step_fluid` (`_flow.py:647`) and its AA twin (`:1222`) run unconditionally at
   `i = nr-1`. Fixing it means making that closure conditional and adding a free-slip
   form -- production-kernel statement sequence, so it is a session of its own with
   bitwise A/B, not something to bundle here. Registered as the next step, with this
   mechanism attached so the next reader does not re-derive it.

## 6. Reproduce

```
# arms (one subprocess each; do not stack solvers in one process)
PYTHONPATH=src .venv/Scripts/python.exe \
    scripts/experiments/jet_bed_case1_cooling_arms.py --seconds 60 \
    --arm drag32 --arm so32 --arm seed32 --arm zero32 --arm dt4 --arm noface
# the floor gate, per face order
PYTHONPATH=src .venv/Scripts/python.exe \
    scripts/experiments/jet_bed_case1_lattice_gate.py --seconds 200
PYTHONPATH=src .venv/Scripts/python.exe \
    scripts/experiments/jet_bed_case1_lattice_gate.py --seconds 200 --face2
# behavioural legs (slow lane)
.venv/Scripts/python.exe -m pytest tests/axisym/test_ax_tf_outlet_q4_closure.py \
    -m "slow or not slow" -q
# structural gate for the knob surface
.venv/Scripts/python.exe -m pytest tests/axisym/test_ax_open_z_scalar_closure_order.py -q
# bitwise inertness, both trees
git archive -o _ab_head_openz.tar HEAD src && tar -xf _ab_head_openz.tar -C _ab_head_openz
LBM_AB_EXPECT_SRC="$PWD/src"           PYTHONPATH=src           \
    .venv/Scripts/python.exe scripts/experiments/ax_bitwise_ab.py
LBM_AB_EXPECT_SRC="$PWD/_ab_head_openz/src" PYTHONPATH=_ab_head_openz/src \
    .venv/Scripts/python.exe scripts/experiments/ax_bitwise_ab.py
```
