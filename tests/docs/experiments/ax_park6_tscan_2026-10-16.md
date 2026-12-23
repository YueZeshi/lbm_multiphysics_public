# Six-reaction pyrolysis T-scan (Park 2010, "proposed") —

Six furnace temperatures (633, 688, 736, 783, 831, 879 K), 12.7 mm wood sphere,
axisymmetric LBM, one-change experiment per family.  Two six-reaction
parameterisations of the same reaction topology are swept: the **published**
values of Park 2010 Table 10 (`park6`) and the **parameter-estimation initial
values** of the reference COMSOL model (`park6comsol`).

Companion documents:
`tests/docs/experiments/ax_park5_tscan.md` (the five-reaction
Table 3 sweep, `park5`), `tests/docs/experiments/ax_tscan_overlay.md`
(the three-reaction Table 9 sweep, `m3`, which is the pre-existing family), and
`tests/docs/experiments/ax_exotherm_peak_accepted.md` (the accepted
known limitation this campaign re-opens).

The canonical map of which file uses which parameter set is
`docs/reference/pyrolysis_kinetics_schemes.md`; it was extended on with
both six-reaction families, the three numbers that separate them, the campaign's
verdict, and a note on how Park's own sentence about secondary tar decomposition
should now be read alongside the six-reaction result.

## §0 Status

**In flight (as of 02:59; §5– are written for the legs that have
settled and are extended as the rest land).**
Two six-leg temperature sweeps are running back to back under
`scripts/experiments/run_park5_tscan.py`, which is reentrant at whole-leg
granularity (a leg at ~ 98 % of its `endTime` is skipped, anything less is
re-run from zero):

| family | parameterisation | order | state |
|---|---|---|---|
| `park6` | Park 2010 Table 10 "proposed" (published) | 879 -> 831 -> 783 -> 736 -> 688 -> 633 K | **6/6 complete** — `verify_scheme_legs.py --scheme park6 --strict` reads `present=6 not_run=0 failed=0`, every identity `OK`, every canary `ACTIVE`; 633 K finished 02:57:49 after the machine lost its first attempt (§9.2) |
| `park6comsol` | same six reactions at the reference model's parameter-estimation initial values | same | **running since 02:59:02** (the chained STEP 3, `_tmp/park6_resume.log`) — all six sampling directories were confirmed absent beforehand, so the coverage rule runs all six rather than skipping any |

Measured rate over the first two `park6comsol` legs: **0.401 s physical per s wall**
(710 s of physical time in 1,770 s of wall clock from the 02:59:02 launch), so the
remaining 4,490 s need ~ .1 h and the family finishes ~ *06:35**.  An earlier
revision of this line quoted "~ .43 s/s, finishes ~ 6:55", which is internally
inconsistent; and because a second session shares this checkout, every wall-clock
ETA here is an upper bound.  The two schemes are separated by **stem**, never by
overwriting: `configs/ax_ofcp_T{T}_park6.yaml` and
`configs/ax_ofcp_T{T}_park6comsol.yaml` differ only in the reactions block, the
name/author and the four output paths, and the comment-stripped diff between a
sibling pair is **331 non-comment lines each, 11 changed** (measured with
`scripts/experiments/config_pair_diff.py`; the `park5` -> `park6` step reads
325 -> 331 lines, 25 changed).

**Findings that no longer depend on any missing leg (the Table 10 family is 6/6).**
The campaign's headline is the **688 K `park6` leg**: the *published* Table 10
parameter set produces a genuine rise-peak-decay excursion there of **+12.758 K**
(`fallback` 12.093 K, 51.5 % of its 1200 s window above the bath) — **37.5 %** of
the experiment's +34.00 K — with the **best mass-balance agreement of any scheme at
any level** (`rmseX` 0.047, `biasX` +0.029) and the best centre-curve agreement
(`rmseC` 21.7).  The same family reaches only +2.033 K at 736 K, the level the
experiment makes its largest test case (+58.57 K), and it also peaks at 633 K
(`+4.175 K @ 1395 s`, `fallback` 0.076 K — a **marginal** classification, §5
reading 2) while at 633 K its mass balance is the **worst of the three schemes**
(`rmseX` 0.037, `char/m0` 0.127 against the experiment's 0.321).  The archived
reference-parameter leg is the other peaking case (+12.258 K at 736 K, `fallback`
11.585 K) and it buys that amplitude with a 736 K residue of 0.4174 `char/m0`
against the experiment's 0.211 — 1.98×.  The stored-pool-mass rule of §7.1 is
**falsified**, twice; the axis-concentration candidate that replaced it has since
survived an out-of-sample test (§7.2), and a second, more mechanistic candidate
(the particle-mean shortfall at the peak-Q frame, §5.1 item 2) was tested on 633 K
and survived (measured - .58 K there).  The amplitudes are also not probe
artefacts: at **all three** peaking levels (633, 688 and 736 K) the global maximum
over every particle-bearing cell — sliver cells included — *is* the campaign's own
probe cell, on the axis, fully solid (`solid = 0.600`, §5.6).  An earlier revision
of this paragraph said §5.6 covered only 688 and 736 K because the 633 K checkpoint
had not been read through that instrument: it had not been, but it has now (the
1401 s frame, `probe +4.175  full +4.175 @(0.5,150.5)  axis=yes  any +4.175
solid=0.600`) and the row came back the same way.  The sliver-cell artefact is real
but confined to the three levels with **no** excursion (783/831/879 K, `solid = 0.239`
one cell outside the nominal radius), where it never changes a sign or a
classification.

**Evidence artifacts.** `_viz_flow_attribution/sweep/{park5,m3,park6,park6comsol}*_scan_snapshot.txt`
snapshots are regenerated by `scripts/experiments/park5_report_snapshot.py
--scheme <family>` once all six legs exist (`park5_scan_snapshot.txt` sha256
`2742F45802D0BED9D00216376E1188E73AA20096EB79191C450B9E51B87D8C9D`); plates by
`plot_tscan_family.py --scheme <family>`, `plot_park5_vs_m3.py --scheme <family>`
and `plot_exotherm_verdict.py --schemes m3,park5,park6,park6comsol`.

**Registered incident (§8): run-name collision.**  A 05:43 leg from a
different parameterisation already occupied the run name and output paths of
`ax_ofcp_T736_park6`.  It was moved (never deleted) to
`_archive/park6_comsol_0543/moved_from_root/`; without that the driver
would have skipped 736 K silently, because skip/run is decided from leg coverage
and a complete foreign leg looks complete.  `scripts/experiments/config_output_collisions.py`
is the check that catches this class before a sweep is launched.

**State of the settled predictions.**  Three registered predictions have been
settled by measurement — one held, one is falsified, one is confirmed out of
sample — and each is recorded rather than quietly repaired:

- The §7 decision rule (shape classified by `dT_max` and `fallback`) **held**: at
  736 K `park6` classifies `RISES, PEAKS, DECAYS` (+2.033 K at 460 s) while
  model-3 and park5 are monotone there; it later classified 688 K the same way.
- The §7.1 stored-pool rule (`>= 1.31 g` peaks, `<= 0.95 g` does not)
  **is falsified**, twice: `park6` stores 0.6412 g at 736 K and peaks, then 0.9052 g
  at 688 K and peaks harder.  The 736 K triple (model-3 0.9521 g monotone /
  `park6` 0.6412 g peaks / reference parameters 1.3077 g peaks) also kills every
  peak-power variant, since the two peaking legs bracket model-3 from opposite
  sides.
- The replacement candidate — the pool's axis concentration `centre/uniform`,
  separating every row at `<= 1.4732` (peaks) vs `>= 1.5884` (does not) — was
  **confirmed out of sample** by the 688 K row (predicted ratio ~1.12, measured
  1.1622, pool predicted ~0.88 g against 0.9052 g) and again by the 633 K row
  (predicted ~0.96, measured 1.0349), so it now reads **13 of 13** rows.
  But that separation is weaker evidence than the count suggests: within each
  scheme the ratio is monotone in bath temperature **and the peak/no-peak cut
  coincides with the temperature cut**, so only the 736 K same-temperature triple
  actually discriminates this candidate from "cold legs peak, hot legs do not"
  (§7.1 item 2).  A second and more mechanistic candidate is registered in §5.1
  item 2 and §7.1 item 3; its registered falsifier was tested on the 633 K leg and
  **not triggered** (peak-Q shortfall - .58 K, far under the `>= 20 K` threshold).
- §7.3 registers that the **missing amplitude is probably not a kinetics gap**:
  the OpenFOAM reference solution of *the same* model-3 chemistry over-predicts
  688 K by +305.9 K while our model-3 under-predicts by 4.2x, so the two
  implementations of one reaction network bracket the experiment.

## §1 Why a six-reaction scheme

The three- and five-reaction families both fail a specific, decidable test: at
736 K the experiment shows a genuine interior centre-temperature excursion
(+58.57 K at 433.7 s, i.e. a rise, a peak and a decay *while the surface is
already at the bath*), and neither family produces one.  Measured with
`scripts/experiments/park5_overheat_shape.py`:

| scheme | reactions | 736 K centre excursion | shape |
|---|---|---|---|
| `m3` (Table 9) | three | +0.443 K | monotone approach, `fallback` 0.000 K |
| `park5` (Table 3) | five | +0.281 K | monotone approach, `fallback` 0.000 K |
| experiment | — | **+58.57 K** @ 433.7 s | rises, peaks, decays |

Across all six levels `m3` shows rise-peak-decay only at 633 and 688 K
(+6.032 K @ 1090 s and +8.031 K @ 590 s) and `park5` shows none at any level.
A scheme with no reaction that releases heat *into the solid* cannot produce an
excursion, so the reaction set itself becomes the suspect — which is why the
user's instruction (m00692) was to stop using the five-reaction set and run the
six-reaction one.

The structural difference that matters: the six-reaction topology of Table 10
adds an **intermediate** solid species (wood -> intermediate -> char) whose
decomposition carries a large exothermic enthalpy (- 00 kJ/kg in Table 10).
It is the only route in any of the three schemes that deposits heat inside the
solid particle.

## §2 The two six-reaction parameterisations

Both are the same topology; they differ in three numbers.  `data/reference/park2010_kinetics.csv`
is the transcription of the paper and settles which is which.

| reaction | `park6` (Table 10, **published**) | `park6comsol` (COMSOL **initial values**) |
|---|---|---|
| R1 wood -> tar | A 1.08e10, Ea 148000, dH **+80 kJ/kg** | same A/Ea, dH **+50 kJ/kg** |
| R2 wood -> syngas | A 4.38e9, Ea 152700, dH **+80** | same, dH **+50** |
| R3 wood -> intermediate | A **3.75e6**, Ea 111700, dH **+80** | A **1.0e7**, same Ea, dH **+50** |
| R4 intermediate -> char | A 1.38e10, Ea 161000, dH **- 00** | same A/Ea, dH **- 00** |
| R5 tar -> char | A 1.00e5, Ea 108000, dH - 2 | identical |
| R6 tar -> syngas | A 4.28e6, Ea 108000, dH - 2 | identical |

Provenance of the right-hand column: `docs/comsol/pyrolysis_wood_reaction_parameters.txt`
defines the same six reactions with `DH_t_0 50 kJ/kg` (bounds 1— 00),
`DH_c_0 - 00 kJ/kg` (bounds - 00…−10), `A_is_0 1e7 /s` (bounds 1e4— e9) and
every `*_opt = 0`, each labelled "Initial value for physical parameter".  Those
are the starting point of a parameter estimation, not a fitted result, and the
paper itself notes that A(wood -> intermediate) was adjusted to fit its own
mass-loss data — hence 3.75e6 in Table 10 against 1e7 in the COMSOL file.

R5 and R6 are identical in the two families and also identical to `park5`'s P4
and P5, so the `park5` -> `park6` change is exactly "five reactions -> six
reactions" and the `park6` -> `park6comsol` change is exactly three numbers.

R6 deserves one note: the repository's own `configs/park_open_*.yaml` family
carries A(R6) = 2.14e5, i.e. the published 4.28e6 scaled by 0.05, a calibration
fitted for a 3 mm particle / 45 s residence time (`tests/docs/experiments/park_open_calibration.md`).
These scans use a 12.7 mm sphere, so the published value is used and the R6
calibration is deliberately not inherited.

## §3 Sweep design

Each config is generated from the **same-level `park5` config** by replacing
only the reactions block, the `name:`, the author line and the four output
paths — nothing else.  The builder asserts that each replacement occurs exactly
once and `--check` re-derives the file and compares it byte-for-byte with disk.

| builder | base | output |
|---|---|---|
| `scripts/experiments/build_park6_tscan.py` | `configs/ax_ofcp_T{T}_park5.yaml` | `configs/ax_ofcp_T{T}_park6.yaml` |
| `scripts/experiments/build_park6comsol_tscan.py` | `configs/ax_ofcp_T{T}_park6.yaml` | `configs/ax_ofcp_T{T}_park6comsol.yaml` |

All twelve configs pass `cli -c <config> --check-config` with
`Configuration validation: PASSED (no errors or warnings)`, and both builders'
`--check` mode re-derives its file and compares it byte-for-byte with disk
(`[MATCHES on-disk]` for all six), so each family is reproducible from its builder.

The two families differ in exactly the reaction block plus identity and output paths.
Measured with `scripts/experiments/config_pair_diff.py` (comment-stripped, line numbers
ignored) at 633 K and at 879 K: **331 non-comment lines each, 11 changed** — the three
wood-route `deltaH` (`80000.0` -> `50000.0`), R4's `deltaH`
(`-300000.0` -> `-200000.0`), R3's `rate-constant` (`A: 3.75e6` -> `A: 1.0e7`), the
`name:`/`author:` pair, and the four output paths.  Grid, time step, boundary
conditions, `endTime`, thermal properties and the sampling probes are identical, so a
`park6`/`park6comsol` pair is a **single-variable** comparison of the parameterisation.
(The same instrument reads the `park5` -> `park6` step as 325 -> 331 non-comment lines,
25 changed: six more lines = the added sixth reaction.)

Legs are driven by `scripts/experiments/run_park5_tscan.py --scheme {park5,park6,park6comsol}`,
serially, coldest-last (879 -> 831 -> 783 -> 736 -> 688 -> 633), with `endTime`
inherited per level from the `park5` family: 500 / 600 / 600 / 800 / 1200 /
1500 s.  The driver skips a leg at ~ 98 % coverage and otherwise re-runs it from
zero (whole-leg granularity only), and an ACTIVE canary rejects a leg whose
chemistry never fired.

## §4 Pre-registration

**Written before any `park6` leg of this sweep existed** (`build_park6_tscan.py`
docstring, 22:0x; the sweep started at 22:18).  `park5`, the experiment and the
one archived COMSOL leg were the only data available.

### §4.1 `park6` (Table 10)

- **Q1** `park6` releases ~ 50× more reaction heat than `park5` at every level
  (predicted exothermic budget 369 / 233 / 161 / 115 / 85 / 64 J at
  633 -> 879 K, against `park5`'s measured ~ 2 J).
- **Q2** the extra heat is largest at the cold end, so the `park6` - `park5`
  centre-temperature difference must be ordered 633 > 688 > 736 > 783 > 831 > 879 K.
- **Q3** the open question: whether the experimental peaks
  (+4.0 / +34.0 / +58.6 / +25.3 / - .9 / - 6.0 K) are reachable at all.
- **Q4** no-op guard: `max|dTS|` > 30 K somewhere (the sweep must be a real
  physics change, not a replay).
- **Q5** if `park6` shows rise-peak-decay (`fallback` ~ 0.05 K by
  `park5_overheat_shape.py`) at any level, then the reaction-heat budget is the
  governing quantity and the accepted-limitation framing must be revisited.

Pre-registered arithmetic (isothermal Arrhenius, R = 8.314, m0 = 5.4056e-3 kg):

| T [K] | k(wood鈫抜nter) `park6` | k(wood鈫抜nter) `park6comsol` | share through intermediate, `park6` | share, `park6comsol` | net enthalpy, `park6` [J] | net, `park6comsol` [J] |
|---|---|---|---|---|---|---|
| 633 | 0.002271 | 0.006057 | 22.76 % | 44.01 % | +63.3 | **- 05.5** |
| 688 | 0.01239 | 0.03305 | 14.39 % | 30.95 % | +199.1 | **- 4.3** |
| 736 | 0.04429 | 0.1181 | 9.92 % | 22.71 % | +271.5 | +24.8 |
| 783 | 0.1325 | 0.3533 | 7.11 % | 16.96 % | +317.1 | +86.9 |
| 831 | 0.3569 | 0.9518 | 5.22 % | 12.81 % | +347.7 | +131.7 |
| 879 | 0.863 | 2.301 | 3.95 % | 9.88 % | +368.4 | +163.5 |

`net = |dH(wood鈫抜ntermediate)| 路 m0 - |dH(R4)| 路 m0 路 share` (the wood endotherm
minus whatever the intermediate route's exotherm actually delivers), positive =
net endothermic.  **`park6` is net endothermic at every level; `park6comsol` is
net exothermic at 633 and 688 K and only near-neutral at 736 K.**  The COMSOL
advantage shrinks monotonically from 268.8 J at 633 K to 204.9 J at 879 K.

Note the direction this table corrected: the intermediate route has the lowest
activation energy of the three primaries (111.7 vs 148.0 / 152.7 kJ/mol), but
its pre-exponential factor is ~ 2900× smaller than the tar route's, so the low
Ea only softens the decline of its share with temperature.  The share falls
**monotonically** in both families — it does not peak near 688 K, and the
`--arith` instrument that printed this table is what falsified the hand
arithmetic that first claimed otherwise.

### §4.2 `park6comsol`

- **R1** releases strictly more reaction heat than `park6` at every level.
- **R2** the (`park6comsol` - `park6`) centre-temperature difference is ordered
  633 > 688 > 736 > 783 > 831 > 879 K — largest at the cold end, both because
  the enthalpy gap is widest there and because a joule buys more kelvin at a
  lower bath (cp is constant in these configs).
- **R3** `park6comsol` shows rise-peak-decay at 688 K and 736 K.  The 736 K half
  is **already known, not predicted**: the archived leg reads +12.258 K with
  `fallback` 11.585 K and 50.6 % of the window above bath.  Registered caveat:
  the budget orders the *advantage*, not the *excursion* — the 736 K leg peaked
  on a near-neutral budget, so its excursion is a dynamic build-up-then-release
  of the intermediate pool rather than a budget surplus.  633 K has the largest
  budget advantage but the slowest chemistry (k(wood鈫抰ar) = 0.0066 /s), so its
  excursion is **not decidable by arithmetic**.
- **R4** falsifier: `park6` (Table 10) does **not** peak at 736 K, where its own
  budget is - 71.5 J.
- **R5** no-op guard: `max|dTS|` > 5 K somewhere.
- **R6** at 633 K the two families are nearly identical (corrected reading:
  22.76 % vs 44.01 % share).
- **R7** conversion control: terminal X inside the mass-closure band, ~ 0.98.

### §4.3 Registered but not addressed

The reaction set is the only thing that changed, so two known differences from
the reference remain and are registered as the leading candidates for the
missing amplitude:

1. **Temperature-dependent heat capacity.**  The reference model uses
   `cp_w = 1500 + 1.0路T` and `cp_c = 420 + 2.09路T + 6.85e-4路T虏` (2236 and
   2329 J/kgK at 736 K); these configs use constant 2400 and 1500.
2. **Species molar masses.**  The reference carries tar 0.110 kg/mol and gas
   0.038 kg/mol; the config carries 100 for both.
3. **The frozen-`rhos` divisor** — a defect already registered in
   `ax_exotherm_peak_accepted.md`, not a modelling choice.  The
   reaction-heat routing divides by a heat capacity built from a frozen solid
   density, and `ax_exotherm_criteria.py` prints how far that is from the one
   the local state implies.  Measured at the peak-reaction frame:

   | leg | `C_model` [J/K] | `C_true` [J/K] | amplification |
   |---|---|---|---|
   | m3 736 K (`ofcp_T736_paperprop`) | 8.39 | 2.42 | **3.47×** |
   | six reactions, archived 736 K leg | 9.22 | 4.96 | **1.86×** |

   Same reaction heat therefore buys roughly `1/1.86` of the temperature rise it
   should at that frame.  Correcting the divisor alone would take +12.258 K to
   about +23 K — still short of +58.57 K by ~ .5×, so this widens the gap but
   cannot close it on its own.  The ratio is time-dependent (it follows the
   local solid fraction) and is printed at one frame, so the corrected figure is
   indicative rather than a prediction.

The archived 736 K result is +12.258 K against the experiment's +58.57 K — a
residual factor 4.78, which is the size of the gap these candidates have to
explain.  A fourth candidate is registered in §7: the exotherm arrives as a
burst at a moment when the centre is still far below the bath, so part of the
released heat is spent closing the sensible deficit rather than raising the
peak.

## §5 Results — `park6` (Table 10)

**All six legs are complete** (879 / 831 / 783 / 736 / 688 / 633 K), each reaching
100 % of its canonical `endTime` with `verify_scheme_legs.py --scheme park6 --strict`
reading `present=6 not_run=0 failed=0`, every identity `OK` and every activity canary
`ACTIVE`.  The driver's own completion line in `_tmp/park6_driver.log` is the
authority for a leg being finished; the 633 K leg is the one that had to be rerun
after the machine lost it (§9.2), and it is the one whose classification is closest to
its threshold (§7.1 item 1).

| T[K] | t_end | X_terminal LBM | X exp | X OF | char/m0 | centre peak - wall | t_max | shape | pool [g] | centre/uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| 879 | 500 | 0.822 | 0.829 | 0.816 | 0.178 | -0.978 | 500 (end) | never above bath | 0.2171 | 3.5702 |
| 831 | 600 | 0.811 | 0.809 | 0.809 | 0.189 | +0.029 | 600 (end) | monotone (no excursion) | 0.2937 | 2.7843 |
| 783 | 600 | 0.800 | 0.774 | 0.799 | 0.200 | -0.330 | 600 (end) | never above bath | 0.4243 | 2.0551 |
| 736 | 800 | 0.788 | 0.789 | 0.787 | 0.212 | **+2.033** | 460 | **RISES, PEAKS, DECAYS** | 0.6412 | 1.4732 |
| 688 | 1200 | 0.768 | 0.758 | 0.770 | 0.232 | **+12.758** | 670 | **RISES, PEAKS, DECAYS** | 0.9052 | 1.1622 |
| 633 | 1500 | 0.725 | 0.679 | 0.693 | 0.127 | **+4.175** | 1395 | **RISES, PEAKS, DECAYS** | 1.2163 | 1.0349 |

Readings:

1. **`park6` produces a rise-peak-decay at two levels, and 688 K is much the
   stronger of them.**  At 688 K it reaches **+12.758 K** (falls back 12.093 K,
   `t_cross` 585 s, 51.5 % of the window above the bath) — **37.5 %** of the
   experiment's +34.00 K there.  At 736 K, the level the experiment makes the test
   case (+58.57 K at 433.7 s), it reaches +2.033 K, i.e. 3.5 %.  It is the first
   *published* parameter set in this campaign to peak at all: model-3 and park5
   are both monotone at 736 K (§1), and park5 is monotone everywhere.  It peaks at
   **three** levels, not one — 633 K, 688 K and 736 K — and §7.2 registered the 633 K
   prediction before that leg existed.
2. **The 633 K peak is real but marginal, and it is the campaign's only one whose
   shape classification is close to its own threshold.**  `+4.175 K` at t_max 1395 s
   with `dT(t_end)` still `+4.099 K`, so `fallback = 0.076 K` against the
   pre-registered `>= 0.05 K` test — it clears by 0.026 K.  Two facts must travel with
   that reading: (a) the axis intermediate is **still 102.0 kg/m鲁 at the window end**
   (its peak was 146.7 kg/m鲁 at 960 s), so at the end of the run the particle is still
   draining the pool and the "decay" has barely begun; (b) the exotherm there is the
   family's **largest** (364.9 J delivered, `鈭玅_rxn` - 28.0 J) and arrives while the
   centre is still **10.5 K below** the bath (pool peak at 835 s), which is exactly
   §5.1's timing mechanism.  The classification is what the pre-registered rule says;
   the margin is one 30th of the 688 K leg's `fallback`.
3. **Terminal residue and conversion match the experiment where the windows
   overlap — except at the cold end.**  At 736 K the residue is 0.2119 against the
   experiment's 0.211 and OpenFOAM's 0.2128 (0.4 % of m0), i.e. volatiles 0.7881
   against 0.789.  At 831 K: 0.189 / 0.191 / 0.191.  At 633 K it does not: the
   residue is **0.127** against the experiment's **0.321**, and the terminal
   conversion overshoots by +0.046 — the family's largest mass error and the only
   level where it is the worst of the three schemes (§5.4 reading 2).
4. **No excursion at 783 K or hotter**, the same pattern model-3 shows, and the
   two schemes agree to 0.06 K at 831 K.
5. 879 K is a *deficit* (-0.978 K), as it is for model-3 (-0.902 K); the
   experiment at 879 K is also negative (-16.00 K), so the sign is right and the
   magnitude is ~16x too small -- see §7.3 for why that is not read as a kinetics
   failure.

The last row to land was 633 K, and what it was predicted to do was registered in
§7.2 before its data existed (it did it; the outcome is recorded there).

### §5.1 Energy ledger (measured, all twelve rows)

The reaction heat actually delivered is not the pre-registered budget: the budget
assumed *every* wood molecule routed through the intermediate step decomposes,
while the simulation converts only the intermediate that actually forms.  Both
columns are below, with model-3's as the reference — same instrument, same windows
(`ax_exotherm_criteria.py`).  The snapshot
`_viz_flow_attribution/sweep/park6_scan_snapshot.txt` carries this instrument's
blocks for **879 K only** — it was written while the other legs were still in
flight — so **every row other than 879 K comes from the instrument itself**, not from
that file; the full per-level set lands when the analysis pipeline reruns at 6/6.

| scheme | T[K] | pool exotherm [J] | `鈭玅_rxn dt` [J] | peak-Q frame | `Tbar` there [K] | short of bath [K] | `C_model`/`C_true` | particle-mean max - bath [K] |
|---|---|---|---|---|---|---|---|---|
| park6 | 633 | 364.9 | - 28.0 | 1201 s | 634.58 | **- .58** | 11.82/7.74 = **1.53×** | +2.00 |
| park6 | 688 | 271.6 | - 0.5 | 550 s | 684.87 | 3.13 | 9.51/3.27 = 2.91× | **+5.31** |
| park6 | 736 | 192.4 | - 8.5 | 400 s | 725.75 | 10.25 | 10.15/4.63 = **2.19×** | - .17 |
| park6 | 783 | 127.3 | - 25.5 | 300 s | 751.58 | 31.42 | 9.79/4.14 = 2.36× | - .63 |
| park6 | 831 | 88.1 | - 33.1 | 250 s | 785.03 | 45.97 | 8.76/2.20 = 3.99× | - .54 |
| park6 | 879 | 65.1 | - 00.0 | 200 s | 801.51 | 77.49 | 9.20/3.11 = 2.96× | - .03 |
| m3 | 633 | 328.4 | - 7.9 | 901 s | 634.89 | **- .89** | 10.45/6.14 = **1.70×** | +3.08 |
| m3 | 688 | 404.6 | +22.3 | 450 s | 676.42 | 11.58 | 8.47/2.90 = 2.93× | +3.25 |
| m3 | 736 | 374.8 | +3.2 | 350 s | 716.13 | 19.87 | 8.39/2.42 = 3.47× | - .25 |
| m3 | 783 | 351.9 | - 6.3 | 250 s | 727.37 | 55.63 | 9.16/3.67 = 2.50× | - .64 |
| m3 | 831 | 332.8 | - 3.6 | 200 s | 746.74 | 84.26 | 8.40/2.07 = 4.05× | - .53 |
| m3 | 879 | 316.7 | - 60.8 | 200 s | 807.96 | 71.04 | 8.85/2.90 = 3.05× | - .00 |

Four readings, all from the table above:

1. **The whole-run reaction heat stays net endothermic for `park6` at every one of
   the six levels** (`鈭玅_rxn dt` = - 0.5 — - 28.0 J) — including all three legs that
   peak, and most strongly at 633 K (- 28.0 J, its largest pool, 364.9 J).  The
   excursion is therefore **not** a budget surplus; it is a *timing*
   effect, a burst of exotherm arriving while the sensible deficit is still
   closing.  That is the candidate §4.3 registered, now measured.
2. **The shortfall at the peak-reaction frame separates every row in this table.**
   All five legs whose peak-Q frame fires within **11.58 K** of the furnace peak
   (model-3 633 at - .89 K, `park6` 633 at - .58 K, `park6` 688 at 3.13 K,
   `park6` 736 at 10.25 K, model-3 688 at 11.58 K) show a rise-peak-decay; all seven
   at **~ 19.87 K** do not
   (`m3` 736 is the nearest miss at 19.87 K, then
   `park6` 783 at 31.42 K, and model-3's whole warm column out to 84.26 K).  This
   is reading 1 seen from the other side: what decides the excursion is whether the
   heat arrives while the particle is still far from the bath, not how much heat
   there is.  Registered as a candidate with a falsifier in §7.1 item 3.
3. **`park6` reaches a positive particle-mean temperature at 688 K** (+5.31 K at
   650 s, against model-3's +3.25 K at 600 s): the whole particle — not just the
   axis — goes above the furnace, which is what a bulk exotherm looks like.  At
   736 K `park6`'s particle mean stays **negative** (- .17 K) even though its
   centre peaks, so the two peaking levels are not the same event at two sizes.
4. **`park6`'s peak power is not larger than model-3's**: 1.337 W against 1.669 W at
   736 K, and 1.122 W against 1.466 W at 688 K — both on a pool ~33 % smaller —   while producing the *larger* excursion at 688 K.  Amplitude follows neither the
   pool nor the power (§7.1).

   **Two different quantities are both called "peak power" in this report.**  The
   column in this item is `Q_rxn` at the peak-reaction frame, from
   `ax_exotherm_criteria.py` — the local reaction heat *rate*.  §7.1's `P_peak` is
   `drain × |dH_pool|`, from `ax_centre_species_probe.py` — the pool's drain-rate
   proxy.  They are not interchangeable, and no row of one table is ever compared
   with a row of the other; this ambiguity was found by the independent audit
   (§9.3, item D2) and is left in place deliberately rather than renamed, because
   both instruments' outputs are archived under these labels.

### §5.2 Reconciliation with the pre-registered Q1鈥換5

§4.1 registered five decidable questions before any `park6` leg existed.  Outcome
on the four complete levels:

| Q | pre-registered claim | outcome |
|---|---|---|
| Q1 | `park6` releases **~ 50×** more reaction heat than park5 at every level | **not met** — the instrument's own delivered-exotherm column reads 13— 8× (736: 192.4/7.0 = 27.5×; 783: 127.3/6.5 = 19.6×; 831: 88.1/5.7 = 15.5×; 879: 65.1/4.9 = 13.3×).  park5's few joules are an *upper bound* (most of its tar leaves the particle), so against park5's energy-balance-implied ~ .6 J the ratio is 41— 20× and still misses 50× at the hot end.  The direction holds and `park6` does run warmer; the factor does not. |
| Q2 | the extra heat is largest at the cold end, so the `park6 - park5` centre difference is ordered 633 > 688 > 736 > 783 > 831 > 879 | **not testable as stated** — park5 peaks nowhere (§1), so at 736 K and above it has no excursion whose amplitude can be ordered against `park6`'s.  The two families differ in shape, not by a scale factor. |
| Q3 | are the experimental peaks (+4.0 / +34.0 / +58.6 / +25.3 / - .9 / - 6.0 K) reachable? | **shape yes, amplitude partly** — `park6` peaks at **688 K and 736 K**: **+12.76 K, i.e. 37.5 % of the experiment's +34.00 K** at 688 K, and +2.03 K (3.5 %) at 736 K.  The shape is reachable with a published parameter set, and the amplitude reaches ~38 % at the level the experiment's own record makes the second-largest.  The largest excursion (+58.57 K at 736 K) is **not** reached. |
| Q4 | `park6` must not be a no-op replay (`max\|dTS\| > 30 K` somewhere) | **met** — the four-source table's `max\|dTS\|` reads 10.26 / 27.03 / 34.75 / 37.96 / **39.42** / **39.36** K at 633-> 79 K (met at 736 K and above), and that table is now **inside `park6_scan_snapshot.txt`** rather than only in a scratch run, so this row is verifiable from an in-version-control artifact (it was not before — §10 item 10). |
| Q5 | if `park6` shows rise-peak-decay anywhere then the exotherm budget IS the governing quantity and the accepted-limitation framing must be revisited | **the consequent is falsified** — `park6` does show rise-peak-decay (736 K), but §5.1 shows its budget is net **endothermic** there.  What governs is the *timing* of the exotherm against the sensible deficit, not its size.  The accepted-limitation framing does need revisiting, for the shape reason rather than the budget reason. |

### §5.3 Park's own F3 ruler: the centre against its own surface

Park states F3 as the centre overshooting **the surface** by 10— 0 K — not the
furnace wall.  The two rulers differ materially, because the experimental surface
never reaches its set-point: its peak sits **6.1— 4.0 K below the wall at all six
levels** (`data/reference/park_macro_tga/fig3/manifest.csv`).  The wall-referenced
number understates the excursion the experiment actually shows.

`scripts/experiments/ax_exp_feature_score.py` scores the peak-based form
`pgap = Tc_max - max(Ts)` for every scheme against the digitised Fig. 3 curves — the same twelve curves the manifest was built from.  Its **reference self-check**
re-derives the manifest's hot spots from the CSVs and agrees to **0.0000 K** at
every level, so the instrument is demonstrably reading those curves and not a
lookalike.

| level | experiment | m3 | park5 | park6 | park6comsol |
|---|---|---|---|---|---|
| 633 | +15.46 | +5.46 | +0.96 | **+4.08** | pending |
| 688 | +43.59 | +7.85 | +1.24 | **+11.71** | pending |
| 736 | **+64.46** | +1.35 | +1.21 | **+2.91** | **+12.61** |
| 783 | +37.34 | +0.67 | +0.06 | +0.70 | pending |
| 831 | +8.11 | +1.02 | +0.83 | +1.01 | pending |
| 879 | - .34 | +0.13 | - .30 | +0.06 | pending |

The park6comsol 736 K row is the archived reference-parameter leg
(`_archive/park6_comsol_0543`, read through `LBM_SAMPLING_ROOT`); its
`hot` reads +12.26 K, reproducing the previously measured +12.258 K.

The **reference** sources on this same ruler — the experiment, and OpenFOAM's two
meshes at both its readings — are computed by
`scripts/experiments/of_reference_f3.py` and tabulated in §7.3, where they are what
shows the gap to be an implementation property rather than a kinetics one.

Three readings:

1. **Every scheme puts its maximum at the wrong furnace level, and in the same
   direction.** The experiment's F3 is non-monotone and peaks at **736 K**;
   `park6` peaks at **688 K** (+11.71 K) and falls to +2.91 K at 736 K, and m3 also
   peaks at 688 K (+7.85 K, falling to +1.35 K at 736 K).  Two independent
   parameterisations of the published network, displaced the same way — which the
   wall-referenced table could not show, because there m3's 633 K and 688 K rows
   look like successes.
2. **No scheme is close in amplitude, but `park6` gets much closer than the
   wall-ruler table suggested.** Its best row is **+11.71 K against the
   experiment's +43.59 K there = 26.9 %**; at 736 K it is 4.5 % of +64.46 K.  The
   reference-parameter sister family reaches **19.6 %** at 736 K and m3 **2.1 %**.
   Both six-reaction families are the two closest, and they are closest at
   *different* temperatures.
3. **The sign of F3 is not diagnostic.** The instantaneous centre-minus-surface
   gap `Ts(t_Tc_max) - Tc_max` is negative for *every* scheme at almost every
   level — park5 included, at levels where it shows no excursion at all — because
   the surface sits below the wall the whole run.  Only the **amplitude** and its
   **temperature dependence** separate the schemes.  This is a real caution for
   anyone reading Park's F3 as a yes/no test: it is not one.

### §5.4 The other half of the objective: conversion-curve agreement

`ax_exp_feature_score.py` also scores the conversion *curve* — `rmseX` (RMS of
`X(t) - X_exp(t)`) and `biasX` (mean signed difference), both in conversion units,
compared on **the experiment's own time grid** because the two windows differ by
level (633 K: theirs ends at 1000 s, ours at 1500 s; 879 K: theirs at 360 s, ours
at 500 s).  `X = 1 - (wood + intermediate + char)/m0` for us, `X = 1 - m/m0` for
Park's macro-TGA record; tar and syngas are excluded from our numerator precisely
because they leave through the outlet, which is the mass the balance loses.

| level | m3 | park5 | park6 | park6comsol |
|---|---|---|---|---|
| 633 | 0.020 (- .014) | 0.036 (- .010) | **0.037 (- .023)** | pending |
| 688 | 0.051 (+0.033) | 0.062 (+0.045) | **0.047 (+0.029)** | pending |
| 736 | 0.070 (+0.042) | 0.072 (+0.048) | **0.061 (+0.035)** | **0.125 (- .082)** |
| 783 | 0.080 (+0.056) | 0.078 (+0.053) | 0.069 (+0.045) | pending |
| 831 | 0.104 (+0.076) | 0.101 (+0.076) | 0.094 (+0.068) | pending |
| 879 | 0.089 (+0.057) | 0.088 (+0.062) | 0.082 (+0.053) | pending |

`rmseX (biasX)`, dimensionless.  The 736 K `park6comsol` row is the archived
reference-parameter leg.

The same numbers drawn as curves: `plot_conversion_verdict.py` puts `X(t)` for every
scheme beside the wide translucent macro-TGA record, and next to it the **residual**
`X(scheme) - X(experiment)` on the experiment's own grid — the residual panel is what
makes reading 1 below visible at a glance, since the left-hand curves overlap almost
exactly while the right-hand ones hump to +0.10— 0.16 around 200— 00 s and decay
back to +0.01— 0.05.  Plate: `_viz_flow_attribution/sweep/conversion_verdict.png`
(hash in §9).

Three readings:

1. **The disagreement is a rate error, not a terminal offset.** Terminal conversion
   matches to ~ 0.05 everywhere, yet the mid-curve RMSE is 2— 0 points: every
   scheme is *ahead* of the experiment through the middle of the run, and the bias
   grows with temperature (+0.03 — +0.08 K per unit conversion above 633 K) before
   the curve catches up.  At 633 K the sign flips (- .01) — the scheme is slightly
   slow there.  A terminal-X table cannot see any of this.
2. **`park6` is the closest of the three at every level except 633 K** —   0.047 / 0.061 / 0.069 / 0.094 / 0.082 against m3's
   0.051 / 0.070 / 0.080 / 0.104 / 0.089 and park5's
   0.062 / 0.072 / 0.078 / 0.101 / 0.088 (688 -> 879 K) — and carries the smallest
   positive bias at every level (+0.029 at 688 K against m3's +0.033 and park5's
   +0.045).  So on the mass side the published six-reaction set is a genuine, if
   modest, improvement — and its **best** level is 688 K, the same level where its
   thermal excursion is largest.
   **633 K is the exception, and it is a large one**: there `park6` reads
   `rmseX` 0.037 / bias - .023 against m3's 0.020 / - .014 and park5's 0.036 /
   - .010, i.e. the *worst* mass curve of the three, and its terminal conversion
   overshoots by **+0.046** (0.7249 against 0.6790) while it leaves only
   **`char/m0` 0.127** where the experiment leaves 0.321 and model-3 leaves 0.247.
   The published set's advantage does not extend to the cold end: there it converts
   too much and leaves too little solid.
3. **The campaign's central trade-off, stated numerically.**  The
   reference-parameter sister family is the *only* configuration that reproduces
   the peak's magnitude (§5.3: +12.61 K = 19.6 % of +64.46 K), and it has the
   *worst* conversion agreement of any scheme by roughly a factor of two
   (`rmseX` 0.125 against park6's 0.061) with the **opposite sign** of bias
   (- .082: it does not convert enough).  Consistently, its 736 K char residue is
   **0.4174** `char/m0` against the experiment's 0.211 — 1.98×.  Its extra peak
   amplitude is bought with a mass balance wrong by a factor of two.  **No tested
   parameterisation of the published six-reaction topology reproduces the peak and
   the residue at the same time**, and this is the sharpest form the campaign's
   answer can take.

### §5.5 Are these amplitudes resolution-limited?

The centre probe is written **every 5 s** (every level; `sweep_leg_guard` reads the
two-column CSVs directly).  A peak that is only tens of seconds wide could therefore
be under-read, which would make every amplitude in this report a lower bound rather
than a measurement.  Checked by fitting a three-point parabola through the sample
neighbourhood of each peak:

| leg | sampled peak | parabola vertex | correction |
|---|---|---|---|
| `park6` 688 K | +12.7580 K @ 670 s | 669.97 s | **+0.00000 K** |
| `park6` 736 K | +2.0330 K @ 460 s | 459.91 s | **+0.00003 K** |
| archived reference-parameter 736 K | +12.2578 K @ 395 s | 393.94 s | **+0.0124 K** |

Both corrections are ~0.1 % of the amplitude they correct, so the 5 s grid resolves
these excursions and the readings stand as measured.  (The same three samples also
show the shape is a smooth hump, not a one-step spike -- unlike the OpenFOAM
full-resolution peaks discussed in §7.3, which the 1 s resample does not reproduce.)

### §5.6 Where the peak actually is: not off-centre, not a sliver cell

The centre probe is a **point** at `r = dx/2` on the equator, so a hot spot that sat
off-axis would be missed, and a cell that is only a sliver of solid has a tiny heat
capacity that can fabricate a hot spot.  Both hazards were raised against this
campaign's readings before (the 736-879 K shoulder maximum of model-3 is a
cut-cell artefact that survives halving `dx` only by moving back to the axis), so
the amplitude claim is checked the same way here:

`scripts/experiments/ax_hotspot_location_check.py --scheme park6` reads each leg's
checkpoint and reports the centre probe, the maximum restricted to **fully solid**
cells (the like-for-like comparison), and the maximum over **every** cell holding
any particle at all, with its solid fraction:

| scheme | T[K] | frame | probe | full cells | location | on axis | any particle cell | its solid fraction |
|---|---|---|---|---|---|---|---|---|
| `park6` | 633 | **1401 s** | **+4.175** | **+4.175** | (0.5, 150.5) | **yes** | **+4.175** | **0.600** |
| `park6` | 688 | 650 s | **+12.310** | **+12.310** | (0.5, 150.5) | **yes** | **+12.310** | **0.600** |
| `park6` | 736 | 450 s | **+1.788** | **+1.788** | (0.5, 150.5) | **yes** | **+1.788** | **0.600** |
| `park6` | 783 | 600 s | - .330 | +0.418 | (5.5, 161.5) | no | +0.744 | 0.239 |
| `park6` | 831 | 600 s | +0.029 | +0.527 | (5.5, 161.5) | no | +0.909 | 0.239 |
| `park6` | 879 | 500 s | - .978 | +0.469 | (5.5, 161.5) | no | +0.881 | 0.239 |

Three readings:

1. **At all three levels where `park6` peaks, the global maximum over every
   particle-bearing cell — sliver cells included — is the campaign's own probe cell**:
   on the axis, `solid = 0.600` (fully solid), same value.  So neither the 688 K
   `+12.758 K`, the 736 K `+2.033 K` nor the 633 K `+4.175 K` excursion is an
   artefact of probing a point, of the axis boundary condition, or of a cut cell.
   This is the check the earlier model-3 shoulder maximum failed.
   **One cell of this table was superseded, and how it changed is the point.**  The
   instrument picks the frame nearest the centre's peak time, so the row it returns
   depends on how much of the leg exists: the 633 K row was first read at 00:2x while
   that leg was only ~450 s into a 1500 s window, and it reported
   `probe - 5.401 / full - 3.841 / any - 1.458 @(2.5,138.5) solid=0.019` — i.e. a
   *sliver-cell maximum that the probe misses*, the opposite of the 688/736 K
   verdict.  Re-read on the completed leg (the 1401 s frame, next to the peak at
   1395 s) it is `probe +4.175 / full +4.175 / any +4.175 @(0.5,150.5) solid=0.600`.
   The mid-run row is a reading of a leg still climbing out of ambient, not a
   property of the level; it was replaced above and is preserved here.
2. **The sliver-cell artefact is real but confined to the levels that do not peak**:
   at 783/831/879 K the any-cell maximum (+0.744 / +0.909 / +0.881 K) exceeds the
   probe (- .330 / +0.029 / - .978 K) in cells at `solid = 0.239`, one cell outside
   the nominal sphere radius.  It is sub-kelvin and it never changes a sign or a
   classification anywhere in this report.
3. **Frame note**: this instrument reads checkpoint frames, so its 688 K row is the
   650 s frame (+12.310 K, still rising) against the 5 s series maximum
   +12.758 K @ 670 s in §5.  That is the sampling instant, not a disagreement.

## §6 Results — `park6comsol`

The sister family: the same six-reaction topology as §2, but with the reference
model's own parameter-estimation **initial values** rather than Park's published
Table 10 fit.  Exactly three numbers differ (wood routes +50 instead of +80 kJ/kg,
`intermediate -> char` - 00 instead of - 00 kJ/kg, and wood鈫抜ntermediate
`A = 1.0e7` instead of `3.75e6`); everything else — grid, boundary conditions,
`endTime` per level, species set, the D0 drying step — is identical by
construction, and `config_pair_diff.py` measures the difference as 11 changed
lines.  It is in scope because the user chose it (m00926: "Table 10 now (running),
then park6comsol at all six levels"), and because it is the parameter set under
which the model **does** reproduce a rise-peak-decay excursion at 736 K (§5.3:
`pgap` +12.61 K against the experiment's +64.46 K, 19.6 %).

One row is already measured — the leg run on 05:43, which is why §8
exists; **the six-leg sweep that produces the rest launches when the `park6` 633 K
leg settles.**

Pre-flight before launching a ~4 h sweep (all six configs read directly, no loader):
each carries a run name distinct from every `park6` name
(`ax_ofcp_T633_park6comsol` — `ax_ofcp_T879_park6comsol`), the canonical per-level
`endTime` (1500 / 1200 / 800 / 600 / 600 / 500 s, i.e. 5200 s of physical time), and
its own `output_dir: sampling_ofcp_T{T}_park6comsol`; no `sampling_ofcp_T*_park6comsol`
directory exists yet, so the driver's coverage rule will run all six rather than skip
any — which is exactly the check the collision (§8) would have failed.  The
already-measured 736 K row:

| T[K] | shape | `dt_max` | `fallback` | above bath | `pgap` (exp +64.46) | `char/m0` (exp 0.211) | `rmseX` | `biasX` |
|---|---|---|---|---|---|---|---|---|
| 736 | **RISES, PEAKS, DECAYS** | +12.26 K | 11.59 K | 50.6 % | **+12.61 K (19.6 %)** | **0.4174 (1.98×)** | 0.125 | **- .082** |

That single row carries the campaign's sharpest tension, so it is stated here
rather than only in the tables: this is the parameterisation that gets the peak
*best* and the residue *worst*, and §5.4 shows the two are not independent.

**First live row of the six-leg sweep (879 K, complete at 03:3x, one of six).**  The
879 K leg finished while this section was being written, and it is the second
independent measurement of the same trade-off — at the opposite end of the
temperature range:

| T[K] | shape | `pgap` (exp) | terminal residue ratio (exp = 1) | `rmseX` | stored pool | `centre/uniform` |
|---|---|---|---|---|---|---|
| 831 | monotone (no excursion), `fallback` 0.000, 5.8 % of the window above bath | **+0.18 K** (exp - .93) | **2.09×** (exp 0.809) | 0.099 | 0.6058 g @145 s | 2.7994 |
| 879 | no excursion (`pgap` is the `dt_max`; the leg never crosses the bath) | **+0.44 K** (exp - .34) | **2.07×** | 0.113 | 0.4524 g @120 s | 3.5577 |

Read against their same-level siblings (`m3` 1.06× and `park6` 1.04× at 879 K; `m3`
1.00× and `park6` 0.99× at 831 K), the reference-parameter family's residue ratio is
**twice the experiment's at both hot-end levels** — the same defect the archived
736 K leg showed (1.98×), now measured on legs this campaign ran rather than on the
archived one.  Two further readings the same legs give:

- **the family's hot end behaves like `park6`'s, not like a stronger `park6`**: at
  831 K it is `monotone` with `pgap` +0.179 K (`park6`: +0.029 K) and at 879 K it
  never crosses the bath (`park6`: `pgap` - .978 K).  Both are consistent with §7.2's
  registered prediction that this family peaks at 633/688/736 K and **not** at
  783/831/879 K — two of the three "not" rows have now landed, and neither falsifies.
- **it stores roughly twice the pool without converting**: at 879 K the pool peaks at
  0.4524 g against `park6`'s 0.2171 g, and at 831 K 0.6058 g against `park6`'s
  0.2937 g, while its `centre/uniform` (3.56 / 2.80) is essentially `park6`'s
  (3.57 / 2.78).  So the extra pool is *not* more axis-concentrated; it is simply
  larger and leaves more char behind.

Registered as **live 2/6 partial-coverage** readings: four levels of this family are
still running, these rows are quoted from the legs' own sampling directories, and no
family-level conclusion is drawn here until all six land.

**Why the six-leg sweep should reproduce that row.**  The archived leg was built by
an *earlier session's* builder from `configs/ax_ofcp_T736_paperprop.yaml`, while the
family configs were built by `scripts/experiments/build_park6comsol_tscan.py` from
`configs/ax_ofcp_T736_park6.yaml` — two independent paths.  Comparing the archived
leg's base directly against the family's config for the same level
(`config_pair_diff.py configs/ax_ofcp_T736_paperprop.yaml
configs/ax_ofcp_T736_park6comsol.yaml`) reads **313 -> 331 non-comment lines, 58
differing lines = 29 changed**, and *every* changed line is inside the reactions
block, the four output paths, or the name/author: a scan of the changed lines for
`endTime`, `Trange`, `solidCp`/`solidCond`, `probe`, `emissivity`,
`capacity`/`conductivity`, `dt`/`dx`, `moisture`, `initialCondition` and `boundary`
returns **nothing**.  The family builder's `--check` also reproduces the file on
disk byte-for-byte (`[MATCHES on-disk]`).  So the sweep's 736 K leg is the same
physical setup as the archived one, and the row above is a **prediction with a
date**, not a copy — if the rerun disagrees, the difference is dynamics, not setup.

<!-- PARK6COMSOL_TABLE -->

## §7 Verdict on the exothermic peak

The decision rule is fixed here, before the legs land, so that the verdict is a
reading rather than a judgement made after the numbers are in.  For each scheme and
furnace level, take the centre-temperature series (`TS_center_point`) over the whole
complete window and classify it by `dT_max = max(TS) - T_bath` and
`fallback = dT_max - (TS(t_end) - T_bath)`:

| classification | condition | meaning |
|---|---|---|
| `RISES, PEAKS, DECAYS` | `dT_max > 0` and `fallback >= 0.05 K` | a genuine thermal excursion |
| `monotone (no excursion)` | `dT_max > 0` and `fallback < 0.05 K` | saturating approach to the bath |
| `never above bath` | `dT_max <= 0` | the centre never passes the furnace temperature |

A scheme **reproduces the exothermic peak** at a level iff it classifies
`RISES, PEAKS, DECAYS` there.  Two asymmetric consequences of that rule are
pre-registered so they cannot be argued away later:

- The experiment itself has **no positive excursion** at 831 K and 879 K (- .93 K and
  - 6.00 K: a deficit, not a peak).  A `RISES, PEAKS, DECAYS` reading at either level
  is therefore a **false positive**, not a success, and is reported as one.
- The two levels that matter are 736 K (+58.57 K, the largest excursion in the record)
  and 688 K (+34.00 K, the second largest).  A scheme that peaks only elsewhere has
  not answered the question that motivated this campaign.

**Where the campaign stands on that rule.**  Counting only complete legs: `park6`
peaks at **688 K and 736 K**; the archived reference-parameter leg peaks at
**736 K**; model-3 peaks at **633 K and 688 K**; park5 peaks **nowhere**.  So the
published six-reaction set is the only scheme that peaks at one of the two test
levels *and* produces a non-negligible amplitude there (37.5 % of +34.00 K at
688 K).  No scheme peaks at both test levels, and at 736 K — the experiment's
largest excursion — the best amplitude in the field is the reference-parameter
leg's 19.6 %, against `park6`'s 4.5 % and model-3's 0.75 %.

Classification: `scripts/experiments/park5_overheat_shape.py --scheme <s>`.
Amplitude against the digitised record:
`scripts/experiments/ax_centre_hotspot_table.py --legs <leg> --ref-dt <dt> --ref-t <t>`
(each level has its own reference — a reference borrowed across temperatures is a
wrong ruler).  Reaction-heat timing and the sensible gap it competes with:
`scripts/experiments/ax_pool_release.py --scheme <s>`.  Results are quoted per level
in §5 and §6.

### §7.1 Where the exotherm is generated, and how much of it is stored

The three schemes that build a solid intermediate pool can be compared directly,
because a centre point probe of a solid species' `.S` field is a **physical
density**: `wood_center_point.csv` starts at exactly `m0/V = 630.0 kg/m3`
(`m0 = 5.4056e-3 kg`, `V = 8.584e-6 m3`), and `char_center_point.csv` ends at the
uniform-average char density.  So `centre / (pool_mass/V)` measures how strongly
the pool concentrates on the axis, and `drain_rate x |dH_pool|` is the reaction
power the centre actually feels.  Instrument:
`scripts/experiments/ax_centre_species_probe.py --scheme m3,park6,park6comsol`
(`dH_pool` is the enthalpy of the reaction that consumes the pool: `-210 kJ/kg`
for model-3's `char1 -> char + gas`, `-300` for Table 10's
`intermediate -> char`, `-200` for the reference-parameter variant).

| scheme | T[K] | pool peak [g] | t_pool [s] | centre/uniform | drain [mg/s] | P_peak [W] | shape |
|---|---|---|---|---|---|---|---|
| m3 | 633 | 1.7752 | 650 | 1.0371 | 1.9505 | 0.4096 | RISES, PEAKS, DECAYS |
| m3 | 688 | 1.3564 | 345 | 1.2020 | 7.3750 | 1.549 | RISES, PEAKS, DECAYS |
| m3 | 736 | 0.9521 | 235 | 1.5884 | 8.5767 | 1.801 | monotone (no excursion) |
| m3 | 783 | 0.6412 | 180 | 2.2308 | 7.8890 | 1.657 | never above bath |
| m3 | 831 | 0.4585 | 150 | 2.9643 | 7.0903 | 1.489 | monotone (no excursion) |
| m3 | 879 | 0.3475 | 125 | 3.7562 | 6.4239 | 1.349 | never above bath |
| park6 | 633 | 1.2163 | 835 | 1.0349 | 0.7582 | 0.2274 | **RISES, PEAKS, DECAYS** |
| park6 | 688 | 0.9052 | 400 | 1.1622 | 3.7913 | 1.137 | **RISES, PEAKS, DECAYS** |
| park6 | 736 | 0.6412 | 265 | 1.4732 | 5.0859 | 1.526 | **RISES, PEAKS, DECAYS** |
| park6 | 783 | 0.4243 | 195 | 2.0551 | 4.7008 | 1.410 | never above bath |
| park6 | 831 | 0.2937 | 160 | 2.7843 | 4.1946 | 1.258 | monotone (no excursion) |
| park6 | 879 | 0.2171 | 135 | 3.5702 | 3.7629 | 1.129 | never above bath |
| park6comsol | 736 | 1.3077 | 245 | 1.4634 | 12.7284 | 2.546 | **RISES, PEAKS, DECAYS** |

What this table says, once the out-of-sample row had landed:

1. **The stored pool mass does NOT decide the outcome -- the rule registered
   before that row existed is falsified.**  The rule was "peaks at a pool of
   `>= 1.31 g`, no peaks at `<= 0.95 g`"; `park6` at 736 K breaks it with a pool
   of **0.6412 g** and a `RISES, PEAKS, DECAYS` shape (+2.033 K, 45.3 % of the
   window above the bath).  The 736 K triple is what makes the failure decisive,
   because all three legs share one bath temperature and differ only in
   chemistry: `park6comsol` (pool 1.3077 g, drain 12.73 mg/s, 2.55 W) peaks,
   `park6` (0.6412 g, 5.09 mg/s, 1.53 W) peaks **with less stored pool, less drain
   and less power than** `m3` (0.9521 g, 8.58 mg/s, 1.80 W), and `m3` is monotone.  At
   fixed `T_bath` neither the stored mass, nor the drain rate, nor the peak
   reaction power orders the outcome.  The 688 K row falsifies it a second time and
   more cheaply: `park6` stores only **0.9052 g** there — inside the `<= 0.95 g`
   no-peak band the rule defined — and peaks anyway (+12.758 K, 51.5 % of its
   window above the bath).
2. **The 688 K row confirms the concentration candidate out of sample.**  §7.2
   registered the prediction "peaks, pool ~0.88 g, ratio ~1.12" before that leg
   ran; measured: **peaks, pool 0.9052 g, ratio 1.1622** — 2.9 % and 3.8 % from the
   prediction, and on the correct side of the `1.4732` threshold.  The candidate
   therefore reads: every row with `centre/uniform <= 1.4732` peaks (6 of 6) and
   every row at `>= 1.5884` does not (7 of 7), and it has survived tests on two rows
   that did not exist when it was written (688 K and 633 K — the latter predicted
   0.96 against a measured 1.0349, still 30 % below the threshold).
   **How much of this candidate survives a collinearity test** (measured on the 6/6 artifact, `ax_centre_species_probe.py --scheme park5,m3,park6`,
   the `inter` row's `centre/uniform` cell): the ratio is **strictly monotone in bath
   temperature inside each scheme** — model-3 `1.0371 / 1.2020 / 1.5884 / 2.2308 /
   2.9643 / 3.7562` and `park6` `1.0349 / 1.1622 / 1.4732 / 2.0551 / 2.7843 /
   3.5702` at 633 -> 879 K — and inside each scheme the peak/no-peak cut falls exactly
   at the temperature cut.  So **all thirteen rows are equally consistent with a pure
   bath-temperature threshold**, and the candidate's entire discriminating power
   rests on the one temperature where two schemes' outcomes differ: the 736 K triple,
   where the ratio orders `park6comsol 1.4634` (peaks) `< park6 1.4732` (peaks)
   `< m3 1.5884` (does not).  **One same-temperature comparison is what separates
   this candidate from "cold legs peak, hot legs do not."**  It also does **not**
   track amplitude: at 688 K the cross-scheme ratio order is
   m3 `1.2020 > park6 1.1622` while the amplitudes run the other way
   (m3 `+8.031 K` vs `park6` `+12.758 K`), so at best it indexes the **binary**
   outcome, never the size of the excursion.
3. **A better-motivated candidate, which also separates every row: the sensible
   shortfall when the exotherm peaks.**  §5.1's ledger gives the particle-mean
   shortfall at each leg's **peak-Q frame** (`ax_exotherm_criteria.py` — the frame of
   maximum `Q_rxn`, *not* the frame of maximum pool mass, which is what
   `ax_pool_release.py`'s `dT@peak` column reports; the two differ by hundreds of
   kelvin at the hot end), and it orders the outcome with a wide gap
   — peaks at - .89 / 3.13 / 10.25 / 11.58 K, no peak at 19.87 K and above.  Unlike
   `centre/uniform` this *is* the mechanism rather than a proxy for it: heat
   released while the particle is still far below the bath closes the deficit
   instead of overshooting it.  It is not an independent predictor, though, since
   in these legs the pool fires progressively earlier — and the particle is
   progressively closer to the bath — as the furnace heats.
   **Falsifier, registered before the 633 K row exists:** a peaking leg whose
   peak-Q shortfall is `>= 20 K`, or a monotone leg whose shortfall is `<= 12 K`,
   kills this candidate.  The 633 K leg is that test and it is the hardest case:
   the slowest chemistry (`k_t = 0.0066 /s`) in the longest window (1500 s).
4. **The six-reaction COMSOL parameterisation is not exotic in this table** -- its
   736 K pool (1.3077 g) and drain (12.73 mg/s) are the second-largest here,
   and its 2.546 W (= 12.73 mg/s × its own **- 00** kJ/kg, *not* Table 10's 300) is
   1.41× model-3's 736 K power of 1.801 W.  The +12.258 K excursion is the
   response to the largest stored pool combined with the smallest wood endotherm
   (+50 vs +110 kJ/kg), not to a different mechanism.

**Live prediction, registered before the row exists.**  Table 10's
`wood -> intermediate` has `A = 3.75e6` against the COMSOL set's `1.0e7`, so at
736 K it should route markedly less wood through the intermediate and store a
**smaller pool than 1.3077 g**.  If rule 1 holds, `park6` at 736 K must classify
`monotone (no excursion)`; a `RISES, PEAKS, DECAYS` reading there with a pool
below 1.31 g **falsifies rule 1**.  The row was still running when this paragraph
was written (783 K in progress), so this is a genuine out-of-sample test rather
than a fit.

**Outcome: FALSIFIED.**  The row landed with a pool of **0.6412 g** -- well below
the 1.3077 g the prediction named -- but classified `RISES, PEAKS, DECAYS`
(+2.033 K at 460 s, `fallback` 1.471 K).  The size half of the prediction held and
the shape half did not, so rule 1 is dead and item 1 above records its
replacement.  This is the campaign's second registered prediction to be settled by
measurement (the first, §7's decision rule, held); it is recorded rather than
repaired because the failed rule is what tells us the stored mass is not the
controlling quantity.

### §7.2 Pre-registration (its `park6` half is now resolved on all six rows; the `park6comsol` half remains)

Six legs have no data yet: the six `park6comsol` levels (the archived 736 K leg
counts as its 736 K row).  The `park6` half of every prediction below is now
measured.  Both families are generated from the same configs as the measured legs
(one reactions block apart), so the measured rows support a prediction stated
*before* the data lands.

At a fixed bath temperature each family tracks model-3 by an almost constant
factor.  Measured ratios `park6 / m3`: pool `0.674 / 0.662 / 0.641 / 0.625` and
axis concentration `0.928 / 0.921 / 0.939 / 0.951` at 736 / 783 / 831 / 879 K.
The reference-parameter family has one measured level (736 K): pool `1.374x`,
concentration `0.921x`.  Applying those factors to model-3's six measured levels
(the pool column uses the four-level **mean** factor `0.650`; the ratio column uses
the single measured 736 K concentration factor `0.928` — the four-level mean `0.935`
would give `0.97` instead of `0.96`, immaterial against a threshold at `1.4732`):

| T[K] | m3 pool [g] | m3 ratio | park6 pool (pred) [g] | park6 ratio (pred) | park6comsol pool (pred) [g] | park6comsol ratio (pred) |
|---|---|---|---|---|---|---|
| 633 | 1.7752 | 1.0371 | 1.15 | 0.96 | 2.44 | 0.96 |
| 688 | 1.3564 | 1.2020 | **0.9052 (measured)** | **1.1622 (measured)** | 1.86 | 1.11 |
| 736 | 0.9521 | 1.5884 | 0.6412 (measured) | 1.4732 (measured) | 1.3077 (archived) | 1.4634 (archived) |
| 783 | 0.6412 | 2.2308 | 0.4243 (measured) | 2.0551 (measured) | 0.88 | 2.06 |
| 831 | 0.4585 | 2.9643 | 0.2937 (measured) | 2.7843 (measured) | 0.63 | 2.73 |
| 879 | 0.3475 | 3.7562 | 0.2171 (measured) | 3.5702 (measured) | 0.48 | 3.46 |

**Prediction, registered before those rows exist.**  Under the `centre/uniform`
candidate of §7.1 item 2 (peaks at `<= 1.4732`, no peak at `>= 1.5884`):

- `park6` classifies `RISES, PEAKS, DECAYS` at **688 K and 633 K**, and no
  excursion at 783 / 831 / 879 K (already measured) -- i.e. it peaks at its three
  coldest levels and nowhere else.
- `park6comsol` classifies `RISES, PEAKS, DECAYS` at **633 / 688 / 736 K** and no
  excursion at 783 / 831 / 879 K.

**Falsifiers.**  (a) either family reading `monotone (no excursion)` at 688 or
633 K with a measured concentration `<= 1.47` kills the candidate; (b) either
family reading `RISES, PEAKS, DECAYS` at 783 K or hotter with a measured
concentration `>= 1.59` kills it.  The stored-mass rule of §7.1 is also expected
to fail in both directions on these rows: `park6` at 688 K is predicted to store
`0.88 g` (below the rule's 0.95 g "no peak" ceiling) and `park6comsol` at 633 K
`2.44 g` (above its 1.31 g "peak" floor), while the concentration candidate
predicts a peak for both.

**The second candidate's test on the same row.**  §7.1 item 3's particle-mean
shortfall at the peak-Q frame separates every ledger row measured so far — peaks at
**- .89 / 3.13 / 10.25 / 11.58 K**, no peak at **19.87 K and above**.  On model-3's
633 K leg, which does peak, that shortfall is **- .89 K** (measured this session with
`ax_exotherm_criteria.py --leg ofcp_T633_paperprop --t-bath 633 --scheme m3`: peak-Q
frame 901 s, `Tbar` 634.89 K), so `park6` at 633 K is
predicted to peak with a shortfall far below 12 K.  The falsifiers already
registered for this candidate are: a `park6` 633 K leg that peaks with a peak-Q
shortfall `>= 20 K`, or one that reads `monotone (no excursion)` with a shortfall
`<= 12 K`.  **The two candidates agree on this row's shape** — the concentration
ratio predicted for `park6` at 633 K (0.96) is far below its `1.4732` peak
threshold — so the 633 K leg can only falsify one or both; it cannot separate
them.  That separation needs a level where the two disagree, and none of the
remaining legs is such a level.

**Outcome on the 688 K row: CONFIRMED on all three parts.**  The prediction named
"`park6` peaks at 688 K, pool ~0.88 g, ratio ~1.12".  Measured: **`RISES, PEAKS,
DECAYS`, pool 0.9052 g, ratio 1.1622** — the shape right, the stored mass 2.9 %
high (0.9052 against 0.88) and the axis concentration 3.8 % high (1.1622 against
1.12), both on the correct side of the `1.4732` threshold.  The same row also
killed the stored-mass rule a second time, exactly as the paragraph above
anticipated ("`park6` at 688 K is predicted to store `0.88 g` (below the rule's
0.95 g 'no peak' ceiling) ... while the concentration candidate predicts a peak for
both") — that failure was registered in advance, not discovered afterwards.  The
amplitude was not predicted, and it came out at **+12.758 K**, larger than any other
leg in the campaign.

**Outcome on the 633 K row: CONFIRMED, with a margin that has to be quoted.**  The
prediction named "`park6` peaks at 633 K, pool ~1.15 g, ratio ~0.96" — stated as the
prediction *both* candidates made, and flagged as the one row that therefore could
not separate them.  Measured: **`RISES, PEAKS, DECAYS`, pool 1.2163 g, ratio
1.0349**.  Two of the three parts land precisely (the ratio is 7.8 % above the
predicted 0.96 and **30 % below** the 1.4732 threshold — an earlier revision of
this sentence called that "two decades", which was wrong); the stored mass is
5.8 % high (1.2163 against 1.15) — and, as registered, that number falls in the
stored-mass rule's **undecided band** (0.95 — 1.31 g is the gap between its "no
peak" ceiling and its "peak" floor), so this row neither confirms nor falsifies that
rule.  The shape classification clears its own threshold by the smallest margin in
the campaign: `dT_max` +4.175 K at 1395 s against `dT(t_end)` +4.099 K gives
`fallback = 0.076 K` against the pre-registered `>= 0.05 K`.  The axis intermediate
is still 102.0 kg/m鲁 at 1500 s (peak 146.7 at 960 s), so the pool has not finished
draining; a longer window would be expected to deepen the decay but cannot be run
here without changing `endTime` (which would invalidate the level's comparability).
The shortfall candidate was also tested on this row as registered (predicted
"shortfall far below 12 K"): measured **- .58 K** at the peak-`Q_rxn` frame
(t = 1201 s), the second-smallest in the ledger table — **not falsified**, and it is
now the fifth peaking row in §5.1's split of 5 within 11.58 K against 7 at
~ 19.87 K.  No level remains on which the two candidates disagree, so the campaign
closes with both alive and neither separated.

**Amplitude is deliberately not predicted.**  The 736 K triple shows the peak
height does not follow the stored pool, so no number is registered for any of
these eight peaks -- only the shape classification.

### §7.3 The amplitude gap may not be a kinetics gap

The same six bath temperatures have a directly comparable reference solution in
`data/reference/park_macro_tga/`: an OpenFOAM run of **Park model-3, i.e. the same
chemistry as our `m3` family** (`README.md:34` -- non-homogeneous pyrolysis
`wood -> char1 -> char` + heterogeneous P1 radiation + `constCONV` gas-solid
exchange).  Centre peak minus wall, as read by `plot_tscan_family.py`:

| T[K] | experiment | OpenFOAM (model-3) | our `m3` | our `park6` (Table 10) |
|---|---|---|---|---|
| 633 | +4.0 | -2.8 | +6.03 | +4.18 |
| 688 | +34.0 | +305.9 | +8.03 | +12.76 |
| 736 | +58.6 | +222.9 | +0.44 | +2.03 |
| 783 | +25.3 | +150.8 | -0.36 | -0.33 |
| 831 | -5.9 | +100.7 | +0.05 | +0.03 |
| 879 | -16.0 | +82.4 | -0.90 | -0.98 |

**What the OpenFOAM column is read from.**  `{T}K/ofax/temperature_probes_1s.csv`,
column `Ts_solid_center_K` -- the *only* probe file in the package.  That file is a
**1 s linear resample** of an adaptive-substep source, and the package's own
`anchors.csv` carries the same probe's **full-resolution** peak.  The two disagree
at five of six levels -- always with the anchor higher, and by up to 40 K (at 633 K
they agree to 0.02 K) -- while the peak *times* agree to within 0.7 s, so the
resample keeps the timing and loses the amplitude:

| T[K] | solid-centre peak, 1 s file | solid-centre peak, `anchors.csv` | gas-centre peak, 1 s / anchors |
|---|---|---|---|
| 633 | 630.187 | 630.2 | 630.9 / 630.9 |
| 688 | 993.946 | **1011.2** | 911.9 / 959.7 |
| 736 | 958.914 | 960.8 | 886.1 / 913.3 |
| 783 | 933.798 | **952.9** | 869.8 / 902.2 |
| 831 | 931.720 | **971.8** | 897.8 / 910.2 |
| 879 | 961.401 | **990.5** | 878.7 / 920.2 |

The full-resolution source `temperature_probes.csv` is **not** in the package, so
this difference cannot be adjudicated from version-controlled data -- a registered
gap, not a resolved one.  The table above quotes the **resample**, i.e. the
conservative reading; using the anchors instead would make OpenFOAM's 688 K
overshoot +323.2 K rather than +305.9 K and widen the 38x spread, so no reading in
this report flips sign either way.

**The same comparison on Park's own ruler.**  The table above uses the wall, which
§5.3 shows understates every source's excursion.  `scripts/experiments/of_reference_f3.py`
prints each reference source's `pgap` (centre peak minus *that source's own* surface
peak), i.e. the quantity the experiment is actually quoted in:

| T[K] | experiment (Fig. 3) | OF `ofax` | OF `of3d` | our `m3` | our `park5` | our `park6` | our `park6comsol` |
|---|---|---|---|---|---|---|---|
| 633 | +15.46 | **- .07** | - 1.84 | +5.46 | +0.96 | **+4.08** | pending |
| 688 | +43.59 | **+293.10** | +251.19 | +7.85 | +1.24 | +11.71 | pending |
| 736 | **+64.46** | +220.10 | +211.43 | +1.35 | +1.21 | +2.91 | +12.61 |
| 783 | +37.34 | +144.74 | +164.53 | +0.67 | +0.06 | +0.70 | pending |
| 831 | +8.11 | +81.87 | +103.15 | +1.02 | +0.83 | +1.01 | pending |
| 879 | - .34 | **+42.18** | +50.16 | +0.13 | - .30 | +0.06 | pending |

Three readings, and the first is the reason this paragraph exists:

1. **On this ruler the same chemistry spans 163x across two implementations at one
   temperature.**  At 736 K OpenFOAM's model-3 gives `pgap` **+220.10 K** and our
   model-3 gives **+1.35 K** — the same three reactions, the same six bath
   temperatures, the same six-reaction-free kinetics table.  The amplitude is
   therefore set by the thermal side of the implementation, not by the kinetics
   table, which is exactly what this section is named after.
2. **OpenFOAM does not match the experiment either.**  It over-predicts the 736 K
   excursion by **3.4x** (+220.10 against +64.46), and its `pgap` maximum is at
   **688 K** (+293.10) — the *same* one-level-too-cold displacement §5.3 measures in
   every one of our schemes.  So the ordering failure is not peculiar to this
   solver, and the experiment's non-monotone pattern (maximum at 736 K) is
   reproduced by **neither** implementation.
3. **OpenFOAM gets the sign wrong at both ends.**  At 633 K the experiment is
   +15.46 K and OpenFOAM is **- .07 K** (a centre *colder* than its own surface); at
   879 K the experiment is - .34 K and OpenFOAM is **+42.18 K**.  Two of the six
   levels therefore disagree in direction, not merely in size.
4. Caveat on the reference itself: OpenFOAM's two meshes (`ofax` axisymmetric
   wedge, `of3d` full cylinder) differ by **4— 6 %** in `pgap`, so even the
   over-predicting column is not a converged number.

**Where the disagreement actually lives: the surface agrees, the interior does not.**
Reading 1 above says the amplitude is an implementation property; this narrows *which*
property.  Every source's **surface** peak (the `TS_surface_point` probe for our
schemes, `Ts_solid_surface_K` for OpenFOAM, the Fig. 3 surface curve for the
experiment) sits in a narrow band, while the **centre** peaks span two orders of
magnitude more:

| T[K] | surface peak, all sources | spread | centre peak, all sources | spread | ratio |
|---|---|---|---|---|---|
| 633 | 621.461 — 634.254 | 12.8 K | 621.996 — 639.032 | 17.0 K | 1.3x |
| 688 | 678.831 — 700.846 | 22.0 K | 688.351 — 993.946 | **305.6 K** | 13.9x |
| 736 | 729.939 — 738.812 | **8.9 K** | 736.281 — 958.914 | **222.6 K** | **25.1x** |
| 783 | 770.917 — 789.054 | 18.1 K | 781.981 — 947.637 | 165.7 K | 9.1x |
| 831 | 816.960 — 849.851 | 32.9 K | 825.067 — 938.046 | 113.0 K | 3.4x |
| 879 | 868.920 — 919.223 | 50.3 K | 862.581 — 961.401 | 98.8 K | 2.0x |

At 736 K — the experiment's largest excursion — the five sources' surface peaks
agree to **8.9 K** and their centre peaks differ by **222.6 K**.  Time to a given
surface temperature is therefore not what separates them; the sign and size of the
interior heat is.

Each column is independently reproducible from an instrument already named in §9: our
schemes' surface peaks are `TS_surface_point.csv` maxima, and they equal `Tc_max - pgap`
from §5.3's table exactly (736 K: `738.033 - 2.913 = 735.120` for `park6`); OpenFOAM's
are printed by `of_reference_f3.py`; the experiment's are the `surface` rows of
`data/reference/park_macro_tga/fig3/manifest.csv`.  `Tc_max` values are the §5 tables'.

**And it is not because they convert different amounts of wood.**  At 736 K the
terminal conversion is the experiment 0.789, OpenFOAM 0.787 (`of3d` `mass_yields.csv`),
our `m3` 0.785, our `park6` 0.788 — agreement to **0.4 points** — while the centre
excess runs +58.4 K (experiment) / **+222.9 K** (OpenFOAM) / +0.4 K (`m3`) /
+2.0 K (`park6`).  Same conversion, same surface temperature, 222 K apart in the
interior: the disagreement is in **how much heat the interior retains or releases per
unit of conversion**, not in how much wood is converted, nor in how heat crosses the
surface.  That is a narrower target than "radiation coupling", and it is the one the
next campaign should attack.

At 688 K the experiment sits **between** two solutions of the same reaction
network: OpenFOAM over-predicts by +305.9 K, while our `m3` under-predicts at
+8.03 K -- a 38x spread.  The reference package registers its own over-prediction
(`README.md:90-92`: the model centre reaches ~1000 K at 450 s, attributed to that
solver's char exotherm + P1 radiation coupling, against the experiment's own 688 K
centre peak of 722 K).  Our configs do run radiation -- `configs/ax_ofcp_T736_park6.yaml:124`
`radiation: true`, `:329-331` `exchangeSurface: 100000.0`, `exchangeCoef: 2.0`,
`emissivityUdf` -- so the difference between the two implementations is the
*coupling formulation*, not the presence of radiation.

**Registered as a candidate, not a conclusion.**  A 38x spread between two
solutions of one chemistry at one temperature points at the thermal side
(radiation formulation, interphase exchange coefficient, temperature-dependent
`cp`) rather than at the kinetics table, which is why the peak amplitude is not
used as a kinetics test anywhere in this report.  No attribution is claimed:
isolating it means switching one coupling term at a time on a single leg, which
this campaign does not do.

### §7.4 The two implementations convert identically

The last escape route for §7.3 is that the two solvers might be doing different
chemistry — same table, but a different reaction extent or rate.  They are not.
`scripts/experiments/of_conversion_compare.py` reads OpenFOAM's own
`mass_yields.csv` column `m_total_m0` and compares it with this campaign's single
definition of conversion (both sides on the same time grid; our side is *imported*
from `ax_exp_feature_score.lbm_conversion`, never re-derived):

| t[s] | `of3d` | `ofax` | our `m3` | d(`of3d` - ours) |
|---|---|---|---|---|
| 100 | 0.0165 | 0.0827 | 0.0259 | - .0095 |
| 200 | 0.4129 | 0.4178 | 0.4099 | +0.0029 |
| 300 | 0.7301 | 0.7356 | 0.7180 | +0.0121 |
| 400 | 0.7876 | 0.7872 | 0.7832 | +0.0044 |
| 500— 00 | 0.7876 | 0.7872 | 0.7854 | +0.0022 |

| level | `t` at X = 0.5, OpenFOAM vs ours | terminal X, OF(3d) / OF(ax) / ours | `max|dX|` over the overlap |
|---|---|---|---|
| 633 K | 603.1 s vs 562.7 s (- 0.4 s) | 0.68763 / 0.69292 / 0.70038 | 0.0408 at 551 s |
| 688 K | 320.0 s vs 315.0 s (- .0 s) | 0.76982 / 0.76991 / 0.76831 | 0.0526 at 459 s |
| 736 K | **221.3 s vs 221.7 s (+0.4 s)** | 0.78762 / 0.78723 / 0.78538 | 0.0346 at 327 s |
| 783 K | 168.4 s vs 166.8 s (- .6 s) | 0.80002 / 0.79923 / 0.79851 | 0.0182 at 267 s |
| 831 K | 132.8 s vs 130.1 s (- .7 s) | 0.81002 / 0.80870 / 0.80945 | 0.0287 at 79 s |
| 879 K | 107.4 s vs 104.6 s (- .8 s) | 0.81833 / 0.81641 / 0.81864 | 0.0396 at 57 s |

**At 736 K the two conversion histories are the same measurement** (half-conversion
0.4 s apart, whole curve within 0.035 in `X`), and the result is not a 736 K
accident: over all six levels the half-conversion times differ by **0.4— 0.4 s of a
500— 500 s window (0.3— .7 %)** and the curve never departs by more than 0.053 in
`X`.  Against that, at 736 K the centre-temperature disagreement is **222.6 K** and
the terminal conversions agree to 0.4 points (experiment 0.789 / OpenFOAM 0.787 /
ours 0.788).  The 222 K therefore sits *downstream* of the reaction extent and rate:
the same amount of wood decomposes over the same time, and one implementation
converts that heat into a 220 K interior excursion while the other loses it.
Combined with §7.3's surface agreement this narrows the searchable quantity to
**heat retained or released per unit of conversion** — heat capacity, phase routing,
and the radiation exchange formulation, in that order (§10 item 6).

Finally, the same instrument puts all three curves against the experiment on the
experiment's own grid, which measures who owns §5.4's rate error:

| level | `rmseX` (`biasX`) against the experiment: `of3d` / `ofax` / ours |
|---|---|
| 633 K | 0.036 (- .033) / 0.027 (- .017) / **0.020 (- .014)** |
| 688 K | 0.055 (+0.035) / 0.065 (+0.047) / **0.051 (+0.033)** |
| 736 K | 0.074 (+0.044) / 0.079 (+0.054) / **0.070 (+0.042)** |
| 783 K | 0.081 (+0.057) / 0.078 (+0.064) / **0.080 (+0.056)** |
| 831 K | 0.101 (+0.076) / 0.094 (+0.076) / **0.104 (+0.076)** |
| 879 K | 0.083 (+0.052) / 0.076 (+0.053) / **0.089 (+0.057)** |

The `ours` column is a **cross-check, not a second definition**: it is built the same
way `ax_exp_feature_score.score()` builds the campaign's `rmseX`, and it reproduces
§5.4's published m3 column cell for cell (0.020 / 0.051 / 0.070 / 0.080 / 0.104 /
0.089, with the same biases).  What it adds is the other two columns: two independent
implementations carrying the same kinetics table sit **the same distance from the
experiment** (0.027— .101 against our 0.020— .104) and with the **same sign of bias at
every one of the six levels** — behind at 633 K, ahead everywhere else, by matching
amounts.  So §5.4's rate error is a property of Park's kinetic table, not of this
solver: the implementation that over-predicts the 736 K centre excursion by 3.4×
(§7.3) lands on the same model-versus-experiment conversion distance we do.

### §7.5 Verdict: can a six-reaction Park scheme reproduce the exothermic peak?

**The shape, yes — at two levels and only from the six-reaction sets.  The amplitude,
no.**  On Park's own ruler (§5.3, centre peak minus that source's own surface peak) — the same table is drawn as `_viz_flow_attribution/sweep/f3_family_verdict.png` by
`plot_f3_family.py`, full range plus a 0— 0 K zoom, which is the one glance that shows
the experiment's non-monotone shape next to the reference solver's 3.4× overshoot:

| level | experiment | `park6comsol` | `park6` | `m3` | `park5` |
|---|---|---|---|---|---|
| 633 K | +15.46 | **+4.08** | pending | +5.46 | +0.96 |
| 688 K | +43.59 | pending | **+11.71** | +7.85 | +1.24 |
| 736 K | **+64.46** | **+12.61** | **+2.91** | +1.35 | +1.21 |
| 783 K | +37.34 | pending | +0.70 | +0.67 | +0.06 |
| 831 K | +8.11 | pending | +1.01 | +1.02 | +0.83 |
| 879 K | - .34 | pending | +0.06 | +0.13 | - .30 |

1. **Table 10 is the first published parameter set in this campaign to produce a
   genuine rise-peak-decay**: 688 K `+12.758 K @ 670 s` (fallback 12.093 K, 51.5 % of
   the window above the bath = 37.5 % of the experiment's +34.00 K), 633 K
   `+4.175 K @ 1395 s` (fallback 0.076 K, marginal — §5 reading 2) and 736 K
   `+2.033 K @ 460 s` (fallback 1.471 K = 4.5 % of +58.57 K).  All three clear the §7
   classification rule; nothing else in the campaign does at 736 K.
   It also peaks at **three of six** levels, the widest shape coverage of any scheme
   here — model-3 manages two (`m3` 633/688 K) and `park5` none.
2. **The reference-parameter sister family is the only configuration that reaches a
   fifth of the experimental amplitude** — 736 K `+12.258 K` = 19.6 % of +64.46 K — and
   it pays for it: `char/m0` **0.4174** against the experiment's 0.211 (**1.98×**) and
   the campaign's worst conversion curve (`rmseX` 0.125, bias **- .082**, the only
   opposite-sign one).  So **no tested parameterisation of this six-reaction topology
   reproduces the peak and the residue at the same time** — the trade-off is the
   headline result, not the amplitude alone.
   `_viz_flow_attribution/sweep/peak_residue_frontier.png` puts both axes on one
   scatter (x = `pgap`; y = terminal residue over the experiment's, each side at its
   own run end, the definition used just above), and it sharpens the sentence: the
   residue axis is **nearly flat**.  All eighteen published-scheme points lie at
   **0.77— .06×** the experiment's residue — `park5`, which peaks nowhere at all,
   included — while their amplitudes span 0.06— 2.61 K against experimental targets of
   8.11— 4.46 K.  So the residue is **not** the currency of this trade-off for the
   three published parameter sets: they all get the residue approximately right and
   all fail to peak.  The single amplitude-rich point is the reference-parameter leg
   at (12.61 K, 1.98×), and **no point in the field lies near any level's star** — the
   experiment's (amplitude, matched-residue) target is unoccupied at every
   temperature.  One caveat belongs with the figure: the residue ratio mixes a window
   difference (the macro-TGA record ends earlier than our legs at 633/688/783/831/879 K),
   which is why §5.4's same-window `rmseX` is quoted beside it.
3. **The failures are informative in three ways.**  `park5` never peaks at any level
   (its exothermic reactant, tar, leaves through the outlet: ~2.05 g of ~2.05 g out,
   ~0.04 g reacted, ~1.6 J delivered).  `m3` peaks at 633/688 K — **one furnace level
   colder than the experiment**, whose F3 is non-monotone and peaks at 736 K — so a
   wall-referenced table alone would have scored m3's two excursions as successes.
   And no scheme produces a **false positive** at 831/879 K, where the experiment has
   no positive excursion either.
4. **The residual 2.7— .8× is not the reaction network, on four independent
   measurements**: at 736 K the five sources' *surface* peaks agree to 8.9 K while
   their *centre* peaks differ by 222.6 K (§7.3); the conversion histories are the same
   measurement (half-conversion 0.4 s apart, curve within 0.035 in `X`, and ~ 0.4 s
   over all six levels) (§7.4); OpenFOAM sits the same distance from the experiment as
   we do with the same bias signs at every level, so the rate error belongs to Park's
   kinetic table (§7.4); and the peaking legs are **net endothermic over the whole run**
   (鈭玅_rxn = - 28.0 J at 633 K, - 0.5 J at 688 K, - 8.5 J at 736 K), so the excursion is
   the *timing* of a burst against the sensible deficit, not a budget surplus.  The
   registered candidates are thermal and stay unattributed: the frozen-`rhos` divisor
   (`C_model/C_true` 1.86— .47×; correcting it alone lifts the reference leg's
   +12.258 K to ~ 23 K, still ~ .5× short), constant `cp` (2400/1500 vs the
   reference's `cp_w = 1500 + 1.0路T`, `cp_c = 420 + 2.09路T + 6.85e-4路T虏` =
   2236/2329 J/kgK at 736 K), and the radiation exchange formulation (two solutions of
   one chemistry differ 38× at 688 K).
5. **What this campaign falsified, kept as falsifications**: the pre-registered P5
   (the Semenov margin does not order the levels like the experiment) and the
   stored-pool-volume rule registered in §7.1 — falsified twice, at 736 K by Table 10
   itself and again out of sample at 688 K.  What survives is the `centre/uniform`
   candidate (13 of 13 measured rows separated: peaks at ~ 1.4732, 6 of 6; no
   excursion at ~ 1.5884, 7 of 7) with its caveats registered in §7.1 — and the
   sharpest of those caveats is now measured rather than gestured at: **within each
   scheme the ratio's ordering is identical to the bath-temperature ordering**, so the
   candidate's whole discriminating power rests on the single same-temperature
   comparison at 736 K, and its mechanism remains a hypothesis, not a measurement.

The `park6comsol` half of this pre-registration (§7.2) is still open: that family's
six legs were launched at 02:59:02 and their rows enter §5.3, §5.4, §6, §7.2, §7.3 and
the verdict above as they land.  Nothing already written turns on them except the R2
ordering, which is stated as a prediction.

## §8 Registered incident: the `park6` run-name collision

Both six-reaction parameterisations briefly shared one run name, and the
collision was capable of silently producing a wrong published table.  It is
registered here because the failure mode is general.

The early-morning session of built and ran a six-reaction leg at
736 K using the COMSOL initial values, under the name `ax_ofcp_T736_park6`
(`_tmp/build_park6.py`, 04:56; run 05:00 -> 05:43).  Its config was **untracked**,
so the later Table 10 builder overwrote it from git and the run name
`sampling_ofcp_T736_park6` was reused.  Because
`scripts/experiments/run_park5_tscan.py` decides "run or skip" from a leg's
**coverage** (~ 98 % of `endTime` 鈬?skip), the stale complete leg would have made
the driver **skip 736 K entirely** and would have filed COMSOL-parameterisation
data under the Table 10 family name — the scheme with the largest exothermic
budget at that level, i.e. exactly the level the campaign exists to measure.

It was caught by `plot_exotherm_verdict.py`'s completeness matrix, which
reported `park6` at 736 K as `complete` while the sweep was still at 831 K.
Detection was by evidence, not by inspection: the root
`sampling_ofcp_T736_park6/TS_center_point.csv` hashed to
`97D5EA8C—998D3A`, equal to the archive copy, and its directory mtimes
(05:00— 5:43) predate the sweep's own (22:18+).

Resolution: the config was rebuilt exactly as `configs/ax_ofcp_T736_park6comsol.yaml`
(separating the two by **stem**, not by overwriting again), and the five stale
root directories were **moved** — never deleted — into
`_archive/park6_comsol_0543/moved_from_root/`, whose `README.md`
carries the reaction table, the +12.258 K reading, the reproduce commands and
the append-on-restart de-duplication rule.  After the move
`tscan_data.scan_state("park6")` reports 736 K as unrun, so the driver does run
it.

### The check that would have caught it, now in version control

`scripts/experiments/config_output_collisions.py` reads the run name and the
declared vtk / ckpt / snapshot / sampling paths out of a set of configs and
reports any identity claimed twice.  Sections are tracked by the column-0
`key:` lines, so the nested `name:` keys that every boundary condition carries
are not mistaken for the run name.  Readings on the families built here:

| configs read | distinct run names | distinct output paths | collisions | exit |
|---|---|---|---|---|
| the 12 six-reaction configs (`park6` + `park6comsol`) | 12 | 48 | 0 | 0 |
| all 18 `ax_ofcp_T*_park*.yaml` (`park5` + `park6` + `park6comsol`) | 18 | 72 | 0 | 0 |
| negative control: `configs/ax_ofcp_T879_park6.yaml` plus a copy of it | — | — | **5** (1 run name + 4 paths) | 1 |

The negative control is the point: the gate names the duplicated run name and
all four duplicated paths and exits non-zero, so "0 collisions" in the first two
rows is a reading rather than an empty scan.  Run it before a sweep, not after.

Configs were never the only place the collision hid: the archived leg itself sat in
a **sampling directory** whose run name the new family also claimed, and the sweep
driver would have skipped that level on coverage alone.  The runtime half of the
gate is `scripts/experiments/verify_scheme_legs.py`: per level it asks
`sweep_leg_guard.check_leg` whether the directory really holds the run the family
expects, checks the leg reached 98 % of its canonical endTime, and requires an
activity canary (character inventory non-zero, and the intermediate non-zero in a
family that declares one).  Readings:

| family | reading |
|---|---|
| `park5` (regression on the archived family) | 6 present / 6 complete, identities `OK`, `char/m0` = 0.2473 / 0.2080 / 0.1905 / 0.1803 / 0.1707 / 0.1610, `m0 = 5.4056 g`, `VERDICT: PASS` |
| `park6` (**6/6 complete**) | 6 present, identities `OK`, canary `ACTIVE` on all six; `VERDICT: PASS`.  Without `--strict` a partial leg does **not** fail the gate, so this row is quoted with `--strict`, which returned `1` while the 633 K leg was still short and returns `0` now that it landed |
| `park6comsol --strict` (not started) | nothing readable -> `VERDICT: NO TEETH`, exit **2** |

The last row is deliberate: the gate reports *no teeth* rather than a bare failure
when it read nothing, because "0 failures" out of an empty scan is the same fake
green this repository keeps re-learning.

## §9 Plates and reproduction

Every plate is produced by a script in `scripts/experiments/` and written to
`_viz_flow_attribution/sweep/`.  Run from the repository root with the managed
interpreter (never `uv run`); `{...}` below lists the accepted `--scheme` values.

| plate | command | what it shows |
|---|---|---|
| family temperature, one scheme | `.venv/Scripts/python.exe scripts/experiments/plot_tscan_family.py --scheme {m3, park5, park6, park6comsol}` | per-level centre/surface temperature vs time, experiment overlaid |
| family conversion, one scheme | the same command (it writes both plates) | conversion `X(t)` per level |
| four-scheme verdict | `.venv/Scripts/python.exe scripts/experiments/plot_exotherm_verdict.py` | every scheme on one axis per level — zoomed shapes plus full-amplitude panel — with the shape classification |
| four-scheme **conversion** verdict | `.venv/Scripts/python.exe scripts/experiments/plot_conversion_verdict.py --schemes {m3, park5, park6, park6comsol}` | §5.4: `X(t)` per scheme against the macro-TGA record, plus the residual `X(scheme) - X(experiment)` on the experiment's own grid — the plate that makes a mid-curve rate error visible when terminal conversion agrees |
| four-scheme **F3** verdict (Park's own ruler) | `.venv/Scripts/python.exe scripts/experiments/plot_f3_family.py --schemes {m3, park5, park6, park6comsol}` | the figure of §7.5: one number per scheme per level — centre peak minus that source's **own** surface peak — so the whole verdict table is one glance.  Full-range panel and a 0— 0 K zoom; every column imported from `ax_exp_feature_score` / `of_reference_f3` / `park5_overheat_shape.leg_dir`, so the plate cannot drift from the tables |
| **peak-vs-residue frontier** (the capstone) | `.venv/Scripts/python.exe scripts/experiments/plot_peak_residue_frontier.py --schemes {m3, park5, park6, park6comsol} [--extra park6comsol:736:<dir>]` | §7.5 item 2: one scatter, x = `pgap`, y = terminal residue over the experiment's (each side at its own run end), with the experiment's `(exp_pgap, 1.0)` target starred per level.  Amplitude and mass balance are separate plates everywhere else; this is the only one that shows they trade off.  `--extra` adds a leg from outside the sampling root — needed for the archived reference-parameter leg, whose directory still carries the pre-split `sampling_ofcp_T736_park6` name (reading it as `--scheme park6` would apply the wrong pool enthalpy, §9.3 R2) |
| one six-reaction scheme vs model-3 | `.venv/Scripts/python.exe scripts/experiments/plot_park5_vs_m3.py --scheme {park5, park6, park6comsol}` | two panels per level plus the numeric four-source table |
| the verdict table (text, the instrument of record for §7) | `.venv/Scripts/python.exe scripts/experiments/park6_verdict_table.py --scheme {park6, park6comsol, park5, m3}` | one row per scheme × level with `X_end`, `X@exp`, `exp_X`, **both** terminal-offset conventions (`dX_run`, `dX_same`), the shape classification, `dt_max`, `fallback`, Park's `pgap` against `exp_pgap`, and the F5 curve errors |
| the same quantities as a text artifact | `.venv/Scripts/python.exe scripts/experiments/park5_report_snapshot.py --scheme {park5, park6, park6comsol}` | runs the plates and every scoring instrument and writes one `<scheme>_scan_snapshot.txt` |
| per-leg exotherm criteria | `.venv/Scripts/python.exe scripts/experiments/ax_exotherm_criteria.py --leg ofcp_T{T}_{scheme} --t-bath {T} --scheme {scheme}` | the ledger in §5.1, one PNG per leg |
| peak location (probe vs full cells vs sliver cells) | `.venv/Scripts/python.exe scripts/experiments/ax_hotspot_location_check.py --scheme {park6, park6comsol, park5, m3}` | §5.6: whether an excursion really sits at the probed point, on the axis, in a fully solid cell — or is a cut-cell artefact |
| consolidated evidence | `.venv/Scripts/python.exe scripts/experiments/park5_report_snapshot.py --scheme {park5, park6, park6comsol}` | runs every instrument above and writes one text artifact |
| the reference side of F3 | `.venv/Scripts/python.exe scripts/experiments/of_reference_f3.py` | §7.3: every reference source's centre-minus-own-surface peak (experiment, OpenFOAM `ofax`/`of3d` at 1 s and from `anchors.csv`) — reference-only, so it needs no legs and is not part of a per-run snapshot |
| the conversion cross-check | `.venv/Scripts/python.exe scripts/experiments/of_conversion_compare.py --scheme m3` | §7.4: OpenFOAM's own `mass_yields.csv` conversion against this campaign's, per level; our side imported from `ax_exp_feature_score.lbm_conversion` rather than re-derived, and a short leg is tagged `PARTIAL — not quotable` |

`plot_tscan_family.py --scheme m3` and `--scheme park5` are **byte-stable**:
adding the six-reaction schemes did not touch them, and the model-3 and park5
hashes below are unchanged from `ax_park5_tscan.md` §5.

Filenames: `tscan_family_temperature[_park5|_park6|_park6comsol].png`,
`tscan_family_conversion[...].png`, `exotherm_peak_verdict.png`,
`conversion_verdict.png`, `f3_family_verdict.png`, `peak_residue_frontier.png`,
`park5_vs_m3_scheme.png` / `park6_vs_m3_scheme.png` / `park6comsol_vs_m3_scheme.png`,
`exotherm_criteria_ofcp_T{T}_{scheme}.png`, and the text snapshots
`park5_scan_snapshot.txt`, `park6_scan_snapshot.txt`, `park6comsol_scan_snapshot.txt`.

A snapshot written while a leg was still in flight is labelled with how many legs
were complete and must be regenerated before it is quoted; a `PARTIAL` row inside
one is never quotable.

| artifact | sha256 | stamped |
|---|---|---|
| `park5_scan_snapshot.txt` | `2742F45802D0BED9D00216376E1188E73AA20096EB79191C450B9E51B87D8C9D` | 6/6 |
| `park6_scan_snapshot.txt` | `A0945E95A8B56EBF85ACA76460D892D9548BA895E043C48CAB7B7716DDA01FF3` | **6/6 park6**, 101,920 B, 03:4x (supersedes the same-day `ACA7A6D0— 99,182 B and `5449096B— 96,786 B, which superseded the 4/6 `1660D4AE—).  The size grew twice: first for the peak-vs-residue step (§9's capstone row), then for the **model-3-vs-family four-source table** (`char/m0`, `max|dTS|`, t50, dT_peak) that this snapshot previously skipped for every six-reaction scheme — the omission two independent audits reported as "not verifiable from the in-version-control artifacts" (§10).  It also carries the first live `park6comsol` legs, so it is again a partial-coverage artifact and the `park6comsol` watcher rewrites it at 6/6 |
| `park6comsol_scan_snapshot.txt` | pending | 0/6 |
| `tscan_family_temperature.png` (model-3) | `EB285662399F64C145322333E6B28F2201ABF164AA527BF0032B2EDB0BBE9D41` | byte-stable |
| `tscan_family_conversion.png` (model-3) | `69FC401BBAFAA1103F2EA50D9895E235441F16E66A9F9F9574037DA879954B5A` | byte-stable |
| `tscan_family_temperature_park5.png` | `BD20A42D04A08DE3F0949E3FA87AD8F01C6B5BB78D399128B03826B44B1F9E69` | byte-stable |
| `tscan_family_conversion_park5.png` | `0582399AE3DFB4F44DCEB5E5B735D7A48F193466DD4C652756CFF98B992B70BC` | byte-stable |
| `park5_vs_m3_scheme.png` | `5c239ebbcb87ec0ec2301afaad8d85b4a73b07c90d6d5f11d5f318ea3b2d4c1b` | byte-stable |
| `tscan_family_temperature_park6.png` | `A70D78CC606D453767A17FA5D1EED1B825681F8673D39AD8B1202C75642E1895` | **6/6**, 279,447 B, 02:58:31 (STEP 2) |
| `tscan_family_conversion_park6.png` | `E312AD73B613B07E0E6B4CEEECCE64A0CCD8F447851CA795DBA739E4AE01B6CC` | **6/6**, 201,516 B, 02:58:31 (STEP 2) |
| `park6_vs_m3_scheme.png` | `94FAFFFF08DDAD8BEFA4A4E7D3171B9B36AEE9F2569A58E2C22B1F5A7612472B` | **6/6**, 324,611 B, 03:07:54 — **not produced by the snapshot for a six-reaction scheme**: `plot_park5_vs_m3.py` is on the park5-only step 1 path, so this plate must be regenerated by an explicit call (`plot_park5_vs_m3.py --scheme park6`), which is what produced this hash |
| `tscan_family_temperature_park6comsol.png` | not written — the writer refuses while no leg exists (§10 item 6) | 0/6 |
| `tscan_family_conversion_park6comsol.png` | not written — the writer refuses while no leg exists (§10 item 6) | 0/6 |
| `exotherm_peak_verdict.png` | `F539CE84EB818D76A60DF70F5D234DE4DD70604EEE93C71EF2611E6C61E774DE` | three schemes (`--schemes m3,park5,park6`), 333,446 B, 02:58:36; regenerate with all four when `park6comsol` lands |
| `conversion_verdict.png` | `C9CEC5DDF8053299065310C8215CF8F9114B81F79589C6E2E8A818555E33CF68` | `--schemes park5,m3,park6` (the order the snapshot's step 1h passes — the legend order is drawn, so a different `--schemes` order is a different file), **6 levels**, 379,456 B, 02:58:41 |
| `park6comsol_vs_m3_scheme.png` | not written — the writer refuses while no level is complete in both schemes (§10 item 6) | 0/6 |
| `f3_family_verdict.png` | `C9B5D2EE4A3364D4F5D2E352F80F3943DB7AC83FBA73B8C347FF510D10CC786A` | `--schemes m3,park5,park6` (equivalently the default, and equivalently the snapshot's `park5,m3,park6` order — all three were hashed and agree, because this plate's series order is fixed internally rather than taken from the argv), 162,824 B, **6 park6 levels**, 02:58:42.  The earlier `30C9BE61— (161,505 B) was the 5/6 version — the plate gains a value at 633 K, so **adding a `park6comsol` column or a leg will change the hash** |
| `peak_residue_frontier.png` | `A3B7ECCD9C5D1C6CFDD75519A15261DD242F6A25D8D3AC80FE68708F859695DE` | `--schemes m3,park5,park6 --extra park6comsol:736:_archive/park6_comsol_0543/sampling_ofcp_T736_park6`, 59,268 B, **19 points / 4 schemes**, 03:23.  The hash is quoted with its argv because the `--extra` row comes from the archive, not from `scan_state`; once the `park6comsol` sweep lands the flag is dropped and the hash changes.  **Two generations are now on record and both are correct for their inputs**: `A3B7ECCD— (59,268 B, 19 points, the `--extra` form above) and `2C093B41C9AB4B86D06FBDB4ADBF7756A82CDF510ED47051A95C799846ECFF` (61,951 B, 19 points, 03:37:21) written by the snapshot's own four-scheme invocation `--schemes m3,park5,park6,park6comsol` — same point count, different provenance for the reference-parameter row, so a **different file**.  The script prints `plotted N of M row(s) — the two must agree` and refuses (exit 1) if they differ, which it did not before: the first revision printed the `--extra` row in its table and drew only the `--schemes` list, and its y-range clipped the one amplitude-rich point off the top |

Plates live in `_viz_flow_attribution/sweep/`.  The family plates are produced
per scheme by `plot_tscan_family.py --scheme <scheme>`; the four-scheme decision
plate is `plot_exotherm_verdict.py`, whose per-level verdict lines are computed
from the same data as the tables above and are the machine-readable form of §7.

### §9.1 The working tree was shared while the sweep ran

Another session was active in this same checkout during the sweep (its 3D probes
were running alongside the legs).  One of its **uncommitted** edits,
`src/LBM/common/_evolution_udf.py` (10 insertions / 2 deletions, written 23:37:48), lands inside this campaign's time window — the 736 K leg had
already started, the 688 K leg started after it — so "are all six legs even on the
same physics?" had to be **answered, not assumed**.  It is inert here, on three
independent grounds:

1. The edit fixes the emissivity UDF's temperature argument in the **field-refresh**
   path (`refresh_evolution_fields`): `t_phys = TS.Trange[0] + s*(TS.Trange[1]-TS.Trange[0])`
   becomes `TS.v_ref + s*TS.v_scale`.  `TS.Trange` is written only by
   `set_solid_capacity_NASA7` (`src/LBM/common/_shared_io.py:1055-1059`), and every
   config in this family declares `thermalPropertiesSolid.capacity.type: mixture`
   (`configs/ax_ofcp_T688_park6.yaml:212-213`), so under the old code that path
   evaluated the UDF at `T ~ 0` and its `eps(T)` law was inert.
2. **LBM_ax does not use that path.**  Its kernel evaluates the UDF directly —   `src/LBM/LBM_ax/_step_sources.py:1255-1262` `_emissivity_local(i, j, TS_phys)`
   calls `self.LBM.TS_emis_udf(TS_phys)` — and the call site
   `src/LBM/LBM_ax/_step_sources.py:2120-2127` passes the **physical** temperature:
   it appears as `quartic_exchange(TS_phys, Tamb)` against `Tamb` and `5.67e-8`, and
   the same variable is divided by `TS_v_scale` at `:2115`.  The ax kernel holds no
   reference to `Trange`.
3. Therefore all six legs ran the same
   `eps(T) = 0.7 + 0.22*min(max((T-450)/100, 0), 1)` law
   (`configs/ax_ofcp_T688_park6.yaml`, `emissivityUdf`, Park Table 7 / Eq. 15), and
   the family is **not** split across two radiation treatments.

Repository revision: `edf9db7a` on `feat/ax-idealgas-expansion-source`, with that one
unrelated file modified in the working tree; the ax face of the tree did not change
for the whole sweep.

**Registered gap this exposed**: a leg **cannot prove which tree it ran on**.  The
sampling headers stamp only the run name, `dx`, `dt` and the grid — `#,"LBM simulation: ax_ofcp_T688_park6, dx=0.001, dt=0.005, nx=54, ny=300, nz=300"`
— and no revision hash, so an argument like the one above is the only defence.
Registering the revision (and a dirty-tree flag) in the header would make it a
reading.  Listed in §10.

**Operational note for anyone re-taking these readings**: the analysis instruments
are not free to run in parallel with a live leg on this machine.  Each is a fresh
Python process that pulls in NumPy/SciPy, and the sweep leg already holds a Taichi
context; running two of them back to back while a leg is in flight produced
`OpenBLAS error: Memory allocation still failed after 10 retries, giving up` and
both invocations printed nothing (the leg itself was unaffected — it was at
`t = 1278/1500 s`, `eta_s 620.7`).  Run one instrument at a time when a leg is
running, and treat an empty output as a failed reading rather than a zero.

### §9.2 The 633 K leg was lost to the machine and rerun clean

The 633 K leg — the last of the six — reached `t = 1278.32 s` of its 1500 s window
(`step 255664`, solver log `eta_s 620.7`) and then **stopped with no traceback and no
`[FAIL]` line**: the sampling series' last write was `t = 1275.0 s` at 01:45:19, and
by 01:57 both the solver and the driver process were gone (`Get-Process python` -> nothing; `job_list` -> no background jobs).  Nothing in the leg log names a cause, so
this is registered as an **environment loss, not a defect in the run or the physics**:

- The failure is preceded by direct evidence of memory exhaustion on this machine:
  two analysis instruments run back to back while the leg was in flight each died
  with `OpenBLAS error: Memory allocation still failed after 10 retries, giving up`
  and printed nothing, at a moment when the box had ~4— GB free of 15.3 GB with the
  Taichi context, a second session's 3D probes, and the desktop applications all
  resident.
- The same signature occurred earlier in this campaign: the park5 driver died at
  736 K `t = 711.5/800 s` with the log ending in `Aborted!` and no traceback.
- The **same mechanism is why the harness's background jobs are a poor place to keep
  a multi-hour sweep**: when the job record is lost the process tree goes with it.
  The remaining work (`633 K` rerun -> the 6/6 analysis pipeline -> the `park6comsol`
  six-leg sweep) was therefore relaunched as one chained job with an append-only log
  at `_tmp/park6_resume.log`, and progress is read from the artifacts
  (`sampling_ofcp_T633_park6/TS_center_point.csv`, the leg log, the plate mtimes)
  rather than from job state.

**The discarded attempt was never quoted.**  It reached 85.0 % of its window,
`char/m0 = 0.0976` and `wood/m0 = 0.0009`; every reader in this campaign applies the
98 %-of-endTime rule (§9's snapshot note, `tscan_state`/`leg_status`,
`verify_scheme_legs.py`), so it printed as
`PARTIAL (t=1275/1500 s -- not quotable)` everywhere it could have appeared.  The
633 K row that appears in §5 is the clean rerun, and the config carries
`clear: true` at both `outputControl` (`configs/ax_ofcp_T633_park6.yaml:408`) and
`sampling` (`:430`), so the rerun started from an empty directory
(`sampling_ofcp_T633_park6` -> 4 rows at `t = 5.0 s` immediately after launch) rather
than appending to the dead attempt's series.

**The two chained jobs.**  The relaunch job carries STEP 1 (the 633 K rerun), STEP 2
(this family's six-leg analysis pipeline) and STEP 3 (the `park6comsol` sweep).  It
does **not** analyse `park6comsol`, so a **second watcher** was armed before the
sweep could reach it: it polls `_tmp/park6_resume.log` for
`[done] ax_ofcp_T633_park6comsol` — the last leg of the coldest-last order — and then
runs, appending to `_tmp/park6comsol_analysis.log`:

```
verify_scheme_legs.py --scheme park6comsol --strict
plot_tscan_family.py --scheme park6comsol
park6_verdict_table.py --scheme park6comsol
park5_overheat_shape.py --scheme park6comsol
ax_centre_species_probe.py --scheme park6comsol
ax_hotspot_location_check.py --scheme park6comsol
plot_park5_vs_m3.py --scheme park6comsol
plot_exotherm_verdict.py --schemes m3,park5,park6,park6comsol
plot_conversion_verdict.py --schemes m3,park5,park6,park6comsol
of_conversion_compare.py --scheme park6comsol
park5_report_snapshot.py --scheme park6comsol
```

Its `verify_scheme_legs.py --strict` first step is deliberate: it is the gate that
would abort the reading if a leg were missing or short, and it is the same identity
check that the collision (§8) would have failed.  Both watchers are
independent of this session's job records, which demonstrably do not survive a
restart; progress is read from artifacts and from the logs.

### §9.3 An independent audit of this report's numbers

The report's numbers were checked against the evidence artifacts by a **separate
read-only auditor**, which was given the report plus
`_viz_flow_attribution/sweep/park6_scan_snapshot.txt` and `park5_scan_snapshot.txt`
and the archive, and was explicitly forbidden from running Python or starting any
process — the sweep was live and free memory was ~4 GB.  Its result:
**3 real errors, 4 explainable differences, ~ 85 quantities checked**; the report
grew from 1211 to 1247 lines *during* the audit and no checked number changed under
it.

The three real errors and their corrections, each re-verified here against the
instrument that owns the number:

| # | where | printed | artifact / instrument reads | fixed to |
|---|---|---|---|---|
| R1 | §7.1 `park6` 736 K `drain` | 8.4299 | 5.0859 mg/s — the printed cell was the neighbouring `centre/uniform` cell of the *wood* row | **5.0859** |
| R2 | §7.1 `park6comsol` 736 K `P_peak` | 3.819 W | 2.546 W = 12.7284 mg/s × **200** kJ/kg (the 3.819 used Table 10's 300 kJ/kg on a reference-parameter leg) | **2.546** |
| R3 | §5.3 and §7.3, `park5` 879 K `pgap` | +0.30 | - .30 (sign only; the magnitude was right) | **- .30** |

R2 is the instructive one: the archived reference-parameter leg lives in the archive
under the name `sampling_ofcp_T736_park6`, so reading it through
`LBM_SAMPLING_ROOT` under `--scheme park6` applies **Table 10's** pool enthalpy to a
leg that ran the reference set's `- 00 kJ/kg`.  The drain is a mass rate and is
dH-independent, so only the power column was wrong; `ax_centre_species_probe.py`
carries the correct per-variant dH at `:61-65`, and the conclusion survives because
the drain ordering at the 736 K triple (5.09 peaks / 8.58 no peak / 12.73 peaks) is
still non-monotone.

The four explainable differences are recorded where they belong rather than here:
the 688 K `12.050 K / 50.6 %` pair was a **pre-completion read**, and §0, §5 and §7.1
now carry the complete-leg values `12.093 K / 51.5 %` (D1); the two "peak power"
definitions are disambiguated in §5.1 (D2); §9's and §10's leg-gate rows were stale
and now quote `--strict` (D3); and §5.1's claim that its ledger table is archived in
`park6_scan_snapshot.txt` was wrong — that file carries the criteria blocks for
879 K only (D4).

Deliberately **not** corrected, because they are unverifiable from the provided
artifacts but also uncontradicted: Table 10's `char/m0` row, §5.4's `park6comsol`
`rmseX 0.125` / `biasX - .082`, and
§5's `0.4 %` figure being a relative deviation rather than an `m0` fraction.

> **Follow-up, same session.** One of the four items above has since been closed:
> the missing model-3 633 K ledger row was measured and added to §5.1
> (`ax_exotherm_criteria.py --leg ofcp_T633_paperprop --t-bath 633 --scheme m3` -> > pool 328.4 J, `鈭玅_rxn dt` - 7.9 J, peak-Q frame 901 s at `Tbar` 634.89 K
> (- .89 K), `C_model`/`C_true` 10.45/6.14 = 1.70×, particle-mean max +3.08 K).  It
> also **strengthened** §5.1's reading 2: model-3's 633 K leg is the fourth peaking
> row and separates by the *smallest* margin in the table, so the shortfall split is
> now 4 within 11.58 K (all peak) against 7 at ~ 19.87 K (none peak).  The auditor
> was right that the row was absent; it was absent because it had never been run for
> that level, not because the number was unknown.
>
> Measuring it also exposed a **definition collision of the D2 family** inside this
> report: §7.2 had cited model-3's 633 K shortfall as `3.715 K`, which is
> `ax_pool_release.py`'s `dT@peak` — the **pool-mass** peak frame — while §5.1 and
> §7.1 item 3 use `ax_exotherm_criteria.py`'s **peak-`Q_rxn`** frame, where the same
> leg reads **- .89 K** (frame 901 s vs the pool's 1500 s, so at the hot end the two
> definitions differ by hundreds of kelvin). §7.2 now names the instrument and its
> frame, and the shortfall split reads 4 peaking rows within 11.58 K against 7 at
> ~ 19.87 K.

> **Second audit (same auditor class: read-only, forbidden to run any process),
> 03:2x, on the material added since the first: `2 real errors, 6
> explainable differences, 6 internal inconsistencies, 344 quantities checked`.**
> Both real errors were **stale prose residuals of the corrections the first audit
> made**, which is the failure mode worth naming: fixing a number in a table does not
> fix the sentence that quotes it.
>
> | # | where | printed | artifact |
> |---|---|---|---|
> | R-1 | §7.1 item 4 | `park6comsol` 736 K power "3.82 W is double model-3's" | `12.7284 mg/s × 200 kJ/kg = **2.546 W**`, i.e. **1.41×** model-3's 1.801 W.  3.82 = the same drain × **300** kJ/kg — Table 10's enthalpy on a reference-parameter leg, exactly the R2 error one paragraph away from its own correction |
> | R-2 | §7.3 table (`Centre peak minus wall`, `park6` column) | 633 K `+4.08`, 688 K `+11.71` | **`+4.175` and `+12.758`** are the centre- *wall** values (the other five columns of that table are centre鈭抴all); the two printed cells were centre- *own-surface** (§5.3's ruler), mixing rulers inside one column |
>
> The six internal inconsistencies were all of the same two kinds — text written before
> the 633 K leg landed ("seven legs have no data yet: `park6` at 633 K—, a gate row
> reading `633 K still in flight`, a §0 saying §5.6 covered only two levels when its
> own table had a 633 K row) and two overstatements (a ratio "two decades" below a
> threshold it is 30 % below; an ETA inconsistent with its own rate).  All eight items
> are corrected in place, and the §5.6 633 K row that the mid-run read had produced was
> re-measured rather than re-worded: on the completed leg the peak **is** the probe
> cell (§5.6 item 1).  The auditor also confirmed two things as **correct** rather than
> finding them: §5.3's "6.1— 4.0 K below the wall" and the experiment F3 column's
> definition (`58.401 - (- .061) = 64.462` 鉁?.  Its "not verifiable from the provided
> artifacts" list (§5's `char/m0`, §5.2's `max|dTS|`, §5.6's table, §6's
> `park6comsol` row, §5.1's missing `park6comsol` ledger column, §7.5's park5 tar
> budget, §7.3's 30-cell spread table) is registered in §10.

## §10 Registered open items

### Instrument changes made while this campaign was running

Eleven were forced by defects the campaign itself exposed, and all eleven are inert
for every reading taken before:

1. `scripts/experiments/park5_overheat_shape.py` had **no completeness gate**.
   Reading the in-flight 783 K leg it printed
   `park6 783 -308.593 130s -308.593 0.000 nan 0.0 never above bath` — a
   physical-looking verdict manufactured out of a truncated window (the centre
   still stood 308 K below the bath because the leg had reached only t=170 s of
   its 600 s window).  It now applies the same 98 %-of-endTime rule as
   `tscan_data.leg_status` and `ax_pool_release.py`: it refuses a shape verdict,
   counts the leg as missing for the return code, and says so —   `(leg incomplete: t=170/600 s -- no shape verdict, not quotable)`.
   Complete legs print character-for-character what they printed before
   (re-verified against the archived park5 six-level table).
2. `scripts/experiments/ax_exotherm_criteria.py` resolved its checkpoint and
   sampling directories against the repository root only, so an archived family
   was unreadable — and worse, with `LBM_SAMPLING_ROOT` set it would have
   silently paired one root's checkpoint with another root's sampling series.
   It now takes both from `tscan_data.SAMPLING_ROOT`.  With the variable unset,
   `SAMPLING_ROOT` and `ROOT` are proven to be the same path (string equality),
   so no earlier reading is affected.
3. `scripts/experiments/plot_exotherm_verdict.py` computed its one-line verdict
   from the same level set as its **panels** — the levels complete in *every*
   requested scheme.  While the Table 10 633 K leg was still running that printed
   `m3: peaks at 688 K`, silently losing model-3's 633 K excursion (+6.03 K,
   `fallback` 2.32 K) because `park6` had not got there yet — a missing sibling leg
   erasing a sibling scheme's result.  The panels keep their restriction (a missing
   curve would restyle the panel's `ylim`), but the verdict now classifies each
   scheme over **its own** complete legs via `park6_verdict_table.shape_of` and
   names the levels the panels leave out
   (`633 K is not shown in the panels because a sibling leg is missing`).
   Regression: `--schemes m3,park5` reproduces the earlier line character for
   character, and `--schemes m3,park5,park6` now reads
   `m3: peaks at 633 K, 688 K` / `park6: peaks at 688 K, 736 K; largest +12.76 K
   at 688 K, which is 38 % of the experiment's +34.00 K there`.
4. `scripts/experiments/ax_centre_hotspot_table.py` labelled every reference with a
   **constant**: `--ref-note` defaulted to the literal
   `"COMSOL 736 K centre record"`.  Passing the 688 K reference
   (`--ref-dt 34.00 --ref-t 720.0`) without a note therefore printed *736 K* beside
   a 688 K number — a wrong ruler labelled as a right one, on the exact line a
   reader is most likely to cite.  The default is now `None` and the provenance is
   derived from `--t-bath` (`experiment centre record at 688 K`), so it can no
   longer be cross-level; an explicit `--ref-note` still passes through unchanged,
   which is what the snapshot pipeline uses.
5. `scripts/experiments/of_conversion_compare.py` **crashed on its own default
   path**.  `--levels 736,688` worked from the first run, so the explicit form was
   exercised and the no-`--levels` form never was: the default built its level list
   from `tscan_data.LEVELS`, which is a list of `(T, dir, run, end, hasexp)` tuples,
   first mis-read as dicts (`TypeError: tuple indices must be integers or slices, not
   str`, then `not all arguments converted during string formatting`).  Fixed to
   `sorted(t[0] for t in td.LEVELS)`; the six-level run in §7.4 is that path.  This
   is the repository's recurring "the default branch was never run" family — the same
   shape as the `_gbk_print_scan.py` no-arg empty scan that exits 0 — and it is
   registered because the *only* reason it was caught is that the §7.4 table was
   wanted for all six levels rather than the two that happened to be measured first.
6. Two plate writers had **no refusal path when nothing could be drawn**, and both
   were caught by exercising them with the `park6comsol` scheme before its sweep had
   produced a leg.  `plot_tscan_family.py --scheme park6comsol` drew and saved *both*
   family plates with the experiment and OpenFOAM alone and **exited 0**;
   `plot_park5_vs_m3.py --scheme park6comsol` saved
   `park6comsol_vs_m3_scheme.png` (291 kB) the same way.  A plate is an artifact that
   gets quoted: a file named for a scheme, in the same directory as the real plates,
   containing none of that scheme's curves, is a trap rather than a placeholder.  Both
   now print a `REFUSING` block naming the reason and exit **1** with nothing written,
   matching `plot_exotherm_verdict.py` and `plot_conversion_verdict.py`, which already
   refused.  The three empty plates had been written during the check and were
   removed from `_viz_flow_attribution/sweep/`.  Regression: after the change the
   `park5` family plates and `park5_vs_m3_scheme.png` are byte-identical
   (`BD20A42D—, `0582399A—, `5C239EBB—).
7. `ax_centre_species_probe.py` printed **the same line for two different states**:
   `(leg incomplete: PARTIAL -- not quotable)` for a leg that had never been run as
   well as for one that ran short.  It now distinguishes them — `(leg not found)` when
   the directory is absent — because the completeness rule exists to keep a truncated
   leg out of the record, not to relabel an absent leg as a truncated one.  This
   matters beyond cosmetics: "not started" and "ran short" call for different actions,
   and the instrument was reporting the second for the first.
   Found by re-deriving the 688 K and 736 K amplitudes through this third
   instrument as a cross-check of §5.3 — it confirmed both
   (`+12.758 K @ 670.0 s` and `+2.033 K @ 460.0 s`) while exposing the label.
8. **A prefix collision that would have served the wrong family's data**, found on 02:39 while the `park6comsol` legs did not yet exist — that is, while the
   failure was still observable in isolation rather than after it had contaminated a
   reading.  `park5_overheat_shape.py::leg_dir()` searched with
   `glob(f"sampling_ofcp_T{level}{stem}*")`, and `_park6` is a **prefix** of
   `_park6comsol`, so one pattern matches both families.  Two things made this live
   rather than theoretical: the wildcard exists on purpose (m3's 688 K leg is the
   `_radfix` variant, so the search cannot be exact-only), and the function returns the
   **first** candidate that carries a `TS_center_point.csv`.  Today `--scheme park6`
   lands on its own data only because the shorter name happens to sort first; had the
   `park6` leg been absent, the `park6comsol` leg would have been returned and labelled
   `park6` — §8's collision with the roles reversed, and this time inside the instrument
   that produces the table the verdict reads.
   **Measured before the fix**, on an isolated tree holding only
   `_tmp/collide/sampling_ofcp_T783_park6comsol/`: `leg_dir(783, "_park6")` returned
   that directory.  `ax_radial_hotspot_probe.py` carried the same pattern and now
   **delegates** to the fixed function, so the guard exists in exactly one place (it
   also inherits `LBM_SAMPLING_ROOT` support, which the local copy lacked).
   **After the fix**: the exact name is tried first, sibling stems that start with ours
   are skipped explicitly, the isolated tree returns `None`, and the real tree still
   resolves all four schemes to their own directories (m3 688 K keeps its `_radfix`
   tolerance).  Regression: the archived park5/m3 shape table reprints character for
   character (`park5 633 +0.024 — 879 - .367`; `m3 633 +6.032 @1090s fallback 2.317`,
   `688 +8.031 @590s 7.571`, `736 +0.443`, `783 - .355`, `831 +0.051`, `879 - .902`).

9. `scripts/experiments/plot_peak_residue_frontier.py` (written this session) shipped
   with **two defects of the same family as item 6 — a figure that reads data it does
   not draw**:
   - its y-axis autoscaled to the 0.77— .06 cluster, so the reference-parameter point
     at 1.98× was **clipped off the top** — the one point the figure exists to show;
   - its drawing loop iterated over the `--schemes` **argument** instead of the
     schemes present in the rows, so an `--extra` leg was printed in the text table
     and silently left off the figure (the first run printed `19 point(s) over 4
     scheme(s)` and drew three).
   Both are fixed (explicit `set_ylim(0.70, 2.10)`; loop over the rows' schemes) and
   the second is now **gated**: the script prints `plotted N of M row(s) — the two
   must agree` and returns 1 with nothing trustworthy if they differ.  The general
   lesson is item 6's: a count that is printed but not compared is not a check.

10. `scripts/experiments/park5_report_snapshot.py` **skipped the model-3-vs-family
    four-source table for every six-reaction scheme**.  Step 1 branched
    `if scheme == "park5"` -> `plot_park5_vs_m3.py`, else -> only
    `plot_exotherm_verdict.py`, on the (originally true) grounds that
    `plot_park5_vs_m3.py` had no `--scheme` and was hardcoded to park5-vs-model-3.
    After that script gained `--scheme` the branch became a silent omission: the
    **shape** verdict was archived but the **numeric** table — `X exp/OF/m3/family`,
    `dX`, `t50`, terminal `char/m0`, `dT_peak`, and `max|dTS|` — was not, for a whole
    campaign.  Both independent audits consequently listed `char/m0` and `max|dTS|`
    as quantities **not verifiable from any in-version-control artifact** (§10's last
    paragraph), which is the concrete cost of the omission.  Fixed by running **both**
    steps for a six-reaction scheme; the family snapshot's own header line now names
    both.  Verification: the regenerated 6/6 `park6_scan_snapshot.txt` carries the
    table and its two formerly-unverifiable columns agree with §5 and §5.2 Q4 exactly.
11. The **same script, one layer down: its scheme word-lists named only one of the
    two six-reaction families.**  Every `--scheme(s)` argument was built as
    `"park5,m3"` (park5) or `f"park5,m3,{scheme}"` (a six-reaction run), so a
    `park6` snapshot's eight scheme-driven steps listed `park5,m3,park6` and a
    `park6comsol` snapshot's listed `park5,m3,park6comsol` — **each family's own
    artifact silently omitted its sibling.**  The two families are the campaign's
    only parameterisation contrast (§7.5 point 2), so this is the one comparison the
    snapshot exists to carry.  The defect was already *indicted in a comment this
    session*: step 1j's rationale said "`shape_schemes`  park5/m3/
     — the reasoning was written down and applied to the new step
    only, leaving the seven existing steps alone.  Fixed by making one function the
    single source of every word-list, `sibling_list(scheme)` in
    `scripts/experiments/park5_report_snapshot.py`: six-reaction runs get
    `m3,park5,park6,park6comsol`, park5 keeps `park5,m3` **because that is the archived
    artifact's own row order** (the constant is named `PARK5_SCHEMES` with a comment
    saying so, and the old name `VERDICT_SCHEMES` is gone so no second definition
    exists).  Verification: a scoped `--scheme park5 --only 879` run reproduces the
    archived snapshot's scheme-list headers and its twelve shape/pool rows character
    for character, and the archive was restored byte-identically
    (`2742F45802D0BED9D00216376E1188E73AA20096EB79191C450B9E51B87D8C9D`).
    Registered consequence: the archived park5 snapshot is stamped **23:02** and
    therefore predates steps 1c— j, so it carries only the blocks that existed then;
    a full park5 regeneration is queued for the end-of-campaign artifact pass, which
    will move its hash and require the park5 report's citation to be updated with it.
    The six-reaction side was exercised too (`--scheme park6 --only 879`): all ten
    scheme-list steps print `m3,park5,park6,park6comsol`, the sibling family's rows are
    now present in every block (`park6comsol` 879 `- .560` and 831 `+0.179` in the shape
    table; pool 0.4524 g @120 s and 0.6058 g @145 s in the pool table; 783 correctly
    marked `(leg incomplete: t=340/600 s -- no shape verdict, not quotable)`), and the
    archive was restored byte-identically (`A0945E95—).  This is also the check that
    proves the queued `park6comsol` analysis watcher's **final step** will produce the
    four-scheme capstone plates rather than a one-family pair — the watcher was armed
    before those two plates existed.
    This is the same lesson as item 6 at the pipeline level: **a switch that was
    correct when written becomes a silent omission when the thing it avoided is
    fixed elsewhere.**

Everything below is known, reproducible from this workspace, and deliberately not
fixed inside this campaign.

**Instrument / process gates** (all green, re-run at **04:02** over the **26**
scripts this campaign created or changed — the count moves as instruments are added,
so the reading is quoted with its time).

| gate | command | reading |
|---|---|---|
| syntax | `.venv/Scripts/python.exe -m compileall -q src tests scripts` | `EXIT=0` |
| undefined names, whole repo | `ruff check --isolated --select F821 src tests scripts` | `All checks passed!` |
| the 25 campaign scripts | `ruff check <those scripts>` | `All checks passed!` |
| GBK console safety | `_gbk_print_scan.py <those scripts>` (paths explicit) | `OK` on every file (26/25, 0 bad) |
| document hygiene of the reports | `doc_hygiene_scan.py <report>.md ...` | every table block internally consistent, no repeated paragraph, placeholders listed; `--self-test` 7/7.  The four campaign reports (`ax_park6_tscan.md`, `ax_park5_tscan.md`, `ax_exotherm_peak_accepted.md`, `ax_tscan_overlay.md`) read **`1 finding`** — the last deliberately-pending placeholder, `<!-- PARK6COMSOL_TABLE -->`, which §6 fills when the second sweep lands — and `0` structural findings over 3695 lines (this report 1843) |
| output-claim collision | `config_output_collisions.py configs/ax_ofcp_T*_park*.yaml` | 18 configs -> 18 distinct run names, 72 distinct paths, **0 collisions**, `EXIT=0`.  This is the config-side half; the runtime half is the leg-directory prefix guard (this section's item 8), verified on an isolated tree: with only `sampling_ofcp_T783_park6comsol` present, `leg_dir(783, "_park6")` now returns `None` instead of that directory |
| family leg identity + coverage + canary | `verify_scheme_legs.py --scheme park6 --strict` | **6 present / 0 not run / 0 failed**, every identity `OK`, canary `ACTIVE` on all six (the 633 K row was `PARTIAL` until its rerun landed at 02:57:49 and is now complete).  Without `--strict` it reports `PASS` even with a leg 27.7 % done, so the strict form is the one quoted.  The `park5` regression reproduces the archived `char/m0` (0.2473 / 0.2080 / 0.1905 / 0.1803 / 0.1707 / 0.1610) and `m0 = 5.4056 g`; `--scheme park6comsol --strict` returned **2** (`NO TEETH`) while that family was unrun |
| F3 + F5 reference agreement | `ax_exp_feature_score.py --scheme m3,park5,park6` | two independent teeth, both at **0.0000** worst-case: the experimental hot spots re-derived from the digitised Fig. 3 curves match `fig3/manifest.csv` at 17/17 scheme-levels, **and** the mass-loss curve's terminal conversion matches `summary_yields.csv`'s `m_gas_plus_tar_m0` at 17/17.  So §5.3's and §5.4's targets are the reference package's own numbers, not a re-transcription.  (The second tooth was silently *absent* in its first revision — it took the comment line as the header and returned `None` for every level — which is why both are printed as counts, not as a bare "OK".) |
| conversion cross-check reproducibility | `of_conversion_compare.py --scheme m3 --levels 736,688` and, on the default path, `--scheme m3 --times 100,200,300,400` | §7.4: reprints the hand-measured table exactly — 736 K `t` at X=0.5 `221.3` vs ours `221.7`, terminal `0.78762 / 0.78723 / 0.78538`, `max|dX|` 0.0346 at 327 s; 688 K `320.0` vs `315.0`, `0.76982 / 0.76991 / 0.76831`, `max|dX|` 0.0526 at 459 s.  The default path adds 633/783/831/879 K (`t` at X=0.5 from - 0.4 s to +0.4 s against ours, `max|dX|` 0.0182— .0526).  So §7.4's numbers are an instrument's output, not a scratch script's — and the default path had to be fixed before it would run at all (this section's item 5) |
| rate-error ownership | `of_conversion_compare.py --scheme m3 --times 100,200` (the `rmseX (biasX) vs experiment:` line, added 02:34) | the campaign's own `rmseX` metric reimplemented locally; the `ours` column **reproduces §5.4's published m3 column cell for cell** (0.020 / 0.051 / 0.070 / 0.080 / 0.104 / 0.089 with the same biases), which is what makes the other two columns a reading rather than a second definition.  `of3d`/`ofax` sit 0.027— .101 from the experiment with the same bias signs at all six levels |
| F3 family plate reproducibility | `plot_f3_family.py --schemes m3,park5,park6` then again after `--fix`-free edits | byte-stable for identical inputs (two runs, same sha256), and the plate's text table reprints `of_reference_f3.py`'s own numbers (`of3d` 633 - 1.84 — 879 +50.16), so the figure and §7.3's table are one source.  two hash generations are on record and both are correct for their inputs: `30C9BE61— (161,505 B) at park6 = 5/6 and `C9B5D2EE— (162,824 B) at 6/6.  A plate hash is only quotable with its code revision **and** its leg count |
| whole-family leg identity | `verify_scheme_legs.py --scheme park6 --strict` | `present=6 not_run=0 failed=0`, every identity `OK`, every canary `ACTIVE`, `m0 = 5.4056 g`; the same instrument is what proves the 633 K rerun landed in its own directory and not the lost attempt's (§9.2) |
| six-reaction plate completeness | `plot_tscan_family.py --scheme park6` then `plot_park5_vs_m3.py --scheme park6` (the latter is **not** on the snapshot's six-reaction path — see §9) | family plates 6/6 at 02:58:31 and the comparison plate 6/6 at 03:07:54; the park5 counterparts re-hashed **byte-identical** (`BD20A42D— / `0582399A— / `5C239EBB—) after both runs, so the 6/6 path changed nothing for the archived family |
| frontier plate draw-count | `plot_peak_residue_frontier.py --schemes m3,park5,park6 --extra park6comsol:736:<archive dir>` (and, on the snapshot's path, `--schemes m3,park5,park6,park6comsol`) | prints `plotted 19 of 19 row(s) — the two must agree` and the two agree in both generations, which is the check that would have caught this section's item 9 (the first revision printed 19 rows and drew 15).  The 19 points reproduce §5.3/§5.4/§6 cell for cell: `pgap` = +5.46/+7.85/+1.35/+0.67/+1.02/+0.13 (`m3`), +0.96/+1.24/+1.21/+0.06/+0.83/- .30 (`park5`), +4.08/+11.71/+2.91/+0.70/+1.01/+0.06 (`park6`), +12.61 (reference-parameter 736 K).  On the snapshot path the reference-parameter row is the **live** 879 K leg instead (+0.44 K, ratio 2.07×), which is why the two generations are different files |
| **independent numeric audits** | read-only subagents, forbidden to run any process | two runs, **5 real errors** total against ~ 85 and 344 quantities checked, plus 10 explainable/definitional differences and 6 internal inconsistencies, all corrected (§9.3).  The four `not verifiable from the provided artifacts` groups they named are registered below rather than silently dropped |

**Quantities the audits could not verify from the in-version-control artifacts**,
registered so they are not mistaken for verified simply because nothing contradicted
them.  **Two of the six have since been closed** by putting the missing step into the
snapshot pipeline (§10 item 10) rather than by re-arguing them: its four-source table
`plot_park5_vs_m3.py --scheme park6` now lands inside `park6_scan_snapshot.txt` and
carries both §5's `char/m0` column (0.126 / 0.232 / 0.212 / 0.200 / 0.189 / 0.178,
matching that column's 0.1265 / 0.2317 / 0.2119 / 0.1996 / 0.1885 / 0.1777 to the
printed precision) and §5.2 Q4's `max|dTS|` (39.42 K at 831 K, 39.36 K at 879 K,
exactly as quoted).  The rest remain open: §5.6's whole table (no
`ax_hotspot_location_check.py` block in the snapshot); §6's `char/m0 0.4174`,
`rmseX 0.125`, `biasX - .082` and §5.1's missing `park6comsol` ledger column (the
archived leg is outside `scan_state`'s root, so nothing in the snapshot reads it);
§7.5 item 3's park5 tar budget (~2.05 g out, ~0.04 g reacted — the park5 snapshot
prints only the tar *peak* lower bound, 0.166063 g at 736 K); and §7.3's 30-cell
surface/centre spread table (its peaks were verified against `fig3/manifest.csv`, its
individual minima and maxima were not enumerated in any artifact).  Each becomes
readable from the 6/6 snapshot once the `park6comsol` pipeline writes the same
sections for both families.

The GBK scanner must be given its file list explicitly: with no arguments it scans
nothing and still exits 0 (a fake green, registered in CONTRIBUTING.md).



**Known model limitations that bound the conclusions above.**

1. **Frozen-`rhos` divisor** (registered in
   `ax_exotherm_peak_accepted.md`; a defect, not a modelling choice):
   the volumetric heat capacity seen by the reaction-heat route is inflated.
   Measured at the peak-reaction frame, `C_model / C_true` = 8.39/2.42 = **3.47x**
   for model-3 at 736 K and 9.22/4.96 = **1.86x** for the reference-parameter leg.
   Correcting it would lift that leg's +12.258 K to roughly +23 K -- still ~2.5x
   short of +58.57 K -- so it can explain part of the amplitude gap and none of
   the shape.  The ratio is also time-dependent; these are one-frame numbers.
2. **Temperature-dependent `cp` is not implemented.**  The reference model uses
   `cp_w = 1500 + 1.0*T` and `cp_c = 420 + 2.09*T + 6.85e-4*T^2` (2236 and
   2329 J/kgK at 736 K) against this config's constant 2400 and 1500.
3. **Molar masses** are 100 kg/kmol for both tar and gas, against the reference's
   tar 0.110 / gas 0.038 kg/mol.  Held fixed here so that each family swap stays a
   one-change experiment.
4. **The tar/gas split is not validated by anything in this repository**: the
   experiment and the OpenFOAM benchmark both report `gas + tar` combined
   (`m_gas_plus_tar_m0`), so only the total volatile yield is comparable -- which
   is why §5 compares residues.
5. **Some experimental records end before the simulation windows**: 633 K and
   688 K stop at 1000 s against our 1500 s and 1200 s, and 783 K stops at 320 s
   against our 600 s (`data/reference/park_macro_tga/summary_yields.csv`).  Those
   rows are not like-for-like yield comparisons and are marked as such in §5.
6. **Amplitude attribution is not done** (§7.3): the same model-3 chemistry
   over-predicts 688 K by +305.9 K in OpenFOAM and under-predicts by 4.2x here,
   and no coupling term was switched on a single leg to separate them.  §7.3 does
   narrow the target without attributing it: at 736 K the surface peaks of all five
   sources agree to 8.9 K and the terminal conversions to 0.4 points, while the
   centre peaks span 222.6 K — so the searchable quantity is *heat retained or
   released per unit conversion*, not the wall coupling and not the reaction extent.
   A first experiment for it would switch one term on one 736 K leg at a time
   (`cp(T)` from the reference's `cp_w = 1500 + 1.0路T` / `cp_c = 420 + 2.09路T +
   6.85e-4路T虏`, then the frozen-`rhos` divisor of item 1, then the radiation
   exchange formulation) and read the same three columns.
7. **The ownership of the conversion-rate error — measured, closed.**
   §5.4 scores our conversion curves against the experiment (`rmseX` 0.020— .104
   depending on level) and §7.4 measures OpenFOAM's curves against ours (never worse
   than 0.053 in `X`, half-conversion within 0.4— 0.4 s).  Chaining those two readings
   bounded the model-versus-experiment rate error that the two implementations
   **share** at roughly our own `rmseX`, but that was an inference from two
   measurements rather than a measurement.  The direct reading has since been added to
   `of_conversion_compare.py` (`rmse_bias_vs_exp()`, built the same way
   `ax_exp_feature_score.score()` builds `rmseX`, with the campaign's `ours` column
   reproducing §5.4 cell for cell as a cross-check) and the answer is in §7.4: OpenFOAM
   sits **the same distance from the experiment** as we do (0.027— .101 against our
   0.020— .104) with the **same sign of bias at all six levels**, so the rate error
   belongs to Park's kinetic table, not to this solver.  The instrument was extended
   rather than `ax_exp_feature_score`, because the latter is on the queued analysis
   pipeline's import path (`park5_report_snapshot` -> `plot_exotherm_verdict` ->   `park6_verdict_table` -> `ax_exp_feature_score`) while `of_conversion_compare.py` is
   only reached by the later `park6comsol` watcher, so the 6/6 run was never at risk.

**Open mechanism question.**  §7.1's `centre/uniform` candidate separates all
thirteen measured rows, but that separation is now measured to be **weaker evidence
than the row count suggests**: inside each scheme the ratio is monotone in bath
temperature and the peak/no-peak cut coincides with the temperature cut, so every row
except one is also consistent with "cold legs peak, hot legs do not".  The single
same-temperature comparison that discriminates is the 736 K triple
(`park6comsol 1.4634` peaks, `park6 1.4732` peaks, `m3 1.5884` does not) — and the
ratio does not order the excursion *sizes* (at 688 K the ratio order `m3 > park6` is
the reverse of the amplitude order).  The mechanism proposed for it (a concentrated
pool firing where the sensible deficit is largest) is a hypothesis, not a
measurement.  It needs a dedicated single-scheme, single-bath-temperature test with
the pool position varied before it is quoted as *the* discriminator; §7.2 records it
as a falsifiable prediction in the meantime, and §7.1 item 3's peak-Q shortfall
candidate is better motivated but not independent of temperature either.

**Reproducibility gap: legs carry no code revision.**  The sampling headers stamp
the run name, `dx`, `dt` and the grid but not the tree that produced them, so
"these six legs are one experiment" rests on an argument (§9.1) rather than on a
field in the data.  A second session was in fact computing in this checkout during
the sweep; the edit it made turned out to be inert for LBM_ax, but nothing in the
output could have told us that.  Stamping `git rev-parse --short HEAD` plus a
dirty-tree flag into the exporter's header line would close it.

**Reference-data caveats carried from the benchmark package** (not addressed
here, recorded so they are not lost): the experimental mass-loss column names sit
up to 5 K away from the temperature-curve nominal (a thermocouple-vs-setpoint
offset), and `massdrop_errors.txt` disagrees with `massdrop_park.dat` for the same
temperature column -- the package README flags those values as unsafe to compare
against.
