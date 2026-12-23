# Park 2010 model-1 (five reactions) T-scan — `park5` family

Started. Branch `feat/ax-idealgas-expansion-source`. **Status: COMPLETE —
6 of 6 legs**, all read out in §4.1/§4.2: 879 K finished 16:05, 831 K 16:34, 783 K 16:56,
736 K 17:59 (after the restart recorded below), 688 K 18:39, 633 K 19:34.  Driver total
121.7 min of solver time for the three legs it ran, every leg `rc=0` reaching 100 % of its
canonical `endTime` and printing `[ACTIVE]` on the scheme-fired canary.

**19:55 correction (material).**  An excursion-shape measurement added after the sweep
(`park5_overheat_shape.py`, §4.3) showed that park5 develops **no peak at any of the six
levels** — every leg's centre rises monotonically and never comes back down
(`fallback = 0.000 K`), so its positive `peak − wall` values at 633/688/736 K are the window
end of a monotone approach, not thermal excursions.  The earlier "P2 is CONFIRMED at 688 K"
reading is therefore **withdrawn** and P2 is recorded as *not decidable as posed*: the swap
**removes** model-3's cold-end excursion (real at 633/688 K, where it peaks and gives back
2.32 K / 7.57 K) rather than postponing it.  §3 P2, §3.1 N6 and §4.2 carry the corrected
wording.  This strengthens the campaign's headline — a scheme that never overheats cannot
supply the missing 736 K peak — but weakens one sub-claim that had been reported as confirmed.
Six-leg serial scan first launched 15:40 (`scripts/experiments/run_park5_tscan.py`, background
job `pwsh-461`), order 879 → 831 → 783 → 736 → 688 → 633 (shortest leg first, so the family
panel can be produced early).

**The first launch died at 736 K and the leg was restarted from t=0 (recorded 17:29).** The
first 736 K attempt ran 16:57 → **17:22:22** and reached **t = 711.5 s of 800 s (88.9 %)**;
its log ends in `Aborted!` with no traceback and the 688 K / 633 K legs never started. No
python process survived. The trigger was not the solver: the driver's launching shell tree was
terminated when an interrupted foreground wait call killed its children (the driver itself was
running as a background job in that same tree). ⇒ **A long foreground wait must not share a
process tree with a background solver job**; poll by reading the log files instead. The
711.5 s partial is **discarded and not quotable** (§4.2 quotes only complete legs) — the driver
resumes at whole-leg granularity only (`>= 98 %` of `endTime` ⇒ skip, otherwise rerun from 0),
so there is no mid-leg restart. Relaunched 17:28:45 as background job `pwsh-12`: the reentrancy
gate skipped 879/831/783 (each 100 % of its `endTime`) and restarted 736 K. At the measured
rate of 0.458 s physical per s wall the three remaining legs need ≈ 29 + 44 + 55 min.

This report is the counterpart of `ax_tscan_overlay.md` (model-3 family). The
kinetics record it builds on is `docs/reference/pyrolysis_kinetics_schemes.md`; the scheme
parameters are read from `data/reference/park2010_kinetics.csv`.

## 1. What was swapped

| | previous family (`paperprop`) | this family (`park5`) |
|---|---|---|
| scheme | Park 2010 **model-3 (Table 9)**, three reactions | Park 2010 **model-1 (Table 3)**, **five** reactions |
| wood routes | `wood => tar` (A=2.0e10, Ea=147996.9, dH=+110000), `wood => intermediate` (A=2.51e7, Ea=116402.5, dH=0) | `wood => char` (A=3.27e6, Ea=111700, dH=+64000), `wood => tar` (A=1.08e10, Ea=148000, dH=+64000), `wood => syngas` (A=4.38e9, Ea=152700, dH=+64000) |
| secondary | `intermediate => 0.65 char + 0.35 syngas` (A=1.38e10, Ea=157975.3, dH=−210000) | `tar => char` (A=1.00e5, Ea=108000, dH=−42000), `tar => gas` (A=4.28e6, Ea=108000, dH=−42000) |
| drying | `moisture => H2O` (A=13.6, Ea=24100, dH=+2260000) — **kept, moisture initial = 0 so it never fires** | identical (same key, untouched) |

The unit mass stoichiometry of model-1 is not a fitting choice: it is the Model-1 column of
Park's Table 2 ($\partial\rho_a/\partial t=-(k_t+k_g+k_c)\rho_a$,
$\partial\rho_c/\partial t = k_c\rho_a + k_c2\rho_t$).

**Repo-vocabulary trap** (recorded before the data): `park_open_{2d,ax,3d}.yaml` /
`wood_sphere_ax_calibrated.yaml` implement the **proposed (Table 10) six-reaction** scheme, and
`tests/docs/experiments/ax_tscan_overlay.md` once called that campaign a
"five-reaction calibration scheme". "Five reactions" in this report means **Table 3 model-1**
only. Corrected in `docs/reference/pyrolysis_kinetics_schemes.md` §3.1.

**One independent reason to run it**: model-1 contains exactly the two **exothermic tar**
reactions (−42 kJ/kg) that Park himself rules out as the cause of the experimental centre peak
(`data/reference/zotero/park2010.txt:566-573`). If the five-reaction scheme also fails to
reproduce the 736 K overshoot, that statement gets an independent, model-side check.

## 2. Single-variable evidence

`scripts/experiments/build_park5_tscan.py` generates the six configs by exact string
replacement, each replacement asserted to occur **exactly once** (a missing pattern aborts
loudly):

- the whole three-reaction block → the five-reaction block (+ drying kept verbatim);
- `basic.name`, `author` (`model-3 scheme` → `model-1 (Table 3) five-reaction`);
- four output paths: `vtk_*`, `ckpt_*`, `output_dir` (sampling), and the snapshot stem —
  renamed **before** the load so the `sampling.clear: true` path can never erase the
  canonical model-3 archive.

Verified before launch:

- comment-stripped diff of every generated config against its base = **66 lines** (the
  reaction block, the name/author lines and the four paths) — nothing else moves;
- `.venv/Scripts/python.exe -m cli -c configs/ax_ofcp_T{T}_park5.yaml --check-config` ⇒
  `Configuration validation: PASSED (no errors or warnings)` for all six;
- `scripts/experiments/park5_scheme_compare.py` family scan ⇒
  `FAMILY model-1: 6/6 configs carry identical reaction parameters (OK)` and the same for
  model-3 ⇒ the family varies `endTime` and the scheme, not the kinetics.

Warm-up canary (the scheme must actually fire): the driver prints, per leg, the solid state
at the first complete checkpoint and fails the leg to `INERT -- the scheme did not fire` when
wood has not moved below 0.9 and no char/intermediate has appeared. First observed park5
solid state at 879 K, t=95 s: `wood 2.6320e-3`, `char 4.3982e-4`, `tar 4.8746e-5`,
`syngas 2.4267e-4`, `intermediate 0` — versus model-3 at the same furnace temperature and time
`wood 2.3203e-3`, `char 3.4177e-4`, `tar 2.5204e-4`, `syngas 2.9548e-5`,
`intermediate 3.2642e-4`. Both schemes are alive; park5 eats wood more slowly and makes almost
no tar early, exactly as §3 predicts.

## 3. Pre-registration (written before any leg finished)

`scripts/experiments/park5_scheme_compare.py` (isothermal Arrhenius evaluation on the configs'
own parameters, $k=A\exp(-E_a/RT)$, $R=8.314462618$ J/mol/K):

| T [K] | model-3: $k_{wood}$ [1/s] | model-3: $t_{90}$ [s] | model-3: $k_{inter}$ | model-1: $k_{wood}$ | model-1: $t_{90}$ | model-1: $k_{tar}$ | model-1: $\tau_{tar}$ [s] |
|---|---|---|---|---|---|---|---|
| 633 | 0.01849 | 124.5 | 0.001271 | 0.009702 | 237.3 | 0.005365 | 186.4 |
| 688 | 0.1526 | 15.09 | 0.01400 | 0.08468 | 27.19 | 0.02767 | 36.14 |
| 736 | 0.7653 | 3.009 | 0.08481 | 0.4412 | 5.219 | 0.09479 | 10.55 |
| 783 | 3.112 | 0.740 | 0.3994 | 1.847 | 1.246 | 0.2734 | 3.657 |
| 831 | 11.18 | 0.206 | 1.622 | 6.795 | 0.3389 | 0.7128 | 1.403 |
| 879 | 35.14 | 0.0655 | 5.654 | 21.77 | 0.1058 | 1.674 | 0.5975 |

Net reaction enthalpy per kg of wood (both tar-fate bounds; positive = endothermic):

| T [K] | model-3: tar inert | model-3: tar burnt | model-1: tar inert | model-1: tar burnt |
|---|---|---|---|---|
| 633 | +7.30e4 | +2.2e3 | +6.40e4 | +3.53e4 |
| 736 | +9.02e4 | +5.25e4 | +6.40e4 | +3.18e4 |
| 879 | +1.01e5 | +8.23e4 | +6.40e4 | +3.06e4 |

Two competing mechanisms, and they point in **opposite** directions:

1. **Less heat absorbed per kg of wood** (model-1 +64 kJ/kg on every wood route: −29 % at
   736 K against model-3's blended +9.0e4 J/kg) ⇒ the solid should run **hotter** ⇒ a larger
   centre overshoot.
2. **Wood consumed ~1.6× slower** (21.77 vs 35.14 s⁻¹ at 879 K) and the tar pool released into
   an exothermic-but-small sink (−42 kJ/kg, τ_tar = 10.55 s at 736 K) ⇒ conversion lags and the
   heat arrives **later**, when the particle is already nearer the bath ⇒ a smaller overshoot
   with a **later** peak.

Pre-registered observables, in priority order:

- **P1 (high confidence)**: at a common time the park5 conversion curve lies **below** the
  model-3 one at every furnace temperature (slower wood kinetics). At the end times the gap
  should narrow but not vanish: model-3's terminal conversion is 0.700 at 633 K and 0.768 at
  688 K (experiment 0.679 / 0.758), i.e. it does not complete at either temperature, so park5
  is expected a little lower there.
- **P2 (high confidence)**: the centre-temperature peak time in park5 is **later** than in
  model-3 at equal furnace temperature.
  ⚠ **P2 is only decidable at two of the six levels**, and this was checked before the park5
  legs landed so the outcome cannot be called a post-hoc choice. The comparison table prints
  the model-3 peak time for every level (a trailing `=` marks a peak that sits on the window
  end, i.e. a still-rising curve rather than a peak): `633 K → 1090.0 s` and `688 K → 590.0 s`
  are interior, while `736 K → 800.0 =`, `783 K → 600.0 =`, `831 K → 600.0 =` and
  `879 K → 500.0 =` are all window ends. So P2 can be tested at **633 K and 688 K only** —
  which are the last two legs of the queue — and at the four higher levels both schemes are
  still rising when the run stops, where "later peak" has no referent.
  ⚠ **Outcome (added 19:55): the premise of this test fails.**  park5 develops no peak at
  either testable level — its centre rises monotonically without ever coming back down
  (`fallback = 0.000 K` at all six levels, `scripts/experiments/park5_overheat_shape.py`,
  §4.3) — so P2 cannot be decided as posed and is recorded as such rather than as a
  confirmation.
- **P3 (open — this is the point of the run)**: peak **height** direction. If it rises towards
  the experiment (+34 K at 688 K, +58.57 K at 736 K), mechanism 1 dominates; if it stays flat
  or falls, mechanism 2 does, and the "ignition margin" attribution in
  `ax_exotherm_peak_accepted.md` survives a scheme swap.
- **P4**: the park5 family must not silently reproduce model-3 (the `exo_rhosfix` lesson: a
  leg that is bit-identical to its base carries no information). Checked by reading
  `TS_center_point.csv` against the model-3 leg of the same temperature.
- **P5 (added 17:00, while the 736 K leg was running and 688/633 had not started)**: the
  model-3 Semenov margin `peak(Q_rxn)/G ÷ RT²/Ea` measured at the four levels that already have
  completed model-3 legs is **0.85× at 736 K, 0.71× at 783 K, 0.54× at 831 K, 0.37× at 879 K** —
  one monotone ordering that mirrors the experimental overshoot ordering (+58.6 / +25.3 / −5.9 /
  −16.0 K). The two legs still to run are the **colder** ones, where the experiment overshoots
  *less* (+34.0 K at 688 K, +4.0 K at 633 K), so the ordering predicts the margin at 688 K and
  633 K comes out **looser than 0.85×**. If instead 688 K lands at or below 0.85×, then the
  margin ordering does not track the experiment's temperature dependence and the Semenov
  attribution in `ax_exotherm_peak_accepted.md` must be weakened to a 736-K-local
  statement rather than a cross-temperature mechanism.
  **Outcome (measured 17:05 from the existing model-3 688/633 legs, i.e. before the park5 688 K
  and 633 K legs existed): the margin is 0.65× at 688 K and 0.16× at 633 K ⇒ P5 is FALSIFIED.**
  The margin is *not* ordered like the experimental overshoot: 633 K has the tightest margin of
  all six levels (0.16×) while its experiment overshoots by only +4.0 K, and 688 K (0.65×) is
  tighter than 736 K (0.85×) whose experiment overshoots most (+58.6 K). The Semenov ratio is a
  **736-K-local** reading, not a cross-temperature selection rule; the four-level pattern in
  §4.2 is kept only as the within-window observation it is.
  ⚠ ** 22:51 二次更正（推翻上面这条 outcome 本身）**：整套 margin 口径**已撤回**——
  `G` 是由**含反应热**的净值反解出来的（比值自身循环）；改用不含反应热的
  `G_ht = (Q_exch + Q_rad)/ΔT` 重算 12 条腿后，六档读
  **nan / 19.45× / 1.54× / 1.11× / 0.67× / 0.44×**，且换帧即换数 ⇒ **P5 不是「被证伪」，
  而是「无法按原样评估」**（判据台已停止输出临界/点火结论）。上面 0.16…0.85× 的数字与本段
  outcome 一律作**历史记录**读，不得引用；详见 §4.2 第 2 条与
  `stale_conclusion_audit.md` §1。

### 3.1 Numeric pre-registration for the three legs still queued

**Written 17:33, while the 736 K leg had reached $t=25$ s of 800 s after its restart and the
688 K / 633 K legs did not exist.** The three finished legs supply a measured pattern; the
point of writing the numbers down *here* is that the same pattern can otherwise be claimed
as a successful prediction whichever way the last three fall.

Measured on the three complete levels (m3 → park5): terminal $X$ **+0.021, +0.020, +0.020**
(0.799→0.820, 0.809→0.829, 0.819→0.839); $t_{50}$ **1.00–1.05×** (170→175, 135→135, 105→110);
centre peak−wall **more negative by 0.21–0.67 K**; `max|dTS|` **52.0–59.0 K**.

| # | pre-registered for 736 / 688 / 633 K | falsified if |
|---|---|---|
| N1 | terminal $X$(park5) − $X$(m3) in **+0.015 … +0.025** at all three levels (extrapolated from the three measured +0.020…+0.021 — a weak prior, recorded as such) | any level $\leq 0$, or $> +0.03$ |
| N2 | $t_{50}$ ratio park5/m3 **rises as $T$ falls**: ratio(633 K) > ratio(688 K) > ratio(736 K) $\geq$ 1.0, and **633/688 exceed the measured 1.05** | any ratio $< 1.0$, or the ordering inverted |
| N3 | the ratio is **capped by the wood-rate ratio** $k_{wood}$(m3)/$k_{wood}$(p5) = **1.735 / 1.802 / 1.906** at 736 / 688 / 633 K (upper bound only — heat transfer moderates it) | a ratio above its own cap |
| N4 | centre peak−wall **more negative in park5** than in m3 at all three levels (mechanism 2 keeps dominating) | park5 peak−wall > m3 peak−wall at any level |
| N5 | `max|dTS|`(park5 vs m3) **$\geq$ 30 K** at all three levels (the `exo_rhosfix` non-no-op floor) | any level $<$ 30 K |
| N6 | P2 thresholds, already fixed in §3: park5 centre peak is **interior and later** — $> 590.0$ s at 688 K ($< 1200$ s) and $> 1090.0$ s at 633 K ($< 1500$ s) | peak at the window end, or $\leq$ the m3 peak time |

N2 is the one with real content. The measured 1.00–1.05 says conversion at 783–879 K is
**not** kinetically limited — the wood-rate ratio there is 1.65–1.69 yet the conversion time
barely moves, so heating dominates. If that stays true down to 633 K ($k_{wood}$ smaller by
another $2\times$ in the *slower* scheme, $\tau_{tar}=186$ s against a 1500 s window), then
conversion is heat-transfer-limited at all six levels and N2 fails; if it is kinetic at the
cold end, N2 holds. Both readings are publishable, and which one it is decides whether the
constant $X\approx+0.020$ offset in N1 has a kinetic or a stoichiometric explanation.

**Outcome at 736 K (measured 18:00, the leg having finished at 17:59 — 688 K / 633 K still
running, so N2's ordering test stays open):**

| # | at 736 K | verdict |
|---|---|---|
| N1 | $X$(p5) − $X$(m3) = 0.809 − 0.785 = **+0.0241** | **holds** (predicted +0.015…+0.025; inside, near the top) |
| N2 | $t_{50}$ ratio = 230/225 = **1.022** | no verdict yet (≥ 1.0 as required; the ordering test needs 688/633) |
| N3 | cap at 736 K = 1.735, measured 1.022 | **holds** (below its cap) |
| N4 | peak−wall **+0.44 → +0.28 K** (park5 more negative) | **holds** |
| N5 | `max\|dTS\|` = **45.38 K** | **holds** (≥ 30 K) |
| N6 | both peaks sit on the window end (m3 800.0 =, p5 800.0 =) | **not applicable** — as §3 pre-registered, P2 is decidable at 633/688 K only |

N1 holding at 736 K to within 0.001 of its upper edge is worth noting because that level is
where the two schemes' *net reaction integrals* differ most (Δ = 348 J, §4.2) — the constant
offset is therefore not driven by the heat release at all.  N2 remains the live question: 1.022
at 736 K is inside the 1.00–1.05 band already measured at 783–879 K, so the ratio has **not**
yet begun to climb as the temperature falls.

**Outcome at 688 K (measured 18:40, the leg having finished at 18:39 — 633 K still running, so
N2's ordering test has one level left):**

| # | at 688 K | verdict |
|---|---|---|
| N1 | $X$(p5) − $X$(m3) = 0.792 − 0.768 = **+0.0240** | **holds** (inside +0.015…+0.025) |
| N2 | $t_{50}$ ratio = 325/315 = **1.032** | **ordering holds** (1.032 > 1.022 at 736 K), but the "**exceeds 1.05**" clause **fails** — see below |
| N3 | cap at 688 K = 1.802, measured 1.032 | **holds** (well below its cap) |
| N4 | peak−wall **+8.03 → +0.35 K** (park5 7.68 K colder) | **holds**, by the largest margin of any level |
| N5 | `max\|dTS\|` = **32.99 K** | **holds** (≥ 30 K; at the time of this reading the narrowest of the five measured levels — 633 K later came in at 11.64 K and falsified the floor) |
| N6 | park5 argmax **1185.0 s** vs m3 **590.0 s** — but park5's curve never decays, so it has no peak (§4.3) | **premise fails** — suppression, not delay; not a confirmation |

N2 is therefore **partly falsified at 688 K**, and the wording matters: the *monotone* part of the
prediction is alive (the ratio does rise as $T$ falls: 1.000 at 831 K, 1.022 at 736 K, 1.032 at
688 K, and it sits below its kinetic cap of 1.735 / 1.802 as N3 requires), but the specific claim
that 688 K would clear 1.05 is **wrong** — the ratio is climbing far more slowly than the
$k_{wood}$ ratio (1.80) would allow.  The reading is that conversion is heat-transfer-limited
over 688–879 K, and the residual kinetic sensitivity is ~3 % per 48 K of furnace temperature.
The 633 K leg is the last chance for the "climbs past 1.05" clause: its $k_{wood}$ ratio is the
largest of all six (1.906).

**Outcome at 633 K (measured 19:35, the sweep complete):**

| # | at 633 K | verdict |
|---|---|---|
| N1 | $X$(p5) − $X$(m3) = 0.753 − 0.700 = **+0.0530** | **FALSIFIED** (nearly double the +0.025 upper edge; the rule said "> +0.03") |
| N2 | $t_{50}$ ratio = 595/565 = **1.053** | **ordering holds** — 1.000 / 1.022 / 1.032 / 1.053 at 831 / 736 / 688 / 633 K, monotone as predicted — and **this is the one level that clears 1.05** |
| N3 | cap at 633 K = 1.906, measured 1.053 | **holds** (far below its cap) |
| N4 | peak−wall **+6.03 → +0.02 K** (park5 6.01 K colder) | **holds** (six out of six levels) |
| N5 | `max\|dTS\|` = **11.64 K** | **FALSIFIED** (below the 30 K floor — still nowhere near a no-op, but the floor was wrong) |
| N6 | park5 hot spot **+0.024 K at t = 1500 s** (window end), still **below** the bath until 1480 s | **FALSIFIED** — and the earlier "direction holds by censoring" reading is withdrawn (§4.3): park5 barely overheats at all here |

Scorecard over the six levels: **N2, N3, N4 hold everywhere they are testable; N1 holds at five
of six and fails at 633 K; N5 fails at 633 K; N6's premise fails at both testable levels (park5
produces no peak — §4.3), so P2 is recorded as not decidable as posed.**
N2's threshold clause and N1's failure are the same effect seen from two sides — at 633 K the
conversion clock finally becomes kinetic rather than thermal (ratio 1.053 against a 1.906 cap,
where the five warmer levels sat at 1.000–1.048), and the same contraction of the intermediate
pool that speeds park5's conversion also pushes its terminal $X$ 5.3 pp above model-3's.

## 4. Readings

### 4.1 879 K — first leg complete (t=500 s, 16:05)

| quantity | model-3 (`ofcp_T879_paperprop`) | park5 (`ofcp_T879_park5`) | experiment | OpenFOAM |
|---|---|---|---|---|
| terminal conversion $X$ @500 s | 0.819 | **0.839** | 0.829 | 0.816 |
| terminal `char/m0` | 0.181 | 0.161 | — | — |
| $t(X{=}0.5)$ [s] | 105.0 | **110.0** | — | — |
| centre peak − wall [K] | −0.90 | **−1.37** | **−16.0**（下降段） | +82.4 |
| peak time [s] | 500（窗口端点，仍在升） | 500（窗口端点，仍在升） | — | — |
| `max|dTS|` park5 vs m3 [K] | — | **59.04** | — | — |

ACTIVITY canary (runner stdout): `wood 0.0000, char 0.1610, inter 0.0000, solid 0.1610 [ACTIVE]`;
leg log: `Execution time:294.82s, Total:1551.14s, MLUPS=310.73`,
`t(LU)=100000 : Max velocity magnitude (LU) : 0.0859751, Max temperature: 895.9184945 K`.

Pre-registration scorecard at this furnace temperature:

| # | pre-registered | outcome at 879 K |
|---|---|---|
| P1 | park5 conversion **below** m3 at common times | **half confirmed**: $t(X{=}0.5)$ later (110 vs 105 s) ✓, but the **terminal** value is **higher** (0.839 vs 0.819) ⇒ the curves cross ✗ |
| P2 | park5 peak **later** | **not testable here**: both peaks are the window endpoint (both still rising) |
| P3 | peak-height direction open | park5 is **0.47 K colder** (−1.37 vs −0.90 K) ⇒ mechanism 2 (slower kinetics) slightly dominates at 879 K; both remain ~15 K from the experimental decline |
| P4 | park5 must not be a no-op replay of its base | ✓ `max|dTS| = 59.04 K` |

P1's late reversal has a stoichiometric reading: model-1 consumes wood more slowly early, but it
*finishes* the solid — the canary shows `wood 0.0000` **and** `inter 0.0000` — while model-3's
terminal state leaves more behind (0.181 vs 0.161 per kg of wood). Two monotone curves with
different asymptotes cross; the crossing is the observable, not a contradiction.

**Where P1 moves, and where it does not reach.** `plot_park5_vs_m3.py` now prints the same
$t(X{=}0.5)$ for the experiment and OpenFOAM as well, and the reference times widen the picture
considerably (all in seconds; the experiment column needs no model leg, so it is available for
every level):

| level | $t_{50}$ exp | OF | m3 | park5 |
|---|---|---|---|---|
| 633 K | 600.0 | 585.0 | 565.0 | 595.0 |
| 688 K | 400.0 | 315.0 | 315.0 | 325.0 |
| 736 K | 280.0 | 225.0 | 225.0 | 230.0 |
| 783 K | 240.0 | 175.0 | 170.0 | 175.0 |
| 831 K | 200.0 | 140.0 | 135.0 | 135.0 |
| 879 K | 160.0 | 115.0 | 105.0 | 110.0 |

So the pre-registered direction is real at all six levels: park5 delays $t_{50}$ by 5 s at
879 K, 5 s at 783 K, 10 s at 688 K, 5 s at 736 K, 0 s at 831 K (the sampled grid cannot resolve
less) and by **30 s at 633 K** — against a model-to-experiment gap of 35–85 s at those same
levels (35 s at 633 K, 55 s at 879 K, 65 s at 831 K, 70 s at 783 K, 55 s at 736 K, 85 s at
688 K — exp 600/160/200/240/280/400 s against m3 565/105/135/170/225/315 s).  In *relative*
terms the swap is worth almost nothing over 688–879 K — it closes **0–12 %** of the gap there
(0 % at 831 K, 7 % at 783 K, 9 % at 879 K, 9 % at 736 K, 12 % at 688 K) — but **86 % at 633 K**
(30 s of a 35 s gap).  This is the §3.1 N2/N3 question in its first form, and it is the
sharpest temperature-dependent statement in the campaign: five levels sit in a narrow
1.00–1.05 $t_{50}$-ratio band while their wood-rate ratios span 1.61–1.80, i.e. the conversion
clock is set by heat transfer and not by the Arrhenius rate over 688–879 K; at 633 K the ratio
climbs to 1.053 against a 1.906 kinetic cap and the conversion clock starts to become kinetic
after all.

### 4.2 the other levels (all six)

**Final table (6 of 6 legs complete; produced by `plot_park5_vs_m3.py`, which refuses to
plot a level that is not complete in *both* schemes).**  Each leg's own full window:

| T [K] | $X$ exp | $X$ OF | $X$ m3 | $X$ park5 | $t(X{=}0.5)$ m3 → p5 [s] | peak−wall m3 → p5 [K] | char m3 → p5 | `max|dTS|` [K] |
|---|---|---|---|---|---|---|---|---|
| 633 | 0.679 | 0.693 | **0.700** | 0.753 | 565.0 → 595.0 | **+6.03 → +0.02** | 0.188 → **0.247** | 11.64 |
| 688 | 0.758 | 0.770 | **0.768** | 0.792 | 315.0 → 325.0 | **+8.03 → +0.35** | 0.232 → **0.208** | 32.99 |
| 736 | 0.789 | 0.787 | **0.785** | 0.809 | 225.0 → 230.0 | **+0.44 → +0.28** | 0.215 → **0.191** | 45.38 |
| 783 | 0.774 | 0.799 | **0.799** | 0.820 | 170.0 → 175.0 | **−0.35 → −1.02** | 0.201 → **0.180** | 52.03 |
| 831 | 0.809 | 0.809 | **0.809** | 0.829 | 135.0 → 135.0 | **+0.05 → −0.16** | 0.191 → **0.171** | 56.30 |
| 879 | 0.829 | 0.816 | 0.819 | **0.839** | 105.0 → 110.0 | **−0.90 → −1.37** | 0.181 → 0.161 | 59.04 |

What the six finished legs say (the sweep is complete):

- **P2 (later peak) — WITHDRAWN as a confirmation; the result is suppression, not delay.** The
  literal comparison holds at 688 K (argmax 1185.0 s vs model-3's 590.0 s), but §4.3 shows park5
  has **no peak at all** there: its centre rises monotonically, crosses the bath at 890 s and is
  still rising at the window end (`fallback = 0.000 K`), whereas model-3 crosses at 525 s, peaks
  at **+8.03 K** and gives back **7.57 K**.  Comparing "peak times" therefore compares a thermal
  event against a non-event, so P2 is **not decidable as posed** — what the swap does is
  **remove** the excursion rather than postpone it.  At 633 K the same holds more strongly:
  park5's centre is still *below* the bath at 1480 s and ends at +0.024 K, so it barely
  overheats at all (model-3: +6.03 K at 1090 s, giving back 2.32 K).
- **P4 holds and is not vacuous**: `max|dTS|` = 12–59 K on all six levels — the swap changes the
  transient strongly, so it is not the `exo_rhosfix` class of no-op replay (`max|dTS| = 0.00`).
  The 633 K level is the smallest (11.64 K) and it is where §3.1 N5's $\geq 30$ K floor is
  **falsified** — the cold leg is the least sensitive of the six, but 12 K is still orders of
  magnitude away from a no-op replay.
- **P3 (peak-height direction) has a consistent sign, and it is the *cold* one**: at all six
  levels the park5 centre is **colder** than model-3 (`peak − wall`: +6.03 → +0.02 K at 633 K,
  +8.03 → +0.35 K at 688 K, +0.44 → +0.28 K at 736 K, +0.05 → −0.16 K at 831 K, −0.35 → −1.02 K
  at 783 K, −0.90 → −1.37 K at 879 K — the swap costs 0.16–7.68 K of overshoot, and the cost is
  **largest at the two coldest levels**, where model-3 has real heat to release and park5 does
  not).  The scheme that *has* the
  tar secondary reactions (`tar → char` and `tar → gas`, −42 kJ/kg each) is **not** hotter here —
  so the missing 736 K overshoot does not come from their absence in model-3.  This is
  independent support for Park's own statement
  (`docs/reference/pyrolysis_kinetics_schemes.md` §4).
  The 736 K level is the decisive one for P3 — it is where the experiment overshoots most
  (**+58.57 K**) — and park5 moves the centre **0.16 K further away** from it, from +0.44 K to
  +0.28 K.  A scheme swap that had been able to reach the measured peak would have had to show
  a *larger* overshoot here; it shows a smaller one, so P3 is answered "colder" at the level
  that matters most and the P1/P2 mechanism (2) is not an artefact of model-3's kinetics.
- **Terminal conversion: park5 is above the experiment at *every* level, and the offset breaks
  its own constancy at 633 K.**  Measured $X$(park5) − $X$(exp): **+0.074** (633), +0.034 (688),
  +0.020 (736), +0.046 (783), +0.020 (831), +0.010 (879); the same differences for model-3 are
  **+0.021**, +0.010, −0.004, +0.025, **0.000**, −0.010.  Model-3 is within 0.010 of the
  experiment at 688/736/831/879 K and reaches +0.021/+0.025 at the two ends, while the
  five-reaction scheme overshoots terminal conversion at every level — **most at 633 K, by
  +0.074**, more than three times model-3's error there.
  The park5−m3 offset is near-constant over the middle of the range (**+0.0240, +0.0241,
  +0.0212, +0.0199, +0.0204** at 688/736/783/831/879 K — see §3.1 N1, whose +0.015…+0.025 band
  holds at all five) but it **doubles to +0.0530 at 633 K**, so N1 is **falsified at 633 K**.
  The mechanism is the one §3.1 N2 pointed at, and it is visible in the scheme constants rather
  than inferred: at 633 K model-3's bottleneck step (`intermediate => 0.65 char + 0.35 syngas`)
  has $k = 0.001271$ s⁻¹, i.e. $\tau = 787$ s against a **1500 s** window, so a large
  intermediate pool is still sitting in the solid at the end, while park5's slowest secondary
  route is tar ($\tau = 186$ s, eight times further inside the window) and park5 has no
  intermediate species at all.  Since $X = 1 - Y_s$ counts that pool as solid, the cold end is
  exactly where the two schemes' *solid composition* — not their wood rate — separates them.
  This also explains the char-yield sign flip below.
- **Endpoints move by 2–7 pp of conversion and the char difference changes sign at 633 K.**
  park5−m3 char: **+0.059 at 633 K** but **−0.020…−0.024 at all five other levels** (0.247 vs
  0.188 at 633 K against 0.208 vs 0.232 at 688 K).  At 633 K park5 converts more wood and leaves
  more char; from 688 K up it converts more wood and leaves *less* char.  Both are the same
  near-constant yield shift seen at 688–879 K; 633 K is the level where the intermediate
  bottleneck inverts the solid bookkeeping.

**Energy ledger at all six levels.**  Each leg is read with the reaction table it actually
ran (`ax_exotherm_criteria.py --scheme m3|park5`; the instrument used to hardcode model-3, so
its `Q_rxn`/`E3rem`/Semenov columns were meaningless on a park5 leg — fixed 16:41 and verified
against the model-3 canonical 736 K numbers, which reproduce exactly):

| T [K] | scheme | $\int Q_{rxn}\,dt$ [J] | peak $Q_{rxn}/G$ vs $RT^2/E_a$ [K]（**口径已于 撤回**） | exotherm pool [J] | `C_model`/`C_true` | particle-mean peak − wall [K] |
|---|---|---|---|---|---|---|
| 633 | m3 | −27.9 | 3.4 vs 20.7 (**0.16×**) | 328.4 | 1.70× | **+3.08** |
| 633 | park5 | −345.3 | 9.0 vs 30.7 (0.29×) | 3.9 | 1.56× | −0.32 |
| 688 | m3 | **+22.3** | 15.2 vs 23.2 (**0.65×**) | 404.6 | 2.93× | **+3.25** |
| 688 | park5 | −345.1 | −0.0 vs 36.3 (−0.00×) | 6.5 | 3.10× | −0.21 |
| 736 | m3 | **+3.2** | 21.5 vs 25.4 (**0.85×**) | 374.8 | 3.47× | −0.25 |
| 736 | park5 | −344.4 | 0.0 vs 41.6 (0.00×) | 7.0 | 2.26× | −0.30 |
| 783 | m3 | −56.3 | 19.8 vs 27.8 (0.71×) | 351.9 | 2.50× | −0.64 |
| 783 | park5 | −342.1 | −0.0 vs 45.9 (−0.00×) | 6.5 | 2.41× | −0.91 |
| 831 | m3 | −83.6 | 16.0 vs 29.3 (0.54×) | 332.8 | 4.05× | −0.53 |
| 831 | park5 | −335.5 | 0.0 vs 49.7 (0.00×) | 5.7 | 4.14× | −0.61 |
| 879 | m3 | −160.8 | 12.6 vs 34.4 (0.37×) | 316.7 | 3.05× | −1.00 |
| 879 | park5 | −363.5 | 0.0 vs 54.0 (0.00×) | 4.9 | 3.01× | −1.17 |

The three cold levels are the sharpest reading in this table, and they agree with each other.
Model-3's net reaction integral there is **+22.3 J (688 K) and +3.2 J (736 K) — thermoneutral to
within a few percent** — and even its coldest value (−27.9 J at 633 K) is an order of magnitude
below park5's, because its +110 kJ/kg wood route and its −210 kJ/kg intermediate route very
nearly cancel at those temperatures.  park5 instead absorbs **−345 J at all three**, while
offering only a **3.9–7.0 J** exotherm pool (1.0–1.9 % of model-3's 328–405 J).  So the cold
levels, where the experiment overshoots by +4.0, +34.0 and +58.6 K, are exactly where model-3
still has 328–405 J of exothermic capacity and park5 has under 7 J.  This is a *scheme-level*
statement that does not depend on the missing peak.  The particle-mean column shows the
consequence directly: at 688 K and 633 K model-3 lifts the particle mean **+3.25 K and +3.08 K
above the furnace** — its two largest positive values of the six levels, both at the cold end —
while park5 sits at **−0.21 K and −0.32 K**, and the same ordering holds at 736 K (−0.25 vs
−0.30 K).  park5's net absorption is almost temperature-independent (**−335…−364 J at all six
levels**) whereas model-3's runs from +22 J to −161 J across the same range, so the two schemes
diverge most precisely where the experiment says the heat release is largest.

Two scheme-level readings, both independent of the missing overshoot:

1. **park5 is strongly net endothermic; model-3 is nearly balanced.**  Model-1's three wood
   routes are all **+64 kJ/kg** and only its two tar routes release heat (−42 kJ/kg) — and its
   tar is consumed almost as fast as it forms (k(tar)=0.095 s⁻¹ at 736 K, 1.67 s⁻¹ at 879 K,
   i.e. a tar lifetime of ~10 s down to ~0.6 s), so the tar pool never accumulates: the sampled
   tar peak is 0.12 g against 5.4 g of solid, and the net reaction integral is −336…−364 J,
   i.e. the chemistry **absorbs ~80 %** of the 441 J sensible deficit.  Model-3 trades +110
   kJ/kg (wood→tar) against −210 kJ/kg (intermediate→char/gas) for a nearly balanced integral
   and a 317–333 J exotherm pool.  A scheme whose measurable exotherm budget is ~5 J cannot
   overshoot the furnace temperature — that is the mechanism behind its −0.16/−1.37 K hot spots
   above, and it is Park's own reading of his Table 3 (`pyrolysis_kinetics_schemes.md` §4).
2. **The model-3 Semenov margin is not a cross-temperature selection rule — and since the whole
   margin 口径 is withdrawn, so P5 cannot be evaluated as posed.**  The pre-registration above used the
   instrument's `peak Q_rxn/G` ratio; that conductance is **reverse-solved from a flux that contains the
   reaction heat itself**, so the ratio is circular (`stale_conclusion_audit.md` §1).  The six
   values quoted in the pre-registration (0.16 / 0.65 / 0.85 / 0.71 / 0.54 / 0.37×) are therefore
   **historical, not physical**.  Recomputing with a reaction-free conductance
   `G_ht = (Q_exch + Q_rad)/ΔT` ( 22:51, all twelve legs) does **not** rescue the test: the six
   model-3 levels read **nan / 19.45× / 1.54× / 1.11× / 0.67× / 0.44×** — two undefined by the guard, one
   inflated by near-cancellation — and the reading moves with the frame (the 736 K leg reads 1.75× at
   t=300 s and 1.54× at t=350 s).  ⇒ **P5 is withdrawn rather than falsified**: the instrument no longer
   issues a criticality verdict, and no margin number from this campaign may be quoted.
   What survives is the field-measured comparison, which needs no conductance:

   | T [K] | 633 | 688 | 736 | 783 | 831 | 879 |
   |---|---|---|---|---|---|---|
   | experiment overshoot [K] | +4.0 | +34.0 | **+58.6** | +25.3 | −5.9 | −16.0 |
   | model particle-mean peak − wall [K] | +3.08 | +3.25 | −0.25 | −0.64 | −0.53 | −1.00 |

   The model's own particle-mean overshoot **flips sign** with temperature (positive at the two coldest
   levels, negative from 736 K up), i.e. the model overshoots least exactly where the experiment
   overshoots most — a direct observable, independent of any conductance 口径.

### 4.3 Excursion shape — park5 never develops an overheat peak at all

A positive `peak − wall` does not by itself mean the particle overheated and then relaxed: a
monotonically rising curve that has not yet reached the bath reports the same sign at its window
end.  `scripts/experiments/park5_overheat_shape.py` separates the two by measuring how far the
centre **comes back down** after its maximum, `fallback = max(TS) − TS(t_end)`, together with
how long the centre actually sits above the bath:

| scheme | T [K] | $\Delta T_{max}$ [K] | $t_{max}$ [s] | fallback [K] | first crossing [s] | above bath [%] | shape |
|---|---|---|---|---|---|---|---|
| park5 | 633 | +0.024 | 1500 (window end) | **0.000** | 1480 | 1.7 | monotone approach |
| park5 | 688 | +0.351 | 1185 | **0.000** | 890 | 26.1 | monotone approach |
| park5 | 736 | +0.281 | 800 (window end) | **0.000** | 745 | 7.5 | monotone approach |
| park5 | 783 | −1.019 | 600 | 0.000 | — | 0.0 | never above bath |
| park5 | 831 | −0.162 | 600 | 0.000 | — | 0.0 | never above bath |
| park5 | 879 | −1.367 | 500 | 0.000 | — | 0.0 | never above bath |
| m3 | 633 | +6.032 | 1090 | **2.317** | 850 | 43.5 | **rises, peaks, decays** |
| m3 | 688 | +8.031 | 590 | **7.571** | 525 | 56.4 | **rises, peaks, decays** |
| m3 | 736 | +0.443 | 800 (window end) | 0.000 | 655 | 18.6 | monotone approach |
| m3 | 783 | −0.355 | 600 | 0.000 | — | 0.0 | never above bath |
| m3 | 831 | +0.051 | 600 (window end) | 0.000 | 595 | 1.7 | monotone approach |
| m3 | 879 | −0.902 | 500 | 0.000 | — | 0.0 | never above bath |

Two readings:

1. **park5 has no excursion at any of the six levels.**  Every park5 leg has
   `fallback = 0.000 K` — the centre never comes back down after its maximum.  It does exceed
   the bath at 633/688/736 K, but only by ≤ 0.35 K and while still creeping upward, so the
   "peak" is the window end (or, at 688 K, a flat tail at 1185 s) rather than a thermal event.
   The cleanest contrast is 688 K: model-3 crosses the bath at 525 s, peaks at **+8.03 K** by
   590 s, and has given back **7.57 K** by the end; park5 crosses at 890 s and is still rising
   310 s later.
2. **model-3's overheat is a two-level phenomenon.**  Only 633 K and 688 K show a genuine
   rise–peak–decay; at 736 K and above even model-3 is monotone.  So "no overheat peak" is true
   of park5 at all six levels and of model-3 at four of six — and the two levels where model-3
   *does* overheat (+6.03 K, +8.03 K) are still 4–7× below the experiment (+25.3 K, +34.0 K).

**This corrects the P2 reading in §3 and §4.2.**  P2 was pre-registered as "park5's centre peak
comes later than model-3's", and its literal comparison is satisfied at 688 K (argmax 1185 s vs
590 s) — but the premise fails, because park5 has no peak to compare.  The difference is
**suppression, not delay**, so P2 is recorded as **not decidable as posed**, and the earlier
"P2 is CONFIRMED at 688 K" wording is withdrawn.  For the same reason the 633 K N6
"direction holds by censoring" claim goes too: park5's 633 K centre is still *below* the bath at
1480 s and ends at +0.024 K, i.e. it barely overheats at all.

### 4.4 Is the "centre hot spot" the right estimator? (raised 20:10)

Two hypotheses were put to the record: (i) the hot spot may not be on the axis, so the point
probe misses it; (ii) the axis face BC (zero-gradient) may flatten a small hot spot.  Both were
measured.

**(i) Off-axis hot spot — real at dx = 1 mm, and it is a discretisation artifact.**

*Probes.*  Each leg samples the equator at three radii plus the sphere top.  Along the equator
the profile is **monotone decreasing outward** at every level and in both schemes
(`scripts/experiments/ax_radial_hotspot_probe.py`); at 688 K model-3 reads
**+8.031 / +5.739 / +1.075 / +0.181 K** at r/R = 0.04 / 0.49 / 0.96 / top.  So on the equator the
axis *is* the hottest point.

*Fields.*  The probe grid is coarse, so the question was re-asked of the fields
(`scripts/experiments/ax_hotspot_location_check.py`, which converts `TS_S` with the config's
`Trange` and reports the maximum over fully-solid cells, `solid >= 0.54`).  At dx = 1 mm the
global maximum is **not on the axis at 10 of the 12 legs** — it sits in the upper shoulder at
(r ≈ 5.5, z = 161.5) mm:

| T [K] | park5 probe → full-cell max | m3 probe → full-cell max |
|---|---|---|
| 633 | +0.024 → **+0.283** @(6.5,160.5) | +6.029 → +6.029 @(0.5,150.5) |
| 688 | +0.351 → **+0.446** @(5.5,161.5) | +7.949 → +7.949 @(0.5,150.5) |
| 736 | +0.281 → **+0.470** @(5.5,161.5) | +0.384 → +0.483 @(5.5,161.5) |
| 783 | −1.019 → **+0.332** @(5.5,161.5) | −0.355 → +0.415 @(5.5,161.5) |
| 831 | −0.162 → **+0.505** @(5.5,161.5) | +0.051 → +0.531 @(5.5,161.5) |
| 879 | −1.367 → **+0.437** @(5.5,161.5) | −0.902 → +0.478 @(5.5,161.5) |

**Frame note.**  The probe column is the value *at the selected checkpoint frame* (nearest that
leg's centre-probe peak time), not the window maximum; this is why 736 K model-3 reads +0.384 here
against +0.443 in §4.2, whose window runs to 800 s while its last checkpoint is at 751 s.  The
comparison that matters — shoulder against axis, and park5 against model-3 — is taken at one
frame per leg, so it is like for like.

So the estimator *does* understate the dx = 1 mm maximum — but that shoulder value is almost
**identical in the two schemes** (+0.470 / +0.332 / +0.505 / +0.437 K for park5 against
+0.483 / +0.415 / +0.531 / +0.478 K for model-3 over 736–879 K) even though their exotherm pools
differ by ~70× (5 J against 330–405 J).  A reaction-driven hot spot cannot be scheme-independent.
The maximum over *all* particle-bearing cells is higher still (+0.66 … +0.91 K) and sits one cell
further out at r = 6.5 mm in a cell whose solid fraction is **0.239** — precisely the
"heavily cut cell (false hot spot risk)" class this config's own probe note refuses to use.

*Refinement settles it.*  At 736 K the dx = 1 mm parent puts the full-cell maximum at the
shoulder, +0.470 K at (5.5, 161.5) mm.  The dx = 0.5 mm leg (`refine_dx2`, same physics) puts it
back **on the axis: +3.046 K at (0.25, 149.8) mm** — halving dx moves the maximum to the axis and
grows it 6×.  The shoulder bump is therefore a cut-cell feature of the staircased sphere at
dx = 1 mm, and the physical hot spot is on the axis after all.
⇒ The centre probe is the right estimator; what is *not* mesh-converged at dx = 1 mm is its
absolute value (the separately recorded refine_dx2 result), not its location.

**(ii) The axis BC does not flatten anything.**  Two independent checks:

- **Code.**  At the axis face the TF/TS/species `zeroGradient` branch deliberately does **not**
  copy the neighbouring cell: it keeps the macro recovered from the transported distribution,
  with an explicit comment that the axis is a symmetry boundary rather than a fluid/solid
  interface and that overwriting there would erase a solid `TS` value
  (`src/LBM/LBM_ax/_step_sources.py:2288-2311`).  The smoothing mechanism the hypothesis assumes
  is not in the code path.
- **Field.**  The axis cell is a *fully solid* cell (`solid = 0.600`); its value equals the
  `TS_center_point.csv` reading to **0.0000 K**; and the radial profile has the correct flat top
  (model-3 at 688 K: **+7.95, +7.94 K** over the first 1 mm ⇒ $\partial T/\partial r \approx 0$ at
  $r=0$).  Model-3's largest excursion is *at* the axis (+7.95 K), so nothing is being damped
  there.  A symmetry BC also cannot hide a sub-cell hot spot — it preserves the cell average —
  and the axis cell has the **smallest** annular volume in the mesh, so it would amplify a local
  source rather than flatten it.

**Effect on the campaign's conclusions: none.**  Comparing like for like (full-cell maxima),
park5 is still colder than model-3 at **all six** levels, and at 736 K the true maximum anywhere
in the particle is +0.75 K (sliver cell) or +0.47 K (full cells) against the experiment's
+58.57 K — still ~78× too small, so the missing peak is not an estimator artifact either.

**Registered, not done.**  The sliver-cell excess is consistent with a heat-capacity effect (a
cell with a quarter of the solid fraction warming faster in the same environment), but proving it
needs a cut-cell energy-balance audit — whether the convective/radiative loss on a partially
covered cell is weighted by surface area consistently with its volume-weighted capacity.  Until
that audit exists this is recorded as a numerical feature of the dx = 1 mm surface layer, not as a
code defect.

## 5. Plates (same layout as the model-3 family)

| plate | command |
|---|---|
| `_viz_flow_attribution/sweep/tscan_family_temperature_park5.png` | `python scripts/experiments/plot_tscan_family.py --scheme park5` |
| `_viz_flow_attribution/sweep/tscan_family_conversion_park5.png` | same command |
| `_viz_flow_attribution/sweep/park5_vs_m3_scheme.png` | `python scripts/experiments/plot_park5_vs_m3.py` |

All three plates are **complete**: every plate now carries all six levels (the family plate
leaves out any level not complete in park5, the comparison plate any level not complete in
*both* schemes — at 6/6 nothing is left out, and the red `INTERIM` banner the instruments draw
while legs are missing is gone).  Final hashes, taken after the last leg landed:

| plate | SHA-256 |
|---|---|
| `tscan_family_temperature_park5.png` | `BD20A42D04A08DE3F0949E3FA87AD8F01C6B5BB78D399128B03826B44B1F9E69` |
| `tscan_family_conversion_park5.png` | `0582399AE3DFB4F44DCEB5E5B735D7A48F193466DD4C652756CFF98B992B70BC` |
| `park5_vs_m3_scheme.png` | `5C239EBBCB87EC0EC2301AFAAD8D85B4A73B07C90D6D5F11D5F318EA3B2D4C1B` |

The model-3 plates are **evidence** (cited by `ax_tscan_overlay.md` and its §13
table) and the `--scheme` flag was written so the default path stays byte-identical.  That was
re-checked twice — before the campaign and again at 19:36 after the final six-level
regeneration — and the two model-3 family plates have kept the same hashes throughout
(`tscan_family_temperature.png` `EB285662399F64C145322333E6B28F2201ABF164AA527BF0032B2EDB0BBE9D41`,
`tscan_family_conversion.png` `69FC401BBAFAA1103F2EA50D9895E235441F16E66A9F9F9574037DA879954B5A`,
both still mtime 16:51), so the park5 work did not touch the model-3 artifacts.

## 6. Commands

```powershell
# generate / verify the six configs (no writes with --check)
.venv/Scripts/python.exe scripts/experiments/build_park5_tscan.py --check
# serial scan (reentrant; --only N for a smoke test, --force to rerun a complete leg)
.venv/Scripts/python.exe scripts/experiments/run_park5_tscan.py
# pre-registration arithmetic + family single-variable check
.venv/Scripts/python.exe scripts/experiments/park5_scheme_compare.py
# scheme-matched energy ledger / Semenov margin (§4.2); the scheme flag is NOT optional
.venv/Scripts/python.exe scripts/experiments/ax_exotherm_criteria.py --leg ofcp_T879_park5 --t-bath 879 --scheme park5
.venv/Scripts/python.exe scripts/experiments/ax_exotherm_criteria.py --leg ofcp_T879_paperprop --t-bath 879
# one-shot evidence snapshot (§4): leg-state gate, hot-spot table (park5 vs model-3 on the SAME
# per-temperature experimental ruler), comparison table, scheme arithmetic, per-leg energy ledger
.venv/Scripts/python.exe scripts/experiments/park5_report_snapshot.py
# excursion shape (§4.3): does the centre rise-peak-decay, or just creep to the bath?
.venv/Scripts/python.exe scripts/experiments/park5_overheat_shape.py
# estimator check (§4.4): radial probes, then the true field maximum over full solid cells
.venv/Scripts/python.exe scripts/experiments/ax_radial_hotspot_probe.py
.venv/Scripts/python.exe scripts/experiments/ax_hotspot_location_check.py
```

Logs: `_tmp/park5_logs/ax_ofcp_T{T}_park5.log` (the runner is the log owner; `_tmp/` writes
were denied by the file sandbox earlier in this session and are allowed under the current
`danger-full-access` policy).

## 7. Registered, not done

- Centre-hot-spot table: **the comparison plate now carries it** — `plot_park5_vs_m3.py`
  prints a `dTS` group with all four sources on one row per level (`dTS exp / m3 / p5`) plus
  each source's peak time, and the experimental column is read from the recorded series
  (not typed in) so a re-digitised reference moves it.  The experimental hot spots it prints
  are `633 +4.00 K @940.0 s`, `688 +34.00 K @720.0 s`, `736 +58.57 K @433.7 s`,
  `783 +25.26 K @368.1 s`, `831 −5.93 K @327.1 s`, `879 −16.00 K @335.0 s` — all six agree
  with the family plate's terminal panel, and the 736 K pair agrees with
  `docs/comsol/pyrolysis_wood_experimental_data_T_center.txt`.  The standalone per-leg run is
  now part of the snapshot (`ax_centre_hotspot_table.py --legs ofcp_T{X}_park5
  ofcp_T{X}_paperprop`, each leg read on its own window at its own `--t-end`), so **all six
  levels carry both views** — and they agree, which is the cross-check that makes the plate row
  quotable on its own.
- **Semenov / energy-account for all six legs** — done for every level (§4.2);
  `ax_exotherm_criteria.py` gained a `--scheme {m3,park5}` switch for it (its reaction table,
  exothermic pool, pool Ea and pool direction are all scheme-dependent; the m3 default was
  re-run on the canonical 736 K leg and reproduces the recorded numbers exactly: 374.8 J pool,
  frame t=300 s, 21.5 vs 25.4 K = 0.85×, ∫Q_rxn +3.2 J, C_model/C_true 3.47×).
  ⚠ ** 22:51：该比值列（以及判据台的临界结论）已整列撤回**——`G` 由**含反应热**的
  净值反解 ⇒ 比值自身循环；改用 `G_ht = (Q_exch+Q_rad)/ΔT` 重算 12 条腿后仍不可用
  （nan / 19.45× / 1.54× / 1.11× / 0.67× / 0.44×，换帧即换数），判据台**不再输出临界/点火结论**。
  本项的能量账三列（`∫Q_rxn` / exotherm pool / `C_model`/`C_true`）是直接测的量，不受影响。
  ⚠ **The park5 exothermic-pool figure is a lower bound, not a budget**: park5's tar is
  consumed within ~0.6–10 s, so the sampled tar *peak* (0.12 g) understates the tar *formed*
  (the net integral implies ≈0.4 g).  The `∫Q_rxn` column does not depend on that bound.
- The model-3 family's own Semenov margin **was** measured at all six levels
  (0.16× / 0.65× / 0.85× / 0.71× / 0.54× / 0.37× at 633/688/736/783/831/879 K) and was read as
  falsifying P5 — **but the whole 口径 was withdrawn on 22:51** (`G` is reverse-solved
  from a flux containing the reaction heat; recomputation with `G_ht` leaves no usable margin), so
  the correct status is **P5 unassessable, not falsified**.  §4.2 keeps the six-level row marked as a
  historical reading, and the surviving finding is the field-measured particle-mean sign flip
  (positive at 633/688 K, negative from 736 K up).
- The accepted-limitation wording **now carries the scheme sentence**:
  `ax_exotherm_peak_accepted.md` §1 and §3 item 9 record that the five-reaction swap
  is colder at all six levels with a 1–2 % exotherm pool, so the 58 K gap is not a property of
  model-3's kinetics.  That is the one place this campaign changed a conclusion outside its own
  report.
- **Registered, genuinely not done — the 633 K peak is unmeasurable, and it is not a delayed peak.**  park5's 633 K centre is
  still rising when the 1500 s window closes (hot spot +0.024 K at t = 1500 s; particle-mean
  peak at 1501 s), so its peak *time* and *height* are unknown.  A 633 K park5 leg with
  `endTime` ≳ 2500 s would settle both, and it is the only level where P2's height test is
  missing.  Do **not** read that as a censored delay: §4.3 measures fallback = 0.000 K at
  all six levels, so park5 has no interior peak at 633 K either — this is **suppression,
  not a late peak**, and a longer window would only confirm the monotone approach.  P2
  therefore stays withdrawn at every level (a height test on a non-peak compares a
  thermal event against a non-event).
- Also unchanged: the park5 exothermic-pool figure is a **lower bound** taken from the sampled
  tar peak, not a formed-tar budget (the `∫Q_rxn` column does not depend on it); and the
  736 K model-3 canonical numbers remain the regression anchor for `--scheme`.
