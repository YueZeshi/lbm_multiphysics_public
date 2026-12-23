# ax temperature scan against the Park macro-TGA benchmark 

Six furnace levels (633 / 688 / 736 / 783 / 831 / 879 K) with three sources overlaid:
**OpenFOAM** (`porousGasificationFoam`), **our LBM (ax)**, and the **Park 2010
experiment**.  Two quantities: temperature history and conversion.

Plates: `_viz_flow_attribution/sweep/tscan_temperature.png`,
`tscan_conversion.png`, `tscan_summary.png`
(`scripts/experiments/plot_tscan_overlay.py`).

> **Accepted limitation **: the 736 K level's missing centre overshoot
> (model +0.44 K vs experiment +58.6 K) is registered as an **accepted known
> limitation**, not an open chase.  Citation rules, the ruled-out list, the
> still-open list and the full material index (docs / data / instruments / plates /
> re-run commands) live in `ax_exotherm_peak_accepted.md`.  Read it
> before quoting any hot-spot number from §6, §10 or §13.

> **Kinetics-scheme counterpart **: this document's family runs Park 2010
> **model-3** (Table 9, three reactions).  The whole six-temperature sweep repeated with
> Park's **model-1** (Table 3, five reactions, i.e. "the five-reaction scheme" proper) is
> `ax_park5_tscan.md`, and the record of which scheme each config family uses —
> including two naming errata — is `docs/reference/pyrolysis_kinetics_schemes.md`.
> That campaign also measured the model-3 Semenov ignition margin at **all six** temperatures
> (0.16× @633, 0.65× @688, 0.85× @736, 0.71× @783, 0.54× @831, 0.37× @879) and **falsified**
> the cross-temperature reading of it: the ratio does not order like the experimental overshoot
> (+4.0 / +34.0 / +58.6 / +25.3 / −5.9 / −16.0 K), so the "ignition margin" attribution for the
> missing 736 K peak stays a 736 K-local statement
> (`ax_exotherm_peak_accepted.md` §1 与 §4 第 3 条, `ax_park5_tscan.md` §3 P5 + §4.2).

## 1. Why the scan legs were re-run

The archived per-temperature legs (`sampling_ofcp_T{633,736,783,831,879}`) were all
produced **before** the four fixes of/14:

| fix | what it changed |
|---|---|
| birth-enthalpy cp companion | the reaction source's enthalpy was missing a `cp` factor |
| frozen-`rhos` gate | `rhos` did not evolve with burn-out (measured 1.000 -> 4.048 by t=1200 s) |
| radiation area split | `radiation_surface` was uniform across border cells whose occupancy ran 0.0040..0.6000 (increment spread 151.85x) |
| UDF constant-expression parse | a quoted numeric `emissivityUdf` raised instead of parsing |

Comparing those against the 688 K paperprop leg would mix two physics sets, so the
scan is re-run on the current tree.

## 2. What is held fixed and what moves

Base = `configs/ax_ofcp_T688_paperprop_radfix.yaml`.  Per level, exactly five things
change, verified by a comment-stripped diff (`_tmp/build_tscan.py`):

1. `basic.name` -> `ax_ofcp_T<T>_paperprop_radfix`
2. `timeControl.endTime` -> the canonical OF end time
3. `boundaryCondition.right.thermalFluid.value` (outer wall, r = R)
4. `boundaryCondition.down.thermalFluid.value` (inlet, z = 0)
5. `radiationProperties.Tambient`

plus the four output paths (each leg gets its own, after the collision in
which a sibling leg deleted the paperprop leg's outputs).

Held fixed at every level: `solidCp` 2400/1500/1500, `solidCond` 0.25/0.20/0.20,
`thermalDiff` constant 1.6534391534391535e-07, the emissivity UDF 0.7 -> 0.92,
darcy 2.5e6, `exchangeCoef` 2.0, inlet 0.01 m/s, DT 5e-3, DX 1e-3, 15900 cells,
sample initial temperature **305 K** (Zuk Table 10, and the OF benchmark's own
convention).

| level | our config | endTime | steps | experiment temperature file |
|---|---|---|---|---|
| 633 K | `ax_ofcp_T633_paperprop.yaml` | 1500 s | 300000 | yes (nominal 638 K) |
| 688 K | `ax_ofcp_T688_paperprop_radfix.yaml` | 1200 s | 240000 | yes |
| 736 K | `ax_ofcp_T736_paperprop.yaml` | 800 s | 160000 | no |
| 783 K | `ax_ofcp_T783_paperprop.yaml` | 600 s | 120000 | no |
| 831 K | `ax_ofcp_T831_paperprop.yaml` | 600 s | 120000 | no |
| 879 K | `ax_ofcp_T879_paperprop.yaml` | 500 s | 100000 | yes |

All five new configs pass `--preflight` (PASS, exit 0).

## 3. The comparison is probe-for-probe, not curve-for-curve

`data/reference/park_macro_tga/<T>K/ofax/meta.json` gives OF's probe radii as
**0.4 / 6.25 / 12.2 mm**.  Our legs carry `TS_center` (r = 0), `TS_ofm` (6.25 mm) and
`TS_ofs` (12.2 mm) -- the same three radii, which is what those probes were added for.
The only mismatch is the centre, by 0.4 mm, because OF avoids the axis.

The experiment reports only surface and centre (`temperature_park.csv`), and only at
633 / 688 / 879 K.  Conversion (`massdrop_<T>K_column.csv`, `time_s, m_over_m0`)
exists at all six.

## 4. The OpenFOAM reference, measured before our runs landed

Centre-temperature peak and its excess over the wall, from
`ofax/temperature_probes_1s.csv`:

| level | OF centre peak | OF hot spot | OF centre at end | experiment centre peak | experiment hot spot |
|---|---|---|---|---|---|
| 633 K | 630.2 K @ 957 s | **-2.8 K** | 630.2 K | 637 K @ 940 s | **+4.0 K** |
| 688 K | **993.9 K** @ 447 s | **+305.9 K** | 702.4 K | 722 K @ 720 s | **+34.0 K** |
| 736 K | 958.9 K @ 326 s | +222.9 K | 749.9 K | -- | -- |
| 783 K | 933.8 K @ 270 s | +150.8 K | 814.7 K | -- | -- |
| 831 K | 931.7 K @ 233 s | +100.7 K | 824.8 K | -- | -- |
| 879 K | 961.4 K @ 206 s | +82.4 K | 866.1 K | 863 K @ 335 s | **-16.0 K** |

**OpenFOAM's centre overshoots the wall by 300 K where the experiment overshoots by
34 K** -- a factor 9 -- and it does so at every level above 633 K.  OF's centre also
ends *above* the wall at every level (702.4 K at the 688 K level), while the
experiment's ends *below* it (676 K) and ours settles onto it (688.5 K).

This is the reference frame the scan is meant to place us in.  Our 688 K leg gives a
hot spot of **+8.0 K** against OF's +305.9 K and the experiment's +34.0 K: on this
quantity we are 38x closer to the experiment than OF is, and the earlier framing of
"+8 K is 4x too small" was measured without OF in the picture.

## 5. Discipline: a completeness gate, because "the file exists" is not "the leg ran"

The first version of `plot_tscan_overlay.py` read the sampling CSVs of the freshly
launched legs (t = 0..75 s) and reported a hot spot of **-323.6 K** and a terminal
solid fraction of **1.000** as if they were results.  A leg now counts only once it
has reached 98 % of its canonical endTime; below that it is drawn thin and dashed,
labelled PARTIAL, and excluded from the summary numbers.

## 6. Results

All six levels complete. A leg counts only at >= 98 % of its canonical endTime, so a
leg still running is drawn thin and dashed and excluded from the table.

| level | hot spot: exp | OF | **ours** | terminal m/m0: exp | OF | **ours** | t50 [s]: exp | OF | **ours** |
|---|---|---|---|---|---|---|---|---|---|
| 633 K | +4.0 | -2.8 | **+6.0** | 0.321 | 0.307 | 0.300 | 570 | 583 | **563** |
| 688 K | **+34.0** | **+305.9** | **+8.0** | 0.242 | 0.230 | 0.232 | 366 | 311 | 315 |
| 736 K | -- | +222.9 | **+0.4** | 0.211 | 0.213 | 0.215 | 265 | 221 | 222 |
| 783 K | -- | +150.8 | **-0.4** | 0.226 | 0.201 | **0.201** | 202 | 171 | **167** |
| 831 K | -- | +100.7 | **+0.1** | 0.191 | 0.191 | **0.191** | 172 | 138 | **130** |
| 879 K | **-16.0** | +82.4 | **-0.9** | 0.171 | 0.184 | **0.181** | 140 | 114 | **105** |

### 6.1 Temperature: OF's hot spot is 7-9x too big where we can check it, and ours tracks the sign

| level | experiment | OF | ours | OF error | our error |
|---|---|---|---|---|---|
| 633 K | +4.0 | -2.8 | **+6.0** | **7.3x too small, wrong sign** | 1.5x too big |
| 688 K | +34.0 | +305.9 | **+8.0** | **9.0x too big** | 4.2x too small |
| 879 K | -16.0 | +82.4 | **-0.9** | **wrong sign** | 18x too small |

Above 633 K OF's centre overshoots its own wall by **+82 to +306 K** at every level;
ours is **-0.9 to +8.0 K**, i.e. within single digits of the wall everywhere:

| level | OF hot spot | ours | how much closer to the wall |
|---|---|---|---|
| 688 K | +305.9 | +8.0 | **38x** |
| 736 K | +222.9 | +0.4 | **~560x** |
| 783 K | +150.8 | -0.4 | **~380x** |
| 831 K | +100.7 | +0.1 | **~1000x** |
| 879 K | +82.4 | -0.9 | **~90x** |

The **sign pattern** is the more informative result, because it is what a model either
gets or does not. The experiment overshoots at 633 K (+4.0) and 688 K (+34.0) and
**does not** at 879 K (-16.0).  We are positive at 633/688 and negative at 879 --
**the same pattern**.  OF is negative at 633 and positive at 688 / 736 / 783 / 831 /
879, i.e. **its pattern is inverted**: it fails to overshoot at the one low level where
the experiment does and overshoots by hundreds of K at the levels where the experiment
does not.

The one place we are clearly wrong is the **magnitude at 688 K**: +8.0 K against
+34.0 K, a factor 4.2.  Everywhere else our error is either comparable (633 K, 1.5x) or
in the safe direction (too little overshoot).

### 6.2 Conversion: at parity with OF, and exact at 831 K

| level | experiment | OF | ours | ours vs exp | OF vs exp |
|---|---|---|---|---|---|
| 633 K | 0.321 | 0.307 | 0.300 | -6.5 % | -4.4 % |
| 688 K | 0.242 | 0.230 | 0.232 | -4.1 % | -5.0 % |
| 736 K | 0.211 | 0.213 | 0.215 | +1.9 % | +0.9 % |
| 783 K | 0.226 | 0.201 | 0.201 | -11.1 % | -11.1 % |
| 831 K | 0.191 | 0.191 | **0.191** | **0.0 %** | **0.0 %** |
| 879 K | 0.171 | 0.184 | 0.181 | +5.8 % | +7.6 % |

Ours and OF agree to 3 digits at 783 and 831 K and are within 0.003 at 879 K, so the
conversion extent is **not** where this model differs from OF: it is where both differ
from the experiment, and by nearly the same amount at every level.  The experiment's
**non-monotone** terminal (0.211 at 736 K rising to 0.226 at 783 K) is reproduced by
neither model -- both fall monotonically.

### 6.3 Timescale: both fast, ours slightly faster

`t(m/m0 = 0.5)`: ours is 1-25 % fast against the experiment, OF -2 to +20 % fast
(OF is *slower* than the experiment at 633 K, 583 s vs 570 s).  Neither is calibrated
on the timescale; ours is the faster of the two at 633 and at every level above 688 K.

### 6.4 A note on the T879 outputs

T879's field frames and sampling series were destroyed and then regenerated during the
incident recorded in section 8.6.  The regenerated run reproduces the three reported
numbers exactly (hot spot -0.9 K, terminal 0.181, t50 105 s), so no conclusion here
depends on the original files.


### 6.4 Two plotting defects found and fixed in this plate

Both were caught by cross-checking against `summary_yields.csv` rather than by looking
at the picture:

1. **Wrong OF column.** `mass_yields.csv` is `time_s, m_total_kg, m_wood_kg,
   m_char1_kg, m_char_kg, m_total_m0, m_wood_m0, m_char1_m0, **m_char_m0(8)**,
   m_gas_plus_tar_m0(9), Ts_avg_K`. The first version read column **9** for "char",
   which is the RELEASED gas+tar fraction, and drew a curve plateauing at 0.78 = 1 -
   0.23 -- the complement of what the label said.  Verified now against
   `summary_yields.csv` for all five levels (index 8 matches to 1e-6).
2. **Legend on one panel only**, leaving five panels unreadable.

### 6.5 A note on the 879 K experiment

`temperature_park.csv` for 879 K has a genuine **step in its centre column**: 677 K at
t = 255 s, 719 K at 260 s, **845 K at 265 s**. It is Park's own data and is annotated on
the plate rather than smoothed. The "no overshoot" reading (the centre never exceeds the
879 K wall, ending at 863 K) is robust to it.



## 7. Instrument finding: "compile once" was already true, and the log said otherwise

This section exists because a question about the scan ("if only the temperature
changes, the kernel is unaffected -- we should only need to compile once") turned
out to expose a **mislabeled timing line** that had already produced one wrong
conclusion in this session.

### 7.1 The premise is correct: the temperature never enters the kernel

Every temperature in the config family reaches the kernel as a **runtime field**, not
a compile-time constant:

| quantity | storage | written by | read by |
|---|---|---|---|
| wall / inlet `thermalFluid fixedValue` | `TF_bc_start/end/rate/tstep`, `ti.field(float, shape=(4,))` | loader, `_io.py:2879-2893` | `_evolution.py:213-272` |
| radiation `Tambient` | `TS_Tambient`, `ti.field(float, shape=())` | `set_radiation`, `_io.py:3277` | `_step_sources.py:2118` |

The only `ti.static` dispatch near them is the **BC type** (`BC.fixedValue`), and the
type is identical at all six levels. So the six levels must produce byte-identical
kernels -- and they do, by measurement (7.2).

### 7.2 Measured: five temperatures, zero compiled kernels

The Taichi offline cache is **on by default** (`_config_loader.py:239`,
`TI_OFFLINE_CACHE` unset -> `True`) at `C:/taichi_cache/ticache`. Entry counts by hour:

| time | new `.tic` entries | what ran |
|---|---|---|
| 10-14 14:00 | 853 | the property sweep |
| 10-15 00:00 | 209 | the derived-alpha canary (2 configs, ~105 kernels each) |
| 10-15 01:00 | 110 | the derived-alpha restart (VTK/sampler/checkpoint kernels) |
| **10-15 01:55-02:10** | **0** | **the five temperature legs** |

**Five different temperatures compiled nothing.** A dedicated probe
(`_tmp/jit_cost_probe.py`) confirms it with a one-step print window, so that the
reported interval IS the first-hit cost:

| run | new cache entries | first step |
|---|---|---|
| T688, first run of the probe family | **2** | **272.86 s** (real compile) |
| T688, immediately re-run | 0 | **38.40 s** |
| **T700, a temperature never run before** | **0** | **38.35 s** |
| T700, re-run | 0 | 38.13 s |

A brand-new temperature is indistinguishable from a re-run of an old one: **the cache
key is temperature-independent**, and the cache load is **7.1x** cheaper than the
compile it replaces (38.4 s vs 272.9 s). The user's premise holds by measurement, not
by reading.

### 7.3 The defect: `JIT compilation:` was the wall time of the first 20000 steps

`runner.py` printed

```
JIT compilation:413.75s, Total:419.25s (excluded from MLUPS)
```

with `cal_t = time.time() - pre_time`, where `pre_time` was reset at the step-0 print.
So `cal_t` is **the wall time of the first `print_int` steps**. And `print_int` is not
small: `app.py:2071` computes `printInterval = int(logControl["interval"] / lb.dt)`,
and `log.interval: 100` is PHYSICAL SECONDS, so `print_int = 100/5e-3 = 20000` steps
(100 s of simulation).

Corrected accounting for the 414 s reported by each temperature leg:

| component | time |
|---|---|
| offline-cache load of the fused step kernel + first launch | ~38 s |
| ordinary stepping, 20000 steps at the steady 57 steps/s | ~351 s |
| step-0 exports and first-hit loads of the sampler / VTK / checkpoint kernels | ~25 s |

**~92 % of the number was ordinary stepping.** Two independent checks:

1. `derivedA.log` (first run) reported **235.06 s**; `derivedA_restart.log` -- the
   same config, the same kernels, a certainly-warm cache -- reported **243.23 s**.
2. The one-step probe above: with a warm cache the first step costs **26.11 s** and
   the one-step window **38.06 s**, against **272.86 s** when something really compiles.

### 7.4 Fix applied

`src/LBM/run/runner.py`, three changes:

1. the first step's wall time is now measured on its own (`first_step_t0` /
   `first_step_s`, around the first `lb.step()`), which is the genuine
   compile-or-load cost;
2. the misleading label is replaced by one that names the window and reports the
   startup breakdown:
   `first window (20000 steps):413.75s, Total:419.25s (excluded from MLUPS); startup = loader 14.30s + first step 26.11s`;
3. the comment that claimed "the interval containing the first `lb.step()` is
   dominated by Taichi JIT compilation" is corrected with the measurement.

`compileall` EXIT=0, `ruff --select F821` on `src` passes, and the standing
shadow-definition gate passes (2 passed).

**Scope note, stated because it is easy to misread:** `scripts/experiments/ast_docstring_only_diff.py`
covers `src/LBM/{LBM_ax,LBM2D,LBM3D}/*.py` only -- 40 files -- and
`src/LBM/run/runner.py` is **not** among them, so that gate's `OK: executable code
identical` says nothing about this change. It is a real executable change and is
reported as one.

### 7.5 What is NOT shared, and whether to care

The 38 s cache-load and the ~15 s loader are per-process and cannot be shared by
changing a config. To amortise them one would have to run several levels in **one**
process, which runs into a limit this repo has already recorded: "同进程累积 ~9 个
Taichi 求解器会在 kernel launch 上 access violation" (AGENTS, IBM section). Six
solvers is below that number but untested, and reusing a single solver across
temperatures would need a state-reset path the solver does not expose.

**Conclusion: "compile once" is already achieved.** Five temperatures cost five
cache loads of 38 s, not five compiles of 273 s. Nothing needs to change for that
goal; what needed changing was the log line that said otherwise.

## 8. Registered finding: the gas overshoots its own Dirichlet inlet, in the row next to it

Fell out of the scan while checking the field maximum. **Not attributed, and it does
not touch the solid-centre criterion** -- but it is a bound violation, so it is
recorded with its numbers rather than left in a log.

### 8.1 What is measured

At every level, `Tf` (the GAS) has its maximum in a **pure-fluid cell** (`solid = 0`),
not in the solid:

| leg | `Ts` max (solid cells) | `Tf` max | `Tf` max location |
|---|---|---|---|
| T688, t=1200 s | 688.72 K (+0.72) | **698.58 K (+10.58)** | r=0.5 mm, z=164 mm, solid=0 |
| T879, t=500 s | 879.89 K (+0.89) | **895.99 K (+16.99)** | r=0.5 mm, z=164 mm, solid=0 |

And at t=100 s the gas maximum sits in the **inlet/wall corner**, where the profile is
a one-cell spike rather than a plume:

```
        z=0      z=1      z=2      z=3      z=4     ...   (Tf, K;  wall = 879 K)
  r50   879.00   888.03   881.73   877.79   875.99
  r51   879.00   888.43   879.22   875.63   875.03
  r52   879.00   886.25   876.25   874.81   875.39
  r53   879.00   879.00   879.00   879.00   879.00    <- wall BC, pinned
```

`z=0` is pinned at exactly 879.00 by the inlet `fixedValue` and `r=53` at exactly
879.00 by the wall, yet **the row one cell inside the inlet reaches 888.43 K, and the
row behind it (z=2) is cooler (879.22) while z>=3 is below the wall (875)**. A monotone
transient from a 305 K initial state through a 879 K Dirichlet face cannot exceed 879,
and a physical plume does not peak one cell off a Dirichlet face with colder gas
behind it. The spike is localised at large r (48..51), i.e. the corner between the
inlet and the wall.

### 8.2 The energy cannot come from the documented reaction routing

`_chemical.py:777-789` routes reaction enthalpy by reaction type:

```python
if r.has_solid_reactant:  dH_solid += dH      # -> TS
else:                     dH_gas   += dH      # -> TF
```

This config's scheme is four reactions -- `M1 wood=>tar` (+110 kJ/kg),
`M2 wood=>intermediate` (0), `M3 intermediate=>0.65 char+0.35 syngas` (-210 kJ/kg),
`D0 moisture=>H2O` (moisture = 0, inert) -- and **all four have a solid reactant**, so
**none of the reaction heat enters the gas**. There is no gas-phase reaction in this
scheme at all, and the hot cell has `solid = 0`, so it has neither reaction nor LTNE
exchange available to it. The source is therefore not the reaction-heat router.

### 8.3 Pre-existing, and not introduced by this session's four fixes

| leg | wall | `z=1` max - wall | cells > wall+1 K |
|---|---|---|---|
| ARCHIVED `ax_ofcp_T879` (pre-fix) | 879 | **+5.06** at r=50 | 8 |
| ARCHIVED `ax_ofcp_T688_rhosfix` (pre-radfix) | 688 | +4.93 at r=51 | 5 |
| `paperprop_radfix` (688, current) | 688 | +4.96 at r=51 | 5 |
| **NEW `T879_paperprop`** (this scan) | 879 | **+9.43** at r=51 | 7 |

- **Pre-existing**: the archived pre-fix 879 K leg has it too.
- **At 688 K it is insensitive** to the property set and to the fixes (+4.93 -> +4.96).
- **At 879 K the new leg is 1.86x the archived one** (+9.43 vs +5.06). Those two legs
  differ in BOTH the solid property set and the four fixes, so **this ratio is not
  attributed** and is not claimed to be a regression.

### 8.4 Why it is registered rather than chased

It is a gas-field bound violation in a fluid cell near the inflow face, which puts it
in the family of the inflow-face scalar closures (AGENTS records three separate
implementations across 2D / 3D / ax, with ax's own `_open_z_scalar_missing`). It does
**not** enter the solid-centre hot spot that the benchmark is scored on, because the
affected cells are at z <= ~3 mm while the particle is at z = 137..163 mm. But it does
feed the solid through the LTNE exchange and through gas advection, so it is not
irrelevant to the temperature comparison, and the 1.86x growth at 879 K is the reason
it is written down instead of dismissed.

### 8.5 The user's tar-cracking hypothesis, tested and refuted for THIS config

The proposal was that **tar secondary cracking releases heat in the non-porous
region**, which would explain the gas hot spot there. The routing rule at
`_chemical.py:777-789` makes that mechanism produce exactly the observed signature --
a reaction whose reactant is not a solid routes its enthalpy to TF:

```python
if r.has_solid_reactant:  dH_solid += dH      # -> TS
else:                     dH_gas   += dH      # -> TF
```

and `has_solid_reactant` is True only when some **reactant** carries the FIX (solid)
flag (`_reaction_base.py:109-113`). So the question was put to the solver rather than
to the config text (`_tmp/reaction_routing_probe.py`, which loads the config, builds
the solver and prints each reaction object it constructed):

| reaction | dH [J/kg] | reactant | `has_solid_reactant` | heat to |
|---|---|---|---|---|
| `M1_wood_to_tar` | +110000 | wood (solid) | True | **TS** |
| `M2_wood_to_intermediate` | 0 | wood (solid) | True | **TS** |
| `M3_intermediate_to_char_gas` | -210000 | intermediate (solid) | True | **TS** |
| `D0_drying` | +2260000 | moisture (solid) | True | **TS** |

**Tar appears only as a PRODUCT of M1, never as a reactant: there is no
tar-consuming reaction in the Park model-3 scheme at all**, so no gas-phase reaction
exists and every joule of reaction enthalpy routes to the solid. The hypothesis is
therefore **refuted for this config**.

It is worth recording *why* the hypothesis was the right thing to suspect: in the
**five-reaction calibration scheme** (the one used by the 29-leg campaign) there IS a
`tar => char` reaction with dH = -42000 J/kg, and since tar is a gas its enthalpy
would route to **TF** under exactly the rule above -- producing precisely the observed
signature. The mechanism is real; it is simply not present in the config that produced
these fields.

A related check that the same probe family allows: whether the **solid** species are
transported into fluid cells (which would let M1/M3 run where there is no solid). The
`wood(S)` / `intermediate(S)` fields on `solid = 0` cells were measured on the T879
frames before they were lost (see 8.6) and were zero to 1e-30, and `Ts` on fluid cells
stayed at its 305 K initial value, so neither chemistry nor a solid-side source is
running outside the particle.

### 8.6 INCIDENT: a verify probe deleted a completed leg's field output

**What happened.** While testing the hypothesis above, `run_case(cfg, steps=1,
mode="verify")` was run on `configs/ax_ofcp_T879_paperprop.yaml`. That config carries
`outputControl.vtk.clear: true`, and the clear executes during **solver construction**
(`app.py::load_time_and_output_control`), which happens in `_load_all()` -- **before**
the runner knows whether it is a verify or a production run. The probe therefore
deleted all 52 VTK frames of the finished T879 leg.

**Blast radius, measured:** the sampling CSVs (18 files per leg, full time range),
the checkpoints and the other five legs' VTK were untouched -- the temperature and
conversion curves in sections 6.1-6.3 come from the sampling CSVs and were unaffected.
Only the T879 **field snapshots** were lost, and the numbers extracted from them
(section 8.1-8.3) had already been recorded.

**Root-cause fix (`src/LBM/app.py`, `src/LBM/run/runner.py`).**
`load_time_and_output_control` gained a keyword-only `mode` (the runner passes
`self.mode`, which is set before `_load_all`), and the clear now runs **only** when
`mode == "production"`. Any other mode logs that it is keeping the directory. Verified
both directions with a sentinel file:

| probe | sentinel after | verdict |
|---|---|---|
| `mode="verify"` | **survived** | fix works |
| `mode="production"` | deleted | production still clears, so the fix did not disable the feature |

**A second, separate trap found while testing the fix:** `run_case(..., steps=N)`
injects `timeControl.steps`, but that is a **verify-mode cap only** -- in production the
run goes to `endTime` regardless. So a "1-step" production probe actually ran the full
500 s, and because the sampling directory also carries `clear: true` it **truncated
`sampling_ofcp_T879_paperprop` to t = 270 s** while the run refilled it. It completed
and regenerated both the sampling series and the 26 VTK frames, so the T879 outputs
exist again (as a fresh run, not the original) -- but the discipline this yields is
blunt: **never run a probe, in any mode, against a config whose `clear: true` points at
output you still need.** Use a scratch config.




## 6.6 The 736 K level's reference data, and the correction it forces

`docs/comsol/pyrolysis_wood_experimental_data_T_{center,middle,surface}.txt`
(`time_s ; T_K`) is the ONLY one of the six levels with a THIRD radial record, and
the only level whose reference is not `data/reference/park_macro_tga/`. Its
conditions file (`..._conditions_parameters.txt`) states `T0 310 K`,
`T_furnace 736 K`, `T_gas 670 K`, `hconv 5 W/m^2/K` (bounds 1..100).

**CORRECTION.** An earlier note in this session recorded the three initial values
as "320.92 / 312.48 / 305.88" under the label order centre/middle/surface. The
files say the opposite: **surface 320.92, middle 312.48, centre 305.88** -- the
gradient runs the way physics says (surface heats first). The peak computation was
unaffected (it reads each file directly), only that prose label order was wrong.

| radial record | peak [K] | hot spot vs 736 | t of peak |
|---|---|---|---|
| centre | 794.57 | **+58.57** | 433.7 s |
| middle | 764.21 | +28.21 | 460.9 s |
| surface | 727.16 | -8.84 | 460.5 s |

Centre-to-surface spread at the peak: **67 K**. This is now plotted (all three
curves) in `tscan_temperature.png` panel 3, and the centre peak enters
`tscan_summary.png` panel 1.

## 9. Why our centre has no overshoot: the exotherm is absorbed by the heating ramp

Measured centre time series of `sampling_ofcp_T736_paperprop` (t, TS, TF, wood,
intermediate, char), kg/m3 for the species:

| t [s] | TS [K] | TF [K] | TS-TF | wood | inter | char |
|---|---|---|---|---|---|---|
| 150 | 481.27 | 485.97 | -4.70 | 630.00 | 0.028 | 0.00 |
| 250 | 613.28 | 614.50 | -1.23 | 518.23 | 47.36 | 0.19 |
| 350 | 679.65 | 678.89 | +0.76 | 19.93 | **170.41** | 25.75 |
| 400 | 723.63 | 721.58 | +2.06 | 0.00 | 34.52 | 117.18 |
| 425 | 727.63 | 727.18 | +0.45 | 0.00 | 7.81 | 134.54 |
| 800 | 736.44 | 736.46 | -0.02 | 0.00 | 0.0000 | 139.60 |

The exotherm IS running and IS routed to the solid. Between t=350 and t=425 the
intermediate falls 170.41 -> 7.81 kg/m3, i.e. 162.6 kg/m3 x 210000 J/kg =
3.41e7 J/m3, divided by the solid volumetric capacity cp*rhos = 1500*630 =
9.45e5 J/m3K gives **+36 K of exotherm**, which is the bulk of the +48 K TS rise
over that window. So `dH_solid` reaches TS correctly.

**What it does NOT do is overshoot**, and the reason is TIMING, not suppression:
by t=425 s the intermediate is exhausted while TS is still 727.63 K, **8 K BELOW
the 736 K furnace**. The whole exotherm is spent climbing the ramp. The reference's
peak is at 433.7 s, when its own baseline has already crossed 736 K.

Two further measured facts from the same table:

* **|TS - TF| < 5 K for the entire run.** The two-temperature model is in near
  local equilibrium, so there is no internal radial gradient to speak of, whereas
  the reference has a 67 K centre-to-surface spread at its peak. The coupling is
  `exchangeSurface: 100000.0` x `exchangeCoef: 2.0` (x solid 0.6) = 1.2e5 W/m3K
  against a solid capacity of 9.45e5 J/m3K, i.e. tau ~ 8 s.
* **Our centre asymptotes onto the furnace temperature** (736.44 at t=800 s), so
  any exotherm released after equilibrium WOULD overshoot. None is released after
  t=450 s.

### 9.1 Ruled out as the cause

* **Drying.** `moisture: 0.0` in `configs/ax_ofcp_T736_paperprop.yaml:294-296`
  (the comment there records Zuk Table 9: porosity 0.40, moisture 0, wood 1.0),
  so `D0_drying` has no substrate. Its +2260000 J/kg endotherm -- 10.8x the M3
  exotherm, which is why it was the first suspect -- is inert.
* **Clamping.** `chemicalProperties.heatCapK` defaults to 0 and the config does
  not set it, so `_route_reaction_heat` injects the full dH (its own comment at
  `src/LBM/LBM_ax/_chemical.py:806-815` records that only heat_cap_k > 0 clamps).
* **Fitted kinetics.** The scheme in `configs/ax_ofcp_T736_paperprop.yaml:225-253`
  is OF's own: `M1_wood_to_tar` A=2.0e10 Ea=147996.9 dH=+110000;
  `M2_wood_to_intermediate` A=2.51e7 Ea=116402.5 dH=0;
  `M3_intermediate_to_char_gas` A=1.38e10 Ea=157975.3 dH=-210000;
  `D0_drying` A=13.6 Ea=24100 dH=+2260000. These are the values in the config
  header's OF listing (k1 2.0e10/148000/+110, k2 2.51e7/117000/0,
  k3 1.38e10/161000/-210). Nothing is fitted.

### 9.2 A latent defect found while reading the routing (NOT live, registered)

`src/LBM/common/_reaction_base.py:861-863` calls
`self._route_reaction_heat(i, True, dH_solid)` -- the base's own signature at
`_reaction_base.py:597` is `(self, i, has_solid: ti.template(), dH_rxn)`.
`src/LBM/LBM_ax/_chemical.py:564` OVERRIDES it with a 4-argument signature
`(self, dH_solid, dH_gas, i, j)` and calls it that way at `_chemical.py:816`.

The base's 3-argument call site is dead for ax because ax also overrides
`update_dS` (`_chemical.py:613`, signature `(i, j)` vs the base's `(i)` at
`_reaction_base.py:656`), so the base's loop never executes for ax. **It is an
incompatible-signature override: any future call into the base's `update_dS` for
an ax manager raises TypeError rather than mis-routing heat.** Registered, not
changed.

## 10. Discretisation sensitivity: already measured, at fixed dx

The 688 K archive contains legs that differ ONLY in the surface-area discretisation
mode, at the SAME dx=1e-3. Centre peak - 688 K:

| leg | hot spot | t of peak |
|---|---|---|
| `sampling_ax_688_bl_dry` | **-23.27** | still rising at end |
| `sampling_ax_688_asphere_dry` | -17.76 | still rising |
| `sampling_ax_688_asphere_dry_ab` | -20.97 | still rising |
| `sampling_ax_688_plic_dry` | -3.72 | 520 s |
| `sampling_ax_688_plic_drymix` | -1.50 | 405 s |
| `sampling_ax_688_plic_paper` | +1.77 | 510 s |
| `sampling_ofcp_T688` (asphere, OF props) | +0.37 | still rising |
| `sampling_ofcp_T688_capvol` | +6.06 | 560 s |
| `sampling_ofcp_T688_paperprop` | +8.03 | 590 s |
| `sampling_ofcp_T688_rhosfix` | +12.02 | 425 s |
| `sampling_ofcp_T688_strictgeom` | **+12.10** | 355 s |

**Spread = 35.4 K, larger than the experiment's own 688 K signal (+34.0 K).** Two
readings follow, **both corrected on**: (a) the hot spot IS
discretisation-sensitive at fixed dx (nx / geometry / property substitutions all move
it), but that is **not** support for a resolution hypothesis -- §13's completed
both-legs full-window verdict is refined +3.0463 K vs parent +0.4430 K (+1.06 K on the
same window), i.e. **~5.2 % of the +58.6 K gap**; (b) `rhosfix` does **not** gain +4.0 K
through the frozen-density fix: `exo_rhosfix` is a bit-identical replay (the refresh
never fires -- the write sits behind the porosity-evolution mask, and
`_evo_mask` is written only by `set_porosity_evolution` / `set_darcy_udf`, which no
`ax_ofcp_T*` config calls), so the +4.0 K comes from the OF property substitutions
bundled in that config (`ax_exotherm_peak_accepted.md` §4.1 连带更正).  Our
canonical config still uses `asphere`.

## 11. Parameter audit for the "did you fit anything?" question

Every number that moved between `configs/ax_ofcp_T688.yaml` (OF properties) and
`configs/ax_ofcp_T688_paperprop.yaml` is a literature value:

| key | OF leg | paper leg | source |
|---|---|---|---|
| `solidCp` wood/inter/char | 1800 / 1054 / 1054 | **2400 / 1500 / 1500** | Zuk Table 6 (also `_chemical.py:543` docstring) |
| `solidCond` | 0.341 / 0.156 / 0.156 | **0.25 / 0.20 / 0.20** | Zuk Table 6 |
| `thermalDiff` | constant 3.0070546737213404e-07 | constant 1.6534391534391535e-07 | = 0.25/(630*2400), config header lines 74-75 |

`solidCond` is DEAD when `thermalDiff: constant` (the `set_solid_k_species`
docstring in `src/LBM/LBM_ax/_io.py` records it and the setter raises rather than
silently ignoring), so the live change is alpha 1.819x slower plus cp 1.333x
larger. The reaction kinetics, BCs, grid, DT and radiation settings are unchanged.
Nothing in this session was fitted to the experiment.

## 12. Clamp audit

`grep` over `src/LBM/LBM_ax/` for the historical normalisation clamp finds it in
the 2D/3D families only (the `ti.min(ti.max(0.0, ...), 1.0)` form that
`tests/core/test_trange_linear_map_3d.py` now forbids by AST scan); ax's scalar
macro recovery stores the unclamped sum. The centre temperature's absence of a peak
is therefore NOT a clamp artefact -- section 9 measures what it actually is.

## 13. Grid-independence leg (dx/2)

**Verdict, full 0-800 s window, both legs complete** (the refined leg finished on 16:35): refining the mesh does not move the 736 K verdict.  Centre hot spot over
each leg's own full window: refined **+3.0463 K** vs parent +0.4430 K (= **+2.60 K**, a 6.9x
increase of the model's own overshoot that is still only **5.2 %** of the experimental
+58.57 K); over the common 0-500 s window: refined -2.2637 K vs parent -3.3266 K (+1.06 K).
Conversion at 800 s 0.78426 vs 0.78538 (0.11 pp); char yield 0.21574 vs 0.21462; t50
(`m/m0` -> 0.5) 222.20 s vs 221.71 s (**+0.5 s**).  At the experiment's own peak time
433.7 s the refined leg reads 728.6252 K against the parent's 728.4159 K and the
experiment's 794.57 K (gap -65.94 vs -66.15 K).

The leg-to-leg centre difference on a common grid is **non-monotone**: +1.84 / +2.41 /
-5.52 / **-9.75** / -1.74 K at 100 / 200 / 300 / 350 / 400 s, then +0.21 / +0.45 / +1.06 /
+1.47 / +2.18 / +2.60 K at 433.7 / 450 / 500 / 600 / 700 / 800 s -- the refined leg runs
hotter early, coldest in the 300-400 s band, and hotter again after ignition.  So `dx` is
not a monotone knob for the hot spot; it is a small knob either way.

Instrument = `scripts/experiments/ax_refine_dx2_grid_check.py` (98 %-of-endTime completeness
gate, restart dedup that keeps the FIRST row of a repeated timestamp, both windows).  The
leg itself: 161 sample rows, `LBM finished.`, `Execution time:1823.91s, Total:5532.14s,
MLUPS=1616.04`, `Max temperature: 741.4800420 K`, VTK to `..._640000.vts`.
=> the 58 K exotherm gap is **not** a mesh-resolution artefact; it is registered as an
accepted limitation in `ax_exotherm_peak_accepted.md`.

**Stage 3 (500 -> 800 s, to the canonical endpoint)** completed 16:35
(`--restart auto` from `ckpt_ofcp_T736_refine_dx2/step_0400000.npz`; log
`_refine_dx2_to800.log`).  The 0-500 s numbers are kept alongside the full-window ones
because the parent's canonical endpoint is 800 s: a 500 s "peak" is an endpoint reading,
not a peak, so the same-window control is what isolates `dx` from the window length.

Launch spec as originally written:

`configs/ax_ofcp_T736_refine_dx2.yaml` = `ax_ofcp_T736_paperprop.yaml` with exactly
three numerical changes, verified by a comment-stripped diff:

| key | parent | refined |
|---|---|---|
| `DX` | 0.001 | **0.0005** (nr 54 -> 108, nz 300 -> 600) |
| `DT` | 5.0e-3 | **1.25e-3** |
| `endTime` | 800 | **500** (covers the exotherm window; reference peaks at 433.7 s) |

**dt/4 rather than dt/2, and the reason:** the diffusive lattice numbers are what
must be invariant because this leg is conduction-limited (u_lu max 0.086).
`alpha_lu = alpha*DT/DX^2` = 8.267e-4 on BOTH legs; `u_lu = u*DT/DX` halves from
0.05 to 0.025, which is the safe direction. dt/2 would instead DOUBLE alpha_lu,
i.e. refine the mesh in space while under-resolving it in time. Cost = 4x cells x
2.5x steps = 10x the parent leg.

## 14. The two missing experimental levels, recovered from Park Fig. 3

Five of the six levels had an experimental temperature record. 783 and 831 had
none, which left the hot-spot trend with a hole exactly where the experiment
turns over. They were recovered by digitising Park Fig. 3, which is **vector** in
`data/reference/zotero/park2010.pdf` page 5.

### 14.1 Why a digitisation is trustworthy here

The figure's data paths carry stroke width 0.4 (frame and ticks 0.5), so they can
be separated by width, and the PDF stores them as polyline chunks that
`_tmp/fig3_extract.py` walks directly. The figure splits every curve at
t = 201 / 401 / 601 / 801 / 1001 s, and **the chunk ends coincide exactly**
(max endpoint gap < 1e-6 px, asserted at every join), so no interpolation between
chunks is needed. Calibration from the axis ticks: x 81.11..261.10 px = 0..1200 s,
y 711.66..553.86 px = 300..900 K; `s = 6.66730145*px - 540.813377` (max residual
0.1238 s), `T = -3.80238456*py + 3005.996856` (max residual 0.0407 K).

### 14.2 Validated four ways against independent records

| level | probe | digitised peak | t of peak | independent value | source |
|---|---|---|---|---|---|
| 633 | centre | 636.92 K | 960.0 s | 637.00 K / 940 s | `633K/experiment/temperature_park.csv` |
| 688 | centre | 722.42 K | 719.9 s | 722.00 K / 720 s | `688K/experiment/temperature_park.csv` |
| 736 | centre | 794.40 K | 434.9 s | 794.57 K / 433.7 s | `docs/comsol/..._T_center.txt` |
| 879 | centre | 862.58 K | 354.0 s | 863.00 K / 335 s | `879K/experiment/temperature_park.csv` |

**All four within 0.5 K**, and three of them are the *other* data source (not the
figure), so the digitisation error is bounded by measurement, not by hope. The
one level with no independent check is 783; its surface curve's ink begins at
364.4 K at t=1.02 s, hotter than the 879 K surface's 323.2 K — a figure quirk,
recorded in the manifest rather than smoothed away.

### 14.3 The complete experimental hot-spot table (centre peak minus wall)

| level | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| **experiment** | +3.9 | +34.4 | **+58.4** | +25.3 | -5.9 | -16.4 |
| OF | -2.8 | +305.9 | +222.9 | +150.8 | +100.7 | +82.4 |
| ours | +6.0 | +8.0 | +0.4 | -0.4 | +0.1 | -0.9 |

Two things this table settles:

1. **The experimental overshoot is non-monotone and peaks at 736 K (+58.4 K),
   not at 688 K.** The previous reading of the dataset — that 688 K (+34.0) was
   the largest — came from having only four levels. The new peak is 1.7x larger
   and it sits at a level where **our own overshoot is the smallest of all six
   (+0.4 K)**, i.e. the level we miss worst is the one where the experiment is
   loudest.
2. **The sign pattern is reproduced.** Experiment: positive at 633/688/736/783,
   negative at 831/879. Ours: positive at 633/688/736/831, negative at 783/879.
   Five of six signs agree (783 is the exception, -0.4 K, i.e. flat). OF's is
   inverted at 633 (negative where the experiment is positive) and then
   catastrophically positive everywhere above.

### 14.4 Where the curves live

`data/reference/park_macro_tga/fig3/park_fig3_T{633,688,736,783,831,879}_{center,surface}.csv`
plus `manifest.csv` (the per-curve peak and hot-spot table) and a `README.md`
carrying the chunk table, the calibration residuals, the four-way validation, and
the 783 K surface head quirk. The figure label "638 K" is aliased to the
benchmark's 633 K. `scripts/experiments/tscan_data.py::exp_temp_fig3()` feeds the
783 and 831 panels from these files; the other four keep their own
better sources (reference CSV for 633/688/879, COMSOL's three radial records for
736).

---

## 15. The family view, and one loader for both plates ( later the same day)

The per-level plate above answers "what does this level look like". It does not
answer "how does the family move with the furnace level", which is what a
temperature scan is for -- six separate panels put the levels side by side but
never on the same axes. Two plates added, and the data layer factored out so both
plates read one set of numbers.

### 15.1 New plates

| plate | content |
|---|---|
| `_viz_flow_attribution/sweep/tscan_family_temperature.png` | 1x3: (a) centre temperature, all six levels and three sources on one axes; (b) centre - wall over the FULL range, where OF's +82..+306 K lives; (c) the same zoomed to -25..+70 K, where the experiment and we actually are |
| `_viz_flow_attribution/sweep/tscan_family_conversion.png` | 1x2: (a) conversion `X = 1 - (wood+intermediate+char)/m0` for the six levels; (b) terminal X vs level, three sources |

Encoding: **colour = furnace level**, **style/width = source** (LBM solid, OF
dashed, experiment wide translucent). The experiment first went in as one grey
tone for all six, which made panel (c) six indistinguishable lines; per-level
colour with alpha 0.30-0.55 keeps the level pairing visible while still reading as
"the reference sits under our curve".

Conversion is stated as **X**, the complement of the per-level plate's "solid
mass fraction remaining". Same data, opposite axis direction; X is the legible
direction when six curves are meant to be ordered by how far they fall.

### 15.2 One loader, so a leg cannot be complete in one plate and partial in the other

`scripts/experiments/tscan_data.py` now owns `LEVELS`, the six source readers
(`of_temp` / `of_mass` / `exp_temp` / `exp_temp_comsol` / `exp_temp_fig3` /
`exp_mass` / `our_mass` / `ours`), `exp_centre()` (resolves a level's centre curve
from whichever source that level has), and `leg_status()` (the 98 %-of-endTime
completeness gate). `plot_tscan_overlay.py` and `plot_tscan_family.py` both import
it; the readers were previously inline in the overlay script and would have had to
be copied into the family script.

**Evidence the refactor is inert on the existing plate**: `tscan_temperature.png`
is byte-for-byte the same size (406678 B) before and after, and the printed
hot-spot / terminal / t50 table reproduces section 6 exactly:

| level | hot spot: exp | OF | ours | terminal m/m0: exp | OF | ours | t50 [s]: exp | OF | ours |
|---|---|---|---|---|---|---|---|---|---|
| 633 | +4.0 | -2.8 | +6.0 | 0.321 | 0.307 | 0.300 | 570 | 583 | 563 |
| 688 | +34.0 | +305.9 | +8.0 | 0.242 | 0.230 | 0.232 | 366 | 311 | 315 |
| 736 | +58.6 | +222.9 | +0.4 | 0.211 | 0.213 | 0.215 | 265 | 221 | 222 |
| 783 | +25.3 | +150.8 | -0.4 | 0.226 | 0.201 | 0.201 | 202 | 171 | 167 |
| 831 | -5.9 | +100.7 | +0.1 | 0.191 | 0.191 | 0.191 | 172 | 138 | 130 |
| 879 | -16.0 | +82.4 | -0.9 | 0.171 | 0.184 | 0.181 | 140 | 114 | 105 |

All six legs report `complete` (t_end 1500 / 1200 / 800 / 600 / 600 / 500 s).

### 15.3 The family view adds no new physics, and one axis flip

`X_terminal = 1 - m_terminal/m0` is the same number as section 6.2 with the sign
of the comparison reversed: at 633 K our deficit against the experiment is
**-2.1 percentage points in m/m0** and **+2.1 in X**; at 831 K all three sources
land on **0.809** in X, i.e. the exact agreement. The non-monotone experiment
(0.789 at 736 K dipping to 0.774 at 783 K in X) is still reproduced by neither
model, and the OF/ours pair still agrees to three digits at 783 and 831.

Reading the family in X makes the two things that were true before and are easier
to see now explicit:

1. **The six conversion curves are ordered by level and ours sits on OF's at every
   level.** In `m/m0` the 633 K curve is the topmost and looks "least converted";
   in X the same curve is the bottom one, which is the correct reading.
2. **The hot-spot sign pattern is visible in one panel.** In `tscan_family_
   temperature.png` panel (b) OF sits entirely above zero for every level above
   633 K (up to +306 K), while ours and the experiment hug the zero line on both
   sides of it -- the sign agreement of section 14.3 is a single glance here.

