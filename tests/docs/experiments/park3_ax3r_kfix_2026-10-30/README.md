# Solid-conductivity A/B at 879 K (k = 0.6*K_OF vs k = K_OF)

## Scope

The volume-integrated band book (13d0f7be) runs the 879 K pellet ~85 K cold in the
core at t = 100 s. Earlier work (devlog 2026-10-25, e-2026-10-25-22) blamed the
aligned case's solid conductivity mapping `k = 0.6*K_OF` (0.2046 / 0.0936 W m^-1 K^-1,
apparent density 630 kg/m^3) for doubling the radial gradient, but that A/B was run
with the `physical` band book. This leg repeats the single-variable A/B on the
current tree and the current book.

| | base leg | A/B leg |
|---|---|---|
| config | `configs/park3_ax3r_2026-10-29/T879.yaml` | `configs/park3_ax3r_kfix_2026-10-30/T879_kfix.yaml` |
| solid k (wood/inter/char) | 0.2046 / 0.0936 / 0.0936 | **0.341 / 0.156 / 0.156** (= K_OF) |
| everything else | byte-identical (diff is paths + k only) | — |
| run | `runs/park3_ax3r_2026-10-29/T879` | `runs/park3_ax3r_kfix_2026-10-30/T879` |
| exit / wall | 0 / 7761.6 s | 0 / 11174.9 s (ran concurrently with T783; final window MLUPS 79.9) |

Both legs: 200000 steps, dx = 1 mm, dt = 2.5 ms, 500 s physical, three solid
reactions, no drying, porosity evolution, `bandEnergyBook: continuous`.

## Conversion landmarks

| series | te10 | te25 | te50 | te75 | X@100 | X@200 | X_end |
|---|---|---|---|---|---|---|---|
| experiment | 51.4 | 83.2 | 139.9 | 223.0 | 33.0 | 70.4 | 82.9 |
| OF ax (P1) | 36.7 | 68.3 | 128.5 | 215.0 | 39.2 | 71.9 | 80.8 |
| base: vi book, k = 0.6*K_OF | 115.5 | 147.6 | 193.6 | 272.2 | 4.7 | 53.0 | 79.5 |
| **A/B: vi book, k = K_OF** | 118.4 | 146.0 | **183.7** | **240.9** | 3.5 | **59.9** | 79.3 |

## Solid temperature at the three OF probe radii

Equator probes at r = 0.4 / 6.25 / 12.2 mm (`TS_eq_*`), K.

| t [s] | base centre | A/B centre | OF centre | base mid | A/B mid | OF mid | base surf | A/B surf | OF surf |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 312.1 | 332.9 | 330.7 | 349.5 | 377.6 | 362.1 | 520.1 | 506.9 | 488.4 |
| 100 | 386.4 | **454.6** | 471.7 | 460.4 | **508.0** | 513.2 | 624.4 | 617.2 | 611.1 |
| 150 | 489.7 | 561.3 | 574.3 | 550.2 | 591.6 | 594.5 | 677.9 | 664.8 | 666.2 |
| 200 | 566.9 | **608.3** | 609.7 | 610.0 | 634.3 | 629.1 | 791.0 | 787.5 | 776.6 |
| 250 | 610.0 | 642.1 | 656.1 | 662.3 | 751.6 | 791.0 | 835.7 | 847.5 | 840.7 |
| 300 | 646.2 | 837.3 | 861.4 | 777.0 | 850.4 | 865.0 | 860.4 | 872.3 | 873.1 |

## Conclusions

1. **The conductivity mapping explains the sampled cold-core gradient in this A/B.** With k = K_OF
   the t = 100 s profile moves 386.4/460.4/624.4 -> 454.6/508.0/617.2 K, i.e. within
   -17/-5/+6 K of OF (471.7/513.2/611.1); at t = 200 s the three radii are within
   -1/+5/+11 K. This supports the effect of the conductivity change on these sampled
   temperatures; it does not establish that conductivity is the only cause of the prior
   cold-core behavior across other observables or runs.
2. **It does not close the timing gap.** te50 193.6 -> 183.7 s (OF 128.5, exp 139.9),
   te75 272.2 -> 240.9 s (OF 215.0), X@200 53.0 -> 59.9 % (OF 71.9), X_end 79.5 -> 79.3 %
   (OF 80.8, exp 82.9). Ignition is earlier, not later: centre 646.2 -> 837.3 K at t = 300 s.
3. **The residual is not k, and not the probe profile.** At t = 100 s the conversion is
   ~10x low (3.5 % vs OF 39.2 %) while the probes agree within 17 K. The driving
   quantity is the **mass-averaged** solid temperature, which the OF reference records
   (`Ts_avg_K` = 654.2 K at t = 100 s) and this case does **not** sample. With
   Ea = 148 kJ/mol a bulk average a few tens of K low costs orders of magnitude in rate,
   so probe agreement is not sufficient evidence of an aligned thermal history.
   Next instrument: a mass-averaged T_s (and T_g) sampler, before any further knob.
4. The two band books see the same total power but different timing: the 2026-10-25
   `physical` book + k = K_OF gave X@200 = 73.6 %; the volume-integrated book with the
   same k gives 59.9 %. Consistent with the 13d0f7be audit ("the deficit is depth, not
   intensity").

## Reproduce

```
python src/cli.py -c configs/park3_ax3r_kfix_2026-10-30/T879_kfix.yaml
python scripts/experiments/park3_ax3r_compare.py --temperatures 879 \
  --runs runs/park3_ax3r_kfix_2026-10-30 --out tests/docs/experiments/park3_ax3r_kfix_2026-10-30
```

Artifacts here: `metrics.csv`, `metrics.json`, `compare_T879.png`, and the last 120
lines of the run log (`T879_kfix.tail.log`; the full log stayed in `runs/`).
