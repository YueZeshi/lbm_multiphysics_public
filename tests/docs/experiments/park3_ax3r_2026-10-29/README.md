# park3 ax three-reaction legs at six temperatures (2026-10-29 tree)

## Scope

The first complete six-temperature run of the OF-aligned three-reaction pellet on the
tree that carries the 2026-10-29 conservation fixes (13d0f7be): volume-integrated
band radiation book (`bandEnergyBook: continuous`, share by solid, per-cell
Beer-Lambert integral) and the occupancy-applied-once gas/solid exchange
(`h_sav = exchangeCoef * exchangeSurface * occ`).

Configs: `configs/park3_ax3r_2026-10-29/T{633,688,736,783,831,879}.yaml`
(identical apart from the furnace temperature and the output paths).
Driver: `scripts/experiments/park3_ax3r_run_serial_2026-10-29.py` (serial,
cheapest first, each leg a single-threaded pinned subprocess).
Comparison: `scripts/experiments/park3_ax3r_compare.py --runs runs/park3_ax3r_2026-10-29
--out tests/docs/experiments/park3_ax3r_2026-10-29`.

**Caveat that governs every number below**: these configs still carry
`k = 0.6*K_OF` (wood 0.2046, intermediate/char 0.0936 W m^-1 K^-1). The A/B in
`tests/docs/experiments/park3_ax3r_kfix_2026-10-30/` shows that value is a model error
and that `k = K_OF` moves 879 K `te50` from 193.6 s to 183.7 s. So this table is the
behaviour of the *un-corrected* conductivity mapping; it is not the model's best claim.

## Runs

| leg | endTime | steps | exit | wall | note |
|---|---|---|---|---|---|
| T879 | 500 s | 200000 | 0 | 7761.6 s | solo |
| T831 | 600 s | 240000 | 0 | 8606.3 s | solo |
| T783 | 800 s | 320000 | 0 | 15527.2 s | shared cores with the kfix A/B leg |
| T736 | 800 s | 320000 | 0 | 12787.2 s | shared cores with the kfix A/B leg |
| T688 | 1200 s | 480000 | 0 | 17810.3 s | solo |
| T633 | 1500 s | 600000 | 0 | 23286.4 s | solo |
| **total** | | 2 160 000 | 6/6 | **85 778 s (23.8 h)** | |

All six legs reached their `endTime`; peak temperature stayed bounded (879.9 K at
879 K furnace, no overshoot). Exit records: `exit/`.

## Results

Characteristic times [s] and conversion [%]; `nan` = level never reached before `t_end`.

| T | source | te10 | te25 | te50 | te75 | X@100 | X@200 | X_end | t_end |
|---|---|---|---|---|---|---|---|---|---|
| 879 | experiment | 51.4 | 83.2 | 139.9 | 223.0 | 33.0 | 70.4 | 82.9 | 360 |
| 879 | OF ax | 36.7 | 68.3 | 128.5 | 215.0 | 39.2 | 71.9 | 80.8 | 800 |
| 879 | **LBM** | 115.5 | 147.6 | 193.6 | 272.2 | 4.7 | 53.0 | 79.5 | 500 |
| 831 | experiment | 66.9 | 107.4 | 171.8 | 267.2 | 22.0 | 59.8 | 80.9 | 320 |
| 831 | OF ax | 51.5 | 89.5 | 154.2 | 251.5 | 29.7 | 64.0 | 80.0 | 800 |
| 831 | **LBM** | 147.4 | 186.9 | 243.4 | 341.6 | 0.9 | 30.7 | 78.4 | 600 |
| 783 | experiment | 87.7 | 134.9 | 202.1 | 304.0 | 13.7 | 49.2 | 77.4 | 320 |
| 783 | OF ax | 73.9 | 119.3 | 190.7 | 304.7 | 17.9 | 52.8 | 79.1 | 800 |
| 783 | **LBM** | 190.8 | 240.2 | 314.4 | 446.8 | 0.10 | 12.4 | 77.1 | 800 |
| 736 | experiment | 131.4 | 187.8 | 265.5 | 411.9 | 4.9 | 28.6 | 78.9 | 600 |
| 736 | OF ax | 108.9 | 163.6 | 246.3 | 390.2 | 8.1 | 36.8 | 77.9 | 800 |
| 736 | **LBM** | 250.3 | 314.2 | 419.4 | 618.2 | 0.004 | 2.7 | 75.8 | 800 |
| 688 | experiment | 192.9 | 266.7 | 366.3 | 773.3 | 2.0 | 10.9 | 75.8 | 1000 |
| 688 | OF ax | 172.4 | 238.8 | 349.3 | 563.1 | 1.2 | 15.6 | 76.2 | 800 |
| 688 | **LBM** | 340.1 | 430.8 | 599.7 | nan | -0.002 | 0.25 | 74.1 | 1200 |
| 633 | experiment | 303.3 | 404.1 | 570.4 | nan | 1.25 | 2.9 | 67.9 | 1000 |
| 633 | OF ax | 308.1 | 418.8 | 697.3 | nan | 0.03 | 1.4 | 55.1 | 800 |
| 633 | **LBM** | 519.1 | 690.3 | 1080.7 | nan | -0.0003 | -0.006 | 60.7 | 1500 |

## Conclusions

1. **The delay is systematic and grows as the furnace gets colder.** `te50` ratio
   LBM/OF: 1.51 (879), 1.58 (831), 1.65 (783), 1.70 (736), 1.72 (688), 1.55 (633).
   Early conversion is essentially absent where OF already has several percent
   (`X@100` 0.004 % vs 8.1 % at 736 K; 0.10 % vs 17.9 % at 783 K).
2. **The endpoint is not the problem.** Final conversion sits within ~2 points of OF
   wherever both runs reach their own `t_end` (879: 79.5 vs 80.8; 783: 77.1 vs 79.1;
   736: 75.8 vs 77.9). At 633 K the LBM leg runs to 1500 s against OF's 800 s, so its
   higher `X_end` (60.7 vs 55.1) is a horizon difference, not a model advantage.
3. **Two small unphysical readings worth a look**: `X` drifts slightly negative at
   `t = 100 s` for 688 K (-0.002 %) and 633 K (-0.0003 %) — a solid-mass creep of
   ~1e-5 relative. Too small to change any landmark, but a conservation gate on the
   solid book would have caught it.
4. **Consistency with the A/B work**: the conductivity mapping (k = 0.6*K_OF) explains
   the cold core and part of the lag at 879 K (te50 193.6 -> 183.7 s with k = K_OF),
   but not the rest. The remaining candidate is the *bulk* thermal history: OF records
   `Ts_avg_K` (654.2 K at 100 s, 879 K) while these legs sample three points only, and
   with Ea = 148 kJ/mol a bulk average tens of K low costs orders of magnitude in rate.

## Next steps

1. Adopt `k = K_OF` in the case generator and gate the three values.
2. Add a mass-averaged `T_s` (and `T_g`) sampler so the conversion driver is compared
   directly instead of proxy probes.
3. Re-run at least 879 K and 736 K as anchors, then the full sweep, so the published
   six-temperature table is the corrected model rather than the un-corrected one.
