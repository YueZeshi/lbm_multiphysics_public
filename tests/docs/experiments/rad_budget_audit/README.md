# Radiation-deposit energy-budget audit (Park macro-TGA, 879 K)

## What this directory is

The archived output of `scripts/experiments/park3_rad_budget_audit.py`, which
reproduces the audit table and the quoted numbers of the manuscript section
"Where the radiative deposit goes". It answers one question: the band
radiation book fixes the exchanged power by
`P_rad = G*A*sigma*(Tamb^4 - T^4)`, so why do two implementations of the same
total produce pyrolysis times that differ by 1.67x?

## Files

| file | content |
|---|---|
| `rad_budget_audit.csv` | centre / near-surface solid temperature at `t = 10, 50, 100, 150, 200` s, for the P1 reference and both books |
| `rad_budget_power.csv` | per-snapshot deposited radiative power, gas--solid exchange, solid enthalpy, mass-averaged `T_s`, shell cell count and shell cell volume |
| `rad_budget_audit.md` | band gain, area and the two incident-flux bounds |

## Command

```
python scripts/experiments/park3_rad_budget_audit.py --temp 879 \
  --leg cs=runs/park3_ax3r_2026-10-28/T879 \
  --leg vi=runs/park3_ax3r_2026-10-29/T879 \
  --fields vi=runs/output_zuk_ax_879
```

`cs` = centre-sampled book (band selected by a sign-distance test at cell
centres, share by full cell volume); `vi` = volume-integrated book (per-cell
Beer--Lambert integral, share by the solid the cell holds). Both legs use
byte-identical configurations, so the difference is the book alone.

## Result in one paragraph

The total is not the deficit: the book deposits `16.00 W` at `t = 0`, against
a projected-area black-body ceiling of `16.90 W` and a geometrically correct
two-pass absorption of `7.05 W`. The gas path is not the deficit either ---
the in-pore gas sits within `8 K` (reference) and `14 K` (present) of the
solid at the surface, and the integrated exchange is `3 W`. The deficit is the
*depth* distribution: `cs` over-heats the shell by up to `152 K` while leaving
the core near the reference, because it admits near-empty cut cells to a full
cell's share; `vi` reproduces the reference surface to within `40 K` but runs
the core `85 K` cold, since the band spans only `L_b/R = 12 %` of the radius
and the interior is reached by conduction alone (`4*pi*lambda_s*R = 0.033
W/K`). Conversion landmarks move accordingly: `t_e50` 116.1 s -> 193.5 s,
`X_end` 81.5 % -> 79.5 %. Because the residual is transport rather than
intensity, re-tuning `beta_b` or `L_b` trades surface against core at fixed
total power and cannot close it.

## Instrument caveat

The probe comparison reads the reference's archived `temperature_probes_1s.csv`
and the present legs' `TS_eq_*` sampling CSVs; it needs no reference re-run.
The power budget needs `fields_t*.npz` snapshots, so it is only available for
legs run with `--snap-at`.
