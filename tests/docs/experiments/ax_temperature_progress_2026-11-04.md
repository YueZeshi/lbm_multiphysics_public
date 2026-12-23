# Current AX thermal diagnostic progress

Generated from the archived experiment manifests and `fields.npz` files.
These are short transient diagnostics, not a validated 3×3 result.

| Case | TF range (K) | Whole-grid geometric mean (K; not phase mean) | Peak (r,z) mm | Exchange product |
|---|---:|---:|---:|---:|
| Zero exchange; TF=TS=688 K | 684.632–725.375 | 697.679 | (0.114, 18.663) | 0 |
| High exchange; TF=TS=688 K | 684.632–724.976 | 694.902 | (0.114, 16.160) | 200000 |
| High exchange; TF=688, TS=700 K | 684.632–725.407 | 698.038 | (0.114, 17.980) | 200000 |
| High exchange; TF=700, TS=688 K | 684.805–735.896 | 697.894 | (0.114, 16.387) | 200000 |
| Weak exchange; TF=688, TS=700 K | 684.632–725.454 | 698.010 | (0.114, 19.346) | 2000 |

## Current interpretation

The hot region persists in the driven TF field even with exchange disabled. In matched TF initial/boundary cases, changing the solid initial temperature from 688 K to 700 K shifts the whole-grid geometric mean more than the peak. These comparisons do not identify the cause of the peak.

## Not yet closed

- No D2Q5 face-population boundary heat-flux ledger.
- Fluid and solid capacity proxies use different density bases and cannot be summed as physical energy.
- The 12000-step comparisons show flow drift, so they are not steady-state evidence.
- Do not call the complete 3×3 visualization reliable until a physically consistent open-boundary energy ledger closes.

For provenance and the ongoing investigation, see `ax_porous_temperature_resistance_2026-11-03.md`.
