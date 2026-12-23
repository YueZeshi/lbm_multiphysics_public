# PSC vs IBM on a 2D cylinder (2026-12-21)

Question: for the same immersed body and the same flow, how do PSC (partially
saturated cells) and IBM (phi4 direct forcing) compare on drag convergence and
step cost?

## Setup

- 2D channel, Re = 10, U0 = 0.05, BGK, AB streaming, fixed 12.5 % blockage
  (`H = 8D`, `nx = 16D`, cylinder at `(4D, 4D)`), inlet / pressure outlet / walls.
- IBM: `phi4` markers on the circle at spacing 1 lu. PSC: analytic disc/cell
  fraction, fixed body (`moving: false`).
- One case per process (`scripts/experiments/psc_vs_ibm_cylinder.py`), 3000
  warm-up steps, 1500 sampled steps (Cd every 50), then a 200-step timing block
  (500 for the D=16 recheck).
- Machine: this Windows CPU box, Taichi 1.7.4, branch
  `feat/psc-moving-boundary`, commit `19de996ee` + experiment script.

Command:

```text
.venv/Scripts/python.exe scripts/experiments/psc_vs_ibm_cylinder.py \
    --method {ibm,psc} --diameter {8,12,16,20} --out <row>.json
```

## Drag

| D | IBM Cd | PSC Cd | PSC/IBM |
|---:|---:|---:|---:|
| 8 | 5.4363 | 5.1763 | 0.952 |
| 12 | 5.1222 | 4.9442 | 0.965 |
| 16 | 4.9217 | 4.7793 | 0.971 |
| 20 | 5.0571 | 4.9130 | 0.972 |

Nominal 2-parameter fit `Cd = Cd_inf + a D^-p` (grid search over p, least squares):

| method | Cd_inf | a | p | rms |
|---|---:|---:|---:|---:|
| IBM | 4.9771 | 742.1 | 3.55 | 0.0594 |
| PSC | 4.8444 | 1075.0 | 3.88 | 0.0551 |

Reading: both methods sit within 1.5-5 % of each other, PSC systematically
LOWER by ~3-5 %, and both drift toward ~4.85-4.98. The fitted orders (3.5-3.9)
are NOT a converged-order claim: four noisy points at one fixed blockage, with
Cd non-monotone at D=20, cannot separate the asymptotic order from the
statistical scatter. They are recorded as a nominal fit only.

## Step cost (same grid, same body)

| D | IBM ms/step | PSC ms/step | IBM/PSC |
|---:|---:|---:|---:|
| 8 | 3.982 | 3.455 | 1.15x |
| 12 | 4.560 | 4.033 | 1.13x |
| 16 | 6.143 (recheck) | 5.423 (recheck) | 1.13x |
| 20 | 7.580 | 6.459 | 1.17x |

The first D=16 timing (PSC 8.649 ms) was a contended outlier and is superseded
by the recheck. In this 2D BGK setup PSC is ~13-17 % faster than IBM: IBM pays
two extra marker passes plus the full-grid clear/reduction, while PSC only
touches boundary cells and its B field is built once for a fixed body. This is
an indicative CPU reading, not a hardware benchmark; a moving body re-adds the
per-step B update to the PSC side.

## Limitations

- One Re, one blockage, BGK, 2D, fixed cylinder; no moving body in this table.
- Cd averaged over a finite window; the D=20 non-monotonicity shows the noise.
- Timings are single readings on a shared CPU; only the D=16 recheck was
  repeated.
