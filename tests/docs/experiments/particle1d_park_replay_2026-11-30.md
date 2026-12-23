# Offline 1D particle - Park 2010 macro-TGA replay (688 K level)

Boundary condition: **measured surface temperature** (`data/reference/park_macro_tga/fig3/park_fig3_T688_surface.csv`, 1 s, peak 678.8 K @ 726 s) imposed as a Dirichlet condition (h = 1e+09 W/(m2 K), emissivity 0). Not a constant-688 K envelope: the envelope's `t90` is a boundary-condition artefact, see `particle1d_park_sweep_2026-11-30.md`.

Anchors (`data/reference/park_macro_tga/anchors.csv`, 688 K experiment row): center peak 722.00 K @ 720.0 s, t90 = 192.9 s (Y_solid first reaches 0.90), y_end = 0.242 at the experiment's end time 1000 s. The `y (1000 s)` column interpolates our series at that same instant, so the yield error compares equal times; `y (t_end)` is our run's final value and is not judged.

| N | dt [s] | center peak [K] (t [s]) | t90 [s] | y (1000 s) | y (t_end) | peak - anchor [K] | t90 err | yield err | wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| 40 | 1 | 688.55 (599) | 211.7 | 0.2239 | 0.2204 | -33.45 | 9.7 % | 7.5 % | 13.1 |
| 80 | 1 | 688.55 (599) | 211.6 | 0.2239 | 0.2204 | -33.45 | 9.7 % | 7.5 % | 18.6 |

P0 exit criteria (`docs/design/lbm-dem-biomass-pyrolysis.md` section 9): t90 <= 15 %, terminal yield <= 10 %. The centre peak is **not** judged on this leg: imposing the embedded thermocouple's history as a Dirichlet surface removes the surface's own exotherm, so the interior overshoot is clipped (measured below). The peak criterion is carried by the constant-688 K envelope leg, `particle1d_park_sweep_2026-11-30.md` (20 K band, measured -6.1 K).

```text
N= 40 dt=1    peak=688.55 K (-33.45 K, not a criterion here) t90_within_tol=PASS yield_within_tol=PASS
N= 80 dt=1    peak=688.55 K (-33.45 K, not a criterion here) t90_within_tol=PASS yield_within_tol=PASS
```

