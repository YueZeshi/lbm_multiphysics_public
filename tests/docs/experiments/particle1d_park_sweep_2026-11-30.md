# Offline 1D particle sweep - Park level 688 K

- date: 2026-11-30, dt=0.5 s, end=1500 s, boundary: dead-skin T_gas = T_wall = level, h as listed.
- chemistry: `park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml` (P0 reference), k=0.25 W/mK, cp=2400 J/kgK, rho=630 kg/m3, R=12.7 mm, eps=0.9.

| case | center peak [K] | peak at [s] | t90 [s] | y_end | wall [s] |
| --- | --- | --- | --- | --- | --- |
| N=20 | 715.9 | 411 | 79.0 | 0.2033 | 23.7 |
| N=40 | 715.9 | 411 | 78.5 | 0.2032 | 38.2 |
| N=80 | 715.9 | 410 | 78.5 | 0.2032 | 92.8 |

Experimental anchors (688 K, `data/reference/park_macro_tga/anchors.csv`): center peak 722 K @720 s, t90 = 192.9 s, y_end = 0.242.
The anchors are *coupled* furnace data (gas heats as the particle dries); this table is the idealised constant-temperature envelope.

> How to read this table: this is **leg A**, the constant-688 K envelope. Only the centre
> peak is a criterion (20 K band vs the measured 722 K); the dt=0.5 row (N=20/40/80,
> all 715.9 K) gives -6.1 K. The `t90` column (~79 s) is **not comparable** to the
> experiment's 192.9 s and is not judged: the experiment starts at 305 K and ramps to 688 K
> over ~200 s, so its first 10 % mass loss is delayed by the ramp. `t90` and the terminal
> yield are judged on the measured-surface replay leg, `particle1d_park_replay_2026-11-30.md`.

